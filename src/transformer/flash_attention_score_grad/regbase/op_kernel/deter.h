/**
 * Copyright (c) 2023-2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file deter.h
 * \brief
 */

#ifndef FLASH_ATTENTION_SCORE_GRAD_DETER_H_
#define FLASH_ATTENTION_SCORE_GRAD_DETER_H_

#include "kernel_operator.h"

#include <math.h>

namespace commondef {
constexpr uint32_t MULTI_BATCH_COORDINATE_SIZE = 3;
constexpr uint32_t SINGLE_BATCH_COORDINATE_SIZE = 2;
constexpr uint32_t MULTI_BATCH_COORDINATE_BATCH_INDEX = 0;
constexpr uint32_t MULTI_BATCH_COORDINATE_S1_INDEX = 1;
constexpr uint32_t MULTI_BATCH_COORDINATE_S2_INDEX = 2;

constexpr uint32_t NUM_TWO = 2;
constexpr uint32_t NUM_THREE = 3;
constexpr uint32_t NUM_FOUR = 4;
constexpr uint32_t NUM_EIGHT = 8;

__aicore__ inline int64_t Square(int64_t num) { return num * num; }
                                             
__aicore__ inline void CalDenseIndex(int64_t k, int64_t m, int64_t n, int64_t b, int64_t j, int64_t r, int64_t (&coordinate)[3])
{
    k = Min(k, b * m);
    if (j > k) {
        coordinate[0] = -1;
        return;
    }

    int64_t p = (Ceil<int64_t>(r, m) - 1) * k + j;
    // Determine w and y
    int64_t w = p % b;
    w = (w != 0) ? w : b;
    int64_t y = Ceil<int64_t>(p, b);

    int64_t y1 = y % m;
    y1 = (y1 != 0) ? y1 : m;
    int64_t r1 = r % m;
    r1 = (r1 != 0) ? r1 : m;

    // Calculate x
    int64_t x = y1 + r1 - 1;
    if (x > m) {
        x -= m;
    }

    // Check if all values are within the valid ranges
    if (w >= 1 && w <= b && x >= 1 && x <= m && y >= 1 && y <= n) {
        coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = w;
        coordinate[MULTI_BATCH_COORDINATE_S1_INDEX] = x;
        coordinate[MULTI_BATCH_COORDINATE_S2_INDEX] = y;
    } else {
        coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = -1;
    }
    return;
}

__aicore__ inline void CalCausalG2kSingleBatchDeterIndex(int64_t k, int64_t j, int64_t a, int64_t L1, int64_t offset,
                                                         int64_t (&singleBatchCoordinate)[2])
{
    int64_t x, y = 0;
    if (j % NUM_TWO == 1) { // 奇核分支
        if (a <= L1 - j + 1) {
            y = j + offset;
            x = y + a - 1;
        } else {
            y = NUM_TWO * k + 1 - j + offset;
            x = y + NUM_TWO * L1 - NUM_TWO * k + 1 - a;
        }
    } else { // 偶核分支
        if (a >= L1 - NUM_TWO * k + 1 + j) {
            y = j + offset;
            x = y + NUM_TWO * L1 - NUM_TWO * k + 1 - a;
        } else {
            y = NUM_TWO * k + 1 - j + offset;
            x = y + a - 1;
        }
    }
    singleBatchCoordinate[0] = x;
    singleBatchCoordinate[1] = y;
    return;
}

__aicore__ inline void CalCausalG3kSingleBatchDeterIndex(int64_t j, int64_t a, int64_t L1, int64_t L2, int64_t k, int64_t offset,
                                                         int64_t (&singleBatchCoordinate)[2]) {
    int64_t h, I1_min, I1_max, I2_min, I2_max, I3_min, I3_max, bj, cj;
    int64_t x, y;
    if (k % NUM_TWO == 1) {
        h = NUM_THREE * (k + 1) / NUM_TWO;
        I1_min = 1;
        I1_max = h + L2 - 1;
        I2_min = h + L2;
        I2_max = h + L2 + (L1 - k) - 1;
        I3_min = h + L2 + L1 - k;
        I3_max = h + L1 + NUM_TWO * L2 - NUM_TWO;

        bj = (j + (k + 1) / NUM_TWO) % k;
        if (bj == 0) {
            bj = k;
        }   
        cj = h - j - bj;

        if (I1_min <= a && a <= I1_max) {
            if (a <= k - j + 1) {
                y = j + offset;
                x = y + a - 1;
            } else if (a >= NUM_TWO * k - j - bj + NUM_THREE) {
                y = NUM_TWO * k + cj + offset;
                x = y + (I1_max - a);
            } else {
                y = k + bj + offset;
                x = y + (a - (k - j + NUM_TWO));
            }
        } else if (I2_min <= a && a <= I2_max) {
            int64_t mod_val = (a - h - L2 + j) % (L1 - k);
            int64_t tmp = mod_val + (k - j + 1);
            if (mod_val == 0) {
                tmp = (L1 - k) + (k - j + 1);
            }
            y = j + offset;
            x = y + tmp - 1;
        } else { // a in I3
            int64_t mod_val = (a - h - L2 - L1 + k + bj) % (L2 + k - 1);
            int64_t tmp = mod_val + (k - bj + 1);
            if (mod_val == 0) {
                tmp = (L2 + k - 1) + (k - bj + 1);
            }
            y = k + bj + offset;
            x = y + tmp - 1;
        }
    } else { // Even k branch
        h = NUM_THREE * k / NUM_TWO + NUM_TWO;
        I1_min = 1;
        I1_max = h + L2 - 1;
        I2_min = h + L2;
        I2_max = h + L2 + (L1 - k) - 1;
        I3_min = h + L2 + L1 - k;
        I3_max = h + L1 + NUM_TWO * L2 - NUM_TWO;

        bj = (j + k / NUM_TWO) % k;
        if (bj == 0) {
            bj = k;
        }
        if (j <= k / NUM_TWO) {
            cj = h - j - bj;
        } else {
            cj = (h - 1) - j - bj;
        }

        if (I1_min <= a && a <= I1_max) {
            if (a <= k - j + 1) {
                y = j + offset;
                x = y + a - 1;
            } else if (j > k / NUM_TWO && (k - j + NUM_TWO) <= a && a <= (NUM_TWO * k - j - bj + NUM_TWO)) {
                y = k + bj + offset;
                x = y + (a - (k - j + NUM_TWO));
            } else if (j <= k / NUM_TWO && a == (k - j + NUM_TWO)) {
                singleBatchCoordinate[0] = -1;
                return;
            } else if (j <= k / NUM_TWO && (k - j + NUM_THREE) <= a && a <= (NUM_TWO * k - j - bj + NUM_THREE)) {
                y = k + bj + offset;
                x = y + (a - (k - j + NUM_THREE));
            } else {
                y = NUM_TWO * k + cj + offset;
                x = y + (I1_max - a);
            }
        } else if (I2_min <= a && a <= I2_max) {
            int64_t mod_val = (a - h - L2 + j) % (L1 - k);
            int64_t tmp = mod_val + (k - j + 1);
            if (mod_val == 0) {
                tmp = (L1 - k) + (k - j + 1);
            }
            y = j + offset;
            x = y + tmp - 1;
        } else {
            int64_t mod_val = (a - h - L2 - L1 + k + bj) % (L2 + k - 1);
            int64_t tmp = mod_val + (k - bj + 1);
            if (mod_val == 0) {
                tmp = (L2 + k - 1) + (k - bj + 1);
            }
            y = k + bj + offset;
            x = y + tmp - 1;
        }
    }
    singleBatchCoordinate[0] = x;
    singleBatchCoordinate[1] = y;
    return;
}

__aicore__ inline void CalCausalNoRecSingleBatchDeterIndex(int64_t k, int64_t m, int64_t n, int64_t j, int64_t r,
                                                           int64_t (&singleBatchCoordinate)[2])
{
    // epsilon = 0
    singleBatchCoordinate[0] = -1;

    // 核心编号超过 ⌊n/2⌋ + 1 时无任务可处理
    if (j > (n / NUM_TWO) + 1) {
        return;
    }

    int64_t x, y = 0;
    if (j % NUM_TWO == 1) { // 奇核
        if (r + j <= n + 1) {
            x = r + j - 1;
            y = j;
        } else {
            x = NUM_TWO * n + NUM_TWO - j - r;
            y = n + NUM_THREE - j - (n % NUM_TWO);
        }
    } else { // 偶核
        if (j <= r + 1 - (n % NUM_TWO)) {
            x = n + j - r - 1 + n % NUM_TWO;
            y = j;
        } else {
            x = n + NUM_TWO + r - j - (n % NUM_TWO);
            y = n + NUM_THREE - j - (n % NUM_TWO);
        }
    }

    // 检查 (x, y) 是否在下三角范围内
    if (y >= 1 && y <= m && y <= x && x <= m) {
        singleBatchCoordinate[0] = x;
        singleBatchCoordinate[1] = y;
    }
    return;
}

// 矩形
__aicore__ inline void CalCausalRecSingleBatchDeterIndex(int64_t k, int64_t m, int64_t n, int64_t j, int64_t r,
                                                         int64_t (&singleBatchCoordinate)[2])
{
    int64_t x, y = 0;
    // Choose method based on core count
    if (NUM_TWO * k < m + 1 && k < n) {
        CalCausalG2kSingleBatchDeterIndex(k, j, r, m, 0, singleBatchCoordinate);
        x = singleBatchCoordinate[0];
        y = singleBatchCoordinate[1];
    } else {
        CalCausalNoRecSingleBatchDeterIndex(k, m, m, j, r, singleBatchCoordinate);
        if (singleBatchCoordinate[0] != -1) {
            x = singleBatchCoordinate[0];
            y = singleBatchCoordinate[1];
        } else {
            x = m + 1;
            y = m + 1;
        }
    }

    // Check if the computed position is within the valid submatrix
    if (y >= 1 && y <= n && y <= x && x <= m) {
        singleBatchCoordinate[0] = x;
        singleBatchCoordinate[1] = y;
    } else {
        singleBatchCoordinate[0] = -1;
    }
    return;
}

// 计算单batch切分
__aicore__ inline void CalCausalSingleBatchDeterIndex(int64_t k, int64_t m, int64_t n, int64_t j, int64_t r, int64_t (&singleBatchCoordinate)[2])
{
    // 0. special case
    if (k >= (n / NUM_TWO) + 1) {
        CalCausalRecSingleBatchDeterIndex(k, m, n, j, r, singleBatchCoordinate);
        return;
    }

    // 1. compute ell and t1, t2, t3
    int64_t ell = n % k;
    int64_t t1 = n / (NUM_TWO * k);
    int64_t t2 = 0;
    int64_t t3 = (n / k) % NUM_TWO;

    int64_t rm, L1, a, offset;
    // 2. 2k-block groups
    int64_t bound1 = (NUM_TWO * m + 1) * t1 - NUM_TWO * k * t1 * t1;
    if (r <= bound1) {
        // solve for group index i
        int64_t disc = Square((NUM_TWO * m + 1)) - NUM_EIGHT * k * r;
        int64_t i = Ceil<int64_t>(((NUM_TWO * m + 1) - sqrt(disc)), (NUM_FOUR * k));
        rm = (NUM_TWO * m + 1) * (i - 1) - NUM_TWO * k * (i - 1) * (i - 1);
        offset = NUM_TWO * k * (i - 1);
        L1 = m - NUM_TWO * k * (i - 1);
        a = r - rm;
        CalCausalG2kSingleBatchDeterIndex(k, j, a, L1, offset, singleBatchCoordinate);
        return;
    } else {
        rm = bound1;
        offset = NUM_TWO * k * t1;
    }

    // 4. remaining block
    int64_t rem = t3 * k + ell;
    singleBatchCoordinate[0] = -1;
    if (rem > 0) {
        L1 = m - n + rem;
        a = r - rm;
        if (t3 == 0 && j <= rem) {
            singleBatchCoordinate[1] = offset + j;
            singleBatchCoordinate[0] = singleBatchCoordinate[1] + a - 1;
            return;
        } else if (t3 == 1) {
            CalCausalRecSingleBatchDeterIndex(k, L1, L1, j, a, singleBatchCoordinate);
            if (singleBatchCoordinate[0] == -1) {
                return;
            }
            
            int64_t shift = NUM_TWO * k * t1 + NUM_THREE * k * t2;
            singleBatchCoordinate[0] += shift;
            singleBatchCoordinate[1] += shift;
            return;
        } else {
            return;
        }   
    }
    return;
}

__aicore__ inline void CalCausalIndex(int64_t k, int64_t m, int64_t n, int64_t b, int64_t j, int64_t r,
                                      int64_t (&coordinate)[3])
{
    // 1. b1, b2, rm1
    int64_t b1 = b / k;
    int64_t b2 = b % k;
    int64_t delta = m - n;
    int64_t sizeTri = n * (m + delta + 1) / NUM_TWO;
    int64_t rm1 = b1 * sizeTri;

    int64_t w, x, y = 0;
    // --- 第一段：完整矩形 ---
    if (r <= rm1) {
        int64_t a = r % sizeTri;
        a = a != 0 ? a : sizeTri;
        w = Ceil<int64_t>(r, sizeTri) + b1 * (j - 1);
        int64_t n1 = n / NUM_TWO * NUM_TWO;
        int64_t L = NUM_TWO * m - n1 + 1;
        int64_t rmLocal = (n1 * L) / NUM_TWO;
        if (a <= rmLocal) {
            y = Ceil<int64_t>(a, L);
            int64_t r1 = a % L != 0 ? a % L : L;
            x = r1 + y - 1;
            if (x > m) {
                x = NUM_TWO * m + 1 - x;
                y = n1 + 1 - y;
            }
        } else {
            int64_t a1 = a - rmLocal;
            y = n;
            x = a1 - 1 + y;
        }
        w = ((w - 1) % b1) * k + (w - 1) / b1 + 1;
        w = ((w - 1) / k) * k + ((y - 1 + (w - 1)) % k) + 1;
        coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = w;
        coordinate[MULTI_BATCH_COORDINATE_S1_INDEX] = x;
        coordinate[MULTI_BATCH_COORDINATE_S2_INDEX] = y;
        return;
    }

    // 2. 行块压平分给 floor(b2/2) 个 batch
    int64_t t = n / k;
    int64_t ell = n % k;
    int64_t a2 = r - rm1;
    int64_t half_ = b2 / NUM_TWO;
    int64_t rm2 = (NUM_TWO * m - t * k + 1) * t * half_;
    if (a2 >= 1 && a2 <= rm2) {
        // 调用 dense 子块
        int64_t denseCoordinate[MULTI_BATCH_COORDINATE_SIZE];
        CalDenseIndex(k, NUM_TWO * m - t * k + 1, t * k, half_, j, a2, denseCoordinate);
        int64_t wSub = denseCoordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX];
        int64_t xSub = denseCoordinate[MULTI_BATCH_COORDINATE_S1_INDEX];
        int64_t ySub = denseCoordinate[MULTI_BATCH_COORDINATE_S2_INDEX];
        // 新增范围检查
        int64_t max_x = NUM_TWO * m - t * k + 1;
        int64_t max_y = t * k;
        int64_t max_w = half_;
        if (xSub >= 1 && xSub <= max_x && ySub >= 1 && ySub <= max_y && wSub >= 1 && wSub <= max_w) {
            // 计算映射
            if (xSub - ySub <= m - t * k) {
                w = NUM_TWO * wSub - 1 + b1 * k;
                x = m + 1 - xSub;
                y = t * k + 1 - ySub;
            } else {
                w = NUM_TWO * wSub + b1 * k;
                x = xSub - m + t * k - 1;
                y = ySub;
            }
            coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = w;
            coordinate[MULTI_BATCH_COORDINATE_S1_INDEX] = x;
            coordinate[MULTI_BATCH_COORDINATE_S2_INDEX] = y;
        } else {
            coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = -1;
        }
        return;
    }

    // 3. 剩余，分两种：b2 mod2 == 1 或 else
    int64_t a3 = r - rm1 - rm2;
    int64_t rm3 = 0;
    if (b2 % NUM_TWO == 1) {
        int64_t t1 = n / (NUM_TWO * k);
        int64_t t3 = t % 2;
        int64_t singleBatchCoordinate[SINGLE_BATCH_COORDINATE_SIZE];
        // 奇数 b2
        if (t3 == 1) {
            int64_t m1 = m - t1 * NUM_TWO * k;
            rm3 = (m + m1 + 1) * t1;
            rm3 += ell == 0 ? m1 : Max(m1, NUM_TWO * m1 - NUM_TWO * k + 1);
            if (a3 >= 1 && a3 <= rm3) {
                CalCausalSingleBatchDeterIndex(k, m, n, j, a3, singleBatchCoordinate);
                // 用 isinstance 检查并拆包：
                if (singleBatchCoordinate[0] != -1)
                {
                    coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = b;
                    coordinate[MULTI_BATCH_COORDINATE_S1_INDEX] = singleBatchCoordinate[0];
                    coordinate[MULTI_BATCH_COORDINATE_S2_INDEX] = singleBatchCoordinate[1];
                    // 消费 b 和 b2：
                    // （如果后续逻辑还需要 b、b2，请在此做 b-=1, b2-=1）
                    return;
                }
                else {
                    coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = -1;
                    return;
                }
            }
            b -= 1;
            b2 -= 1;
        } else {
            // 偶数 b2
            rm3 = (NUM_TWO * m - t * k + 1) * t / NUM_TWO;
            if (a3 >= 1 && a3 <= rm3) {
                CalCausalSingleBatchDeterIndex(k, m, t * k, j, a3, singleBatchCoordinate);
                if (singleBatchCoordinate[0] != -1) {
                    coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = b;
                    coordinate[MULTI_BATCH_COORDINATE_S1_INDEX] = singleBatchCoordinate[0];
                    coordinate[MULTI_BATCH_COORDINATE_S2_INDEX] = singleBatchCoordinate[1];
                    return;
                } else {
                    coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = -1;
                    return;
                }
            }
        }
    }

    // 4. 零碎余数 ℓ 部分
    int64_t a4 = a3 - rm3;
    int64_t p = Ceil<int64_t>(ell, NUM_TWO);
    int64_t ell1 = ell + 1 - (ell % NUM_TWO);
    int64_t block = (b2 * p) / k;
    int64_t res0 = (b2 * p) % k;
    // 情况 A
    if (a4 > block * (ell1 + NUM_TWO * delta) && res0 <= k / NUM_TWO) {
        int64_t offs = a4 - block * (ell1 + NUM_TWO * delta);
        // 前 res0 cores
        if (j >= 1 && j <= res0) {
            int64_t limit = (res0 - j) / b2 + Ceil<int64_t>(ell1, NUM_TWO) + delta;
            if (offs <= limit) {
                w = (k * ((a4 - 1) / (ell1 + NUM_TWO * delta)) + j) % b2;
                w = w != 0 ? w : b2;
                y = p - (res0 - j) / b2;
                x = y + offs - 1;
                if (y >= 1 && y <= ell && y <= x && x <= (ell + delta)) {
                    coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = b1 * k + w;
                    coordinate[MULTI_BATCH_COORDINATE_S1_INDEX] = x + t * k;
                    coordinate[MULTI_BATCH_COORDINATE_S2_INDEX] = y + t * k;
                    return;
                }
            }
        }

        // 后 res0 cores
        if (k - res0 + 1 <= j && j <= k) {
            int64_t idx = j - (k - res0 + 1);
            int64_t limit = (ell1 - 1) / NUM_TWO - idx / b2 + delta;
            if (offs <= limit) {
                w = (k * ((a4 - 1) / (ell1 + NUM_TWO * delta)) + k + 1 - j) % b2;
                w = w != 0 ? w : b2;
                y = p + 1 + idx / b2;
                x = y + offs - 1;
                if (y >= 1 && y <= ell && y <= x && x <= (ell + delta)) {
                    coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = b1 * k + w;
                    coordinate[MULTI_BATCH_COORDINATE_S1_INDEX] = x + t * k;
                    coordinate[MULTI_BATCH_COORDINATE_S2_INDEX] = y + t * k;
                    return;
                }
            }
        }
        coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = -1;
        return;
    } else {
        // 情况 B
        w = (k * ((a4 - 1) / (ell1 + NUM_TWO * delta)) + j) % b2;
        w = w != 0 ? w : b2;
        int64_t g = Ceil<int64_t>((k * ((a4 - 1) / (ell1 + NUM_TWO * delta)) + j), b2);
        if (g >= 1 && g <= p) {
            int64_t a5 = a4 % (ell1 + NUM_TWO * delta);
            a5 = a5 != 0 ? a5 : (ell1 + NUM_TWO * delta);
            int64_t x0, y0 = 0;
            if (g % NUM_TWO == 1) {
                if (a5 <= ell - g + 1 + delta) {
                    x0 = g + a5 - 1;
                    y0 = g;
                } else {
                    x0 = NUM_TWO * ell + NUM_TWO * delta + NUM_TWO - g - a5;
                    y0 = ell + 1 + (ell % NUM_TWO) - g;
                }
            } else {
                if (a5 >= (g + 1 + delta - (ell % NUM_TWO))) {
                    x0 = g + ell + NUM_TWO * delta + 1 - (ell % NUM_TWO) - a5;
                    y0 = g;
                } else {
                    x0 = a5 + ell - g + (ell % NUM_TWO);
                    y0 = ell + 1 + (ell % NUM_TWO) - g;
                }
            }

            if (y0 >= 1 && y0 <= ell && y0 <= x0 && x0 <= ell + delta) {
                coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = b1 * k + w;
                coordinate[MULTI_BATCH_COORDINATE_S1_INDEX] = x0 + t * k;
                coordinate[MULTI_BATCH_COORDINATE_S2_INDEX] = y0 + t * k;
                return;
            }
        }
    }
    coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = -1;
    return;
}

struct BandInfo {
    int64_t k;
    int64_t m;
    int64_t n;
    int64_t p;
    int64_t q;
    int64_t b;
    int64_t b1;
    int64_t b2;
    int64_t L1;
    int64_t L2;
    int64_t L3;
    int64_t nSeg;
    int64_t R1;
    int64_t R2;
    int64_t R3;
    int64_t Rm;
    int64_t rm;
    int64_t a;

    int64_t mOffset;
    int64_t nOffset;
};

__aicore__ inline void GenBandInfo(int64_t k, int64_t m, int64_t n, int64_t p, int64_t q, int64_t b, BandInfo &bandInfo) {
    bandInfo.k = k;
    bandInfo.m = m;
    bandInfo.n = n;
    bandInfo.p = p;
    bandInfo.q = q;
    bandInfo.b = b;

    // 1. initial b1, b2
    bandInfo.b1 = b / k;
    bandInfo.b2 = b % k;
    // p+q>m的分支
    if (p + q > m) {
        // 2. lengths
        bandInfo.L1 = m - p;
        bandInfo.L2 = p + q - m;
        bandInfo.L3 = Min(m - 1, n - q);
        // 3. redefine nSeg
        bandInfo.nSeg = bandInfo.L1 + bandInfo.L2 + bandInfo.L3;
        // 4. segment sizes
        bandInfo.R1 = (p + m - 1) * bandInfo.L1 / NUM_TWO;
        bandInfo.R2 = m * bandInfo.L2;
        bandInfo.R3 = (NUM_TWO * m - 1 - bandInfo.L3) * bandInfo.L3 / NUM_TWO;
        bandInfo.Rm = bandInfo.R1 + bandInfo.R2 + bandInfo.R3;
        // 5. rm = b1 * Rm
        bandInfo.rm = bandInfo.b1 * bandInfo.Rm;
    } else {
        // p+q<=m的分支
        // 2. lengths
        bandInfo.L1 = q - 1;
        bandInfo.L2 = Min(n - q + 1, m + NUM_TWO - p - q);
        bandInfo.L3 = Max(0, Min(p + n - m - 1, p + q - NUM_TWO));
        // 3. redefine nSeg
        bandInfo.nSeg = bandInfo.L1 + bandInfo.L2 + bandInfo.L3;
        // 4. segment sizes
        bandInfo.R1 = (NUM_TWO * p - NUM_TWO + q) * bandInfo.L1 / NUM_TWO;
        bandInfo.R2 = (p + q - 1) * bandInfo.L2;
        bandInfo.R3 = (p + q - NUM_TWO) * bandInfo.L3 - (bandInfo.L3 * (bandInfo.L3 - 1)) / NUM_TWO;
        bandInfo.Rm = bandInfo.R1 + bandInfo.R2 + bandInfo.R3;
        // 5. rm = b1 * Rm
        bandInfo.rm = bandInfo.b1 * bandInfo.Rm;
    }
}

__aicore__ inline void CalBandIndex(const BandInfo &bandInfo, int64_t j, int64_t r, int64_t (&coordinate)[3])
{
    int64_t w, x, y = 0;
    coordinate[0] = -1;

    int64_t k = bandInfo.k;
    int64_t m = bandInfo.m;
    int64_t n = bandInfo.n;
    int64_t p = bandInfo.p;
    int64_t q = bandInfo.q;
    int64_t b = bandInfo.b;
    int64_t b1 = bandInfo.b1;
    int64_t b2 = bandInfo.b2;
    int64_t L1 = bandInfo.L1;
    int64_t L2 = bandInfo.L2;
    int64_t L3 = bandInfo.L3;
    int64_t nSeg = bandInfo.nSeg;
    int64_t R1 = bandInfo.R1;
    int64_t R2 = bandInfo.R2;
    int64_t R3 = bandInfo.R3;
    int64_t Rm = bandInfo.Rm;
    int64_t rm = bandInfo.rm;
    int64_t a;
    // p+q>m的分支
    if (p + q > m) {
        if (r <= rm) {
            a = r % Rm;
            w = Ceil<int64_t>(r, Rm) + b1 * (j - 1);
            if (a == 0) {
                a = Rm;
            }

            // subsegment selection
            if (a <= R1) {
                y = Ceil<int64_t>((std::sqrt(Square(NUM_TWO * p - 1) + NUM_EIGHT * a) + 1 - NUM_TWO * p), NUM_TWO);
                x = a - ((NUM_TWO * p + y - NUM_TWO) * (y - 1)) / NUM_TWO;
            } else if (a <= R1 + R2) {
                int64_t a2 = a - R1;
                y = Ceil<int64_t>(a2, m);
                x = a2 % m;
                if (x == 0) {
                    x = m;
                }
                y = y + L1;
            } else {
                int64_t a3 = a - R1 - R2;
                y = Ceil<int64_t>((NUM_TWO * m - 1 - std::sqrt(Square(NUM_TWO * m - 1) - NUM_EIGHT * a3)), NUM_TWO);
                x = m - a3 + 1 + ((NUM_TWO * m - y) * (y - 1)) / NUM_TWO;
                y = y + L1 + L2;
            }
            w = ((w - 1) % b1) * k + (w - 1) / b1 + 1;
            w = ((w - 1) / k) * k + ((y - 1 + (w - 1)) % k) + 1;
            coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = w;
            coordinate[MULTI_BATCH_COORDINATE_S1_INDEX] = x;
            coordinate[MULTI_BATCH_COORDINATE_S2_INDEX] = y;
            return;
        }

        // --- second phase: overflow rows ---
        a = r - rm;

        int64_t denseCoordinate[MULTI_BATCH_COORDINATE_SIZE];
        CalDenseIndex(k, m, n, b2, j, a, denseCoordinate);
        w = denseCoordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX];
        if (w != -1) {
            x = denseCoordinate[MULTI_BATCH_COORDINATE_S1_INDEX];
            y = denseCoordinate[MULTI_BATCH_COORDINATE_S2_INDEX];
            if (y <= m - p && x >= p + y) {
                return;
            }
            if (y > L1 + L2 && x <= y - L1 - L2) {
                return;
            }
            if (w > 0 && w < b2 + 1 && x > 0 && x < m + 1 && y > 0 && y < n + 1) {
                coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = b1 * k + w;
                coordinate[MULTI_BATCH_COORDINATE_S1_INDEX] = x;
                coordinate[MULTI_BATCH_COORDINATE_S2_INDEX] = y;
                return;
            }
        }
        return;
    }

    // p+q<=m的分支
    if (L3 == 0) {
        m = p + q + L2 - NUM_TWO;
    }

    if (r <= rm) {
        a = r % Rm;
        w = Ceil<int64_t>(r, Rm) + b1 * (j - 1);
        if (a == 0) {
            a = Rm;
        }
        
        // subsegment selection
        if (a <= R1) {
            y = Ceil<int64_t>((std::sqrt(Square(NUM_TWO * p - 1) + NUM_EIGHT * a) + 1 - NUM_TWO * p), NUM_TWO);
            x = a - ((NUM_TWO * p + y - NUM_TWO) * (y - 1)) / NUM_TWO;
        } else if (a <= R1 + R2) {
            int64_t a2 = a - R1;
            y = Ceil<int64_t>(a2, (p + q - 1));
            x = a2 % (p + q - 1) + (y - 1);
            if (x == y - 1) {
                x = (p + q - 1) + y - 1;
            }
            y = y + L1;
        } else {
            int64_t a3 = a - R1 - R2;
            y = Ceil<int64_t>((NUM_TWO * p + NUM_TWO * q - NUM_THREE - std::sqrt(Square(NUM_TWO * p + NUM_TWO * q - NUM_THREE) - NUM_EIGHT * a3)), NUM_TWO);
            x = m - a3 + 1 + ((NUM_TWO * p + NUM_TWO * q - NUM_TWO - y) * (y - 1)) / NUM_TWO;
            y = y + L1 + L2;
        }
        coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = w;
        coordinate[MULTI_BATCH_COORDINATE_S1_INDEX] = x;
        coordinate[MULTI_BATCH_COORDINATE_S2_INDEX] = y;
        return;
    }

    // --- second phase: overflow rows ---
    a = r - rm;
    int64_t seg = p + q - 1;
    int64_t a1 = Ceil<int64_t>(a, seg);
    int64_t a2 = a % seg;
    a2 = a2 == 0 ? seg : a2;

    // if no L3 or nSeg - m < 1
    if (L3 == 0 || nSeg - m < 1) {
        int64_t idx = (a1 - 1) * k + j;
        w = Ceil(idx, nSeg);
        y = idx % nSeg;
        if (y == 0) {
            y = nSeg;
        }

        x = y + a2 - q;
        if (x >= 1 && x <= m) {
            coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = w + b1 * k;
            coordinate[MULTI_BATCH_COORDINATE_S1_INDEX] = x;
            coordinate[MULTI_BATCH_COORDINATE_S2_INDEX] = y;
            return;
        }
        return;
    }

    // else L3>0 and nSeg-m >=1
    if (L3 > 0 && nSeg - m >= 1) {
        y = (a1 - 1) * k + j;
        x = y + a2 - q;
        if (x < 1) {
            coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = b;
            coordinate[MULTI_BATCH_COORDINATE_S1_INDEX] = x + m;
            coordinate[MULTI_BATCH_COORDINATE_S2_INDEX] = y + m;
            return;
        }

        w = Ceil<int64_t>(x, m);
        x = x % m;
        if (x == 0) {
            x = m;
        }
        y = x + q - a2;
        if (w == b2 && y > m) {
            return;
        }
        if (y >= 1 && y <= n) {
            coordinate[MULTI_BATCH_COORDINATE_BATCH_INDEX] = w + b1 * k;
            coordinate[MULTI_BATCH_COORDINATE_S1_INDEX] = x;
            coordinate[MULTI_BATCH_COORDINATE_S2_INDEX] = y;
            return;
        }
        return;
    }
    return;
}
}

#endif // _FLASH_ATTENTION_SCORE_GRAD_DETER_H_