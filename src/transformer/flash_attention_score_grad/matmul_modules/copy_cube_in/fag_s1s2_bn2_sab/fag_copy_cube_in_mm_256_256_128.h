/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fag_copy_cube_in_mm_256_256_128.h
 * \brief
 */

#ifndef FAG_COPY_CUBE_IN_MM_256_256_128_KERNEL_H_
#define FAG_COPY_CUBE_IN_MM_256_256_128_KERNEL_H_

namespace Gemm {
namespace Impl {
namespace Detail {
using namespace AscendC;

template<typename IMPL, class INPUT_TYPE, const auto &MM_CFG>
class T12FagCopyCubeIn : public FagCopyCubeIn<IMPL, INPUT_TYPE, MM_CFG> {
    MATMUL_USE_MODULE(Context);
    MATMUL_USE_MODULE_ON(CubeInBuffer, INPUT_TYPE::TAG);
    MATMUL_USE_MODULE_ON(CopyCubeInParams, INPUT_TYPE::TAG);
    MATMUL_USE_MODULE_ON(DataCopyUtils, INPUT_TYPE::TAG);
    MATMUL_USE_MODULE_ON(MatmulTensorInfo, INPUT_TYPE::TAG);
    MATMUL_USE_MODULE(MatmulUserDefineInfo);

    using TransT = typename INPUT_TYPE::TRANS_T;
    using SrcT = typename INPUT_TYPE::T;

public:
    using InputType = INPUT_TYPE;
    using BASE_MODULE = FagCopyCubeIn<IMPL, INPUT_TYPE, MM_CFG>;
    inline __aicore__ T12FagCopyCubeIn() = default;
    inline __aicore__ ~T12FagCopyCubeIn() = default;

    __aicore__ inline LocalTensor<TransT> LoadData(int curRow, int curCol, int tileHeight, int tileWidth)
    {
        this->InitLoadDataParams(curRow, curCol, tileHeight, tileWidth);

        uint8_t tscmIndex = TEMP_INDEX_0;
        if constexpr (INPUT_TYPE::TAG == InputTypeTag::A) {
            tscmIndex = MM_BUFFER_TABLE_A[this->mmIdx][this->pingPongIdx]; // 获取buffer索引
        }
        if constexpr (INPUT_TYPE::TAG == InputTypeTag::B) {
            tscmIndex = MM_BUFFER_TABLE_B[this->mmIdx][this->pingPongIdx];
        }

        // mm-dyv mm-qk A矩阵处理
        if constexpr (INPUT_TYPE::TAG == InputTypeTag::A) {
            if (this->mmIdx <= 1) {
                MATMUL_MODULE(Context)->tscmIndexA = tscmIndex;
                // dyv/q是个大single块矩阵，直到最后一个A块结束且最后一个B结束，矩阵生命周期结束
                MATMUL_MODULE(Context)->needAllocA = MATMUL_MODULE(Context)->isFirstBaseBlockA &&
                                                     MATMUL_MODULE(Context)->isFirstBaseBlockB;

                // single块内的base块复用, 需在搬运之前判断是否命中cache
                if (this->posL1 < tscmGlobal[tscmIndex].cacheSize) {
                    MATMUL_MODULE(Context)->CurrentTensorA.SetAddr(tscmGlobal[tscmIndex].srcAddr);
                    return MATMUL_MODULE(Context)->CurrentTensorA[this->posL1 * this->baseBlockSize];
                }

                if (MATMUL_MODULE(Context)->needAllocA) {
                    MATMUL_MODULE(Context)->CurrentTensorA = MATMUL_MODULE(CubeInBuffer)->AllocTensor(this->posL1);
                } else {
                    LocalTensor<TransT> aL1;
                    aL1.SetAddr(tscmGlobal[tscmIndex].srcAddr);
                    MATMUL_MODULE(Context)->CurrentTensorA = aL1[this->posL1 * this->baseBlockSize];
                }

                MATMUL_MODULE(DataCopyUtils)->CopyTileToCube(MATMUL_MODULE(Context)->CurrentTensorA, curRow, curCol,
                    tileHeight, tileWidth);

                if (this->posL1 == 0) {
                    tscmGlobal[tscmIndex].srcAddr = MATMUL_MODULE(Context)->CurrentTensorA.address_;
                }
                tscmGlobal[tscmIndex].cacheSize++; // 每搬运一块，对应buffer缓存加1

                tscmGlobal[tscmIndex].localQue.EnQue(MATMUL_MODULE(Context)->CurrentTensorA);
                tscmGlobal[tscmIndex].localQue.DeQue<TransT>();

                return MATMUL_MODULE(Context)->CurrentTensorA;
            }
        }

        // mm-dyv mm-qk B矩阵处理
        if constexpr (INPUT_TYPE::TAG == InputTypeTag::B) {
            if (this->mmIdx == T12_MM_DYV_INDEX) {
                // A的Free是在B结束后完成的，只有在B阶段才能确定是否是最后一块
                MATMUL_MODULE(Context)->needFreeA = MATMUL_MODULE(Context)->isLastBaseBlockA &&
                    MATMUL_MODULE(Context)->isLastBaseBlockB;
                tscmGlobal[tscmIndex].cacheSize = 0;
                MATMUL_MODULE(Context)->tscmIndexB = tscmIndex;
                MATMUL_MODULE(Context)->needFreeB = true;
                MATMUL_MODULE(Context)->CurrentTensorB = tscmGlobal[tscmIndex].localQue.template AllocTensor<TransT>();
                MATMUL_MODULE(DataCopyUtils)->CopyTileToCube(MATMUL_MODULE(Context)->CurrentTensorB, curRow, curCol,
                    tileHeight, tileWidth);
                tscmGlobal[tscmIndex].srcAddr = MATMUL_MODULE(Context)->CurrentTensorB.address_;
                tscmGlobal[tscmIndex].localQue.EnQue(MATMUL_MODULE(Context)->CurrentTensorB);
                tscmGlobal[tscmIndex].localQue.DeQue<TransT>();
                return MATMUL_MODULE(Context)->CurrentTensorB;
            }

            if (this->mmIdx == T12_MM_QK_INDEX) {  // 1
                // A的Free是在B结束后完成的，只有在B阶段才能确定是否是最后一块
                MATMUL_MODULE(Context)->needFreeA = MATMUL_MODULE(Context)->isLastBaseBlockA &&
                    MATMUL_MODULE(Context)->isLastBaseBlockB;
                MATMUL_MODULE(Context)->tscmIndexB = tscmIndex;
                // k是个大single块矩阵，k矩阵在q矩阵的M方向循环内一直复用，直到最后一个A块结束且最后一个B结束，k矩阵生命周期结束
                MATMUL_MODULE(Context)->needAllocB = MATMUL_MODULE(Context)->isFirstBaseBlockB &&
                    MATMUL_MODULE(Context)->isFirstBaseBlockA;
                MATMUL_MODULE(Context)->needFreeB = MATMUL_MODULE(Context)->isLastBaseBlockB &&
                    MATMUL_MODULE(Context)->isLastBaseBlockA;

                // single块内的base块复用, 需在搬运之前判断是否命中cache
                if (this->posL1 < tscmGlobal[tscmIndex].cacheSize) {
                    MATMUL_MODULE(Context)->CurrentTensorB.SetAddr(tscmGlobal[tscmIndex].srcAddr);
                    return MATMUL_MODULE(Context)->CurrentTensorB[this->posL1 * this->baseBlockSize];
                }

                if (MATMUL_MODULE(Context)->needAllocB) {
                    MATMUL_MODULE(Context)->CurrentTensorB = MATMUL_MODULE(CubeInBuffer)->AllocTensor(this->posL1);
                } else {
                    LocalTensor<TransT> bL1;
                    bL1.SetAddr(tscmGlobal[tscmIndex].srcAddr);
                    MATMUL_MODULE(Context)->CurrentTensorB = bL1[this->posL1 * this->baseBlockSize];
                }

                MATMUL_MODULE(DataCopyUtils)->CopyTileToCube(MATMUL_MODULE(Context)->CurrentTensorB, curRow, curCol,
                    tileHeight, tileWidth);

                if (this->posL1 == 0) {
                    tscmGlobal[tscmIndex].srcAddr = MATMUL_MODULE(Context)->CurrentTensorB.address_;
                }
                tscmGlobal[tscmIndex].cacheSize++; // 每搬运一块，对应buffer缓存加1
                tscmGlobal[tscmIndex].localQue.EnQue(MATMUL_MODULE(Context)->CurrentTensorB);
                tscmGlobal[tscmIndex].localQue.DeQue<TransT>();

                return MATMUL_MODULE(Context)->CurrentTensorB;
            }
        }

        // mm-dq/k/v A矩阵处理
        if constexpr (INPUT_TYPE::TAG == InputTypeTag::A) {
            if (this->mmIdx == T12_MM_DQ_INDEX) { // 2
                // dsScm pScm，使用tempBuf
                // A矩阵是S1*s2，会切K，单个tempBuf不存在复用
                tscmGlobal[tscmIndex].cacheSize = 0;
                MATMUL_MODULE(Context)->needFreeA = true;
                MATMUL_MODULE(Context)->tscmIndexA = tscmIndex;
                MATMUL_MODULE(Context)->CurrentTensorA = tscmGlobal[tscmIndex].localQue.template AllocTensor<TransT>();
                MATMUL_MODULE(DataCopyUtils)->CopyTileToCube(MATMUL_MODULE(Context)->CurrentTensorA, curRow, curCol,
                    tileHeight, tileWidth);

                tscmGlobal[tscmIndex].localQue.EnQue(MATMUL_MODULE(Context)->CurrentTensorA);
                tscmGlobal[tscmIndex].localQue.DeQue<TransT>();
                return MATMUL_MODULE(Context)->CurrentTensorA;
            }

            // mm-dk/dv的A矩阵使用tempBuf0+K_PING pingpong使用
            if (this->mmIdx == MM_DK_INDEX || this->mmIdx == T12_MM_DV_INDEX) {
                // dsScm pScm，使用tempBuf
                // A矩阵是S1*s2，会切K，单个tempBuf不存在复用
                MATMUL_MODULE(Context)->needFreeA = true;

                // K_BUFFER在做完mm-dq后可以释放，使用tempBuf0/K_BUFFER pingpong使用
                if (tscmGlobal[TEMP_INDEX_0].cacheSize > 0) {
                    tscmIndex = this->pingPongIdx == 0 ? K_PING : K_PONG; // tempBuf0已被占用，使用K_PING/K_PONG
                    tscmGlobal[TEMP_INDEX_0].cacheSize = 0;
                } else if (tscmGlobal[K_PING].cacheSize > 0) {
                    tscmIndex = TEMP_INDEX_0; // K_PING已被占用，使用tempBuf0
                    tscmGlobal[K_PING].cacheSize = 0;
                } else if (tscmGlobal[K_PONG].cacheSize > 0) {
                    tscmIndex = TEMP_INDEX_0; // K_PONG已被占用，使用tempBuf0
                    tscmGlobal[K_PONG].cacheSize = 0;
                }

                MATMUL_MODULE(Context)->tscmIndexA = tscmIndex;
                MATMUL_MODULE(Context)->CurrentTensorA = tscmGlobal[tscmIndex].localQue.template AllocTensor<TransT>();
                MATMUL_MODULE(DataCopyUtils)->CopyTileToCube(MATMUL_MODULE(Context)->CurrentTensorA, curRow, curCol,
                    tileHeight, tileWidth);

                tscmGlobal[tscmIndex].cacheSize++; // 每搬运一块，对应buffer缓存加1
                tscmGlobal[tscmIndex].localQue.EnQue(MATMUL_MODULE(Context)->CurrentTensorA);
                tscmGlobal[tscmIndex].localQue.DeQue<TransT>();
                return MATMUL_MODULE(Context)->CurrentTensorA;
            }
        }

        // mm-dq/k/v B矩阵处理, 右矩阵复用mm-dyv/qk搬运到L1中的数据
        if constexpr (INPUT_TYPE::TAG == InputTypeTag::B) {
            bool tmpAllocB = MATMUL_MODULE(Context)->isFirstBaseBlockB && MATMUL_MODULE(Context)->isFirstBaseBlockA;
            bool tmpFreeB = MATMUL_MODULE(Context)->isLastBaseBlockB && MATMUL_MODULE(Context)->isLastBaseBlockA;
            if (this->mmIdx == T12_MM_DQ_INDEX) { // mm-dq  2
                MATMUL_MODULE(Context)->tscmIndexB = tscmIndex;
                MATMUL_MODULE(Context)->needAllocB = tmpAllocB;
                MATMUL_MODULE(Context)->needFreeB = tmpFreeB;

                // IterK优先，mm-qk的key发生转置，需要对posL1也进行转置
                int32_t posL1Trans = MATMUL_MODULE(CubeInBuffer)->GetTransIterIndex(curRow, curCol);
                if (MATMUL_MODULE(Context)->needAllocB) {
                    MATMUL_MODULE(Context)->CurrentTensorB = MATMUL_MODULE(CubeInBuffer)->AllocTensor(posL1Trans);
                    tscmGlobal[tscmIndex].srcAddr = MATMUL_MODULE(Context)->CurrentTensorB.address_;
                } else {
                    LocalTensor<TransT> bL1;
                    bL1.SetAddr(tscmGlobal[tscmIndex].srcAddr);
                    MATMUL_MODULE(Context)->CurrentTensorB = bL1[posL1Trans * this->baseBlockSize];
                }
            } else if (this->mmIdx == MM_DK_INDEX) { // mm-dk
                MATMUL_MODULE(Context)->tscmIndexB = tscmIndex;
                MATMUL_MODULE(Context)->needAllocB = tmpAllocB;
                MATMUL_MODULE(Context)->needFreeB = tmpFreeB;

                if (MATMUL_MODULE(Context)->needAllocB) {
                    MATMUL_MODULE(Context)->CurrentTensorB = MATMUL_MODULE(CubeInBuffer)->AllocTensor(this->posL1);
                    tscmGlobal[tscmIndex].srcAddr = MATMUL_MODULE(Context)->CurrentTensorB.address_;
                } else {
                    LocalTensor<TransT> bL1;
                    bL1.SetAddr(tscmGlobal[tscmIndex].srcAddr);
                    MATMUL_MODULE(Context)->CurrentTensorB = bL1[this->posL1 * this->baseBlockSize];
                }
            } else if (this->mmIdx == T12_MM_DV_INDEX) {// mm-dv
                MATMUL_MODULE(Context)->tscmIndexB = tscmIndex;
                MATMUL_MODULE(Context)->needAllocB = tmpAllocB;
                MATMUL_MODULE(Context)->needFreeB = tmpFreeB;

                if (MATMUL_MODULE(Context)->needAllocB) {
                    MATMUL_MODULE(Context)->CurrentTensorB = MATMUL_MODULE(CubeInBuffer)->AllocTensor(this->posL1);
                    tscmGlobal[tscmIndex].srcAddr = MATMUL_MODULE(Context)->CurrentTensorB.address_;
                } else {
                    LocalTensor<TransT> bL1;
                    bL1.SetAddr(tscmGlobal[tscmIndex].srcAddr);
                    MATMUL_MODULE(Context)->CurrentTensorB = bL1[this->posL1 * this->baseBlockSize];
                }
            }
            return MATMUL_MODULE(Context)->CurrentTensorB;
        }
        return NULL_TENSOR<TransT>;
    }
};
}
}
}
#endif // FAG_COPY_CUBE_IN_MM_256_256_128_KERNEL_H_
