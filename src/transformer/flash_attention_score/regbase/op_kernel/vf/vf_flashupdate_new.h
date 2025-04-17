/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file vf_flashupdate_new.h
 * \brief
 */
#ifndef MY_FLASH_UPDATE_NEW_INTERFACE_H
#define MY_FLASH_UPDATE_NEW_INTERFACE_H

#include "kernel_tensor.h"

namespace AscendC {
#ifndef __CCE_KT_TEST__
constexpr uint16_t REDUCE_SIZE = 1;
/* **************************************************************************************************
 * FlashUpdate, fp32
 * ************************************************************************************************* */
template <typename T, typename INPUT_T, typename OUTPUT_T, uint16_t srcD, uint16_t reduceSize, bool isUpdatePre>
__aicore__ inline void FlashUpdateBasic(const LocalTensor<T>& dstTensor, const LocalTensor<T>& curTensor,
    const LocalTensor<T>& preTensor, const LocalTensor<T>& expMaxTensor, const uint16_t m, const uint16_t d,
    const float deSCaleVValue, const float deSCalePreVValue)
{
    __ubuf__ float * dstUb = (__ubuf__ T*)dstTensor.GetPhyAddr();
    __ubuf__ float * curUb = (__ubuf__ T*)curTensor.GetPhyAddr();
    __ubuf__ float * preUb = (__ubuf__ T*)preTensor.GetPhyAddr();
    __ubuf__ float * expMaxUb = (__ubuf__ T*)expMaxTensor.GetPhyAddr();

    constexpr uint16_t floatRepSize = 64;
    constexpr uint16_t dLoops = srcD / floatRepSize;

    __VEC_SCOPE__
    {
        RegTensor<float> vreg_exp_max;
        RegTensor<float> vreg_input_pre;
        RegTensor<float> vreg_input_cur;
        RegTensor<float> vreg_mul;
        RegTensor<float> vreg_add;

        MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();

        // dstTensor = preTensor * expMaxTensor + curTensor
        for (uint16_t i = 0; i < m; ++i) {
            DataCopy<T, MicroAPI::LoadDist::DIST_BRC_B32>(vreg_exp_max, expMaxUb + i * reduceSize);  // [m,8]

            for (uint16_t j = 0; j < dLoops; ++j) {
                DataCopy(vreg_input_pre, preUb + i * d + j * floatRepSize);
                DataCopy(vreg_input_cur, curUb + i * d + j * floatRepSize);

                Mul(vreg_mul, vreg_exp_max, vreg_input_pre, preg_all);
                if constexpr (IsSameType<INPUT_T, float8_e5m2_t>::value ||
                              IsSameType<INPUT_T, float8_e4m3_t>::value ||
                              IsSameType<INPUT_T, hifloat8_t>::value) {
                    Muls(vreg_input_cur, vreg_input_cur, deSCaleVValue, preg_all);
                    if constexpr (isUpdatePre) {
                        Muls(vreg_mul, vreg_mul, deSCalePreVValue, preg_all);
                    }
                }
                Add(vreg_add, vreg_mul, vreg_input_cur, preg_all);
                DataCopy<T, MicroAPI::StoreDist::DIST_NORM_B32>(
                    (__ubuf__ T *&)dstUb + i * d + j * floatRepSize, vreg_add, preg_all);
            }
        }
    }
}

template <typename T, typename INPUT_T, typename OUTPUT_T, uint16_t reduceSize, bool isUpdatePre>
__aicore__ inline void FlashUpdateGeneral(const LocalTensor<T>& dstTensor, const LocalTensor<T>& curTensor,
    const LocalTensor<T>& preTensor, const LocalTensor<T>& expMaxTensor, const uint16_t m, const uint16_t d,
    const float deSCaleVValue, const float deSCalePreVValue)
{
    __ubuf__ float * dstUb = (__ubuf__ T*)dstTensor.GetPhyAddr();
    __ubuf__ float * curUb = (__ubuf__ T*)curTensor.GetPhyAddr();
    __ubuf__ float * preUb = (__ubuf__ T*)preTensor.GetPhyAddr();
    __ubuf__ float * expMaxUb = (__ubuf__ T*)expMaxTensor.GetPhyAddr();

    constexpr uint16_t floatRepSize = 64;
    const uint16_t dLoops = d / floatRepSize;
    const uint16_t tailD = d % floatRepSize;
    uint32_t pltTailD = static_cast<uint32_t>(tailD);

    uint16_t hasTail = 0;
    if (tailD > 0) {
        hasTail = 1;
    }

    __VEC_SCOPE__
    {
        RegTensor<float> vreg_exp_max;
        RegTensor<float> vreg_input_pre;
        RegTensor<float> vreg_input_cur;
        RegTensor<float> vreg_mul;
        RegTensor<float> vreg_add;

        MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg_tail_d = UpdateMask<float>(pltTailD);

        // dstTensor = preTensor * expMaxTensor + curTensor
        for (uint16_t i = 0; i < m; ++i) {
            DataCopy<T, MicroAPI::LoadDist::DIST_BRC_B32>(vreg_exp_max, expMaxUb + i * reduceSize);  // [m,8]

            for (uint16_t j = 0; j < dLoops; ++j) {
                DataCopy(vreg_input_pre, preUb + i * d + j * floatRepSize);
                DataCopy(vreg_input_cur, curUb + i * d + j * floatRepSize);

                Mul(vreg_mul, vreg_exp_max, vreg_input_pre, preg_all);
                if constexpr (IsSameType<INPUT_T, float8_e5m2_t>::value ||
                              IsSameType<INPUT_T, float8_e4m3_t>::value ||
                              IsSameType<INPUT_T, hifloat8_t>::value) {
                    Muls(vreg_input_cur, vreg_input_cur, deSCaleVValue, preg_all);
                    if constexpr (isUpdatePre) {
                        Muls(vreg_mul, vreg_mul, deSCalePreVValue, preg_all);
                    }
                }
                Add(vreg_add, vreg_mul, vreg_input_cur, preg_all);
                DataCopy<T, MicroAPI::StoreDist::DIST_NORM_B32>(
                    (__ubuf__ T *&)dstUb + i * d + j * floatRepSize, vreg_add, preg_all);
            }
            for (uint16_t t = 0; t < hasTail; ++t) {
                DataCopy(vreg_input_pre, preUb + i * d + dLoops * floatRepSize);
                DataCopy(vreg_input_cur, curUb + i * d + dLoops * floatRepSize);

                Mul(vreg_mul, vreg_exp_max, vreg_input_pre, preg_tail_d);
                if constexpr (IsSameType<INPUT_T, float8_e5m2_t>::value ||
                              IsSameType<INPUT_T, float8_e4m3_t>::value ||
                              IsSameType<INPUT_T, hifloat8_t>::value) {
                    Muls(vreg_input_cur, vreg_input_cur, deSCaleVValue, preg_all);
                    if constexpr (isUpdatePre) {
                        Muls(vreg_mul, vreg_mul, deSCalePreVValue, preg_all);
                    }
                }
                Add(vreg_add, vreg_mul, vreg_input_cur, preg_tail_d);

                DataCopy<T, MicroAPI::StoreDist::DIST_NORM_B32>(
                    (__ubuf__ T *&)dstUb + i * d + dLoops * floatRepSize, vreg_add, preg_tail_d);
            }
        }
    }
}

/*
 * @ingroup FlashUpdate
 * @brief compute, dstTensor = preTensor * expMaxTensor + curTensor
 * @param [out] dstTensor, output LocalTensor
 * @param [in] curTensor, input LocalTensor
 * @param [in] preTensor, input LocalTensor
 * @param [in] expMaxTensor, input LocalTensor
 * @param [in] m, input rows
 * @param [in] d, input colums, should be 32 bytes aligned
 */
template <typename T, typename INPUT_T, typename OUTPUT_T, uint16_t srcD, bool isUpdatePre>
__aicore__ inline void FlashUpdateNew(const LocalTensor<T>& dstTensor, const LocalTensor<T>& curTensor,
    const LocalTensor<T>& preTensor, const LocalTensor<T>& expMaxTensor, const uint16_t m, const uint16_t d,
    const float deSCaleVValue, const float deSCalePreVValue)
{
    static_assert(IsSameType<T, float>::value, "VF FlashUpdate, T must be float");

    constexpr uint16_t floatRepSize = 64;
    if constexpr(srcD % floatRepSize == 0) {
        FlashUpdateBasic<T, INPUT_T, OUTPUT_T, srcD, REDUCE_SIZE, isUpdatePre>(dstTensor, curTensor, preTensor, expMaxTensor, m, d,
        deSCaleVValue, deSCalePreVValue);
    } else {

        FlashUpdateGeneral<T, INPUT_T, OUTPUT_T, REDUCE_SIZE, isUpdatePre>(dstTensor, curTensor, preTensor, expMaxTensor, m, d,
        deSCaleVValue, deSCalePreVValue);
    }
}


template <typename T, typename INPUT_T, typename OUTPUT_T, uint16_t srcD, uint16_t reduceSize, bool isUpdatePre>
__aicore__ inline void FlashUpdateLastBasic(const LocalTensor<T>& dstTensor,
    const LocalTensor<T>& curTensor, const LocalTensor<T>& preTensor,
    const LocalTensor<T>& expMaxTensor, const LocalTensor<T>& expSumTensor,
    const uint16_t m, const uint16_t d, const float deSCaleVValue, const float deSCalePreVValue)
{
    __ubuf__ float * dstUb = (__ubuf__ T*)dstTensor.GetPhyAddr();
    __ubuf__ float * curUb = (__ubuf__ T*)curTensor.GetPhyAddr();
    __ubuf__ float * preUb = (__ubuf__ T*)preTensor.GetPhyAddr();
    __ubuf__ float * expMaxUb = (__ubuf__ T*)expMaxTensor.GetPhyAddr();
    __ubuf__ float * expSumUb = (__ubuf__ T*)expSumTensor.GetPhyAddr();

    constexpr uint16_t floatRepSize = 64;
    constexpr uint16_t dLoops = srcD / floatRepSize;

    __VEC_SCOPE__
    {
        RegTensor<float> vreg_exp_max;
        RegTensor<float> vreg_input_pre;
        RegTensor<float> vreg_input_cur;
        RegTensor<float> vreg_mul;
        RegTensor<float> vreg_add;
        RegTensor<float> vreg_div;
        RegTensor<half> vreg_cast;
        RegTensor<float> vreg_exp_sum;

        MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();

        for (uint16_t i = 0; i < m; ++i) {
            DataCopy<T, MicroAPI::LoadDist::DIST_BRC_B32>(vreg_exp_max, expMaxUb + i * reduceSize);
            DataCopy<T, MicroAPI::LoadDist::DIST_BRC_B32>(vreg_exp_sum, expSumUb + i * reduceSize);
            for (uint16_t j = 0; j < dLoops; ++j) {
                DataCopy(vreg_input_pre, preUb + i * d + j * floatRepSize);
                DataCopy(vreg_input_cur, curUb + i * d + j * floatRepSize);

                Mul(vreg_mul, vreg_exp_max, vreg_input_pre, preg_all);
                if constexpr (IsSameType<INPUT_T, float8_e5m2_t>::value ||
                              IsSameType<INPUT_T, float8_e4m3_t>::value ||
                              IsSameType<INPUT_T, hifloat8_t>::value) {
                    Muls(vreg_input_cur, vreg_input_cur, deSCaleVValue, preg_all);
                    if constexpr (isUpdatePre) {
                        Muls(vreg_mul, vreg_mul, deSCalePreVValue, preg_all);
                    }
                }
                Add(vreg_add, vreg_mul, vreg_input_cur, preg_all);
                Div(vreg_div, vreg_add, vreg_exp_sum, preg_all);

                DataCopy<T, MicroAPI::StoreDist::DIST_NORM_B32>(
                    (__ubuf__ T *&)dstUb + i * d + j * floatRepSize, vreg_div, preg_all);
            }
        }
    }
}

template <typename T, typename INPUT_T, typename OUTPUT_T, uint16_t reduceSize, bool isUpdatePre>
__aicore__ inline void FlashUpdateLastGeneral(const LocalTensor<T>& dstTensor,
    const LocalTensor<T>& curTensor, const LocalTensor<T>& preTensor,
    const LocalTensor<T>& expMaxTensor, const LocalTensor<T>& expSumTensor,
    const uint16_t m, const uint16_t d, const float deSCaleVValue, const float deSCalePreVValue)
{
    __ubuf__ float * dstUb = (__ubuf__ T*)dstTensor.GetPhyAddr();
    __ubuf__ float * curUb = (__ubuf__ T*)curTensor.GetPhyAddr();
    __ubuf__ float * preUb = (__ubuf__ T*)preTensor.GetPhyAddr();
    __ubuf__ float * expMaxUb = (__ubuf__ T*)expMaxTensor.GetPhyAddr();
    __ubuf__ float * expSumUb = (__ubuf__ T*)expSumTensor.GetPhyAddr();

    constexpr uint16_t floatRepSize = 64;
    uint16_t dLoops = d / floatRepSize;
    uint16_t tailD = d % floatRepSize;
    uint32_t pltTailD = tailD;

    uint16_t hasTail = 0;
    if (tailD > 0) {
        hasTail = 1;
    }

    __VEC_SCOPE__
    {
        RegTensor<float> vreg_exp_max;
        RegTensor<float> vreg_input_pre;
        RegTensor<float> vreg_input_cur;
        RegTensor<float> vreg_mul;
        RegTensor<float> vreg_add;
        RegTensor<float> vreg_div;
        RegTensor<half> vreg_cast;
        RegTensor<float> vreg_exp_sum;

        MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg_tail_d = UpdateMask<float>(pltTailD);

        for (uint16_t i = 0; i < m; ++i) {
            DataCopy<T, MicroAPI::LoadDist::DIST_BRC_B32>(vreg_exp_max, expMaxUb + i * reduceSize);
            DataCopy<T, MicroAPI::LoadDist::DIST_BRC_B32>(vreg_exp_sum, expSumUb + i * reduceSize);
            for (uint16_t j = 0; j < dLoops; ++j) {
                DataCopy(vreg_input_pre, preUb + i * d + j * floatRepSize);
                DataCopy(vreg_input_cur, curUb + i * d + j * floatRepSize);

                Mul(vreg_mul, vreg_exp_max, vreg_input_pre, preg_all);
                if constexpr (IsSameType<INPUT_T, float8_e5m2_t>::value ||
                              IsSameType<INPUT_T, float8_e4m3_t>::value ||
                              IsSameType<INPUT_T, hifloat8_t>::value) {
                    Muls(vreg_input_cur, vreg_input_cur, deSCaleVValue, preg_all);
                    if constexpr (isUpdatePre) {
                        Muls(vreg_mul, vreg_mul, deSCalePreVValue, preg_all);
                    }
                }
                Add(vreg_add, vreg_mul, vreg_input_cur, preg_all);
                Div(vreg_div, vreg_add, vreg_exp_sum, preg_all);

                DataCopy<T, MicroAPI::StoreDist::DIST_NORM_B32>(
                    (__ubuf__ T *&)dstUb + i * d + j * floatRepSize, vreg_div, preg_all);
            }

            for (uint16_t t = 0; t < hasTail; ++t) {
                DataCopy(vreg_input_pre, preUb + i * d + dLoops * floatRepSize);
                DataCopy(vreg_input_cur, curUb + i * d + dLoops * floatRepSize);    
                Mul(vreg_mul, vreg_exp_max, vreg_input_pre, preg_tail_d);
                if constexpr (IsSameType<INPUT_T, float8_e5m2_t>::value ||
                              IsSameType<INPUT_T, float8_e4m3_t>::value ||
                              IsSameType<INPUT_T, hifloat8_t>::value) {
                    Muls(vreg_input_cur, vreg_input_cur, deSCaleVValue, preg_all);
                    if constexpr (isUpdatePre) {
                        Muls(vreg_mul, vreg_mul, deSCalePreVValue, preg_all);
                    }
                } 
                Add(vreg_add, vreg_mul, vreg_input_cur, preg_tail_d);
                Div(vreg_div, vreg_add, vreg_exp_sum, preg_tail_d);

                DataCopy<T, MicroAPI::StoreDist::DIST_NORM_B32>(
                    (__ubuf__ T *&)dstUb + i * d + dLoops * floatRepSize, vreg_div, preg_tail_d);
            }
        }
    }
}

/*
 * @ingroup FlashUpdateLast
 * @brief compute, dstTensor = (preTensor * expMaxTensor + curTensor) / expSumTensor
 * @param [out] dstTensor, output LocalTensor
 * @param [in] curTensor, input LocalTensor
 * @param [in] preTensor, input LocalTensor
 * @param [in] expMaxTensor, input LocalTensor
 * @param [in] expSumTensor, input LocalTensor
 * @param [in] m, input rows
 * @param [in] d, input colums, 32 bytes align
 */
template <typename T, typename INPUT_T, typename OUTPUT_T, uint16_t srcD, bool isUpdatePre>
__aicore__ inline void FlashUpdateLastNew(const LocalTensor<T>& dstTensor,
    const LocalTensor<T>& curTensor, const LocalTensor<T>& preTensor,
    const LocalTensor<T>& expMaxTensor, const LocalTensor<T>& expSumTensor,
    uint16_t m, uint16_t d, const float deSCaleVValue, const float deSCalePreVValue)
{
    static_assert(IsSameType<T, float>::value, "VF FlashUpdateLast, T must be float");

    constexpr uint16_t floatRepSize = 64;
    if constexpr(srcD % floatRepSize == 0) {
        FlashUpdateLastBasic<T, INPUT_T, OUTPUT_T, srcD, REDUCE_SIZE, isUpdatePre>(
            dstTensor, curTensor, preTensor, expMaxTensor, expSumTensor, m, d, deSCaleVValue, deSCalePreVValue);
    } else {
        FlashUpdateLastGeneral<T, INPUT_T, OUTPUT_T, REDUCE_SIZE, isUpdatePre>(
            dstTensor, curTensor, preTensor, expMaxTensor, expSumTensor, m, d, deSCaleVValue, deSCalePreVValue);
    }
}

// dstTensor = curTensor / expSumTensor, curTensor: [64,128], expSumTensor: [64,8]
template <typename T, typename INPUT_T, typename OUTPUT_T, uint32_t srcD>
__aicore__ inline void LastDivNew(const LocalTensor<T>& dstTensor, const LocalTensor<T>& curTensor,
                                  const LocalTensor<T>& expSumTensor, const uint16_t m, const uint16_t d,
                                  const float deSCaleVValue)
{
    __ubuf__ float * dstUb = (__ubuf__ T*)dstTensor.GetPhyAddr();
    __ubuf__ float * curUb = (__ubuf__ T*)curTensor.GetPhyAddr();
    __ubuf__ float * expSumUb = (__ubuf__ T*)expSumTensor.GetPhyAddr();

    constexpr uint16_t floatRepSize = 64;
    uint16_t dLoops = d >> 6;

    __VEC_SCOPE__
    {
        RegTensor<float> vreg_input_cur;
        RegTensor<float> vreg_div;
        RegTensor<float> vreg_exp_sum;
        MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t i = 0; i < m; ++i) {
            uint32_t sreg_init = d;
            DataCopy<T, MicroAPI::LoadDist::DIST_BRC_B32>(vreg_exp_sum, expSumUb + i * REDUCE_SIZE);
            for (uint16_t j = 0; j < dLoops; ++j) {
                MaskReg preg_update = UpdateMask<float>(sreg_init);

                DataCopy(vreg_input_cur, curUb + i * d + j * floatRepSize);
                if constexpr (IsSameType<INPUT_T, float8_e5m2_t>::value ||
                              IsSameType<INPUT_T, float8_e4m3_t>::value ||
                              IsSameType<INPUT_T, hifloat8_t>::value) {
                    Muls(vreg_input_cur, vreg_input_cur, deSCaleVValue, preg_all);
                }
                Div(vreg_div, vreg_input_cur, vreg_exp_sum, preg_update);
                DataCopy<T, MicroAPI::StoreDist::DIST_NORM_B32>(
                    (__ubuf__ T *&)dstUb + i * d + j * floatRepSize, vreg_div, preg_update);
            }
        }
    }
}

template <typename T, uint32_t srcD>
__aicore__ inline void InvalidLineUpdate(const LocalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor,
                                         const LocalTensor<T>& maxTensor, const uint16_t m, const uint16_t d,
                                         const T minValue, const T invalidValue)
{
    __ubuf__ T * dstUb = (__ubuf__ T*)dstTensor.GetPhyAddr();
    __ubuf__ T * srcUb = (__ubuf__ T*)srcTensor.GetPhyAddr();
    __ubuf__ T * maxUb = (__ubuf__ T*)maxTensor.GetPhyAddr();

    constexpr uint16_t floatRepSize = 64;
    uint16_t dLoops = d >> 6;

    __VEC_SCOPE__
    {
        RegTensor<float> vreg_invalid_value;
        RegTensor<float> vreg_max;
        RegTensor<float> vreg_input;
        RegTensor<float> vreg_input_brc;

        MaskReg preg_all = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg_compare;

        Duplicate(vreg_invalid_value, invalidValue);
        for (uint16_t i = 0; i < m; ++i) {
            DataCopy<T, MicroAPI::LoadDist::DIST_BRC_B32>(vreg_max, maxUb + i);
            CompareScalar<T, CMPMODE::EQ>(preg_compare, vreg_max, minValue, preg_all);
            for (uint16_t j = 0; j < dLoops; ++j) {
                DataCopy(vreg_input, srcUb + i * d + j * floatRepSize);
                Select(vreg_input_brc, vreg_invalid_value, vreg_input, preg_compare);
                DataCopy<T, MicroAPI::StoreDist::DIST_NORM_B32>(
                    (__ubuf__ T *&)dstUb + i * d + j * floatRepSize, vreg_input_brc, preg_all);
            }
        }
    }
}
#else
template <typename T, typename INPUT_T, typename OUTPUT_T, uint16_t srcD, uint16_t reduceSize, bool isUpdatePre>
__aicore__ inline void FlashUpdateBasic(const LocalTensor<T>& dstTensor, const LocalTensor<T>& curTensor,
                                        const LocalTensor<T>& preTensor, const LocalTensor<T>& expMaxTensor,
                                        const uint16_t m, const uint16_t d, const float deSCaleVValue,
                                          const float deSCalePreVValue)
{
}

template <typename T, typename INPUT_T, typename OUTPUT_T, uint16_t reduceSize, bool isUpdatePre>
__aicore__ inline void FlashUpdateGeneral(const LocalTensor<T>& dstTensor, const LocalTensor<T>& curTensor,
                                          const LocalTensor<T>& preTensor, const LocalTensor<T>& expMaxTensor,
                                          const uint16_t m, const uint16_t d, const float deSCaleVValue,
                                          const float deSCalePreVValue)
{
}

template <typename T, typename INPUT_T, typename OUTPUT_T, uint16_t srcD, bool isUpdatePre>
__aicore__ inline void FlashUpdateNew(const LocalTensor<T>& dstTensor, const LocalTensor<T>& curTensor,
                                      const LocalTensor<T>& preTensor, const LocalTensor<T>& expMaxTensor,
                                      const uint16_t m, const uint16_t d, const float deSCaleVValue, const float deSCalePreVValue)
{
}

template <typename T, typename INPUT_T, typename OUTPUT_T, uint16_t srcD, uint16_t reduceSize, bool isUpdatePre>
__aicore__ inline void FlashUpdateLastBasic(const LocalTensor<T>& dstTensor,
                                            const LocalTensor<T>& curTensor, const LocalTensor<T>& preTensor,
                                            const LocalTensor<T>& expMaxTensor, const LocalTensor<T>& expSumTensor,
                                            const uint16_t m, const uint16_t d, const float deSCaleVValue,
                                            const float deSCalePreVValue)
{
}

template <typename T, typename INPUT_T, typename OUTPUT_T, uint16_t reduceSize, bool isUpdatePre>
__aicore__ inline void FlashUpdateLastGeneral(const LocalTensor<T>& dstTensor,
                                              const LocalTensor<T>& curTensor, const LocalTensor<T>& preTensor,
                                              const LocalTensor<T>& expMaxTensor, const LocalTensor<T>& expSumTensor,
                                              const uint16_t m, const uint16_t d, const float deSCaleVValue,
                                              const float deSCalePreVValue)
{
}

template <typename T, typename INPUT_T, typename OUTPUT_T, uint16_t srcD, bool isUpdatePre>
__aicore__ inline void FlashUpdateLastNew(const LocalTensor<T>& dstTensor,
                                          const LocalTensor<T>& curTensor, const LocalTensor<T>& preTensor,
                                          const LocalTensor<T>& expMaxTensor, const LocalTensor<T>& expSumTensor,
                                          uint16_t m, uint16_t d, const float deSCaleVValue, const float deSCalePreVValue)
{
}

template <typename T, typename INPUT_T, typename OUTPUT_T, uint32_t srcD>
__aicore__ inline void LastDivNew(const LocalTensor<T>& dstTensor, const LocalTensor<T>& curTensor,
                                  const LocalTensor<T>& expSumTensor, const uint16_t m, const uint16_t d,
                                  const float deSCaleVValue)
{
}

template <typename T, uint32_t srcD>
__aicore__ inline void InvalidLineUpdate(const LocalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor,
                                         const LocalTensor<T>& maxTensor, const uint16_t m, const uint16_t d,
                                         const T minValue, const T invalidValue)
{
}
#endif

} // namespace

#endif // MY_FLASH_UPDATE_INTERFACE_H
