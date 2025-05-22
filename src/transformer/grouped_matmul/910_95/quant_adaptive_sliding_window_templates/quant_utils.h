/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_utils.h
 * \brief
 */
#ifndef ASCENDC_QUANT_UTILS_H
#define ASCENDC_QUANT_UTILS_H

#include "kernel_operator.h"
#include "lib/matmul_intf.h"

#define LOCAL_TEMPLATE_CLASS_PARAMS                                                                              \
    template <class xType, class wType, class biasType, class scaleType, class yType, CubeFormat wFormat,        \
              bool aTrans, bool bTrans>
#define LOCAL_TEMPLATE_FUNC_PARAMS xType, wType, biasType, scaleType, yType, wFormat, aTrans, bTrans

namespace QuantUtils {

constexpr int32_t MXFP_GROUP_SIZE = 32;
constexpr uint32_t MAX_REPEAT_TIMES = 255;
constexpr uint32_t UB_ALIGN_SIZE = 32;
const uint32_t FP32_OUTPUT_TIMES = 4;
constexpr uint8_t BUFFER_SWITCH = 2;
constexpr uint8_t SPLIT_M = 0;
constexpr uint8_t SPLIT_K = 2;
constexpr uint64_t CUBE_BLOCK = 16;
constexpr uint64_t INNER_AXIS_MIN_SPLIT_VAL = 128; // ND2NZ cacheline 128
constexpr uint64_t MASK_SCALE_A_FACTOR = 0x7f;     // 低7bits

constexpr uint8_t SYNC_AIC_AIV_MODE = 4;
constexpr uint16_t FLAG_ID_MAX = 16;
constexpr uint16_t AIC_SYNC_AIV_FLAG = 4;
constexpr uint16_t AIV_SYNC_AIC_FLAG = 6;
constexpr MatmulConfig MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG = GetMDLConfig(false, false, 0, false, false, false, true);

enum class QuantMode : uint32_t {
    DEFAULT = 0x0U,
    PERTENSOR_MODE = 0x1U,
    PERCHANNEL_MODE = 0x1U << 1,
    PERTOKEN_MODE = 0x1U << 2,
    MX_PERGROUP_MODE = 0x1U << 3,
    PERTILE_MODE = 0x1U << 4,
};

template <typename T>
__aicore__ inline T Max(T a, T b) {
    return a > b ? a : b;
}

template <typename T>
__aicore__ inline T Min(T a, T b) {
    return a > b ? b : a;
}

__aicore__ inline uint64_t CeilDiv(uint64_t a, uint64_t b) {
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}

__aicore__ inline uint64_t Align(uint64_t a, uint64_t b) {
    return CeilDiv(a, b) * b;
}

template <typename T>
__aicore__ inline constexpr bool IsMxType()
{
    return AscendC::IsSameType<T, AscendC::float8_e8m0_t>::value;
}

template <typename aType, typename biasType> 
__aicore__ inline constexpr bool IsBiasEpilogue()
{
    return AscendC::IsSameType<aType, int8_t>::value &&
           (AscendC::IsSameType<biasType, bfloat16_t>::value || AscendC::IsSameType<biasType, half>::value ||
            AscendC::IsSameType<biasType, float>::value);
}

/**
 * Get the size of vector registers in bytes
 */
__aicore__ inline constexpr uint32_t GetVRegSize()
{
#if __CCE_AICORE__ == 310
    return AscendC::VECTOR_REG_WIDTH;
#else
    return 256U;
#endif
}

__aicore__ inline int32_t GetSplitValueFromGroupList(uint32_t groupIdx, int32_t &preOffset,
                                                     int32_t groupType, uint32_t groupListType,
                                                     const AscendC::GlobalTensor<int64_t> &groupListGm) {
    int32_t splitValue = 0;
    if (likely(groupType != -1)) {  // -1: no  need to split
        if (groupListType == 0) {
            int32_t offset = static_cast<int32_t>(groupListGm.GetValue(groupIdx));
            splitValue = offset - preOffset;
            preOffset = offset;
        } else {
            splitValue = static_cast<int32_t>(groupListGm.GetValue(groupIdx));
        }
    }
    return splitValue;
}

}  // namespace QUANT_UTILS

#endif  // ASCENDC_QUANT_UTILS_H
