/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file infer_flash_attention_comm.h
 * \brief
 */
#ifndef INFER_FLASH_ATTENTION_COMM_H
#define INFER_FLASH_ATTENTION_COMM_H
#include <type_traits>
#include "kernel_tiling/kernel_tiling.h"
#include "regbase/attenmask.h"
#include "regbase/pse.h"

constexpr int32_t PFA_PARAMS_QUEUE_CAPBABILITY = 4;
constexpr uint32_t ATTENTION_MASK_MAX_SIZE = 2048;
constexpr uint32_t SOFTMAX_COLUMN_SIZE = 1;

constexpr uint32_t ANTIQUANT_SOUTER_BASE_SIZE = 32;
constexpr uint32_t ANTIQUANT_SINNER_BASE_SIZE = 128;
constexpr uint32_t ANTIQUANT_SOFTMAX_COLUMN_SIZE = 8;

constexpr uint32_t NO_CONSTANT = 0;
constexpr uint32_t SOUTER_CONST_32 = 32;
constexpr uint32_t SOUTER_CONST_64 = 64;
constexpr uint32_t SOUTER_CONST_96 = 96;
constexpr uint32_t SOUTER_CONST_128 = 128;
constexpr uint32_t SINNER_CONST_64 = 64;
constexpr uint32_t SINNER_CONST_128 = 128;
constexpr uint32_t SINNER_CONST_256 = 256;
constexpr uint32_t DSIZE_CONST_64 = 64;
constexpr uint32_t DSIZE_CONST_128 = 128;
constexpr uint32_t DSIZE_CONST_256 = 256;
constexpr uint32_t DSIZE_CONST_512 = 512;
constexpr uint32_t DSIZE_CONST_576 = 576;

// 遗留问题：PFA_NEGATIVE_MIN_VAULE_FP16 训练和推理定义不一致
constexpr static uint32_t NEGATIVE_MAX_VAULE_FP32 = 0x7F7FFFFF;

constexpr static int64_t SPARSE_MODE_INT_MAX = 2147483647;

static constexpr bool IFA_MLA = false;

// INPUT_T - means data type for input
// T       - means data type when calc
#define S1S2_TEMPLATE \
    template <typename INPUT_T, typename T, ImplModeEnum implMode, LayOutTypeEnum layout, \
    S1TemplateType s1TemplateType, S2TemplateType s2TemplateType, DTemplateType dTemplateType, \
    DTemplateType dVTemplateType, PseTypeEnum pseMode, bool hasAtten, bool hasDrop, bool hasRope, \
    bool s2NonSplit, typename OUTPUT_T, bool isInfer, bool isPa>

#define S1S2_TEMPLATE_ARGS \
    INPUT_T, T, implMode, layout, s1TemplateType, s2TemplateType, dTemplateType, dVTemplateType, \
    pseMode, hasAtten, hasDrop, hasRope, s2NonSplit, OUTPUT_T, isInfer, isPa

#define TEMPLATE_INTF \
    template <typename INPUT_T, typename T, ImplModeEnum implMode, LayOutTypeEnum layout, \
    S1TemplateType s1TemplateType, S2TemplateType s2TemplateType, DTemplateType dTemplateType, \
    DTemplateType dVTemplateType, PseTypeEnum pseMode, bool hasAtten, bool hasDrop, bool hasRope,\
    bool s2NonSplit, typename OUTPUT_T, bool isInfer, bool isPa, bool useDn>

#define TEMPLATE_INTF_ARGS \
    INPUT_T, T, implMode, layout, s1TemplateType, s2TemplateType, dTemplateType, dVTemplateType, \
    pseMode, hasAtten, hasDrop, hasRope, s2NonSplit, OUTPUT_T, isInfer, isPa, useDn

#endif  // INFER_FLASH_ATTENTION_COMM_H