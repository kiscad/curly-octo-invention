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

constexpr static int64_t SPARSE_MODE_INT_DEFAULT = 2147483647;

static constexpr bool IFA_MLA = false;

// INPUT_T - means data type for input
// T       - means data type when calc
#define S1S2_TEMPLATE \
    template <typename ChildClass, typename INPUT_T, typename T, ImplModeEnum implMode, LayOutTypeEnum layout, \
    S1TemplateType s1TemplateType, S2TemplateType s2TemplateType, DTemplateType dTemplateType, \
    DTemplateType dVTemplateType, PseTypeEnum pseMode, bool hasAtten, bool hasDrop, bool hasRope, \
    bool s2NonSplit, typename OUTPUT_T, bool isInfer, bool isPa, bool isFd>

#define S1S2_TEMPLATE_ARGS \
    ChildClass, INPUT_T, T, implMode, layout, s1TemplateType, s2TemplateType, dTemplateType, dVTemplateType, \
    pseMode, hasAtten, hasDrop, hasRope, s2NonSplit, OUTPUT_T, isInfer, isPa, isFd

#define CHILD_SPEC_TEMPLATE \
    template <typename INPUT_T, typename T, ImplModeEnum implMode, LayOutTypeEnum layout, \
    S1TemplateType s1TemplateType, S2TemplateType s2TemplateType, DTemplateType dTemplateType, \
    DTemplateType dVTemplateType, PseTypeEnum pseMode, bool hasAtten, bool hasDrop, bool hasRope, \
    bool s2NonSplit, typename OUTPUT_T, bool isInfer, bool isPa, bool isFd>

#define CHILD_SPEC_TEMPLATE_ARGS \
    INPUT_T, T, implMode, layout, s1TemplateType, s2TemplateType, dTemplateType, dVTemplateType, \
    pseMode, hasAtten, hasDrop, hasRope, s2NonSplit, OUTPUT_T, isInfer, isPa, isFd

#define TRAIN_SPEC \
    INPUT_T, T, implMode, layout, s1TemplateType, s2TemplateType, dTemplateType, dVTemplateType, \
    pseMode, hasAtten, hasDrop, hasRope, s2NonSplit, OUTPUT_T, false, isPa, isFd

#define INFER_SPEC \
    INPUT_T, T, implMode, layout, s1TemplateType, s2TemplateType, dTemplateType, dVTemplateType, \
    pseMode, hasAtten, hasDrop, hasRope, s2NonSplit, OUTPUT_T, true, isPa, isFd

#define TEMPLATE_INTF \
    template <typename INPUT_T, typename T, ImplModeEnum implMode, LayOutTypeEnum layout, \
    S1TemplateType s1TemplateType, S2TemplateType s2TemplateType, DTemplateType dTemplateType, \
    DTemplateType dVTemplateType, PseTypeEnum pseMode, bool hasAtten, bool hasDrop, bool hasRope,\
    bool s2NonSplit, typename OUTPUT_T, bool isInfer, bool isPa, bool isFd, bool useDn>

#define TEMPLATE_INTF_ARGS \
    INPUT_T, T, implMode, layout, s1TemplateType, s2TemplateType, dTemplateType, dVTemplateType, \
    pseMode, hasAtten, hasDrop, hasRope, s2NonSplit, OUTPUT_T, isInfer, isPa, isFd, useDn

#endif  // INFER_FLASH_ATTENTION_COMM_H