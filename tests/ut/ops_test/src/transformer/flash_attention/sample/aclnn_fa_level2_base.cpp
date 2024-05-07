/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_fa_level2_base.cpp
 * \brief FlashAttentionScore / FlashAttentionScoreGrad ACLNN 测试用例.
 */

#include "aclnn_fa_case.h"

using AclnnFaCase = ascendc::op::test::fa::AclnnFaCase;
using PseShapeType = ascendc::op::test::fa::FaParam::PseShapeType;
using DropMaskShapeType = ascendc::op::test::fa::FaParam::DropMaskShapeType;
using PaddingMaskShapeType = ascendc::op::test::fa::FaParam::PaddingMaskShapeType;
using AttenMaskShapeType = ascendc::op::test::fa::FaParam::AttenMaskShapeType;
using PrefixShapeType = ascendc::op::test::fa::FaParam::PrefixShapeType;
using LayoutType = ascendc::op::test::fa::FaParam::LayoutType;

int main()
{
    /**
     * 用例 Shape 和 Attrs 信息
     */
    AclnnFaCase cs;
    cs.rootPath = "/home/y00849775/open_source/auto_input/FlashAttention_NetCase_1113_aclnn/";
    cs.param.b = 2;
    cs.param.n2 = 5;
    cs.param.g = 1;
    cs.param.s1 = 8192;
    cs.param.s2 = 8192;
    cs.param.d = 128;
    cs.param.dtype = ge::DT_FLOAT16;
    cs.param.pseShapeType = PseShapeType::NONE;
    cs.param.dropMaskShapeType = DropMaskShapeType::NONE;
    cs.param.paddingMaskShapeType = PaddingMaskShapeType::NONE;
    cs.param.attenMaskShapeType = AttenMaskShapeType::S1_S2;
    cs.param.attenMaskDtype = ge::DT_BOOL;
    cs.param.prefixShapeType = PrefixShapeType::NONE;
    cs.param.scale = 0.0083;
    cs.param.keepProb = 1.0;
    cs.param.preTokens = 65536;
    cs.param.nxtTokens = 0;
    cs.param.layoutType = LayoutType::SBH;
    cs.param.innerPrecise = 0;
    cs.param.sparseMode = 0;

    /**
     * 用例 Ctr 和 Exp 信息
     */
    cs.forward.ctr.runTiling = true;
    cs.forward.ctr.runKernel = true;
    cs.reverse.ctr.runTiling = true;
    cs.reverse.ctr.runKernel = true;

    /**
     * 运行用例
     */
    if (!cs.Init()) {
        return 1;
    }
    if (!cs.Run()) {
        return 2;
    }

    /**
     * 保存结果
     */
    if (!cs.forwardCtx.SaveOutputsToDir(cs.rootPath, "AclnnOutput_")) {
        return 3;
    }
    if (!cs.reverseCtx.SaveOutputsToDir(cs.rootPath, "AclnnOutput_")) {
        return 4;
    }

    return 0;
}
