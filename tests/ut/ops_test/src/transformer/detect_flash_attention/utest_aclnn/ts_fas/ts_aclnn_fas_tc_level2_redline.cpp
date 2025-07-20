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
 * \file ts_aclnn_fas_tc_level2_redline.cpp
 * \brief FlashAttentionScore / FlashAttentionScoreGrad ACLNN 测试用例.
 */

#include "ts_aclnn_fas.h"

TEST_P(Ts_Aclnn_Fas_WithParam_Ascend910B2, Tc_Level2_Redline)
{
    ASSERT_TRUE(case_->Init());
    ASSERT_TRUE(case_->Run());
}

const auto Tc_Level2_Redline_Cases = ::testing::Values(

    AclnnFasCase("Fas_Detect_0000", true,                                /* CaseName, Enable */
                 "",                                                     /* DebugInfo */
                 OpInfo(ControlInfo(true, false),                        /* RunTiling, RunKernel */
                        ExpectInfo(true,                                 /* ExpectSuccess */
                                   ExpectInfo::kInvalidTilingKey,        /* ExpectTilingKey */
                                   ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                 AclnnFaParam(1, 8, 1, 128, 128, 128,                    /* B, N2, G, S1, S2, D */
                              ge::DataType::DT_FLOAT16, LayoutType::SBH, /* Dtype, Layout */
                              0.08838f, 1.0f, 2048, 0,                   /* Scale, KeepProb, PreTokens, NxtTokens */
                              1, 0,                                      /* InnerPrecise, SparseMode */
                              PseShapeType::NONE,                        /* PseShapeType */
                              DropMaskShapeType::NONE,                   /* DropMaskShapeType */
                              PaddingMaskShapeType::NONE,                /* PaddingMaskShapeType */
                              AttenMaskShapeType::NONE,                  /* AttentionMaskShapeType */
                              ge::DataType::DT_BOOL,                     /* AttentionMaskDtype */
                              PrefixShapeType::NONE)                     /* PrefixShapeType */
                 ),
    AclnnFasCase("Fas_Detect_0001", true,                                /* CaseName, Enable */
                 "",                                                     /* DebugInfo */
                 OpInfo(ControlInfo(true, false),                        /* RunTiling, RunKernel */
                        ExpectInfo(true,                                 /* ExpectSuccess */
                                   ExpectInfo::kInvalidTilingKey,        /* ExpectTilingKey */
                                   ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                 AclnnFaParam(2, 5, 1, 6144, 6144, 128,                  /* B, N2, G, S1, S2, D */
                              ge::DataType::DT_FLOAT16, LayoutType::SBH, /* Dtype, Layout */
                              0.08838f, 1.0f, 2048, 0,                   /* Scale, KeepProb, PreTokens, NxtTokens */
                              1, 0,                                      /* InnerPrecise, SparseMode */
                              PseShapeType::NONE,                        /* PseShapeType */
                              DropMaskShapeType::NONE,                   /* DropMaskShapeType */
                              PaddingMaskShapeType::NONE,                /* PaddingMaskShapeType */
                              AttenMaskShapeType::NONE,                  /* AttentionMaskShapeType */
                              ge::DataType::DT_BOOL,                     /* AttentionMaskDtype */
                              PrefixShapeType::NONE)                     /* PrefixShapeType */
                 )

);

INSTANTIATE_TEST_SUITE_P(FasDetect, Ts_Aclnn_Fas_WithParam_Ascend910B2, Tc_Level2_Redline_Cases);
