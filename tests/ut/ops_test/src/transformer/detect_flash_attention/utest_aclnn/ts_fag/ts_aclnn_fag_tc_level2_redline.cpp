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
 * \file ts_aclnn_fag_tc_level2_redline.cpp
 * \brief FlashAttentionScore / FlashAttentionScoreGrad ACLNN 测试用例.
 */

#include "ts_aclnn_fag.h"

TEST_P(Ts_Aclnn_Fag_WithParam_Ascend910B2, Tc_Level2_Redline)
{
    ASSERT_TRUE(case_->Init());
    ASSERT_TRUE(case_->Run());
}

const auto Tc_Level2_Redline_Cases = ::testing::Values(

    AclnnFagCase("Fag_Detect_0000", false,                               /* CaseName, Enable */
                 "",                                                     /* DebugInfo */
                 OpInfo(ControlInfo(true, true),                         /* RunTiling, RunKernel */
                        ExpectInfo(true,                                 /* ExpectSuccess */
                                   10000000001100032434UL,               /* ExpectTilingKey */
                                   ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                 AclnnFaParam(4, 128, 1, 2972, 2972, 128,                /* B, N2, G, S1, S2, D */
                              ge::DataType::DT_BF16, LayoutType::TND,    /* Dtype, Layout */
                              0.08838f, 1.0f, 65536, 0,                  /* Scale, KeepProb, PreTokens, NxtTokens */
                              0, 0,                                      /* InnerPrecise, SparseMode */
                              PseShapeType::NONE,                        /* PseShapeType */
                              DropMaskShapeType::NONE,                   /* DropMaskShapeType */
                              PaddingMaskShapeType::NONE,                /* PaddingMaskShapeType */
                              AttenMaskShapeType::S1_S2,                 /* AttentionMaskShapeType */
                              ge::DataType::DT_BOOL,                     /* AttentionMaskDtype */
                              PrefixShapeType::NONE,                     /* PrefixShapeType */
                              {},                                        /* PrefixTensorData */
                              {2972, 2963, 2249, 8},                     /* ActualSeqQLenList */
                              {2972, 2963, 2249, 8})                     /* ActualSeqKVLenList */
                 )

);

INSTANTIATE_TEST_SUITE_P(FagDetect, Ts_Aclnn_Fag_WithParam_Ascend910B2, Tc_Level2_Redline_Cases);
