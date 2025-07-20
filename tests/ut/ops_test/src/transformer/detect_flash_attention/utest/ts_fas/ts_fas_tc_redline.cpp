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
 * \file ts_fas_tc_redline.cpp
 * \brief FlashAttentionScore 正向用例.
 */

#include "ts_fas.h"

class Ts_FasDetect_Ascend910B2_Redline : public Ts_Fas_WithParam_Ascend910B2 {};

TEST_P(Ts_FasDetect_Ascend910B2_Redline, Tc_Redline)
{
    ASSERT_TRUE(case_->Init());
    ASSERT_EQ(case_->Run(), case_->mForward.mExp.mSuccess);
}

const auto Tc_FasDetect_Redline_Cases = ::testing::Values(

    FasCase("Fas_Detect_0000", true,                           /* CaseName, Enable */
            "",                                                /* DebugInfo */
            OpInfo(ControlInfo(true, true),                    /* RunTiling, RunKernel */
                   ExpectInfo(true,                            /* ExpectSuccess */
                              10000000002200230953UL,          /* ExpectTilingKey */
                              4)),                             /* ExpectTilingBlockDim */
            FaParam(1, 8, 1, 128, 128, 128,                    /* B, N2, G, S1, S2, D */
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
    FasCase("Fas_Detect_0001", true,                             /* CaseName, Enable */
            "",                                                  /* DebugInfo */
            OpInfo(ControlInfo(true, false),                     /* RunTiling, RunKernel */
                   ExpectInfo(true,                              /* ExpectSuccess */
                              10000001000220230943UL,            /* ExpectTilingKey */
                              ExpectInfo::kFullTilingBlockDim)), /* ExpectTilingBlockDim */
            FaParam(2, 5, 1, 6144, 6144, 128,                    /* B, N2, G, S1, S2, D */
                    ge::DataType::DT_FLOAT16, LayoutType::SBH,   /* Dtype, Layout */
                    0.08838f, 1.0f, 2048, 0,                     /* Scale, KeepProb, PreTokens, NxtTokens */
                    1, 0,                                        /* InnerPrecise, SparseMode */
                    PseShapeType::NONE,                          /* PseShapeType */
                    DropMaskShapeType::NONE,                     /* DropMaskShapeType */
                    PaddingMaskShapeType::NONE,                  /* PaddingMaskShapeType */
                    AttenMaskShapeType::NONE,                    /* AttentionMaskShapeType */
                    ge::DataType::DT_BOOL,                       /* AttentionMaskDtype */
                    PrefixShapeType::NONE)                       /* PrefixShapeType */
            ),
    FasCase("Fas_Detect_0003_Ext", true,                       /* CaseName, Enable */
            "",                                                /* DebugInfo */
            OpInfo(ControlInfo(true, true),                    /* RunTiling, RunKernel */
                   ExpectInfo(true,                            /* ExpectSuccess */
                              10000000002200230953UL,          /* ExpectTilingKey */
                              10)),                            /* ExpectTilingBlockDim */
            FaParam(2, 5, 1, 256, 256, 128,                    /* B, N2, G, S1, S2, D */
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

INSTANTIATE_TEST_SUITE_P(FasDetect, Ts_FasDetect_Ascend910B2_Redline, Tc_FasDetect_Redline_Cases);
