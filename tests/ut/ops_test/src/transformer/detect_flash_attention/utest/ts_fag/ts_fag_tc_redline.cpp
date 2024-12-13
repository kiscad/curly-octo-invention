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
 * \file ts_fag_tc_redline.cpp
 * \brief FlashAttentionScoreGrad 反向用例.
 */

#include "ts_fag.h"

class Ts_FagDetect_Ascend910B2_Redline : public Ts_Fag_WithParam_Ascend910B2 {};

TEST_P(Ts_FagDetect_Ascend910B2_Redline, Tc_Redline)
{
    ASSERT_TRUE(case_->Init());
    ASSERT_EQ(case_->Run(), case_->mReverse.mExp.mSuccess);
}

const auto Tc_FagDetect_Redline_Cases = ::testing::Values(

    FagCase("Fag_Detect_0000", true,                                /* CaseName, Enable */
            "Fag_Detect_TND_0001_Deterministic_1",                  /* DebugInfo */
            OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel, Deterministic */
                   ExpectInfo(true,                                 /* ExpectSuccess */
                              10000001100100032434UL,               /* ExpectTilingKey */
                              ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
            FaParam(4, 128, 1, 2972, 2972, 128,                     /* B, N2, G, S1, S2, D */
                    ge::DataType::DT_BF16, LayoutType::TND,         /* Dtype, Layout */
                    0.08838f, 1.0f, 65536, 0,                       /* Scale, KeepProb, PreTokens, NxtTokens */
                    0, 0,                                           /* InnerPrecise, SparseMode */
                    PseShapeType::NONE,                             /* PseShapeType */
                    DropMaskShapeType::NONE,                        /* DropMaskShapeType */
                    PaddingMaskShapeType::NONE,                     /* PaddingMaskShapeType */
                    AttenMaskShapeType::S1_S2,                      /* AttentionMaskShapeType */
                    ge::DataType::DT_BOOL,                          /* AttentionMaskDtype */
                    PrefixShapeType::NONE,                          /* PrefixShapeType */
                    {},                                             /* PrefixTensorData */
                    {2972, 2963, 2249, 8},                          /* ActualSeqQLenList */
                    {2972, 2963, 2249, 8}),                         /* ActualSeqKVLenList */
            FaCase::kTilingTemplatePriority_Invalid                 /* TilingTemplatePriority */
            ),
    FagCase("Fag_Detect_0001", true,                                /* CaseName, Enable */
            "Fag_Detect_TND_0001_Deterministic_0",                  /* DebugInfo */
            OpInfo(ControlInfo(true, false, false),                 /* RunTiling, RunKernel, Deterministic */
                   ExpectInfo(true,                                 /* ExpectSuccess */
                              10000000001100032434UL,               /* ExpectTilingKey */
                              ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
            FaParam(4, 128, 1, 2972, 2972, 128,                     /* B, N2, G, S1, S2, D */
                    ge::DataType::DT_BF16, LayoutType::TND,         /* Dtype, Layout */
                    0.08838f, 1.0f, 65536, 0,                       /* Scale, KeepProb, PreTokens, NxtTokens */
                    0, 0,                                           /* InnerPrecise, SparseMode */
                    PseShapeType::NONE,                             /* PseShapeType */
                    DropMaskShapeType::NONE,                        /* DropMaskShapeType */
                    PaddingMaskShapeType::NONE,                     /* PaddingMaskShapeType */
                    AttenMaskShapeType::S1_S2,                      /* AttentionMaskShapeType */
                    ge::DataType::DT_BOOL,                          /* AttentionMaskDtype */
                    PrefixShapeType::NONE,                          /* PrefixShapeType */
                    {},                                             /* PrefixTensorData */
                    {2972, 2963, 2249, 8},                          /* ActualSeqQLenList */
                    {2972, 2963, 2249, 8}),                         /* ActualSeqKVLenList */
            FaCase::kTilingTemplatePriority_Invalid                 /* TilingTemplatePriority */
            ),
    FagCase("Fag_Detect_Ext_0000", true,                            /* CaseName, Enable */
            "",                                                     /* DebugInfo */
            OpInfo(ControlInfo(true, true),                         /* RunTiling, RunKernel */
                   ExpectInfo(true,                                 /* ExpectSuccess */
                              ExpectInfo::kInvalidTilingKey,        /* ExpectTilingKey */
                              ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
            FaParam(1, 8, 1, 128, 128, 128,                         /* B, N2, G, S1, S2, D */
                    ge::DataType::DT_FLOAT16, LayoutType::SBH,      /* Dtype, Layout */
                    0.08838f, 1.0f, 2048, 0,                        /* Scale, KeepProb, PreTokens, NxtTokens */
                    1, 0,                                           /* InnerPrecise, SparseMode */
                    PseShapeType::NONE,                             /* PseShapeType */
                    DropMaskShapeType::NONE,                        /* DropMaskShapeType */
                    PaddingMaskShapeType::NONE,                     /* PaddingMaskShapeType */
                    AttenMaskShapeType::NONE,                       /* AttentionMaskShapeType */
                    ge::DataType::DT_BOOL,                          /* AttentionMaskDtype */
                    PrefixShapeType::NONE),                         /* PrefixShapeType */
            FaCase::kTilingTemplatePriority_Invalid                 /* TilingTemplatePriority */
            ),
    FagCase("Fag_Detect_Ext_0001", true,                            /* CaseName, Enable */
            "",                                                     /* DebugInfo */
            OpInfo(ControlInfo(true, false),                        /* RunTiling, RunKernel */
                   ExpectInfo(true,                                 /* ExpectSuccess */
                              ExpectInfo::kInvalidTilingKey,        /* ExpectTilingKey */
                              ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
            FaParam(2, 5, 1, 6144, 6144, 128,                       /* B, N2, G, S1, S2, D */
                    ge::DataType::DT_FLOAT16, LayoutType::SBH,      /* Dtype, Layout */
                    0.08838f, 1.0f, 2048, 0,                        /* Scale, KeepProb, PreTokens, NxtTokens */
                    1, 0,                                           /* InnerPrecise, SparseMode */
                    PseShapeType::NONE,                             /* PseShapeType */
                    DropMaskShapeType::NONE,                        /* DropMaskShapeType */
                    PaddingMaskShapeType::NONE,                     /* PaddingMaskShapeType */
                    AttenMaskShapeType::NONE,                       /* AttentionMaskShapeType */
                    ge::DataType::DT_BOOL,                          /* AttentionMaskDtype */
                    PrefixShapeType::NONE),                         /* PrefixShapeType */
            FaCase::kTilingTemplatePriority_Invalid                 /* TilingTemplatePriority */
            ),
    FagCase("Fag_Detect_Ext_0002", true,                            /* CaseName, Enable */
            "",                                                     /* DebugInfo */
            OpInfo(ControlInfo(true, false),                        /* RunTiling, RunKernel */
                   ExpectInfo(true,                                 /* ExpectSuccess */
                              ExpectInfo::kInvalidTilingKey,        /* ExpectTilingKey */
                              ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
            FaParam(2, 5, 1, 256, 256, 128,                         /* B, N2, G, S1, S2, D */
                    ge::DataType::DT_FLOAT16, LayoutType::SBH,      /* Dtype, Layout */
                    0.08838f, 1.0f, 2048, 0,                        /* Scale, KeepProb, PreTokens, NxtTokens */
                    1, 0,                                           /* InnerPrecise, SparseMode */
                    PseShapeType::NONE,                             /* PseShapeType */
                    DropMaskShapeType::NONE,                        /* DropMaskShapeType */
                    PaddingMaskShapeType::NONE,                     /* PaddingMaskShapeType */
                    AttenMaskShapeType::NONE,                       /* AttentionMaskShapeType */
                    ge::DataType::DT_BOOL,                          /* AttentionMaskDtype */
                    PrefixShapeType::NONE),                         /* PrefixShapeType */
            FaCase::kTilingTemplatePriority_Invalid                 /* TilingTemplatePriority */
            ),
    FagCase("Fag_Detect_0002", true,                                /* CaseName, Enable */
            "Fag_Detect_TND_0002_Deterministic_0",                  /* DebugInfo */
            OpInfo(ControlInfo(true, true, false),                 /* RunTiling, RunKernel, Deterministic */
                   ExpectInfo(true,                                 /* ExpectSuccess */
                              10000000001100032434UL,               /* ExpectTilingKey */
                              ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
            FaParam(1, 1, 1, 1024, 129, 64,                     /* B, N2, G, S1, S2, D */
                    ge::DataType::DT_BF16, LayoutType::TND,         /* Dtype, Layout */
                    0.125f, 1.0f, 65536, 0,                       /* Scale, KeepProb, PreTokens, NxtTokens */
                    0, 0,                                           /* InnerPrecise, SparseMode */
                    PseShapeType::NONE,                             /* PseShapeType */
                    DropMaskShapeType::NONE,                        /* DropMaskShapeType */
                    PaddingMaskShapeType::NONE,                     /* PaddingMaskShapeType */
                    AttenMaskShapeType::S1_S2,                      /* AttentionMaskShapeType */
                    ge::DataType::DT_BOOL,                          /* AttentionMaskDtype */
                    PrefixShapeType::NONE,                          /* PrefixShapeType */
                    {},                                             /* PrefixTensorData */
                    {1024},                          /* ActualSeqQLenList */
                    {129}),                         /* ActualSeqKVLenList */
            FaCase::kTilingTemplatePriority_Invalid                 /* TilingTemplatePriority */
            )
);

INSTANTIATE_TEST_SUITE_P(FagDetect, Ts_FagDetect_Ascend910B2_Redline, Tc_FagDetect_Redline_Cases);
