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
 * \file ts_fag_tc_s1s2_gs1_bn2s2.cpp
 * \brief FlashAttentionScoreGrad 算子 s1s2_gs1_bn2s2 模板 UTest 用例.
 */

#include "ts_fag.h"
#include "tests/utils/log.h"
#include "tiling/fa/tiling_data.h"

class FagCaseS1s2Gs1Bn2s2 : public FagCase {
public:
    bool chkTilingData = true;
    uint32_t isSparseValue = 1;

    FagCaseS1s2Gs1Bn2s2() = default;
    FagCaseS1s2Gs1Bn2s2(const char *name, bool enable, const char *dbgInfo, const OpInfo &reverse, const FaParam &param,
                        bool chkTilingData = true, uint32_t isSparseValue = 1)
        : FagCase(name, enable, dbgInfo, reverse, param, FagCase::kTemplatePriority_s1s2_gs1_bn2s2),
          chkTilingData(chkTilingData), isSparseValue(isSparseValue)
    {
    }

    bool Run() override
    {
        if (!enable) {
            return true;
        }
        if (!reverse.ProcessTiling(name)) {
            return false;
        }
        if (chkTilingData) {
            auto *td = static_cast<FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2 *>(reverseCtx.GetTilingData());
            if (td->s1s2BNGS1S2BaseParams.isSparse != isSparseValue) {
                LOG_IF(reverse.exp.success,
                       LOG_ERR("Case[%s:%s] TilingData check failed(isSparse), Exp=%u, Act=%u", name.c_str(),
                               reverse.name.c_str(), isSparseValue, td->s1s2BNGS1S2BaseParams.isSparse));
                return false;
            }
        }
        if (!reverse.ProcessKernel(name)) {
            return false;
        }
        return true;
    }
};

// single case
class Ts_Fag_Ascend910B2_s1s2_gs1_bn2s2_TilingFailed : public Ts_Ascend910B2<FagCaseS1s2Gs1Bn2s2> {};

TEST_F(Ts_Fag_Ascend910B2_s1s2_gs1_bn2s2_TilingFailed, Tc_s1s2_gs1_bn2s2_IllegalPseShape_001)
{
    FagCaseS1s2Gs1Bn2s2 cs("Tc_s1s2_gs1_bn2s2_IllegalPseShape_001", true,          /* CaseName, Enable */
                           "",                                                     /* DebugInfo */
                           OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel */
                                  ExpectInfo(false,                                /* ExpectSuccess */
                                             ExpectInfo::kInvalidTilingKey,        /* ExpectTilingKey */
                                             ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                           FaParam(2, 2, 2, 2048, 2048, 128,                       /* B, N2, G, S1, S2, D */
                                   ge::DataType::DT_FLOAT16, LayoutType::BSND,     /* Dtype, Layout */
                                   0.08838f, 0.8f, 65504, 0,          /* Scale, KeepProb, PreTokens, NxtTokens */
                                   1, 3,                              /* InnerPrecise, SparseMode */
                                   PseShapeType::_1_N1_ALIBI_S1_S2,   /* PseShapeType */
                                   DropMaskShapeType::B_N1_S1_S2DIV8, /* DropMaskShapeType */
                                   PaddingMaskShapeType::S1_S2,       /* PaddingMaskShapeType */
                                   AttenMaskShapeType::B_N1_S1_S2,    /* AttentionMaskShapeType */
                                   ge::DataType::DT_BOOL,             /* AttentionMaskDtype */
                                   PrefixShapeType::NONE)             /* PrefixShapeType */
    );
    ASSERT_TRUE(cs.Init());
    cs.param.pse = Tensor("pse", {1, 2, 3, 4, 5}, "1_2_3_4_5", cs.param.dtype, ge::FORMAT_ND);
    ASSERT_EQ(cs.Run(), cs.reverse.exp.success);
}

// p case Ts_Fag_Ascend910B2_s1s2_gs1_bn2s2
class Ts_Fag_Ascend910B2_s1s2_gs1_bn2s2 : public Ts_WithParam_Ascend910B2<FagCaseS1s2Gs1Bn2s2> {};
TEST_P(Ts_Fag_Ascend910B2_s1s2_gs1_bn2s2, Tc_BatchCase)
{
    ASSERT_TRUE(case_->Init());
    ASSERT_EQ(case_->Run(), case_->reverse.exp.success);
}
const auto Tc_Fag_s1s2_gs1_bn2s2_BatchCase = ::testing::Values(
    FagCaseS1s2Gs1Bn2s2("Fag_s1s2_gs1_bn2s2_Case_000", true,                    /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100101003434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(2, 40, 2, 2048, 2048, 128,                      /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_FLOAT16, LayoutType::BSH,      /* Dtype, Layout */
                                0.08838f, 0.8f, 65504, 0,          /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 0,                              /* InnerPrecise, SparseMode */
                                PseShapeType::NONE,                /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8, /* DropMaskShapeType */
                                PaddingMaskShapeType::S1_S2,       /* PaddingMaskShapeType */
                                AttenMaskShapeType::S1_S2,         /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,             /* AttentionMaskDtype */
                                PrefixShapeType::NONE)             /* PrefixShapeType */
                        ),
    FagCaseS1s2Gs1Bn2s2("Fag_s1s2_gs1_bn2s2_Case_001", true,                    /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100101003434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(2, 40, 2, 2048, 2048, 128,                      /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_FLOAT16, LayoutType::BSH,      /* Dtype, Layout */
                                0.08838f, 0.8f, 65504, 0,          /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 0,                              /* InnerPrecise, SparseMode */
                                PseShapeType::NONE,                /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8, /* DropMaskShapeType */
                                PaddingMaskShapeType::S1_S2,       /* PaddingMaskShapeType */
                                AttenMaskShapeType::B_1_S1_S2,     /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,             /* AttentionMaskDtype */
                                PrefixShapeType::NONE)             /* PrefixShapeType */
                        ),
    FagCaseS1s2Gs1Bn2s2("Tc_s1s2_gs1_bn2s2_Case_002", true,                     /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100100023434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(1, 1, 1, 3072, 1024, 128,                       /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_FLOAT16, LayoutType::BNSD,     /* Dtype, Layout */
                                0.08838f, 1.0f, 65535, 65535,   /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 0,                           /* InnerPrecise, SparseMode */
                                PseShapeType::NONE,             /* PseShapeType */
                                DropMaskShapeType::NONE,        /* DropMaskShapeType */
                                PaddingMaskShapeType::NONE,     /* PaddingMaskShapeType */
                                AttenMaskShapeType::B_N1_S1_S2, /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,          /* AttentionMaskDtype */
                                PrefixShapeType::NONE),         /* PrefixShapeType */
                        false, 0),
    FagCaseS1s2Gs1Bn2s2("Tc_s1s2_gs1_bn2s2_Case_003", true,                     /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100100023434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(1, 1, 1, 3072, 1024, 128,                       /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_FLOAT16, LayoutType::BNSD,     /* Dtype, Layout */
                                0.08838f, 1.0f, 65535, 65535,   /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 0,                           /* InnerPrecise, SparseMode */
                                PseShapeType::NONE,             /* PseShapeType */
                                DropMaskShapeType::NONE,        /* DropMaskShapeType */
                                PaddingMaskShapeType::NONE,     /* PaddingMaskShapeType */
                                AttenMaskShapeType::B_N1_S1_S2, /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,          /* AttentionMaskDtype */
                                PrefixShapeType::NONE),         /* PrefixShapeType */
                        false, 0),
    FagCaseS1s2Gs1Bn2s2("Tc_s1s2_gs1_bn2s2_Case_004", true,                     /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100110033434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(2, 2, 2, 3072, 1024, 128,                       /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_FLOAT16, LayoutType::TND,      /* Dtype, Layout */
                                0.08838f, 1.0f, 65535, 0,   /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 0,                       /* InnerPrecise, SparseMode */
                                PseShapeType::B_N1_1_S2,    /* PseShapeType */
                                DropMaskShapeType::NONE,    /* DropMaskShapeType */
                                PaddingMaskShapeType::NONE, /* PaddingMaskShapeType */
                                AttenMaskShapeType::S1_S2,  /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,      /* AttentionMaskDtype */
                                PrefixShapeType::NONE,      /* PrefixShapeType */
                                {},                         /* PrefixTensorData */
                                {3072, 3072},               /* ActualSeqQTensorData */
                                {1024, 1024})               /* ActualSeqKVTensorData */
                        ),
    FagCaseS1s2Gs1Bn2s2("Tc_s1s2_gs1_bn2s2_Case_005", true,                     /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100101002434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(1, 2, 1, 3072, 1024, 128,                       /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_BF16, LayoutType::BSH,         /* Dtype, Layout */
                                0.08838f, 0.8f, 65535, 65535,      /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 5,                              /* InnerPrecise, SparseMode */
                                PseShapeType::NONE,                /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8, /* DropMaskShapeType */
                                PaddingMaskShapeType::NONE,        /* PaddingMaskShapeType */
                                AttenMaskShapeType::B_N1_S1_S2,    /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,             /* AttentionMaskDtype */
                                PrefixShapeType::NONE),            /* PrefixShapeType */
                        false, 0),
    FagCaseS1s2Gs1Bn2s2("Fag_Us1s2Bbn2gs1s2_Case_006", true,                    /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100101003434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(4, 10, 1, 2048, 1024, 128,                      /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_FLOAT16, LayoutType::BSH,      /* Dtype, Layout */
                                0.08838f, 0.8f, 65504, 65504,       /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 6,                               /* InnerPrecise, SparseMode */
                                PseShapeType::NONE,                 /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8,  /* DropMaskShapeType */
                                PaddingMaskShapeType::S1_S2,        /* PaddingMaskShapeType */
                                AttenMaskShapeType::PREFIXCOMPRESS, /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,              /* AttentionMaskDtype */
                                PrefixShapeType::B,                 /* PrefixShapeType */
                                {117, 319, 312, 334},               /* PrefixTensorData */
                                {},                                 /* ActualSeqQTensorData */
                                {})                                 /* ActualSeqKVTensorData */
                        ),
    FagCaseS1s2Gs1Bn2s2("Tc_s1s2_gs1_bn2s2_Case_007", true,                     /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100101002434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(1, 2, 1, 3072, 1024, 128,                       /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_BF16, LayoutType::BSH,         /* Dtype, Layout */
                                0.08838f, 0.8f, 65535, 0,          /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 4,                              /* InnerPrecise, SparseMode */
                                PseShapeType::NONE,                /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8, /* DropMaskShapeType */
                                PaddingMaskShapeType::NONE,        /* PaddingMaskShapeType */
                                AttenMaskShapeType::SPARSE,        /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,             /* AttentionMaskDtype */
                                PrefixShapeType::NONE),            /* PrefixShapeType */
                        false, 0),
    FagCaseS1s2Gs1Bn2s2("Tc_s1s2_gs1_bn2s2_Case_008", true,                     /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100101012434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(1, 2, 1, 3072, 1024, 128,                       /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_BF16, LayoutType::SBH,         /* Dtype, Layout */
                                0.08838f, 0.8f, 65535, 0,          /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 2,                              /* InnerPrecise, SparseMode */
                                PseShapeType::NONE,                /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8, /* DropMaskShapeType */
                                PaddingMaskShapeType::NONE,        /* PaddingMaskShapeType */
                                AttenMaskShapeType::SPARSE,        /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,             /* AttentionMaskDtype */
                                PrefixShapeType::NONE),            /* PrefixShapeType */
                        false, 0),
    FagCaseS1s2Gs1Bn2s2("Fag_s1s2_gs1_bn2s2_Case_009", true,                    /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel, Deterministic */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100101033434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(13, 22, 1, 1509, 1509, 128,                     /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_FLOAT16, LayoutType::TND,      /* Dtype, Layout */
                                0.08838f, 0.8f, 65535, 0,                       /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 1,                                           /* InnerPrecise, SparseMode */
                                PseShapeType::NONE,                             /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8,              /* DropMaskShapeType */
                                PaddingMaskShapeType::S1_S2,                    /* PaddingMaskShapeType */
                                AttenMaskShapeType::S1_S2,                      /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,                          /* AttentionMaskDtype */
                                PrefixShapeType::NONE,                          /* PrefixShapeType */
                                {},                                             /* PrefixTensorData */
                                {59, 1568, 1713, 1771, 1818, 1861, 2424, 3026, 3165, 3216, 3241, 4573, 4645}, /* ActualSeqQTensorData */
                                {59, 1568, 1713, 1771, 1818, 1861, 2424, 3026, 3165, 3216, 3241, 4573,
                                 4645})                                         /* ActualSeqKVTensorData */
                        ),
    FagCaseS1s2Gs1Bn2s2("Fag_s1s2_gs1_bn2s2_Case_010", true,                    /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel, Deterministic */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100101033434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(4, 20, 1, 2048, 2048, 128,                      /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_FLOAT16, LayoutType::TND,      /* Dtype, Layout */
                                0.08838f, 0.8f, 65535, 0,                       /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 1,                                           /* InnerPrecise, SparseMode */
                                PseShapeType::NONE,                             /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8,              /* DropMaskShapeType */
                                PaddingMaskShapeType::S1_S2,                    /* PaddingMaskShapeType */
                                AttenMaskShapeType::S1_S2,                      /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,                          /* AttentionMaskDtype */
                                PrefixShapeType::NONE,                          /* PrefixShapeType */
                                {},                                             /* PrefixTensorData */
                                {2048, 4096, 6144, 8192},                       /* ActualSeqQTensorData */
                                {2048, 4096, 6144, 8192})                       /* ActualSeqKVTensorData */
                        ),
    FagCaseS1s2Gs1Bn2s2("Fag_s1s2_gs1_bn2s2_Case_011", true,                    /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel, Deterministic */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100101032434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(10, 5, 1, 1024, 1024, 128,                      /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_BF16, LayoutType::TND,         /* Dtype, Layout */
                                0.08838f, 0.8f, 65535, 0,                       /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 1,                                           /* InnerPrecise, SparseMode */
                                PseShapeType::NONE,                             /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8,              /* DropMaskShapeType */
                                PaddingMaskShapeType::S1_S2,                    /* PaddingMaskShapeType */
                                AttenMaskShapeType::S1_S2,                      /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,                          /* AttentionMaskDtype */
                                PrefixShapeType::NONE,                          /* PrefixShapeType */
                                {},                                             /* PrefixTensorData */
                                {1024, 1025, 1026, 1027, 1028, 1029, 1030, 1031, 1032, 1033},  /* ActualSeqQTensorData */
                                {1024, 1025, 1026, 1027, 1028, 1029, 1030, 1031, 1032, 1033}) /* ActualSeqKVTensorData */
                        ),
    FagCaseS1s2Gs1Bn2s2("Fag_s1s2_gs1_bn2s2_Case_012", true,                    /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel, Deterministic */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100101032434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(10, 5, 1, 1024, 1024, 128,                      /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_BF16, LayoutType::TND,         /* Dtype, Layout */
                                0.08838f, 0.8f, 65535, 0,                       /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 1,                                           /* InnerPrecise, SparseMode */
                                PseShapeType::NONE,                             /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8,              /* DropMaskShapeType */
                                PaddingMaskShapeType::S1_S2,                    /* PaddingMaskShapeType */
                                AttenMaskShapeType::S1_S2,                      /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,                          /* AttentionMaskDtype */
                                PrefixShapeType::NONE,                          /* PrefixShapeType */
                                {},                                             /* PrefixTensorData */
                                {1024, 1025, 1026, 1027, 1028, 1029, 1030, 1031, 1032, 1033},  /* ActualSeqQTensorData */
                                {1024, 1025, 1026, 1027, 1028, 1029, 1030, 1031, 1032, 1033}) /* ActualSeqKVTensorData */
                        ),
    FagCaseS1s2Gs1Bn2s2("Fag_s1s2_gs1_bn2s2_Case_013", true,                    /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel, Deterministic */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100111032434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(1, 5, 1, 2048, 2048, 128,                       /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_BF16, LayoutType::TND,         /* Dtype, Layout */
                                0.08838f, 0.8f, 65535, 0,                       /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 0,                                           /* InnerPrecise, SparseMode */
                                PseShapeType::B_N1_ALIBI_S1_S2,                 /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8,              /* DropMaskShapeType */
                                PaddingMaskShapeType::S1_S2,                    /* PaddingMaskShapeType */
                                AttenMaskShapeType::S1_S2,                      /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,                          /* AttentionMaskDtype */
                                PrefixShapeType::NONE,                          /* PrefixShapeType */
                                {},                                             /* PrefixTensorData */
                                {2048},                                         /* ActualSeqQTensorData */
                                {2048})                                         /* ActualSeqKVTensorData */
                        ),
    FagCaseS1s2Gs1Bn2s2("Fag_s1s2_gs1_bn2s2_Case_014", true,                    /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel, Deterministic */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100111032434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(1, 5, 1, 2048, 2048, 128,                       /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_BF16, LayoutType::TND,         /* Dtype, Layout */
                                0.08838f, 0.8f, 65535, 0,                       /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 0,                                           /* InnerPrecise, SparseMode */
                                PseShapeType::_1_N1_ALIBI_S1_S2,                /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8,              /* DropMaskShapeType */
                                PaddingMaskShapeType::S1_S2,                    /* PaddingMaskShapeType */
                                AttenMaskShapeType::S1_S2,                      /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,                          /* AttentionMaskDtype */
                                PrefixShapeType::NONE,                          /* PrefixShapeType */
                                {},                                             /* PrefixTensorData */
                                {2048},                                         /* ActualSeqQTensorData */
                                {2048})                                         /* ActualSeqKVTensorData */
                        ),
    FagCaseS1s2Gs1Bn2s2("Fag_s1s2_gs1_bn2s2_Case_015", true,                    /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel, Deterministic */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100111032434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(1, 5, 1, 2048, 2048, 128,                       /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_BF16, LayoutType::TND,         /* Dtype, Layout */
                                0.08838f, 0.8f, 65535, 0,                       /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 7,                                           /* InnerPrecise, SparseMode */
                                PseShapeType::_1_N1_ALIBI_S1_S2,                /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8,              /* DropMaskShapeType */
                                PaddingMaskShapeType::S1_S2,                    /* PaddingMaskShapeType */
                                AttenMaskShapeType::S1_S2,                      /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,                          /* AttentionMaskDtype */
                                PrefixShapeType::NONE,                          /* PrefixShapeType */
                                {},                                             /* PrefixTensorData */
                                {2048},                                         /* ActualSeqQTensorData */
                                {2048})                                         /* ActualSeqKVTensorData */
                        ),
    FagCaseS1s2Gs1Bn2s2("Fag_s1s2_gs1_bn2s2_Case_016", true,                    /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel, Deterministic */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100111032434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(1, 5, 1, 2048, 2048, 128,                       /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_BF16, LayoutType::TND,         /* Dtype, Layout */
                                0.08838f, 0.8f, 65535, 0,                       /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 8,                                           /* InnerPrecise, SparseMode */
                                PseShapeType::_1_N1_ALIBI_S1_S2,                /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8,              /* DropMaskShapeType */
                                PaddingMaskShapeType::S1_S2,                    /* PaddingMaskShapeType */
                                AttenMaskShapeType::S1_S2,                      /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,                          /* AttentionMaskDtype */
                                PrefixShapeType::NONE,                          /* PrefixShapeType */
                                {},                                             /* PrefixTensorData */
                                {2048},                                         /* ActualSeqQTensorData */
                                {2048})                                         /* ActualSeqKVTensorData */
                        ),
    FagCaseS1s2Gs1Bn2s2("Fag_s1s2_gs1_bn2s2_Case_017", true,                    /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel, Deterministic */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100111032434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(1, 5, 1, 2048, 2048, 128,                       /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_BF16, LayoutType::TND,         /* Dtype, Layout */
                                0.08838f, 0.8f, 65535, 0,                       /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 8,                                           /* InnerPrecise, SparseMode */
                                PseShapeType::TND_1S,                           /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8,              /* DropMaskShapeType */
                                PaddingMaskShapeType::S1_S2,                    /* PaddingMaskShapeType */
                                AttenMaskShapeType::S1_S2,                      /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,                          /* AttentionMaskDtype */
                                PrefixShapeType::NONE,                          /* PrefixShapeType */
                                {},                                             /* PrefixTensorData */
                                {2048},                                         /* ActualSeqQTensorData */
                                {2048})                                         /* ActualSeqKVTensorData */
                        ),
    FagCaseS1s2Gs1Bn2s2("Fag_s1s2_gs1_bn2s2_Case_018", true,                    /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel, Deterministic */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100111032434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(1, 5, 1, 2048, 2048, 128,                       /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_BF16, LayoutType::TND,         /* Dtype, Layout */
                                0.08838f, 0.8f, 65535, 0,                       /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 8,                                           /* InnerPrecise, SparseMode */
                                PseShapeType::TND_SS,                           /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8,              /* DropMaskShapeType */
                                PaddingMaskShapeType::S1_S2,                    /* PaddingMaskShapeType */
                                AttenMaskShapeType::S1_S2,                      /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,                          /* AttentionMaskDtype */
                                PrefixShapeType::NONE,                          /* PrefixShapeType */
                                {},                                             /* PrefixTensorData */
                                {2048},                                         /* ActualSeqQTensorData */
                                {2048})                                         /* ActualSeqKVTensorData */
                        ),
    FagCaseS1s2Gs1Bn2s2("Fag_s1s2_gs1_bn2s2_Case_019", true,                    /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, true, true),                   /* RunTiling, RunKernel */

                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          10000000100111003434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(1, 1, 1, 128, 128, 64,                          /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_FLOAT16, LayoutType::BSH,      /* Dtype, Layout */
                                0.08838f, 0.8f, 65536, 0,                       /* Scale, KeepProb, PreTokens, NxtTokens */
                                0, 0,                                           /* InnerPrecise, SparseMode */
                                PseShapeType::B_N1_S1_S2,                       /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8,              /* DropMaskShapeType */
                                PaddingMaskShapeType::S1_S2,                    /* PaddingMaskShapeType */
                                AttenMaskShapeType::S1_S2,                      /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,                          /* AttentionMaskDtype */
                                PrefixShapeType::NONE),                         /* PrefixShapeType */
                        FagCase::kTemplatePriority_s1s2_gs1_bn2s2               /* TilingTemplatePriority */
                        ),
    FagCaseS1s2Gs1Bn2s2("Fag_s1s2_gs1_bn2s2_Case_020", true,                    /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, true, true),                   /* RunTiling, RunKernel, Deterministic */
                               ExpectInfo(true,                                 /* ExpectSuccess */
                                          ExpectInfo::kInvalidTilingKey,        /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(1, 1, 1, 128, 128, 64,                          /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_BF16, LayoutType::TND,         /* Dtype, Layout */
                                0.08838f, 0.8f, 65535, 0,                       /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 0,                                           /* InnerPrecise, SparseMode */
                                PseShapeType::NONE,                             /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8,              /* DropMaskShapeType */
                                PaddingMaskShapeType::S1_S2,                    /* PaddingMaskShapeType */
                                AttenMaskShapeType::S1_S2,                      /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,                          /* AttentionMaskDtype */
                                PrefixShapeType::NONE,                          /* PrefixShapeType */
                                {},                                             /* PrefixTensorData */
                                {128},                                          /* ActualSeqQTensorData */
                                {128})                                          /* ActualSeqKVTensorData */
                        )

    );
INSTANTIATE_TEST_SUITE_P(Fag, Ts_Fag_Ascend910B2_s1s2_gs1_bn2s2, Tc_Fag_s1s2_gs1_bn2s2_BatchCase);

// p case Ts_Fag_Ascend910B2_s1s2_gs1_bn2s2_InvalidShape
class Ts_Fag_Ascend910B2_s1s2_gs1_bn2s2_InvalidShape : public Ts_Fag_Ascend910B2_s1s2_gs1_bn2s2 {};
TEST_P(Ts_Fag_Ascend910B2_s1s2_gs1_bn2s2_InvalidShape, Tc_SoftmaxMax_Invalid)
{
    ASSERT_TRUE(case_->Init());
    case_->param.softmaxMax = Tensor("softmaxMax", {case_->param.b, case_->param.n1, case_->param.s1, 1},
                                     "B_N1_S1_1(Invalid)", case_->param.dtype, ge::FORMAT_ND);
    ASSERT_EQ(case_->Run(), case_->reverse.exp.success);
}
const auto Tc_Fag_s1s2_gs1_bn2s2_InvalidShape_BatchCase = ::testing::Values(

    FagCaseS1s2Gs1Bn2s2("FagCaseS1s2Gs1Bn2s2_Case_000", true,                   /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel */
                               ExpectInfo(false,                                /* ExpectSuccess */
                                          ExpectInfo::kInvalidTilingKey,        /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(2, 40, 1, 2048, 2048, 128,                      /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_FLOAT16, LayoutType::BSH,      /* Dtype, Layout */
                                0.08838f, 0.8f, 65504, 0,          /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 0,                              /* InnerPrecise, SparseMode */
                                PseShapeType::NONE,                /* PseShapeType */
                                DropMaskShapeType::B_N1_S1_S2DIV8, /* DropMaskShapeType */
                                PaddingMaskShapeType::S1_S2,       /* PaddingMaskShapeType */
                                AttenMaskShapeType::B_N1_S1_S2,    /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,             /* AttentionMaskDtype */
                                PrefixShapeType::NONE)             /* PrefixShapeType */
                        )

);
INSTANTIATE_TEST_SUITE_P(Fag, Ts_Fag_Ascend910B2_s1s2_gs1_bn2s2_InvalidShape,
                         Tc_Fag_s1s2_gs1_bn2s2_InvalidShape_BatchCase);

class Ts_Fag_Ascend910B2_s1s2_gs1_bn2s2_CheckFail : public Ts_Fag_Ascend910B2_s1s2_gs1_bn2s2 {};
TEST_P(Ts_Fag_Ascend910B2_s1s2_gs1_bn2s2_CheckFail, Tc_BatchCase_Fail)
{
    ASSERT_TRUE(case_->Init());
    ASSERT_EQ(case_->Run(), case_->reverse.exp.success);
}
const auto Tc_Fag_s1s2_gs1_bn2s2_BatchCase_CheckFail = ::testing::Values(
    // 异常拦截场景
    FagCaseS1s2Gs1Bn2s2("Fag_TND_Fail_Case_001", true,                          /* CaseName, Enable */
                        "",                                                     /* DebugInfo */
                        OpInfo(ControlInfo(true, false, true),                  /* RunTiling, RunKernel */
                               ExpectInfo(false,                                /* ExpectSuccess */
                                          10000000100110033434UL,               /* ExpectTilingKey */
                                          ExpectInfo::kInvalidTilingBlockDim)), /* ExpectTilingBlockDim */
                        FaParam(2, 2, 2, 3072, 3072, 128,                       /* B, N2, G, S1, S2, D */
                                ge::DataType::DT_FLOAT16, LayoutType::TND,      /* Dtype, Layout */
                                0.08838f, 1.0f, 65535, 0,   /* Scale, KeepProb, PreTokens, NxtTokens */
                                1, 0,                       /* InnerPrecise, SparseMode */
                                PseShapeType::B_N1_1_S2,    /* PseShapeType */
                                DropMaskShapeType::NONE,    /* DropMaskShapeType */
                                PaddingMaskShapeType::NONE, /* PaddingMaskShapeType */
                                AttenMaskShapeType::S1_S2,  /* AttentionMaskShapeType */
                                ge::DataType::DT_BOOL,      /* AttentionMaskDtype */
                                PrefixShapeType::NONE,      /* PrefixShapeType */
                                {},                         /* PrefixTensorData */
                                {1024, 3072},               /* ActualSeqQTensorData */
                                {1024, 3072})               /* ActualSeqKVTensorData */
                        ));
INSTANTIATE_TEST_SUITE_P(Fag, Ts_Fag_Ascend910B2_s1s2_gs1_bn2s2_CheckFail, Tc_Fag_s1s2_gs1_bn2s2_BatchCase_CheckFail);