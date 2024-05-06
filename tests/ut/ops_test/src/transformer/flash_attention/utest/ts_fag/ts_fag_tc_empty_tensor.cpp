/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * ascendc_ops is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *
 * http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

/*!
 * \file ts_fag_tc_empty_tensor.cpp.cpp
 * \brief FlashAttentionScoreGrad 反向用例.
 */

#include "ts_fag.h"

TEST_F(Ts_Fag_Ascend910B3, Tc_EmptyTensor_001)
{
    /**
     * 用例信息
     */
    // 用例 Shape 和 Attrs 信息
    case_->param.b = 2;
    case_->param.n2 = 16;
    case_->param.g = 1;
    case_->param.s1 = 2048;
    case_->param.s2 = 2048;
    case_->param.d = 32;
    case_->param.dtype = ge::DataType::DT_FLOAT16;
    case_->param.layoutType = LayoutType::BSH;
    case_->param.scale = 1.0f;
    case_->param.keepProb = 0.9f;
    case_->param.preTokens = 65536;
    case_->param.nxtTokens = 65536;
    case_->param.innerPrecise = 0;
    case_->param.sparseMode = 0;
    case_->param.pseShapeType = PseShapeType::NONE;
    case_->param.dropMaskShapeType = DropMaskShapeType::NONE;
    case_->param.paddingMaskShapeType = PaddingMaskShapeType::NONE;
    case_->param.attenMaskShapeType = AttenMaskShapeType::NONE;
    case_->param.attenMaskDtype = ge::DataType::DT_BOOL;
    case_->param.prefixShapeType = PrefixShapeType::NONE;

    // 用例 期望信息
    case_->reverse.exp.tilingKey = 90UL;

    // 用例 信息初始化及修正
    ASSERT_TRUE(case_->Init());
    case_->param.query = Tensor("query", {case_->param.b, 0, case_->param.h1}, "BSH EmptyTensor",
                                ge::DataType::DT_FLOAT16, ge::FORMAT_ND);
    case_->param.dq =
        Tensor("dq", {case_->param.b, 0, case_->param.h1}, "BSH EmptyTensor", ge::DataType::DT_FLOAT16, ge::FORMAT_ND);
    ASSERT_TRUE(case_->reverseCtx.SetTilingMaxDataSize(ascendc::op::test::utils::Context::kMaxTilingDataSize * 2));

    // 用例 执行
    ASSERT_TRUE(case_->Run());
}
