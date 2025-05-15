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
 * \file ts_fa_tc_empty_tensor.cpp
 * \brief FlashAttentionScore 正反向用例.
 */

#include "ts_fa.h"

TEST_F(Ts_Fa_Ascend910B3, Tc_fa_EmptyTensor90_001)
{
    /**
     * 用例信息
     */
    // 用例 Shape 和 Attrs 信息
    case_->mParam.b = 2;
    case_->mParam.n2 = 16;
    case_->mParam.g = 1;
    case_->mParam.s1 = 2048;
    case_->mParam.s2 = 2048;
    case_->mParam.d = 32;
    case_->mParam.dtype = ge::DataType::DT_FLOAT16;
    case_->mParam.layoutType = LayoutType::BSH;
    case_->mParam.scale = 1.0f;
    case_->mParam.keepProb = 0.9f;
    case_->mParam.preTokens = 65536;
    case_->mParam.nxtTokens = 65536;
    case_->mParam.innerPrecise = 0;
    case_->mParam.sparseMode = 0;
    case_->mParam.pseShapeType = PseShapeType::NONE;
    case_->mParam.dropMaskShapeType = DropMaskShapeType::NONE;
    case_->mParam.paddingMaskShapeType = PaddingMaskShapeType::NONE;
    case_->mParam.attenMaskShapeType = AttenMaskShapeType::NONE;
    case_->mParam.attenMaskDtype = ge::DataType::DT_BOOL;
    case_->mParam.prefixShapeType = PrefixShapeType::NONE;

    // 用例 期望信息
    case_->mForward.mExp.mTilingKey = 90UL;

    // 用例 信息初始化及修正
    ASSERT_TRUE(case_->Init());
    case_->mParam.query = Tensor("query", {case_->mParam.b, 0, case_->mParam.h1}, "BSH EmptyTensor",
                                 ge::DataType::DT_FLOAT16, ge::FORMAT_ND);
    case_->mParam.key = Tensor("key", {case_->mParam.b, 0, case_->mParam.h1}, "BSH EmptyTensor",
                                 ge::DataType::DT_FLOAT16, ge::FORMAT_ND);
    case_->mParam.dq = Tensor("dq", {case_->mParam.b, 0, case_->mParam.h1}, "BSH EmptyTensor", ge::DataType::DT_FLOAT16,
                              ge::FORMAT_ND);

    // 用例 执行
    ASSERT_TRUE(case_->Run());
}

TEST_F(Ts_Fa_Ascend910B3, Tc_fa_EmptyTensor92_002)
{
    /**
     * 用例信息
     */
    // 用例 Shape 和 Attrs 信息
    case_->mParam.b = 2;
    case_->mParam.n2 = 16;
    case_->mParam.g = 1;
    case_->mParam.s1 = 2048;
    case_->mParam.s2 = 2048;
    case_->mParam.d = 32;
    case_->mParam.dtype = ge::DataType::DT_FLOAT;
    case_->mParam.layoutType = LayoutType::BSH;
    case_->mParam.scale = 1.0f;
    case_->mParam.keepProb = 0.9f;
    case_->mParam.preTokens = 65536;
    case_->mParam.nxtTokens = 65536;
    case_->mParam.innerPrecise = 0;
    case_->mParam.sparseMode = 0;
    case_->mParam.pseShapeType = PseShapeType::NONE;
    case_->mParam.dropMaskShapeType = DropMaskShapeType::NONE;
    case_->mParam.paddingMaskShapeType = PaddingMaskShapeType::NONE;
    case_->mParam.attenMaskShapeType = AttenMaskShapeType::NONE;
    case_->mParam.attenMaskDtype = ge::DataType::DT_BOOL;
    case_->mParam.prefixShapeType = PrefixShapeType::NONE;

    // 用例 期望信息
    case_->mForward.mExp.mTilingKey = 92UL;

    // 用例 信息初始化及修正
    ASSERT_TRUE(case_->Init());
    case_->mParam.query = Tensor("query", {case_->mParam.b, 0, case_->mParam.h1}, "BSH EmptyTensor",
                                 ge::DataType::DT_FLOAT, ge::FORMAT_ND);
    case_->mParam.key = Tensor("key", {case_->mParam.b, 0, case_->mParam.h1}, "BSH EmptyTensor",
                                 ge::DataType::DT_FLOAT, ge::FORMAT_ND);
    case_->mParam.dq = Tensor("dq", {case_->mParam.b, 0, case_->mParam.h1}, "BSH EmptyTensor", ge::DataType::DT_FLOAT,
                              ge::FORMAT_ND);

    // 用例 执行
    ASSERT_TRUE(case_->Run());
}

TEST_F(Ts_Fa_Ascend910B3, Tc_fa_EmptyTensor94_003)
{
    /**
     * 用例信息
     */
    // 用例 Shape 和 Attrs 信息
    case_->mParam.b = 2;
    case_->mParam.n2 = 16;
    case_->mParam.g = 1;
    case_->mParam.s1 = 2048;
    case_->mParam.s2 = 2048;
    case_->mParam.d = 32;
    case_->mParam.dtype = ge::DataType::DT_BF16;
    case_->mParam.layoutType = LayoutType::BSH;
    case_->mParam.scale = 1.0f;
    case_->mParam.keepProb = 0.9f;
    case_->mParam.preTokens = 65536;
    case_->mParam.nxtTokens = 65536;
    case_->mParam.innerPrecise = 0;
    case_->mParam.sparseMode = 0;
    case_->mParam.pseShapeType = PseShapeType::NONE;
    case_->mParam.dropMaskShapeType = DropMaskShapeType::NONE;
    case_->mParam.paddingMaskShapeType = PaddingMaskShapeType::NONE;
    case_->mParam.attenMaskShapeType = AttenMaskShapeType::NONE;
    case_->mParam.attenMaskDtype = ge::DataType::DT_BOOL;
    case_->mParam.prefixShapeType = PrefixShapeType::NONE;

    // 用例 期望信息
    case_->mForward.mExp.mTilingKey = 94UL;

    // 用例 信息初始化及修正
    ASSERT_TRUE(case_->Init());
    case_->mParam.query = Tensor("query", {case_->mParam.b, 0, case_->mParam.h1}, "BSH EmptyTensor",
                                 ge::DataType::DT_BF16, ge::FORMAT_ND);
    case_->mParam.key = Tensor("key", {case_->mParam.b, 0, case_->mParam.h1}, "BSH EmptyTensor",
                                 ge::DataType::DT_BF16, ge::FORMAT_ND);
    case_->mParam.dq = Tensor("dq", {case_->mParam.b, 0, case_->mParam.h1}, "BSH EmptyTensor", ge::DataType::DT_BF16,
                              ge::FORMAT_ND);

    // 用例 执行
    ASSERT_TRUE(case_->Run());
}

TEST_F(Ts_Fa_Ascend910_9591, Tc_fa_EmptyTensor10_001)
{
    /**
     * 用例信息
     */
    // 用例 Shape 和 Attrs 信息
    case_->mParam.b = 2;
    case_->mParam.n2 = 16;
    case_->mParam.g = 1;
    case_->mParam.s1 = 2048;
    case_->mParam.s2 = 2048;
    case_->mParam.d = 32;
    case_->mParam.dtype = ge::DataType::DT_FLOAT16;
    case_->mParam.layoutType = LayoutType::BSH;
    case_->mParam.scale = 1.0f;
    case_->mParam.keepProb = 0.9f;
    case_->mParam.preTokens = 65536;
    case_->mParam.nxtTokens = 65536;
    case_->mParam.innerPrecise = 0;
    case_->mParam.sparseMode = 0;
    case_->mParam.pseShapeType = PseShapeType::NONE;
    case_->mParam.dropMaskShapeType = DropMaskShapeType::NONE;
    case_->mParam.paddingMaskShapeType = PaddingMaskShapeType::NONE;
    case_->mParam.attenMaskShapeType = AttenMaskShapeType::NONE;
    case_->mParam.attenMaskDtype = ge::DataType::DT_BOOL;
    case_->mParam.prefixShapeType = PrefixShapeType::NONE;

    // 用例 期望信息
    std::string tilingkeyStr = "2000000000000001";
    uint64_t tilingkey = std::stoull(tilingkeyStr, nullptr, 16);
    case_->mForward.mExp.mTilingKey = tilingkey;

    // 用例 信息初始化及修正
    ASSERT_TRUE(case_->Init());
    case_->mParam.query = Tensor("query", {case_->mParam.b, 0, case_->mParam.h1}, "BSH EmptyTensor",
                                 ge::DataType::DT_FLOAT16, ge::FORMAT_ND);
    case_->mParam.key = Tensor("key", {case_->mParam.b, 0, case_->mParam.h1}, "BSH EmptyTensor",
                                 ge::DataType::DT_FLOAT16, ge::FORMAT_ND);
    case_->mParam.dq = Tensor("dq", {case_->mParam.b, 0, case_->mParam.h1}, "BSH EmptyTensor", ge::DataType::DT_FLOAT16,
                              ge::FORMAT_ND);

    // 用例 执行
    ASSERT_TRUE(case_->Run());
}

TEST_F(Ts_Fa_Ascend910_9591, Tc_fa_EmptyTensor12_002)
{
    /**
     * 用例信息
     */
    // 用例 Shape 和 Attrs 信息
    case_->mParam.b = 2;
    case_->mParam.n2 = 16;
    case_->mParam.g = 1;
    case_->mParam.s1 = 2048;
    case_->mParam.s2 = 2048;
    case_->mParam.d = 32;
    case_->mParam.dtype = ge::DataType::DT_FLOAT;
    case_->mParam.layoutType = LayoutType::BSH;
    case_->mParam.scale = 1.0f;
    case_->mParam.keepProb = 0.9f;
    case_->mParam.preTokens = 65536;
    case_->mParam.nxtTokens = 65536;
    case_->mParam.innerPrecise = 0;
    case_->mParam.sparseMode = 0;
    case_->mParam.pseShapeType = PseShapeType::NONE;
    case_->mParam.dropMaskShapeType = DropMaskShapeType::NONE;
    case_->mParam.paddingMaskShapeType = PaddingMaskShapeType::NONE;
    case_->mParam.attenMaskShapeType = AttenMaskShapeType::NONE;
    case_->mParam.attenMaskDtype = ge::DataType::DT_BOOL;
    case_->mParam.prefixShapeType = PrefixShapeType::NONE;

    // 用例 期望信息
    std::string tilingkeyStr = "2000000000000002";
    uint64_t tilingkey = std::stoull(tilingkeyStr, nullptr, 16);
    case_->mForward.mExp.mTilingKey = tilingkey;

    // 用例 信息初始化及修正
    ASSERT_TRUE(case_->Init());
    case_->mParam.query = Tensor("query", {case_->mParam.b, 0, case_->mParam.h1}, "BSH EmptyTensor",
                                 ge::DataType::DT_FLOAT, ge::FORMAT_ND);
    case_->mParam.key = Tensor("key", {case_->mParam.b, 0, case_->mParam.h1}, "BSH EmptyTensor",
                                 ge::DataType::DT_FLOAT, ge::FORMAT_ND);
    case_->mParam.dq = Tensor("dq", {case_->mParam.b, 0, case_->mParam.h1}, "BSH EmptyTensor", ge::DataType::DT_FLOAT,
                              ge::FORMAT_ND);

    // 用例 执行
    ASSERT_TRUE(case_->Run());
}

TEST_F(Ts_Fa_Ascend910_9591, Tc_fa_EmptyTensor14_003)
{
    /**
     * 用例信息
     */
    // 用例 Shape 和 Attrs 信息
    case_->mParam.b = 2;
    case_->mParam.n2 = 16;
    case_->mParam.g = 1;
    case_->mParam.s1 = 2048;
    case_->mParam.s2 = 2048;
    case_->mParam.d = 32;
    case_->mParam.dtype = ge::DataType::DT_BF16;
    case_->mParam.layoutType = LayoutType::BSH;
    case_->mParam.scale = 1.0f;
    case_->mParam.keepProb = 0.9f;
    case_->mParam.preTokens = 65536;
    case_->mParam.nxtTokens = 65536;
    case_->mParam.innerPrecise = 0;
    case_->mParam.sparseMode = 0;
    case_->mParam.pseShapeType = PseShapeType::NONE;
    case_->mParam.dropMaskShapeType = DropMaskShapeType::NONE;
    case_->mParam.paddingMaskShapeType = PaddingMaskShapeType::NONE;
    case_->mParam.attenMaskShapeType = AttenMaskShapeType::NONE;
    case_->mParam.attenMaskDtype = ge::DataType::DT_BOOL;
    case_->mParam.prefixShapeType = PrefixShapeType::NONE;

    // 用例 期望信息
    std::string tilingkeyStr = "2000000000000003";
    uint64_t tilingkey = std::stoull(tilingkeyStr, nullptr, 16);
    case_->mForward.mExp.mTilingKey = tilingkey;

    // 用例 信息初始化及修正
    ASSERT_TRUE(case_->Init());
    case_->mParam.query = Tensor("query", {case_->mParam.b, 0, case_->mParam.h1}, "BSH EmptyTensor",
                                 ge::DataType::DT_BF16, ge::FORMAT_ND);
    case_->mParam.key = Tensor("key", {case_->mParam.b, 0, case_->mParam.h1}, "BSH EmptyTensor",
                                 ge::DataType::DT_BF16, ge::FORMAT_ND);
    case_->mParam.dq = Tensor("dq", {case_->mParam.b, 0, case_->mParam.h1}, "BSH EmptyTensor", ge::DataType::DT_BF16,
                              ge::FORMAT_ND);

    // 用例 执行
    ASSERT_TRUE(case_->Run());
}