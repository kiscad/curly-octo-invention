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
 * \file fa_param.h
 * \brief FlashAttentionScore / FlashAttentionScoreGrad 参数信息.
 */

#pragma once

#include <cstdint>
#include <vector>
#include "graph/types.h"
#include "tests/utils/tensor.h"

namespace ascendc::op::test::fa {

class FaParam {
public:
    using Tensor = ascendc::op::test::utils::Tensor;

    /**
     * Pse Alibi 场景下 S1 取值;
     */
    static constexpr int64_t kPseAlibiS1 = 1024;

public:
    enum class PseShapeType {
        NONE,
        B_N1_S1_S2,
        B_N1_1_S2,
        B_N1_ALIBI_S1_S2,
        _1_N1_ALIBI_S1_S2,
        _1_N1_S1_S2,
        S1_S2,
    };

    enum class DropMaskShapeType {
        NONE,
        B_N1_S1_S2DIV8,
        B_N1_S1_S2,
    };

    enum class PaddingMaskShapeType {
        NONE,
        S1_S2,
    };

    enum class AttenMaskShapeType {
        NONE,
        S1_S2,
        _1_1_S1_S2,
        B_1_S1_S2,
        B_N1_S1_S2,
        SPARSE,
        PREFIXCOMPRESS,
    };

    enum class PrefixShapeType {
        NONE,
        B,
    };

    enum class LayoutType {
        BSH,
        SBH,
        BNSD,
        BSND,
        TND,
    };

public:
    /* 设置参数 */
    int64_t b = 0;
    int64_t n2 = 0;
    int64_t g = 0;
    int64_t s1 = 0;
    int64_t s2 = 0;
    int64_t d = 0;
    ge::DataType dtype = ge::DataType::DT_UNDEFINED;
    LayoutType layoutType = LayoutType::SBH;
    float scale = 0.0f;
    float keepProb = 0.0f;
    int64_t preTokens = 0;
    int64_t nxtTokens = 0;
    int64_t innerPrecise = 0;
    int64_t sparseMode = 0;
    PseShapeType pseShapeType = PseShapeType::NONE;
    DropMaskShapeType dropMaskShapeType = DropMaskShapeType::NONE;
    PaddingMaskShapeType paddingMaskShapeType = PaddingMaskShapeType::NONE;
    AttenMaskShapeType attenMaskShapeType = AttenMaskShapeType::NONE;
    ge::DataType attenMaskDtype = ge::DataType::DT_UNDEFINED;
    PrefixShapeType prefixShapeType = PrefixShapeType::NONE;
    std::vector<int64_t> prefixTensorData = {};
    std::vector<int64_t> actualSeqQLenTensorData = {};
    std::vector<int64_t> actualSeqKVLenTensorData = {};

    /* 生成参数 */
    int64_t n1 = 0;
    int64_t h1 = 0;
    int64_t h2 = 0;
    int64_t t1 = 0;
    int64_t t2 = 0;
    std::string layout;

    /* 输入输出 */
    Tensor query, key, value, dy, pse, dropMask, paddingMask, attenMask, prefix, softmaxMax, softmaxSum, softmaxRes,
        attenRes, dq, dk, dv, dPse, actualSeqQLen, actualSeqKvLen;

public:
    FaParam() = default;
    FaParam(int64_t b, int64_t n2, int64_t g, int64_t s1, int64_t s2, int64_t d, ge::DataType dtype,
            LayoutType layoutType, float scale, float keepProb, int64_t preTokens, int64_t nxtTokens,
            int64_t innerPrecise, int64_t sparseMode, PseShapeType pseShapeType, DropMaskShapeType dropMaskShapeType,
            PaddingMaskShapeType paddingMaskShapeType, AttenMaskShapeType attenMaskShapeType,
            ge::DataType attenMaskDtype, PrefixShapeType prefixShapeType);
    FaParam(int64_t b, int64_t n2, int64_t g, int64_t s1, int64_t s2, int64_t d, ge::DataType dtype,
            LayoutType layoutType, float scale, float keepProb, int64_t preTokens, int64_t nxtTokens,
            int64_t innerPrecise, int64_t sparseMode, PseShapeType pseShapeType, DropMaskShapeType dropMaskShapeType,
            PaddingMaskShapeType paddingMaskShapeType, AttenMaskShapeType attenMaskShapeType,
            ge::DataType attenMaskDtype, PrefixShapeType prefixShapeType, std::vector<int64_t> prefixTensorData,
            std::vector<int64_t> actualSeqQLenTensorData, std::vector<int64_t> actualSeqKvLenTensorData);

    virtual bool Init();

    virtual bool IsUnPaddingAttention();
};

} // namespace ascendc::op::test::fa
