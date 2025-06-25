/**
 * Copyright (c) 2023-2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flash_attention_score_grad_tiling_unpadded_attension.cc
 * \brief
 */

#include "flash_attention_score_grad_tiling_s1s2_bn2gs1s2.h"
#include "tiling/tiling_templates_registry.h"

namespace optiling {

constexpr uint32_t ACTUAL_SEQ_QLEN_INDEX = 13;
constexpr uint32_t SPARSEMODE = 7;
constexpr int64_t S_MAX = 8192;

class FlashAttentionScoreGradTilingUnpaddedAttension : public FlashAttentionScoreGradTilingS1s2Bn2gs1s2 {
public:
    explicit FlashAttentionScoreGradTilingUnpaddedAttension(gert::TilingContext *context)
        : FlashAttentionScoreGradTilingS1s2Bn2gs1s2(context)
    {
    }

    bool IsCapable() override
    {
        if (tnd2bsh) {
            OPS_LOG_I(context_, "FlashAttentionScoreGradTilingUnpaddedAttension is not support tnd to bsh.");
            return false;
        }

        auto actualSeqQLenTensor = context_->GetOptionalInputTensor(ACTUAL_SEQ_Q_LEN);
        auto actualSeqKVLenTensor = context_->GetOptionalInputTensor(ACTUAL_SEQ_KV_LEN);
        bool isTND = actualSeqQLenTensor != nullptr && actualSeqQLenTensor->GetShapeSize() > 0 &&
                     actualSeqKVLenTensor != nullptr && actualSeqKVLenTensor->GetShapeSize() > 0;
        if (isTND) {
            if (!isTndSABHit(context_)) {
                const gert::StorageShape *queryShape = context_->GetInputShape(0);
                const gert::StorageShape *keyShape = context_->GetInputShape(1);

                // base shape
                int64_t t1 = queryShape->GetStorageShape().GetDim(0);
                int64_t t2 = keyShape->GetStorageShape().GetDim(0);
                int64_t n1 = queryShape->GetStorageShape().GetDim(1);
                int64_t n2 = keyShape->GetStorageShape().GetDim(1);
                int64_t d = queryShape->GetStorageShape().GetDim(2);
                int64_t g = n1 / n2;

                auto actualSeqQlenTensor = context_->GetOptionalInputTensor(ACTUAL_SEQ_QLEN_INDEX);
                int64_t b = static_cast<int64_t>(actualSeqQlenTensor->GetShapeSize());

                float keep_prob = *context_->GetAttrs()->GetAttrPointer<float>(KEEP_PROB);
                float epsilon = 1e-10f;
                uint32_t sparseMode = *(context_->GetAttrs()->GetAttrPointer<int>(SPARSEMODE));
                int64_t pre_tokens = *context_->GetAttrs()->GetAttrPointer<int64_t>(PRE_TOKENS);
                int64_t next_tokens = *context_->GetAttrs()->GetAttrPointer<int64_t>(NEXT_TOKENS);
                auto pseShape = context_->GetOptionalInputShape(PSE_SHIFT);
                if (d == 128 && (b >= 1) && (b <= 6) && (g >= 4) && (t1 == t2)
                    && (sparseMode == 3) && (1.0f - keep_prob < epsilon) && 
                    (pre_tokens > S_MAX) && (next_tokens == 0) && (pseShape == nullptr)) {
                    auto &actualSeqQLenShape = actualSeqQlenTensor->GetShape().GetStorageShape();
                    const int64_t *actQValue = actualSeqQlenTensor->GetData<int64_t>();
                    auto actualSeqKvlenTensor = context_->GetOptionalInputTensor(ACTUAL_SEQ_KV_LEN);
                    const int64_t *actKvValue = actualSeqKvlenTensor->GetData<int64_t>();

                    for (int64_t i = 0; i < actualSeqQLenShape.GetDim(0); ++i) {
                        if (i > 0 && actQValue[i] == actQValue[i - 1]) {
                            return true;
                        }
                        if (actQValue[i] != actKvValue[i]) {
                            return true;
                        }
                        if (actQValue[i] > S_MAX) {
                            return true;
                        }
                    }
                    return false;
                }
                OPS_LOG_I(context_, "TND layout FlashAttentionScoreGradTilingUnpaddedAttension hit.");
                return true;
            }
        }

        return false;
    };
};

REGISTER_TILING_TEMPLATE_WITH_SOCVERSION(FlashAttentionScoreGrad, FlashAttentionScoreGradTilingUnpaddedAttension, std::vector<int32_t>({(int32_t)platform_ascendc::SocVersion::ASCEND910B, (int32_t)platform_ascendc::SocVersion::ASCEND910_93}), 2000);

} // namespace optiling
