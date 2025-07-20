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
 * \file flash_attention_score_grad_tiling_s1s2_bn2gs1s2_regbase.h
 * \brief
 */
#include "flash_attention_score_grad_tiling_s1s2_bn2gs1s2_regbase.h"
#include "tiling/tiling_templates_registry.h"
#include "tiling/tiling_type.h"

using namespace optiling::fag;
namespace optiling {
namespace fag {

constexpr size_t RESERVED_WORKSPACE_SIZE = static_cast<size_t>(64 * 1024);
constexpr uint32_t EMPTY_TENSOR = 0;
constexpr uint32_t NORMAL_TENSOR = 1;
constexpr uint32_t MAX_BASIC_BLOCK_SIZE = 1024;

// pse
constexpr uint32_t PSE_DIM_NUM_1 = 1;
constexpr uint32_t PSE_DIM_NUM_2 = 2;
constexpr uint32_t PSE_NORMAL_SHAPE_DIM = 4;

constexpr uint32_t INPUT_IDX_ATTEN_MASK = 7; // 7 是 AttenMask 输入索引
constexpr uint32_t ATTEN_MASK_SHAPE_DIMS_0 = 0;
constexpr uint32_t ATTEN_MASK_SHAPE_DIMS_1 = 1;

constexpr uint32_t ATTEN_MASK_DIM_LENGTH_2 = 2;
constexpr uint32_t ATTEN_MASK_DIM_LENGTH_4 = 4;

constexpr uint32_t INPUT_FROAMT_BN2GS2D = 3; // BNSD
constexpr uint32_t INPUT_FROAMT_S2BN2GD = 2; // SBH
constexpr uint32_t INPUT_FROAMT_BS2N2GD = 1; // BSH  BSND
constexpr uint32_t INPUT_FROAMT_TND = 4;     // TND
constexpr uint32_t INPUT_DIM_0 = 0;          // BSH  BSND
constexpr uint32_t INPUT_DIM_1 = 1;
constexpr uint32_t INPUT_DIM_2 = 2;
constexpr uint32_t INPUT_DIM_3 = 3;
constexpr uint32_t QUANT_BLOCK_SIZE = 128;
constexpr uint32_t DEQUANT_SCALE_SHAPE_DIM = 4;

constexpr uint32_t CORE_INIT_NUM = 40;

constexpr uint32_t QUERY_IDX = 0;
constexpr uint32_t KEY_IDX = 1;
constexpr uint32_t VALUE_IDX = 2;
constexpr uint32_t DROP_MASK_IDX = 5;
constexpr uint32_t PRE_TOKEN_ATTR_IDX = 2;
constexpr uint32_t NEXT_TOKEN_ATTR_IDX = 3;
constexpr uint32_t HEAD_ATTR_IDX = 4;
constexpr uint32_t LAYOUT_ATTR_IDX = 5;
constexpr uint32_t SEED_ATTR_IDX = 9;
constexpr uint32_t OFFSET_ATTR_IDX = 10;
constexpr uint32_t OUTDTYPE_ATTR_IDX = 11;

constexpr uint32_t GM_ALIGN = 512;

constexpr uint32_t TOTAL_BLOCK_DIMENSION = 2;
constexpr uint32_t CALCULATED_BLOCK_DIMENSION = 4;
constexpr uint32_t BEGIN_IDX = 0;
constexpr uint32_t END_IDX = 1;
constexpr uint32_t SUM_S1S2 = 2;
constexpr uint32_t SUM_ALL = 3;
constexpr uint32_t LENGTH_IDX = 2;

constexpr uint32_t FP16_BYTES = 2;
constexpr uint32_t FP32_BYTES = 4;

constexpr uint32_t AICV_RATIO_DEFAULT = 2;
constexpr uint32_t S1CV_RATIO_DEFAULT = 2;
constexpr uint32_t S2CV_RATIO_DEFAULT = 1;
constexpr size_t WORKSPACE_BUFFER = static_cast<size_t>(20 * 1024 * 1024);
constexpr uint32_t BIT_NUMS = 8;
constexpr int64_t ALIGN128 = 128;
constexpr int64_t BN2_MAX_S = 128;
constexpr int64_t BN2_MAX_D = 512;

constexpr uint32_t PRE_BUFFER_SIZE = static_cast<uint32_t>(112 * 1024);
constexpr uint32_t REGBASE_POST_BASE = static_cast<uint32_t>(128 * 128);
constexpr uint32_t CAST_BUFFER_LEN = static_cast<uint32_t>(60 * 1024);
constexpr uint32_t OUTPUT_BUFFER_LEN = static_cast<uint32_t>(30 * 1024);
constexpr int64_t OUTINDEX = static_cast<int64_t>(-1);
constexpr int64_t ALIGN64 = 64;
constexpr int64_t INT64_NUM = 32;
constexpr uint32_t DKDV_OUT = 2;
constexpr uint32_t NUM_TWO = 2;

template <class T>
inline auto CeilDivideBy(T num1, T num2) -> T
{
    if (num2 == 0) {
        return 0;
    }
    return (num1 + num2 - 1) / num2;
}

std::pair<uint32_t, uint32_t> FlashAttentionScoreGradTilingUs1s2Bs2Regbase::GetS1S2TemplateType()
{
    if (fBaseParams.queryType == ge::DT_FLOAT && fBaseParams.d > static_cast<uint32_t>(ConstAxisTemplateNum::NUM256)) {
        fBaseParams.s1TemplateType = ConstAxisTemplateNum::NUM64;
        fBaseParams.s2TemplateType = ConstAxisTemplateNum::NUM128;
        return std::make_pair(static_cast<uint32_t>(ConstAxisTemplateNum::NUM64),
            static_cast<uint32_t>(ConstAxisTemplateNum::NUM128));
    } else if ((AlignTo(fBaseParams.s1, static_cast<int64_t>(ConstAxisTemplateNum::NUM16)) >
                static_cast<int64_t>(ConstAxisTemplateNum::NUM16) ||
                AlignTo(fBaseParams.s2, static_cast<int64_t>(ConstAxisTemplateNum::NUM16)) >
                static_cast<int64_t>(ConstAxisTemplateNum::NUM16)) &&
                AlignTo(fBaseParams.s1, static_cast<int64_t>(ConstAxisTemplateNum::NUM16)) *
                AlignTo(fBaseParams.s2, static_cast<int64_t>(ConstAxisTemplateNum::NUM16)) >=
                static_cast<int64_t>(ConstAxisTemplateNum::NUM128) *
                static_cast<int64_t>(ConstAxisTemplateNum::NUM128)) {
        fBaseParams.s1TemplateType = ConstAxisTemplateNum::NUM128;
        fBaseParams.s2TemplateType = ConstAxisTemplateNum::NUM128;
        return std::make_pair(static_cast<uint32_t>(ConstAxisTemplateNum::NUM128),
            static_cast<uint32_t>(ConstAxisTemplateNum::NUM128));
    }
    return std::make_pair(static_cast<uint32_t>(ConstAxisTemplateNum::NUM128),
        static_cast<uint32_t>(ConstAxisTemplateNum::NUM128));
}

uint32_t FlashAttentionScoreGradTilingUs1s2Bs2Regbase::GetDTemplateType()
{
    if (fBaseParams.d <= static_cast<uint32_t>(ConstAxisTemplateNum::NUM64)) {
        fBaseParams.dTemplateType = ConstAxisTemplateNum::NUM64;
        return static_cast<uint32_t>(ConstAxisTemplateNum::NUM64);
    } else if (fBaseParams.d <= static_cast<uint32_t>(ConstAxisTemplateNum::NUM128)) {
        fBaseParams.dTemplateType = ConstAxisTemplateNum::NUM128;
        return static_cast<uint32_t>(ConstAxisTemplateNum::NUM128);
    } else if (fBaseParams.d <= static_cast<uint32_t>(ConstAxisTemplateNum::NUM192)) {
        fBaseParams.dTemplateType = ConstAxisTemplateNum::NUM192;
        return static_cast<uint32_t>(ConstAxisTemplateNum::NUM192);
    } else if (fBaseParams.d <= static_cast<uint32_t>(ConstAxisTemplateNum::NUM256)) {
        fBaseParams.dTemplateType = ConstAxisTemplateNum::NUM256;
        return static_cast<uint32_t>(ConstAxisTemplateNum::NUM256);
    } else if (fBaseParams.d <= static_cast<uint32_t>(ConstAxisTemplateNum::NUM512)) {
        fBaseParams.dTemplateType = ConstAxisTemplateNum::NUM512;
        return static_cast<uint32_t>(ConstAxisTemplateNum::NUM512);
    }
    return static_cast<uint32_t>(ConstAxisTemplateNum::NUM512);
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::SetQKVStartIdx()
{
    s1s2BNGS1S2BaseParams_->set_qStartIdx(0);
    s1s2BNGS1S2BaseParams_->set_kvStartIdx(0);
    auto qStartIdxTensor = context_->GetOptionalInputTensor(static_cast<size_t>(InputIndex::Q_START_IDX));
    if (qStartIdxTensor == nullptr) {
        OPS_LOG_W(context_, "[%s]qStartIdxTensor is null pointer", "FlashAttentionScoreGradTilingS1s2Bn2gs1s2");
        return;
    }
    auto &qStartIdxShape = qStartIdxTensor->GetShape().GetStorageShape();
    if (qStartIdxShape.GetDimNum() != 1) {
        OPS_LOG_W(context_, "[%s]qStartIdxShape is invalid %lu %ld", "FlashAttentionScoreGradTilingS1s2Bn2gs1s2",
                  qStartIdxShape.GetDimNum(), qStartIdxShape.GetDim(0));
        return;
    }
    /* Get Data from tensor. */
    const int64_t *value = qStartIdxTensor->GetData<int64_t>();
    if (value == nullptr) {
        OPS_LOG_W(context_, "[%s]qStartIdxShape data is null pointer", "FlashAttentionScoreGradTilingS1s2Bn2gs1s2");
        return;
    }
    fBaseParams.qStartIdx = value[0];

    auto kvStartIdxTensor = context_->GetOptionalInputTensor(static_cast<size_t>(InputIndex::KV_START_IDX));
    if (kvStartIdxTensor == nullptr) {
        OPS_LOG_W(context_, "[%s]kvStartIdxTensor is null pointer", "FlashAttentionScoreGradTilingS1s2Bn2gs1s2");
        return;
    }
    auto &kvStartIdxShape = kvStartIdxTensor->GetShape().GetStorageShape();
    if (kvStartIdxShape.GetDimNum() != 1) {
        OPS_LOG_W(context_, "[%s]kvStartIdxShape is invalid %lu %ld", "FlashAttentionScoreGradTilingS1s2Bn2gs1s2",
                  kvStartIdxShape.GetDimNum(), kvStartIdxShape.GetDim(0));
        return;
    }
    /* Get Data from tensor. */
    const int64_t *kvValue = kvStartIdxTensor->GetData<int64_t>();
    if (kvValue == nullptr) {
        OPS_LOG_W(context_, "[%s]qStartIdxShape data is null pointer", "FlashAttentionScoreGradTilingS1s2Bn2gs1s2");
        return;
    }
    fBaseParams.kvStartIdx = kvValue[0];

    s1s2BNGS1S2BaseParams_->set_qStartIdx(fBaseParams.qStartIdx);
    s1s2BNGS1S2BaseParams_->set_kvStartIdx(fBaseParams.kvStartIdx);
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::ProcessDropoutIsDivisibleBy8()
{
    const char *inputLayout = context_->GetAttrs()->GetAttrPointer<char>(LAYOUT_ATTR_IDX);
    if (strcmp(inputLayout, "TND") == 0) {
        for (int64_t i = 0; i < fBaseParams.b; i++)
            if (fBaseParams.actualSeqKvlen[i] % BIT_NUMS != 0) {
                fBaseParams.dropoutIsDivisibleBy8 = 0;
                break;
            }
    } else {
        if (fBaseParams.s2 % BIT_NUMS != 0) {
            fBaseParams.dropoutIsDivisibleBy8 = 0;
        }
    }
    return;
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::ProcessQuantInfo()
{
    DetermineMode();
    fBaseParams.outDtype = fBaseParams.inputDtype;
    if (context_->GetAttrs()->GetAttrNum() > OUTDTYPE_ATTR_IDX &&
        (fBaseParams.queryType == ge::DT_FLOAT8_E5M2 || fBaseParams.queryType == ge::DT_FLOAT8_E4M3FN)) {
        int64_t outDType = *(context_->GetAttrs()->GetAttrPointer<int>(OUTDTYPE_ATTR_IDX));
        if (outDType == 0) {
            fBaseParams.outDtype = DtypeEnum::FLOAT16_PRECISION;
        } else if (outDType == 1) {
            fBaseParams.outDtype = DtypeEnum::BFLOAT16;
        } else {
            OPS_LOG_E("GetOutDType", "outDType value is not valid, got %ld, try setting it to 0(fp16) or 1(bf16)",
                outDType);
            return ge::GRAPH_FAILED;
        }
    } else {
        // 非FP8场景无需check scale
        return ge::GRAPH_SUCCESS;
    }
    auto quantScaleShapeCheckRet = QuantScaleShapeValidCheck();
    if (quantScaleShapeCheckRet != ge::GRAPH_SUCCESS) {
        return quantScaleShapeCheckRet;
    }
    auto quantScaleDtypeCheckRet = QuantScaleDtypeValidCheck();
    if (quantScaleDtypeCheckRet != ge::GRAPH_SUCCESS) {
        return quantScaleDtypeCheckRet;
    }
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::ProcessDropoutInfo()
{
    bool hasDrop = fBaseParams.keepProb < 1;
    // dropout mask
    fBaseParams.keepProbUint8 = static_cast<int64_t>(fBaseParams.keepProb * UINT8_MAX);
    if (context_->GetAttrs()->GetAttrNum() > SEED_ATTR_IDX) {
        fBaseParams.seed = *(context_->GetAttrs()->GetAttrPointer<int>(SEED_ATTR_IDX));
    }
    if (context_->GetAttrs()->GetAttrNum() > OFFSET_ATTR_IDX) {
        fBaseParams.offset = *(context_->GetAttrs()->GetAttrPointer<int>(OFFSET_ATTR_IDX));
    }
    auto dropMask = context_->GetOptionalInputDesc(DROP_MASK_IDX);
    auto dropMaskShape = context_->GetOptionalInputShape(DROP_MASK_IDX);
    if (dropMask != nullptr && dropMaskShape != nullptr && dropMaskShape->GetStorageShape().GetDimNum() != 0) {
        if (!hasDrop) {
            OPS_LOG_E(context_, "DropMask parameter is invalid, please check keepProb value.");
            return ge::GRAPH_FAILED;
        }
        auto dropMaskDType = dropMask->GetDataType();
        OPS_ERR_IF(dropMaskDType != ge::DT_UINT8,
                OPS_REPORT_VECTOR_INNER_ERR(context_, "FAG invalid dropMask dtype[%s], only support uint8.",
                ge::TypeUtils::DataTypeToSerialString(dropMaskDType).c_str()),
            return ge::GRAPH_FAILED);
        int64_t dropMaskDim = dropMaskShape->GetStorageShape().GetDimNum();
        int64_t dropMaskShapeSize = 1;
        for (int64_t i = 0; i < dropMaskDim; ++i) {
            int64_t dimValue = dropMaskShape->GetStorageShape().GetDim(i);
            dropMaskShapeSize *= dimValue;
        }
        auto shapeSize = AlignUp(fBaseParams.dropMaskSize, static_cast<int64_t>(BIT_NUMS)) / BIT_NUMS;
        if (dropMaskShapeSize < shapeSize) {
            OPS_LOG_E(context_, "FAG input dropMask shapeSize is invalid, it should not be less than %ld, but got %ld.",
                shapeSize, dropMaskShapeSize);
            return ge::GRAPH_FAILED;
        }
        s1s2BNGS1S2BaseParams_->set_dropMaskOuter(static_cast<uint8_t>(true));
    } else {
        s1s2BNGS1S2BaseParams_->set_dropMaskOuter(static_cast<uint8_t>(false));
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::ProcessOptionalInput()
{    
    const char *inputLayout = context_->GetAttrs()->GetAttrPointer<char>(LAYOUT_ATTR_IDX);
    if (strcmp(inputLayout, "TND") == 0) {
        fBaseParams.qSize = static_cast<uint64_t>(fBaseParams.t1) * fBaseParams.n2 * fBaseParams.g * fBaseParams.d;
        fBaseParams.kSize = static_cast<uint64_t>(fBaseParams.t2) * fBaseParams.n2 * 1 * fBaseParams.d;
        fBaseParams.vSize = static_cast<uint64_t>(fBaseParams.t2) * fBaseParams.n2 * 1 * fBaseParams.d1;
        fBaseParams.dropMaskSize = static_cast<uint64_t>(fBaseParams.n2) * fBaseParams.g * fBaseParams.sumS1S2Product;
    } else {
        fBaseParams.qSize =
            static_cast<uint64_t>(fBaseParams.b) * fBaseParams.n2 * fBaseParams.g * fBaseParams.s1 * fBaseParams.d;
        fBaseParams.kSize = static_cast<uint64_t>(fBaseParams.b) * fBaseParams.n2 * 1 * fBaseParams.s2 * fBaseParams.d;
        fBaseParams.vSize = static_cast<uint64_t>(fBaseParams.b) * fBaseParams.n2 * 1 * fBaseParams.s2 * fBaseParams.d1;
        fBaseParams.dropMaskSize =
            static_cast<uint64_t>(fBaseParams.b) * fBaseParams.n2 * fBaseParams.g * fBaseParams.s2 * fBaseParams.s1;
    }

    // mBaseParams is used for matmal tiling module
    auto queryType = context_->GetInputDesc(0)->GetDataType();
    fBaseParams.queryType = queryType;
    fBaseParams.calTypeSize = FP32_BYTES;

    fBaseParams.scaleValue = *(context_->GetAttrs()->GetAttrPointer<float>(0));
    fBaseParams.keepProb = *(context_->GetAttrs()->GetAttrPointer<float>(1));

    fBaseParams.dropoutIsDivisibleBy8 = 1;
    if (fBaseParams.keepProb < 1) {
        ProcessDropoutIsDivisibleBy8();
    }

    auto ret = ProcessDropoutInfo();
    if (ret != ge::GRAPH_SUCCESS) {
        PrintShapeInfo();
        return ret;
    }

    ret = ProcessQuantInfo();
    if (ret != ge::GRAPH_SUCCESS) {
        PrintShapeInfo();
        return ret;
    }

    // token_info
    fBaseParams.s1Token = *(context_->GetAttrs()->GetAttrPointer<int64_t>(PRE_TOKEN_ATTR_IDX));
    fBaseParams.s2Token = *(context_->GetAttrs()->GetAttrPointer<int64_t>(NEXT_TOKEN_ATTR_IDX));

    ret = ProcessSparseModeInfo();
    if (ret != ge::GRAPH_SUCCESS) {
        PrintShapeInfo();
        return ret;
    }
    ret = ProcessTokensInfo();
    if (ret != ge::GRAPH_SUCCESS) {
        PrintShapeInfo();
        return ret;
    }
    SetQKVStartIdx();
    ret = ProcessPseInfo(inputLayout);
    if (ret != ge::GRAPH_SUCCESS) {
        PrintShapeInfo();
        return ret;
    }

    fBaseParams.isSparse = SetSparseParams();
    OPS_LOG_D("Sparse FLAG", "FAG Us1s2Bbn2gs1s2 sparse mode = %u, sparse %s.", fBaseParams.sparseMode,
              fBaseParams.isSparse ? "enable" : "disable");

    if (fBaseParams.isSparse == false && fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::PREFIX_COMPRESS)) {
        OPS_LOG_E(context_, "Sparse capability must be supported under prefix compress mode, pls check input params");
        return ge::GRAPH_FAILED;
    }

    if (CheckAttenMaskShape() != ge::GRAPH_SUCCESS) {
        PrintShapeInfo();
        return ge::GRAPH_FAILED;
    }

    fBaseParams.isBn2 = (fBaseParams.s1 <= BN2_MAX_S && fBaseParams.s2 <= BN2_MAX_S)
                        && fBaseParams.d <= BN2_MAX_D && fBaseParams.n1 == fBaseParams.n2
                        && (queryType != ge::DT_FLOAT)
                        && (fBaseParams.d == fBaseParams.d1)
                        && !(queryType == ge::DT_FLOAT8_E5M2 || queryType == ge::DT_FLOAT8_E4M3FN);
    if (fBaseParams.isBn2) {
        fBaseParams.isDeterministic = false;
        if ((fBaseParams.layoutType == INPUT_FROAMT_TND && fBaseParams.d > ALIGN128)
            || fBaseParams.dropoutIsDivisibleBy8 == 0) {
            fBaseParams.isBn2 = false;
        }
    }
    SetSplitAxis(queryType);

    return (strcmp(inputLayout, "TND") == 0) ?
               CheckTndShapeValid(context_, fBaseParams.t1, fBaseParams.n1, fBaseParams.d) :
               CheckShapeValid(context_, fBaseParams.b, fBaseParams.n1, fBaseParams.s1, fBaseParams.d);
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::SetSplitAxis(uint32_t queryType)
{
    if (!fBaseParams.isDeterministic && fBaseParams.d <= BN2_MAX_D && fBaseParams.layoutType == INPUT_FROAMT_TND &&
        fBaseParams.n1 == fBaseParams.n2 &&
        (queryType != ge::DT_FLOAT) && !(queryType == ge::DT_FLOAT8_E5M2 || queryType == ge::DT_FLOAT8_E4M3FN)) {
        fBaseParams.splitAxis = SplitAxisEnum::BN2S2;
    } else if (fBaseParams.isBn2) {
        fBaseParams.splitAxis = SplitAxisEnum::BN2;
    } else {
        fBaseParams.splitAxis = SplitAxisEnum::BN2GS1S2;
    }
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::QuantScaleShapeValidCheck()
{
    auto deqScaleQShape = context_->GetOptionalInputShape(static_cast<size_t>(InputIndex::D_SCALE_Q));
    auto deqScaleKShape = context_->GetOptionalInputShape(static_cast<size_t>(InputIndex::D_SCALE_K));
    auto deqScaleVShape = context_->GetOptionalInputShape(static_cast<size_t>(InputIndex::D_SCALE_V));
    auto deqScaleDyShape = context_->GetOptionalInputShape(static_cast<size_t>(InputIndex::D_SCALE_DY));
    auto deqScaleOShape = context_->GetOptionalInputShape(static_cast<size_t>(InputIndex::D_SCALE_O));
    if (deqScaleQShape != nullptr && deqScaleKShape != nullptr && deqScaleVShape != nullptr && deqScaleDyShape != nullptr 
        && deqScaleOShape != nullptr) {
        auto deqScaleQStorageShape = deqScaleQShape->GetStorageShape();
        auto deqScaleKStorageShape = deqScaleKShape->GetStorageShape();
        auto deqScaleVStorageShape = deqScaleVShape->GetStorageShape();
        auto deqScaleDyStorageShape = deqScaleDyShape->GetStorageShape();
        auto deqScaleOStorageShape = deqScaleOShape->GetStorageShape();

        int64_t deqScaleQDimNum = deqScaleQStorageShape.GetDimNum();
        if (deqScaleQDimNum != 0) {
            OPS_LOG_E_IF(deqScaleQDimNum != DEQUANT_SCALE_SHAPE_DIM,
                context_, return ge::GRAPH_FAILED, "Invalid deqScaleQ dimNum [%ld], only support 4 dims.", deqScaleQDimNum);
            int64_t deqScaleQDim0 = deqScaleQStorageShape.GetDim(INPUT_DIM_0);
            int64_t deqScaleQDim1 = deqScaleQStorageShape.GetDim(INPUT_DIM_1);
            int64_t deqScaleQDim2 = deqScaleQStorageShape.GetDim(INPUT_DIM_2);
            int64_t deqScaleQDim3 = deqScaleQStorageShape.GetDim(INPUT_DIM_3);
            OPS_LOG_E_IF(deqScaleQDim0 != fBaseParams.b || deqScaleQDim1 != fBaseParams.n1 ||
                deqScaleQDim2 != (fBaseParams.s1 + QUANT_BLOCK_SIZE - 1) / QUANT_BLOCK_SIZE || deqScaleQDim3 != 1, context_, return ge::GRAPH_FAILED,
                "Invalid deqScaleQ shape [%ld,%ld,%ld,%ld], only support [B,N1,ceil(S1/128),1].", deqScaleQDim0, deqScaleQDim1, deqScaleQDim2, deqScaleQDim3);
        }
        int64_t deqScaleKDimNum = deqScaleKStorageShape.GetDimNum();
        if (deqScaleKDimNum != 0) {
            OPS_LOG_E_IF(deqScaleKDimNum != DEQUANT_SCALE_SHAPE_DIM,
                context_, return ge::GRAPH_FAILED, "Invalid deqScaleK dimNum [%ld], only support 4 dims.", deqScaleKDimNum);
            int64_t deqScaleKDim0 = deqScaleKStorageShape.GetDim(INPUT_DIM_0);
            int64_t deqScaleKDim1 = deqScaleKStorageShape.GetDim(INPUT_DIM_1);
            int64_t deqScaleKDim2 = deqScaleKStorageShape.GetDim(INPUT_DIM_2);
            int64_t deqScaleKDim3 = deqScaleKStorageShape.GetDim(INPUT_DIM_3);
            OPS_LOG_E_IF(deqScaleKDim0 != fBaseParams.b || deqScaleKDim1 != fBaseParams.n2 ||
                deqScaleKDim2 != (fBaseParams.s2 + QUANT_BLOCK_SIZE - 1) / QUANT_BLOCK_SIZE || deqScaleKDim3 != 1, context_, return ge::GRAPH_FAILED,
                "Invalid deqScaleK shape [%ld,%ld,%ld,%ld], only support [B,N2,ceil(S2/128),1].", deqScaleKDim0, deqScaleKDim1, deqScaleKDim2, deqScaleKDim3);
        }

        OPS_LOG_E_IF(!(deqScaleQStorageShape == deqScaleDyStorageShape && deqScaleDyStorageShape == deqScaleOStorageShape),
            context_, return ge::GRAPH_FAILED, "deqScaleQShape, deqScaleDyShape and deqScaleOShape are not equal, only support [B,N1,ceil(S1/128),1]");
        OPS_LOG_E_IF(deqScaleKStorageShape != deqScaleVStorageShape,
            context_, return ge::GRAPH_FAILED, "deqScaleKShape and deqScaleVShape are not equal, only support [B,N2,ceil(S2/128),1]");
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::QuantScaleDtypeValidCheck()
{
    auto deqScaleQInput = context_->GetOptionalInputDesc(static_cast<size_t>(InputIndex::D_SCALE_Q));
    auto deqScaleKInput = context_->GetOptionalInputDesc(static_cast<size_t>(InputIndex::D_SCALE_K));
    auto deqScaleVInput = context_->GetOptionalInputDesc(static_cast<size_t>(InputIndex::D_SCALE_V));
    auto deqScaleDyInput = context_->GetOptionalInputDesc(static_cast<size_t>(InputIndex::D_SCALE_DY));
    auto deqScaleOInput = context_->GetOptionalInputDesc(static_cast<size_t>(InputIndex::D_SCALE_O));
    if (deqScaleQInput != nullptr && deqScaleKInput != nullptr && deqScaleVInput != nullptr && deqScaleDyInput != nullptr &&
        deqScaleOInput != nullptr) {
        auto deqScaleQDtype = deqScaleQInput->GetDataType();
        auto deqScaleKDtype = deqScaleKInput->GetDataType();
        auto deqScaleVDtype = deqScaleVInput->GetDataType();
        auto deqScaleDyDtype = deqScaleDyInput->GetDataType();
        auto deqScaleODtype = deqScaleOInput->GetDataType();
        OPS_LOG_E_IF(deqScaleQDtype != ge::DT_FLOAT || deqScaleKDtype != ge::DT_FLOAT ||
            deqScaleVDtype != ge::DT_FLOAT || deqScaleDyDtype != ge::DT_FLOAT || deqScaleODtype != ge::DT_FLOAT, context_, return ge::GRAPH_FAILED, 
            "Invalid deqScaleDType [deqScaleQDtype:%s, deqScaleKDtype:%s, deqScaleVDtype:%s, deqScaleDyDtype:%s, deqScaleODtype:%s], only support FLOAT32.", 
            ge::TypeUtils::DataTypeToSerialString(deqScaleQDtype).c_str(), ge::TypeUtils::DataTypeToSerialString(deqScaleKDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(deqScaleVDtype).c_str(), ge::TypeUtils::DataTypeToSerialString(deqScaleDyDtype).c_str(),
            ge::TypeUtils::DataTypeToSerialString(deqScaleODtype).c_str());
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::GetShapeAttrsInfo()
{
    fBaseParams.isDeterministic = (context_->GetDeterministic() == 1);
    const gert::StorageShape *queryShape = context_->GetInputShape(QUERY_IDX); // [B, N2, G, S1, D]
    const gert::StorageShape *keyShape = context_->GetInputShape(KEY_IDX);     // [B, N2, 1, S2, D]
    const gert::StorageShape *valueShape = context_->GetInputShape(VALUE_IDX);     // [B, N2, 1, S2, D_V]

    int64_t headNum = *context_->GetAttrs()->GetAttrPointer<int>(HEAD_ATTR_IDX);
    const char *inputLayout = context_->GetAttrs()->GetAttrPointer<char>(LAYOUT_ATTR_IDX);

    if (strcmp(inputLayout, "SBH") == 0) {
        OPS_LOG_D("inputLayout == SBH queryShape");
        fBaseParams.layoutType = INPUT_FROAMT_S2BN2GD;
        fBaseParams.b = queryShape->GetStorageShape().GetDim(INPUT_DIM_1);
        fBaseParams.g =
            queryShape->GetStorageShape().GetDim(INPUT_DIM_2) / keyShape->GetStorageShape().GetDim(INPUT_DIM_2);
        fBaseParams.n2 = headNum / fBaseParams.g;
        fBaseParams.s1 = queryShape->GetStorageShape().GetDim(INPUT_DIM_0);
        fBaseParams.d = queryShape->GetStorageShape().GetDim(INPUT_DIM_2) / headNum; // H=N*D
        fBaseParams.d1 = valueShape->GetStorageShape().GetDim(INPUT_DIM_2) / fBaseParams.n2; // H=N2*D1
        fBaseParams.s2 = keyShape->GetStorageShape().GetDim(INPUT_DIM_0);
    } else if (strcmp(inputLayout, "BSH") == 0) {
        OPS_LOG_D("inputLayout == BSH queryShape");
        fBaseParams.layoutType = INPUT_FROAMT_BS2N2GD;
        fBaseParams.b = queryShape->GetStorageShape().GetDim(INPUT_DIM_0);
        fBaseParams.g =
            queryShape->GetStorageShape().GetDim(INPUT_DIM_2) / keyShape->GetStorageShape().GetDim(INPUT_DIM_2);
        fBaseParams.n2 = headNum / fBaseParams.g;
        fBaseParams.s1 = queryShape->GetStorageShape().GetDim(INPUT_DIM_1);
        fBaseParams.d = queryShape->GetStorageShape().GetDim(INPUT_DIM_2) / headNum; // H=N*D
        fBaseParams.d1 = valueShape->GetStorageShape().GetDim(INPUT_DIM_2) / fBaseParams.n2; // H=N2*D1
        fBaseParams.s2 = keyShape->GetStorageShape().GetDim(INPUT_DIM_1);
    } else if (strcmp(inputLayout, "BNSD") == 0) {
        OPS_LOG_D("inputLayout == BNSD queryShape");
        fBaseParams.layoutType = INPUT_FROAMT_BN2GS2D;
        fBaseParams.b = queryShape->GetStorageShape().GetDim(INPUT_DIM_0);
        fBaseParams.n2 = keyShape->GetStorageShape().GetDim(INPUT_DIM_1);
        fBaseParams.g =
            queryShape->GetStorageShape().GetDim(INPUT_DIM_1) / keyShape->GetStorageShape().GetDim(INPUT_DIM_1);
        fBaseParams.s1 = queryShape->GetStorageShape().GetDim(INPUT_DIM_2);
        fBaseParams.d = queryShape->GetStorageShape().GetDim(INPUT_DIM_3);
        fBaseParams.d1 = valueShape->GetStorageShape().GetDim(INPUT_DIM_3);
        fBaseParams.s2 = keyShape->GetStorageShape().GetDim(INPUT_DIM_2);
        OPS_LOG_D("inputLayout == BNSD queryShape", "%ld, %ld, %ld, %ld,",
                  queryShape->GetStorageShape().GetDim(INPUT_DIM_0), queryShape->GetStorageShape().GetDim(INPUT_DIM_1),
                  queryShape->GetStorageShape().GetDim(INPUT_DIM_2), queryShape->GetStorageShape().GetDim(INPUT_DIM_3));
    } else if (strcmp(inputLayout, "TND") == 0) {
        OPS_LOG_D("inputLayout == TND");
        fBaseParams.layoutType = INPUT_FROAMT_TND;

        auto actualSeqQlenTensor = context_->GetOptionalInputTensor(static_cast<size_t>(InputIndex::ACTUAL_SEQ_Q_LEN));
        auto actualSeqKvlenTensor = context_->GetOptionalInputTensor(static_cast<size_t>(InputIndex::ACTUAL_SEQ_KV_LEN));
        if (actualSeqQlenTensor == nullptr || actualSeqKvlenTensor == nullptr) {
            OPS_LOG_E("inputLayout = TND", "actualSeqQlenTensor or actualSeqKvlenTensor is nullptr");
            return ge::GRAPH_PARAM_INVALID;
        }

        const size_t seqQShapeSize = actualSeqQlenTensor->GetShapeSize();
        const size_t kvSeqShapeSize = actualSeqKvlenTensor->GetShapeSize();
        if (seqQShapeSize != kvSeqShapeSize) {
            OPS_LOG_E("inputLayout = TND", "actualSeqQlenTensor shapeSize is not equal actualSeqKvlenTensor");
            return ge::GRAPH_PARAM_INVALID;
        }

        const int64_t *qValue = actualSeqQlenTensor->GetData<int64_t>();
        const int64_t *kvValue = actualSeqKvlenTensor->GetData<int64_t>();

        int64_t lastQLen = 0;
        int64_t lastKvLen = 0;
        for (size_t i = 0; i < seqQShapeSize; i++) {
            if (i == static_cast<size_t>(0)) {
                fBaseParams.actualSeqQlen.push_back(qValue[i]);
                fBaseParams.actualSeqKvlen.push_back(kvValue[i]);
            } else {
                lastQLen = fBaseParams.actualSeqQlen[i - 1];
                lastKvLen = fBaseParams.actualSeqKvlen[i - 1];
                fBaseParams.actualSeqQlen.push_back(qValue[i] - qValue[i - 1]);
                fBaseParams.actualSeqKvlen.push_back(kvValue[i] - kvValue[i - 1]);
                fBaseParams.isAllSame = (kvValue[i] - kvValue[i - 1] == lastKvLen) &&
                            (qValue[i] - qValue[i - 1] == lastQLen) && fBaseParams.isAllSame;
            }
            fBaseParams.sumS1S2Product += fBaseParams.actualSeqQlen[i] * fBaseParams.actualSeqKvlen[i];
        }

        fBaseParams.s1 = *std::max_element(fBaseParams.actualSeqQlen.begin(), fBaseParams.actualSeqQlen.end());
        fBaseParams.s2 = *std::max_element(fBaseParams.actualSeqKvlen.begin(), fBaseParams.actualSeqKvlen.end());
        fBaseParams.t1 = qValue[seqQShapeSize - 1];
        fBaseParams.t2 = kvValue[seqQShapeSize - 1];
        fBaseParams.b = seqQShapeSize;
        fBaseParams.n2 = keyShape->GetStorageShape().GetDim(INPUT_DIM_1);
        fBaseParams.g =
            queryShape->GetStorageShape().GetDim(INPUT_DIM_1) / keyShape->GetStorageShape().GetDim(INPUT_DIM_1);
        fBaseParams.d = queryShape->GetStorageShape().GetDim(INPUT_DIM_2);
        fBaseParams.d1 = valueShape->GetStorageShape().GetDim(INPUT_DIM_2);
    } else {
        OPS_LOG_D("inputLayout == BSND queryShape");
        // inputLayout = "BSND"
        fBaseParams.layoutType = INPUT_FROAMT_BS2N2GD;
        fBaseParams.b = queryShape->GetStorageShape().GetDim(INPUT_DIM_0);
        fBaseParams.n2 = keyShape->GetStorageShape().GetDim(INPUT_DIM_2);
        fBaseParams.g =
            queryShape->GetStorageShape().GetDim(INPUT_DIM_2) / keyShape->GetStorageShape().GetDim(INPUT_DIM_2);
        fBaseParams.s1 = queryShape->GetStorageShape().GetDim(INPUT_DIM_1);
        fBaseParams.d = queryShape->GetStorageShape().GetDim(INPUT_DIM_3);
        fBaseParams.d1 = valueShape->GetStorageShape().GetDim(INPUT_DIM_3);
        fBaseParams.s2 = keyShape->GetStorageShape().GetDim(INPUT_DIM_1);
    }

    fBaseParams.n1 = fBaseParams.n2 * fBaseParams.g;
    return ProcessOptionalInput();
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::GetPlatformInfo()
{
    uint32_t coreNum = CORE_INIT_NUM; // 40 is init core num

    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        auto compileInfoPtr = reinterpret_cast<const FlashAttentionScoreGradCompileInfo *>(context_->GetCompileInfo());
        OPS_ERR_IF(compileInfoPtr == nullptr, OPS_REPORT_CUBE_INNER_ERR(context_, "compile_info is null"),
                   return ge::GRAPH_FAILED);
        socVersion = compileInfoPtr->socVersion;
        fBaseParams.coreNum = compileInfoPtr->aivNum;
        fBaseParams.aicNum = compileInfoPtr->aicNum;
        fBaseParams.ubSize = compileInfoPtr->ubSize;
        fBaseParams.l1Size = compileInfoPtr->l1Size;
        fBaseParams.l0aSize = compileInfoPtr->l0aSize;
        fBaseParams.l0cSize = compileInfoPtr->l0cSize;
        fBaseParams.l2CacheSize = compileInfoPtr->l2CacheSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        socVersion = ascendcPlatform.GetSocVersion();
        coreNum = ascendcPlatform.GetCoreNumAiv();
        fBaseParams.coreNum = coreNum;
        fBaseParams.aicNum = ascendcPlatform.GetCoreNumAic();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, fBaseParams.ubSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, fBaseParams.l1Size);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, fBaseParams.l0aSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, fBaseParams.l0cSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, fBaseParams.l2CacheSize);
    }
    OPS_ERR_IF(
        (fBaseParams.coreNum == 0) || (fBaseParams.aicNum == 0), OPS_REPORT_VECTOR_INNER_ERR(context_, "num of coreNum(aivNum) is %lu, num of aicNum is %lu.",
                                           fBaseParams.coreNum, fBaseParams.aicNum),
               return ge::GRAPH_FAILED);

    OPS_ERR_IF(fBaseParams.ubSize <= 0, OPS_REPORT_VECTOR_INNER_ERR(context_, "ubSize is invalid."),
               return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool FlashAttentionScoreGradTilingUnpaddedAttensionRegbase::IsCapable()
{
    auto actualSeqQLenTensor = context_->GetOptionalInputTensor(static_cast<size_t>(InputIndex::ACTUAL_SEQ_Q_LEN));
    OPS_LOG_D(context_, "coreNum is %lu", fBaseParams.coreNum);
    if (socVersion == platform_ascendc::SocVersion::ASCEND910_95 && actualSeqQLenTensor != nullptr &&
        actualSeqQLenTensor->GetShapeSize() != 0) {
        OPS_LOG_D("FlashAttentionScoreGradTilingUnpaddedAttensionRegbase hit");
        return true;
    }
    return false;
};

bool FlashAttentionScoreGradTilingUs1s2Bs2Regbase::IsCapable()
{
    // 基础模板 全部支持
    if (socVersion == platform_ascendc::SocVersion::ASCEND910_95) {
        OPS_LOG_D("FlashAttentionScoreGradTilingUs1s2Bs2Regbase hit");
        return true;
    }
    return false;
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::DoOpTiling()
{
    DoSplit();
    auto ret = DoSparse();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    DoPreTiling();
    DoPostTiling();
    DetermineMode();
    return ge::GRAPH_SUCCESS;
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::DoSplit()
{
    fBaseParams.s1CvRatio = S1CV_RATIO_DEFAULT;
    fBaseParams.s2CvRatio = S2CV_RATIO_DEFAULT;
    std::tuple<uint32_t, uint32_t, uint32_t> bestSplitRes = FuzzyForBestSplit();
    int64_t s1Inner = std::get<0>(bestSplitRes);
    int64_t s1CvInner =
        s1Inner * fBaseParams.s1CvRatio > fBaseParams.s1 ? fBaseParams.s1 : s1Inner * fBaseParams.s1CvRatio;
    int64_t s1Outer = (fBaseParams.s1 + s1CvInner - 1) / s1CvInner;
    int64_t s1TailTmp = fBaseParams.s1 % s1Inner;
    int64_t s1CvTailTmp = fBaseParams.s1 % s1CvInner;
    fBaseParams.s1Tail = s1TailTmp == 0 ? s1Inner : s1TailTmp;
    fBaseParams.s1CvTail = s1CvTailTmp == 0 ? s1CvInner : s1CvTailTmp;
    fBaseParams.s1Inner = s1Inner;
    fBaseParams.s1CvInner = s1CvInner;
    fBaseParams.s1Outer = s1Outer;

    int64_t s2Inner = std::get<1>(bestSplitRes);
    int64_t cvS2Inner =
        s2Inner * fBaseParams.s2CvRatio > fBaseParams.s2 ? fBaseParams.s2 : s2Inner * fBaseParams.s2CvRatio;
    int64_t s2Outer = (fBaseParams.s2 + cvS2Inner - 1) / cvS2Inner;
    int64_t s2TailTmp = fBaseParams.s2 % s2Inner;
    int64_t s2CvTailTmp = fBaseParams.s2 % cvS2Inner;
    fBaseParams.s2Tail = s2TailTmp == 0 ? s2Inner : s2TailTmp;
    fBaseParams.s2CvTail = s2CvTailTmp == 0 ? cvS2Inner : s2CvTailTmp;
    fBaseParams.s2Outer = s2Outer;
    fBaseParams.cvS2Inner = cvS2Inner;
    fBaseParams.s2Inner = s2Inner;

    uint32_t sfmgdInner = std::get<2>(bestSplitRes);
    fBaseParams.sfmgdInner = sfmgdInner;
}

bool FlashAttentionScoreGradTilingUs1s2Bs2Regbase::DoBn2s2Sparse() {
    if (fBaseParams.splitAxis != SplitAxisEnum::BN2S2) {
        return false;
    }
    if (fBaseParams.isSparse) {
        if (fBaseParams.layoutType == INPUT_FROAMT_TND) {
            return GetBlockInfoOfBNS4TND();
        }
    } else {
        int64_t blockStarts[CORE_LIST_NUM];
        int64_t blockEnds[CORE_LIST_NUM];
        // block split
        int64_t fusedOuter = fBaseParams.b * fBaseParams.n2 * fBaseParams.g * fBaseParams.s2Outer;
        int64_t bns2Factor = (fusedOuter + fBaseParams.aicNum - 1) / fBaseParams.aicNum;
        int64_t blockOuter = (fusedOuter + bns2Factor - 1) / bns2Factor;
        int64_t totalBlock = fusedOuter * fBaseParams.s1Outer;
        int64_t blockFactor = bns2Factor * fBaseParams.s1Outer;

        for (int64_t i = 0; i < blockOuter; i++) {
            blockStarts[i] = blockFactor * i;
            blockEnds[i] = std::min(blockFactor * (i + 1), totalBlock);
        }
        for (uint32_t i = static_cast<uint32_t>(blockOuter); i < CORE_LIST_NUM; i++) {
            blockStarts[i] = 0;
            blockEnds[i] = 0;
        }

        std::copy(std::begin(blockStarts), std::end(blockStarts), std::begin(fBaseParams.blockStarts));
        std::copy(std::begin(blockEnds), std::end(blockEnds), std::begin(fBaseParams.blockEnds));

        fBaseParams.blockOuter = blockOuter;
        fBaseParams.blockFactor = blockFactor;
        fBaseParams.maxValidBBLen = blockFactor;
        return true;
    }
    return false;
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::DoSparse()
{
    fBaseParams.deterSparseType = GetDeterSparseTilingKey();
    CalcleDeterParam();
    if (DoBn2s2Sparse() && fBaseParams.blockOuter >= fBaseParams.aicNum) {
        return ge::GRAPH_SUCCESS;
    }
    fBaseParams.splitAxis = fBaseParams.isBn2 ? SplitAxisEnum::BN2 : SplitAxisEnum::BN2GS1S2;
    if (fBaseParams.isSparse) {
        if (fBaseParams.layoutType == INPUT_FROAMT_TND) {
            GetSparseUnpadBlockInfo();
        } else {
            if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::PREFIX) ||
                fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::PREFIX_COMPRESS)) {
                GetSparsePrefixBlockInfo();
            } else {
                GetSparseBlockInfo();
            }
        }
    } else {
        int64_t blockStarts[CORE_LIST_NUM];
        int64_t blockEnds[CORE_LIST_NUM];
        // block split
        int64_t fusedOuter = fBaseParams.b * fBaseParams.n2 * fBaseParams.g * fBaseParams.s1Outer * fBaseParams.s2Outer;
        int64_t blockFactor = (fusedOuter + fBaseParams.aicNum - 1) / fBaseParams.aicNum;
        int64_t blockOuter = (fusedOuter + blockFactor - 1) / blockFactor;

        fBaseParams.blockOuter = blockOuter;
        fBaseParams.blockFactor = blockFactor;
        fBaseParams.maxValidBBLen = blockFactor;

        for (int64_t i = 0; i < blockOuter; i++) {
            blockStarts[i] = blockFactor * i;
            blockEnds[i] = std::min(blockFactor * (i + 1), fusedOuter);
        }
        for (uint32_t i = static_cast<uint32_t>(blockOuter); i < CORE_LIST_NUM; i++) {
            blockStarts[i] = 0;
            blockEnds[i] = 0;
        }

        std::copy(std::begin(blockStarts), std::end(blockStarts), std::begin(fBaseParams.blockStarts));
        std::copy(std::begin(blockEnds), std::end(blockEnds), std::begin(fBaseParams.blockEnds));
    }
    // each bit init 1
    std::fill(std::begin(fBaseParams.dqIsNeedDeter), std::end(fBaseParams.dqIsNeedDeter), static_cast<uint64_t>(-1));
    std::fill(std::begin(fBaseParams.dkDvIsNeedDeter), std::end(fBaseParams.dkDvIsNeedDeter),
        static_cast<uint64_t>(-1));
    if (fBaseParams.deterSparseType == static_cast<uint32_t>(DeterSparseType::DETER_OLD)) {
        GetIsDeterArr();
    }
    return ge::GRAPH_SUCCESS;
}

bool FlashAttentionScoreGradTilingUs1s2Bs2Regbase::CheckUnpadSparseLeftAndRight(int64_t s1oDimIdx,
    int64_t s2IdxLeft, int64_t s2IdxRight, int64_t bIdx)
{
    int64_t actualS1Len = fBaseParams.actualSeqQlen[bIdx];
    int64_t actualS2Len = fBaseParams.actualSeqKvlen[bIdx];
    if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::PREFIX_COMPRESS)) {
        int64_t s2IgnoredEndLen =
            actualS1Len - static_cast<int64_t>(fBaseParams.s1Inner * S1CV_RATIO_DEFAULT * (s1oDimIdx + 1));
        int64_t s2EndLen = 0;
        if (actualS2Len > s2IgnoredEndLen) {
            s2EndLen = actualS2Len - s2IgnoredEndLen;
        }
        s2EndLen =
            std::min(std::max(s2EndLen, static_cast<int64_t>(fBaseParams.prefixN[bIdx])), actualS2Len);
        bool isValid = s2IdxLeft < s2EndLen;
        return isValid;
    }
    int64_t actualCalcS1Token = fBaseParams.s1Token;
    int64_t actualCalcS2Token = fBaseParams.s2Token;
    // sparse_mode == band 或者 RIGHT_DOWN_CASUAL时，token以右下角为基本，需要校正
    if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CASUAL_BAND) &&
        bIdx != fBaseParams.bandIdx) {
        actualCalcS1Token = static_cast<int64_t>(INT32_MAX) + actualS1Len - actualS2Len;
        actualCalcS2Token = static_cast<int64_t>(0) - actualS1Len + actualS2Len;
    } else if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND_LEFT_UP_CASUAL) &&
        bIdx != fBaseParams.bandIdx) {
        actualCalcS1Token = INT32_MAX;
        actualCalcS2Token = 0;
    } else if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CAUSAL) ||
        fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND) ||
        (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CASUAL_BAND) &&
        bIdx == fBaseParams.bandIdx) ||
        (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND_LEFT_UP_CASUAL) &&
        bIdx == fBaseParams.bandIdx)) {
        actualCalcS1Token = fBaseParams.s1Token + actualS1Len - actualS2Len;
        actualCalcS2Token = fBaseParams.s2Token - actualS1Len + actualS2Len;
    }
    int64_t s2SparseLeft =
        std::max(fBaseParams.s1Inner * S1CV_RATIO_DEFAULT * s1oDimIdx - actualCalcS1Token, static_cast<int64_t>(0));
    s2SparseLeft = AlignTo(s2SparseLeft, ALIGN64);
    int64_t s2SparseRight =
        AlignTo(std::min(fBaseParams.s1Inner * S1CV_RATIO_DEFAULT * (s1oDimIdx + 1), fBaseParams.s1) + actualCalcS2Token,
                static_cast<int64_t>(64));
    s2SparseRight = std::min(s2SparseRight, actualS2Len);
    bool isValid = s2IdxLeft < s2SparseRight && s2IdxRight > s2SparseLeft;
    return isValid;
}

bool FlashAttentionScoreGradTilingUs1s2Bs2Regbase::CheckSparseLeftAndRight(int64_t s1oDimIdx,
    int64_t s2IdxLeft, int64_t s2IdxRight, int64_t bIdx, int64_t blockIdx)
{
    if (fBaseParams.layoutType == INPUT_FROAMT_TND) {
        return CheckUnpadSparseLeftAndRight(s1oDimIdx, s2IdxLeft, s2IdxRight, bIdx);
    } else {
        if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CAUSAL) ||
            fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::PREFIX) ||
            fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::PREFIX_COMPRESS)) {
            int64_t s2IgnoredEndLen = static_cast<int64_t>(fBaseParams.s1) -
                                        static_cast<int64_t>(fBaseParams.s1Inner * S1CV_RATIO_DEFAULT * (s1oDimIdx + 1));
            int64_t s2EndLen = static_cast<int64_t>(fBaseParams.s2) > s2IgnoredEndLen ?
                                    static_cast<int64_t>(fBaseParams.s2) - s2IgnoredEndLen :
                                    0;
            if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::PREFIX) ||
                fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::PREFIX_COMPRESS)) {
                int64_t curBIdx =
                    blockIdx / (fBaseParams.n2 * fBaseParams.g * fBaseParams.s1Outer * fBaseParams.s2Outer);
                s2EndLen = std::min(std::max(s2EndLen, static_cast<int64_t>(fBaseParams.prefixN[curBIdx])),
                                    static_cast<int64_t>(fBaseParams.s2));
            }
            bool isValid = s2IdxLeft < s2EndLen;
            return isValid;
        } else {
            int64_t s2SparseLeft =
                std::max(fBaseParams.s1Inner * S1CV_RATIO_DEFAULT * s1oDimIdx - fBaseParams.s1Token, static_cast<int64_t>(0));
            s2SparseLeft = AlignTo(s2SparseLeft, ALIGN64);
            int64_t s2SparseRight =
                AlignTo(std::min(fBaseParams.s1Inner * S1CV_RATIO_DEFAULT * (s1oDimIdx + 1), fBaseParams.s1) + fBaseParams.s2Token,
                        static_cast<int64_t>(64));
            s2SparseRight = std::min(s2SparseRight, fBaseParams.s2);
            bool isValid = s2IdxLeft < s2SparseRight && s2IdxRight > s2SparseLeft;
            return isValid;
        }
    }
}

bool FlashAttentionScoreGradTilingUs1s2Bs2Regbase::IsValidUnpad(int64_t blockIdx)
{
    int64_t resbaseIdx = blockIdx;
    for (int64_t bIdx = 0; bIdx < fBaseParams.b; bIdx++) {
        int64_t actualS1Len = fBaseParams.actualSeqQlen[bIdx];
        int64_t actualS2Len = fBaseParams.actualSeqKvlen[bIdx];
        int64_t s1OuterTmp = (actualS1Len + fBaseParams.s1Inner * S1CV_RATIO_DEFAULT - 1) / (fBaseParams.s1Inner * S1CV_RATIO_DEFAULT);
        int64_t s2OuterTmp = (actualS2Len + fBaseParams.s2Inner * S2CV_RATIO_DEFAULT - 1) / (fBaseParams.s2Inner * S2CV_RATIO_DEFAULT);
        int64_t totalBaseIdx = fBaseParams.n2 * fBaseParams.g * s1OuterTmp * s2OuterTmp;
        if (resbaseIdx < totalBaseIdx) {
            int64_t gDimTail = resbaseIdx % (s1OuterTmp * s2OuterTmp);
            int64_t s2oDimIdx = gDimTail / s1OuterTmp;
            int64_t s1oDimIdx = gDimTail % s1OuterTmp;
            int64_t s2IdxLeft = s2oDimIdx * fBaseParams.s2Inner * S2CV_RATIO_DEFAULT;
            int64_t s2IdxRight = std::min((s2oDimIdx + 1) * fBaseParams.s2Inner * S2CV_RATIO_DEFAULT, actualS2Len);
            if (fBaseParams.attenMaskOptional != EMPTY_TENSOR) {
                return CheckSparseLeftAndRight(s1oDimIdx, s2IdxLeft, s2IdxRight, bIdx);
            } else {
                return true;
            }
        } else {
            resbaseIdx -= totalBaseIdx;
        }
    }
    return false;
}

bool FlashAttentionScoreGradTilingUs1s2Bs2Regbase::IsValid(int64_t blockIdx)
{
    if (fBaseParams.layoutType == INPUT_FROAMT_TND) {
        return IsValidUnpad(blockIdx);
    } else {
        int64_t gDimTail = blockIdx % (fBaseParams.s1Outer * fBaseParams.s2Outer);
        int64_t s2oDimIdx = gDimTail / fBaseParams.s1Outer;
        int64_t s1oDimIdx = gDimTail % fBaseParams.s1Outer;
        int64_t s2IdxLeft = s2oDimIdx * fBaseParams.s2Inner * S2CV_RATIO_DEFAULT;
        int64_t s2IdxRight = std::min((s2oDimIdx + 1) * fBaseParams.s2Inner * S2CV_RATIO_DEFAULT, fBaseParams.s2);
        if (fBaseParams.attenMaskOptional != EMPTY_TENSOR) {
            return CheckSparseLeftAndRight(s1oDimIdx, s2IdxLeft, s2IdxRight,
                static_cast<int64_t>(0), blockIdx);
        }
        return true;
    }
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::GetOffset(int64_t &currentDqOffset, int64_t &currentDkDvOffset,
                                                           int64_t blockIdx)
{
    int64_t boIdx = 0;
    int64_t bDimTail = 0;
    int64_t n2oIdx = 0;
    int64_t n2DimTail = 0;
    int64_t goIdx = 0;
    int64_t gDimTail = 0;
    int64_t s2oIdx = 0;
    int64_t s1oIdx = 0;

    int64_t bOffset = 0;
    int64_t n2Offset = 0;
    int64_t gOffset = 0;
    int64_t s1Offset = 0;
    int64_t s2Offset = 0;
    if (fBaseParams.layoutType == INPUT_FROAMT_TND) {
        int64_t resbaseIdx = blockIdx;
        for (int64_t bIdx = 0; bIdx < fBaseParams.b; bIdx++) {
            int64_t actualS1Len = fBaseParams.actualSeqQlen[bIdx];
            int64_t actualS2Len = fBaseParams.actualSeqKvlen[bIdx];
            int64_t s1OuterTmp = (actualS1Len + fBaseParams.s1Inner * S1CV_RATIO_DEFAULT - 1) / (fBaseParams.s1Inner * S1CV_RATIO_DEFAULT);
            int64_t s2OuterTmp = (actualS2Len + fBaseParams.s2Inner - 1) / fBaseParams.s2Inner;
            int64_t totalBaseIdx = fBaseParams.n2 * fBaseParams.g * s1OuterTmp * s2OuterTmp;
            if (resbaseIdx < totalBaseIdx) {
                boIdx = bIdx;
                bDimTail = resbaseIdx;
                n2oIdx = bDimTail / (fBaseParams.g * s1OuterTmp * s2OuterTmp);
                n2DimTail = bDimTail % (fBaseParams.g * s1OuterTmp * s2OuterTmp);
                goIdx = n2DimTail / (s1OuterTmp * s2OuterTmp);
                gDimTail = n2DimTail % (s1OuterTmp * s2OuterTmp);
                s2oIdx = gDimTail / s1OuterTmp;
                s1oIdx = gDimTail % s1OuterTmp;
                break;
            } else {
                resbaseIdx -= totalBaseIdx;
            }
        }
        // caculate dq offset
        for (int64_t bIdx = 0; bIdx < boIdx; bIdx++) {
            bOffset += fBaseParams.actualSeqQlen[bIdx] * (fBaseParams.n2 * fBaseParams.g * fBaseParams.d);
        }
        s1Offset = s1oIdx * fBaseParams.s1Inner * S1CV_RATIO_DEFAULT * (fBaseParams.n2 * fBaseParams.g * fBaseParams.d);
        n2Offset = n2oIdx * fBaseParams.g * fBaseParams.d;
        gOffset = goIdx * fBaseParams.d;
        currentDqOffset = bOffset + n2Offset + gOffset + s1Offset;
        // caculate dk dv offset
        bOffset = 0;
        for (int64_t bIdx = 0; bIdx < boIdx; bIdx++) {
            bOffset += fBaseParams.actualSeqKvlen[bIdx] * (fBaseParams.n2 * fBaseParams.d);
        }
        s2Offset = s2oIdx * fBaseParams.s2Inner * fBaseParams.n2 * fBaseParams.d;
        n2Offset = n2oIdx * fBaseParams.d;
        currentDkDvOffset = bOffset + n2Offset + s2Offset;
    } else {
        boIdx = blockIdx / (fBaseParams.n2 * fBaseParams.g * fBaseParams.s1Outer * fBaseParams.s2Outer);
        bDimTail = blockIdx % (fBaseParams.n2 * fBaseParams.g * fBaseParams.s1Outer * fBaseParams.s2Outer);
        n2oIdx = bDimTail / (fBaseParams.g * fBaseParams.s1Outer * fBaseParams.s2Outer);
        n2DimTail = bDimTail % (fBaseParams.g * fBaseParams.s1Outer * fBaseParams.s2Outer);
        goIdx = n2DimTail / (fBaseParams.s1Outer * fBaseParams.s2Outer);
        gDimTail = n2DimTail % (fBaseParams.s1Outer * fBaseParams.s2Outer);
        s2oIdx = gDimTail / fBaseParams.s1Outer;
        s1oIdx = gDimTail % fBaseParams.s1Outer;
        // caculate dq offset
        if (fBaseParams.layoutType == INPUT_FROAMT_BN2GS2D) {
            bOffset = boIdx * (fBaseParams.n2 * fBaseParams.g * fBaseParams.s1 * fBaseParams.d);
            n2Offset = n2oIdx * (fBaseParams.g * fBaseParams.s1 * fBaseParams.d);
            gOffset = goIdx * (fBaseParams.s1 * fBaseParams.d);
            s1Offset = s1oIdx * fBaseParams.s1Inner * S1CV_RATIO_DEFAULT * fBaseParams.d;
        } else if (fBaseParams.layoutType == INPUT_FROAMT_S2BN2GD) {
            s1Offset = s1oIdx * fBaseParams.s1Inner * S1CV_RATIO_DEFAULT * (fBaseParams.b * fBaseParams.n2 * fBaseParams.g * fBaseParams.d);
            bOffset = boIdx * (fBaseParams.n2 * fBaseParams.g * fBaseParams.d);
            n2Offset = n2oIdx * (fBaseParams.g * fBaseParams.d);
            gOffset = goIdx * fBaseParams.d;
        } else if (fBaseParams.layoutType == INPUT_FROAMT_BS2N2GD) {
            bOffset = boIdx * (fBaseParams.n2 * fBaseParams.g * fBaseParams.s1 * fBaseParams.d);
            s1Offset = s1oIdx * fBaseParams.s1Inner * S1CV_RATIO_DEFAULT * (fBaseParams.n2 * fBaseParams.g * fBaseParams.d);
            n2Offset = n2oIdx * (fBaseParams.g * fBaseParams.d);
            gOffset = goIdx * fBaseParams.d;
        }
        currentDqOffset = bOffset + n2Offset + gOffset + s1Offset;
        // caculate dk dv offset
        if (fBaseParams.layoutType == INPUT_FROAMT_BN2GS2D) {
            bOffset = boIdx * (fBaseParams.n2 * fBaseParams.s2 * fBaseParams.d);
            n2Offset = n2oIdx * (fBaseParams.s2 * fBaseParams.d);
            s2Offset = s2oIdx * fBaseParams.s2Inner * fBaseParams.d;
        } else if (fBaseParams.layoutType == INPUT_FROAMT_S2BN2GD) {
            s2Offset = s2oIdx * fBaseParams.s2Inner * (fBaseParams.b * fBaseParams.n2 * fBaseParams.d);
            bOffset = boIdx * (fBaseParams.n2 * fBaseParams.d);
            n2Offset = n2oIdx * fBaseParams.d;
        } else if (fBaseParams.layoutType == INPUT_FROAMT_BS2N2GD) {
            bOffset = boIdx * (fBaseParams.n2 * fBaseParams.s2 * fBaseParams.d);
            s2Offset = s2oIdx * fBaseParams.s2Inner * (fBaseParams.n2 * fBaseParams.d);
            n2Offset = n2oIdx * fBaseParams.d;
        }
        currentDkDvOffset = bOffset + n2Offset + s2Offset;
    }
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::JudgeIsNeedDeter(std::array<int64_t, CORE_LIST_NUM>& dqOffset, std::array<int64_t, CORE_LIST_NUM>& dkDvOffset, std::array<int64_t, CORE_LIST_NUM>& dqOffsetpre,
    std::array<int64_t, CORE_LIST_NUM>& dkDvOffsetpre, int64_t calcNum, bool &noNeedDeter, bool &dqNeedDeterpre, bool &dkDvNeedDeterpre)
{   
    bool dqNeedDeter = false;
    bool dkDvNeedDeter = false;
    for (uint16_t i = 0; i < fBaseParams.blockOuter - 1; i++) {
        for (uint16_t j = i + 1; j < fBaseParams.blockOuter; j++) {
            if (!dqNeedDeter && dqOffset[i] == dqOffset[j] && dqOffset[i] != OUTINDEX) {
                dqNeedDeter = true;
            }
            if (!dkDvNeedDeter && dkDvOffset[i] == dkDvOffset[j] && dkDvOffset[i] != OUTINDEX) {
                dkDvNeedDeter = true;
            }
        }
    }
    if (calcNum != 0 && ((!dqNeedDeter && dqNeedDeterpre) || (!dkDvNeedDeter && dkDvNeedDeterpre))) {
        for (uint16_t i = 0; i < fBaseParams.blockOuter; i++) {
            for (uint16_t j = 0; j < fBaseParams.blockOuter; j++) {
                if (!dqNeedDeter && dqNeedDeterpre && dqOffset[i] == dqOffsetpre[j] && dqOffset[i] != OUTINDEX) {
                    dqNeedDeter = true;
                }
                if (!dkDvNeedDeter && dkDvNeedDeterpre && dkDvOffset[i] == dkDvOffsetpre[j] && dkDvOffset[i] != OUTINDEX) {
                    dkDvNeedDeter = true;
                }
            }
        }
    }

    dqNeedDeterpre = dqNeedDeter;
    dkDvNeedDeterpre = dkDvNeedDeter;

    for (uint16_t i = 0; i < fBaseParams.blockOuter; i++) {
        dqOffsetpre[i] = dqOffset[i];
        dkDvOffsetpre[i] = dkDvOffset[i];
    }
    noNeedDeter = noNeedDeter && !dqNeedDeter && !dkDvNeedDeter;
    // caculate index and position
    int64_t index = calcNum / 64;
    int64_t bitPosition = calcNum % 64;
    if (index >= 0 && index < INT64_NUM) {
        if (dqNeedDeter) {
            fBaseParams.dqIsNeedDeter[index] |= (1ULL << bitPosition);
        } else {
            fBaseParams.dqIsNeedDeter[index] &= ~(1ULL << bitPosition);
        }
        if (dkDvNeedDeter) {
            fBaseParams.dkDvIsNeedDeter[index] |= (1ULL << bitPosition);
        } else {
            fBaseParams.dkDvIsNeedDeter[index] &= ~(1ULL << bitPosition);
        }
    } else {
        OPS_LOG_I("JudgeIsNeedDeter", "calcNum = %ld out of bounds", calcNum);
    }
}

uint32_t FlashAttentionScoreGradTilingUs1s2Bs2Regbase::GetDeterSparseTilingKey()
{
    if (!fBaseParams.isDeterministic) {
        return static_cast<uint32_t>(DeterSparseType::NO_DETER);
    }

    if (fBaseParams.layoutType == INPUT_FROAMT_TND ||
        (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CAUSAL) &&
         fBaseParams.s1Outer < fBaseParams.s2Outer) || fBaseParams.n1 != fBaseParams.n2) {
        return static_cast<uint32_t>(DeterSparseType::DETER_OLD);
    }

    if (!fBaseParams.isSparse) {
        return static_cast<uint32_t>(DeterSparseType::DETER_DENSE);
    }
 
    if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::LEFT_UP_CAUSAL) ||
        fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CAUSAL) ||
        (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::NO_MASK) &&
         fBaseParams.s1Token >= fBaseParams.s1 && fBaseParams.s2Token == 0)) {
        return static_cast<uint32_t>(DeterSparseType::DETER_CAUSAL);
    } else if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND) ||
               fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::NO_MASK)) {
        return static_cast<uint32_t>(DeterSparseType::DETER_BAND);
    }
    return static_cast<uint32_t>(DeterSparseType::DETER_OLD);
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::CalcleDeterParam()
{
    if (!fBaseParams.isDeterministic ||
        fBaseParams.deterSparseType == static_cast<uint32_t>(DeterSparseType::DETER_OLD)) {
        return;
    }
    CalcleCausalDeterParam();
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::CalcleCausalDeterParam()
{
    if (fBaseParams.deterSparseType != static_cast<uint32_t>(DeterSparseType::DETER_CAUSAL) ||
        fBaseParams.layoutType == INPUT_FROAMT_TND) {
        return;
    }

    int64_t m = fBaseParams.s1Outer;
    int64_t n = fBaseParams.s2Outer;
    int64_t k = fBaseParams.aicNum;
    int64_t b = fBaseParams.b * fBaseParams.n1;

    if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CAUSAL) && m > n) {
        m = n;
    } else if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::NO_MASK) ||
               fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::LEFT_UP_CAUSAL) && n > m) {
        n = m;
    }

    int64_t sizeTri1 = n * m - n * (n - 1) / MULT_BASE;
    int64_t b1 = b / k;
    int64_t b2 = b % k;
    int64_t rUpper = b1 * sizeTri1;
    int64_t t = n / k;
    int64_t ell = n % k;
    int64_t t1 = n / (MULT_BASE * k);
    int64_t t3 = t % MULT_BASE;
    int64_t n1 = t * k;
    int64_t sizeTri2 = n1 * m - n1 * (n1 - 1) / MULT_BASE;

    rUpper += b2 * sizeTri2 / k;
    if (b2 % MULT_BASE == 1) {
        if (t3 == 1) {
            int64_t m1 = m - t1 * MULT_BASE * k;
            if (ell == 0) {
                rUpper += m1;
            } else {
                rUpper += std::max(m1, MULT_BASE * m1 - MULT_BASE * k + 1);
            }
            b2 = b2 - 1;
        } else {
            rUpper += (MULT_BASE * m - n1 + 1) * t / MULT_BASE;
        }
    }

    int64_t ell1, L;
    if (ell % MULT_BASE == 0) {
        ell1 = ell / MULT_BASE;
        L = MULT_BASE * (m - n) + ell + 1;
    } else {
        ell1 = ell / MULT_BASE + 1;
        L = MULT_BASE * (m - n) + ell;
    }
    rUpper += CeilDivideBy(ell1 * b2, k) * L;
    fBaseParams.deterMaxRound = rUpper;
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::GetIsDeterArr()
{
    std::array<int64_t, CORE_LIST_NUM> dqOffset;
    std::array<int64_t, CORE_LIST_NUM> dkDvOffset;
    std::array<int64_t, CORE_LIST_NUM> dqOffsetpre;
    std::array<int64_t, CORE_LIST_NUM> dkDvOffsetpre;
    std::array<int64_t, CORE_LIST_NUM> loopIdx;
    bool dqNeedDeterpre = false;
    bool dkDvNeedDeterpre = false;
    int64_t calcNum = 0;
    std::fill(std::begin(loopIdx), std::end(loopIdx), static_cast<int64_t>(0));
    while (calcNum < fBaseParams.maxValidBBLen) {
        for (uint16_t cBlockIdx = 0; cBlockIdx < fBaseParams.blockOuter; cBlockIdx++) {
            while (!IsValid(fBaseParams.blockStarts[cBlockIdx] + loopIdx[cBlockIdx]) && (fBaseParams.blockStarts[cBlockIdx]
                        + loopIdx[cBlockIdx] < fBaseParams.blockEnds[cBlockIdx])) {
                loopIdx[cBlockIdx]++;
            }
            if (fBaseParams.blockStarts[cBlockIdx] + loopIdx[cBlockIdx] >= fBaseParams.blockEnds[cBlockIdx]) {
                dqOffset[cBlockIdx] = OUTINDEX;
                dkDvOffset[cBlockIdx] = OUTINDEX;
                continue;
            }
            int64_t validBlockIdx = fBaseParams.blockStarts[cBlockIdx] + loopIdx[cBlockIdx];
            GetOffset(dqOffset[cBlockIdx], dkDvOffset[cBlockIdx], validBlockIdx);
            loopIdx[cBlockIdx]++;
        }
        JudgeIsNeedDeter(dqOffset, dkDvOffset, dqOffsetpre, dkDvOffsetpre, calcNum, fBaseParams.noNeedDeter, dqNeedDeterpre, dkDvNeedDeterpre);
        calcNum++;
    }
}

bool FlashAttentionScoreGradTilingUs1s2Bs2Regbase::CheckExceedL2Cache()
{
    std::array<int64_t, CORE_LIST_NUM> dqOffset;
    std::array<int64_t, CORE_LIST_NUM> dkDvOffset;
    std::array<int64_t, CORE_LIST_NUM> loopIdx;
    std::set<int> dqOffsetSet;
    std::set<int> dkDvOffsetSet;
    int64_t usedl2CacheSize = 0;
    int64_t calcNum = 0;
    int32_t inputSize = FP16_BYTES;
    std::fill(std::begin(loopIdx), std::end(loopIdx), static_cast<int64_t>(0));

    if (fBaseParams.queryType == ge::DT_FLOAT) {
        inputSize = FP32_BYTES;
    } else if (fBaseParams.queryType == ge::DT_BF16) {
        inputSize = FP16_BYTES;
    } else if (fBaseParams.queryType == ge::DT_FLOAT8_E5M2 || fBaseParams.queryType == ge::DT_FLOAT8_E4M3FN) {
        inputSize = 1;
    }

    bool isExceed = false;
    while (calcNum < fBaseParams.maxValidBBLen) {
        for (uint16_t cBlockIdx = 0; cBlockIdx < fBaseParams.blockOuter; cBlockIdx++) {
            while (!IsValid(fBaseParams.blockStarts[cBlockIdx] + loopIdx[cBlockIdx]) &&
                   (fBaseParams.blockStarts[cBlockIdx] + loopIdx[cBlockIdx] < fBaseParams.blockEnds[cBlockIdx])) {
                loopIdx[cBlockIdx]++;
            }
            if (fBaseParams.blockStarts[cBlockIdx] + loopIdx[cBlockIdx] >= fBaseParams.blockEnds[cBlockIdx]) {
                dqOffset[cBlockIdx] = OUTINDEX;
                dkDvOffset[cBlockIdx] = OUTINDEX;
                continue;
            }
            int64_t validBlockIdx = fBaseParams.blockStarts[cBlockIdx] + loopIdx[cBlockIdx];
            GetOffset(dqOffset[cBlockIdx], dkDvOffset[cBlockIdx], validBlockIdx);
            loopIdx[cBlockIdx]++;

            if (dqOffsetSet.find(dqOffset[cBlockIdx]) == dqOffsetSet.end()) {
                dqOffsetSet.insert(dqOffset[cBlockIdx]);
                // qSize + dxSize + dqSize(btyes)，2 means q and dx
                usedl2CacheSize += (fBaseParams.s1Inner * S1CV_RATIO_DEFAULT * fBaseParams.d * inputSize * NUM_TWO +
                                    fBaseParams.s1Inner * S1CV_RATIO_DEFAULT * fBaseParams.d * FP32_BYTES);
            }
            if (dkDvOffsetSet.find(dkDvOffset[cBlockIdx]) == dkDvOffsetSet.end()) {
                dkDvOffsetSet.insert(dkDvOffset[cBlockIdx]);
                // kSize + vSize + dkSize + dvSize(btyes)，2 means k/dk and v/dv
                usedl2CacheSize += (fBaseParams.s2Inner * fBaseParams.d * inputSize * NUM_TWO +
                                    fBaseParams.s2Inner * fBaseParams.d * FP32_BYTES * NUM_TWO);
            }
            if (usedl2CacheSize > fBaseParams.l2CacheSize) {
                isExceed = true;
                break;
            }
        }
        if (isExceed) {
            break;
        }
        calcNum++;
    }
    return isExceed;
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::DoPreTiling()
{
    uint32_t inputBufferLen = PRE_BUFFER_SIZE; // x / 8 + 2 * x + 32 = fBaseParams.ubSize
    int64_t singleUBProcessNum = static_cast<int64_t>(CAST_BUFFER_LEN) / 2;

    int64_t maskSize = AlignTo(fBaseParams.dropMaskSize, static_cast<int64_t>(BOOL_BLOCK_NUMS));
    int64_t singleCoreNum = AlignTo(CeilDivideBy(maskSize, static_cast<int64_t>(fBaseParams.blockOuter)),
                                     static_cast<int64_t>(BOOL_BLOCK_NUMS));
    int64_t maskUsedCoreNum = static_cast<int64_t>(CeilDivideBy(maskSize, singleCoreNum));

    int64_t tailCoreNum = maskSize - (maskUsedCoreNum - 1) * singleCoreNum;
    tailCoreNum = AlignTo(tailCoreNum, static_cast<int64_t>(BOOL_BLOCK_NUMS));

    int64_t singleCoreUBLoop = static_cast<int64_t>(CeilDivideBy(singleCoreNum, singleUBProcessNum));
    int64_t tailCoreUBLoop = static_cast<int64_t>(CeilDivideBy(tailCoreNum, singleUBProcessNum));

    int64_t singleCoreUBLastLoopNum =
        static_cast<int64_t>(singleCoreNum - (singleCoreUBLoop - 1) * singleUBProcessNum);
    int64_t tailCoreUBLastLoopNum = static_cast<int64_t>(tailCoreNum - (tailCoreUBLoop - 1) * singleUBProcessNum);

    preTilingData_->set_maskCoreNum(maskUsedCoreNum);
    preTilingData_->set_castBufferLen(CAST_BUFFER_LEN);
    preTilingData_->set_outputBufferLen(OUTPUT_BUFFER_LEN);
    preTilingData_->set_inputBufferLen(inputBufferLen);
    preTilingData_->set_singleUBProcessNum(static_cast<uint32_t>(singleUBProcessNum));
    preTilingData_->set_maskSingleCoreNum(singleCoreNum); // size == num
    preTilingData_->set_maskSingleCoreLoop(singleCoreUBLoop);
    preTilingData_->set_maskLastLoopNum(singleCoreUBLastLoopNum);
    preTilingData_->set_maskTailCoreLoop(tailCoreUBLoop);
    preTilingData_->set_maskTailCoreLastLoopNum(tailCoreUBLastLoopNum);

    uint32_t qPreBlockFactor = (static_cast<uint32_t>(fBaseParams.qSize) + maskUsedCoreNum - 1) / maskUsedCoreNum;
    uint32_t qPreBlockTotal = (static_cast<uint32_t>(fBaseParams.qSize) + qPreBlockFactor - 1) / qPreBlockFactor;
    uint32_t qPreTailNumTmp = static_cast<uint32_t>(fBaseParams.qSize) % qPreBlockFactor;
    uint32_t qPreTailNum = qPreTailNumTmp == static_cast<uint32_t>(0) ? qPreBlockFactor : qPreTailNumTmp;

    uint32_t kPreBlockFactor = (static_cast<uint32_t>(fBaseParams.kSize) + maskUsedCoreNum - 1) / maskUsedCoreNum;
    uint32_t kPreBlockTotal = (static_cast<uint32_t>(fBaseParams.kSize) + kPreBlockFactor - 1) / kPreBlockFactor;
    uint32_t kPreTailNumTmp = static_cast<uint32_t>(fBaseParams.kSize) % kPreBlockFactor;
    uint32_t kPreTailNum = kPreTailNumTmp == static_cast<uint32_t>(0) ? kPreBlockFactor : kPreTailNumTmp;

    uint32_t vPreBlockFactor = (static_cast<uint32_t>(fBaseParams.vSize) + maskUsedCoreNum - 1) / maskUsedCoreNum;
    uint32_t vPreBlockTotal = (static_cast<uint32_t>(fBaseParams.vSize) + vPreBlockFactor - 1) / vPreBlockFactor;
    uint32_t vPreTailNumTmp = static_cast<uint32_t>(fBaseParams.vSize) % vPreBlockFactor;
    uint32_t vPreTailNum = vPreTailNumTmp == static_cast<uint32_t>(0) ? vPreBlockFactor : vPreTailNumTmp;

    uint64_t maskPreBlockTotal = fBaseParams.dropMaskSize;
    preTilingData_->set_qPreBlockFactor(qPreBlockFactor);
    preTilingData_->set_qPreBlockTotal(qPreBlockTotal);
    preTilingData_->set_qPreBlockTail(qPreTailNum);
    preTilingData_->set_kPreBlockFactor(kPreBlockFactor);
    preTilingData_->set_kPreBlockTotal(kPreBlockTotal);
    preTilingData_->set_kPreBlockTail(kPreTailNum);
    preTilingData_->set_vPreBlockFactor(vPreBlockFactor);
    preTilingData_->set_vPreBlockTotal(vPreBlockTotal);
    preTilingData_->set_vPreBlockTail(vPreTailNum);
    preTilingData_->set_dropoutIsDivisibleBy8(fBaseParams.dropoutIsDivisibleBy8);
    preTilingData_->set_maskPreBlockTotal(maskPreBlockTotal);
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::DoPostTiling()
{
    uint32_t postUbBaseSize = REGBASE_POST_BASE * FP16_BYTES;
    uint32_t qPostBaseNum = REGBASE_POST_BASE;
    uint32_t qPostBlockTotal = static_cast<uint32_t>(fBaseParams.qSize);
    uint32_t qPostTailNumTmp = qPostBlockTotal % qPostBaseNum;
    uint32_t qPostTailNum = qPostTailNumTmp == static_cast<uint32_t>(0) ? qPostBaseNum : qPostTailNumTmp;
    uint32_t qPostBlockOuterTotal = (qPostBlockTotal + qPostBaseNum - static_cast<uint32_t>(1)) / qPostBaseNum;
    uint32_t qPostBlockFactor = (qPostBlockOuterTotal + fBaseParams.blockOuter * AICV_RATIO_DEFAULT - 1) / (fBaseParams.blockOuter * AICV_RATIO_DEFAULT);

    uint32_t kPostBaseNum = postUbBaseSize / FP16_BYTES;
    uint32_t kPostBlockTotal = static_cast<uint32_t>(fBaseParams.kSize);
    uint32_t kPostTailNumTmp = kPostBlockTotal % kPostBaseNum;
    uint32_t kPostTailNum = kPostTailNumTmp == static_cast<uint32_t>(0) ? kPostBaseNum : kPostTailNumTmp;
    uint32_t kPostBlockOuterTotal = (kPostBlockTotal + kPostBaseNum - static_cast<uint32_t>(1)) / kPostBaseNum;
    uint32_t kPostBlockFactor =
        (kPostBlockOuterTotal + fBaseParams.blockOuter * AICV_RATIO_DEFAULT - 1) / (fBaseParams.blockOuter * AICV_RATIO_DEFAULT);

    uint32_t vPostBaseNum = postUbBaseSize / FP16_BYTES;
    uint32_t vPostBlockTotal = static_cast<uint32_t>(fBaseParams.vSize);
    uint32_t vPostTailNumTmp = vPostBlockTotal % vPostBaseNum;
    uint32_t vPostTailNum = vPostTailNumTmp == static_cast<uint32_t>(0) ? vPostBaseNum : vPostTailNumTmp;
    uint32_t vPostBlockOuterTotal = (vPostBlockTotal + vPostBaseNum - static_cast<uint32_t>(1)) / vPostBaseNum;
    uint32_t vPostBlockFactor =
        (vPostBlockOuterTotal + fBaseParams.blockOuter * AICV_RATIO_DEFAULT - 1) / (fBaseParams.blockOuter * AICV_RATIO_DEFAULT);

    postTilingData_->set_postUbBaseSize(postUbBaseSize);
    postTilingData_->set_qPostBlockFactor(qPostBlockFactor);
    postTilingData_->set_qPostBlockTotal(qPostBlockTotal);
    postTilingData_->set_qPostBaseNum(qPostBaseNum);
    postTilingData_->set_qPostTailNum(qPostTailNum);

    postTilingData_->set_kPostBlockFactor(kPostBlockFactor);
    postTilingData_->set_kPostBlockTotal(kPostBlockTotal);
    postTilingData_->set_kPostBaseNum(kPostBaseNum);
    postTilingData_->set_kPostTailNum(kPostTailNum);

    postTilingData_->set_vPostBlockFactor(vPostBlockFactor);
    postTilingData_->set_vPostBlockTotal(vPostBlockTotal);
    postTilingData_->set_vPostBaseNum(vPostBaseNum);
    postTilingData_->set_vPostTailNum(vPostTailNum);
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::DetermineMode()
{
    // 当前fp16都走高精度
    if (fBaseParams.queryType == ge::DT_FLOAT) {
        fBaseParams.inputDtype = DtypeEnum::FLOAT32;
    } else if (fBaseParams.queryType == ge::DT_BF16) {
        fBaseParams.inputDtype = DtypeEnum::BFLOAT16;
    } else if (fBaseParams.queryType == ge::DT_FLOAT8_E5M2) {
        fBaseParams.inputDtype = (optiling::DtypeEnum)4;    // DtypeEnum::FLOAT8_E5M2
    } else if (fBaseParams.queryType == ge::DT_FLOAT8_E4M3FN) {
        fBaseParams.inputDtype = (optiling::DtypeEnum)5;    // DtypeEnum::FLOAT8_E4M3
    } else {
        fBaseParams.inputDtype = DtypeEnum::FLOAT16_PRECISION;
    }
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::GetWorkspaceSize()
{
    size_t *workspaces = context_->GetWorkspaceSizes(1);
    size_t workspaceSize = 0;
    workspaceSize = RESERVED_WORKSPACE_SIZE;
    int64_t qSize = ((fBaseParams.b * fBaseParams.n2 * fBaseParams.g - 1) * fBaseParams.s1 +
                         AlignTo(fBaseParams.s1, ALIGN128)) *
                        fBaseParams.d;
    if (fBaseParams.splitAxis == SplitAxisEnum::BN2S2) {
        postTilingData_->set_dqWorkSpaceOffset(workspaceSize);
        // matmal3 q
        workspaceSize += (static_cast<size_t>(qSize) * FP32_BYTES + GM_ALIGN) / GM_ALIGN * GM_ALIGN;
        postTilingData_->set_dkWorkSpaceOffset(workspaceSize);
        // matmal3 k
        workspaceSize += (fBaseParams.s2Inner * fBaseParams.sfmgdInner * CORE_LIST_NUM * FP32_BYTES + GM_ALIGN) / GM_ALIGN * GM_ALIGN;
        postTilingData_->set_dvWorkSpaceOffset(workspaceSize);
        // matmal3 v
        workspaceSize += (fBaseParams.s2Inner * fBaseParams.sfmgdInner * CORE_LIST_NUM * FP32_BYTES + GM_ALIGN) / GM_ALIGN * GM_ALIGN;
    } else if (fBaseParams.isBn2) {
        postTilingData_->set_dqWorkSpaceOffset(workspaceSize);
    } else {
        if (fBaseParams.queryType != ge::DT_FLOAT) {
            postTilingData_->set_dqWorkSpaceOffset(workspaceSize);
            int64_t kSize =
                ((fBaseParams.b * fBaseParams.n2 - 1) * fBaseParams.s2 + AlignTo(fBaseParams.s2, ALIGN128)) * fBaseParams.d;
            int64_t vSize =
                ((fBaseParams.b * fBaseParams.n2 - 1) * fBaseParams.s2 + AlignTo(fBaseParams.s2, ALIGN128)) * fBaseParams.d1;
            // matmal3 q
            workspaceSize = (workspaceSize + static_cast<size_t>(qSize) * FP32_BYTES + GM_ALIGN) / GM_ALIGN * GM_ALIGN;
            postTilingData_->set_dkWorkSpaceOffset(workspaceSize);
            // matmal3 k
            workspaceSize = (workspaceSize + static_cast<size_t>(kSize) * FP32_BYTES + GM_ALIGN) / GM_ALIGN * GM_ALIGN;
            postTilingData_->set_dvWorkSpaceOffset(workspaceSize);
            // matmal3 v
            workspaceSize = (workspaceSize + static_cast<size_t>(vSize) * FP32_BYTES + GM_ALIGN) / GM_ALIGN * GM_ALIGN;
        }
		// fp8 vScaleDs
		if (fBaseParams.queryType == ge::DT_FLOAT8_E5M2 || fBaseParams.queryType == ge::DT_FLOAT8_E4M3FN) {
			postTilingData_->set_vScaleDsWorkSpaceOffset(workspaceSize);
			workspaceSize = (workspaceSize + fBaseParams.coreNum * ALIGN128 * FP32_BYTES + GM_ALIGN) / GM_ALIGN * GM_ALIGN;
		}
    }
    // mask bool workspace size
    if (fBaseParams.dropoutIsDivisibleBy8 == 0) {
        postTilingData_->set_dropMaskGmOffset(workspaceSize);
        workspaceSize =
            (workspaceSize + static_cast<size_t>(fBaseParams.dropMaskSize) + GM_ALIGN) / GM_ALIGN * GM_ALIGN;
    }

    if (fBaseParams.deterSparseType == static_cast<uint32_t>(DeterSparseType::DETER_OLD)) {
        postTilingData_->set_deterGmOffset(workspaceSize);
        workspaceSize += (fBaseParams.s1Inner * S1CV_RATIO_DEFAULT + NUM_TWO * fBaseParams.s2Inner) * fBaseParams.sfmgdInner * fBaseParams.aicNum *
                         FP32_BYTES * NUM_TWO;
        postTilingData_->set_deterWorkSpaceOffset(workspaceSize);
        workspaceSize += fBaseParams.maxValidBBLen * fBaseParams.aicNum * FP32_BYTES * NUM_TWO;
    }

    workspaceSize += WORKSPACE_BUFFER;
    workspaces[0] = workspaceSize;
    return ge::GRAPH_SUCCESS;
}

uint64_t FlashAttentionScoreGradTilingUs1s2Bs2Regbase::GetTilingKey() const
{
    auto attenMaskCfg = fBaseParams.attenMaskOptional == EMPTY_TENSOR ? OptionEnum::DISABLE : OptionEnum::ENABLE;
    LayoutEnum inputLayout = LayoutEnum::BSND;
    if (fBaseParams.layoutType == INPUT_FROAMT_BN2GS2D) {        // 2
        inputLayout = LayoutEnum::BNSD;                          // 2
        inputLayout = LayoutEnum::BSND;                          // 0
    } else if (fBaseParams.layoutType == INPUT_FROAMT_S2BN2GD) { // 1
        inputLayout = LayoutEnum::SBND;                          // 1
        inputLayout = LayoutEnum::BSND;                          // 0
    } else if (fBaseParams.layoutType == INPUT_FROAMT_BS2N2GD) { // 0
        inputLayout = LayoutEnum::BSND;                          // 0
    } else if (fBaseParams.layoutType == INPUT_FROAMT_TND) {     // 3
        inputLayout = LayoutEnum::TND;                           // 3
    } else {
        OPS_LOG_E("GetTilingKey", "The layout type is not support!");
    }
    auto pseValue = fBaseParams.pseOptional == NORMAL_TENSOR ? OptionEnum::ENABLE : OptionEnum::DISABLE;
    auto dropValue = fBaseParams.keepProb < 1 ? OptionEnum::ENABLE : OptionEnum::DISABLE;
    auto isRegbasePlatformValue = OptionEnum::ENABLE;
    auto hasTail = (fBaseParams.s1 % (fBaseParams.s1Inner * S1CV_RATIO_DEFAULT) != 0) ||
                    (fBaseParams.s2 % fBaseParams.s2Inner != 0) ||
                    (fBaseParams.d != fBaseParams.d1);
    if (fBaseParams.d <= static_cast<uint32_t>(ConstAxisTemplateNum::NUM256)) {
        hasTail = hasTail || (fBaseParams.d % static_cast<uint32_t>(ConstAxisTemplateNum::NUM64) != 0);
    } else {
        hasTail = hasTail || (fBaseParams.d % static_cast<uint32_t>(ConstAxisTemplateNum::NUM256) != 0);
    }
    auto isTnd = (inputLayout == LayoutEnum::TND);
    if (isTnd) {
        for (int64_t bIdx = 0; bIdx < fBaseParams.b; bIdx++) {
            if ((fBaseParams.actualSeqQlen[bIdx] % (fBaseParams.s1Inner * S1CV_RATIO_DEFAULT) != 0) ||
                (fBaseParams.actualSeqKvlen[bIdx] % fBaseParams.s2Inner != 0)) {
                hasTail = 1;
                break;
            }
        }
    }
    auto reserved = 0;
    auto splitAxis = fBaseParams.splitAxis;
    auto dNoEqual = (fBaseParams.d1 != fBaseParams.d);
    OPS_LOG_I(context_, "splitAxis[%d], fBaseParams.inputDtype[%d], isTnd[%d], dropValue[%d], pseValue[%d], attenMaskCfg[%d], fBaseParams.s1TemplateType[%d], fBaseParams.s2TemplateType[%d], fBaseParams.dTemplateType[%u], fBaseParams.isDeterministic[%d], hasTail[%d], dNoEqual[%d], fBaseParams.outDtype[%d],isRegbasePlatformValue[%d]",
                    static_cast<int>(splitAxis), static_cast<int>(fBaseParams.inputDtype), isTnd, static_cast<int>(dropValue), static_cast<int>(pseValue), static_cast<int>(attenMaskCfg), 
                    static_cast<int>(fBaseParams.s1TemplateType), static_cast<int>(fBaseParams.s2TemplateType), static_cast<uint32_t>(fBaseParams.dTemplateType),
                    fBaseParams.deterSparseType, hasTail, dNoEqual, static_cast<int>(fBaseParams.outDtype), static_cast<int>(isRegbasePlatformValue));
    
    uint64_t tilingKey = GET_TPL_TILING_KEY(0, static_cast<uint8_t>(splitAxis), static_cast<uint8_t>(fBaseParams.inputDtype), static_cast<uint8_t>(isTnd), static_cast<uint8_t>(dropValue), static_cast<uint8_t>(pseValue),
                                        static_cast<uint8_t>(attenMaskCfg), static_cast<uint16_t>(fBaseParams.s1TemplateType), static_cast<uint16_t>(fBaseParams.s2TemplateType), static_cast<uint16_t>(fBaseParams.dTemplateType),
                                        static_cast<uint8_t>(fBaseParams.deterSparseType), static_cast<uint8_t>(hasTail), static_cast<uint8_t>(dNoEqual), static_cast<uint8_t>(fBaseParams.outDtype), static_cast<uint8_t>(isRegbasePlatformValue));

    OPS_LOG_I(context_, "FAGTiling S1s2Bn2gs1s2 DoTiling success, tiling is %lu.", tilingKey);
    return tilingKey;
}

bool FlashAttentionScoreGradTilingUs1s2Bs2Regbase::SetPrefixSparseParams()
{
    auto prefixNTensor = context_->GetOptionalInputTensor(static_cast<size_t>(InputIndex::PREFIX_N));
    if (prefixNTensor == nullptr) {
        OPS_LOG_W(context_, "FAG Us1s2Bbn2gs1s2 sparseMode is prefix, but prefixN tensor is null!");
        return false;
    }

    auto &prefixShape = prefixNTensor->GetShape().GetStorageShape();
    if (prefixShape.GetDimNum() != 1 || prefixShape.GetDim(0) != fBaseParams.b) {
        OPS_LOG_W(context_,
                    "FAG Us1s2Bbn2gs1s2 sparseMode is prefix, but prefixshape size[%zu] or value is invalid!",
                    prefixShape.GetDimNum());
        return false;
    }

    std::vector<int64_t> prefixN;
    const int64_t *value = prefixNTensor->GetData<int64_t>();
    if (value == nullptr) {
        OPS_LOG_W(context_, "FAG Us1s2Bbn2gs1s2 sparseMode is prefix, but prefixN data is null pointer!");
        return false;
    }
    const size_t shapeSize = prefixNTensor->GetShapeSize();
    for (size_t i = 0; i < shapeSize; i++) {
        prefixN.push_back(value[i]);
    }

    if (static_cast<int64_t>(prefixN.size()) == fBaseParams.b && prefixN.size() <= BATCH_MAX_SIZE) {
        std::copy(prefixN.begin(), prefixN.end(), fBaseParams.prefixN);
        return true;
    } else {
        OPS_LOG_W(context_, "FAG Us1s2Bbn2gs1s2 sparseMode is prefix, but prefixN size[%zu] or value is invalid!",
                    prefixN.size());
        return false;
    }
}

bool FlashAttentionScoreGradTilingUs1s2Bs2Regbase::SetSparseParams()
{
    if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::PREFIX) ||
        fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::PREFIX_COMPRESS)) {
        return SetPrefixSparseParams();
    }
    if (fBaseParams.layoutType == INPUT_FROAMT_TND) {
        OPS_LOG_D("SetSparseParams ", " in the TND scenario,isSparse is true by default");
        return true;
    }

    if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::ALL_MASK) ||
        fBaseParams.attenMaskOptional == EMPTY_TENSOR) {
        OPS_LOG_D("SetSparseParams ", " in the ALL_MASK or attenMask is none scenario,isSparse is false");
        return false;
    }

    // 兼容老版本，未配置sparseMode或配置sparseMode为0的处理
    if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::NO_MASK)) {
        if (int64_t(fBaseParams.s1) > fBaseParams.s1Token ||
            int64_t(fBaseParams.s2) > fBaseParams.s2Token) { // band场景，包含causal
            OPS_LOG_D("SetSparseParams ", " in the NONE_MASK  and token is band scenario,isSparse is true ");
            return true;
        } else {
            OPS_LOG_D("SetSparseParams ", " in the NONE_MASK  and token is not band scenario,isSparse is false");
            return false;
        }
    }

    if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::LEFT_UP_CAUSAL) ||
        fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CAUSAL) ||
        fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CASUAL_BAND) ||
        fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND_LEFT_UP_CASUAL)) {
        OPS_LOG_D("SetSparseParams ", " in the LEFT_UP_CAUSAL  or RIGHT_DOWN_CAUSAL scenario,isSparse is true");
        return true;
    }

    if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND) &&
        (int64_t(fBaseParams.s1) > fBaseParams.s1Token || int64_t(fBaseParams.s2) > fBaseParams.s2Token)) {
        OPS_LOG_D("SetSparseParams ", " in the BAND  and token is band scenario,isSparse is true ");
        return true;
    }

    OPS_LOG_D("SetSparseParams ", " no scenario is hit, isSparse is false ");
    return false;
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::ProcessPseNormal(const char *inputLayout)
{
    auto pseShape = context_->GetOptionalInputShape(static_cast<size_t>(InputIndex::PSE_SHIFT));
    auto pseShapeDim = pseShape->GetStorageShape().GetDimNum();
    if (pseShapeDim != PSE_NORMAL_SHAPE_DIM) {
        OPS_LOG_E(context_, "The shape of pse is not 4 dimensions, got %lu", pseShapeDim);
        return ge::GRAPH_PARAM_INVALID;
    }

    auto dim0 = pseShape->GetStorageShape().GetDim(DIM_0);
    auto dim1 = pseShape->GetStorageShape().GetDim(DIM_1);
    auto dim2 = pseShape->GetStorageShape().GetDim(DIM_2);
    auto dim3 = pseShape->GetStorageShape().GetDim(DIM_3);

    bool isBN1S = (dim0 == fBaseParams.b && dim1 == fBaseParams.n1 && dim2 == 1 && dim3 == fBaseParams.s2);
    bool isBNSS = (dim0 == fBaseParams.b && dim1 == fBaseParams.n1 && dim2 == fBaseParams.s1 && dim3 == fBaseParams.s2);
    bool is1NSS = (dim0 == 1 && dim1 == fBaseParams.n1 && dim2 == fBaseParams.s1 && dim3 == fBaseParams.s2);
    bool isAlibiPse = (dim1 == fBaseParams.n1 && dim2 == MAX_BASIC_BLOCK_SIZE && dim3 == fBaseParams.s2);
    bool isPse = (fBaseParams.s1 == fBaseParams.s2 && fBaseParams.s1 >= MAX_BASIC_BLOCK_SIZE &&
                  int64_t(fBaseParams.s1) <= fBaseParams.s1Token && fBaseParams.s2Token == 0);
    bool isTnd = strcmp(inputLayout, "TND") == 0;
    bool isTndPse = isTnd && int64_t(fBaseParams.s1) <= fBaseParams.s1Token && fBaseParams.s2Token == 0;
    bool isAlibi1NHS = isPse && isAlibiPse && (dim0 == 1);
    bool isAlibiBNHS = isPse && isAlibiPse && (dim0 == fBaseParams.b);
    bool isTndAlibiPse1NHS = isTndPse && isAlibiPse && (dim0 == 1);
    bool isTndAlibiPseBNHS = isTndPse && isAlibiPse && (dim0 == fBaseParams.b);

    if (isTndAlibiPse1NHS) {
        fBaseParams.pseShapeType = static_cast<uint32_t>(PseShapeType::PSE_SHAPE_TYPE_1NHS);
    } else if (isTndAlibiPseBNHS) {
        fBaseParams.pseShapeType = static_cast<uint32_t>(PseShapeType::PSE_SHAPE_TYPE_BNHS);
    } else if (isBN1S && !isTnd) {
        fBaseParams.pseShapeType = static_cast<uint32_t>(PseShapeType::PSE_SHAPE_TYPE_BN1S);
    } else if (isBNSS && !isTnd) {
        fBaseParams.pseShapeType = static_cast<uint32_t>(PseShapeType::PSE_SHAPE_TYPE_BNSS);
    } else if (is1NSS && !isTnd) {
        fBaseParams.pseShapeType = static_cast<uint32_t>(PseShapeType::PSE_SHAPE_TYPE_1NSS);
    } else if (isAlibi1NHS) {
        fBaseParams.pseShapeType = static_cast<uint32_t>(PseShapeType::PSE_SHAPE_TYPE_1NHS);
    } else if (isAlibiBNHS) {
        fBaseParams.pseShapeType = static_cast<uint32_t>(PseShapeType::PSE_SHAPE_TYPE_BNHS);
    } else {
        OPS_LOG_E(context_, "The shape of pse[%ld,%ld,%ld,%ld] is invalid or tocken[%ld,%ld] not casual", dim0, dim1,
                  dim2, dim3, fBaseParams.s1Token, fBaseParams.s2Token);
        return ge::GRAPH_PARAM_INVALID;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::ProcessPseSparseMode8()
{
    for (int64_t boIdx = 0; boIdx < fBaseParams.b; boIdx++) {
        int64_t actualS1Len = fBaseParams.actualSeqQlen[boIdx];
        int64_t actualS2Len = fBaseParams.actualSeqKvlen[boIdx];
        if (boIdx == 0) {
            if (actualS1Len - actualS2Len + fBaseParams.qStartIdx - fBaseParams.kvStartIdx == 0) {
                continue;
            } else {
                OPS_LOG_E(context_, "INNER Pse sparse mode 8 is only supported actualSeqQlen %ld + qStartIdx %ld - actualSeqKvlen %ld - kvStartIdx %ld ==0.",
                            actualS1Len, fBaseParams.qStartIdx, actualS2Len, fBaseParams.kvStartIdx);
                return ge::GRAPH_FAILED;
            }
        }
        if (actualS1Len != actualS2Len) {
            OPS_LOG_E(context_, "INNER Pse sparse mode 8 is only supported when actualSeqQlen %ld equal actualSeqKvlen %ld.",
                        actualS1Len, actualS2Len);
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::ProcessInnerPseInfo(size_t pseShapeDim)
{
    auto pseShape = context_->GetOptionalInputShape(static_cast<size_t>(InputIndex::PSE_SHIFT));
    // sparse mode 7 不支持 pse inner
    OPS_ERR_IF(fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CASUAL_BAND),
        OPS_REPORT_VECTOR_INNER_ERR(context_, "INNER pse does not support sparse mode 7."),
        return ge::GRAPH_FAILED);
    // sparse mode 8 支持pse inner的条件
    if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND_LEFT_UP_CASUAL)) {
        auto ret = ProcessPseSparseMode8();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
    }
    // 输入为[N1]或者[B, N1]
    if (pseShapeDim == PSE_DIM_NUM_1) {
        auto dim0 = pseShape->GetStorageShape().GetDim(DIM_0);
        OPS_ERR_IF(dim0 != fBaseParams.n1,
                    OPS_REPORT_VECTOR_INNER_ERR(context_, "FAG invalid pse shape %ld, should be same with n1 %ld",
                                                dim0, fBaseParams.n1),
                    return ge::GRAPH_FAILED);
        fBaseParams.pseShapeType = static_cast<uint32_t>(PseShapeType::PSE_1_N2_G_SLOPE);
    } else if (pseShapeDim == PSE_DIM_NUM_2) {
        auto dim0 = pseShape->GetStorageShape().GetDim(DIM_0);
        auto dim1 = pseShape->GetStorageShape().GetDim(DIM_1);
        OPS_ERR_IF(dim0 != fBaseParams.b || dim1 != fBaseParams.n1,
                    OPS_REPORT_VECTOR_INNER_ERR(
                        context_, "FAG invalid pse shape {%ld, %ld}, should be same with b n1 {%ld, %ld}", dim0,
                        dim1, fBaseParams.b, fBaseParams.n1),
                    return ge::GRAPH_FAILED);
        fBaseParams.pseShapeType = static_cast<uint32_t>(PseShapeType::PSE_B_N2_G_SLOPE);
    } else {
        OPS_LOG_E(context_, "pse inner mode, unsupported pse shape");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::SetPseLayout()
{
    if (fBaseParams.pseShapeType == static_cast<uint32_t>(PseShapeType::PSE_SHAPE_TYPE_1NSS) ||
        fBaseParams.pseShapeType == static_cast<uint32_t>(PseShapeType::PSE_SHAPE_TYPE_BNHS) ||
        fBaseParams.pseShapeType == static_cast<uint32_t>(PseShapeType::PSE_SHAPE_TYPE_1NHS) ||
        fBaseParams.pseShapeType == static_cast<uint32_t>(PseShapeType::PSE_SHAPE_TYPE_BNSS)) {
        fBaseParams.pseLayoutType = static_cast<uint32_t>(PseLayoutType::pseS1S2);
    } else if (fBaseParams.pseShapeType == static_cast<uint32_t>(PseShapeType::PSE_B_N2_G_SLOPE)) {
        fBaseParams.pseLayoutType = static_cast<uint32_t>(PseLayoutType::pseSlopeBn);
    } else if (fBaseParams.pseShapeType == static_cast<uint32_t>(PseShapeType::PSE_1_N2_G_SLOPE)) {
        fBaseParams.pseLayoutType = static_cast<uint32_t>(PseLayoutType::pseSlopeN);
    } else if (fBaseParams.pseShapeType == static_cast<uint32_t>(PseShapeType::PSE_SHAPE_TYPE_BN1S)) {
        fBaseParams.pseLayoutType = static_cast<uint32_t>(PseLayoutType::pse1S2);
    }
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::ProcessPseInfo(const char *inputLayout)
{
    if (context_->GetAttrs()->GetAttrNum() > static_cast<size_t>(AttrIndex::PSETYPE)) {
        fBaseParams.pseType = *(context_->GetAttrs()->GetAttrPointer<int64_t>(static_cast<size_t>(AttrIndex::PSETYPE))); // 8
        if (fBaseParams.pseType >= static_cast<uint32_t>(PseType::PSE_INVALID_TYPE)) {
            OPS_LOG_E(context_, "FAG pseType %u is invalid", fBaseParams.pseType);
            return ge::GRAPH_FAILED;
        }
    }

    auto pseShape = context_->GetOptionalInputShape(static_cast<size_t>(InputIndex::PSE_SHIFT));
    if (pseShape == nullptr || pseShape->GetStorageShape().GetDimNum() == 0) {
        fBaseParams.pseOptional = EMPTY_TENSOR;
        return ge::GRAPH_SUCCESS;
    }

    fBaseParams.pseOptional = NORMAL_TENSOR;
    auto pse = context_->GetOptionalInputDesc(static_cast<size_t>(InputIndex::PSE_SHIFT));
    if (fBaseParams.pseType == static_cast<uint32_t>(PseType::PSE_OUTER_MUL_ADD_TYPE) ||
        fBaseParams.pseType == static_cast<uint32_t>(PseType::PSE_OUTER_ADD_MUL_TYPE)) {
        OPS_ERR_IF(pse->GetDataType() != context_->GetInputDesc(static_cast<size_t>(InputIndex::QUERY))->GetDataType(),
                   OPS_REPORT_VECTOR_INNER_ERR(context_, "FAG invalid pse dtype[%s], should be same with query's dtype",
                                               ge::TypeUtils::DataTypeToSerialString(pse->GetDataType()).c_str()),
                   return ge::GRAPH_FAILED);
    } else {
        OPS_ERR_IF(pse->GetDataType() != ge::DT_FLOAT,
                   OPS_REPORT_VECTOR_INNER_ERR(context_, "FAG invalid pse dtype[%s], should be ge::DT_FLOAT",
                                               ge::TypeUtils::DataTypeToSerialString(pse->GetDataType()).c_str()),
                   return ge::GRAPH_FAILED);
    }

    auto pseShapeDim = pseShape->GetStorageShape().GetDimNum();
    bool isTnd = strcmp(inputLayout, "TND") == 0;
    if (fBaseParams.pseType == static_cast<uint32_t>(PseType::PSE_INNER_MUL_ADD_TYPE) ||
        fBaseParams.pseType == static_cast<uint32_t>(PseType::PSE_INNER_MUL_ADD_SQRT_TYPE)) {
        auto ret = ProcessInnerPseInfo(pseShapeDim);
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
    } else if (pseShapeDim == PSE_DIM_NUM_1 && isTnd) {
        auto dim0 = pseShape->GetStorageShape().GetDim(DIM_0);
        bool isTndPseBN1S = isTnd && (dim0 == fBaseParams.t2 * fBaseParams.n1);
        bool isTndPseBNSS = isTnd && (dim0 == fBaseParams.sumS1S2Product * fBaseParams.n1);
        if (isTndPseBN1S) {
            fBaseParams.pseShapeType = static_cast<uint32_t>(PseShapeType::PSE_SHAPE_TYPE_BN1S);
        } else if (isTndPseBNSS) {
            fBaseParams.pseShapeType = static_cast<uint32_t>(PseShapeType::PSE_SHAPE_TYPE_BNSS);
        } else {
            OPS_LOG_E(context_, "pse outer mode, tnd, unsupported pse shape");
            return ge::GRAPH_FAILED;
        }
    } else {
        auto ret = ProcessPseNormal(inputLayout);
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
    }
    SetPseLayout();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::SetAttenMaskShapeType(const gert::StorageShape *attenMaskShape,
    size_t dimNum)
{
    if (dimNum == ATTEN_MASK_DIM_LENGTH_2) {
        fBaseParams.attenMaskShapeType = static_cast<uint32_t>(AttenMaskShapeType::ATTENMASKS1S2);
    } else if (dimNum == ATTEN_MASK_DIM_LENGTH_4) {
        auto dim0 = attenMaskShape->GetStorageShape().GetDim(ATTEN_MASK_SHAPE_DIMS_0);
        auto dim1 = attenMaskShape->GetStorageShape().GetDim(ATTEN_MASK_SHAPE_DIMS_1);
        if ((dim0 == fBaseParams.b) && (dim1 == fBaseParams.n2 * fBaseParams.g)) {
            fBaseParams.attenMaskShapeType = static_cast<uint32_t>(AttenMaskShapeType::ATTENMASKBN2GS1S2);
        } else if ((dim0 == fBaseParams.b) && (dim1 == 1)) {
            fBaseParams.attenMaskShapeType = static_cast<uint32_t>(AttenMaskShapeType::ATTENMASKBS1S2);
        } else if ((dim0 == 1) && (dim1 == 1)) {
            fBaseParams.attenMaskShapeType = static_cast<uint32_t>(AttenMaskShapeType::ATTENMASKS1S2);
        } else {
            OPS_LOG_E("FAG attenMask", "dim value error, dim0 = %ld, dim1 = %ld", dim0, dim1);
            return ge::GRAPH_FAILED;
        }
    } else {
        OPS_LOG_E("FAG attenMask", "dim num error, dimNum = %lu", dimNum);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::ProcessSparseModeInfo()
{
    // 新增SPARSE_MODE属性，上库兼容处理
    auto attrs = context_->GetAttrs();
    fBaseParams.sparseMode = static_cast<uint32_t>(SparseMode::NO_MASK);
    if (attrs->GetAttrNum() > static_cast<size_t>(AttrIndex::SPARSE_MODE)) {
        fBaseParams.sparseMode = *(attrs->GetAttrPointer<int>(static_cast<size_t>(AttrIndex::SPARSE_MODE))); // 7
    }

    if ((fBaseParams.sparseMode <= static_cast<uint32_t>(SparseMode::PREFIX_COMPRESS)) && fBaseParams.isAllSame &&
         (fBaseParams.layoutType == INPUT_FROAMT_TND)) {
        fBaseParams.layoutType = INPUT_FROAMT_BS2N2GD;
        OPS_LOG_D("inputLayout = TND, but all s1 s2 same, inputLayout set BSND");
    }
    
    if (!(fBaseParams.layoutType == INPUT_FROAMT_TND ? CheckVarLenSparseModeValue() :
            CheckSparseModeValue())) {
        return ge::GRAPH_FAILED;
    }
    fBaseParams.attenMaskCompressMode = 0;
    auto attenMaskShape = context_->GetOptionalInputShape(INPUT_IDX_ATTEN_MASK);
    if (attenMaskShape == nullptr || attenMaskShape->GetStorageShape().GetDimNum() == 0) {
        fBaseParams.attenMaskOptional = EMPTY_TENSOR;
        return ge::GRAPH_SUCCESS;
    }
    fBaseParams.attenMaskOptional = NORMAL_TENSOR;
    auto storageShape = attenMaskShape->GetStorageShape();
    size_t dimNum = storageShape.GetDimNum();
    auto ret = SetAttenMaskShapeType(attenMaskShape, dimNum);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    fBaseParams.attenMaskS2Size = storageShape.GetDim(dimNum - LAST_AXIS_IDX);
    fBaseParams.attenMaskS1Size = storageShape.GetDim(dimNum - SEC_LAST_AXIS_IDX);

    if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::LEFT_UP_CAUSAL)) {
        fBaseParams.attenMaskCompressMode = static_cast<uint32_t>(AttenMaskCompressMode::LEFT_UP_CAUSAL_MODE);
    } else if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CAUSAL)) {
        fBaseParams.attenMaskCompressMode = static_cast<uint32_t>(AttenMaskCompressMode::RIGHT_DOWN_CAUSAL_MODE);
    } else if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND)) {
        fBaseParams.attenMaskCompressMode = static_cast<uint32_t>(AttenMaskCompressMode::BAND_EQUAL_S_MODE);
    } else if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::PREFIX_COMPRESS)) {
        fBaseParams.attenMaskCompressMode = static_cast<uint32_t>(AttenMaskCompressMode::PREFIX_COMPRESS_MODE);
        fBaseParams.attenMaskS2Size = ATTEN_MASK_COMPRESS_LIMIT;
        fBaseParams.attenMaskS1Size = PREFIX_COMPRESS_S1_SIZE;
    } else if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CASUAL_BAND)) {
        fBaseParams.attenMaskCompressMode = static_cast<uint32_t>(AttenMaskCompressMode::RIGHT_DOWN_CASUAL_BAND_MODE);
        fBaseParams.attenMaskS2Size = ATTEN_MASK_COMPRESS_LIMIT;
        fBaseParams.attenMaskS1Size = ATTEN_MASK_COMPRESS_LIMIT;
    } else if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND_LEFT_UP_CASUAL)) {
        fBaseParams.attenMaskCompressMode = static_cast<uint32_t>(AttenMaskCompressMode::BAND_LEFT_UP_CASUAL_MODE);
        fBaseParams.attenMaskS2Size = ATTEN_MASK_COMPRESS_LIMIT;
        fBaseParams.attenMaskS1Size = ATTEN_MASK_COMPRESS_LIMIT;
    }

    auto attenMask = context_->GetOptionalInputDesc(INPUT_IDX_ATTEN_MASK);
    if (attenMask != nullptr) {
        if (attenMask->GetDataType() == fBaseParams.queryType) {
            fBaseParams.attenMaskDtype = static_cast<uint32_t>(AttenDataType::ATTEN_MASK_TYPE_SAME);
        } else {
            fBaseParams.attenMaskDtype = static_cast<uint32_t>(AttenDataType::ATTEN_MASK_TYPE_U8_BOOL);
        }
    }

    fBaseParams.bandIdx = FindBandIdx();
    return ge::GRAPH_SUCCESS;
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::PrintShapeInfo()
{
    OPS_LOG_I(context_,
              "FAG s1s2_bn2gs1s2 with shape b[%ld] n2[%ld] g[%ld] s1[%ld] s2[%ld] d[%ld] preToken[%ld] nextToken[%ld]!",
              fBaseParams.b, fBaseParams.n2, fBaseParams.g, fBaseParams.s1, fBaseParams.s2, fBaseParams.d,
              fBaseParams.s1Token, fBaseParams.s2Token);
}

bool FlashAttentionScoreGradTilingUs1s2Bs2Regbase::CheckSparseModeValue() {
    if (fBaseParams.sparseMode > static_cast<uint32_t>(SparseMode::PREFIX_COMPRESS)) {
        OPS_LOG_E("CheckSparseModeValue", "Not support sparse mode %u.", fBaseParams.sparseMode);
        return false;
    }
    return true;
}

bool FlashAttentionScoreGradTilingUs1s2Bs2Regbase::CheckVarLenSparseModeValue() {
    if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::PREFIX) ||
        fBaseParams.sparseMode > static_cast<uint32_t>(SparseMode::BAND_LEFT_UP_CASUAL)) {
        OPS_LOG_E("CheckVarLenSparseModeValue", "Var len not support sparse mode %u.", fBaseParams.sparseMode);
        return false;
    }
    return true;
}

std::tuple<uint32_t, uint32_t, uint32_t> FlashAttentionScoreGradTilingUs1s2Bs2Regbase::FuzzyForBestSplit()
{
    auto s1s2TemplateSize = GetS1S2TemplateType();
    uint32_t s1Inner = s1s2TemplateSize.first / 2;
    uint32_t s2Inner = s1s2TemplateSize.second;
    uint32_t dInner = GetDTemplateType();
    return std::tie(s1Inner, s2Inner, dInner);
}

bool FlashAttentionScoreGradTilingUs1s2Bs2Regbase::CheckFuzzyArgsLegal(uint32_t s1Inner, uint32_t s2Inner)
{
    return true;
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::PostTiling()
{
    SaveToTilingData();
    auto blockdim = 0;
    if (fBaseParams.isDeterministic) {
        blockdim = fBaseParams.aicNum;
    } else {
        blockdim = CalcTschBlockDim(s1s2BNGS1S2SplitCoreParams_->get_blockOuter() * AICV_RATIO_DEFAULT, fBaseParams.aicNum,
                                    fBaseParams.coreNum);
    }
    OPS_ERR_IF(
        blockdim == 0, OPS_REPORT_VECTOR_INNER_ERR("FlashAttentionScoreGradTilingUs1s2Bs2Regbase", "blockdim is 0, aicNum is %lu, aivNum is %lu.", fBaseParams.aicNum,
                                           fBaseParams.coreNum),
               return ge::GRAPH_FAILED);
    context_->SetBlockDim(blockdim);

    return ge::GRAPH_SUCCESS;
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::GetParseS1S2OuterInfo(int64_t (*parseInfo)[ARRAY_LENGTH])
{
    for (int64_t i = 0; i < fBaseParams.s2Outer; i++) {
        int64_t leftIntersectionPoint = std::max(0L, int64_t(fBaseParams.cvS2Inner * i) - fBaseParams.s2Token);
        if (leftIntersectionPoint > int64_t(fBaseParams.s1)) {
            parseInfo[i][BEGIN_IDX] = (fBaseParams.s1 + fBaseParams.s1CvInner - 1) / fBaseParams.s1CvInner;
        } else {
            parseInfo[i][BEGIN_IDX] = leftIntersectionPoint / fBaseParams.s1CvInner;
        }
        int64_t cvBlockTail = i == fBaseParams.s2Outer - 1 ? fBaseParams.s2CvTail : fBaseParams.cvS2Inner;
        parseInfo[i][END_IDX] =
            int64_t(std::min(std::max(0L, int64_t(fBaseParams.cvS2Inner * i + cvBlockTail) + fBaseParams.s1Token),
                             int64_t(fBaseParams.s1)) +
                    fBaseParams.s1CvInner - 1) /

            fBaseParams.s1CvInner;
        int64_t tmpSize =
            (parseInfo[i][END_IDX] > parseInfo[i][BEGIN_IDX]) ? parseInfo[i][END_IDX] - parseInfo[i][BEGIN_IDX] : 0;
        if (i == 0) {
            parseInfo[i][LENGTH_IDX] = tmpSize;
        } else {
            parseInfo[i][LENGTH_IDX] = parseInfo[i - 1][LENGTH_IDX] + tmpSize;
        }
        OPS_LOG_D("Sparse", " idx = %ld: Begin = %ld, End = %ld, Length = %ld, total_Length = %ld", i, parseInfo[i][0],
                  parseInfo[i][1], tmpSize, parseInfo[i][LENGTH_IDX]);
    }
    if (parseInfo[fBaseParams.s2Outer - 1][LENGTH_IDX] <= 1 && fBaseParams.d <= BN2_MAX_D &&
        fBaseParams.n1 == fBaseParams.n2 && (fBaseParams.queryType != ge::DT_FLOAT) && 
        fBaseParams.queryType != ge::DT_FLOAT8_E5M2 && fBaseParams.queryType != ge::DT_FLOAT8_E4M3FN &&
        fBaseParams.d == fBaseParams.d1) {
        fBaseParams.isBn2 = true;
        fBaseParams.isDeterministic = false;
        fBaseParams.splitAxis = SplitAxisEnum::BN2;
        fBaseParams.deterSparseType = static_cast<uint32_t>(DeterSparseType::NO_DETER);
    }
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::CheckUnpadTokensInfo()
{
    // 7  8
    if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CASUAL_BAND) ||
        fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND_LEFT_UP_CASUAL)) {
        int64_t actualS1Len = fBaseParams.actualSeqQlen[fBaseParams.bandIdx];
        int64_t actualS2Len = fBaseParams.actualSeqKvlen[fBaseParams.bandIdx];
        if (-fBaseParams.s1Token > actualS1Len || -fBaseParams.s2Token > actualS2Len ||
            (fBaseParams.s1Token + fBaseParams.s2Token) <= 0) {
            OPS_LOG_E(
                "ProcessTokensInfo",
                "pre_token and next_token is invalid in the unpad scene, got b %u, s1 %ld, s2 %ld,  pre_token %ld, "
                "next_token %ld, sparse_mode %u",
                fBaseParams.bandIdx, actualS1Len, actualS2Len, fBaseParams.s1Token, fBaseParams.s2Token,
                fBaseParams.sparseMode);
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    // 0  4
    for (int64_t i = 0; i < fBaseParams.b; i++) {
        int64_t actualS1Len = fBaseParams.actualSeqQlen[i];
        int64_t actualS2Len = fBaseParams.actualSeqKvlen[i];
        if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::NO_MASK)) {
            if (-fBaseParams.s1Token > actualS2Len || -fBaseParams.s2Token > actualS1Len ||
                (fBaseParams.s1Token + fBaseParams.s2Token) <= 0) {
                OPS_LOG_E("ProcessTokensInfo",
                            "pre_token and next_token is invalid in the unpad scene, got b %ld, s1 %ld, s2 %ld,  "
                            "pre_token %ld, "
                            "next_token %ld, sparse_mode %u",
                            i, actualS1Len, actualS2Len, fBaseParams.s1Token, fBaseParams.s2Token,
                            fBaseParams.sparseMode);
                return ge::GRAPH_FAILED;
            }
        }
        if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND)) {
            if (-fBaseParams.s1Token > actualS1Len || -fBaseParams.s2Token > actualS2Len ||
                (fBaseParams.s1Token + fBaseParams.s2Token) <= 0) {
                OPS_LOG_E("ProcessTokensInfo",
                            "pre_token and next_token is invalid in the unpad scene, got b %ld, s1 %ld, s2 %ld,  "
                            "pre_token %ld, "
                            "next_token %ld, sparse_mode %u",
                            i, actualS1Len, actualS2Len, fBaseParams.s1Token, fBaseParams.s2Token,
                            fBaseParams.sparseMode);
                return ge::GRAPH_FAILED;
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

// 以下场景对外部输入token屏蔽，重新设置token值并做校验
ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::ProcessTokensInfo()
{
    OPS_LOG_D("ProcessTokensInfo", " Before correction ,the value of s1Token = %ld and the value of s2Token %ld.",
              fBaseParams.s1Token, fBaseParams.s2Token);

    // 自动校正left和right causal的token值，token信息仅用于sparse分核计算
    if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::LEFT_UP_CAUSAL) ||
        fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CAUSAL)) {
        fBaseParams.s1Token = INT32_MAX;
        fBaseParams.s2Token = 0;
    }

    // 对pad场景做校正
    // sparse_mode =4 (band)时 或者sparse_mode ==3 (RIGHT_DOWN_CAUSAL) 时，token以右下角为基准，需要校正
    if (fBaseParams.layoutType != INPUT_FROAMT_TND &&
        (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CAUSAL) ||
        fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND))) {
        fBaseParams.s1Token = fBaseParams.s1Token + fBaseParams.s1 - fBaseParams.s2;
        fBaseParams.s2Token = fBaseParams.s2Token - fBaseParams.s1 + fBaseParams.s2;
    }

    if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::ALL_MASK) ||
        fBaseParams.attenMaskOptional == EMPTY_TENSOR) {
        fBaseParams.s1Token = INT32_MAX;
        fBaseParams.s2Token = INT32_MAX;
    }

    OPS_LOG_D("ProcessTokensInfo", " the corrected s1Token = %ld, s2Token %ld.", fBaseParams.s1Token,
              fBaseParams.s2Token);

    // 1  2  3  5  6  不校验
    if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::ALL_MASK) ||
        fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::LEFT_UP_CAUSAL) ||
        fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CAUSAL) ||
        fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::PREFIX) ||
        fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::PREFIX_COMPRESS)) {
        return ge::GRAPH_SUCCESS;
    }

    // 校验pad场景token是否合法
    if (fBaseParams.layoutType != INPUT_FROAMT_TND &&
        (-fBaseParams.s1Token > int64_t(fBaseParams.s2) || -fBaseParams.s2Token > int64_t(fBaseParams.s1) ||
         (fBaseParams.s1Token + fBaseParams.s2Token) < 0)) {
        OPS_LOG_E(
            "ProcessTokensInfo",
            "pre_token and next_token is invalid in the pad scene, got s1 %ld, s2 %ld,  pre_token %ld, next_token %ld",
            fBaseParams.s1, fBaseParams.s2, fBaseParams.s1Token, fBaseParams.s2Token);
        return ge::GRAPH_FAILED;
    }

    // 校验unpad场景token是否合法   0  4  7  8
    if (fBaseParams.layoutType == INPUT_FROAMT_TND) {
        auto ret = CheckUnpadTokensInfo();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
    }
    return ge::GRAPH_SUCCESS;
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::GetCommonS1S2OuterIndex(int64_t (*parseInfo)[ARRAY_LENGTH],
    int64_t gTail, int64_t& s1oIdx, int64_t& s2oIdx)
{
    int64_t preSize = 0;
    int64_t nextSize = 0;
    for (int64_t i = 0; i < fBaseParams.s2Outer; i++) {
        if (gTail >= preSize) {
            nextSize = parseInfo[i][LENGTH_IDX];
            if (gTail < nextSize) {
                s2oIdx = i;
                s1oIdx = parseInfo[i][BEGIN_IDX] + gTail - preSize - 1;
                OPS_LOG_D("Sparse", " s1oIdx = %ld, s2oIdx = %ld, preSize = %ld, nextSize = %ld", s1oIdx, s2oIdx,
                            preSize, nextSize);
                break;
            }
            preSize = parseInfo[i][LENGTH_IDX];
        }
    }
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::GetSparseBlockInfo()
{
    // [s2OuterIdx][begin, end, length]
    int64_t(*parseInfo)[ARRAY_LENGTH] = new int64_t[fBaseParams.s2Outer][ARRAY_LENGTH];
    GetParseS1S2OuterInfo(parseInfo);
    int64_t s1s2oCount = parseInfo[fBaseParams.s2Outer - 1][LENGTH_IDX];

    // block split
    int64_t fusedOuter = fBaseParams.b * fBaseParams.n2 * fBaseParams.g * s1s2oCount;
    int64_t blockFactor = (fusedOuter + fBaseParams.aicNum - 1) / fBaseParams.aicNum;
    int64_t blockOuter = (fusedOuter + blockFactor - 1) / blockFactor;
    int64_t blockTailTmp = fusedOuter % blockFactor;
    int64_t blockTail = blockTailTmp == 0 ? blockFactor : blockTailTmp;
    OPS_LOG_D("Sparse", "Sparse parseInfo fusedOuter = %ld: blockFactor = %ld, blockTail = %ld", fusedOuter, blockFactor,
              blockTail);
    fBaseParams.blockOuter = blockOuter;
    fBaseParams.blockFactor = blockFactor;
    fBaseParams.maxValidBBLen = fBaseParams.blockFactor;

    int64_t bIdx = 0;
    int64_t bTail = 0;
    int64_t n2Idx = 0;
    int64_t n2Tail = 0;
    int64_t gIdx = 0;
    int64_t gTail = 0;
    int64_t s1oIdx = 0;
    int64_t s2oIdx = 0;

    int64_t n2gs1s2o = fBaseParams.n2 * fBaseParams.g * s1s2oCount;
    int64_t gs1s2o = fBaseParams.g * s1s2oCount;

    int64_t blockStarts[CORE_LIST_NUM];
    int64_t blockEnds[CORE_LIST_NUM];
    blockStarts[0] = 0;
    blockEnds[blockOuter - 1] =
        fBaseParams.b * fBaseParams.n2 * fBaseParams.g * fBaseParams.s1Outer * fBaseParams.s2Outer;
    for (int64_t c = 1; c < blockOuter; c++) {
        // cal indx for total bngs1os2o(sparse)
        int64_t currentIdx = std::min(c * blockFactor, fusedOuter);
        bIdx = currentIdx / n2gs1s2o;
        bTail = currentIdx % n2gs1s2o;
        n2Idx = bTail / gs1s2o;
        n2Tail = bTail % gs1s2o;
        gIdx = n2Tail / s1s2oCount;
        gTail = n2Tail % s1s2oCount;

        OPS_LOG_D(
            "Sparse",
            "Sparse parseInfo currentIdx = %ld: bIdx = %ld, bTail = %ld, n2Idx = %ld, n2Tail = %ld, gIdx = %ld, gTail = %ld",
            currentIdx, bIdx, bTail, n2Idx, n2Tail, gIdx, gTail);
        GetCommonS1S2OuterIndex(parseInfo, gTail, s1oIdx, s2oIdx);

        // total indx in bngs1os2o (range is [))
        blockStarts[c] = (((bIdx * fBaseParams.n2 + n2Idx) * fBaseParams.g + gIdx) * fBaseParams.s2Outer + s2oIdx) *
                             fBaseParams.s1Outer +
                         s1oIdx + 1;
        blockEnds[c - 1] = blockStarts[c];
        OPS_LOG_D("Sparse", "blockStarts[c] = %ld:", blockStarts[c]);
    }
    for (uint32_t c = static_cast<uint32_t>(blockOuter); c < CORE_LIST_NUM; c++) {
        blockStarts[c] = 0;
        blockEnds[c] = 0;
    }
    std::copy(std::begin(blockStarts), std::end(blockStarts), std::begin(fBaseParams.blockStarts));
    std::copy(std::begin(blockEnds), std::end(blockEnds), std::begin(fBaseParams.blockEnds));

    // free tensor
    delete[] parseInfo;
    return ge::GRAPH_SUCCESS;
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::GetCommS1S2OuterInfo(
    const int64_t prefixN, std::vector<std::pair<int64_t, int64_t>> &s1ValidIdx)
{
    for (int64_t i = 0; i < fBaseParams.s2Outer; i++) {
        int64_t s1Start = 0;
        int64_t cvS2Idx = i * fBaseParams.cvS2Inner;
        if (cvS2Idx >= prefixN) {
            int64_t deltaS1S2 = static_cast<int64_t>(fBaseParams.s1) - static_cast<int64_t>(fBaseParams.s2);
            s1Start = std::min(static_cast<int64_t>(cvS2Idx) + deltaS1S2, static_cast<int64_t>(fBaseParams.s1));
        }

        s1ValidIdx[i].first = (static_cast<int64_t>(AlignTo(fBaseParams.s1, fBaseParams.s1CvInner)) - s1Start +
                               static_cast<int64_t>(fBaseParams.s1CvInner) - 1) /
                              static_cast<int64_t>(fBaseParams.s1CvInner);
        if (i == 0) {
            s1ValidIdx[i].second = s1ValidIdx[i].first;
        } else {
            s1ValidIdx[i].second = s1ValidIdx[i - 1].second + s1ValidIdx[i].first;
        }
    }
}

bool FlashAttentionScoreGradTilingUs1s2Bs2Regbase::CheckPrefixNExist(
    const int64_t bIdx, const int64_t prefixN, std::vector<std::vector<std::pair<int64_t, int64_t>>> &s1ValidIdx)
{
    for (int64_t i = 0; i < bIdx; ++i) {
        if (fBaseParams.prefixN[i] == prefixN) {
            OPS_LOG_D("Sparse", "prefixN of bIdx[%ld] and bIdx[%ld] is same as %ld", i, bIdx, prefixN);
            s1ValidIdx[bIdx].assign(s1ValidIdx[i].begin(), s1ValidIdx[i].end());
            return true;
        }
    }
    return false;
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::SetSparsePrefixBlockInterval(int64_t bIdx,
    int64_t nIdx, std::vector<std::vector<std::pair<int64_t, int64_t>>> &s1ValidIdx,
    int64_t (&blockStarts)[CORE_LIST_NUM], int64_t (&blockEnds)[CORE_LIST_NUM], uint32_t &coreNum, int64_t &tmepBlock)
{
    for (int64_t gIdx = 0; gIdx < fBaseParams.g; ++gIdx) {
        for (int64_t s2Idx = 0; s2Idx < fBaseParams.s2Outer; ++s2Idx) {
            tmepBlock += s1ValidIdx[bIdx][s2Idx].first;
            while (tmepBlock >= fBaseParams.blockFactor && coreNum < CORE_LIST_NUM - 1) {
                blockEnds[coreNum++] =
                    (((bIdx * fBaseParams.n2 + nIdx) * fBaseParams.g + gIdx) * fBaseParams.s2Outer + s2Idx) *
                        fBaseParams.s1Outer +
                    fBaseParams.s1Outer - (tmepBlock - fBaseParams.blockFactor);
                blockStarts[coreNum] = blockEnds[coreNum - 1];
                tmepBlock = tmepBlock - fBaseParams.blockFactor;
            }
        }
    }
    return;
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::GetSparsePrefixBlockInfo()
{
    std::vector<std::vector<std::pair<int64_t, int64_t>>> s1ValidIdx(
        fBaseParams.b, std::vector<std::pair<int64_t, int64_t>>(fBaseParams.s2Outer, {0, 0}));
    uint64_t totalValidBaseBlock = 0; // include nRation, baseN * nRation
    int32_t comBIdx = -1;
    for (int64_t bIdx = 0; bIdx < fBaseParams.b; ++bIdx) {
        int64_t prefixN = fBaseParams.prefixN[bIdx];
        if (CheckPrefixNExist(bIdx, prefixN, s1ValidIdx)) {
            totalValidBaseBlock += s1ValidIdx[bIdx][fBaseParams.s2Outer - 1].second;
            continue;
        }

        if (fBaseParams.s1 <= fBaseParams.s2 - prefixN) {
            if (comBIdx != -1) {
                s1ValidIdx[bIdx].assign(s1ValidIdx[comBIdx].begin(), s1ValidIdx[comBIdx].end());
                totalValidBaseBlock += s1ValidIdx[bIdx][fBaseParams.s2Outer - 1].second;
                continue;
            }
            comBIdx = bIdx;
        }

        GetCommS1S2OuterInfo(prefixN, s1ValidIdx[bIdx]);
        totalValidBaseBlock += s1ValidIdx[bIdx][fBaseParams.s2Outer - 1].second;
    }

    totalValidBaseBlock *= fBaseParams.n2 * fBaseParams.g;
    int64_t blockFactor =
        (totalValidBaseBlock + fBaseParams.aicNum - 1) / fBaseParams.aicNum;    // 每个核处理的最多数据个数
    int64_t blockOuter = (static_cast<int64_t>(totalValidBaseBlock) + blockFactor - 1) / blockFactor; // 实际使用的核数

    OPS_LOG_D("Sparse", "Sparse parseInfo totalValidBaseBlock = %lu: blockFactor = %ld, blockOuter = %ld",
              totalValidBaseBlock, blockFactor, blockOuter);
    fBaseParams.blockOuter = blockOuter;
    fBaseParams.blockFactor = blockFactor;
    fBaseParams.maxValidBBLen = blockFactor;
    int64_t blockStarts[CORE_LIST_NUM];
    int64_t blockEnds[CORE_LIST_NUM];
    blockStarts[0] = 0;
    blockEnds[blockOuter - 1] =
        fBaseParams.b * fBaseParams.n2 * fBaseParams.g * fBaseParams.s1Outer * fBaseParams.s2Outer;
    
    uint32_t coreNum = 0;
    int64_t tmepBlock = 0;
    for (int64_t bIdx = 0; bIdx < fBaseParams.b; ++bIdx) {
        for (int64_t nIdx = 0; nIdx < fBaseParams.n2; ++nIdx) {
            SetSparsePrefixBlockInterval(bIdx, nIdx, s1ValidIdx, blockStarts, blockEnds, coreNum, tmepBlock);
        }
    }

    for (uint32_t coreIdx = static_cast<uint32_t>(blockOuter); coreIdx < CORE_LIST_NUM; ++coreIdx) {
        blockStarts[coreIdx] = 0;
        blockEnds[coreIdx] = 0;
    }
    std::copy(std::begin(blockStarts), std::end(blockStarts), std::begin(fBaseParams.blockStarts));
    std::copy(std::begin(blockEnds), std::end(blockEnds), std::begin(fBaseParams.blockEnds));

    return ge::GRAPH_SUCCESS;
}

int64_t FlashAttentionScoreGradTilingUs1s2Bs2Regbase::FindBandIdx()
{
    if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CASUAL_BAND)) {
        for (int64_t i = fBaseParams.b - 1; i >= 0; i--) {
            if (fBaseParams.actualSeqQlen[i] != 0) {
                return i;
            }
        }
    } else if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND_LEFT_UP_CASUAL)) {
        for (int64_t i = 0; i < fBaseParams.b; i++) {
            if (fBaseParams.actualSeqQlen[i] != 0) {
                return i;
            }
        }
    }
    return 0;
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::CalValidUnpadBlockInfo(int64_t batchIdx,
    std::vector<std::vector<std::vector<int64_t>>> &calculatedBlockInfo)
{
    int64_t actualS1Len = fBaseParams.actualSeqQlen[batchIdx];
    int64_t actualS2Len = fBaseParams.actualSeqKvlen[batchIdx];
    // 对unpad场景的token值做二次校正
    // sparse_mode =4 (band)时 或者sparse_mode ==3 (RIGHT_DOWN_CAUSAL) 时，token以右下角为基准，需要校正
    int64_t actualCalcS1Token = fBaseParams.s1Token;
    int64_t actualCalcS2Token = fBaseParams.s2Token;
    if ((fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CASUAL_BAND) &&
        batchIdx != fBaseParams.bandIdx) ||
        (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND_LEFT_UP_CASUAL) &&
        batchIdx != fBaseParams.bandIdx)) {
        actualCalcS1Token = INT32_MAX;
        actualCalcS2Token = 0;
    }
    if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CAUSAL) ||
        fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND) ||
        fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CASUAL_BAND) ||
        (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND_LEFT_UP_CASUAL) &&
        batchIdx == fBaseParams.bandIdx)) {
        actualCalcS1Token = actualCalcS1Token + actualS1Len - actualS2Len;
        actualCalcS2Token = actualCalcS2Token - actualS1Len + actualS2Len;
    }

    // unpad 场景下s2Outer是按照最大的s2计算得到的
    for (int64_t j = 0; j < fBaseParams.s2Outer; j++) {
        if (fBaseParams.cvS2Inner * j >= actualS2Len) {
            calculatedBlockInfo[batchIdx][j][BEGIN_IDX] = 0;
            calculatedBlockInfo[batchIdx][j][END_IDX] = 0;
        } else {
            int64_t leftIntersectionPoint = std::max(int64_t(fBaseParams.cvS2Inner * j) - actualCalcS2Token, 0L);
            if (leftIntersectionPoint > int64_t(actualS1Len)) {
                calculatedBlockInfo[batchIdx][j][BEGIN_IDX] =
                    (actualS1Len + fBaseParams.s1CvInner - 1) / fBaseParams.s1CvInner;
            } else {
                calculatedBlockInfo[batchIdx][j][BEGIN_IDX] = leftIntersectionPoint / fBaseParams.s1CvInner;
            }
            int64_t cvBlockTail = fBaseParams.cvS2Inner * (j + 1) > actualS2Len ?
                                        actualS2Len - fBaseParams.cvS2Inner * j :
                                        fBaseParams.cvS2Inner;
            calculatedBlockInfo[batchIdx][j][END_IDX] =
                int64_t(std::min(int64_t(actualS1Len),
                                    std::max(fBaseParams.cvS2Inner * j + cvBlockTail + actualCalcS1Token, 0L)) +
                        fBaseParams.s1CvInner - 1) /
                fBaseParams.s1CvInner;
        }

        int64_t tmpLength = calculatedBlockInfo[batchIdx][j][END_IDX] > calculatedBlockInfo[batchIdx][j][BEGIN_IDX] ?
                                calculatedBlockInfo[batchIdx][j][END_IDX] - calculatedBlockInfo[batchIdx][j][BEGIN_IDX] :
                                0;
        if (j == 0) {
            calculatedBlockInfo[batchIdx][j][SUM_S1S2] = tmpLength;
        } else {
            calculatedBlockInfo[batchIdx][j][SUM_S1S2] = calculatedBlockInfo[batchIdx][j - 1][SUM_S1S2] + tmpLength;
        }

        calculatedBlockInfo[batchIdx][j][SUM_ALL] = 0; // 初始化清零

        OPS_LOG_D("FillBlockInfo", " s2Outer idx = %ld: Begin = %ld, End = %ld, Sum_S1S2 = %ld", j,
                    calculatedBlockInfo[batchIdx][j][BEGIN_IDX], calculatedBlockInfo[batchIdx][j][END_IDX],
                    calculatedBlockInfo[batchIdx][j][SUM_S1S2]);
    }
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::FillBlockInfoLoadBalance(
    std::vector<std::vector<int64_t>> &totalBlockInfo,
    std::vector<std::vector<float>> &acturalBlockInfo)
{
    acturalBlockInfo[fBaseParams.b][0] = 0;
    acturalBlockInfo[fBaseParams.b + 1][0] = 0;
    OPS_LOG_D("FillBlockInfoLoadBalance", "SparseMode %u, find band index %u", fBaseParams.sparseMode, fBaseParams.bandIdx);

    for (int64_t i = 0; i < fBaseParams.b; i++) {
        int64_t actualS1Len = fBaseParams.actualSeqQlen[i];
        int64_t actualS2Len = fBaseParams.actualSeqKvlen[i];

        auto actualS1Outer = (actualS1Len + fBaseParams.s1CvInner - 1) / fBaseParams.s1CvInner;
        auto actualS2Outer = (actualS2Len + fBaseParams.cvS2Inner - 1) / fBaseParams.cvS2Inner;
        totalBlockInfo[i][0] = actualS1Outer * actualS2Outer;

        // 对unpad场景的token值做二次校正
        // sparse_mode =4 (band)时 或者sparse_mode ==3 (RIGHT_DOWN_CAUSAL) 时，token以右下角为基准，需要校正
        int64_t actualCalcS1Token = fBaseParams.s1Token;
        int64_t actualCalcS2Token = fBaseParams.s2Token;
        if ((fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CASUAL_BAND) && i != fBaseParams.bandIdx) ||
            (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND_LEFT_UP_CASUAL) && i != fBaseParams.bandIdx)) {
            actualCalcS1Token = INT32_MAX;
            actualCalcS2Token = 0;
        }
        if (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CAUSAL) || fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND) ||
            fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CASUAL_BAND) ||
            (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND_LEFT_UP_CASUAL) && i == fBaseParams.bandIdx)) {
            actualCalcS1Token = actualCalcS1Token + actualS1Len - actualS2Len;
            actualCalcS2Token = actualCalcS2Token - actualS1Len + actualS2Len;
        }

        OPS_LOG_D("FillBlockInfoLoadBalance",
                  " b idx = %d: actualS1Len = %d, actualS2Len = %d, actualCalcS1Token = %ld, actualCalcS2Token = %ld",
                  i, actualS1Len, actualS2Len, actualCalcS1Token, actualCalcS2Token);

        // unpad 场景下s2Outer是按照最大的s2计算得到的
        for (int64_t j = 0; j < fBaseParams.s2Outer; j++) {
            if (fBaseParams.cvS2Inner * j >= actualS2Len) {
                acturalBlockInfo[i][j] = 0;
            } else {
                int64_t leftIntersectionPoint = std::max(int64_t(fBaseParams.cvS2Inner * j) - actualCalcS2Token, 0L);
                int64_t cvBlockTail = fBaseParams.cvS2Inner * (j + 1) > actualS2Len ?
                                          actualS2Len - fBaseParams.cvS2Inner * j :
                                          fBaseParams.cvS2Inner;

                float acturalS1Begin = static_cast<float>(leftIntersectionPoint > int64_t(actualS1Len) ? actualS1Len : leftIntersectionPoint);
                float acturalS1End = static_cast<float>(std::min(int64_t(actualS1Len), std::max(fBaseParams.cvS2Inner * j + cvBlockTail + actualCalcS1Token, 0L)));
                float acturalS1Num = acturalS1Begin > acturalS1End ? 0 : acturalS1End - acturalS1Begin;
                float acturalS2Num = static_cast<float>(cvBlockTail);
                acturalBlockInfo[i][j] = acturalS1Num / static_cast<float>(fBaseParams.s1CvInner) + acturalS2Num / static_cast<float>(fBaseParams.cvS2Inner);

                acturalBlockInfo[fBaseParams.b][0] += acturalBlockInfo[i][j] * fBaseParams.n2 * fBaseParams.g;
                acturalBlockInfo[fBaseParams.b + 1][0] = acturalBlockInfo[fBaseParams.b + 1][0] < acturalBlockInfo[i][j] ? acturalBlockInfo[i][j] : acturalBlockInfo[fBaseParams.b + 1][0];
            }
        }

        if (i == 0) {
            totalBlockInfo[0][1] = fBaseParams.n2 * fBaseParams.g * totalBlockInfo[0][0];
        } else {
            totalBlockInfo[i][1] = fBaseParams.n2 * fBaseParams.g * totalBlockInfo[i][0] + totalBlockInfo[i - 1][1];
        }
    }
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::FillBlockInfo(
    std::vector<std::vector<std::vector<int64_t>>> &calculatedBlockInfo,
    std::vector<std::vector<int64_t>> &totalBlockInfo)
{
    OPS_LOG_D("FillBlockInfo", " Starting load balancing calculation in TND scenario");
    OPS_LOG_D("FillBlockInfo", "SparseMode %u, find band index %u", fBaseParams.sparseMode, fBaseParams.bandIdx);

    for (int64_t i = 0; i < fBaseParams.b; i++) {
        int64_t actualS1Len = fBaseParams.actualSeqQlen[i];
        int64_t actualS2Len = fBaseParams.actualSeqKvlen[i];

        auto actualS1Outer = (actualS1Len + fBaseParams.s1CvInner - 1) / fBaseParams.s1CvInner;
        auto actualS2Outer = (actualS2Len + fBaseParams.cvS2Inner - 1) / fBaseParams.cvS2Inner;
        totalBlockInfo[i][0] = actualS1Outer * actualS2Outer;

        CalValidUnpadBlockInfo(i, calculatedBlockInfo);

        if (i == 0) {
            calculatedBlockInfo[0][0][SUM_ALL] =
                fBaseParams.n2 * fBaseParams.g * calculatedBlockInfo[0][fBaseParams.s2Outer - 1][SUM_S1S2];
            totalBlockInfo[0][1] = fBaseParams.n2 * fBaseParams.g * totalBlockInfo[0][0];
        } else {
            calculatedBlockInfo[i][0][SUM_ALL] =
                fBaseParams.n2 * fBaseParams.g * calculatedBlockInfo[i][fBaseParams.s2Outer - 1][SUM_S1S2] +
                calculatedBlockInfo[i - 1][0][SUM_ALL];
            totalBlockInfo[i][1] = fBaseParams.n2 * fBaseParams.g * totalBlockInfo[i][0] + totalBlockInfo[i - 1][1];
        }
        OPS_LOG_D("FillBlockInfo", "Up to b idx = %ld , a total of %ld blocks that need to be calculated", i,
                  calculatedBlockInfo[i][0][SUM_ALL]);
    }
}

bool FlashAttentionScoreGradTilingUs1s2Bs2Regbase::isPossible(
    const std::vector<std::vector<float>> &acturalBlockInfo, const float possibleMax)
{
    float currentSum = 0;
    int64_t needCoreNum = 1;
    int64_t n2g = fBaseParams.n2 * fBaseParams.g;
    int64_t bn2g = fBaseParams.b * n2g;
    for (int64_t i = 0; i < bn2g; i++) {
        int64_t b = i / n2g;
        for (int64_t j = 0; j < fBaseParams.s2Outer; j++) {
            float num = acturalBlockInfo[b][j];
            if (currentSum + num > possibleMax) {
                needCoreNum += 1;
                currentSum = num;
            } else {
                currentSum += num;
            }
            if (needCoreNum > fBaseParams.aicNum) {
                return false;
            }
        }
    }
    return true;
}

float FlashAttentionScoreGradTilingUs1s2Bs2Regbase::binarySearchMaxBlockNumPerCore(
    const std::vector<std::vector<float>> &acturalBlockInfo)
{
    float left = acturalBlockInfo[fBaseParams.b + 1][0];
    float right = acturalBlockInfo[fBaseParams.b][0];
    float mid = 0;
    while (left < right - 1) {
        mid = (left + right) / NUM_TWO;
        if (isPossible(acturalBlockInfo, mid)) {
            right = mid;
        } else {
            left = mid + 1;
        }
    }
    return right;
}

bool FlashAttentionScoreGradTilingUs1s2Bs2Regbase::GetBlockInfoOfBNS4TND()
{
    std::vector<std::vector<int64_t>> totalBlockInfo(fBaseParams.b, std::vector<int64_t>(TOTAL_BLOCK_DIMENSION));
    std::vector<std::vector<float>> acturalBlockInfo(fBaseParams.b + NUM_TWO, std::vector<float>(fBaseParams.s2Outer));
    FillBlockInfoLoadBalance(totalBlockInfo, acturalBlockInfo);

    float maxBlockNumPerCore = binarySearchMaxBlockNumPerCore(
        acturalBlockInfo);

    int64_t blockStarts[CORE_LIST_NUM];
    int64_t blockEnds[CORE_LIST_NUM];

    if (!CaclePerCoreBlockInfo(totalBlockInfo, acturalBlockInfo, maxBlockNumPerCore, blockStarts, blockEnds)) {
        return false;
    }

    for (int64_t c = 0; c < fBaseParams.blockOuter; c++) {
        OPS_LOG_D("GetBlockInfoOfBNS4TND", "blockNum[%ld], blockStarts = %ld , blockEnds = %ld", c, blockStarts[c],
                  blockEnds[c]);
    }

    for (uint32_t c = fBaseParams.blockOuter; c < CORE_LIST_NUM; c++) {
        blockStarts[c] = 0;
        blockEnds[c] = 0;
    }
    std::copy(std::begin(blockStarts), std::end(blockStarts), std::begin(fBaseParams.blockStarts));
    std::copy(std::begin(blockEnds), std::end(blockEnds), std::begin(fBaseParams.blockEnds));

    return true;
}

bool FlashAttentionScoreGradTilingUs1s2Bs2Regbase::CaclePerCoreBlockInfo(
    const std::vector<std::vector<int64_t>> &totalBlockInfo, const std::vector<std::vector<float>> &acturalBlockInfo,
    const float maxBlockNumPerCore, int64_t (&blockStarts)[CORE_LIST_NUM], int64_t (&blockEnds)[CORE_LIST_NUM])
{
    float currentSum = 0;
    int64_t coreIdx = 0;
    int64_t n2g = fBaseParams.n2 * fBaseParams.g;
    int64_t bn2g = fBaseParams.b * n2g;
    for (int64_t i = 0; i < bn2g; i++) {
        int64_t b = i / n2g;
        int64_t n = i % n2g;
        int64_t actualS1Outer = (fBaseParams.actualSeqQlen[b] + fBaseParams.s1CvInner - 1) / fBaseParams.s1CvInner;
        for (int64_t j = 0; j < fBaseParams.s2Outer; j++) {
            float num = acturalBlockInfo[b][j];
            if (coreIdx >= CORE_LIST_NUM) {
                OPS_LOG_D("GetBlockInfoOfBNS4TND", " Not support BN2S2.");
                return false;
            } else if (currentSum + num > maxBlockNumPerCore) {
                OPS_LOG_D("GetBlockInfoOfBNS4TND", " blockIdx = %ld: acturalBlock = %ld", coreIdx, currentSum);
                int64_t preBatchBlockNum = b == 0 ? 0 : totalBlockInfo[b - 1][1];
                int64_t preNGBlockNum = n * totalBlockInfo[b][0];
                int64_t preS2BlockNum = j * actualS1Outer;

                blockEnds[coreIdx] = preBatchBlockNum + preNGBlockNum + preS2BlockNum;
                blockStarts[coreIdx + 1] = blockEnds[coreIdx];
                coreIdx += 1;
                currentSum = num;
            } else {
                currentSum += num;
            }
        }
    }
    OPS_LOG_D("GetBlockInfoOfBNS4TND", " blockIdx = %ld: acturalBlock = %ld", coreIdx, currentSum);

    blockStarts[0] = 0;
    blockEnds[coreIdx] = totalBlockInfo[fBaseParams.b - 1][1];

    fBaseParams.blockOuter = coreIdx + 1;
    return true;
}

void FlashAttentionScoreGradTilingUs1s2Bs2Regbase::GetUnpadS1S2OuterIndex(int64_t& s1oIdx, int64_t& s2oIdx,
    int64_t gTail, int64_t bIdx, std::vector<std::vector<std::vector<int64_t>>> &calculatedBlockInfo)
{
    int64_t s1oTail = 0;
    for (int64_t i = 0; i < fBaseParams.s2Outer; i++) {
        if (calculatedBlockInfo[bIdx][i][SUM_S1S2] > gTail) {
            s2oIdx = i;
            s1oTail = (i == 0) ? gTail : gTail - calculatedBlockInfo[bIdx][i - 1][SUM_S1S2];
            s1oIdx = calculatedBlockInfo[bIdx][i][BEGIN_IDX] + s1oTail;
            break;
        }
    }
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::GetSparseUnpadBlockInfo()
{
    std::vector<std::vector<std::vector<int64_t>>> calculatedBlockInfo(
        fBaseParams.b,
        std::vector<std::vector<int64_t>>(fBaseParams.s2Outer, std::vector<int64_t>(CALCULATED_BLOCK_DIMENSION)));
    std::vector<std::vector<int64_t>> totalBlockInfo(fBaseParams.b, std::vector<int64_t>(TOTAL_BLOCK_DIMENSION));
    FillBlockInfo(calculatedBlockInfo, totalBlockInfo);

    // block split
    int64_t fusedOuter = calculatedBlockInfo[fBaseParams.b - 1][0][SUM_ALL];
    int64_t blockFactor = (fusedOuter + fBaseParams.aicNum - 1) / fBaseParams.aicNum;
    int64_t blockOuter = (fusedOuter + blockFactor - 1) / blockFactor;

    OPS_LOG_D("GetSparseUnpadBlockInfo", " fusedOuter = %ld: blockFactor = %ld, blockOuter = %ld", fusedOuter, blockFactor,
              blockOuter);
    fBaseParams.blockOuter = blockOuter;
    fBaseParams.blockFactor = blockFactor;
    fBaseParams.maxValidBBLen = blockFactor;

    int64_t bIdx = 0;
    int64_t bTail = 0;
    int64_t n2Idx = 0;
    int64_t n2Tail = 0;
    int64_t gIdx = 0;
    int64_t gTail = 0;
    int64_t s1oIdx = 0;
    int64_t s1oTail = 0;
    int64_t s2oIdx = 0;

    int64_t blockStarts[CORE_LIST_NUM];
    int64_t blockEnds[CORE_LIST_NUM];
    blockStarts[0] = 0;
    blockEnds[blockOuter - 1] = totalBlockInfo[fBaseParams.b - 1][1];

    int64_t s1OuterTmp = 0;

    OPS_LOG_D("GetSparseUnpadBlockInfo", "Load balancing calculation results in TND scenario:");
    for (int64_t c = 1; c < blockOuter; c++) {
        int64_t currentIdx = std::min(c * blockFactor, fusedOuter);

        for (int64_t b = 0; b < fBaseParams.b; b++) {
            if (calculatedBlockInfo[b][0][SUM_ALL] > currentIdx) {
                bIdx = b;
                auto s1os2o = calculatedBlockInfo[b][fBaseParams.s2Outer - 1][SUM_S1S2];
                auto gs1os2o = s1os2o * fBaseParams.g;
                bTail = (b == 0) ? currentIdx : currentIdx - calculatedBlockInfo[b - 1][0][SUM_ALL];
                n2Idx = bTail / gs1os2o;
                n2Tail = bTail % gs1os2o;
                gIdx = n2Tail / s1os2o;
                gTail = n2Tail % s1os2o;

                GetUnpadS1S2OuterIndex(s1oIdx, s2oIdx, gTail, b, calculatedBlockInfo);
                s1OuterTmp = (fBaseParams.actualSeqQlen[b] + fBaseParams.s1CvInner - 1) / fBaseParams.s1CvInner;
                break;
            }
        }
        if (bIdx == 0) {
            blockStarts[c] = (n2Idx * fBaseParams.g + gIdx) * totalBlockInfo[bIdx][0] + s2oIdx * s1OuterTmp + s1oIdx;
        } else {
            blockStarts[c] = totalBlockInfo[bIdx - 1][1] + (n2Idx * fBaseParams.g + gIdx) * totalBlockInfo[bIdx][0] +
                             s2oIdx * s1OuterTmp + s1oIdx;
        }

        blockEnds[c - 1] = blockStarts[c];
    }

    for (int64_t c = 0; c < blockOuter; c++) {
        OPS_LOG_D("GetSparseUnpadBlockInfo", "blockNum[%ld], blockStarts = %ld , blockEnds = %ld ", c, blockStarts[c],
                  blockEnds[c]);
    }

    for (uint32_t c = static_cast<uint32_t>(blockOuter); c < CORE_LIST_NUM; c++) {
        blockStarts[c] = 0;
        blockEnds[c] = 0;
    }
    std::copy(std::begin(blockStarts), std::end(blockStarts), std::begin(fBaseParams.blockStarts));
    std::copy(std::begin(blockEnds), std::end(blockEnds), std::begin(fBaseParams.blockEnds));

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::CheckAttenMaskShape()
{
    // check atten_mask shape when enable atten_mask_compress
    if (fBaseParams.attenMaskCompressMode == 0) {
        bool invalid = fBaseParams.attenMaskOptional != EMPTY_TENSOR && fBaseParams.layoutType != INPUT_FROAMT_TND &&
                       (static_cast<int64_t>(fBaseParams.attenMaskS1Size) *
                        static_cast<int64_t>(fBaseParams.attenMaskS2Size) <
                        static_cast<int64_t>(fBaseParams.s1) * static_cast<int64_t>(fBaseParams.s2));
        if (invalid) {
            OPS_LOG_E("CheckAttenMaskShape", "atten mask shape [%u,%u] is invalid.", fBaseParams.attenMaskS1Size,
                      fBaseParams.attenMaskS2Size);
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    if (fBaseParams.attenMaskCompressMode == static_cast<uint32_t>(AttenMaskCompressMode::PREFIX_COMPRESS_MODE)) {
        if (fBaseParams.attenMaskS1Size != PREFIX_COMPRESS_S1_SIZE ||
            fBaseParams.attenMaskS2Size != ATTEN_MASK_COMPRESS_LIMIT) {
            OPS_LOG_E("Atten Mask Compress",
                      "atten mask shape for prefix compress mode is invalid, try setting it to [3072, 2048].");
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    if (fBaseParams.attenMaskS1Size != fBaseParams.attenMaskS2Size) {
        OPS_LOG_E("Atten Mask Compress", "atten mask shape is not square.");
        return ge::GRAPH_FAILED;
    }

    if (fBaseParams.attenMaskS2Size != ATTEN_MASK_COMPRESS_LIMIT) {
        OPS_LOG_E("Atten Mask Compress", "atten mask shape is invalid, try setting it to [2048, 2048].");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGradTilingUs1s2Bs2Regbase::SaveToTilingData()
{
    s1s2BNGS1S2BaseParams_->set_coreNum(fBaseParams.coreNum);
    // set tilingdata baseinfo
    s1s2BNGS1S2BaseParams_->set_b(fBaseParams.b);
    s1s2BNGS1S2BaseParams_->set_n2(fBaseParams.n2);
    s1s2BNGS1S2BaseParams_->set_g(fBaseParams.g);
    s1s2BNGS1S2BaseParams_->set_s1(fBaseParams.s1);
    s1s2BNGS1S2BaseParams_->set_d(fBaseParams.d);
    s1s2BNGS1S2BaseParams_->set_d1(fBaseParams.d1);
    s1s2BNGS1S2BaseParams_->set_s2(fBaseParams.s2);
    s1s2BNGS1S2BaseParams_->set_pseOptional(fBaseParams.pseOptional);
    s1s2BNGS1S2BaseParams_->set_pseType(fBaseParams.pseType);
    s1s2BNGS1S2BaseParams_->set_pseShapeType(fBaseParams.pseShapeType);
    s1s2BNGS1S2BaseParams_->set_pseLayoutType(fBaseParams.pseLayoutType);
    s1s2BNGS1S2BaseParams_->set_pseDtype(fBaseParams.pseDtype);
    s1s2BNGS1S2BaseParams_->set_attenMaskOptional(fBaseParams.attenMaskOptional);
    s1s2BNGS1S2BaseParams_->set_attenMaskShapeType(fBaseParams.attenMaskShapeType);
    s1s2BNGS1S2BaseParams_->set_attenMaskDtype(fBaseParams.attenMaskDtype);
    s1s2BNGS1S2BaseParams_->set_layout(fBaseParams.layoutType);
    s1s2BNGS1S2BaseParams_->set_scaleValue(fBaseParams.scaleValue);
    s1s2BNGS1S2BaseParams_->set_keepProb(fBaseParams.keepProb);
    s1s2BNGS1S2BaseParams_->set_keepProbUint8(fBaseParams.keepProbUint8);
    // fBaseParams.s1Token int64_t类型   s1s2BNGS1S2BaseParams_->s1Token  int32_t类型 防止溢出
    s1s2BNGS1S2BaseParams_->set_s1Token(fBaseParams.s1Token > INT32_MAX ? INT32_MAX : fBaseParams.s1Token);
    s1s2BNGS1S2BaseParams_->set_s2Token(fBaseParams.s2Token > INT32_MAX ? INT32_MAX : fBaseParams.s2Token);
    s1s2BNGS1S2BaseParams_->set_sparseMode(fBaseParams.sparseMode);
    s1s2BNGS1S2BaseParams_->set_attenMaskS2Size(fBaseParams.attenMaskS2Size);
    s1s2BNGS1S2BaseParams_->set_attenMaskCompressMode(fBaseParams.attenMaskCompressMode);
    s1s2BNGS1S2BaseParams_->set_seed(fBaseParams.seed);
    s1s2BNGS1S2BaseParams_->set_offset(fBaseParams.offset);
    // 分核优化，对于超出l2 cache的case优先多个核处理BN下的S1S2
    bool isExceedL2Cache = CheckExceedL2Cache();
    bool isNoMaskCasual = fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::NO_MASK) &&
                          fBaseParams.s1Token >= fBaseParams.s1 && fBaseParams.s2Token == 0;
    bool isBandCasual = fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::BAND) &&
                        fBaseParams.s1Token >= fBaseParams.s1 && fBaseParams.s2Token == 0;
    bool isNoMask = fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::NO_MASK) &&
                    fBaseParams.s1Token >= fBaseParams.s1 && fBaseParams.s2Token >= fBaseParams.s2;
    s1s2BNGS1S2BaseParams_->set_isSplitByBlockIdx(
        isExceedL2Cache && fBaseParams.splitAxis == SplitAxisEnum::BN2GS1S2 &&
        fBaseParams.layoutType != INPUT_FROAMT_TND && fBaseParams.s1 >= fBaseParams.s2 &&
        fBaseParams.blockOuter == fBaseParams.aicNum &&
        (isBandCasual || isNoMaskCasual || isNoMask ||
         (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::LEFT_UP_CAUSAL)) ||
         (fBaseParams.sparseMode == static_cast<uint32_t>(SparseMode::RIGHT_DOWN_CAUSAL))));
    // s1/s2 split
    s1s2BNGS1S2SplitCoreParams_->set_s1Outer(fBaseParams.s1Outer);
    s1s2BNGS1S2SplitCoreParams_->set_s1Inner(fBaseParams.s1Inner);
    s1s2BNGS1S2SplitCoreParams_->set_s1CvInner(fBaseParams.s1CvInner);
    s1s2BNGS1S2SplitCoreParams_->set_s1Tail(fBaseParams.s1Tail);
    s1s2BNGS1S2SplitCoreParams_->set_s1CvTail(fBaseParams.s1CvTail);
    s1s2BNGS1S2SplitCoreParams_->set_s2Outer(fBaseParams.s2Outer);
    s1s2BNGS1S2SplitCoreParams_->set_s2Inner(fBaseParams.s2Inner);
    s1s2BNGS1S2SplitCoreParams_->set_s2Tail(fBaseParams.s2Tail);
    s1s2BNGS1S2SplitCoreParams_->set_bandIdx(fBaseParams.bandIdx);
    s1s2BNGS1S2BlockNumList_->set_blockStarts(fBaseParams.blockStarts);
    s1s2BNGS1S2BlockNumList_->set_blockEnds(fBaseParams.blockEnds);
    s1s2BNGS1S2SplitCoreParams_->set_blockOuter(fBaseParams.blockOuter);
    s1s2BNGS1S2SplitCoreParams_->set_maxValidBBLen(fBaseParams.maxValidBBLen);
    s1s2BNGS1S2SplitCoreParams_->set_noNeedDeter(fBaseParams.noNeedDeter);
    s1s2BNGS1S2SplitCoreParams_->set_dqIsNeedDeter(fBaseParams.dqIsNeedDeter);
    s1s2BNGS1S2SplitCoreParams_->set_dkDvIsNeedDeter(fBaseParams.dkDvIsNeedDeter);
    deterParam->set_deterMaxRound(fBaseParams.deterMaxRound);
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE_WITH_SOCVERSION(FlashAttentionScoreGrad, FlashAttentionScoreGradTilingUs1s2Bs2Regbase, (int32_t)platform_ascendc::SocVersion::ASCEND910_95, 950);
REGISTER_TILING_TEMPLATE_WITH_SOCVERSION(FlashAttentionScoreGrad, FlashAttentionScoreGradTilingUnpaddedAttensionRegbase, (int32_t)platform_ascendc::SocVersion::ASCEND910_95, 900);
}
} // namespace optiling
