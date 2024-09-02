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
 * \file flash_attention_score_grad_tiling_s1s2_gs1_bn2s2.cpp
 * \brief
 */

#include "flash_attention_score_grad_tiling_s1s2_gs1_bn2s2.h"
#include "tiling/tiling_type.h"
#include "tiling/tiling_templates_registry.h"

namespace optiling {

constexpr int64_t INITIAL_S1_SPLIT_NUM = 128; // to avoid repeat max value 255
constexpr uint32_t DET_MUL_CORE_SYNC_BUFFER = 256 * 1024;

constexpr uint32_t EMPTY_TENSOR = 0;
constexpr uint32_t NORMAL_TENSOR = 1;

constexpr uint32_t MAX_BASIC_BLOCK_SIZE = 1024;
constexpr uint32_t PSE_NORMAL_SHAPE_DIM = 4;

constexpr uint32_t ATTEN_MASK_SHAPE_DIMS_0 = 0;
constexpr uint32_t ATTEN_MASK_SHAPE_DIMS_1 = 1;
constexpr uint32_t ATTEN_MASK_DIM_LENGTH_2 = 2;
constexpr uint32_t ATTEN_MASK_DIM_LENGTH_4 = 4;

constexpr uint32_t PSE_DIM_NUM_1 = 1;
constexpr uint32_t PSE_DIM_NUM_2 = 2;

constexpr uint32_t INPUT_FORMAT_BN2GS2D = 0; // BNSD
constexpr uint32_t INPUT_FORMAT_S2BN2GD = 1; // SBH
constexpr uint32_t INPUT_FORMAT_BS2N2GD = 2; // BSH  BSND
constexpr uint32_t INPUT_FORMAT_TND = 3;     // TND

constexpr uint32_t CORE_INIT_NUM = 40;
constexpr uint32_t MATMUL_SIZE = 8 * 1024;
constexpr uint32_t VEC_CALC_SIZE = 8 * 1024;

constexpr uint32_t INPUT_ALIGN = 16;
constexpr uint32_t GM_ALIGN = 512;

constexpr uint32_t SOFT_MAX_PERF = 64;

constexpr uint32_t TOTAL_BLOCK_DIMENSION = 2;
constexpr uint32_t CALCULATED_BLOCK_DIMENSION = 4;
constexpr uint32_t BEGIN_IDX = 0;
constexpr uint32_t END_IDX = 1;
constexpr uint32_t SUM_GS1S2 = 2;
constexpr uint32_t SUM_ALL = 3;
constexpr uint32_t TOTAL_SUM_GS1S2 = 0;
constexpr uint32_t TOTAL_SUM_ALL = 1;
constexpr uint32_t LENGTH_IDX = 2;

constexpr uint32_t FP16_BYTES = 2;
constexpr uint32_t FP16_BLOCK_NUMS = 16;
constexpr uint32_t FP32_BYTES = 4;
constexpr uint32_t FP32_BLOCK_NUMS = 8;
constexpr uint32_t C0_SIZE = 16;
constexpr uint32_t DB_NUM = 2;

constexpr uint32_t WORKSPACE_BUFFER = 20 * 1024 * 1024;
constexpr uint32_t BIT_NUMS = 8;
constexpr uint32_t ASCENDC_API_TEMP_BUFFER_33K = 32 * 1024 + 1024; // ND2ND NEED ANOTHER 1K
constexpr uint32_t ASCENDC_API_TEMP_BUFFER_32K = 32 * 1024;
constexpr uint32_t API_BOOL_ALIGN = 32;                        // ASCEND API ATTENMASK OR DROPOUT LAST DIM ALIGN

constexpr uint32_t MAX_S2_INNER = 256;
constexpr uint32_t SFMG_S1_INNER = 128;
constexpr uint32_t CUBE_BASIC_BLOCK_SIZE = 256 * 256;
constexpr uint32_t MAX_D = 512;
const char* templateNamegS1 = "FlashAttentionScoreGradTilingS1s2Gs1Bn2s2";

bool FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::IsCapable()
{
    // 确定性计算
    if (context_->GetDeterministic() != 1) {
        OPS_LOG_I(context_, "FlashAttentionScoreGradTilingS1s2Gs1Bn2S2 only support deterministic, "
                 "but this flag is %d", context_->GetDeterministic());
        return false;
    }

    // TND
    if (fBaseParams.layoutType != INPUT_FORMAT_TND) {
        OPS_LOG_I(context_, "FlashAttentionScoreGradTilingS1s2Gs1Bn2S2 only support TND inputformat.");
        return false;
    }

    // fp32不支持
    if (fBaseParams.queryType == ge::DT_FLOAT) {
        OPS_LOG_I(context_, "FlashAttentionScoreGradTilingS1s2Gs1Bn2S2 not support fp32.");
        return false;
    }

    // TND maxS1 >= s1BasicBlock
    uint32_t s1BasicBlock = 0;
    if (fBaseParams.d <= MAX_D_64) {
        s1BasicBlock = CV_INNER_PAIR[MAX_D_64].first;
    } else if (fBaseParams.d > MAX_D_64 && fBaseParams.d <= MAX_D_128) {
        s1BasicBlock = CV_INNER_PAIR[MAX_D_128].first;
    } else if (fBaseParams.d > MAX_D_128 && fBaseParams.d <= MAX_D_256) {
        s1BasicBlock = CV_INNER_PAIR[MAX_D_256].first;
    } else {
        s1BasicBlock = CV_INNER_PAIR[MAX_D_512].first;
    }
    if (fBaseParams.s1 < s1BasicBlock) {
        OPS_LOG_I(context_, "FlashAttentionScoreGradTilingS1s2Gs1Bn2S2 only support maxS1 is more and equal than "
                            "s1BasicBlock: %d, but maxS1 is %ld.", s1BasicBlock, fBaseParams.s1);
        return false;
    }

    // 不支持D>512 or D不对齐
    if (fBaseParams.d > MAX_D || fBaseParams.d % INPUT_ALIGN != 0) {
        OPS_LOG_I(context_,
                  "FlashAttentionScoreGradTilingS1s2Gs1Bn2S2 not support this case: D: %ld > 512 or not align.",
                  fBaseParams.d);
        return false;
    }
    // 平台核数不支持cube分组
    if (CUBE_CORE_GROUP.count(fBaseParams.coreNum) <= 0) {
        OPS_LOG_I(context_, "FlashAttentionScoreGradTilingS1s2Gs1Bn2S2 not support this platform.");
        return false;
    }
    return true;
}

uint64_t FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::GetTilingKey() const
{
    auto dtypeValue = fBaseParams.queryType == ge::DT_BF16 ? DtypeEnum::BFLOAT16 : DtypeEnum::FLOAT16_PRECISION;
    auto unpackValue = fBaseParams.layoutType == INPUT_FORMAT_TND ? OptionEnum::ENABLE : OptionEnum::DISABLE;
    auto attenMaskCfg = fBaseParams.attenMaskOptional == EMPTY_TENSOR ? OptionEnum::DISABLE : OptionEnum::ENABLE;
    LayoutEnum inputLayout = LayoutEnum::BSND;
    if (fBaseParams.layoutType == INPUT_FORMAT_BN2GS2D) {        // 0
        inputLayout = LayoutEnum::BNSD;                          // 2
    } else if (fBaseParams.layoutType == INPUT_FORMAT_S2BN2GD) { // 1
        inputLayout = LayoutEnum::SBND;                          // 1
    } else if (fBaseParams.layoutType == INPUT_FORMAT_BS2N2GD) { // 2
        inputLayout = LayoutEnum::BSND;                          // 0
    } else if (fBaseParams.layoutType == INPUT_FORMAT_TND) {     // 3
        inputLayout = LayoutEnum::TND;                           // 3
    } else {
        OPS_LOG_E("GetTilingKey", "The layout type is not support!");
    }

    auto pseValue = fBaseParams.pseOptional == NORMAL_TENSOR ? OptionEnum::ENABLE : OptionEnum::DISABLE;
    auto dropValue = fBaseParams.keepProb < 1 ? OptionEnum::ENABLE : OptionEnum::DISABLE;
    auto mm1IsNZOut =
        fBaseParams.mm1IsNZOut && unpackValue != OptionEnum::ENABLE ? OptionEnum::ENABLE : OptionEnum::DISABLE;
    auto mm2IsNZOut = fBaseParams.mm2IsNZOut ? OptionEnum::ENABLE : OptionEnum::DISABLE;
    uint64_t tilingKey = GET_TILINGKEY(AxisEnum::S2, AxisEnum::S1, AxisEnum::S2,
                                       dtypeValue, inputLayout,
                                       SparseEnum::ALL, dropValue, pseValue, attenMaskCfg, mm1IsNZOut, mm2IsNZOut,
                                       GroupAxisEnum::GS1);
    OPS_LOG_I(context_, "FAGTiling S1s2Gs1Bn2s2 DoTiling success, tilingKey is %lu.", tilingKey);
    return tilingKey;
}

ge::graphStatus FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::GetPlatformInfo()
{
    uint32_t coreNum = CORE_INIT_NUM; // 40 is init core num

    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        auto compileInfoPtr = reinterpret_cast<const FlashAttentionScoreGradCompileInfo *>(context_->GetCompileInfo());
        OPS_ERR_IF(compileInfoPtr == nullptr, OPS_REPORT_CUBE_INNER_ERR(context_, "compile_info is null"),
                   return ge::GRAPH_FAILED);

        fBaseParams.coreNum = compileInfoPtr->aivNum;
        fBaseParams.aicNum = compileInfoPtr->aicNum;
        fBaseParams.ubSize = compileInfoPtr->ubSize;
        fBaseParams.l1Size = compileInfoPtr->l1Size;
        fBaseParams.l0aSize = compileInfoPtr->l0aSize;
        fBaseParams.l0cSize = compileInfoPtr->l0cSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        coreNum = ascendcPlatform.GetCoreNumAiv();
        OPS_ERR_IF(coreNum == 0,
                   OPS_REPORT_VECTOR_INNER_ERR("FlashAttentionScoreGradTilingS1s2Gs1Bn2s2", "num of coreNum is 0."),
                   return ge::GRAPH_FAILED);
        fBaseParams.coreNum = coreNum;

        fBaseParams.aicNum = ascendcPlatform.GetCoreNumAic();
        OPS_ERR_IF(fBaseParams.aicNum == 0,
                   OPS_REPORT_VECTOR_INNER_ERR("FlashAttentionScoreGradTilingS1s2Gs1Bn2s2", "num of aicNum is 0."),
                   return ge::GRAPH_FAILED);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, fBaseParams.ubSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, fBaseParams.l1Size);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, fBaseParams.l0aSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, fBaseParams.l0cSize);
    }

    fBaseParams.ubSize -= MATMUL_SIZE;
    OPS_ERR_IF(fBaseParams.ubSize <= 0,
               OPS_REPORT_VECTOR_INNER_ERR("FlashAttentionScoreGradTilingS1s2Gs1Bn2s2", "ubSize is invalid."),
               return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

bool FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::SetSparseParams()
{
    if (fBaseParams.sparseMode == PREFIX || fBaseParams.sparseMode == PREFIX_COMPRESS) {
        auto prefixNTensor = context_->GetOptionalInputTensor(PREFIX_N);
        if (prefixNTensor == nullptr) {
            OPS_LOG_W(context_, "FAG S1s2Gs1Bn2s2 sparseMode is prefix, but prefixN tensor is null!");
            return false;
        }

        auto &prefixShape = prefixNTensor->GetShape().GetStorageShape();
        if (prefixShape.GetDimNum() != 1 || prefixShape.GetDim(0) != fBaseParams.b) {
            OPS_LOG_W(context_, "FAG S1s2Gs1Bn2s2 sparseMode is prefix, but prefixshape size[%zu] or value is invalid!",
                      prefixShape.GetDimNum());
            return false;
        }

        const int64_t *value = prefixNTensor->GetData<int64_t>();
        if (value == nullptr) {
            OPS_LOG_W(context_, "FAG S1s2Gs1Bn2s2 sparseMode is prefix, but prefixN data is null pointer!");
            return false;
        }
        const size_t shapeSize = prefixNTensor->GetShapeSize();
        for (size_t i = 0; i < shapeSize; i++) {
            fBaseParams.prefixN.push_back(value[i]);
        }

        if (fBaseParams.prefixN.size() == static_cast<uint64_t>(fBaseParams.b)) {
            return true;
        } else {
            OPS_LOG_W(context_, "FAG S1s2Gs1Bn2s2 sparseMode is prefix, but prefixN size[%zu] or value is invalid!",
                      fBaseParams.prefixN.size());
            return false;
        }
    }

    if (fBaseParams.layoutType == INPUT_FORMAT_TND) {
        OPS_LOG_D("SetSparseParams ", " in the TND scenario,isSparse is true by default");
        return true;
    }

    if (fBaseParams.sparseMode == ALL_MASK || fBaseParams.attenMaskOptional == EMPTY_TENSOR) {
        OPS_LOG_D("SetSparseParams ", " in the ALL_MASK or attenMask is none scenario,isSparse is false");
        return false;
    }

    // 兼容老版本，未配置sparseMode或配置sparseMode为0的处理
    if (fBaseParams.sparseMode == NO_MASK) {
        if (int64_t(fBaseParams.s1) > fBaseParams.s1Token ||
            int64_t(fBaseParams.s2) > fBaseParams.s2Token) { // band场景，包含causal
            OPS_LOG_D("SetSparseParams ", " in the NONE_MASK  and token is band scenario,isSparse is true ");
            return true;
        } else {
            OPS_LOG_D("SetSparseParams ", " in the NONE_MASK  and token is not band scenario,isSparse is false");
            return false;
        }
    }

    if (fBaseParams.sparseMode == LEFT_UP_CAUSAL || fBaseParams.sparseMode == RIGHT_DOWN_CAUSAL ||
        fBaseParams.sparseMode == RIGHT_DOWN_CASUAL_BAND || fBaseParams.sparseMode == BAND_LEFT_UP_CASUAL) {
        OPS_LOG_D("SetSparseParams ", " in the LEFT_UP_CAUSAL  or RIGHT_DOWN_CAUSAL scenario,isSparse is true");
        return true;
    }

    if (fBaseParams.sparseMode == BAND &&
        (int64_t(fBaseParams.s1) > fBaseParams.s1Token || int64_t(fBaseParams.s2) > fBaseParams.s2Token)) {
        OPS_LOG_D("SetSparseParams ", " in the BAND  and token is band scenario,isSparse is true ");
        return true;
    }

    OPS_LOG_D("SetSparseParams ", " no scenario is hit, isSparse is false ");
    return false;
}

void FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::SetQKVStartIdx() {
    tilingData.s1s2BNGS1S2BaseParams.set_qStartIdx(0);
    tilingData.s1s2BNGS1S2BaseParams.set_kvStartIdx(0);
    auto qStartIdxTensor = context_->GetOptionalInputTensor(Q_START_IDX);
    if (qStartIdxTensor == nullptr) {
        OPS_LOG_W(context_, "[%s]qStartIdxTensor is null pointer", templateNamegS1);
        return;
    }
    auto &qStartIdxShape = qStartIdxTensor->GetShape().GetStorageShape();
    if (qStartIdxShape.GetDimNum() != 1) {
        OPS_LOG_W(context_, "[%s]qStartIdxShape is invalid %ld %ld", templateNamegS1, qStartIdxShape.GetDimNum(),
                  qStartIdxShape.GetDim(0));
        return;
    }
    /* Get Data from tensor. */
    const int64_t *value = qStartIdxTensor->GetData<int64_t>();
    if (value == nullptr) {
        OPS_LOG_W(context_, "[%s]qStartIdxShape data is null pointer", templateNamegS1);
        return;
    }
    fBaseParams.qStartIdx = value[0];

    auto kvStartIdxTensor = context_->GetOptionalInputTensor(KV_START_IDX);
    if (kvStartIdxTensor == nullptr) {
        OPS_LOG_W(context_, "[%s]kvStartIdxTensor is null pointer", templateNamegS1);
        return;
    }
    auto &kvStartIdxShape = kvStartIdxTensor->GetShape().GetStorageShape();
    if (kvStartIdxShape.GetDimNum() != 1) {
        OPS_LOG_W(context_, "[%s]kvStartIdxShape is invalid %ld %ld", templateNamegS1, kvStartIdxShape.GetDimNum(),
                  kvStartIdxShape.GetDim(0));
        return;
    }
    /* Get Data from tensor. */
    const int64_t *kvValue = kvStartIdxTensor->GetData<int64_t>();
    if (kvValue == nullptr) {
        OPS_LOG_W(context_, "[%s]qStartIdxShape data is null pointer", templateNamegS1);
        return;
    }
    fBaseParams.kvStartIdx = kvValue[0];

    tilingData.s1s2BNGS1S2BaseParams.set_qStartIdx(fBaseParams.qStartIdx);
    tilingData.s1s2BNGS1S2BaseParams.set_kvStartIdx(fBaseParams.kvStartIdx);
}

ge::graphStatus FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::ProcessPseInfo(const char *inputLayout)
{
    if (context_->GetAttrs()->GetAttrNum() > static_cast<size_t>(PSETYPE)) {
        fBaseParams.pseType = *(context_->GetAttrs()->GetAttrPointer<int64_t>(PSETYPE)); //8
        if (fBaseParams.pseType < 0 || fBaseParams.pseType >= PSE_INVALID_TYPE) {
            return false;
        }
    }

    auto pseShape = context_->GetOptionalInputShape(PSE_SHIFT);
    if (pseShape == nullptr || pseShape->GetStorageShape().GetDimNum() == 0) {
        fBaseParams.pseOptional = EMPTY_TENSOR;
        return ge::GRAPH_SUCCESS;
    }

    fBaseParams.pseOptional = NORMAL_TENSOR;
    auto pse = context_->GetOptionalInputDesc(PSE_SHIFT);
    if (fBaseParams.pseType == PSE_OUTER_MUL_ADD_TYPE || fBaseParams.pseType == PSE_OUTER_ADD_MUL_TYPE) {
        OPS_ERR_IF(pse->GetDataType() != context_->GetInputDesc(QUERY)->GetDataType(),
                   OPS_REPORT_VECTOR_INNER_ERR(context_,
                                               "FAG invalid pse dtype[%s], should be same with query's dtype",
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
    if (fBaseParams.pseType == PSE_INNER_MUL_ADD_TYPE ||
        fBaseParams.pseType == PSE_INNER_MUL_ADD_SQRT_TYPE) {
        if (pseShapeDim == PSE_DIM_NUM_1) {
            auto dim0 = pseShape->GetStorageShape().GetDim(DIM_0);
            OPS_ERR_IF(dim0 != fBaseParams.n1,
                   OPS_REPORT_VECTOR_INNER_ERR(context_, "FAG invalid pse shape %ld, should be same with n1 %ld",
                   dim0, fBaseParams.n1),
                   return ge::GRAPH_FAILED);
            fBaseParams.pseShapeType = PSE_1_N2_G_SLOPE;
        } else if (pseShapeDim == PSE_DIM_NUM_2) {
            auto dim0 = pseShape->GetStorageShape().GetDim(DIM_0);
            auto dim1 = pseShape->GetStorageShape().GetDim(DIM_1);
            OPS_ERR_IF(dim0 != fBaseParams.b || dim1 != fBaseParams.n1,
                   OPS_REPORT_VECTOR_INNER_ERR(context_,
                   "FAG invalid pse shape {%ld, %ld}, should be same with b n1 {%ld, %ld}",
                   dim0, dim1, fBaseParams.b, fBaseParams.n1),
                   return ge::GRAPH_FAILED);
            fBaseParams.pseShapeType = PSE_B_N2_G_SLOPE;
        } else {
            OPS_LOG_E(context_, "pse inner mode, unsupported pse shape");
            return ge::GRAPH_FAILED;
        }
    } else if (pseShapeDim == 1 && isTnd) {
        auto dim0 = pseShape->GetStorageShape().GetDim(DIM_0);
        bool isTndPseBN1S = isTnd && (dim0 == fBaseParams.t2 * fBaseParams.n1);
        bool isTndPseBNSS = isTnd && (dim0 == fBaseParams.sumS1S2Product * fBaseParams.n1);
        if (isTndPseBN1S) {
            fBaseParams.pseShapeType = PSE_SHAPE_TYPE_BN1S;
        } else if (isTndPseBNSS) {
            fBaseParams.pseShapeType = PSE_SHAPE_TYPE_BNSS;
        } else {
            OPS_LOG_E(context_, "pse inner mode, unsupported pse shape");
            return ge::GRAPH_FAILED;
        }
    } else {
        if (pseShapeDim != PSE_NORMAL_SHAPE_DIM) {
            OPS_LOG_I(context_, "The shape of pse is not 4 dimensions, got %ld", pseShapeDim);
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
        bool isTndPse =
            (strcmp(inputLayout, "TND") == 0 && int64_t(fBaseParams.s1) <= fBaseParams.s1Token && fBaseParams.s2Token == 0);
        bool isAlibi1NHS = isPse && isAlibiPse && (dim0 == 1);
        bool isAlibiBNHS = isPse && isAlibiPse && (dim0 == fBaseParams.b);
        bool isTndAlibiPse1NHS = isTndPse && isAlibiPse && (dim0 == 1);
        bool isTndAlibiPseBNHS = isTndPse && isAlibiPse && (dim0 == fBaseParams.b);

        if (isTndAlibiPse1NHS) {
            fBaseParams.pseShapeType = PSE_SHAPE_TYPE_1NHS;
        } else if (isTndAlibiPseBNHS) {
            fBaseParams.pseShapeType = PSE_SHAPE_TYPE_BNHS;
        } else if (isBN1S) {
            fBaseParams.pseShapeType = PSE_SHAPE_TYPE_BN1S;
        } else if (isBNSS) {
            fBaseParams.pseShapeType = PSE_SHAPE_TYPE_BNSS;
        } else if (is1NSS) {
            fBaseParams.pseShapeType = PSE_SHAPE_TYPE_1NSS;
        } else if (isAlibi1NHS) {
            fBaseParams.pseShapeType = PSE_SHAPE_TYPE_1NHS;
        } else if (isAlibiBNHS) {
            fBaseParams.pseShapeType = PSE_SHAPE_TYPE_BNHS;
        } else {
            OPS_LOG_I(context_, "The shape of pse[%ld,%ld,%ld,%ld] is invalid or token[%ld,%ld] not casual", dim0, dim1,
                      dim2, dim3, fBaseParams.s1Token, fBaseParams.s2Token);
            return ge::GRAPH_PARAM_INVALID;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::CheckAttenMaskShape()
{
    auto attenMaskShape = context_->GetOptionalInputShape(ATTEN_MASK);
    OPS_ERR_IF(attenMaskShape == nullptr,
               OPS_REPORT_VECTOR_INNER_ERR(context_, "attenMaskShape is nullptr."),
               return ge::GRAPH_FAILED);
    auto storageShape = attenMaskShape->GetStorageShape();
    size_t dimNum = storageShape.GetDimNum();
    fBaseParams.attenMaskS2Size = storageShape.GetDim(dimNum - LAST_AXIS_IDX);
    fBaseParams.attenMaskS1Size = storageShape.GetDim(dimNum - SEC_LAST_AXIS_IDX);

    if (dimNum == ATTEN_MASK_DIM_LENGTH_2) {
        fBaseParams.attenMaskShapeType = ATTEN_MASK_SHAPE_TYPE_SS;
    } else if (dimNum == ATTEN_MASK_DIM_LENGTH_4) {
        auto dim0 = attenMaskShape->GetStorageShape().GetDim(ATTEN_MASK_SHAPE_DIMS_0);
        auto dim1 = attenMaskShape->GetStorageShape().GetDim(ATTEN_MASK_SHAPE_DIMS_1);
        if ((dim0 == fBaseParams.b) && (dim1 == fBaseParams.n2 * fBaseParams.g)) {
            fBaseParams.attenMaskShapeType = ATTEN_MASK_SHAPE_TYPE_BNSS;
        } else if ((dim0 == fBaseParams.b) && (dim1 == 1)) {
            fBaseParams.attenMaskShapeType = ATTEN_MASK_SHAPE_TYPE_B1SS;
        } else if ((dim0 == 1) && (dim1 == 1)) {
            fBaseParams.attenMaskShapeType = ATTEN_MASK_SHAPE_TYPE_SS;
        } else {
            OPS_LOG_E(context_, "dim value error, dim0 = %ld, dim1 = %ld", dim0, dim1);
            return ge::GRAPH_FAILED;
        }
    } else {
        OPS_LOG_E(context_, "dim num error, dimNum = %lu", dimNum);
        return ge::GRAPH_FAILED;
    }

    // check atten_mask shape when enable atten_mask_compress
    if (fBaseParams.attenMaskCompressMode == 0) {
        bool invalid = fBaseParams.attenMaskOptional != EMPTY_TENSOR &&
                       fBaseParams.layoutType != INPUT_FORMAT_TND &&
                       (fBaseParams.attenMaskS1Size != fBaseParams.s1 ||
                        fBaseParams.attenMaskS2Size != fBaseParams.s2);
        if (invalid) {
            OPS_LOG_E(context_, "atten mask shape [%ld,%ld] is invalid.", fBaseParams.attenMaskS1Size,
                      fBaseParams.attenMaskS2Size);
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    if (fBaseParams.attenMaskCompressMode == PREFIX_COMPRESS_MODE) {
        if (fBaseParams.attenMaskS1Size != PREFIX_COMPRESS_S1_SIZE ||
            fBaseParams.attenMaskS2Size != ATTEN_MASK_COMPRESS_LIMIT) {
            OPS_LOG_E(context_,
                      "atten mask shape for prefix compress mode is invalid, try setting it to [3072, 2048].");
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    if (fBaseParams.attenMaskS1Size != fBaseParams.attenMaskS2Size) {
        OPS_LOG_E(context_, "atten mask shape is not square.");
        return ge::GRAPH_FAILED;
    }

    if (fBaseParams.attenMaskS2Size != ATTEN_MASK_COMPRESS_LIMIT) {
        OPS_LOG_E(context_, "atten mask shape is invalid, try setting it to [2048, 2048].");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::ProcessSparseModeInfo()
{
    auto attrs = context_->GetAttrs();
    fBaseParams.sparseMode = NO_MASK;
    if (attrs->GetAttrNum() > static_cast<size_t>(SPARSE_MODE)) {
        fBaseParams.sparseMode = *(attrs->GetAttrPointer<int>(SPARSE_MODE)); // 7
        if (fBaseParams.sparseMode > BAND_LEFT_UP_CASUAL) {
            OPS_LOG_E(context_, "FAG sparseMode [%u] is invalid", fBaseParams.sparseMode);
            return ge::GRAPH_FAILED;
        }
    }

    if ((fBaseParams.layoutType != INPUT_FORMAT_TND) &&
        (fBaseParams.sparseMode == RIGHT_DOWN_CASUAL_BAND || fBaseParams.sparseMode == BAND_LEFT_UP_CASUAL)) {
        OPS_LOG_E(context_, " layout %u not support sparse_mode %u", fBaseParams.layoutType, fBaseParams.sparseMode);
        return ge::GRAPH_FAILED;
    }

    fBaseParams.attenMaskCompressMode = 0;
    auto attenMaskShape = context_->GetOptionalInputShape(ATTEN_MASK);
    if (attenMaskShape == nullptr || attenMaskShape->GetStorageShape().GetDimNum() == 0) {
        fBaseParams.attenMaskOptional = EMPTY_TENSOR;
        return ge::GRAPH_SUCCESS;
    }

    if (fBaseParams.sparseMode == LEFT_UP_CAUSAL) {
        fBaseParams.attenMaskCompressMode = LEFT_UP_CAUSAL_MODE;
    } else if (fBaseParams.sparseMode == RIGHT_DOWN_CAUSAL) {
        fBaseParams.attenMaskCompressMode = RIGHT_DOWN_CAUSAL_MODE;
    } else if (fBaseParams.sparseMode == BAND) {
        fBaseParams.attenMaskCompressMode = BAND_EQUAL_S_MODE;
    } else if (fBaseParams.sparseMode == PREFIX_COMPRESS) {
        fBaseParams.attenMaskCompressMode = PREFIX_COMPRESS_MODE;
    }

    fBaseParams.attenMaskOptional = NORMAL_TENSOR;
    auto attenMask = context_->GetOptionalInputDesc(ATTEN_MASK);
    if (attenMask != nullptr) {
        auto attenMaskType = attenMask->GetDataType();
        OPS_ERR_IF(attenMaskType != ge::DT_BOOL && attenMaskType != ge::DT_UINT8,
                   OPS_REPORT_VECTOR_INNER_ERR(context_, "invalid attenMask dtype[%s], only support bool or uint8.",
                                               ge::TypeUtils::DataTypeToSerialString(attenMaskType).c_str()),
                   return ge::GRAPH_FAILED);
        fBaseParams.attenMaskDtype = ATTEN_MASK_TYPE_U8_BOOL;
    }

    if (CheckAttenMaskShape() != ge::GRAPH_SUCCESS) {
        PrintShapeInfo();
        return ge::GRAPH_FAILED;
    }

    fBaseParams.bandIdx = FindBandIdx();
    return ge::GRAPH_SUCCESS;
}

void FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::PrintShapeInfo()
{
    OPS_LOG_I(context_,
              "FAG s1s2_bn2gs1s2 with shape b[%ld] n2[%ld] g[%ld] s1[%ld] s2[%ld] d[%ld] preToken[%ld] nextToken[%ld]!",
              fBaseParams.b, fBaseParams.n2, fBaseParams.g, fBaseParams.s1, fBaseParams.s2, fBaseParams.d,
              fBaseParams.s1Token, fBaseParams.s2Token);
}

ge::graphStatus FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::GetBaseShapeInfo() {
    const gert::StorageShape *queryShape = context_->GetInputShape(QUERY); // [B, N2, G, S1, D]
    const gert::StorageShape *keyShape = context_->GetInputShape(KEY);     // [B, N2, 1, S2, D]
    const gert::StorageShape *valueShape = context_->GetInputShape(VALUE);
    const gert::StorageShape *dyShape = context_->GetInputShape(DY);

    int64_t headNum = *context_->GetAttrs()->GetAttrPointer<int>(HEAD_NUM);
    const char *inputLayout = context_->GetAttrs()->GetAttrPointer<char>(INPUT_LAYOUT);

    OPS_ERR_IF(headNum == 0,
               OPS_REPORT_VECTOR_INNER_ERR(context_, "headNum is 0."),
               return ge::GRAPH_FAILED);

    OPS_ERR_IF(queryShape == nullptr,
               OPS_REPORT_VECTOR_INNER_ERR(context_, "queryShape is nullptr."),
               return ge::GRAPH_FAILED);

    uint32_t dimSize = queryShape->GetStorageShape().GetDimNum();
    OPS_ERR_IF(static_cast<size_t>(dimSize) != strlen(inputLayout),
               OPS_REPORT_VECTOR_INNER_ERR(context_, "layout dims is not inputLayout's length."),
               return ge::GRAPH_FAILED);

    if (strcmp(inputLayout, "SBH") == 0) {
        OPS_LOG_D(context_, "inputLayout == SBH queryShape");
        fBaseParams.layoutType = INPUT_FORMAT_S2BN2GD;
        fBaseParams.b = queryShape->GetStorageShape().GetDim(DIM_1);
        fBaseParams.g =
            queryShape->GetStorageShape().GetDim(DIM_2) / keyShape->GetStorageShape().GetDim(DIM_2);
        OPS_ERR_IF(fBaseParams.g == 0,
                   OPS_REPORT_VECTOR_INNER_ERR(context_, "g is 0"),
                   return ge::GRAPH_FAILED);
        fBaseParams.n2 = headNum / fBaseParams.g;
        fBaseParams.s1 = queryShape->GetStorageShape().GetDim(DIM_0);
        fBaseParams.d = queryShape->GetStorageShape().GetDim(DIM_2) / headNum; // H=N*D
        fBaseParams.s2 = keyShape->GetStorageShape().GetDim(DIM_0);
    } else if (strcmp(inputLayout, "BSH") == 0) {
        OPS_LOG_D(context_, "inputLayout == BSH queryShape");
        fBaseParams.layoutType = INPUT_FORMAT_BS2N2GD;
        fBaseParams.b = queryShape->GetStorageShape().GetDim(DIM_0);
        fBaseParams.g =
            queryShape->GetStorageShape().GetDim(DIM_2) / keyShape->GetStorageShape().GetDim(DIM_2);
        OPS_ERR_IF(fBaseParams.g == 0,
                   OPS_REPORT_VECTOR_INNER_ERR(context_, "g is 0"),
                   return ge::GRAPH_FAILED);
        fBaseParams.n2 = headNum / fBaseParams.g;
        fBaseParams.s1 = queryShape->GetStorageShape().GetDim(DIM_1);
        fBaseParams.d = queryShape->GetStorageShape().GetDim(DIM_2) / headNum; // H=N*D
        fBaseParams.s2 = keyShape->GetStorageShape().GetDim(DIM_1);
    } else if (strcmp(inputLayout, "BNSD") == 0) {
        OPS_LOG_D(context_, "inputLayout == BNSD queryShape");
        fBaseParams.layoutType = INPUT_FORMAT_BN2GS2D;
        fBaseParams.b = queryShape->GetStorageShape().GetDim(DIM_0);
        fBaseParams.n2 = keyShape->GetStorageShape().GetDim(DIM_1);
        fBaseParams.g =
            queryShape->GetStorageShape().GetDim(DIM_1) / keyShape->GetStorageShape().GetDim(DIM_1);
        OPS_ERR_IF(fBaseParams.g == 0,
                   OPS_REPORT_VECTOR_INNER_ERR(context_, "g is 0"),
                   return ge::GRAPH_FAILED);
        fBaseParams.s1 = queryShape->GetStorageShape().GetDim(DIM_2);
        fBaseParams.d = queryShape->GetStorageShape().GetDim(DIM_3);
        fBaseParams.s2 = keyShape->GetStorageShape().GetDim(DIM_2);
        OPS_LOG_D("inputLayout == BNSD queryShape", "%ld, %ld, %ld, %ld,",
                  queryShape->GetStorageShape().GetDim(DIM_0), queryShape->GetStorageShape().GetDim(DIM_1),
                  queryShape->GetStorageShape().GetDim(DIM_2), queryShape->GetStorageShape().GetDim(DIM_3));
    } else if (strcmp(inputLayout, "TND") == 0) {
        OPS_LOG_D(context_, "inputLayout == TND");
        fBaseParams.layoutType = INPUT_FORMAT_TND;

        auto actualSeqQlenTensor = context_->GetOptionalInputTensor(ACTUAL_SEQ_Q_LEN);
        auto actualSeqKvlenTensor = context_->GetOptionalInputTensor(ACTUAL_SEQ_KV_LEN);
        if (actualSeqQlenTensor == nullptr || actualSeqKvlenTensor == nullptr) {
            OPS_LOG_E("inputLayout = TND", "actualSeqQlenTensor or actualSeqKvlenTensor is nullptr");
            return ge::GRAPH_FAILED;
        }
        const size_t seqQShapeSize = actualSeqQlenTensor->GetShapeSize();
        const size_t kvSeqShapeSize = actualSeqKvlenTensor->GetShapeSize();
        if (seqQShapeSize != kvSeqShapeSize) {
            OPS_LOG_E("inputLayout = TND", "actualSeqQlenTensor shapeSize is not equal actualSeqKvlenTensor");
            return ge::GRAPH_FAILED;
        }

        const int64_t *qValue = actualSeqQlenTensor->GetData<int64_t>();
        const int64_t *kvValue = actualSeqKvlenTensor->GetData<int64_t>();
        OPS_ERR_IF(
            (qValue == nullptr || kvValue == nullptr),
            OPS_REPORT_VECTOR_INNER_ERR("FlashAttentionScoreGradTilingS1s2Gs1Bn2s2", "qValue or kvValue is nullptr."),
            return ge::GRAPH_FAILED);
        for (size_t i = 0; i < seqQShapeSize; i++) {
            if (i == 0) {
                fBaseParams.actualSeqQlen.push_back(qValue[i]);
                fBaseParams.actualSeqKvlen.push_back(kvValue[i]);
            } else {
                fBaseParams.actualSeqQlen.push_back(qValue[i] - qValue[i - 1]);
                fBaseParams.actualSeqKvlen.push_back(kvValue[i] - kvValue[i - 1]);
            }
            fBaseParams.sumS1S2Product += fBaseParams.actualSeqQlen[i] * fBaseParams.actualSeqKvlen[i];
            if (fBaseParams.actualSeqQlen[i] == 0) {
                fBaseParams.needClearDkDv = true;
            }
        }
        fBaseParams.b = seqQShapeSize;
        fBaseParams.t1 = qValue[seqQShapeSize - 1];
        fBaseParams.t2 = kvValue[seqQShapeSize - 1];
        fBaseParams.s1 = *std::max_element(fBaseParams.actualSeqQlen.begin(), fBaseParams.actualSeqQlen.end());
        fBaseParams.s2 = *std::max_element(fBaseParams.actualSeqKvlen.begin(), fBaseParams.actualSeqKvlen.end());
        fBaseParams.n2 = keyShape->GetStorageShape().GetDim(DIM_1);
        fBaseParams.g =
            queryShape->GetStorageShape().GetDim(DIM_1) / keyShape->GetStorageShape().GetDim(DIM_1);
        fBaseParams.d = queryShape->GetStorageShape().GetDim(DIM_2);
    } else if (strcmp(inputLayout, "BSND") == 0) {
        OPS_LOG_D(context_, "inputLayout == BSND queryShape");
        fBaseParams.layoutType = INPUT_FORMAT_BS2N2GD;
        fBaseParams.b = queryShape->GetStorageShape().GetDim(DIM_0);
        fBaseParams.n2 = keyShape->GetStorageShape().GetDim(DIM_2);
        fBaseParams.g =
            queryShape->GetStorageShape().GetDim(DIM_2) / keyShape->GetStorageShape().GetDim(DIM_2);
        fBaseParams.s1 = queryShape->GetStorageShape().GetDim(DIM_1);
        fBaseParams.d = queryShape->GetStorageShape().GetDim(DIM_3);
        fBaseParams.s2 = keyShape->GetStorageShape().GetDim(DIM_1);
    } else {
        OPS_LOG_E(context_, "FAG inputLayout is invalid");
        return ge::GRAPH_FAILED;
    }

    auto ret = IsSameShape(queryShape, dyShape);
    OPS_ERR_IF(!ret,
                OPS_REPORT_VECTOR_INNER_ERR(context_, "FAG different shape queryShape and dyShape"),
                return ge::GRAPH_FAILED);
    ret = IsSameShape(keyShape, valueShape);
    OPS_ERR_IF(!ret,
                OPS_REPORT_VECTOR_INNER_ERR(context_, "FAG different shape keyShape and valueShape"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::ProcessDropInfo(const char *inputLayout) {
    auto dropMask = context_->GetOptionalInputDesc(DROP_MASK);
    OPS_ERR_IF(dropMask == nullptr,
                OPS_REPORT_VECTOR_INNER_ERR(context_,
                "FAG keepProb [%f], dropMask can not be nullptr", fBaseParams.keepProb),
                return ge::GRAPH_FAILED);

    auto dropMaskType = dropMask->GetDataType();
    OPS_ERR_IF(dropMaskType != ge::DT_UINT8,
                OPS_REPORT_VECTOR_INNER_ERR(context_, "FAG invalid dropMask dtype[%s], only support uint8.",
                ge::TypeUtils::DataTypeToSerialString(dropMaskType).c_str()),
                return ge::GRAPH_FAILED);

    auto dropMaskShape = context_->GetOptionalInputShape(DROP_MASK);
    OPS_ERR_IF(dropMaskShape == nullptr,
                OPS_REPORT_VECTOR_INNER_ERR(context_,
                "FAG keepProb [%f], dropMaskShape can not be nullptr", fBaseParams.keepProb),
                return ge::GRAPH_FAILED);

    int64_t dropMaskDim = dropMaskShape->GetStorageShape().GetDimNum();
    int64_t dropMaskShapeSize = 1;
    for (int64_t i = 0; i < dropMaskDim; ++i) {
        int64_t dimValue = dropMaskShape->GetStorageShape().GetDim(i);
        dropMaskShapeSize *= dimValue;
    }

    auto shapeSize = AlignUp(fBaseParams.dropMaskSize, static_cast<int64_t>(BIT_NUMS)) / BIT_NUMS;
    if (dropMaskShapeSize < shapeSize) {
        OPS_LOG_E(context_, "FAG Input dropMask shapeSize is invalid, it should not be less than %ld, but got %ld",
                  shapeSize, dropMaskShapeSize);
        return ge::GRAPH_FAILED;
    }

    if (strcmp(inputLayout, "TND") == 0) {
        for (int64_t i = 0; i < fBaseParams.b; i++) {
            if (fBaseParams.actualSeqKvlen[i] % BIT_NUMS != 0) {
                fBaseParams.dropoutIsDivisibleBy8 = 0;
                break;
            }
        }
    } else {
        if (fBaseParams.s2 % BIT_NUMS != 0) {
            fBaseParams.dropoutIsDivisibleBy8 = 0;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::GetShapeAttrsInfo()
{
    OPS_ERR_IF(context_->GetAttrs() == nullptr,
               OPS_REPORT_VECTOR_INNER_ERR(context_, "GetAttrs is nullptr."),
               return ge::GRAPH_FAILED);

    auto ret = GetBaseShapeInfo();
    if (ret != ge::GRAPH_SUCCESS) {
        PrintShapeInfo();
        return ret;
    }

    const char *inputLayout = context_->GetAttrs()->GetAttrPointer<char>(INPUT_LAYOUT);

    fBaseParams.n1 = fBaseParams.n2 * fBaseParams.g;
    fBaseParams.s1Align = (fBaseParams.s1 + INPUT_ALIGN - 1) / INPUT_ALIGN * INPUT_ALIGN;
    fBaseParams.s2Align = (fBaseParams.s2 + INPUT_ALIGN - 1) / INPUT_ALIGN * INPUT_ALIGN;

    if (strcmp(inputLayout, "TND") == 0) {
        fBaseParams.qSize = fBaseParams.t1 * fBaseParams.n2 * fBaseParams.g * fBaseParams.d;
        fBaseParams.kvSize = fBaseParams.t2 * fBaseParams.n2 * 1 * fBaseParams.d;
        fBaseParams.dropMaskSize = fBaseParams.n2 * fBaseParams.g * fBaseParams.sumS1S2Product;
    } else {
        fBaseParams.qSize = fBaseParams.b * fBaseParams.n2 * fBaseParams.g * fBaseParams.s1 * fBaseParams.d;
        fBaseParams.kvSize = fBaseParams.b * fBaseParams.n2 * 1 * fBaseParams.s2 * fBaseParams.d;
        fBaseParams.dropMaskSize = fBaseParams.b * fBaseParams.n2 * fBaseParams.g * fBaseParams.s2 * fBaseParams.s1;
    }

    // mBaseParams is used for matmal tiling module
    auto queryType = context_->GetInputDesc(0)->GetDataType();
    fBaseParams.queryType = queryType;
    fBaseParams.isBf16 = queryType == ge::DT_BF16 ? true : false;
    if (queryType == ge::DT_FLOAT) {
        fBaseParams.dataTypeSize = FP32_BYTES; // init date type fp32 is 4
        fBaseParams.dataBlockNum = FP32_BLOCK_NUMS;
        fBaseParams.calTypeSize = FP32_BYTES; // init cal type fp32 is 4
        fBaseParams.calBlockNum = FP32_BLOCK_NUMS;
    } else {
        fBaseParams.dataTypeSize = FP16_BYTES; // init date type fp32 is 4
        fBaseParams.dataBlockNum = FP16_BLOCK_NUMS;
        fBaseParams.calTypeSize = FP32_BYTES; // init cal type fp32 is 4
        fBaseParams.calBlockNum = FP32_BLOCK_NUMS;
    }

    // 暂不支持NZ out
    fBaseParams.mm1IsNZOut = false;
    fBaseParams.mm2IsNZOut = false;

    fBaseParams.dataBlockNum = BYTE_BLOCK / fBaseParams.dataTypeSize;
    fBaseParams.calBlockNum = BYTE_BLOCK / fBaseParams.calTypeSize;

    // nz out
    int64_t qSizeAlign = fBaseParams.qSize;
    int64_t kvSizeAlign = fBaseParams.kvSize;
    if (fBaseParams.mm2IsNZOut) {
        qSizeAlign = fBaseParams.qSize / fBaseParams.d * ((fBaseParams.d + C0_SIZE - 1) / C0_SIZE * C0_SIZE);
        kvSizeAlign = fBaseParams.kvSize / fBaseParams.d * ((fBaseParams.d + C0_SIZE - 1) / C0_SIZE * C0_SIZE);
    }
    fBaseParams.qSizeAlign = qSizeAlign;
    fBaseParams.kvSizeAlign = kvSizeAlign;

    fBaseParams.scaleValue = *(context_->GetAttrs()->GetAttrPointer<float>(0));
    fBaseParams.keepProb = *(context_->GetAttrs()->GetAttrPointer<float>(1));

    fBaseParams.dropoutIsDivisibleBy8 = 1;

    if (fBaseParams.keepProb < 1) {
        ret = ProcessDropInfo(inputLayout);
        if (ret != ge::GRAPH_SUCCESS) {
            PrintShapeInfo();
            return ret;
        }
    }

    // token_info
    fBaseParams.s1Token = *(context_->GetAttrs()->GetAttrPointer<int64_t>(PRE_TOKENS));
    fBaseParams.s2Token = *(context_->GetAttrs()->GetAttrPointer<int64_t>(NEXT_TOKENS));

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

    ret = ProcessPseInfo(inputLayout);
    if (ret != ge::GRAPH_SUCCESS) {
        PrintShapeInfo();
        return ret;
    }

    ret = CheckDtypeValid(context_);
    OPS_ERR_IF(ret != ge::GRAPH_SUCCESS,
               OPS_REPORT_VECTOR_INNER_ERR(context_, "dtype is invalid."),
               return ge::GRAPH_FAILED);

    fBaseParams.isSparse = SetSparseParams();
    fBaseParams.needClearDkDv = fBaseParams.isSparse || fBaseParams.needClearDkDv; // sparse or tnd_q include 0
    OPS_LOG_D(context_, "FAG S1s2Gs1Bn2s2 sparse mode = %u, sparse %s.", fBaseParams.sparseMode,
              fBaseParams.isSparse ? "enable" : "disable");

    return fBaseParams.layoutType == INPUT_FORMAT_TND ?
               CheckTndShapeValid(context_, fBaseParams.t1, fBaseParams.n1, fBaseParams.d) :
               CheckShapeValid(context_, fBaseParams.b, fBaseParams.n1, fBaseParams.s1, fBaseParams.d);
}

ge::graphStatus FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::DoOpTiling()
{
    // 获取分组数
    fBaseParams.vg1Nums = CUBE_CORE_GROUP[fBaseParams.coreNum].first;
    fBaseParams.vg2Nums = CUBE_CORE_GROUP[fBaseParams.coreNum].second;
    OPS_LOG_D("Cube Core Group", "FAG S1s2Gs1Bn2s2 vg1Nums:, %d, vg2Nums:%d.", fBaseParams.vg1Nums, fBaseParams.vg2Nums);

    if (DoSplit() == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    DoSparse();
    DoPreTiling();
    SetQKVStartIdx();
    DoClearDkDvTiling();
    DoPreSfmgTiling();

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::DoSplit()
{
    // init s1CvSinner s2CvSinner
    uint32_t tmps1CvInner = 0;
    uint32_t tmps2CvInner = 0;
    if (fBaseParams.d <= MAX_D_64) {
        tmps1CvInner = CV_INNER_PAIR[MAX_D_64].first;
        tmps2CvInner = CV_INNER_PAIR[MAX_D_64].second;
    } else if (fBaseParams.d > MAX_D_64 && fBaseParams.d <= MAX_D_128) {
        tmps1CvInner = CV_INNER_PAIR[MAX_D_128].first;
        tmps2CvInner = CV_INNER_PAIR[MAX_D_128].second;
    } else if (fBaseParams.d > MAX_D_128 && fBaseParams.d <= MAX_D_256) {
        tmps1CvInner = CV_INNER_PAIR[MAX_D_256].first;
        tmps2CvInner = CV_INNER_PAIR[MAX_D_256].second;
    } else {
        tmps1CvInner = CV_INNER_PAIR[MAX_D_512].first;
        tmps2CvInner = CV_INNER_PAIR[MAX_D_512].second;
    }
    fBaseParams.s1CvInner = std::min(tmps1CvInner, static_cast<uint32_t>(fBaseParams.s1Align));
    fBaseParams.s2CvInner = std::min(tmps2CvInner, static_cast<uint32_t>(fBaseParams.s2Align));

    // adjust s1CvInner large when s2Align is less than basicblock s2CvInner
    if (fBaseParams.s2CvInner < tmps2CvInner) {
        fBaseParams.s1CvInner = std::min(CUBE_BASIC_BLOCK_SIZE / fBaseParams.s2CvInner / 128 * 128,
                                         static_cast<uint32_t>(fBaseParams.s1Align));
    }

    FuzzyForBestSplit();

    OPS_ERR_IF((fBaseParams.s1CvInner == 0 || fBaseParams.s2CvInner == 0),
               OPS_REPORT_VECTOR_INNER_ERR("FlashAttentionScoreGradTilingS1s2Gs1Bn2s2", "s1CvInner or s2CvInner is 0."),
               return ge::GRAPH_FAILED);
    int64_t s1Outer = (fBaseParams.s1 + fBaseParams.s1CvInner - 1) / fBaseParams.s1CvInner;
    fBaseParams.s1Outer = s1Outer;
    uint32_t s1TailTmp = fBaseParams.s1 % fBaseParams.s1Inner;
    fBaseParams.s1Tail = s1TailTmp == 0 ? fBaseParams.s1Inner : s1TailTmp;
    uint32_t s1CvTailTmp = fBaseParams.s1 % fBaseParams.s1CvInner;
    fBaseParams.s1CvTail = s1CvTailTmp == 0 ? fBaseParams.s1CvInner : s1CvTailTmp;

    int64_t s2Outer = (fBaseParams.s2 + fBaseParams.s2CvInner - 1) / fBaseParams.s2CvInner;
    fBaseParams.s2Outer = s2Outer;
    uint32_t s2TailTmp = fBaseParams.s2 % fBaseParams.s2Inner;
    fBaseParams.s2Tail = s2TailTmp == 0 ? fBaseParams.s2Inner : s2TailTmp;
    uint32_t s2CvTailTmp = fBaseParams.s2 % fBaseParams.s2CvInner;
    fBaseParams.s2CvTail = s2CvTailTmp == 0 ? fBaseParams.s2CvInner : s2CvTailTmp;

    OPS_ERR_IF(
        (fBaseParams.s2Outer == 0 || fBaseParams.s1Outer == 0),
        OPS_REPORT_VECTOR_INNER_ERR("FlashAttentionScoreGradTilingS1s2Gs1Bn2s2", "s2Outer or s1Outer is 0."),
        return ge::GRAPH_FAILED);

    uint32_t sfmgdInner = fBaseParams.dInner;
    OPS_ERR_IF(sfmgdInner == 0,
               OPS_REPORT_VECTOR_INNER_ERR("FlashAttentionScoreGradTilingS1s2Gs1Bn2s2", "sfmgdInner is 0."),
               return ge::GRAPH_FAILED);
    uint32_t sfmgdOuter = (fBaseParams.d + sfmgdInner - 1) / sfmgdInner;
    uint32_t sfmgdTailTmp = fBaseParams.d % sfmgdInner;
    uint32_t sfmgdTail = sfmgdTailTmp == 0 ? sfmgdInner : sfmgdTailTmp;
    fBaseParams.sfmgdOuter = sfmgdOuter;
    fBaseParams.sfmgdInner = sfmgdInner;
    fBaseParams.sfmgdTail = sfmgdTail;

    OPS_LOG_D("DoSplit", "FAG S1s2Gs1Bn2s2 split info: s1Inner = %d, s2Inner = %d,"
                         "dInner = %d, s1CVInner = %d, s2CVInner = %d.",
              fBaseParams.s1Inner, fBaseParams.s2Inner, fBaseParams.sfmgdInner,
              fBaseParams.s1CvInner, fBaseParams.s2CvInner);
    return ge::GRAPH_SUCCESS;
}

void FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::CalcSparseVg2Info(
    const int64_t actualVg2GroupNum, int64_t validBlocksInVg2[VG2_GROUP_NUM])
{
    // calc max loop times in all vg2
    int64_t maxBlocksInVg2 = 0;
    for (int64_t idx = 1; idx < actualVg2GroupNum + 1; ++idx) {  // VG2_GROUP_NUM > actualVg2GroupNum不会越界
        maxBlocksInVg2 = std::max(validBlocksInVg2[idx] - validBlocksInVg2[idx - 1], maxBlocksInVg2);
    }
    uint32_t vecCoreNumsInVg2 = fBaseParams.coreNum / fBaseParams.vg2Nums;
    fBaseParams.maxLoopInVg2 = (maxBlocksInVg2 + vecCoreNumsInVg2 - 1) / vecCoreNumsInVg2;
    OPS_LOG_D("CalcSparseVg2Info", "FAG S1s2Gs1Bn2s2 max loop num in vg2: maxLoopInVg2 = %ld.",
              fBaseParams.maxLoopInVg2);
}

void FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::FillBlockInfo(
    std::vector<std::vector<std::vector<int64_t>>> &calculatedBlockInfo,
    std::vector<std::vector<int64_t>> &totalBlockInfo)
{
    OPS_LOG_D("FillBlockInfo", " Starting load balancing calculation in TND scenario");
    OPS_LOG_D("FillBlockInfo", "SparseMode %u, find band index %ld", fBaseParams.sparseMode, fBaseParams.bandIdx);

    for (int64_t i = 0; i < fBaseParams.b; i++) {
        int64_t actualS1Len = fBaseParams.actualSeqQlen[i];
        int64_t actualS2Len = fBaseParams.actualSeqKvlen[i];

        auto actualS1Outer = (actualS1Len + fBaseParams.s1CvInner - 1) / fBaseParams.s1CvInner;
        auto actualS2Outer = (actualS2Len + fBaseParams.s2CvInner - 1) / fBaseParams.s2CvInner;
        totalBlockInfo[i][TOTAL_SUM_GS1S2] = fBaseParams.g * actualS1Outer * actualS2Outer;

        // 对unpad场景的token值做二次校正
        // sparse_mode =4 (band)时 或者sparse_mode ==3 (RIGHT_DOWN_CAUSAL) 时，token以右下角为基准，需要校正
        int64_t actualCalcS1Token = fBaseParams.s1Token;
        int64_t actualCalcS2Token = fBaseParams.s2Token;
        if ((fBaseParams.sparseMode == RIGHT_DOWN_CASUAL_BAND && i != fBaseParams.bandIdx) ||
            (fBaseParams.sparseMode == BAND_LEFT_UP_CASUAL && i != fBaseParams.bandIdx)) {
            actualCalcS1Token = INT32_MAX;
            actualCalcS2Token = 0;
        }
        if (fBaseParams.sparseMode == RIGHT_DOWN_CAUSAL || fBaseParams.sparseMode == BAND ||
            fBaseParams.sparseMode == RIGHT_DOWN_CASUAL_BAND || fBaseParams.sparseMode == PREFIX_COMPRESS ||
            (fBaseParams.sparseMode == BAND_LEFT_UP_CASUAL && i == fBaseParams.bandIdx)) {
            actualCalcS1Token = actualCalcS1Token + actualS1Len - actualS2Len;
            actualCalcS2Token = actualCalcS2Token - actualS1Len + actualS2Len;
        }

        OPS_LOG_D("FillBlockInfo",
                  " b idx = %ld: actualS1Len = %ld, actualS2Len = %ld, actualCalcS1Token = %ld, actualCalcS2Token = %ld",
                  i, actualS1Len, actualS2Len, actualCalcS1Token, actualCalcS2Token);

        // unpad 场景下s2Outer是按照最大的s2计算得到的
        for (int64_t j = 0; j < fBaseParams.s2Outer; j++) {
            if (fBaseParams.s2CvInner * j >= actualS2Len) {
                calculatedBlockInfo[i][j][BEGIN_IDX] = 0;
                calculatedBlockInfo[i][j][END_IDX] = 0;
            } else {
                calculatedBlockInfo[i][j][BEGIN_IDX] =
                    int64_t(
                        std::min(std::max(fBaseParams.s2CvInner * j - actualCalcS2Token, 0L), int64_t(actualS1Len))) /
                    fBaseParams.s1CvInner;
                int64_t cvBlockTail = fBaseParams.s2CvInner * (j + 1) > actualS2Len ?
                                          actualS2Len - fBaseParams.s2CvInner * j :
                                          fBaseParams.s2CvInner;
                calculatedBlockInfo[i][j][END_IDX] =
                    int64_t(std::min(int64_t(actualS1Len),
                                     std::max(fBaseParams.s2CvInner * j + cvBlockTail + actualCalcS1Token, 0L)) +
                                     fBaseParams.s1CvInner - 1) / fBaseParams.s1CvInner;
            }
            if (fBaseParams.sparseMode == PREFIX_COMPRESS) {
                calculatedBlockInfo[i][j][BEGIN_IDX] = fBaseParams.s2CvInner * j < fBaseParams.prefixN[i] ?
                                                       0 : calculatedBlockInfo[i][j][BEGIN_IDX];
            }

            int64_t tmpLength = calculatedBlockInfo[i][j][END_IDX] > calculatedBlockInfo[i][j][BEGIN_IDX] ?
                                    calculatedBlockInfo[i][j][END_IDX] - calculatedBlockInfo[i][j][BEGIN_IDX] :
                                    0;
            if (j == 0) {
                calculatedBlockInfo[i][j][SUM_GS1S2] = tmpLength * fBaseParams.g;
            } else {
                calculatedBlockInfo[i][j][SUM_GS1S2] = calculatedBlockInfo[i][j - 1][SUM_GS1S2] + tmpLength * fBaseParams.g;
            }

            calculatedBlockInfo[i][j][SUM_ALL] = 0; // 初始化清零

            OPS_LOG_D("FillBlockInfo", " s2Outer idx = %ld: Begin = %ld, End = %ld, SUM_GS1S2 = %ld", j,
                      calculatedBlockInfo[i][j][BEGIN_IDX], calculatedBlockInfo[i][j][END_IDX],
                      calculatedBlockInfo[i][j][SUM_GS1S2]);
        }

        if (i == 0) {
            calculatedBlockInfo[0][0][SUM_ALL] =
                fBaseParams.n2 * calculatedBlockInfo[0][fBaseParams.s2Outer - 1][SUM_GS1S2];
            totalBlockInfo[0][TOTAL_SUM_ALL] = fBaseParams.n2 * totalBlockInfo[0][TOTAL_SUM_GS1S2];
        } else {
            calculatedBlockInfo[i][0][SUM_ALL] =
                fBaseParams.n2 * calculatedBlockInfo[i][fBaseParams.s2Outer - 1][SUM_GS1S2] +
                calculatedBlockInfo[i - 1][0][SUM_ALL];
            totalBlockInfo[i][TOTAL_SUM_ALL] = fBaseParams.n2 * totalBlockInfo[i][TOTAL_SUM_GS1S2] +
                totalBlockInfo[i - 1][TOTAL_SUM_ALL];
        }
        OPS_LOG_D("FillBlockInfo", "Up to b idx = %ld , a total of %ld blocks that need to be calculated", i,
                  calculatedBlockInfo[i][0][SUM_ALL]);
    }
}

ge::graphStatus FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::GetSparseUnpadBlockInfo()
{
    std::vector<std::vector<std::vector<int64_t>>> calculatedBlockInfo(
        fBaseParams.b,
        std::vector<std::vector<int64_t>>(fBaseParams.s2Outer, std::vector<int64_t>(CALCULATED_BLOCK_DIMENSION)));
    std::vector<std::vector<int64_t>> totalBlockInfo(fBaseParams.b, std::vector<int64_t>(TOTAL_BLOCK_DIMENSION));
    FillBlockInfo(calculatedBlockInfo, totalBlockInfo);

    // block split
    int64_t fusedOuter = calculatedBlockInfo[fBaseParams.b - 1][0][SUM_ALL];
    int64_t blockFactor = (fusedOuter + fBaseParams.vg2Nums - 1) / fBaseParams.vg2Nums;
    int64_t blockOuter = (fusedOuter + blockFactor - 1) / blockFactor;
    OPS_ERR_IF(blockOuter >= VG2_GROUP_NUM,
               OPS_REPORT_VECTOR_INNER_ERR("FlashAttentionScoreGradTilingS1s2Gs1Bn2s2",
                                           "GetSparseUnpadBlockInfo, actual vg2Nums is larger than VG2_GROUP_NUM"),
               return ge::GRAPH_PARAM_INVALID);
    int64_t bIdx = 0;
    int64_t bTail = 0;
    int64_t n2Idx = 0;
    int64_t n2Tail = 0;
    int64_t s2oIdx = 0;
    int64_t s1OuterTmp = 0;

    int64_t validBlocksInVg2[VG2_GROUP_NUM];
    int64_t blockStarts[VG2_GROUP_NUM];
    validBlocksInVg2[0] = 0;
    blockStarts[0] = 0;

    OPS_LOG_D("GetSparseUnpadBlockInfo", "Load balancing calculation results in TND scenario:");
    for (int64_t c = 1; c < blockOuter; c++) {
        int64_t currentIdx = std::min(blockFactor * c, fusedOuter);
        for (int64_t b = 0; b < fBaseParams.b; b++) {
            if (calculatedBlockInfo[b][0][SUM_ALL] >= currentIdx) {
                bIdx = b;
                auto gs1os2o = calculatedBlockInfo[b][fBaseParams.s2Outer - 1][SUM_GS1S2];
                bTail = (b == 0) ? currentIdx : currentIdx - calculatedBlockInfo[b - 1][0][SUM_ALL];
                n2Idx = bTail / gs1os2o;
                n2Tail = bTail % gs1os2o;

                if (n2Tail == 0) {
                    // 分组必然均衡
                    s2oIdx = 0;
                    validBlocksInVg2[c] = currentIdx;
                } else {
                    uint32_t nextSize = 0;
                    for (int64_t i = 0; i < fBaseParams.s2Outer; i++) {
                        nextSize = calculatedBlockInfo[b][i][SUM_GS1S2];
                        if (nextSize >= n2Tail) {
                            s2oIdx = i + 1;
                            break;
                        }
                    }
                    int64_t preBSumAll = bIdx == 0 ? 0 : calculatedBlockInfo[b - 1][0][SUM_ALL];
                    validBlocksInVg2[c] = preBSumAll + n2Idx * gs1os2o + nextSize;
                }

                s1OuterTmp = (fBaseParams.actualSeqQlen[b] + fBaseParams.s1CvInner - 1) / fBaseParams.s1CvInner;
                break;
            }
        }
        if (bIdx == 0) {
            blockStarts[c] = n2Idx * totalBlockInfo[bIdx][TOTAL_SUM_GS1S2] + s2oIdx * fBaseParams.g * s1OuterTmp;
        } else {
            blockStarts[c] = totalBlockInfo[bIdx - 1][TOTAL_SUM_ALL] +
                             n2Idx * totalBlockInfo[bIdx][TOTAL_SUM_GS1S2] + s2oIdx * fBaseParams.g * s1OuterTmp;
        }
    }

    for (int64_t idx = blockOuter; idx < VG2_GROUP_NUM; ++idx) {
        if (idx <= fBaseParams.vg2Nums) {
            // 没使用的分组、blockStarts最后一个有效位均设置为totalSize
            blockStarts[idx] = totalBlockInfo[fBaseParams.b - 1][TOTAL_SUM_ALL];
            validBlocksInVg2[idx] = fusedOuter;
        } else {
            blockStarts[idx] = 0;
            validBlocksInVg2[idx] = 0;
        }
    }
    std::copy(std::begin(blockStarts), std::end(blockStarts), std::begin(fBaseParams.blockStarts));

    CalcSparseVg2Info(blockOuter, validBlocksInVg2);
    OPS_LOG_D("GetSparseUnpadBlockInfo", "maxLoopInVg2 = %ld."
              "total valid blockNums = %ld, every vg2's blockNums = %ld, actual vg2Nums = %ld.",
              fBaseParams.maxLoopInVg2, fusedOuter, blockFactor, blockOuter);

    return ge::GRAPH_SUCCESS;
}

void FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::GetParseGS1S2OuterInfo(int64_t (*parseInfo)[ARRAY_LENGTH])
{
    for (int64_t i = 0; i < fBaseParams.s2Outer; i++) {
        parseInfo[i][BEGIN_IDX] =
            static_cast<int64_t>(std::min(std::max(0L, static_cast<int64_t>(fBaseParams.s2CvInner * i) - fBaseParams.s2Token),
                                          static_cast<int64_t>(fBaseParams.s1)))
            / fBaseParams.s1CvInner;
        int64_t cvBlockTail = i == fBaseParams.s2Outer - 1 ? fBaseParams.s2CvTail : fBaseParams.s2CvInner;
        parseInfo[i][END_IDX] =
            static_cast<int64_t>(std::min(std::max(0L, static_cast<int64_t>(fBaseParams.s2CvInner * i + cvBlockTail) + fBaseParams.s1Token),
                                          static_cast<int64_t>(fBaseParams.s1)) +
                                 fBaseParams.s1CvInner - 1) / fBaseParams.s1CvInner;
        int64_t tmpSize =
            (parseInfo[i][END_IDX] > parseInfo[i][BEGIN_IDX]) ? parseInfo[i][END_IDX] - parseInfo[i][BEGIN_IDX] : 0;

        if (i == 0) {
            parseInfo[i][LENGTH_IDX] = tmpSize * fBaseParams.g;
        } else {
            parseInfo[i][LENGTH_IDX] = parseInfo[i - 1][LENGTH_IDX] + tmpSize * fBaseParams.g;
        }
        OPS_LOG_D("Sparse", " idx = %ld: Begin = %ld, End = %ld, Length = %ld, total_Length = %ld", i, parseInfo[i][0],
                  parseInfo[i][1], tmpSize, parseInfo[i][LENGTH_IDX]);
    }
}

ge::graphStatus FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::GetSparseBlockInfo()
{
    // [s2OuterIdx][begin, end, length]
    int64_t(*parseInfo)[ARRAY_LENGTH] = new int64_t[fBaseParams.s2Outer][ARRAY_LENGTH];
    if (parseInfo == nullptr) {
        OPS_LOG_I(context_,  "parseInfo is nullptr.");
        delete[] parseInfo;
        return ge::GRAPH_PARAM_INVALID;
    }
    GetParseGS1S2OuterInfo(parseInfo);
    int64_t gs1s2oCount = parseInfo[fBaseParams.s2Outer - 1][LENGTH_IDX];

    // block split
    int64_t fusedOuter = static_cast<int64_t>(fBaseParams.b) * fBaseParams.n2 * gs1s2oCount;
    int64_t blockFactor = (fusedOuter + fBaseParams.vg2Nums - 1) / fBaseParams.vg2Nums;
    int64_t blockOuter = (fusedOuter + blockFactor - 1) / blockFactor;
    if (blockOuter >= VG2_GROUP_NUM) {
        OPS_LOG_I(context_,  "GetSparseBlockInfo, actual vg2Nums is larger than VG2_GROUP_NUM.");
        delete[] parseInfo;
        return ge::GRAPH_PARAM_INVALID;
    }

    int64_t bIdx = 0;
    int64_t bTail = 0;
    int64_t n2Idx = 0;
    int64_t n2Tail = 0;
    int64_t s2oIdx = 0;

    int64_t n2gs1s2o = fBaseParams.n2 * gs1s2oCount;

    int64_t validBlocksInVg2[VG2_GROUP_NUM];
    int64_t blockStarts[VG2_GROUP_NUM];
    validBlocksInVg2[0] = 0;
    blockStarts[0] = 0;

    for (int64_t c = 1; c < blockOuter; c++) {
        int64_t currentIdx = std::min(blockFactor * c, fusedOuter);
        bIdx = currentIdx / n2gs1s2o;
        bTail = currentIdx % n2gs1s2o;
        n2Idx = bTail / gs1s2oCount;
        n2Tail = bTail % gs1s2oCount;

        if (n2Tail == 0) {
            // vg2分组必然均衡
            s2oIdx = 0;
            validBlocksInVg2[c] = currentIdx;
        } else {
            uint32_t preSize = 0;
            uint32_t nextSize = 0;
            for (int64_t i = 0; i < fBaseParams.s2Outer; i++) {
                if (n2Tail >= preSize) {
                    nextSize = parseInfo[i][LENGTH_IDX];
                    if (n2Tail <= nextSize) {
                        s2oIdx = i + 1; // +1是因为当前s2_o是划分到该blockStarts中的，blockStarts是当前分组所有基本块的个数
                        break;
                    }
                    preSize = parseInfo[i][LENGTH_IDX];
                }
            }
            validBlocksInVg2[c] = (bIdx * fBaseParams.n2 + n2Idx) * gs1s2oCount + nextSize;
        }

        // 将s2_o列中的基本块全部分到当前分组，每一个vg2分组保证该分组及之前所有分组总和均衡，即每一次均视作该分组为第一分组。
        blockStarts[c] =
            ((bIdx * fBaseParams.n2 + n2Idx) * fBaseParams.s2Outer + s2oIdx) * fBaseParams.g * fBaseParams.s1Outer;
    }

    for (int64_t idx = blockOuter; idx < VG2_GROUP_NUM; ++idx) {
        if (idx <= fBaseParams.vg2Nums) {
            // 没使用的分组、blockStarts最后一个有效位均设置为totalSize
            blockStarts[idx] = fBaseParams.b * fBaseParams.n2 * fBaseParams.s2Outer * fBaseParams.g * fBaseParams.s1Outer;
            validBlocksInVg2[idx] = fusedOuter;
        } else {
            blockStarts[idx] = 0;
            validBlocksInVg2[idx] = 0;
        }
    }
    std::copy(std::begin(blockStarts), std::end(blockStarts), std::begin(fBaseParams.blockStarts));

    CalcSparseVg2Info(blockOuter, validBlocksInVg2);
    OPS_LOG_D("GetSparseBlockInfo", "maxLoopInVg2 = %ld."
              "total valid blockNums = %ld, every vg2's blockNums = %ld, actual vg2Nums = %ld.",
              fBaseParams.maxLoopInVg2, fusedOuter, blockFactor, blockOuter);

    // free tensor
    delete[] parseInfo;
    return ge::GRAPH_SUCCESS;
}

void FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::GetCommS1S2OuterInfo(
    const int64_t prefixN, std::vector<std::pair<int64_t, int64_t>> &s1ValidIdx)
{
    for (int64_t i = 0; i < fBaseParams.s2Outer; i++) {
        int64_t s1Start = 0;
        int64_t cvS2Idx = i * fBaseParams.s2CvInner;
        if (cvS2Idx >= prefixN) {
            int64_t deltaS1S2 = static_cast<int64_t>(fBaseParams.s1) - static_cast<int64_t>(fBaseParams.s2);
            s1Start = std::min(static_cast<int64_t>(cvS2Idx) + deltaS1S2, static_cast<int64_t>(fBaseParams.s1));
        }

        s1ValidIdx[i].first =
            (static_cast<int64_t>(fBaseParams.s1) - s1Start + static_cast<int64_t>(fBaseParams.s1CvInner) - 1) /
            static_cast<int64_t>(fBaseParams.s1CvInner);

        if (i == 0) {
            s1ValidIdx[i].second = s1ValidIdx[i].first;
        } else {
            s1ValidIdx[i].second = s1ValidIdx[i - 1].second + s1ValidIdx[i].first;
        }
    }
}

bool FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::CheckPrefixNExist(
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

ge::graphStatus FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::GetSparsePrefixBlockInfo()
{
    std::vector<std::vector<std::pair<int64_t, int64_t>>> s1ValidIdx(
        fBaseParams.b, std::vector<std::pair<int64_t, int64_t>>(fBaseParams.s2Outer, {0, 0}));
    int64_t totalValidBaseBlock = 0;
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
        (totalValidBaseBlock + fBaseParams.vg2Nums - 1) / fBaseParams.vg2Nums;  // 每个vg2分组处理的最多数据个数
    int64_t blockOuter = (totalValidBaseBlock + blockFactor - 1) / blockFactor; // 实际使用的vg2分组
    OPS_ERR_IF(blockOuter >= VG2_GROUP_NUM,
               OPS_REPORT_VECTOR_INNER_ERR("FlashAttentionScoreGradTilingS1s2Gs1Bn2s2",
                                           "GetSparsePrefixBlockInfo, actual vg2Nums is larger than VG2_GROUP_NUM"),
               return ge::GRAPH_PARAM_INVALID);

    int64_t blockStarts[VG2_GROUP_NUM];
    int64_t validBlocksInVg2[VG2_GROUP_NUM];
    blockStarts[0] = 0;
    validBlocksInVg2[0] = 0;

    uint32_t vg2Num = 0;
    int64_t tempBlock = 0;
    int64_t blocksInVg2 = 0;
    for (int64_t bIdx = 0; bIdx < fBaseParams.b; ++bIdx) {
        for (int64_t nIdx = 0; nIdx < fBaseParams.n2; ++nIdx) {
            for (int64_t s2Idx = 0; s2Idx < fBaseParams.s2Outer; ++s2Idx) {
                tempBlock += s1ValidIdx[bIdx][s2Idx].first * fBaseParams.g;
                blocksInVg2 += s1ValidIdx[bIdx][s2Idx].first * fBaseParams.g;
                if (tempBlock >= blockFactor) {
                    blockStarts[++vg2Num] =
                        ((static_cast<int64_t>(bIdx) * fBaseParams.n2 + nIdx) *
                        fBaseParams.s2Outer + s2Idx + 1) * fBaseParams.g * fBaseParams.s1Outer;
                    validBlocksInVg2[vg2Num] = validBlocksInVg2[vg2Num - 1] + blocksInVg2;
                    blocksInVg2 = 0; // 清零，统计下一个vg2分组的基本块个数
                    tempBlock = tempBlock - blockFactor; // 如果该分组多算了，则下个分组少算一点，尽量不影响到后面的组的分配
                }
            }
        }
    }

    for (int64_t idx = blockOuter; idx < VG2_GROUP_NUM; ++idx) {
        if (idx <= fBaseParams.vg2Nums) {
            // 没使用的分组、blockStarts最后一个有效位均设置为totalSize
            blockStarts[idx] = fBaseParams.b * fBaseParams.n2 * fBaseParams.s2Outer * fBaseParams.g * fBaseParams.s1Outer;
            validBlocksInVg2[idx] = totalValidBaseBlock;
        } else {
            blockStarts[idx] = 0;
        }
    }
    std::copy(std::begin(blockStarts), std::end(blockStarts), std::begin(fBaseParams.blockStarts));

    CalcSparseVg2Info(blockOuter, validBlocksInVg2);
    OPS_LOG_D("GetSparsePrefixBlockInfo", "maxLoopInVg2 = %ld."
              "total valid blockNums = %ld, every vg2's blockNums = %ld, actual vg2Nums = %ld.",
              fBaseParams.maxLoopInVg2, totalValidBaseBlock, blockFactor, blockOuter);

    return ge::GRAPH_SUCCESS;
}

void FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::DoSparse()
{
    if (fBaseParams.isSparse) {
        if (fBaseParams.layoutType == INPUT_FORMAT_TND) {
            GetSparseUnpadBlockInfo();
        } else {
            if (fBaseParams.sparseMode == PREFIX || fBaseParams.sparseMode == PREFIX_COMPRESS) {
                GetSparsePrefixBlockInfo();
            } else {
                GetSparseBlockInfo();
            }
        }
    } else {
        int64_t blockStarts[VG2_GROUP_NUM];
        // block split
        int64_t fusedOuter = fBaseParams.b * fBaseParams.n2 * fBaseParams.s2Outer;
        int64_t blockFactor = (fusedOuter + fBaseParams.vg2Nums - 1) / fBaseParams.vg2Nums;
        int64_t blockOuter = (fusedOuter + blockFactor - 1) / blockFactor;
        for (int64_t i = 0; i < blockOuter; i++) {
            blockStarts[i] = blockFactor * i * fBaseParams.g * fBaseParams.s1Outer;
        }

        for (int64_t idx = blockOuter; idx < VG2_GROUP_NUM; ++idx) {
            if (idx <= fBaseParams.vg2Nums) {
                // 没使用的分组、blockStarts最后一个有效位均设置为totalSize
                blockStarts[idx] = fBaseParams.b * fBaseParams.n2 * fBaseParams.s2Outer * fBaseParams.g * fBaseParams.s1Outer;
            } else {
                blockStarts[idx] = 0;
            }
        }
        std::copy(std::begin(blockStarts), std::end(blockStarts), std::begin(fBaseParams.blockStarts));

        uint32_t vecCoreNumsInVg2 = fBaseParams.coreNum / fBaseParams.vg2Nums;
        fBaseParams.maxLoopInVg2 = (blockStarts[1] + vecCoreNumsInVg2 - 1) / vecCoreNumsInVg2;
        OPS_LOG_D("no sparse Vg2Info", " in all vg2s, maxBlocksInVg2 = %ld, FAG S1s2Gs1Bn2s2 max loop num in vg2: maxLoopInVg2 = %ld.",
                  blockStarts[1], fBaseParams.maxLoopInVg2);
    }
}

void FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::FuzzyForBestSplit()
{
    bool left = true;
    while (!CheckFuzzyArgsLegal()) {
        if (left && fBaseParams.s1CvInner >= FRACTAL_NUM) {
            fBaseParams.s1CvInner = fBaseParams.s1CvInner - FRACTAL_NUM;
        } else if (!left && fBaseParams.s2CvInner >= FRACTAL_NUM) {
            fBaseParams.s2CvInner = fBaseParams.s2CvInner - FRACTAL_NUM;
        } else {
            fBaseParams.s1CvInner = 0;
            fBaseParams.s2CvInner = 0;
            break;
        }
        left = !left;
    }

    // softmaxfront
    // init d split factor use s2Inner
    uint32_t dInner = static_cast<uint32_t>(std::min(static_cast<int64_t>(fBaseParams.s2Inner), fBaseParams.d));
    dInner = std::min(dInner, SOFT_MAX_PERF);
    while (dInner > 0) {
        auto softmaxgradShape = ge::Shape({SFMG_S1_INNER, dInner});
        uint32_t softmaxgradTmpSize =
            AscendC::GetSoftMaxGradMinTmpSize(softmaxgradShape, fBaseParams.calTypeSize, true, false);
        if (softmaxgradTmpSize > ASCENDC_API_TEMP_BUFFER_32K) {
            if (dInner >= FRACTAL_NUM) {
                dInner -= FRACTAL_NUM;
            } else {
                dInner = 0;
            }
        } else {
            break;
        }
    }
    fBaseParams.dInner = dInner > SOFT_MAX_PERF ? dInner / SOFT_MAX_PERF * SOFT_MAX_PERF : dInner;
}

bool FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::CheckFuzzyArgsLegal()
{
    uint32_t s2VecSize = fBaseParams.s2CvInner > MAX_S2_INNER ? MAX_S2_INNER : fBaseParams.s2CvInner;
    // ascend api attenmask and dropout last dim 32 align
    if ((fBaseParams.attenMaskOptional == NORMAL_TENSOR) || (fBaseParams.keepProb < 1)) {
        s2VecSize = (s2VecSize + API_BOOL_ALIGN - 1) / API_BOOL_ALIGN * API_BOOL_ALIGN;
    }
    OPS_ERR_IF(s2VecSize == 0,
               OPS_REPORT_VECTOR_INNER_ERR("FlashAttentionScoreGradTilingS1s2Gs1Bn2s2", "s2VecSize is 0."),
               return ge::GRAPH_PARAM_INVALID);
    uint32_t s1VecSize = std::min((VEC_CALC_SIZE / s2VecSize), fBaseParams.s1CvInner);

    auto softmaxShape = ge::Shape({s1VecSize, s2VecSize});
    auto dropoutShape = ge::Shape({s1VecSize, s2VecSize});
    auto selectWithBytesMaskShape1 = ge::Shape({s1VecSize, s2VecSize});
    auto selectWithBytesMaskShape2 =
        ge::Shape({s1VecSize, (s2VecSize + BOOL_BLOCK_NUMS - 1) / BOOL_BLOCK_NUMS * BOOL_BLOCK_NUMS});
    uint32_t softmaxTmpSize = AscendC::GetSoftMaxMinTmpSize(softmaxShape, fBaseParams.calTypeSize, true);
    uint32_t dropoutTmpSize = AscendC::GetDropOutMinTmpSize(dropoutShape, fBaseParams.calTypeSize, true);
    if (dropoutTmpSize > ASCENDC_API_TEMP_BUFFER_32K) {
        return false;
    }

    uint32_t selectWithBytesMaskTmpSize = 0;
    uint32_t minValue = 0;
    uint32_t maxValue = 0;
    AscendC::GetSelectWithBytesMaskMaxMinTmpSize(selectWithBytesMaskShape1, ge::Shape({1}), fBaseParams.calTypeSize,
                                                 selectWithBytesMaskShape2, sizeof(uint8_t), true, maxValue, minValue);
    selectWithBytesMaskTmpSize = minValue;
    uint32_t maxTmpBufferSize = std::max(softmaxTmpSize, selectWithBytesMaskTmpSize);
    if (maxTmpBufferSize > ASCENDC_API_TEMP_BUFFER_33K) {
        return false;
    }

    // dk/dv res is exist in l0c, need to add
    uint64_t bufferSizeL0c = static_cast<uint64_t>(fBaseParams.s2CvInner * fBaseParams.d * fBaseParams.calTypeSize);
    if (bufferSizeL0c > fBaseParams.l0cSize) {
        return false;
    }

    OPS_LOG_D("CheckFuzzyArgsLegal", "current s1CvInner/s2CvInner is legal.");

    fBaseParams.s1Inner = s1VecSize;
    fBaseParams.s2Inner = s2VecSize > SOFT_MAX_PERF ? s2VecSize / SOFT_MAX_PERF * SOFT_MAX_PERF : s2VecSize;
    return true;
}

ge::graphStatus FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::DoLibApiTiling()
{
    // mm tiling
    matmul_tiling::MatmulApiTiling mm1;
    matmul_tiling::MatmulApiTiling mm2;
    matmul_tiling::MatmulApiTiling mm3;
    mm1.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BFLOAT16,
                 false);
    mm1.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BFLOAT16,
                 true);
    mm1.SetCType(matmul_tiling::TPosition::VECCALC, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    int64_t mmS1 = fBaseParams.s1;
    if (fBaseParams.mm1IsNZOut) {
        mmS1 = fBaseParams.s1CvInner;
    }
    // format left[B, N2, G, S1, D] right[B, N2, 1, S2, D] result[B, N2, G, S1, S2]
    if (fBaseParams.layoutType == INPUT_FORMAT_BN2GS2D) {
        mm1.SetOrgShape(mmS1, fBaseParams.s2, fBaseParams.d);
    } else if (fBaseParams.layoutType == INPUT_FORMAT_S2BN2GD) {
        mm1.SetOrgShape(mmS1, fBaseParams.s2,
                        static_cast<int64_t>(fBaseParams.b) * fBaseParams.n2 * fBaseParams.g * fBaseParams.d,
                        static_cast<int64_t>(fBaseParams.b) * fBaseParams.n2 * fBaseParams.d);
    } else if (fBaseParams.layoutType == INPUT_FORMAT_BS2N2GD || fBaseParams.layoutType == INPUT_FORMAT_TND) {
        mm1.SetOrgShape(mmS1, fBaseParams.s2, static_cast<int64_t>(fBaseParams.n2) * fBaseParams.g * fBaseParams.d,
                        static_cast<int64_t>(fBaseParams.n2) * fBaseParams.d);
    }
    mm1.SetShape(fBaseParams.s1CvInner, fBaseParams.s2CvInner, fBaseParams.d);
    mm1.SetBias(false);
    mm1.SetFixSplit(std::min(static_cast<uint32_t>(128), fBaseParams.s1CvInner),
                    std::min(static_cast<uint32_t>(128), fBaseParams.s2CvInner),
                    -1);
    if (mm1.GetTiling(tilingData.mm1TilingData) == -1) {
        OPS_LOG_I("mm1 tiling", "mm1 GetTiling failed.");
        return ge::GRAPH_FAILED;
    }
    SetMatmulTilingBufferInfo(tilingData.mm1TilingData);

    // format left[B, N2, G, S1, S2] right[B, N2, G, S1, D] result[B, N2, G, S2, D]
    // matmal3/5
    mm2.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BFLOAT16,
                 true);
    mm2.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BFLOAT16,
                 false);
    auto outFormat = fBaseParams.mm2IsNZOut ? matmul_tiling::CubeFormat::NZ : matmul_tiling::CubeFormat::ND;
    mm2.SetCType(matmul_tiling::TPosition::GM, outFormat, matmul_tiling::DataType::DT_FLOAT);
    if (fBaseParams.layoutType == INPUT_FORMAT_BN2GS2D) {
        // M/N/K
        mm2.SetOrgShape(fBaseParams.s2, fBaseParams.d, fBaseParams.s1);
    } else if (fBaseParams.layoutType == INPUT_FORMAT_S2BN2GD) {
        mm2.SetOrgShape(fBaseParams.s2,
                        static_cast<int64_t>(fBaseParams.b) * fBaseParams.n2 * fBaseParams.g * fBaseParams.d,
                        fBaseParams.s1, fBaseParams.s1);
    } else if (fBaseParams.layoutType == INPUT_FORMAT_BS2N2GD || fBaseParams.layoutType == INPUT_FORMAT_TND) {
        mm2.SetOrgShape(fBaseParams.s2, static_cast<int64_t>(fBaseParams.n2) * fBaseParams.g * fBaseParams.d,
                        fBaseParams.s1, fBaseParams.s1);
    }
    mm2.SetShape(fBaseParams.s2CvInner, fBaseParams.d, fBaseParams.s1CvInner);
    mm2.SetBias(false);
    mm2.SetFixSplit(fBaseParams.s2CvInner, fBaseParams.d, -1);
    if (mm2.GetTiling(tilingData.mm2TilingData) == -1) {
        OPS_LOG_I("mm2 tiling", "mm2 GetTiling failed.");
        return ge::GRAPH_FAILED;
    }
    SetMatmulTilingBufferInfo(tilingData.mm2TilingData);

    // format left[B, N2, G, S1, S2] right[B, N2, 1, S2, D] result[B, N2, G, S1, D]
    // matmal4
    mm3.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BFLOAT16,
                 false);
    mm3.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BFLOAT16,
                 false);
    mm3.SetCType(matmul_tiling::TPosition::GM, outFormat, matmul_tiling::DataType::DT_FLOAT);
    if (fBaseParams.layoutType == INPUT_FORMAT_BN2GS2D) {
        // M/N/K
        mm3.SetOrgShape(fBaseParams.s1, fBaseParams.d, fBaseParams.s2);
    } else if (fBaseParams.layoutType == INPUT_FORMAT_S2BN2GD) {
        mm3.SetOrgShape(fBaseParams.s1, static_cast<int64_t>(fBaseParams.b) * fBaseParams.n2 * fBaseParams.d,
                        fBaseParams.s2, fBaseParams.s2);
    } else if (fBaseParams.layoutType == INPUT_FORMAT_BS2N2GD || fBaseParams.layoutType == INPUT_FORMAT_TND) {
        mm3.SetOrgShape(fBaseParams.s1, fBaseParams.n2 * fBaseParams.d, fBaseParams.s2, fBaseParams.s2);
    }
    mm3.SetShape(fBaseParams.s1CvInner, fBaseParams.d, fBaseParams.s2CvInner);
    mm3.SetBias(false);
    mm3.SetFixSplit(std::min(static_cast<uint32_t>(128), fBaseParams.s1CvInner),
                    std::min(static_cast<int64_t>(128), fBaseParams.d),
                    -1);
    if (mm3.GetTiling(tilingData.mm3TilingData) == -1) {
        OPS_LOG_I("mm3 tiling", "mm3 GetTiling failed.");
        return ge::GRAPH_FAILED;
    }
    SetMatmulTilingBufferInfo(tilingData.mm3TilingData);

    auto softmaxShape = ge::Shape({fBaseParams.s1Inner, fBaseParams.s2Inner});
    AscendC::SoftMaxTilingFunc(softmaxShape, fBaseParams.calTypeSize, ASCENDC_API_TEMP_BUFFER_33K,
                               tilingData.softmaxTilingData);
    auto softmaxGradShape = ge::Shape({SFMG_S1_INNER, fBaseParams.dInner});
    AscendC::SoftMaxGradTilingFunc(softmaxGradShape, fBaseParams.calTypeSize, ASCENDC_API_TEMP_BUFFER_32K,
                                   tilingData.softmaxGradTilingData, true);

    return ge::GRAPH_SUCCESS;
}

void FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::SetMatmulTilingBufferInfo(TCubeTiling &mmTiling)
{
    mmTiling.set_shareMode(0);
    mmTiling.set_shareL1Size(fBaseParams.l1Size);
    mmTiling.set_shareL0CSize(fBaseParams.l0cSize);
}

ge::graphStatus FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::GetWorkspaceSize()
{
    size_t *workspaces = context_->GetWorkspaceSizes(1);
    size_t workspaceSize = DET_MUL_CORE_SYNC_BUFFER;
    uint32_t s1Inner = std::min(INITIAL_S1_SPLIT_NUM, fBaseParams.s1Align);

    // dropmask bool workspace size
    if (fBaseParams.dropoutIsDivisibleBy8 == 0) {
        workspaceSize =
            workspaceSize + static_cast<size_t>(AlignTo(fBaseParams.dropMaskSize, static_cast<int64_t>(GM_ALIGN)));
    }

    // sfmg workspace
    workspaceSize =
        workspaceSize + static_cast<size_t>(AlignTo(fBaseParams.sfmgNormalAxisSize * 8 * FP32_BYTES,
                                                    static_cast<int64_t>(GM_ALIGN)));

    size_t vectorCoreNum = fBaseParams.coreNum;
    // qk-ws: 256[s1.i]*256[s2.i]*4[dtype]*48[core_num]*2[db]
    workspaceSize =
        workspaceSize + vectorCoreNum *
            AlignTo(fBaseParams.s1CvInner * fBaseParams.s2CvInner * FP32_BYTES, GM_ALIGN) * DB_NUM;

    // dyv-ws: 256[s1.i]*256[s2.i]*4[dtype]*48[core_num]*2[db]
    workspaceSize =
        workspaceSize + vectorCoreNum *
            AlignTo(fBaseParams.s1CvInner * fBaseParams.s2CvInner * FP32_BYTES, GM_ALIGN) * DB_NUM;

    // dq-ws2[storage]: 256[s1.f]*128[D]*4[dtype]*48[core_num]*2[db]
    int64_t dAlign = (fBaseParams.d + FP32_BLOCK_NUMS - 1) / FP32_BLOCK_NUMS * FP32_BLOCK_NUMS;
    workspaceSize =
        workspaceSize + vectorCoreNum *
            AlignTo(fBaseParams.s1CvInner * dAlign * FP32_BYTES, static_cast<int64_t>(GM_ALIGN)) * DB_NUM;

    // dq-ws1[bnsd]: BN2GS1D[dtype=4]
    workspaceSize =
        workspaceSize +
            static_cast<size_t>(AlignTo(fBaseParams.qSizeAlign * FP32_BYTES, static_cast<int64_t>(GM_ALIGN)));

    // dk-ws: 256[s2.f]*128[D]*4[dtype]*48[core_num]*2[db]
    workspaceSize =
        workspaceSize + vectorCoreNum *
            AlignTo(fBaseParams.s2CvInner * dAlign * FP32_BYTES, static_cast<int64_t>(GM_ALIGN)) * DB_NUM;

    // drop workspace size fp16
    workspaceSize =
        workspaceSize + vectorCoreNum *
            AlignTo(fBaseParams.s1CvInner * fBaseParams.s2CvInner * FP16_BYTES, GM_ALIGN) * DB_NUM;

    // mul workspace size fp16
    workspaceSize =
        workspaceSize + vectorCoreNum *
            AlignTo(fBaseParams.s1CvInner * fBaseParams.s2CvInner * FP16_BYTES, GM_ALIGN) * DB_NUM;

    workspaceSize += WORKSPACE_BUFFER;
    workspaces[0] = workspaceSize;

    if (fBaseParams.pseType == PSE_INNER_MUL_ADD_TYPE ||
        fBaseParams.pseType == PSE_INNER_MUL_ADD_SQRT_TYPE) {
        fBaseParams.pseAlibiBaseS2 = 1024;
        int64_t s2Tail = tilingData.s1s2BNGS1S2BaseParams.get_s2() % 1024;
        if (s2Tail != 0) {
            fBaseParams.pseAlibiBaseS1 = std::min(static_cast<int64_t>(s1Inner),
                                                  UB_BASIC_LIMIT_SIZE / AlignUp(s2Tail, FRACTAL_NUM));
        } else {
            fBaseParams.pseAlibiBaseS1 = std::min(static_cast<int64_t>(s1Inner),
                                                  UB_BASIC_LIMIT_SIZE / fBaseParams.pseAlibiBaseS2);
        }
        fBaseParams.pseAlibiBaseS1 = std::max(fBaseParams.pseAlibiBaseS1, UB_BASIC_LIMIT_SIZE / s1Inner);
        if (fBaseParams.layoutType == INPUT_FORMAT_TND) {
            if (tilingData.s1s2BNGS1S2BaseParams.get_s2() > 1024) {
                fBaseParams.pseAlibiBaseS2 = 1024;
            } else {
                fBaseParams.pseAlibiBaseS2 = fBaseParams.s2Align;
            }
            fBaseParams.pseAlibiBaseS1 = s1Inner;
        }
        int64_t pseAlibiBytes = AlignUp(fBaseParams.pseAlibiBaseS2 * fBaseParams.pseAlibiBaseS1 * 2,
                                        static_cast<int64_t>(GM_ALIGN)) * fBaseParams.coreNum;
        workspaces[0] += pseAlibiBytes;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::PostTiling()
{
    SaveToTilingData();
    auto blockdim = CalcTschBlockDim(fBaseParams.coreNum, fBaseParams.aicNum,
                                     fBaseParams.coreNum);
    OPS_ERR_IF(blockdim == 0,
               OPS_REPORT_VECTOR_INNER_ERR("FlashAttentionScoreGradTilingS1s2Gs1Bn2s2",
                                           "blockdim is 0, aicNum is %ld, aivNum is %d.", fBaseParams.aicNum,
                                           fBaseParams.coreNum),
               return ge::GRAPH_FAILED);
    context_->SetBlockDim(blockdim);

    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::SaveToTilingData()
{
    tilingData.s1s2BNGS1S2BaseParams.set_coreNum(fBaseParams.coreNum);
    tilingData.s1s2BNGS1S2BaseParams.set_vg1Nums(fBaseParams.vg1Nums);
    tilingData.s1s2BNGS1S2BaseParams.set_vg2Nums(fBaseParams.vg2Nums);

    // set tilingdata baseinfo
    tilingData.s1s2BNGS1S2BaseParams.set_b(fBaseParams.b);
    tilingData.s1s2BNGS1S2BaseParams.set_n2(fBaseParams.n2);
    tilingData.s1s2BNGS1S2BaseParams.set_g(fBaseParams.g);
    tilingData.s1s2BNGS1S2BaseParams.set_s1(fBaseParams.s1);
    tilingData.s1s2BNGS1S2BaseParams.set_d(fBaseParams.d);
    tilingData.s1s2BNGS1S2BaseParams.set_s2(fBaseParams.s2);

    tilingData.s1s2BNGS1S2BaseParams.set_pseOptional(fBaseParams.pseOptional);
    tilingData.s1s2BNGS1S2BaseParams.set_pseType(fBaseParams.pseType);
    tilingData.s1s2BNGS1S2BaseParams.set_pseShapeType(fBaseParams.pseShapeType);
    tilingData.s1s2BNGS1S2BaseParams.set_pseDtype(fBaseParams.pseDtype);
    tilingData.s1s2BNGS1S2BaseParams.set_attenMaskOptional(fBaseParams.attenMaskOptional);
    tilingData.s1s2BNGS1S2BaseParams.set_attenMaskShapeType(fBaseParams.attenMaskShapeType);
    tilingData.s1s2BNGS1S2BaseParams.set_attenMaskDtype(fBaseParams.attenMaskDtype);
    tilingData.s1s2BNGS1S2BaseParams.set_scaleValue(fBaseParams.scaleValue);
    tilingData.s1s2BNGS1S2BaseParams.set_keepProb(fBaseParams.keepProb);

    // fBaseParams.s1Token int64_t类型   tilingData.s1s2BNGS1S2BaseParams.s1Token  int32_t类型 防止溢出
    tilingData.s1s2BNGS1S2BaseParams.set_s1Token(fBaseParams.s1Token > INT32_MAX ? INT32_MAX : fBaseParams.s1Token);
    tilingData.s1s2BNGS1S2BaseParams.set_s2Token(fBaseParams.s2Token > INT32_MAX ? INT32_MAX : fBaseParams.s2Token);

    tilingData.s1s2BNGS1S2BaseParams.set_sparseMode(fBaseParams.sparseMode);
    tilingData.s1s2BNGS1S2BaseParams.set_isSparse(fBaseParams.isSparse);
    tilingData.s1s2BNGS1S2BaseParams.set_attenMaskS2Size(fBaseParams.attenMaskS2Size);
    tilingData.s1s2BNGS1S2BaseParams.set_attenMaskCompressMode(fBaseParams.attenMaskCompressMode);

    // s1/s2 split
    tilingData.s1s2BNGS1S2SplitCoreParams.set_s1Outer(fBaseParams.s1Outer);
    tilingData.s1s2BNGS1S2SplitCoreParams.set_s1CvInner(fBaseParams.s1CvInner);
    tilingData.s1s2BNGS1S2SplitCoreParams.set_s1CvTail(fBaseParams.s1CvTail);
    tilingData.s1s2BNGS1S2SplitCoreParams.set_s2Outer(fBaseParams.s2Outer);
    tilingData.s1s2BNGS1S2SplitCoreParams.set_s2CvInner(fBaseParams.s2CvInner);
    tilingData.s1s2BNGS1S2SplitCoreParams.set_s2CvTail(fBaseParams.s2CvTail);
    tilingData.s1s2BNGS1S2SplitCoreParams.set_sfmgdOuter(fBaseParams.sfmgdOuter);
    tilingData.s1s2BNGS1S2SplitCoreParams.set_sfmgdFactor(fBaseParams.sfmgdInner);
    tilingData.s1s2BNGS1S2SplitCoreParams.set_sfmgdTail(fBaseParams.sfmgdTail);

    tilingData.s1s2BNGS1S2SplitCoreParams.set_bandIdx(fBaseParams.bandIdx);
    tilingData.s1s2BNGS1S2BlockNumList.set_blockStarts(fBaseParams.blockStarts);
    tilingData.s1s2BNGS1S2SplitCoreParams.set_maxLoopInVg2(fBaseParams.maxLoopInVg2);

    if (fBaseParams.pseType == PSE_INNER_MUL_ADD_TYPE ||
        fBaseParams.pseType == PSE_INNER_MUL_ADD_SQRT_TYPE) {
        tilingData.s1s2BNGS1S2BaseParams.set_pseAlibiBaseS1(fBaseParams.pseAlibiBaseS1);
        tilingData.s1s2BNGS1S2BaseParams.set_pseAlibiBaseS2(fBaseParams.pseAlibiBaseS2);
    }
    return ge::GRAPH_SUCCESS;
}

// 以下场景对外部输入token屏蔽，重新设置token值并做校验
ge::graphStatus FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::ProcessTokensInfo()
{
    OPS_LOG_D("ProcessTokensInfo", " Before correction ,the value of s1Token = %ld and the value of s2Token %ld.",
              fBaseParams.s1Token, fBaseParams.s2Token);

    // 自动校正left和right causal的token值，token信息仅用于sparse分核计算
    // prefix场景，需要按照右下causal更新token值，kernel中会使用
    if (fBaseParams.sparseMode == LEFT_UP_CAUSAL || fBaseParams.sparseMode == RIGHT_DOWN_CAUSAL ||
        fBaseParams.sparseMode == PREFIX || fBaseParams.sparseMode == PREFIX_COMPRESS) {
        fBaseParams.s1Token = INT32_MAX;
        fBaseParams.s2Token = 0;
    }

    // 对pad场景做校正
    // sparse_mode =4 (band)时 或者sparse_mode ==3 (RIGHT_DOWN_CAUSAL) 时，token以右下角为基准，需要校正
    // prefix场景，需要按照右下causal更新token值，kernel中会使用
    if (fBaseParams.layoutType != INPUT_FORMAT_TND &&
        (fBaseParams.sparseMode == RIGHT_DOWN_CAUSAL || fBaseParams.sparseMode == BAND ||
         fBaseParams.sparseMode == PREFIX || fBaseParams.sparseMode == PREFIX_COMPRESS)) {
        fBaseParams.s1Token = fBaseParams.s1Token + fBaseParams.s1 - fBaseParams.s2;
        fBaseParams.s2Token = fBaseParams.s2Token - fBaseParams.s1 + fBaseParams.s2;
    }

    if (fBaseParams.sparseMode == ALL_MASK || fBaseParams.attenMaskOptional == EMPTY_TENSOR) {
        fBaseParams.s1Token = INT32_MAX;
        fBaseParams.s2Token = INT32_MAX;
    }

    OPS_LOG_D("ProcessTokensInfo", " the corrected s1Token = %ld, s2Token %ld.", fBaseParams.s1Token,
              fBaseParams.s2Token);

    // 1  2  3  5  6  不校验
    if (fBaseParams.sparseMode == ALL_MASK || fBaseParams.sparseMode == LEFT_UP_CAUSAL ||
        fBaseParams.sparseMode == RIGHT_DOWN_CAUSAL || fBaseParams.sparseMode == PREFIX ||
        fBaseParams.sparseMode == PREFIX_COMPRESS) {
        return ge::GRAPH_SUCCESS;
    }

    // 校验pad场景token是否合法
    if (fBaseParams.layoutType != INPUT_FORMAT_TND &&
        (-fBaseParams.s1Token > int64_t(fBaseParams.s2) || -fBaseParams.s2Token > int64_t(fBaseParams.s1) ||
         (fBaseParams.s1Token + fBaseParams.s2Token) < 0)) {
        OPS_LOG_E(
            "ProcessTokensInfo",
            "pre_token and next_token is invalid in the pad scene, got s1 %ld, s2 %ld,  pre_token %ld, next_token %ld",
            fBaseParams.s1, fBaseParams.s2, fBaseParams.s1Token, fBaseParams.s2Token);
        return ge::GRAPH_FAILED;
    }

    // 校验unpad场景token是否合法   0  4  7  8
    if (fBaseParams.layoutType == INPUT_FORMAT_TND) {
        // 7  8
        if (fBaseParams.sparseMode == RIGHT_DOWN_CASUAL_BAND || fBaseParams.sparseMode == BAND_LEFT_UP_CASUAL) {
            int64_t actualS1Len = fBaseParams.actualSeqQlen[fBaseParams.bandIdx];
            int64_t actualS2Len = fBaseParams.actualSeqKvlen[fBaseParams.bandIdx];
            if (-fBaseParams.s1Token > actualS1Len || -fBaseParams.s2Token > actualS2Len ||
                (fBaseParams.s1Token + fBaseParams.s2Token) <= 0) {
                OPS_LOG_E("ProcessTokensInfo",
                          "pre_token and next_token is invalid in the unpad scene, got b %ld, s1 %ld, s2 %ld,  "
                          "pre_token %ld, "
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
            if (fBaseParams.sparseMode == NO_MASK) {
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
            if (fBaseParams.sparseMode == BAND) {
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
    }

    return ge::GRAPH_SUCCESS;
}

int64_t FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::FindBandIdx()
{
    if (fBaseParams.sparseMode == RIGHT_DOWN_CASUAL_BAND) {
        for (int i = fBaseParams.b - 1; i >= 0; i--) {
            if (fBaseParams.actualSeqQlen[i] != 0) {
                return i;
            }
        }
    } else if (fBaseParams.sparseMode == BAND_LEFT_UP_CASUAL) {
        for (int64_t i = 0; i < fBaseParams.b; i++) {
            if (fBaseParams.actualSeqQlen[i] != 0) {
                return i;
            }
        }
    }
    return 0;
}

void FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::DoPreTiling()
{
    uint32_t castBufferLen = 60 * 1024;
    uint32_t outputBufferLen = 30 * 1024;
    uint32_t inputBufferLen = 4 * 1024;
    int64_t singleUBProcessNum = castBufferLen / 2;

    int64_t maskSize = AlignTo(fBaseParams.dropMaskSize, static_cast<int64_t>(BOOL_BLOCK_NUMS));
    int64_t singleCoreNum = AlignTo(CeilCommon(maskSize, static_cast<int64_t>(fBaseParams.coreNum)),
                                    static_cast<int64_t>(BOOL_BLOCK_NUMS));
    int64_t maskUsedCoreNum = static_cast<int64_t>(CeilCommon(maskSize, singleCoreNum));

    int64_t tailCoreNum = maskSize - (maskUsedCoreNum - 1) * singleCoreNum;
    tailCoreNum = AlignTo(tailCoreNum, static_cast<int64_t>(BOOL_BLOCK_NUMS));

    int64_t singleCoreUBLoop = static_cast<int64_t>(CeilCommon(singleCoreNum, singleUBProcessNum));
    int64_t tailCoreUBLoop = static_cast<int64_t>(CeilCommon(tailCoreNum, singleUBProcessNum));

    int64_t singleCoreUBLastLoopNum = static_cast<int64_t>(singleCoreNum - (singleCoreUBLoop - 1) * singleUBProcessNum);
    int64_t tailCoreUBLastLoopNum = static_cast<int64_t>(tailCoreNum - (tailCoreUBLoop - 1) * singleUBProcessNum);

    tilingData.preTilingData.set_maskCoreNum(maskUsedCoreNum);
    tilingData.preTilingData.set_castBufferLen(castBufferLen);
    tilingData.preTilingData.set_outputBufferLen(outputBufferLen);
    tilingData.preTilingData.set_inputBufferLen(inputBufferLen);
    tilingData.preTilingData.set_singleUBProcessNum(static_cast<int64_t>(singleUBProcessNum));
    tilingData.preTilingData.set_maskSingleCoreNum(singleCoreNum); // size == num
    tilingData.preTilingData.set_maskSingleCoreLoop(singleCoreUBLoop);
    tilingData.preTilingData.set_maskLastLoopNum(singleCoreUBLastLoopNum);
    tilingData.preTilingData.set_maskTailCoreLoop(tailCoreUBLoop);
    tilingData.preTilingData.set_maskTailCoreLastLoopNum(tailCoreUBLastLoopNum);

    int64_t qPreBlockFactor = (fBaseParams.qSizeAlign + maskUsedCoreNum - 1) / maskUsedCoreNum;
    int64_t qPreBlockTotal = (fBaseParams.qSizeAlign + qPreBlockFactor - 1) / qPreBlockFactor;
    int64_t qPreTailNumTmp = fBaseParams.qSizeAlign % qPreBlockFactor;
    int64_t qPreTailNum = qPreTailNumTmp == 0 ? qPreBlockFactor : qPreTailNumTmp;

    int64_t kvPreBlockFactor = (fBaseParams.kvSizeAlign + maskUsedCoreNum - 1) / maskUsedCoreNum;
    int64_t kvPreBlockTotal = (fBaseParams.kvSizeAlign + kvPreBlockFactor - 1) / kvPreBlockFactor;
    int64_t kvPreTailNumTmp = fBaseParams.kvSizeAlign % kvPreBlockFactor;
    int64_t kvPreTailNum = kvPreTailNumTmp == 0 ? kvPreBlockFactor : kvPreTailNumTmp;

    int64_t maskPreBlockTotal = (fBaseParams.dropMaskSize);
    tilingData.preTilingData.set_qPreBlockFactor(qPreBlockFactor);
    tilingData.preTilingData.set_qPreBlockTotal(qPreBlockTotal);
    tilingData.preTilingData.set_qPreBlockTail(qPreTailNum);
    tilingData.preTilingData.set_kvPreBlockFactor(kvPreBlockFactor);
    tilingData.preTilingData.set_kvPreBlockTotal(kvPreBlockTotal);
    tilingData.preTilingData.set_kvPreBlockTail(kvPreTailNum);
    tilingData.preTilingData.set_dropoutIsDivisibleBy8(fBaseParams.dropoutIsDivisibleBy8);
    tilingData.preTilingData.set_maskPreBlockTotal(maskPreBlockTotal);

    int64_t dropBeginAddr = DET_MUL_CORE_SYNC_BUFFER;
    tilingData.preTilingData.set_dropBeginAddr(dropBeginAddr);
}

void FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::DoClearDkDvTiling()
{
    if (!fBaseParams.needClearDkDv) {
        OPS_LOG_I(context_, "FlashAttentionScoreGradTilingS1s2Gs1Bn2S2 need not to clear DkDv Gm.");
        return;
    }

    int64_t initKvFactor = ((fBaseParams.kvSize * fBaseParams.dataTypeSize + fBaseParams.coreNum - 1 ) /
        fBaseParams.coreNum + GM_ALIGN  - 1) / GM_ALIGN * GM_ALIGN / fBaseParams.dataTypeSize;  // 512B align
    int64_t initCoreNum = (fBaseParams.kvSize + initKvFactor - 1) / initKvFactor;
    int64_t initKvFactorTail = fBaseParams.kvSize - initKvFactor * (initCoreNum - 1);

    OPS_LOG_D("DoClearDkDv Tiling", "FAG S1s2Gs1Bn2s2 initKvCoreNum: %ld, initKvFactor: %ld, initKvFactorTail: %ld.",
              initCoreNum, initKvFactor, initKvFactorTail);

    tilingData.s1s2BNGS1S2SplitCoreParams.set_needClearDkDv(fBaseParams.needClearDkDv ? 1 : 0);
    tilingData.s1s2BNGS1S2SplitCoreParams.set_initKvCoreNum(initCoreNum);
    tilingData.s1s2BNGS1S2SplitCoreParams.set_initKvFactor(initKvFactor);
    tilingData.s1s2BNGS1S2SplitCoreParams.set_initKvFactorTail(initKvFactorTail);

    int64_t initQFactor = ((fBaseParams.qSize * fBaseParams.dataTypeSize + fBaseParams.coreNum - 1 ) /
        fBaseParams.coreNum + GM_ALIGN  - 1) / GM_ALIGN * GM_ALIGN / fBaseParams.dataTypeSize;  // 512B align
    int64_t initQCoreNum = (fBaseParams.qSize + initQFactor - 1) / initQFactor;
    int64_t initQFactorTail = fBaseParams.qSize - initQFactor * (initQCoreNum - 1);

    OPS_LOG_D("DoClearDq Tiling", "FAG S1s2Gs1Bn2s2 initQCoreNum: %ld, initQFactor: %ld, initQFactorTail: %ld.",
              initQCoreNum, initQFactor, initQFactorTail);
    tilingData.s1s2BNGS1S2SplitCoreParams.set_initQCoreNum(initQCoreNum);
    tilingData.s1s2BNGS1S2SplitCoreParams.set_initQFactor(initQFactor);
    tilingData.s1s2BNGS1S2SplitCoreParams.set_initQFactorTail(initQFactorTail);
}

void FlashAttentionScoreGradTilingS1s2Gs1Bn2s2::DoPreSfmgTiling()
{
    int64_t dAlign = AlignTo(fBaseParams.d, static_cast<int64_t>(fBaseParams.dataBlockNum));
    uint32_t inputBufferLen = 24 * 1024; // castBuffer 24K*2=48K
    uint32_t castBufferLen = 48 * 1024; // castBuffer 48K*2=96K
    uint32_t outputBufferLen = CeilCommon(castBufferLen, dAlign) * 8; // 输出(s1,8)
    uint32_t tempBufferLen = 40 * 1024 - outputBufferLen;

    int64_t normalAxisSize = 0;
    if (fBaseParams.layoutType == INPUT_FORMAT_TND) {
        normalAxisSize = fBaseParams.t1 * fBaseParams.n2 * fBaseParams.g;
    } else {
        normalAxisSize = fBaseParams.b * fBaseParams.n2 * fBaseParams.g * fBaseParams.s1;
    }
    fBaseParams.sfmgNormalAxisSize = normalAxisSize;

    // 计算单核的计算量
    int64_t normalCoreSize = CeilCommon(normalAxisSize, static_cast<int64_t>(fBaseParams.coreNum));
    int64_t usedCoreNum = CeilCommon(normalAxisSize, normalCoreSize);
    int64_t tailCoreSize = normalAxisSize - (usedCoreNum - 1) * normalCoreSize;

    // 计算单loop的计算量及loop次数
    int64_t singleLoopNBurstNum = inputBufferLen / fBaseParams.dataTypeSize / dAlign;
    int64_t normalCoreLoopTimes = CeilCommon(normalCoreSize, singleLoopNBurstNum);
    int64_t normalCoreLastLoopNBurstNum = normalCoreSize - (normalCoreLoopTimes - 1) * singleLoopNBurstNum;
    int64_t tailCoreLoopTimes = CeilCommon(tailCoreSize, singleLoopNBurstNum);
    int64_t tailCoreLastLoopNBurstNum = tailCoreSize - (tailCoreLoopTimes - 1) * singleLoopNBurstNum;

    tilingData.preSfmgTilingData.set_usedCoreNum(usedCoreNum);
    tilingData.preSfmgTilingData.set_inputBufferLen(inputBufferLen);
    tilingData.preSfmgTilingData.set_castBufferLen(castBufferLen);
    tilingData.preSfmgTilingData.set_outputBufferLen(outputBufferLen);
    tilingData.preSfmgTilingData.set_tempBufferLen(tempBufferLen);

    tilingData.preSfmgTilingData.set_singleLoopNBurstNum(singleLoopNBurstNum);
    tilingData.preSfmgTilingData.set_normalCoreLoopTimes(normalCoreLoopTimes);
    tilingData.preSfmgTilingData.set_tailCoreLoopTimes(tailCoreLoopTimes);
    tilingData.preSfmgTilingData.set_normalCoreLastLoopNBurstNum(normalCoreLastLoopNBurstNum);
    tilingData.preSfmgTilingData.set_tailCoreLastLoopNBurstNum(tailCoreLastLoopNBurstNum);
    tilingData.preSfmgTilingData.set_normalCoreNBurstNums(normalCoreSize);

    int64_t dropMaskSize = 0;
    if (fBaseParams.dropoutIsDivisibleBy8 == 0) {
        dropMaskSize = (fBaseParams.dropMaskSize + GM_ALIGN) / GM_ALIGN * GM_ALIGN; // 与主kernel的偏移计算保持一致
    }
    int64_t sfmgPreBeginAddr = tilingData.preTilingData.get_dropBeginAddr() + dropMaskSize;
    tilingData.preSfmgTilingData.set_sfmgPreBeginAddr(sfmgPreBeginAddr);

    auto softmaxGradShape = ge::Shape({singleLoopNBurstNum, dAlign});
    AscendC::SoftMaxGradTilingFunc(softmaxGradShape, fBaseParams.calTypeSize, tempBufferLen,
                                   tilingData.softmaxGradTilingData, true);
}

// 取消tiling注册 REGISTER_TILING_TEMPLATE("FlashAttentionScoreGrad", FlashAttentionScoreGradTilingS1s2Gs1Bn2s2, 900);
} // namespace optiling
