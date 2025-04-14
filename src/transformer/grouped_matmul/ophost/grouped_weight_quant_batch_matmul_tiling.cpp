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
 * \file grouped_weight_quant_batch_matmul_tiling.cpp
 * \brief
 */
#include "grouped_weight_quant_batch_matmul_tiling.h"

namespace optiling {
bool GroupedWeightQuantBatchMatmulTiling::SetGroupedWeightQuantTiling(gert::TilingContext *context,
                                                                      GMMTilingData &gmmTilingData, uint32_t coreNum)
{
    OPS_ERR_IF(!(gmmTilingData.gmmBaseParams.get_singleX() == 1 &&
                 gmmTilingData.gmmBaseParams.get_singleWeight() == 1 && gmmTilingData.gmmBaseParams.get_singleY() == 1),
               OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(),
                                           "Only support single-single-single mode for GMM-weight-quant"),
               return false);
    OPS_ERR_IF(coreNum == 0, OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "Invalid core num."), return false);
    SetMatMulTiling(context, gmmTilingData);
    bool ret = SetTilingKey(context) && SetCustomParam(context, gmmTilingData, coreNum);
    return ret;
}

void GroupedWeightQuantBatchMatmulTiling::SetMatMulTiling(gert::TilingContext *context,
                                                          GMMTilingData &gmmTilingData) const
{
    auto biasPtr = context->GetDynamicInputTensor(BIAS_IDX, 0);
    bool hasBias = !(biasPtr == nullptr || biasPtr->GetStorageShape().GetShapeSize() == 0);
    if (hasBias) {
        gmmTilingData.mmTilingData.set_baseM(BASIC_BLOCK_BASE_M_WITH_BIAS);
        gmmTilingData.mmTilingData.set_singleCoreM(BASIC_BLOCK_BASE_M_WITH_BIAS);
        gmmTilingData.mmTilingData.set_isBias(1);
    } else {
        gmmTilingData.mmTilingData.set_baseM(BASIC_BLOCK_BASE_M);
        gmmTilingData.mmTilingData.set_singleCoreM(BASIC_BLOCK_BASE_M);
        gmmTilingData.mmTilingData.set_isBias(0);
    }

    gmmTilingData.mmTilingData.set_M(gmmTilingData.gmmBaseParams.get_m());
    gmmTilingData.mmTilingData.set_N(gmmTilingData.gmmArray.get_nList()[0]);
    gmmTilingData.mmTilingData.set_Ka(gmmTilingData.gmmArray.get_kList()[0]);
    gmmTilingData.mmTilingData.set_Kb(gmmTilingData.gmmArray.get_kList()[0]);
    gmmTilingData.mmTilingData.set_singleCoreN(BASIC_BLOCK_BASE_N);
    gmmTilingData.mmTilingData.set_singleCoreK(gmmTilingData.gmmArray.get_kList()[0]);
    gmmTilingData.mmTilingData.set_dbL0A(BUFFER_NUM_2);
    gmmTilingData.mmTilingData.set_dbL0B(BUFFER_NUM_2);
    gmmTilingData.mmTilingData.set_dbL0C(1);
    gmmTilingData.mmTilingData.set_shareL0CSize(BASIC_BLOCK_BASE_M * BASIC_BLOCK_BASE_N * sizeof(float));

    gmmTilingData.mmTilingData.set_baseN(BASIC_BLOCK_BASE_N);
    gmmTilingData.mmTilingData.set_baseK(BASIC_BLOCK_BASE_K);
    gmmTilingData.mmTilingData.set_stepKa(STEP_K_4);
    gmmTilingData.mmTilingData.set_stepKb(STEP_K_4);
    gmmTilingData.mmTilingData.set_depthA1(DEPTH_8);
    gmmTilingData.mmTilingData.set_depthB1(DEPTH_8);
    gmmTilingData.mmTilingData.set_stepM(1);
    gmmTilingData.mmTilingData.set_stepN(1);
}

bool GroupedWeightQuantBatchMatmulTiling::SetTilingKey(gert::TilingContext *context)
{
    // 平台类型占2位(平台大类， 平台小类)，平台大类在高位，需要乘10
    constexpr uint8_t DICIMAL = 10;
    tilingKeyConfig_.socVersionType = static_cast<uint8_t>(SocVersionType::SUPPORT_L1_TO_BT_BF16) * DICIMAL;
    tilingKeyConfig_.quantizationScenario = static_cast<uint8_t>(QuantizationScenario::DEFAULT);
    // 算法类型占2位(算法大类，算法小类)，算法大类在高位，需要乘10
    tilingKeyConfig_.algorithm = static_cast<uint8_t>(OptimizationAlgorithmCategory::VECTOR_ANTIQUANT) * DICIMAL +
                                 static_cast<uint8_t>(OptimizationAlgorithmSubCategory::N_FIRST_TAIL_RESPLIT);

    auto attr = context->GetAttrs();
    OPS_LOG_E_IF_NULL(context, attr, return false);  // check attr is not null
    const bool *transposeWeightPtr = attr->GetAttrPointer<bool>(ATTR_TRANS_W_IDX);
    const bool *transposeXPtr = attr->GetAttrPointer<bool>(ATTR_TRANS_X_IDX);
    bool transA = transposeXPtr != nullptr ? *transposeXPtr : false;
    bool transB = transposeWeightPtr != nullptr ? *transposeWeightPtr : false;

    tilingKeyConfig_.transposeSituation = (static_cast<uint8_t>(transA) << 1) | static_cast<uint8_t>(transB);
    tilingKeyConfig_.antiquantType = static_cast<uint8_t>(QuantType::PER_CHANNEL);
    tilingKeyConfig_.quantType = static_cast<uint8_t>(QuantType::NONE);

    auto antiquantOffsetTensor = context->GetDynamicInputTensor(ANTIQUANT_OFFSET_IDX, 0);
    bool hasAntiquantOffset =
        !(antiquantOffsetTensor == nullptr || antiquantOffsetTensor->GetStorageShape().GetShapeSize() == 0);
    tilingKeyConfig_.optionInputSituation = static_cast<uint8_t>(hasAntiquantOffset) << 1;
    tilingKeyConfig_.weightFormat = static_cast<uint8_t>(WeightFormat::ND);
    tilingKeyConfig_.templateCustom = static_cast<uint8_t>(Mte2Configuration::MTE2_INNER_SIZE_256_BUF_NUM_4);
    tilingKeyConfig_.apiConstexpr = static_cast<uint16_t>(0);
    context->SetTilingKey(tilingKeyConfig_.GenTilingKey());
    return true;
}

bool GroupedWeightQuantBatchMatmulTiling::SetCustomParam(gert::TilingContext *context, GMMTilingData &gmmTilingData,
                                                         uint32_t coreNum) const
{
    size_t *workspaces = context->GetWorkspaceSizes(1);    // get second variable
    OPS_LOG_E_IF_NULL(context, workspaces, return false);  // check workspaces is not null
    workspaces[0] = 16UL * 1024UL * 1024UL;                      // 16 * 1024 * 1024: default workspace size

    gmmTilingData.mmTilingData.set_usedCoreNum(coreNum);
    gmmTilingData.gmmBaseParams.set_coreNum(coreNum);
    context->SetBlockDim(coreNum);
    OPS_LOG_E_IF_NULL(context, context->GetRawTilingData(), return false);
    gmmTilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(gmmTilingData.GetDataSize());
    return true;
}
}  // namespace optiling