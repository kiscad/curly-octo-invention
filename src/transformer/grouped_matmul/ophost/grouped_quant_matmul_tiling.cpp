/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "grouped_quant_matmul_tiling.h"

#include "error/ops_error.h"
#include "tiling/tiling_templates_registry.h"

using namespace GroupedMatmul;

namespace {
constexpr uint64_t MX_GROUP_SIZE = 32;
constexpr uint64_t NUM_HALF = 2;
constexpr uint32_t DB_SIZE = 2;
constexpr uint32_t BASIC_BLOCK_SIZE_512 = 512;
constexpr uint32_t BASIC_BLOCK_SIZE_256 = 256;
constexpr uint32_t BASIC_BLOCK_SIZE_128 = 128;
constexpr uint64_t CUBE_BLOCK = 16;
constexpr uint64_t L1_ALIGN_SIZE = 32;
constexpr uint64_t UB_ALIGN_SIZE = 32;
constexpr uint64_t CUBE_REDUCE_BLOCK = 32;
constexpr uint32_t DATA_SIZE_L0C = 4;
constexpr uint32_t SCALER_FACTOR_MAX = 127;
constexpr uint32_t SCALER_FACTOR_MIN = 1;
constexpr uint32_t SCALER_FACTOR_DEFAULT = 1;
constexpr uint32_t SCALER_FACTOR_B_BIT = 8;
constexpr uint64_t MTE2_MIN_LOAD_SIZE_V100 = 32 * 1024;
constexpr uint64_t MAX_REPEAT_TIMES = 255;  // InitOutput接口取值
}  // namespace

namespace optiling {
bool GroupedQbmmTiling::IsCapable()
{
    return true;
}

void GroupedQbmmTiling::Reset()
{
    tilingData_.SetDataPtr(context_->GetRawTilingData()->GetData());
}

ge::graphStatus GroupedQbmmTiling::GetPlatformInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        auto compileInfoPtr = context_->GetCompileInfo<GMMCompileInfo>();
        OPS_ERR_IF(compileInfoPtr == nullptr,
                   OPS_REPORT_CUBE_INNER_ERR(context_->GetNodeName(), "CompileInfoPtr is null."),
                   return ge::GRAPH_FAILED);

        aicoreParams_.aicNum = compileInfoPtr->aicNum;
        aicoreParams_.ubSize = compileInfoPtr->ubSize;
        aicoreParams_.l1Size = compileInfoPtr->l1Size;
        aicoreParams_.l0aSize = compileInfoPtr->l0ASize;
        aicoreParams_.l0bSize = compileInfoPtr->l0BSize;
        aicoreParams_.l0cSize = compileInfoPtr->l0CSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        aicoreParams_.aicNum = ascendcPlatform.GetCoreNumAic();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, aicoreParams_.ubSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, aicoreParams_.l1Size);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, aicoreParams_.l0aSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, aicoreParams_.l0bSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, aicoreParams_.l0cSize);
    }

    OPS_LOG_I(context_, "Platform info: aicNum(%lu) ubSize(%lu) l1Size(%lu) l0aSize(%lu) l0bSize(%lu) l0cSize(%lu).",
              aicoreParams_.aicNum, aicoreParams_.ubSize, aicoreParams_.l1Size, aicoreParams_.l0aSize,
              aicoreParams_.l0bSize, aicoreParams_.l0cSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedQbmmTiling::GetShapeAttrsInfo()
{
    OPS_ERR_IF(gmmTiling_.Init(context_) != ge::GRAPH_SUCCESS,
               OPS_REPORT_CUBE_INNER_ERR(context_->GetNodeName(), "GMM tiling init failed"), return ge::GRAPH_FAILED);
    gmmTiling_.GetInputInfo(inputParams_);

    auto pertokenScaleDesc = context_->GetOptionalInputDesc(PER_TOKEN_SCALE_INDEX);
    inputParams_.perTokenScaleDtype =
        pertokenScaleDesc != nullptr ? pertokenScaleDesc->GetDataType() : inputParams_.perTokenScaleDtype;
    auto biasDesc = context_->GetDynamicInputDesc(BIAS_INDEX, 0);
    inputParams_.biasDtype = biasDesc != nullptr ? biasDesc->GetDataType() : inputParams_.biasDtype;
    inputParams_.isMxPerGroup = inputParams_.scaleDtype == ge::DT_FLOAT8_E8M0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedQbmmTiling::DoOpTiling()
{
    tilingData_.gmmBaseParams.set_groupNum(gmmTiling_.tilingData.gmmBaseParams.get_groupNum());
    tilingData_.gmmBaseParams.set_singleWeight(gmmTiling_.tilingData.gmmBaseParams.get_singleWeight());
    tilingData_.gmmBaseParams.set_singleX(gmmTiling_.tilingData.gmmBaseParams.get_singleX());
    tilingData_.gmmBaseParams.set_singleY(gmmTiling_.tilingData.gmmBaseParams.get_singleY());
    tilingData_.gmmBaseParams.set_groupType(gmmTiling_.tilingData.gmmBaseParams.get_groupType());
    tilingData_.gmmBaseParams.set_groupListType(gmmTiling_.tilingData.gmmBaseParams.get_groupListType());
    tilingData_.gmmBaseParams.set_hasBias(gmmTiling_.tilingData.gmmBaseParams.get_hasBias());
    tilingData_.gmmArray.set_mList(gmmTiling_.tilingData.gmmArray.get_mList());
    tilingData_.gmmArray.set_kList(gmmTiling_.tilingData.gmmArray.get_kList());
    tilingData_.gmmArray.set_nList(gmmTiling_.tilingData.gmmArray.get_nList());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedQbmmTiling::DoLibApiTiling()
{
    CalBasicBlock();
    OPS_ERR_IF(CalL1Tiling() != ge::GRAPH_SUCCESS,
               OPS_REPORT_CUBE_INNER_ERR(context_->GetNodeName(), "CalL1Tiling failed"), return ge::GRAPH_FAILED);
    tilingData_.mmTilingData.set_M(inputParams_.mSize);
    tilingData_.mmTilingData.set_N(inputParams_.nSize);
    tilingData_.mmTilingData.set_Ka(inputParams_.kSize);
    tilingData_.mmTilingData.set_Kb(inputParams_.kSize);
    tilingData_.mmTilingData.set_usedCoreNum(aicoreParams_.aicNum);
    tilingData_.mmTilingData.set_baseM(basicTiling_.baseM);
    tilingData_.mmTilingData.set_baseN(basicTiling_.baseN);
    tilingData_.mmTilingData.set_baseK(basicTiling_.baseK);
    tilingData_.mmTilingData.set_singleCoreM(basicTiling_.singleCoreM);
    tilingData_.mmTilingData.set_singleCoreN(basicTiling_.singleCoreN);
    tilingData_.mmTilingData.set_singleCoreK(basicTiling_.singleCoreK);
    tilingData_.mmTilingData.set_depthA1(basicTiling_.depthA1);
    tilingData_.mmTilingData.set_depthB1(basicTiling_.depthB1);
    tilingData_.mmTilingData.set_stepM(basicTiling_.stepM);
    tilingData_.mmTilingData.set_stepN(basicTiling_.stepN);
    tilingData_.mmTilingData.set_stepKa(basicTiling_.stepKa);
    tilingData_.mmTilingData.set_stepKb(basicTiling_.stepKb);
    tilingData_.mmTilingData.set_isBias(inputParams_.hasBias ? 1 : 0);
    tilingData_.mmTilingData.set_iterateOrder(basicTiling_.iterateOrder);
    tilingData_.mmTilingData.set_dbL0A(2);  // db switch, 1: off, 2: on
    tilingData_.mmTilingData.set_dbL0B(2);  // db switch, 1: off, 2: on
    tilingData_.mmTilingData.set_dbL0C(basicTiling_.dbL0c);
    if (inputParams_.isMxPerGroup) {
        if (tilingData_.gmmBaseParams.get_groupType() == SPLIT_K) {
            tilingData_.mmTilingData.set_dbL0C(1);  // mx K轴分组目前不支持L0C开DB，后续新需求
        }
        if (basicTiling_.scaleFactorA >= SCALER_FACTOR_MIN && basicTiling_.scaleFactorA <= SCALER_FACTOR_MAX &&
            basicTiling_.scaleFactorB >= SCALER_FACTOR_MIN && basicTiling_.scaleFactorB <= SCALER_FACTOR_MAX) {
            tilingData_.mmTilingData.set_mxTypePara((basicTiling_.scaleFactorB << SCALER_FACTOR_B_BIT) +
                                                    basicTiling_.scaleFactorA);
        } else {
            tilingData_.mmTilingData.set_mxTypePara((SCALER_FACTOR_DEFAULT << SCALER_FACTOR_B_BIT) +
                                                    SCALER_FACTOR_DEFAULT);
        }
    }

    return ge::GRAPH_SUCCESS;
}

uint64_t GroupedQbmmTiling::GetTilingKey() const
{
    return (inputParams_.transB << 1) + inputParams_.transA;
}

ge::graphStatus GroupedQbmmTiling::GetWorkspaceSize()
{
    size_t *workspaces = context_->GetWorkspaceSizes(1);
    OPS_LOG_E_IF_NULL(context_, workspaces, return ge::GRAPH_FAILED);
    workspaces[0] = SYS_WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedQbmmTiling::PostTiling()
{
    context_->SetBlockDim(aicoreParams_.aicNum);
    OPS_ERR_IF(tilingData_.GetDataSize() % sizeof(uint64_t) != 0,
               OPS_REPORT_CUBE_INNER_ERR(context_->GetNodeName(), "Tiling data size[%zu] is not aligned to 8",
                                         tilingData_.GetDataSize()),
               return ge::GRAPH_FAILED);
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void GroupedQbmmTiling::CalBasicBlock()
{
    basicTiling_.baseM = std::min(inputParams_.mSize, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256));
    basicTiling_.baseM = !inputParams_.transA
                             ? CeilAlign(basicTiling_.baseM, CUBE_BLOCK)
                             : CeilAlign(basicTiling_.baseM, GetShapeWithDataType(L1_ALIGN_SIZE, inputParams_.aDtype));
    basicTiling_.baseN = std::min(inputParams_.nSize, static_cast<uint64_t>(BASIC_BLOCK_SIZE_256));
    basicTiling_.baseN = inputParams_.transB
                             ? CeilAlign(basicTiling_.baseN, CUBE_BLOCK)
                             : CeilAlign(basicTiling_.baseN, GetShapeWithDataType(L1_ALIGN_SIZE, inputParams_.bDtype));
    basicTiling_.baseK =
        CeilAlign(std::min(GetShapeWithDataType(BASIC_BLOCK_SIZE_128, inputParams_.aDtype), inputParams_.kSize),
                  GetShapeWithDataType(CUBE_REDUCE_BLOCK, inputParams_.aDtype));
}

ge::graphStatus GroupedQbmmTiling::CalL1Tiling()
{
    basicTiling_.stepM = 1;
    basicTiling_.stepN = 1;
    basicTiling_.singleCoreM = std::min(inputParams_.mSize, basicTiling_.baseM);
    basicTiling_.singleCoreN = std::min(inputParams_.nSize, basicTiling_.baseN);
    basicTiling_.singleCoreK = inputParams_.kSize;

    uint64_t biasDtypeSize = ge::GetSizeByDataType(inputParams_.biasDtype);
    uint64_t scaleDtypeSize = ge::GetSizeByDataType(inputParams_.scaleDtype);
    uint64_t totalL1Size = aicoreParams_.l1Size;

    basicTiling_.iterateOrder = 0;
    basicTiling_.dbL0c =
        (basicTiling_.baseM * basicTiling_.baseN * DATA_SIZE_L0C * DB_SIZE <= aicoreParams_.l0cSize) ? DB_SIZE : 1;
    uint64_t singleCoreBiasSize = inputParams_.hasBias ? basicTiling_.baseN * biasDtypeSize : 0;
    uint64_t singleCoreScaleSize = inputParams_.isPerChannel ? basicTiling_.baseN * scaleDtypeSize : 0;
    uint64_t usedSize = singleCoreBiasSize + singleCoreScaleSize;
    OPS_ERR_IF(totalL1Size <= usedSize,
               OPS_REPORT_CUBE_INNER_ERR(context_->GetNodeName(), "L1 space overflow. L1Size: %lu, used space: %lu",
                                         totalL1Size, usedSize),
               return ge::GRAPH_FAILED);
    uint64_t leftL1Size = totalL1Size - usedSize;
    return CalL1Depth(leftL1Size);
}

ge::graphStatus GroupedQbmmTiling::CalL1Depth(uint64_t leftL1Size)
{
    if (inputParams_.isMxPerGroup) {
        uint64_t baseASize = GetSizeWithDataType(basicTiling_.baseM * basicTiling_.baseK, inputParams_.aDtype);
        uint64_t baseBSize = GetSizeWithDataType(basicTiling_.baseN * basicTiling_.baseK, inputParams_.bDtype);

        uint64_t baseScaleASize = GetSizeWithDataType(CeilDiv(basicTiling_.baseK, MX_GROUP_SIZE) * basicTiling_.baseM,
                                                      inputParams_.perTokenScaleDtype);
        uint64_t baseScaleBSize = GetSizeWithDataType(CeilDiv(basicTiling_.baseK, MX_GROUP_SIZE) * basicTiling_.baseN,
                                                      inputParams_.scaleDtype);
        uint64_t baseL1Size = baseASize + baseBSize + baseScaleASize + baseScaleBSize;
        OPS_ERR_IF(
            leftL1Size < baseL1Size,
            OPS_REPORT_CUBE_INNER_ERR(context_->GetNodeName(), "L1 space overflow. Free L1Size : %lu, used space: %lu",
                                      leftL1Size, baseL1Size),
            return ge::GRAPH_FAILED);
        uint64_t depthInit = GetDepthA1B1(leftL1Size, baseL1Size, 1);
        uint64_t leftL1SizeByDepthInit = leftL1Size - depthInit * (baseL1Size);
        uint64_t depthASec = GetDepthA1B1(leftL1SizeByDepthInit, (baseASize + baseScaleASize) * depthInit, depthInit);
        uint64_t depthBSec = GetDepthA1B1(leftL1SizeByDepthInit, (baseBSize + baseScaleBSize) * depthInit, depthInit);
        basicTiling_.depthA1 = std::max(depthASec, depthBSec);
        basicTiling_.depthB1 = basicTiling_.depthA1;
        if (basicTiling_.depthA1 * baseL1Size > leftL1Size) {
            basicTiling_.depthA1 = depthASec >= depthBSec ? depthASec : depthInit;
            basicTiling_.depthB1 = depthASec < depthBSec ? depthBSec : depthInit;
        }
    } else {
        basicTiling_.depthA1 =
            GetShapeWithDataType(leftL1Size / NUM_HALF / basicTiling_.baseM / basicTiling_.baseK, inputParams_.aDtype);
        basicTiling_.depthB1 =
            GetShapeWithDataType(leftL1Size / NUM_HALF / basicTiling_.baseN / basicTiling_.baseK, inputParams_.bDtype);
    }
    CalStepKs();
    if (inputParams_.isMxPerGroup) {
        CalScaleFactors();
    }
    return ge::GRAPH_SUCCESS;
}

uint64_t GroupedQbmmTiling::GetDepthA1B1(uint64_t leftSize, uint64_t perDepthSize, uint64_t depthInit)
{
    if (depthInit > 1 && perDepthSize > DB_SIZE * MTE2_MIN_LOAD_SIZE_V100) {
        return depthInit;
    }
    uint64_t depthScale = leftSize / perDepthSize;
    if (depthInit > 1) {
        uint64_t baseKSize = GetSizeWithDataType(basicTiling_.baseK, inputParams_.aDtype);
        while ((depthScale * baseKSize) % BASIC_BLOCK_SIZE_512 != 0 &&
               (depthScale * baseKSize) > BASIC_BLOCK_SIZE_512) {
            depthScale -= 1;
        }
        if ((depthScale * baseKSize) % BASIC_BLOCK_SIZE_512 != 0 && (depthScale * baseKSize) >= BASIC_BLOCK_SIZE_256) {
            depthScale = BASIC_BLOCK_SIZE_256 / baseKSize;
        }
        depthScale = std::max(depthScale, static_cast<uint64_t>(1));
    } else {
        constexpr uint64_t index = 2;  // 2: depth的值是2的幂
        depthScale = 1;
        while (depthScale * (perDepthSize) < leftSize) {
            depthScale *= index;
        }
        depthScale = depthScale == 1 ? depthScale : depthScale / index;
    }
    return depthInit * depthScale;
}

void GroupedQbmmTiling::CalStepKs()
{
    // depthA,depthB 为1时，stepka, stepkb 只能是1.
    basicTiling_.stepKa = basicTiling_.depthA1 == 1 ? 1 : basicTiling_.depthA1 / DB_SIZE;
    basicTiling_.stepKb = basicTiling_.depthB1 == 1 ? 1 : basicTiling_.depthB1 / DB_SIZE;

    if (basicTiling_.stepKa * basicTiling_.baseK > inputParams_.kSize) {
        basicTiling_.stepKa = CeilDiv(inputParams_.kSize, basicTiling_.baseK);
    }

    if (basicTiling_.stepKb * basicTiling_.baseK >= inputParams_.kSize) {
        basicTiling_.stepKb = CeilDiv(inputParams_.kSize, basicTiling_.baseK);
    }

    if (basicTiling_.stepKa >= basicTiling_.stepKb && basicTiling_.stepKa * basicTiling_.baseK < inputParams_.kSize) {
        basicTiling_.stepKa = basicTiling_.stepKa / basicTiling_.stepKb * basicTiling_.stepKb;
    }
    if (basicTiling_.stepKb > basicTiling_.stepKa && basicTiling_.stepKb * basicTiling_.baseK < inputParams_.kSize) {
        basicTiling_.stepKb = basicTiling_.stepKb / basicTiling_.stepKa * basicTiling_.stepKa;
    }
    // MX K轴分组要A/B保持一致
    if (inputParams_.isMxPerGroup && gmmTiling_.tilingData.gmmBaseParams.get_groupType() == SPLIT_K) {
        basicTiling_.stepKa = std::min(basicTiling_.stepKa, basicTiling_.stepKb);
        basicTiling_.stepKb = basicTiling_.stepKa;
    }

    basicTiling_.depthA1 = basicTiling_.stepKa * DB_SIZE;
    basicTiling_.depthB1 = basicTiling_.stepKb * DB_SIZE;
}

void GroupedQbmmTiling::CalScaleFactors()
{
    uint64_t baseASize = GetSizeWithDataType(basicTiling_.baseM * basicTiling_.baseK, inputParams_.aDtype);
    uint64_t baseBSize = GetSizeWithDataType(basicTiling_.baseN * basicTiling_.baseK, inputParams_.bDtype);
    uint64_t baseScaleASize = GetSizeWithDataType(CeilDiv(basicTiling_.baseK, MX_GROUP_SIZE) * basicTiling_.baseM,
                                                  inputParams_.perTokenScaleDtype);
    uint64_t baseScaleBSize =
        GetSizeWithDataType(CeilDiv(basicTiling_.baseK, MX_GROUP_SIZE) * basicTiling_.baseN, inputParams_.scaleDtype);
    uint64_t biasDtypeSize = ge::GetSizeByDataType(inputParams_.biasDtype);
    uint64_t baseBiasSize = inputParams_.hasBias ? basicTiling_.baseN * biasDtypeSize : 0;
    uint64_t leftL1sie =
        aicoreParams_.l1Size - (basicTiling_.depthA1 * baseASize + basicTiling_.depthB1 * baseBSize + baseBiasSize);
    uint32_t scaleInit = leftL1sie / (basicTiling_.depthA1 * baseScaleASize + basicTiling_.depthB1 * baseScaleBSize);

    // 计算scaleFactorA, scaleFactorB
    // 来自K轴的约束
    uint32_t scaleFactorAMax =
        std::min(static_cast<uint32_t>(MTE2_MIN_LOAD_SIZE_V100 / baseScaleASize), SCALER_FACTOR_MAX);
    uint32_t scaleFactorBMax =
        std::min(static_cast<uint32_t>(MTE2_MIN_LOAD_SIZE_V100 / baseScaleBSize), SCALER_FACTOR_MAX);
    uint32_t scaleFactorA = static_cast<uint32_t>(inputParams_.kSize / (basicTiling_.stepKa * basicTiling_.baseK));
    uint32_t scaleFactorB = static_cast<uint32_t>(inputParams_.kSize / (basicTiling_.stepKb * basicTiling_.baseK));
    basicTiling_.scaleFactorA = std::max(SCALER_FACTOR_MIN, scaleFactorA);
    basicTiling_.scaleFactorB = std::max(SCALER_FACTOR_MIN, scaleFactorB);
    basicTiling_.scaleFactorA = std::min(scaleFactorAMax, basicTiling_.scaleFactorA);
    basicTiling_.scaleFactorB = std::min(scaleFactorBMax, basicTiling_.scaleFactorB);

    // scale ub->L1需要受到L1和UB的buffer限制，并且为了减少硬同步次数和kernel少scalar写法，需要保证scaleKA=scaleKB
    if (inputParams_.transA && !inputParams_.transB) {
        // UB大小约束
        // 2: scale在ub中输入输出2份, 大小相同
        uint64_t ubInSize = (aicoreParams_.ubSize - MAX_REPEAT_TIMES * UB_ALIGN_SIZE) / 2;
        uint64_t scaleSize = std::max(baseScaleASize, baseScaleBSize) * basicTiling_.depthA1;  // 包含DB
        basicTiling_.scaleFactorA = std::min(static_cast<uint32_t>(ubInSize / scaleSize), basicTiling_.scaleFactorA);
        // L1剩余空间大小约束
        basicTiling_.scaleFactorA = std::min(scaleInit, basicTiling_.scaleFactorA);
        // scaleFactorA=scaleFactorB约束
        basicTiling_.scaleFactorA = std::min(basicTiling_.scaleFactorA, basicTiling_.scaleFactorB);
        basicTiling_.scaleFactorB = basicTiling_.scaleFactorA;
        return;
    }

    // 来自L1 size 的约束
    if (basicTiling_.scaleFactorA <= scaleInit && basicTiling_.scaleFactorB > scaleInit) {
        leftL1sie -= (basicTiling_.scaleFactorA * basicTiling_.depthA1 * baseScaleASize);
        basicTiling_.scaleFactorB = std::min(static_cast<uint32_t>(leftL1sie / (basicTiling_.depthB1 * baseScaleBSize)),
                                             basicTiling_.scaleFactorB);
    } else if (basicTiling_.scaleFactorB <= scaleInit && basicTiling_.scaleFactorA > scaleInit) {
        leftL1sie -= (basicTiling_.scaleFactorB * basicTiling_.depthB1 * baseScaleBSize);
        basicTiling_.scaleFactorA = std::min(static_cast<uint32_t>(leftL1sie / (basicTiling_.depthA1 * baseScaleASize)),
                                             basicTiling_.scaleFactorA);
    } else if (basicTiling_.scaleFactorA > scaleInit && basicTiling_.scaleFactorB > scaleInit) {
        leftL1sie -=
            (scaleInit * basicTiling_.depthB1 * baseScaleBSize + scaleInit * basicTiling_.depthA1 * baseScaleASize);
        uint32_t scaleASec = std::min(static_cast<uint32_t>(leftL1sie / (basicTiling_.depthA1 * baseScaleASize)),
                                      basicTiling_.scaleFactorA - scaleInit);
        uint32_t scaleBSec = std::min(static_cast<uint32_t>(leftL1sie / (basicTiling_.depthB1 * baseScaleBSize)),
                                      basicTiling_.scaleFactorB - scaleInit);
        basicTiling_.scaleFactorA = scaleASec >= scaleBSec ? (scaleASec + scaleInit) : scaleInit;
        basicTiling_.scaleFactorB = scaleASec < scaleBSec ? (scaleBSec + scaleInit) : scaleInit;
    }
}

uint64_t GroupedQbmmTiling::GetSizeWithDataType(uint64_t shapeSize, ge::DataType dtype) const
{
    // shapeSize应该是偶数
    bool is4BitInput = (dtype == ge::DT_FLOAT4_E2M1 || dtype == ge::DT_FLOAT4_E1M2 || dtype == ge::DT_INT4);
    if (is4BitInput) {
        // 2: 判断是否是偶数
        OPS_ERR_IF(shapeSize % 2 != 0,
                   OPS_REPORT_CUBE_INNER_ERR(
                       context_->GetNodeName(),
                       "To get size of matrix/array, the number of elements must be even when dtype is FLOAT4/INT4"),
                   return 0);
        // 1/2: 这几种数据类型的dsize=1/2
        return shapeSize / 2;
    } else {
        return shapeSize * static_cast<uint64_t>(ge::GetSizeByDataType(dtype));
    }
}

uint64_t GroupedQbmmTiling::GetShapeWithDataType(uint64_t shapeSize, ge::DataType dtype) const
{
    bool is4BitInput = (dtype == ge::DT_FLOAT4_E2M1 || dtype == ge::DT_FLOAT4_E1M2 || dtype == ge::DT_INT4);
    if (is4BitInput) {
        return shapeSize + shapeSize;
    } else {
        return shapeSize / static_cast<uint64_t>(ge::GetSizeByDataType(dtype));
    }
}

REGISTER_TILING_TEMPLATE("GroupedMatmul", GroupedQbmmTiling, 0);
}  // namespace optiling
