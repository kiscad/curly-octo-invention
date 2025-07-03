/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
* \file mla_prolog_tiling.cc
* \brief
*/

#include "mla_prolog_tiling.h"
#include <numeric>
#include <functional>
#include <algorithm>
#include <graph/utils/type_utils.h>
#include "error/ops_error.h"
#include "register/op_def_registry.h"

using namespace ge;
using namespace AscendC;
namespace optiling {

std::unordered_map<ge::DataType, uint32_t> DTYPE_TO_SIZE {
    {ge::DT_BF16, 2},
    {ge::DT_FLOAT16, 2},
    {ge::DT_INT8, 1},
    {ge::DT_INT32, 4}

};

template <typename T>
inline T CeilDiv(T a, T b)
{
    if (b == 0) {
        return b;
    }
    return (a + b - 1) / b;
}

template <typename T> inline T Align(T num, T rnd)
{
    return (((rnd) == 0) ? 0 : (((num) + (rnd)-1) / (rnd) * (rnd)));
}

static int64_t GetShapeSize(const gert::Shape &shape) {
    size_t dimNum { shape.GetDimNum() };
    if (dimNum == 0U) {
        return 0;
    }
    int64_t shapeSize { 1 };
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        shapeSize *= shape.GetDim(i);
    }
    return shapeSize;
}

ge::graphStatus MlaPrologTiling::GetNpuInfo()
{
    OPS_ERR_IF(context_->platformInfo == nullptr,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "GetPlatformInfo is nullptr."), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
    libapiSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bSize_);

    aivNum_ = ascendcPlatform.GetCoreNumAiv();
    aicNum_ = ascendcPlatform.GetCoreNumAic();

    OPS_ERR_IF(aicNum_ == 0 || aivNum_ == 0,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "num of core obtained is 0."), return GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

bool MlaPrologTiling::GetMatmulType(ge::DataType getype, matmul_tiling::DataType *mmType)
{
    static struct {
        ge::DataType a;
        matmul_tiling::DataType b;
    } typeTrans[] = {{ge::DT_FLOAT16, matmul_tiling::DataType::DT_FLOAT16},
                     {ge::DT_BF16, matmul_tiling::DataType::DT_BF16},
                     {ge::DT_INT8, matmul_tiling::DataType::DT_INT8},
                     {ge::DT_INT4, matmul_tiling::DataType::DT_INT4},
                     {ge::DT_FLOAT, matmul_tiling::DataType::DT_FLOAT}};

    for (uint32_t i = 0; i < sizeof(typeTrans) / sizeof(typeTrans[0]); i++) {
        if (typeTrans[i].a == getype) {
            *mmType = typeTrans[i].b;
            return true;
        }
    }
    return false;
}

uint32_t MlaPrologTiling::CalcSingleCoreN(uint32_t n, uint32_t coreNum, uint32_t alignNum) const
{
    return CeilDiv(n, alignNum * coreNum) * alignNum;
}

// singlecoreHeadSizeCq = headSizeCq / mm1CoreNum // 1536 / 24 == 64
// singlecoreStepBatchSize = 1

// mm1.m = stepBatchSize            // 32
// mm1.n = singlecoreHeadSizeCq     // 64
// mm1.k = headSizeX                // 7168
// mm1.baseM = stepBatchSize        // 32
// mm1.baseN = singlecoreHeadSizeCq // 64
// mm1.baseK = 256
ge::graphStatus MlaPrologTiling::FillMatmul1Tiling()
{
    uint32_t M = stepBatchSize_;
    auto dataType = context_->weightDq.desc->GetDataType();
    singlecoreHeadSizeCq_ = CalcSingleCoreN(headSizeCq_, aicNum_, BLOCK_SIZE / DTYPE_TO_SIZE[dataType]);
    mm1BlockNum_ = CeilDiv(headSizeCq_, singlecoreHeadSizeCq_);

    matmul_tiling::DataType bmm1DataType;

    if (!GetMatmulType(mmDateType_, &bmm1DataType)) {
        OPS_LOG_E(context_->opName, "get matmul type error");
        return false;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
    matmul_tiling::MatmulApiTiling bmm1(ascendcPlatform);

    bmm1.SetShape(M, singlecoreHeadSizeCq_, headSizeX_);
    bmm1.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, bmm1DataType, false);
    bmm1.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::NZ, bmm1DataType, false);

    bmm1.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, bmm1DataType);

    bmm1.SetOrgShape(M, singlecoreHeadSizeCq_, headSizeX_, headSizeX_);
    bmm1.SetBias(false);

    if (bmm1.GetTiling(*bmm1TilingData_) == -1) {
        OPS_LOG_E(context_->opName, "bmm1 get tiling fail");
        return false;
    }

    return ge::GRAPH_SUCCESS;
}

// singlecoreHeadSizeCkvKr =  HeadSizeCkvDr / mm2CoreNum // 576 / 9 == 64
// mm2.m = stepBatchSize
// mm2.n = singlecoreHeadSizeCkvKr
// mm2.k = headSizeX // size of He
// mm2.baseN = n
// mm2.baseK = 256
ge::graphStatus MlaPrologTiling::FillMatmul2Tiling()
{
    uint32_t M = stepBatchSize_;
    if (aicNum_ >= 9) {
        uint32_t baseN = 64U;
        mm2BlockNum_ = (headSizeCkv_ + dimHeadRope_) / baseN;
        singlecoreHeadSizeCkvKr_ = baseN;
    } else {
        auto dataType = context_->weightDkvKr.desc->GetDataType();
        singlecoreHeadSizeCkvKr_ = CalcSingleCoreN(headSizeCkv_ + dimHeadRope_, aicNum_, BLOCK_SIZE / DTYPE_TO_SIZE[dataType]);
        mm2BlockNum_ = CeilDiv(headSizeCkv_ + dimHeadRope_, singlecoreHeadSizeCkvKr_);
    }

    matmul_tiling::DataType bmm2DataType;
    
    if (!GetMatmulType(mmDateType_, &bmm2DataType)) {
        OPS_LOG_E(context_->opName, "get matmul type error");
        return false;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
    matmul_tiling::MatmulApiTiling bmm2(ascendcPlatform);

    bmm2.SetShape(M, singlecoreHeadSizeCkvKr_, headSizeX_);
    bmm2.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, bmm2DataType, false);
    bmm2.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::NZ, bmm2DataType, false);

    bmm2.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, bmm2DataType);

    bmm2.SetOrgShape(M, singlecoreHeadSizeCkvKr_, headSizeX_, headSizeX_);
    bmm2.SetBias(false);

    if (bmm2.GetTiling(*bmm2TilingData_) == -1) {
        OPS_LOG_E(context_->opName, "bmm2 get tiling fail");
        return false;
    }
    return ge::GRAPH_SUCCESS;
}

// singlecoreHeadSizeQcQr = headNum * (dimHeadSizeQc + dimHeadRope) / mm3CoreNum  = 32 * (128 + 64) / 24
// mm3.m = stepBatchSize
// mm3.n = singlecoreHeadSizeQcQr   // 256
// mm3.k = headSizeCq // size of Hcq   1536
// mm3.baseN = 64  //
// mm3.baseK = 256 //
ge::graphStatus MlaPrologTiling::FillMatmul3Tiling()
{
    uint32_t M = stepBatchSize_;
    auto dataType = context_->weightUqQr.desc->GetDataType();
    auto oriM = numHeadSize_ * (dimHeadSizeQc_ + dimHeadRope_);
    if (enableGroupComputeOpt_) {
        // 算力分组场景下G=8，dimHeadSizeQc跨8核切，dimHeadSizeQr跨4核切；matmulQc和matmulQr的singleN都取128
        singlecoreHeadSizeQcQr_ = CalcSingleCoreN(numHeadSize_ * dimHeadSizeQc_, 8, dimHeadSizeQc_);
    } else if (enableDequantOpt_) {
        // dequant流水掩盖场景，dimHeadSizeQc + dimHeadRope不跨核
        singlecoreHeadSizeQcQr_ = CalcSingleCoreN(oriM, aicNum_, dimHeadSizeQc_ + dimHeadRope_);
    } else {
        // headnum * (dimHeadSizeQc + dimHeadRope) 合轴切
        singlecoreHeadSizeQcQr_ = CalcSingleCoreN(oriM, aicNum_, BLOCK_SIZE / DTYPE_TO_SIZE[dataType]);
    }
    mm3BlockNum_ = CeilDiv(oriM, singlecoreHeadSizeQcQr_);

    matmul_tiling::DataType bmm3DataType;
    auto weightUqQrType = context_->weightUqQr.desc->GetDataType();
    if (!GetMatmulType(weightUqQrType, &bmm3DataType)) {
        OPS_LOG_E(context_->opName, "get matmul type error");
        return false;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
    matmul_tiling::MatmulApiTiling bmm3(ascendcPlatform);

    bmm3.SetShape(M, singlecoreHeadSizeQcQr_, headSizeX_);
    bmm3.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, bmm3DataType, false);
    bmm3.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::NZ, bmm3DataType, false);

    if (bmm3DataType == matmul_tiling::DataType::DT_BF16) {
        bmm3.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, bmm3DataType);
    } else if (bmm3DataType == matmul_tiling::DataType::DT_INT8) {
        bmm3.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_INT32);
    } else {
        OPS_LOG_E(context_->opName, "bmm3DataType only support (DT_BF16, DT_INT8)");
        return ge::GRAPH_FAILED;
    }

    bmm3.SetOrgShape(M, singlecoreHeadSizeQcQr_, headSizeCq_, headSizeCq_);
    bmm3.SetBias(false);

    if (bmm3.GetTiling(*bmm3TilingData_) == -1) {
        OPS_LOG_E(context_->opName, "bmm3 get tiling fail");
        return false;
    }

    return ge::GRAPH_SUCCESS;
}

// mm4.m = stepBatchSize
// mm4.n = headSizeCkv  // 512
// mm4.k = dimHeadSizeQc // size of Qc  128
// mm4.baseN = 128  //
// mm4.baseK = 128 //
// mm4.Kstride = dimHeadSizeQc + dimHeadRope
ge::graphStatus MlaPrologTiling::FillMatmul4Tiling()
{
    uint32_t M = stepBatchSize_;
    singlecoreNumHeadSize_ = CeilDiv(numHeadSize_, aicNum_);
    mm4BlockNum_ = CeilDiv(numHeadSize_, singlecoreNumHeadSize_);

    matmul_tiling::DataType bmm4DataType;
    auto weightUkType = context_->weightUk.desc->GetDataType();
    if (!GetMatmulType(weightUkType, &bmm4DataType)) {
        OPS_LOG_E(context_->opName, "get matmul type error");
        return false;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
    matmul_tiling::MatmulApiTiling bmm4(ascendcPlatform);

    bmm4.SetShape(M, headSizeCkv_, dimHeadSizeQc_);
    bmm4.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, bmm4DataType, false);
    bmm4.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, bmm4DataType, false);

    bmm4.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, bmm4DataType);

    bmm4.SetOrgShape(M, headSizeCkv_, dimHeadSizeQc_, dimHeadSizeQc_);
    bmm4.SetBias(false);

    if (bmm4.GetTiling(*bmm4TilingData_) == -1) {
        OPS_LOG_E(context_->opName, "bmm4 get tiling fail");
        return false;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MlaPrologTiling::SetScenarioFlag()
{
    isV1Flag_ = (strcmp(context_->opType, "MlaProlog") == 0);
    isQuantCkvFlag_ = (context_->tokenX.desc->GetDataType() == ge::DT_INT8 &&
        context_->quantScaleCkv.desc != nullptr && context_->quantScaleCkv.shape != nullptr);
    // 全量化 半量化 kvCache量化开关
    cqCkvKrPerTokenQuant_ = (context_->tokenX.desc->GetDataType() == ge::DT_INT8) ? true : false;
    qcQrPerTokenQuant_ = ((context_->weightUqQr.desc->GetDataType() == ge::DT_INT8) && (context_->tokenX.desc->GetDataType() == ge::DT_BF16)) ? true : false;
    kvCacheQuantFlag_ = (context_->kvCache.desc->GetDataType() == ge::DT_INT8) ? true : false;
    // BS合轴开关
    batchSeqFusedFlag_ = (context_->tokenX.shape->GetStorageShape().GetDimNum() == MLA_PROLOG_DIM_NUM_2) ? true : false;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MlaPrologTiling::CheckAllInputInfo() const
{
    auto tokenXFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->tokenX.desc->GetStorageFormat()));
    auto tokenXType = context_->tokenX.desc->GetDataType();
    auto tokenXDimNum = context_->tokenX.shape->GetStorageShape().GetDimNum();
    auto tokenXShape = context_->tokenX.shape;
    auto tokenXDim0 = tokenXShape->GetStorageShape().GetDim(0);
    auto tokenXDim1 = tokenXShape->GetStorageShape().GetDim(1);
    OPS_LOG_I(context_->opName, "tokenX format is %d, dtype is %s, dimnum is %lu", tokenXFormat,
        TypeUtils::DataTypeToSerialString(tokenXType).c_str(), tokenXDimNum);
    if (tokenXDimNum == MLA_PROLOG_DIM_NUM_2) {
        OPS_LOG_I(context_->opName, "tokenX shape is [%ld, %ld]", tokenXDim0, tokenXDim1);
    } else if (tokenXDimNum == MLA_PROLOG_DIM_NUM_3) {
        auto tokenXDim2 = tokenXShape->GetStorageShape().GetDim(2);
        OPS_LOG_I(context_->opName, "tokenX shape is [%ld, %ld, %ld]", tokenXDim0, tokenXDim1, tokenXDim2);
    }
    auto weightDqFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->weightDq.desc->GetStorageFormat()));
    auto weightDqType = context_->weightDq.desc->GetDataType();
    auto weightDqDimNum = context_->weightDq.shape->GetStorageShape().GetDimNum();
    auto weightDqShape = context_->weightDq.shape;
    auto weightDqDim0 = weightDqShape->GetStorageShape().GetDim(0);
    auto weightDqDim1 = weightDqShape->GetStorageShape().GetDim(1);
    OPS_LOG_I(context_->opName, "weightDq format is %d, dtype is %s, dimnum is %lu", weightDqFormat,
        TypeUtils::DataTypeToSerialString(weightDqType).c_str(), weightDqDimNum);
    if (weightDqDimNum == MLA_PROLOG_DIM_NUM_4) {
        auto weightDqDim2 = weightDqShape->GetStorageShape().GetDim(2);
        auto weightDqDim3 = weightDqShape->GetStorageShape().GetDim(3);
        OPS_LOG_I(context_->opName, "weightDq shape is [%ld, %ld, %ld, %ld]",
            weightDqDim0, weightDqDim1, weightDqDim2, weightDqDim3);
    } else {
        OPS_LOG_I(context_->opName, "weightDq shape is [%ld, %ld]",
            weightDqDim0, weightDqDim1);
    }

    auto weightUqQrFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->weightUqQr.desc->GetStorageFormat()));
    auto weightUqQrType = context_->weightUqQr.desc->GetDataType();
    auto weightUqQrDimNum = context_->weightUqQr.shape->GetStorageShape().GetDimNum();
    auto weightUqQrShape = context_->weightUqQr.shape;
    auto weightUqQrDim0 = weightUqQrShape->GetStorageShape().GetDim(0);
    auto weightUqQrDim1 = weightUqQrShape->GetStorageShape().GetDim(1);
    OPS_LOG_I(context_->opName, "weightUqQr format is %d, dtype is %s, dimnum is %lu", weightUqQrFormat,
        TypeUtils::DataTypeToSerialString(weightUqQrType).c_str(), weightUqQrDimNum);
    if (weightUqQrDimNum == MLA_PROLOG_DIM_NUM_4) {
        auto weightUqQrDim2 = weightUqQrShape->GetStorageShape().GetDim(2);
        auto weightUqQrDim3 = weightUqQrShape->GetStorageShape().GetDim(3);
        OPS_LOG_I(context_->opName, "weightUqQr shape is [%ld, %ld, %ld, %ld]",
            weightUqQrDim0, weightUqQrDim1, weightUqQrDim2, weightUqQrDim3);
    } else {
        OPS_LOG_I(context_->opName, "weightUqQr shape is [%ld, %ld]",
            weightUqQrDim0, weightUqQrDim1);
    }

    auto weightUkFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->weightUk.desc->GetStorageFormat()));
    auto weightUkType = context_->weightUk.desc->GetDataType();
    auto weightUkDimNum = context_->weightUk.shape->GetStorageShape().GetDimNum();
    auto weightUkShape = context_->weightUk.shape;
    auto weightUkDim0 = weightUkShape->GetStorageShape().GetDim(0);
    auto weightUkDim1 = weightUkShape->GetStorageShape().GetDim(1);
    auto weightUkDim2 = weightUkShape->GetStorageShape().GetDim(2);
    OPS_LOG_I(context_->opName, "weightUk format is %d, dtype is %s, dimnum is %lu", weightUkFormat,
        TypeUtils::DataTypeToSerialString(weightUkType).c_str(), weightUkDimNum);
    OPS_LOG_I(context_->opName, "weightUk shape is [%ld, %ld, %ld]",
        weightUkDim0, weightUkDim1, weightUkDim2);

    auto weightDkvKrFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->weightDkvKr.desc->GetStorageFormat()));
    auto weightDkvKrType = context_->weightDkvKr.desc->GetDataType();
    auto weightDkvKrDimNum = context_->weightDkvKr.shape->GetStorageShape().GetDimNum();
    auto weightDkvKrShape = context_->weightDkvKr.shape;
    auto weightDkvKrDim0 = weightDkvKrShape->GetStorageShape().GetDim(0);
    auto weightDkvKrDim1 = weightDkvKrShape->GetStorageShape().GetDim(1);
    OPS_LOG_I(context_->opName, "weightDkvKr format is %d, dtype is %s, dimnum is %lu", weightDkvKrFormat,
        TypeUtils::DataTypeToSerialString(weightDkvKrType).c_str(), weightDkvKrDimNum);
    if (weightDkvKrDimNum == MLA_PROLOG_DIM_NUM_4) {
        auto weightDkvKrDim2 = weightDkvKrShape->GetStorageShape().GetDim(2);
        auto weightDkvKrDim3 = weightDkvKrShape->GetStorageShape().GetDim(3);
        OPS_LOG_I(context_->opName, "weightDkvKr shape is [%ld, %ld, %ld, %ld]",
            weightDkvKrDim0, weightDkvKrDim1, weightDkvKrDim2, weightDkvKrDim3);
    } else{
        OPS_LOG_I(context_->opName, "weightDkvKr shape is [%ld, %ld]",
            weightDkvKrDim0, weightDkvKrDim1);
    }

    auto rmsnormGammaCqFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->rmsnormGammaCq.desc->GetStorageFormat()));
    auto rmsnormGammaCqType = context_->rmsnormGammaCq.desc->GetDataType();
    auto rmsnormGammaCqDimNum = context_->rmsnormGammaCq.shape->GetStorageShape().GetDimNum();
    auto rmsnormGammaCqShape = context_->rmsnormGammaCq.shape;
    auto rmsnormGammaCqDim0 = rmsnormGammaCqShape->GetStorageShape().GetDim(0);
    OPS_LOG_I(context_->opName, "rmsnormGammaCq format is %d, dtype is %s, dimnum is %lu", rmsnormGammaCqFormat,
        TypeUtils::DataTypeToSerialString(rmsnormGammaCqType).c_str(), rmsnormGammaCqDimNum);
    OPS_LOG_I(context_->opName, "rmsnormGammaCq shape is [%ld]",
        rmsnormGammaCqDim0);

    auto rmsnormGammaCkvFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->rmsnormGammaCkv.desc->GetStorageFormat()));
    auto rmsnormGammaCkvType = context_->rmsnormGammaCkv.desc->GetDataType();
    auto rmsnormGammaCkvDimNum = context_->rmsnormGammaCkv.shape->GetStorageShape().GetDimNum();
    auto rmsnormGammaCkvShape = context_->rmsnormGammaCkv.shape;
    auto rmsnormGammaCkvDim0 = rmsnormGammaCkvShape->GetStorageShape().GetDim(0);
    OPS_LOG_I(context_->opName, "rmsnormGammaCkv format is %d, dtype is %s, dimnum is %lu", rmsnormGammaCkvFormat,
        TypeUtils::DataTypeToSerialString(rmsnormGammaCkvType).c_str(), rmsnormGammaCkvDimNum);
    OPS_LOG_I(context_->opName, "rmsnormGammaCkv shape is [%ld]",
        rmsnormGammaCkvDim0);

    auto ropeSinFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->ropeSin.desc->GetStorageFormat()));
    auto ropeSinType = context_->ropeSin.desc->GetDataType();
    auto ropeSinDimNum = context_->ropeSin.shape->GetStorageShape().GetDimNum();
    auto ropeSinShape = context_->ropeSin.shape;
    auto ropeSinDim0 = ropeSinShape->GetStorageShape().GetDim(0);
    auto ropeSinDim1 = ropeSinShape->GetStorageShape().GetDim(1);

    OPS_LOG_I(context_->opName, "ropeSin format is %d, dtype is %s, dimnum is %lu", ropeSinFormat,
        TypeUtils::DataTypeToSerialString(ropeSinType).c_str(), ropeSinDimNum);
    if (ropeSinDimNum == MLA_PROLOG_DIM_NUM_2) {
        OPS_LOG_I(context_->opName, "ropeSin shape is [%ld, %ld]", ropeSinDim0, ropeSinDim1);
    } else if (ropeSinDimNum == MLA_PROLOG_DIM_NUM_3) {
        auto ropeSinDim2 = ropeSinShape->GetStorageShape().GetDim(2);
        OPS_LOG_I(context_->opName, "ropeSin shape is [%ld, %ld, %ld]", ropeSinDim0, ropeSinDim1, ropeSinDim2);
    }

    auto ropeCosFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->ropeCos.desc->GetStorageFormat()));
    auto ropeCosType = context_->ropeCos.desc->GetDataType();
    auto ropeCosDimNum = context_->ropeCos.shape->GetStorageShape().GetDimNum();
    auto ropeCosShape = context_->ropeCos.shape;
    auto ropeCosDim0 = ropeCosShape->GetStorageShape().GetDim(0);
    auto ropeCosDim1 = ropeCosShape->GetStorageShape().GetDim(1);
    OPS_LOG_I(context_->opName, "ropeCos format is %d, dtype is %s, dimnum is %lu", ropeCosFormat,
        TypeUtils::DataTypeToSerialString(ropeCosType).c_str(), ropeCosDimNum);
    if (ropeCosDimNum == MLA_PROLOG_DIM_NUM_2) {
        OPS_LOG_I(context_->opName, "ropeCos shape is [%ld, %ld]", ropeCosDim0, ropeCosDim1);
    } else if (ropeCosDimNum == MLA_PROLOG_DIM_NUM_3) {
        auto ropeCosDim2 = ropeCosShape->GetStorageShape().GetDim(2);
        OPS_LOG_I(context_->opName, "ropeCos shape is [%ld, %ld, %ld]",
            ropeCosDim0, ropeCosDim1, ropeCosDim2);
    }

    auto cacheIndexFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->cacheIndex.desc->GetStorageFormat()));
    auto cacheIndexType = context_->cacheIndex.desc->GetDataType();
    auto cacheIndexDimNum = context_->cacheIndex.shape->GetStorageShape().GetDimNum();
    auto cacheIndexShape = context_->cacheIndex.shape;
    auto cacheIndexDim0 = cacheIndexShape->GetStorageShape().GetDim(0);
    OPS_LOG_I(context_->opName, "cacheIndex format is %d, dtype is %s, dimnum is %lu", cacheIndexFormat,
        TypeUtils::DataTypeToSerialString(cacheIndexType).c_str(), cacheIndexDimNum);
    if (cacheIndexDimNum == MLA_PROLOG_DIM_NUM_1) {
        OPS_LOG_I(context_->opName, "cacheIndex shape is [%ld]", cacheIndexDim0);
    } else if (cacheIndexDimNum == MLA_PROLOG_DIM_NUM_2) {
        auto cacheIndexDim1 = cacheIndexShape->GetStorageShape().GetDim(1);
        OPS_LOG_I(context_->opName, "cacheIndex shape is [%ld, %ld]", cacheIndexDim0, cacheIndexDim1);
    }
    
    auto kvCacheFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->kvCache.desc->GetStorageFormat()));
    auto kvCacheType = context_->kvCache.desc->GetDataType();
    auto kvCacheDimNum = context_->kvCache.shape->GetStorageShape().GetDimNum();
    auto kvCacheShape = context_->kvCache.shape;
    auto kvCacheDim0 = kvCacheShape->GetStorageShape().GetDim(0);
    auto kvCacheDim1 = kvCacheShape->GetStorageShape().GetDim(1);
    auto kvCacheDim2 = kvCacheShape->GetStorageShape().GetDim(2);
    auto kvCacheDim3 = kvCacheShape->GetStorageShape().GetDim(3);
    OPS_LOG_I(context_->opName, "kvCache format is %d, dtype is %s, dimnum is %lu", kvCacheFormat,
        TypeUtils::DataTypeToSerialString(kvCacheType).c_str(), kvCacheDimNum);
    OPS_LOG_I(context_->opName, "kvCache shape is [%ld, %ld, %ld, %ld]",
        kvCacheDim0, kvCacheDim1, kvCacheDim2, kvCacheDim3);

    auto krCacheFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->krCache.desc->GetStorageFormat()));
    auto krCacheType = context_->krCache.desc->GetDataType();
    auto krCacheDimNum = context_->krCache.shape->GetStorageShape().GetDimNum();
    auto krCacheShape = context_->krCache.shape;
    auto krCacheDim0 = krCacheShape->GetStorageShape().GetDim(0);
    auto krCacheDim1 = krCacheShape->GetStorageShape().GetDim(1);
    auto krCacheDim2 = krCacheShape->GetStorageShape().GetDim(2);
    auto krCacheDim3 = krCacheShape->GetStorageShape().GetDim(3);
    OPS_LOG_I(context_->opName, "krCache format is %d, dtype is %s, dimnum is %lu", krCacheFormat,
        TypeUtils::DataTypeToSerialString(krCacheType).c_str(), krCacheDimNum);
    OPS_LOG_I(context_->opName, "krCache shape is [%ld, %ld, %ld, %ld]",
        krCacheDim0, krCacheDim1, krCacheDim2, krCacheDim3);

    if (!isV1Flag_) {
        auto dequantScaleQNopeFormat = 
            static_cast<ge::Format>(ge::GetPrimaryFormat(context_->dequantScaleQNope.desc->GetStorageFormat()));
        auto dequantScaleQNopeType = context_->dequantScaleQNope.desc->GetDataType();
        auto dequantScaleQNopeDimNum = context_->dequantScaleQNope.shape->GetStorageShape().GetDimNum();
        OPS_LOG_I(context_->opName, "dequantScaleQNope format is %d, dtype is %s, dimnum is %lu", 
            dequantScaleQNopeFormat, TypeUtils::DataTypeToSerialString(dequantScaleQNopeType).c_str(), 
            dequantScaleQNopeDimNum);

        // full quant (BS, N , 1) or (T, N , 1)
        auto dequantScaleQNopeShape = context_->dequantScaleQNope.shape;
        if (isQuantCkvFlag_) {
            auto dequantScaleQNopeDim0 = dequantScaleQNopeShape->GetStorageShape().GetDim(0);
            auto dequantScaleQNopeDim1 = dequantScaleQNopeShape->GetStorageShape().GetDim(1);
            auto dequantScaleQNopeDim2 = dequantScaleQNopeShape->GetStorageShape().GetDim(2);
            OPS_LOG_I(context_->opName, "dequantScaleQNope shape is [%ld, %ld, %ld]",
                dequantScaleQNopeDim0, dequantScaleQNopeDim1, dequantScaleQNopeDim2);
        } else {
            auto dequantScaleQNopeDim0 = dequantScaleQNopeShape->GetStorageShape().GetDim(0);
            OPS_LOG_I(context_->opName, "dequantScaleQNope shape is [%ld]",
                dequantScaleQNopeDim0);
        }
    }

    // optional input
    if (context_->dequantScaleX.desc != nullptr && context_->dequantScaleX.shape != nullptr) {
        auto dequantScaleXFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->dequantScaleX.desc->GetStorageFormat()));
        auto dequantScaleXType = context_->dequantScaleX.desc->GetDataType();
        auto dequantScaleXDimNum = context_->dequantScaleX.shape->GetStorageShape().GetDimNum();
        auto dequantScaleXShape = context_->dequantScaleX.shape;
        auto dequantScaleXDim0 = dequantScaleXShape->GetStorageShape().GetDim(0);
        auto dequantScaleXDim1 = dequantScaleXShape->GetStorageShape().GetDim(1);
        OPS_LOG_I(context_->opName, "dequantScaleX format is %d, dtype is %s, dimnum is %lu", dequantScaleXFormat,
            TypeUtils::DataTypeToSerialString(dequantScaleXType).c_str(), dequantScaleXDimNum);
        OPS_LOG_I(context_->opName, "dequantScaleX shape is [%ld, %ld]", dequantScaleXDim0, dequantScaleXDim1);
    }
 
    if (context_->dequantScaleWDq.desc != nullptr && context_->dequantScaleWDq.shape != nullptr) {
        auto dequantScaleWDqFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->dequantScaleWDq.desc->GetStorageFormat()));
        auto dequantScaleWDqType = context_->dequantScaleWDq.desc->GetDataType();
        auto dequantScaleWDqDimNum = context_->dequantScaleWDq.shape->GetStorageShape().GetDimNum();
        auto dequantScaleWDqShape = context_->dequantScaleWDq.shape;
        auto dequantScaleWDqDim0 = dequantScaleWDqShape->GetStorageShape().GetDim(0);
        auto dequantScaleWDqDim1 = dequantScaleWDqShape->GetStorageShape().GetDim(1);
        OPS_LOG_I(context_->opName, "dequantScaleWDq format is %d, dtype is %s, dimnum is %lu", dequantScaleWDqFormat,
            TypeUtils::DataTypeToSerialString(dequantScaleWDqType).c_str(), dequantScaleWDqDimNum);
        OPS_LOG_I(context_->opName, "dequantScaleWDq shape is [%ld, %ld]", dequantScaleWDqDim0, dequantScaleWDqDim1);
    }
 
    if (context_->dequantScaleWUqQr.desc != nullptr && context_->dequantScaleWUqQr.shape != nullptr) {
        auto dequantScaleWUqQrFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->dequantScaleWUqQr.desc->GetStorageFormat()));
        auto dequantScaleWUqQrType = context_->dequantScaleWUqQr.desc->GetDataType();
        auto dequantScaleWUqQrDimNum = context_->dequantScaleWUqQr.shape->GetStorageShape().GetDimNum();
        auto dequantScaleWUqQrShape = context_->dequantScaleWUqQr.shape;
        auto dequantScaleWUqQrDim0 = dequantScaleWUqQrShape->GetStorageShape().GetDim(0);
        auto dequantScaleWUqQrDim1 = dequantScaleWUqQrShape->GetStorageShape().GetDim(1);
        OPS_LOG_I(context_->opName, "dequantScaleWUqQr format is %d, dtype is %s, dimnum is %lu", dequantScaleWUqQrFormat,
            TypeUtils::DataTypeToSerialString(dequantScaleWUqQrType).c_str(), dequantScaleWUqQrDimNum);
        OPS_LOG_I(context_->opName, "dequantScaleWUqQr shape is [%ld, %ld]", dequantScaleWUqQrDim0, dequantScaleWUqQrDim1);
    }
 
    if (context_->dequantScaleWDkvKr.desc != nullptr && context_->dequantScaleWDkvKr.shape != nullptr) {
        auto dequantScaleWDkvKrFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->dequantScaleWDkvKr.desc->GetStorageFormat()));
        auto dequantScaleWDkvKrType = context_->dequantScaleWDkvKr.desc->GetDataType();
        auto dequantScaleWDkvKrDimNum = context_->dequantScaleWDkvKr.shape->GetStorageShape().GetDimNum();
        auto dequantScaleWDkvKrShape = context_->dequantScaleWDkvKr.shape;
        auto dequantScaleWDkvKrDim0 = dequantScaleWDkvKrShape->GetStorageShape().GetDim(0);
        auto dequantScaleWDkvKrDim1 = dequantScaleWDkvKrShape->GetStorageShape().GetDim(1);
        OPS_LOG_I(context_->opName, "dequantScaleWDkvKr format is %d, dtype is %s, dimnum is %lu", dequantScaleWDkvKrFormat,
            TypeUtils::DataTypeToSerialString(dequantScaleWDkvKrType).c_str(), dequantScaleWDkvKrDimNum);
        OPS_LOG_I(context_->opName, "dequantScaleWDkvKr shape is [%ld, %ld]", dequantScaleWDkvKrDim0, dequantScaleWDkvKrDim1);
    }
 
    if (context_->quantScaleCkv.desc != nullptr && context_->quantScaleCkv.shape != nullptr) {
        auto quantScaleCkvFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->quantScaleCkv.desc->GetStorageFormat()));
        auto quantScaleCkvType = context_->quantScaleCkv.desc->GetDataType();
        auto quantScaleCkvDimNum = context_->quantScaleCkv.shape->GetStorageShape().GetDimNum();
        auto quantScaleCkvShape = context_->quantScaleCkv.shape;
        auto quantScaleCkvDim0 = quantScaleCkvShape->GetStorageShape().GetDim(0);
        auto quantScaleCkvDim1 = quantScaleCkvShape->GetStorageShape().GetDim(1);
        OPS_LOG_I(context_->opName, "quantScaleCkv format is %d, dtype is %s, dimnum is %lu", quantScaleCkvFormat,
            TypeUtils::DataTypeToSerialString(quantScaleCkvType).c_str(), quantScaleCkvDimNum);
        OPS_LOG_I(context_->opName, "quantScaleCkv shape is [%ld, %ld]", quantScaleCkvDim0, quantScaleCkvDim1);
    }
 
    if (context_->quantScaleCkr.desc != nullptr && context_->quantScaleCkr.shape != nullptr) {
        auto quantScaleCkrFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->quantScaleCkr.desc->GetStorageFormat()));
        auto quantScaleCkrType = context_->quantScaleCkr.desc->GetDataType();
        auto quantScaleCkrDimNum = context_->quantScaleCkr.shape->GetStorageShape().GetDimNum();
        auto quantScaleCkrShape = context_->quantScaleCkr.shape;
        auto quantScaleCkrDim0 = quantScaleCkrShape->GetStorageShape().GetDim(0);
        auto quantScaleCkrDim1 = quantScaleCkrShape->GetStorageShape().GetDim(1);
        OPS_LOG_I(context_->opName, "quantScaleCkr format is %d, dtype is %s, dimnum is %lu", quantScaleCkrFormat,
            TypeUtils::DataTypeToSerialString(quantScaleCkrType).c_str(), quantScaleCkrDimNum);
        OPS_LOG_I(context_->opName, "quantScaleCkr shape is [%ld, %ld]", quantScaleCkrDim0, quantScaleCkrDim1);
    }
 
    if (context_->smoothScalesCq.desc != nullptr && context_->smoothScalesCq.shape != nullptr) {
        auto smoothScalesCqFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->smoothScalesCq.desc->GetStorageFormat()));
        auto smoothScalesCqType = context_->smoothScalesCq.desc->GetDataType();
        auto smoothScalesCqDimNum = context_->smoothScalesCq.shape->GetStorageShape().GetDimNum();
        auto smoothScalesCqShape = context_->smoothScalesCq.shape;
        auto smoothScalesCqDim0 = smoothScalesCqShape->GetStorageShape().GetDim(0);
        auto smoothScalesCqDim1 = smoothScalesCqShape->GetStorageShape().GetDim(1);
        OPS_LOG_I(context_->opName, "smoothScalesCq format is %d, dtype is %s, dimnum is %lu", smoothScalesCqFormat,
            TypeUtils::DataTypeToSerialString(smoothScalesCqType).c_str(), smoothScalesCqDimNum);
        OPS_LOG_I(context_->opName, "smoothScalesCq shape is [%ld, %ld]", smoothScalesCqDim0, smoothScalesCqDim1);
    }

    auto queryFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->query.desc->GetStorageFormat()));
    auto queryType = context_->query.desc->GetDataType();
    auto queryDimNum = context_->query.shape->GetStorageShape().GetDimNum();
    auto queryShape = context_->query.shape;
    auto queryDim0 = queryShape->GetStorageShape().GetDim(0);
    auto queryDim1 = queryShape->GetStorageShape().GetDim(1);
    auto queryDim2 = queryShape->GetStorageShape().GetDim(2);
    OPS_LOG_I(context_->opName, "query format is %d, dtype is %s, dimnum is %lu", queryFormat,
        TypeUtils::DataTypeToSerialString(queryType).c_str(), queryDimNum);
    if (queryDimNum == MLA_PROLOG_DIM_NUM_3) {
        OPS_LOG_I(context_->opName, "query shape is [%ld, %ld, %ld]", queryDim0, queryDim1, queryDim2);
    } else if (queryDimNum == MLA_PROLOG_DIM_NUM_4) {
        auto queryDim3 = queryShape->GetStorageShape().GetDim(3);
        OPS_LOG_I(context_->opName, "query shape is [%ld, %ld, %ld, %ld]", queryDim0, queryDim1, queryDim2, queryDim3);
    }

    auto queryRopeFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->queryRope.desc->GetStorageFormat()));
    auto queryRopeType = context_->queryRope.desc->GetDataType();
    auto queryRopeDimNum = context_->queryRope.shape->GetStorageShape().GetDimNum();
    auto queryRopeShape = context_->queryRope.shape;
    auto queryRopeDim0 = queryRopeShape->GetStorageShape().GetDim(0);
    auto queryRopeDim1 = queryRopeShape->GetStorageShape().GetDim(1);
    auto queryRopeDim2 = queryRopeShape->GetStorageShape().GetDim(2);
    OPS_LOG_I(context_->opName, "queryRope format is %d, dtype is %s, dimnum is %lu", queryRopeFormat,
        TypeUtils::DataTypeToSerialString(queryRopeType).c_str(), queryRopeDimNum);
    if (queryRopeDimNum == MLA_PROLOG_DIM_NUM_3) {
        OPS_LOG_I(context_->opName, "queryRope shape is [%ld, %ld, %ld]", queryRopeDim0, queryRopeDim1, queryRopeDim2);
    } else if (queryRopeDimNum == MLA_PROLOG_DIM_NUM_4) {
        auto queryRopeDim3 = queryRopeShape->GetStorageShape().GetDim(3);
        OPS_LOG_I(context_->opName, "queryRope shape is [%ld, %ld, %ld, %ld]", queryRopeDim0, queryRopeDim1, queryRopeDim2, queryRopeDim3);
    }

    auto kvCacheOutFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->kvCacheOut.desc->GetStorageFormat()));
    auto kvCacheOutType = context_->kvCacheOut.desc->GetDataType();
    auto kvCacheOutDimNum = context_->kvCacheOut.shape->GetStorageShape().GetDimNum();
    auto kvCacheOutShape = context_->kvCacheOut.shape;
    auto kvCacheOutDim0 = kvCacheOutShape->GetStorageShape().GetDim(0);
    auto kvCacheOutDim1 = kvCacheOutShape->GetStorageShape().GetDim(1);
    auto kvCacheOutDim2 = kvCacheOutShape->GetStorageShape().GetDim(2);
    auto kvCacheOutDim3 = kvCacheOutShape->GetStorageShape().GetDim(3);
    OPS_LOG_I(context_->opName, "kvCacheOut format is %d, dtype is %s, dimnum is %lu", kvCacheOutFormat,
        TypeUtils::DataTypeToSerialString(kvCacheOutType).c_str(), kvCacheOutDimNum);
    OPS_LOG_I(context_->opName, "kvCacheOut shape is [%ld, %ld, %ld, %ld]",
        kvCacheOutDim0, kvCacheOutDim1, kvCacheOutDim2, kvCacheOutDim3);

    auto krCacheOutFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->krCacheOut.desc->GetStorageFormat()));
    auto krCacheOutType = context_->krCacheOut.desc->GetDataType();
    auto krCacheOutDimNum = context_->krCacheOut.shape->GetStorageShape().GetDimNum();
    auto krCacheOutShape = context_->krCacheOut.shape;
    auto krCacheOutDim0 = krCacheOutShape->GetStorageShape().GetDim(0);
    auto krCacheOutDim1 = krCacheOutShape->GetStorageShape().GetDim(1);
    auto krCacheOutDim2 = krCacheOutShape->GetStorageShape().GetDim(2);
    auto krCacheOutDim3 = krCacheOutShape->GetStorageShape().GetDim(3);
    OPS_LOG_I(context_->opName, "krCacheOut format is %d, dtype is %s, dimnum is %lu", krCacheOutFormat,
        TypeUtils::DataTypeToSerialString(krCacheOutType).c_str(), krCacheOutDimNum);
    OPS_LOG_I(context_->opName, "krCacheOut shape is [%ld, %ld, %ld, %ld]",
        krCacheOutDim0, krCacheOutDim1, krCacheOutDim2, krCacheOutDim3);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MlaPrologTiling::CheckRequiresParams() const
{
    OPS_ERR_IF((context_->tokenX.shape == nullptr) || (context_->tokenX.desc == nullptr),
        OPS_LOG_E(context_->opName, "tokenX should not be null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->weightDq.shape == nullptr) || (context_->weightDq.desc == nullptr),
        OPS_LOG_E(context_->opName, "weightDq should not be null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->weightUqQr.shape == nullptr) || (context_->weightUqQr.desc == nullptr),
        OPS_LOG_E(context_->opName, "weightUqQr should not be null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->weightUk.shape == nullptr) || (context_->weightUk.desc == nullptr),
        OPS_LOG_E(context_->opName, "weightUk should not be null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->weightDkvKr.shape == nullptr) || (context_->weightDkvKr.desc == nullptr),
        OPS_LOG_E(context_->opName, "weightDkvKr should not be null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->rmsnormGammaCq.shape == nullptr) || (context_->rmsnormGammaCq.desc == nullptr),
        OPS_LOG_E(context_->opName, "rmsnormGammaCq should not be null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->rmsnormGammaCkv.shape == nullptr) || (context_->rmsnormGammaCkv.desc == nullptr),
        OPS_LOG_E(context_->opName, "rmsnormGammaCkv should not be null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->ropeSin.shape == nullptr) || (context_->ropeSin.desc == nullptr),
        OPS_LOG_E(context_->opName, "ropeSin should not be null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->ropeCos.shape == nullptr) || (context_->ropeCos.desc == nullptr),
        OPS_LOG_E(context_->opName, "ropeCos should not be null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->cacheIndex.shape == nullptr) || (context_->cacheIndex.desc == nullptr),
        OPS_LOG_E(context_->opName, "cacheIndex should not be null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->kvCache.shape == nullptr) || (context_->kvCache.desc == nullptr),
        OPS_LOG_E(context_->opName, "kvCache should not be null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->krCache.shape == nullptr) || (context_->krCache.desc == nullptr),
        OPS_LOG_E(context_->opName, "krCache should not be null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->query.shape == nullptr) || (context_->query.desc == nullptr),
        OPS_LOG_E(context_->opName, "query should not be null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->queryRope.shape == nullptr) || (context_->queryRope.desc == nullptr),
        OPS_LOG_E(context_->opName, "queryRope should not be null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->kvCacheOut.shape == nullptr) || (context_->kvCacheOut.desc == nullptr),
        OPS_LOG_E(context_->opName, "kvCacheOut should not be null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->krCacheOut.shape == nullptr) || (context_->krCacheOut.desc == nullptr),
        OPS_LOG_E(context_->opName, "krCacheOut should not be null."), return ge::GRAPH_FAILED);
    if (!isV1Flag_) {
        OPS_ERR_IF((context_->dequantScaleQNope.shape == nullptr) || (context_->dequantScaleQNope.desc == nullptr),
            OPS_LOG_E(context_->opName, "dequantScaleQNope should not be null."), return ge::GRAPH_FAILED);
    }

    OPS_ERR_IF((context_->rmsNormEspilonCq == nullptr),
        OPS_LOG_E(context_->opName, "rmsNormEspilonCq should not be null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->rmsNormEspilonCkv == nullptr),
        OPS_LOG_E(context_->opName, "rmsNormEspilonCkv should not be null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->cacheMode == nullptr),
        OPS_LOG_E(context_->opName, "cacheMode should not be null."), return ge::GRAPH_FAILED);
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MlaPrologTiling::CheckOptionalParams() const
{
    // dequantScaleX dequantScaleWDq dequantScaleWDkvKr 全量化不为null   非量化+半量化为null
    if (context_->tokenX.desc->GetDataType() == ge::DT_INT8) {
        OPS_ERR_IF((context_->dequantScaleX.shape == nullptr) || (context_->dequantScaleX.desc == nullptr) ||
                    (context_->dequantScaleWDq.shape == nullptr) || (context_->dequantScaleWDq.desc == nullptr) ||
                    (context_->dequantScaleWDkvKr.shape == nullptr) || (context_->dequantScaleWDkvKr.desc == nullptr),
            OPS_LOG_E(context_->opName, "[dequantScaleX, dequantScaleWDq, dequantScaleWDkvKr] should not be null when tokenX dtype is DT_INT8."), return ge::GRAPH_FAILED);
    } 
    if (context_->tokenX.desc->GetDataType() == ge::DT_BF16) {
        OPS_ERR_IF((context_->dequantScaleX.shape != nullptr) || (context_->dequantScaleX.desc != nullptr) ||
                    (context_->dequantScaleWDq.shape != nullptr) || (context_->dequantScaleWDq.desc != nullptr) ||
                    (context_->dequantScaleWDkvKr.shape != nullptr) || (context_->dequantScaleWDkvKr.desc != nullptr),
            OPS_LOG_E(context_->opName, "[dequantScaleX, dequantScaleWDq, dequantScaleWDkvKr] should be null when tokenX dtype is DT_BF16."), return ge::GRAPH_FAILED);
    }

    // dequantScaleWUqQr 全量化和半量化不为null   非量化为null
    if (context_->weightUqQr.desc->GetDataType() == ge::DT_INT8) {
        OPS_ERR_IF((context_->dequantScaleWUqQr.shape == nullptr) || (context_->dequantScaleWUqQr.desc == nullptr),
            OPS_LOG_E(context_->opName, "dequantScaleWUqQr should not be null when weightUqQr dtype is DT_INT8."), return ge::GRAPH_FAILED);
    } 
    if (context_->weightUqQr.desc->GetDataType() == ge::DT_BF16) {
        OPS_ERR_IF((context_->dequantScaleWUqQr.shape != nullptr) || (context_->dequantScaleWUqQr.desc != nullptr),
            OPS_LOG_E(context_->opName, "dequantScaleWUqQr should be null when weightUqQr dtype is DT_BF16."), return ge::GRAPH_FAILED);
    }

    // quantScaleCkv kvCache量化不为null   其他为null
    if (context_->kvCache.desc->GetDataType() == ge::DT_INT8) {
        OPS_ERR_IF((context_->quantScaleCkv.shape == nullptr) || (context_->quantScaleCkv.desc == nullptr),
            OPS_LOG_E(context_->opName, "quantScaleCkv should not be null when kvCache dtype is DT_INT8."), return ge::GRAPH_FAILED);
    } 
    if (context_->kvCache.desc->GetDataType() == ge::DT_BF16) {
        OPS_ERR_IF((context_->quantScaleCkv.shape != nullptr) || (context_->quantScaleCkv.desc != nullptr),
            OPS_LOG_E(context_->opName, "quantScaleCkv should be null when kvCache dtype is DT_BF16."), return ge::GRAPH_FAILED);
    }

    // quantScaleCkr 半量化的kvCache量化不为null   其他为null
    if (context_->krCache.desc->GetDataType() == ge::DT_INT8) {
        OPS_ERR_IF((context_->quantScaleCkr.shape == nullptr) || (context_->quantScaleCkr.desc == nullptr),
            OPS_LOG_E(context_->opName, "quantScaleCkr should not be null when krCache dtype is DT_INT8."), return ge::GRAPH_FAILED);
    } 
    if (context_->krCache.desc->GetDataType() == ge::DT_BF16) {
        OPS_ERR_IF((context_->quantScaleCkr.shape != nullptr) || (context_->quantScaleCkr.desc != nullptr),
            OPS_LOG_E(context_->opName, "quantScaleCkr should be null when krCache dtype is DT_BF16."), return ge::GRAPH_FAILED);
    }

    // smoothScalesCq  非量化为null  全量化+非量化为不为null均可
    if (context_->weightUqQr.desc->GetDataType() == ge::DT_BF16) {
        OPS_ERR_IF((context_->smoothScalesCq.shape != nullptr) || (context_->smoothScalesCq.desc != nullptr),
            OPS_LOG_E(context_->opName, "smoothScalesCq should be null when weightUqQr dtype is DT_BF16."), return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}


ge::graphStatus MlaPrologTiling::CheckFormat() const
{
    auto weightDqFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->weightDq.desc->GetStorageFormat()));
    OPS_ERR_IF((weightDqFormat != ge::FORMAT_FRACTAL_NZ),
        OPS_LOG_E(context_->opName, "weightDq format is %s, witch should be NZ.", ge::GetFormatName(weightDqFormat)),
        return ge::GRAPH_FAILED);
    auto weightUqQrFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->weightUqQr.desc->GetStorageFormat()));
    OPS_ERR_IF((weightUqQrFormat != ge::FORMAT_FRACTAL_NZ),
        OPS_LOG_E(context_->opName, "weightUqQr format is %s, witch should be NZ.", ge::GetFormatName(weightUqQrFormat)),
        return ge::GRAPH_FAILED);
    auto weightDkvKrFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(context_->weightDkvKr.desc->GetStorageFormat()));
    OPS_ERR_IF((weightDkvKrFormat != ge::FORMAT_FRACTAL_NZ),
        OPS_LOG_E(context_->opName, "weightDkvKr format is %s, witch should be NZ.", ge::GetFormatName(weightDkvKrFormat)),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MlaPrologTiling::CheckDataType()
{
    // tokenX  不量化 MMQcQr-BF16  MMCq+MMCkvKr pertoken量化-INT8 
    auto tokenXType = context_->tokenX.desc->GetDataType();
    mmDateType_ = tokenXType;
    OPS_ERR_IF(((tokenXType != ge::DT_BF16) && (tokenXType != ge::DT_INT8)),
        OPS_LOG_E(context_->opName, "Data type of tokenX is %s, which is not supported.",
        TypeUtils::DataTypeToSerialString(tokenXType).c_str()),
        return ge::GRAPH_FAILED);

    // weightDq weightDkvKr Dtype should be same with tokenX
    auto weightDqType = context_->weightDq.desc->GetDataType();
    OPS_ERR_IF((weightDqType != mmDateType_),
        OPS_LOG_E(context_->opName, "Data type of weightDq(%s) should be same with tokenX(%s).",
        TypeUtils::DataTypeToSerialString(weightDqType).c_str(), TypeUtils::DataTypeToSerialString(mmDateType_).c_str()),
        return ge::GRAPH_FAILED);
    
    auto weightDkvKrType = context_->weightDkvKr.desc->GetDataType();
    OPS_ERR_IF((weightDkvKrType != mmDateType_),
        OPS_LOG_E(context_->opName, "Data type of weightDkvKr(%s) should be same with tokenX(%s).",
        TypeUtils::DataTypeToSerialString(weightDkvKrType).c_str(),TypeUtils::DataTypeToSerialString(mmDateType_).c_str()),
        return ge::GRAPH_FAILED);
    
    // weightUqQr 不量化-BF16  MMQcQr量化-INT8
    auto weightUqQrType = context_->weightUqQr.desc->GetDataType();
    OPS_ERR_IF(((weightUqQrType != ge::DT_BF16) && (weightUqQrType != ge::DT_INT8)),
        OPS_LOG_E(context_->opName, "Data type of weightUqQr is %s, which is not supported.",
        TypeUtils::DataTypeToSerialString(weightUqQrType).c_str()), return ge::GRAPH_FAILED);
   
    // weightUk rmsnormGammaCq rmsnormGammaCkv ropeSin ropeCos Dtype constant DT_BF16
    auto weightUkType = context_->weightUk.desc->GetDataType();
    OPS_ERR_IF(weightUkType != ge::DT_BF16,
        OPS_LOG_E(context_->opName, "data type of weightUk should be bf16, but is %s.",
        TypeUtils::DataTypeToSerialString(weightUkType).c_str()), return ge::GRAPH_FAILED);
    
    auto rmsnormGammaCqType = context_->rmsnormGammaCq.desc->GetDataType();
    OPS_ERR_IF(rmsnormGammaCqType != ge::DT_BF16,
        OPS_LOG_E(context_->opName, "data type of rmsnormGammaCq should be bf16, but is %s.",
        TypeUtils::DataTypeToSerialString(rmsnormGammaCqType).c_str()), return ge::GRAPH_FAILED);

    auto rmsnormGammaCkvType = context_->rmsnormGammaCkv.desc->GetDataType();
    OPS_ERR_IF(rmsnormGammaCkvType != ge::DT_BF16,
        OPS_LOG_E(context_->opName, "data type of rmsnormGammaCkv should be bf16, but is %s.",
        TypeUtils::DataTypeToSerialString(rmsnormGammaCkvType).c_str()), return ge::GRAPH_FAILED);
    
    auto ropeSinType = context_->ropeSin.desc->GetDataType();
    OPS_ERR_IF(ropeSinType != ge::DT_BF16,
        OPS_LOG_E(context_->opName, "data type of ropeSin should be bf16, but is %s.",
        TypeUtils::DataTypeToSerialString(ropeSinType).c_str()), return ge::GRAPH_FAILED);
    
    auto ropeCosType = context_->ropeCos.desc->GetDataType();
    OPS_ERR_IF(ropeCosType != ge::DT_BF16,
        OPS_LOG_E(context_->opName, "data type of ropeCos should be bf16, but is %s.",
        TypeUtils::DataTypeToSerialString(ropeCosType).c_str()), return ge::GRAPH_FAILED);
    
    // cacheIndex Dtype constant DT_INT64
    auto cacheIndexType = context_->cacheIndex.desc->GetDataType();
    OPS_ERR_IF((cacheIndexType != ge::DT_INT64),
        OPS_LOG_E(context_->opName, "Data type of cacheIndexshould be int64, but is %s.",
        TypeUtils::DataTypeToSerialString(cacheIndexType).c_str()), return ge::GRAPH_FAILED);

    // v1 要求 krCache, krCacheOut, kvCache, kvCacheOut的Dtype一致
    auto kvCacheType = context_->kvCache.desc->GetDataType();
    auto krCacheType = context_->krCache.desc->GetDataType();
    if (isV1Flag_) {
        OPS_ERR_IF((kvCacheType != krCacheType),
        OPS_LOG_E(context_->opName, "Data type of kvCache(%s) should be same with krCache(%s).",
            TypeUtils::DataTypeToSerialString(kvCacheType).c_str(), 
            TypeUtils::DataTypeToSerialString(krCacheType).c_str()),
            return ge::GRAPH_FAILED);
    }
    
    // kvCache 不量化-BF16  量化-INT8
    OPS_ERR_IF(((kvCacheType != ge::DT_BF16) && (kvCacheType != ge::DT_INT8)),
        OPS_LOG_E(context_->opName, "Data type of kvCache is %s, which is not supported.",
        TypeUtils::DataTypeToSerialString(kvCacheType).c_str()),
        return ge::GRAPH_FAILED);

    // kvCacheOut 和 kvCache 一致
    auto kvCacheOutType = context_->kvCacheOut.desc->GetDataType();
    OPS_ERR_IF((kvCacheOutType != kvCacheType),
        OPS_LOG_E(context_->opName, "Data type of kvCacheOut(%s) should be same with kvCache(%s).",
            TypeUtils::DataTypeToSerialString(kvCacheOutType).c_str(), 
            TypeUtils::DataTypeToSerialString(kvCacheType).c_str()),
            return ge::GRAPH_FAILED);

    // krCache MMQcQr+kvCache量化-INT8  其他-BF16
    if (qcQrPerTokenQuant_ && kvCacheQuantFlag_) {
        OPS_ERR_IF((krCacheType != ge::DT_INT8),
        OPS_LOG_E(context_->opName, "Data type of krCache should be int8 in dynamic kvCache quant, but is %s.",
            TypeUtils::DataTypeToSerialString(krCacheType).c_str()), return ge::GRAPH_FAILED);
    } else {
        OPS_ERR_IF((krCacheType != ge::DT_BF16),
        OPS_LOG_E(context_->opName, "Data type of krCache should be bf16, but is %s.",
            TypeUtils::DataTypeToSerialString(krCacheType).c_str()), return ge::GRAPH_FAILED);
    }

    // krCacheOut 和 krCache 一致
    auto krCacheOutType = context_->krCacheOut.desc->GetDataType();
    OPS_ERR_IF((krCacheOutType != krCacheType),
        OPS_LOG_E(context_->opName, "Data type of krCacheOut(%s) should be same with krCache(%s).",
            TypeUtils::DataTypeToSerialString(krCacheOutType).c_str(), 
            TypeUtils::DataTypeToSerialString(krCacheType).c_str()),
            return ge::GRAPH_FAILED);

    // query MMCq+MMCkvKr kvCache量化-INT8  其他-BF16
    auto queryType = context_->query.desc->GetDataType();
    if (cqCkvKrPerTokenQuant_ && kvCacheQuantFlag_) {
        OPS_ERR_IF((queryType != ge::DT_INT8),
        OPS_LOG_E(context_->opName, "Data type of query should be int8 in full kvCache quant, but is %s.",
            TypeUtils::DataTypeToSerialString(queryType).c_str()), return ge::GRAPH_FAILED);
    } else {
        OPS_ERR_IF((queryType != ge::DT_BF16),
        OPS_LOG_E(context_->opName, "Data type of query should be bf16, but is %s.",
            TypeUtils::DataTypeToSerialString(queryType).c_str()), return ge::GRAPH_FAILED);
    }

    // queryRope Dtype constant DT_BF16
    auto queryRopeType = context_->queryRope.desc->GetDataType();
    OPS_ERR_IF(queryRopeType != ge::DT_BF16,
        OPS_LOG_E(context_->opName, "data type of queryRope should be bf16, but is %s.",
        TypeUtils::DataTypeToSerialString(queryRopeType).c_str()), return ge::GRAPH_FAILED);

    // dequantScaleQNope Dtype constant DT_FLOAT
    if (!isV1Flag_ && isQuantCkvFlag_) {
        auto dequantScaleQNopeType = context_->dequantScaleQNope.desc->GetDataType();
        OPS_ERR_IF(dequantScaleQNopeType != ge::DT_FLOAT,
            OPS_LOG_E(context_->opName, "Data type of dequantScaleQNope should be float, but is %s.",
            TypeUtils::DataTypeToSerialString(dequantScaleQNopeType).c_str()), return ge::GRAPH_FAILED);
    }

    // optional input 量化场景参数均为float
    if (context_->dequantScaleX.desc != nullptr) {
        auto dequantScaleXType = context_->dequantScaleX.desc->GetDataType();
        OPS_ERR_IF(dequantScaleXType != ge::DT_FLOAT,
        OPS_LOG_E(context_->opName, "data type of dequantScaleXType should be float, but is %s.",
        TypeUtils::DataTypeToSerialString(dequantScaleXType).c_str()), return ge::GRAPH_FAILED);
    }

    if (context_->dequantScaleWDq.desc != nullptr) {
        auto dequantScaleWDqType = context_->dequantScaleWDq.desc->GetDataType();
        OPS_ERR_IF(dequantScaleWDqType != ge::DT_FLOAT,
        OPS_LOG_E(context_->opName, "data type of dequantScaleWDqType should be float, but is %s.",
        TypeUtils::DataTypeToSerialString(dequantScaleWDqType).c_str()), return ge::GRAPH_FAILED);
    }

    if (context_->dequantScaleWUqQr.desc != nullptr) {
        auto dequantScaleWUqQrType = context_->dequantScaleWUqQr.desc->GetDataType();
        OPS_ERR_IF(dequantScaleWUqQrType != ge::DT_FLOAT,
        OPS_LOG_E(context_->opName, "data type of dequantScaleWUqQrType should be float, but is %s.",
        TypeUtils::DataTypeToSerialString(dequantScaleWUqQrType).c_str()), return ge::GRAPH_FAILED);
    }

    if (context_->dequantScaleWDkvKr.desc != nullptr) {
        auto dequantScaleWDkvKrType = context_->dequantScaleWDkvKr.desc->GetDataType();
        OPS_ERR_IF(dequantScaleWDkvKrType != ge::DT_FLOAT,
        OPS_LOG_E(context_->opName, "data type of dequantScaleWDkvKrType should be float, but is %s.",
        TypeUtils::DataTypeToSerialString(dequantScaleWDkvKrType).c_str()), return ge::GRAPH_FAILED);
    }

    if (context_->quantScaleCkv.desc != nullptr) {
        auto quantScaleCkvType = context_->quantScaleCkv.desc->GetDataType();
        OPS_ERR_IF(quantScaleCkvType != ge::DT_FLOAT,
        OPS_LOG_E(context_->opName, "data type of quantScaleCkvType should be float, but is %s.",
        TypeUtils::DataTypeToSerialString(quantScaleCkvType).c_str()), return ge::GRAPH_FAILED);
    }

    if (context_->quantScaleCkr.desc != nullptr) {
        auto quantScaleCkrType = context_->quantScaleCkr.desc->GetDataType();
        OPS_ERR_IF(quantScaleCkrType != ge::DT_FLOAT,
        OPS_LOG_E(context_->opName, "data type of quantScaleCkrType should be float, but is %s.",
        TypeUtils::DataTypeToSerialString(quantScaleCkrType).c_str()), return ge::GRAPH_FAILED);
    }

    if (context_->smoothScalesCq.desc != nullptr) {
        auto smoothScalesCqType = context_->smoothScalesCq.desc->GetDataType();
        OPS_ERR_IF(smoothScalesCqType != ge::DT_FLOAT,
        OPS_LOG_E(context_->opName, "data type of smoothScalesCqType should be float, but is %s.",
        TypeUtils::DataTypeToSerialString(smoothScalesCqType).c_str()), return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MlaPrologTiling::CheckDimNum() const
{
    auto tokenXDimNum = context_->tokenX.shape->GetStorageShape().GetDimNum();
    OPS_ERR_IF(((tokenXDimNum != MLA_PROLOG_DIM_NUM_3) && (tokenXDimNum != MLA_PROLOG_DIM_NUM_2)),
        OPS_LOG_E(context_->opName, "tokenX dim num should be 2 or 3, but is %zu.", tokenXDimNum),
        return ge::GRAPH_FAILED);

    auto headSizeCqDimNum = context_->weightDq.shape->GetStorageShape().GetDimNum();
    OPS_ERR_IF((headSizeCqDimNum != MLA_PROLOG_DIM_NUM_4) && (headSizeCqDimNum != MLA_PROLOG_DIM_NUM_2), 
        OPS_LOG_E(context_->opName,
            "weightDq dim num should be 4([Hcq/16, He/16, 16, 16]) or 2([He, Hcq]), but is %lu.",
            headSizeCqDimNum),
        return ge::GRAPH_FAILED);

    auto weightUqQrDimNum = context_->weightUqQr.shape->GetStorageShape().GetDimNum();
    OPS_ERR_IF((weightUqQrDimNum != MLA_PROLOG_DIM_NUM_4) && ((weightUqQrDimNum != MLA_PROLOG_DIM_NUM_2)), 
        OPS_LOG_E(context_->opName,
            "weightUqQr dim num should be 4([N*(D+Dr)/16, Hcq/16, 16, 16]) or 2([Hcq, N*(D+Dr)]), but is %lu.",
            weightUqQrDimNum),
        return ge::GRAPH_FAILED);

    auto weightUkDimNum = context_->weightUk.shape->GetStorageShape().GetDimNum();
    OPS_ERR_IF((weightUkDimNum != MLA_PROLOG_DIM_NUM_3), 
        OPS_LOG_E(context_->opName, "weightUk dim num should be 3, but is %lu.", weightUkDimNum),
        return ge::GRAPH_FAILED);

    auto weightDkvKrDimNum = context_->weightDkvKr.shape->GetStorageShape().GetDimNum();
    OPS_ERR_IF((weightDkvKrDimNum != MLA_PROLOG_DIM_NUM_4) && (weightDkvKrDimNum != MLA_PROLOG_DIM_NUM_2), 
        OPS_LOG_E(context_->opName,
            "weightDkvKr dim num should be 4([(Hckv+Dr)/16, He/16, 16, 16]) or 2([He, Hckv+Dr]), but is %lu.",
            weightDkvKrDimNum),
        return ge::GRAPH_FAILED);

    auto rmsnormGammaCqDimNum = context_->rmsnormGammaCq.shape->GetStorageShape().GetDimNum();
    OPS_ERR_IF((rmsnormGammaCqDimNum != MLA_PROLOG_DIM_NUM_1), 
        OPS_LOG_E(context_->opName, "rmsnormGammaCq dim num should be 1, but is %lu.", rmsnormGammaCqDimNum),
        return ge::GRAPH_FAILED);

    auto rmsnormGammaCkvDimNum = context_->rmsnormGammaCkv.shape->GetStorageShape().GetDimNum();
    OPS_ERR_IF((rmsnormGammaCkvDimNum != MLA_PROLOG_DIM_NUM_1), 
        OPS_LOG_E(context_->opName, "rmsnormGammaCkv dim num should be 1, but is %lu.", rmsnormGammaCkvDimNum),
        return ge::GRAPH_FAILED);

    auto ropeSinDimNum = context_->ropeSin.shape->GetStorageShape().GetDimNum();
    OPS_ERR_IF(((ropeSinDimNum != MLA_PROLOG_DIM_NUM_3) && (ropeSinDimNum != MLA_PROLOG_DIM_NUM_2)),
        OPS_LOG_E(context_->opName, "ropeSin dim num should be 2 or 3, but is %zu.", ropeSinDimNum),
        return ge::GRAPH_FAILED);

    auto ropeCosDimNum = context_->ropeCos.shape->GetStorageShape().GetDimNum();
    OPS_ERR_IF(((ropeCosDimNum != MLA_PROLOG_DIM_NUM_3) && (ropeCosDimNum != MLA_PROLOG_DIM_NUM_2)),
        OPS_LOG_E(context_->opName, "ropeCos dim num should be 2 or 3, but is %zu.", ropeCosDimNum),
        return ge::GRAPH_FAILED);

    auto cacheIndexDimNum = context_->cacheIndex.shape->GetStorageShape().GetDimNum();
    OPS_ERR_IF(((cacheIndexDimNum != MLA_PROLOG_DIM_NUM_2) && (cacheIndexDimNum != MLA_PROLOG_DIM_NUM_1)),
        OPS_LOG_E(context_->opName, "cacheIndex dim num should be 1 or 2, but is %zu.", cacheIndexDimNum),
        return ge::GRAPH_FAILED);

    auto kvCacheDimNum = context_->kvCache.shape->GetStorageShape().GetDimNum();
    OPS_ERR_IF((kvCacheDimNum != MLA_PROLOG_DIM_NUM_4), 
        OPS_LOG_E(context_->opName, "kvCache dim num should be 4, but is %lu.", kvCacheDimNum),
        return ge::GRAPH_FAILED);

    auto krCacheDimNum = context_->krCache.shape->GetStorageShape().GetDimNum();
    OPS_ERR_IF((krCacheDimNum != MLA_PROLOG_DIM_NUM_4), 
        OPS_LOG_E(context_->opName, "krCache dim num should be 4, but is %lu.", krCacheDimNum),
        return ge::GRAPH_FAILED);

    auto queryDimNum = context_->query.shape->GetStorageShape().GetDimNum();
    OPS_ERR_IF(((queryDimNum != MLA_PROLOG_DIM_NUM_4) && (queryDimNum != MLA_PROLOG_DIM_NUM_3)),
        OPS_LOG_E(context_->opName, "query dim num should be 3 or 4, but is %zu.", queryDimNum),
        return ge::GRAPH_FAILED);

    auto queryRopeDimNum = context_->queryRope.shape->GetStorageShape().GetDimNum();
    OPS_ERR_IF(((queryRopeDimNum != MLA_PROLOG_DIM_NUM_4) && (queryRopeDimNum != MLA_PROLOG_DIM_NUM_3)), 
        OPS_LOG_E(context_->opName, "queryRope dim num should be 3 or 4, but is %zu.", queryRopeDimNum),
        return ge::GRAPH_FAILED);

    auto kvCacheOutDimNum = context_->kvCacheOut.shape->GetStorageShape().GetDimNum();
    OPS_ERR_IF((kvCacheOutDimNum != MLA_PROLOG_DIM_NUM_4), 
        OPS_LOG_E(context_->opName, "kvCacheOut dim num should be 4, but is %lu.", kvCacheOutDimNum),
        return ge::GRAPH_FAILED);

    auto krCacheOutDimNum = context_->krCacheOut.shape->GetStorageShape().GetDimNum();
    OPS_ERR_IF((krCacheOutDimNum != MLA_PROLOG_DIM_NUM_4), 
        OPS_LOG_E(context_->opName, "krCacheOut dim num should be 4, but is %lu.", krCacheOutDimNum),
        return ge::GRAPH_FAILED);

    if (!isV1Flag_ && isQuantCkvFlag_) {
        auto dequantScaleQNopeDimNum = context_->dequantScaleQNope.shape->GetStorageShape().GetDimNum();
        OPS_ERR_IF((dequantScaleQNopeDimNum != MLA_PROLOG_DIM_NUM_3), 
            OPS_LOG_E(context_->opName, "dequantScaleQNope dim num should be %u, but is %zu.", 
                MLA_PROLOG_DIM_NUM_3, dequantScaleQNopeDimNum),
                return ge::GRAPH_FAILED);
    }

    // BS合轴
    if (batchSeqFusedFlag_) {
        OPS_ERR_IF((tokenXDimNum != MLA_PROLOG_DIM_NUM_2 || ropeSinDimNum != MLA_PROLOG_DIM_NUM_2 ||
                    ropeCosDimNum != MLA_PROLOG_DIM_NUM_2 || cacheIndexDimNum != MLA_PROLOG_DIM_NUM_1 ||
                    queryDimNum != MLA_PROLOG_DIM_NUM_3 || queryRopeDimNum != MLA_PROLOG_DIM_NUM_3),
            OPS_LOG_E(context_->opName, "dim num of [tokenX, ropeSin, ropeCos, cacheIndex, query, queryRope] in TND mode should be [2, 2, 2, 1, 3, 3], but is [%lu, %lu, %lu, %lu, %lu, %lu].", 
            tokenXDimNum, ropeSinDimNum, ropeCosDimNum, cacheIndexDimNum, queryDimNum, queryRopeDimNum),
            return ge::GRAPH_FAILED);
    }

    // optional input
    if (context_->dequantScaleX.shape != nullptr) {
        auto dequantScaleXDimNum = context_->dequantScaleX.shape->GetStorageShape().GetDimNum();
        OPS_ERR_IF((dequantScaleXDimNum != MLA_PROLOG_DIM_NUM_2), 
            OPS_LOG_E(context_->opName, "dequantScaleX dim num should be 2, but is %lu.", dequantScaleXDimNum),
            return ge::GRAPH_FAILED);
    }
    if (context_->dequantScaleWDq.shape != nullptr) {
        auto dequantScaleWDqDimNum = context_->dequantScaleWDq.shape->GetStorageShape().GetDimNum();
        OPS_ERR_IF((dequantScaleWDqDimNum != MLA_PROLOG_DIM_NUM_2), 
            OPS_LOG_E(context_->opName, "dequantScaleWDq dim num should be 2, but is %lu.", dequantScaleWDqDimNum),
            return ge::GRAPH_FAILED);
    }
    if (context_->dequantScaleWUqQr.shape != nullptr) {
        auto dequantScaleWUqQrDimNum = context_->dequantScaleWUqQr.shape->GetStorageShape().GetDimNum();
        OPS_ERR_IF((dequantScaleWUqQrDimNum != MLA_PROLOG_DIM_NUM_2), 
            OPS_LOG_E(context_->opName, "dequantScaleWUqQr dim num should be 2, but is %lu.", dequantScaleWUqQrDimNum),
            return ge::GRAPH_FAILED);
    }
    if (context_->dequantScaleWDkvKr.shape != nullptr) {
        auto dequantScaleWDkvKrDimNum = context_->dequantScaleWDkvKr.shape->GetStorageShape().GetDimNum();
        OPS_ERR_IF((dequantScaleWDkvKrDimNum != MLA_PROLOG_DIM_NUM_2), 
            OPS_LOG_E(context_->opName, "dequantScaleWDkvKr dim num should be 2, but is %lu.", dequantScaleWDkvKrDimNum),
            return ge::GRAPH_FAILED);
    }
    if (context_->quantScaleCkv.shape != nullptr) {
        auto quantScaleCkvDimNum = context_->quantScaleCkv.shape->GetStorageShape().GetDimNum();
        OPS_ERR_IF((quantScaleCkvDimNum != MLA_PROLOG_DIM_NUM_2), 
            OPS_LOG_E(context_->opName, "quantScaleCkv dim num should be 2, but is %lu.", quantScaleCkvDimNum),
            return ge::GRAPH_FAILED);
    }
    if (context_->quantScaleCkr.shape != nullptr) {
        auto quantScaleCkrDimNum = context_->quantScaleCkr.shape->GetStorageShape().GetDimNum();
        OPS_ERR_IF((quantScaleCkrDimNum != MLA_PROLOG_DIM_NUM_2), 
            OPS_LOG_E(context_->opName, "quantScaleCkr dim num should be 2, but is %lu.", quantScaleCkrDimNum),
            return ge::GRAPH_FAILED);
    }
    if (context_->smoothScalesCq.shape != nullptr) {
        auto smoothScalesCqDimNum = context_->smoothScalesCq.shape->GetStorageShape().GetDimNum();
        OPS_ERR_IF((smoothScalesCqDimNum != MLA_PROLOG_DIM_NUM_2), 
            OPS_LOG_E(context_->opName, "smoothScalesCq dim num should be 2, but is %lu.", smoothScalesCqDimNum),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus OpsErrIfEmpty(const char *opName, const gert::Shape &shape, const std::string &&inputName) {
    OPS_ERR_IF(GetShapeSize(shape) == 0,
        OPS_LOG_E(opName, "%s is an empty tensor, please check your inputs!", inputName.c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MlaPrologTiling::PreventEmptyTensor() const {
    using StatusFunction = std::function<ge::graphStatus()>;

    std::vector<StatusFunction> PreventEmptyFuncs {
        std::bind(&OpsErrIfEmpty, context_->opName, context_->tokenX.shape->GetStorageShape(), "tokenX"),
        std::bind(&OpsErrIfEmpty, context_->opName, context_->weightDq.shape->GetStorageShape(), "weightDq"),
        std::bind(&OpsErrIfEmpty, context_->opName, context_->weightUqQr.shape->GetStorageShape(), "weightUqQr"),
        std::bind(&OpsErrIfEmpty, context_->opName, context_->weightUk.shape->GetStorageShape(), "weightUk"),
        std::bind(&OpsErrIfEmpty, context_->opName, context_->weightDkvKr.shape->GetStorageShape(), "weightDkvKr"),
        std::bind(&OpsErrIfEmpty, context_->opName, context_->rmsnormGammaCq.shape->GetStorageShape(), "rmsnormGammaCq"),
        std::bind(&OpsErrIfEmpty, context_->opName, context_->rmsnormGammaCkv.shape->GetStorageShape(), "rmsnormGammaCkv"),
        std::bind(&OpsErrIfEmpty, context_->opName, context_->ropeSin.shape->GetStorageShape(), "ropeSin"),
        std::bind(&OpsErrIfEmpty, context_->opName, context_->ropeCos.shape->GetStorageShape(), "ropeCos"),
        std::bind(&OpsErrIfEmpty, context_->opName, context_->cacheIndex.shape->GetStorageShape(), "cacheIndex"),
        std::bind(&OpsErrIfEmpty, context_->opName, context_->kvCache.shape->GetStorageShape(), "kvCache"),
        std::bind(&OpsErrIfEmpty, context_->opName, context_->krCache.shape->GetStorageShape(), "krCache")
    };

    for (const auto &func : PreventEmptyFuncs) {
        if (func() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MlaPrologTiling::CheckShape()
{
    auto tokenXDim0 = context_->tokenX.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
    auto tokenXDim1 = context_->tokenX.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
    if (batchSeqFusedFlag_) {   // TND
        constexpr int64_t MAX_T { 1024 * 1024 };
        OPS_ERR_IF(tokenXDim0 > MAX_T, 
            OPS_LOG_E(context_->opName, "T should not be greater than %ld, got %ld", MAX_T, tokenXDim0),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF((tokenXDim0 != tokenSize_) || (tokenXDim1 != headSizeX_), OPS_LOG_E(context_->opName, "shape of tokenX should be [%u, %u], but is [%ld, %ld].",
            tokenSize_, headSizeX_,  tokenXDim0, tokenXDim1), return ge::GRAPH_FAILED);
    } else {
        auto tokenXDim2 = context_->tokenX.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        constexpr uint32_t FIXED_HE { 7168 };
        OPS_ERR_IF(tokenXDim2 != FIXED_HE, OPS_LOG_E(context_->opName, "He supports 7168 only, got %ld", tokenXDim2),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            (tokenXDim0 != batchSize_) || (tokenXDim1 != seq1Size_) || (tokenXDim2 != headSizeX_), OPS_LOG_E(context_->opName, "shape of tokenX should be [%u, %u, %u], but is [%ld, %ld, %ld].",
            batchSize_, seq1Size_, headSizeX_,  tokenXDim0, tokenXDim1, tokenXDim2),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(tokenXDim0 > 65536,
            OPS_LOG_E(context_->opName, "B should not be greater than 65536, got %ld", tokenXDim0),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(tokenXDim1 > 16,
            OPS_LOG_E(context_->opName, "S should not be greater than 16, got %ld", tokenXDim1),
            return ge::GRAPH_FAILED);
    }

    auto headSizeCqDimNum = context_->weightDq.shape->GetStorageShape().GetDimNum();
    auto weightDqDim0 = context_->weightDq.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
    auto weightDqDim1 = context_->weightDq.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
    if (headSizeCqDimNum == MLA_PROLOG_DIM_NUM_2) {
        OPS_ERR_IF(
            (weightDqDim0 != headSizeX_) || (weightDqDim1 != headSizeCq_), OPS_LOG_E(context_->opName, "shape of weightDq should be [%u, %u], but is [%ld, %ld].",
                headSizeX_, headSizeCq_, weightDqDim0, weightDqDim1), return ge::GRAPH_FAILED);
    } else if (headSizeCqDimNum == MLA_PROLOG_DIM_NUM_4) {
        auto headSizeCqAxisSize = headSizeCq_ / weightDqAxisSize_;
        auto headSizeXAxisSize = headSizeX_ / fixAxisSize_;
        auto weightDqDim2 = context_->weightDq.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        auto weightDqDim3 = context_->weightDq.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_3);
        OPS_ERR_IF((weightDqDim0 != headSizeCqAxisSize) || (weightDqDim1 != headSizeXAxisSize) ||
            (weightDqDim2 != fixAxisSize_) || (weightDqDim3 != weightDqAxisSize_),
            OPS_LOG_E(context_->opName, "shape of weightDq should be [%u, %u, %u, %u], but is [%ld, %ld, %ld, %ld].",
                headSizeCqAxisSize, headSizeXAxisSize, fixAxisSize_, weightDqAxisSize_, weightDqDim0, weightDqDim1, 
                weightDqDim2, weightDqDim3), return ge::GRAPH_FAILED);
    } else {
        OPS_LOG_E(context_->opName, "Only support weightDq dim num (4, 2), actually is %lu", headSizeCqDimNum);
        return ge::GRAPH_FAILED;
    }

    auto weightUqQrDimNum = context_->weightUqQr.shape->GetStorageShape().GetDimNum();
    auto weightUqQrDim0 = context_->weightUqQr.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
    auto weightUqQrDim1 = context_->weightUqQr.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
    auto numHeadQcAndRope = numHeadSize_ * (dimHeadSizeQc_ + dimHeadRope_);
    if (weightUqQrDimNum == MLA_PROLOG_DIM_NUM_2) {
        OPS_ERR_IF(
            (weightUqQrDim0 != headSizeCq_) || (weightUqQrDim1 != numHeadQcAndRope), OPS_LOG_E(context_->opName, "shape of weightUqQr should be [%u, %u], but is [%ld, %ld].",
                headSizeCq_, numHeadQcAndRope, weightUqQrDim0, weightUqQrDim1), return ge::GRAPH_FAILED);
    } else if (weightUqQrDimNum == MLA_PROLOG_DIM_NUM_4) {
        auto headSizeCqAxisSize1 = headSizeCq_ / fixAxisSize_;
        auto weightUqQrDataType = context_->weightUqQr.desc->GetDataType();
        if (ge::GetSizeByDataType(weightUqQrDataType) == 0) {
            OPS_LOG_E(context_->opName, "weightUqQr datatype size is 0.");
            return ge::GRAPH_FAILED;
        }
        weightDqAxisSize_ = 32U / ge::GetSizeByDataType(weightUqQrDataType);
        auto numHeadQcAndRopeAxisSize = numHeadQcAndRope / weightDqAxisSize_;
        auto weightUqQrDim2 = context_->weightUqQr.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        auto weightUqQrDim3 = context_->weightUqQr.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_3);
        OPS_ERR_IF((weightUqQrDim0 != numHeadQcAndRopeAxisSize) || (weightUqQrDim1 != headSizeCqAxisSize1) ||
            (weightUqQrDim2 != fixAxisSize_) || (weightUqQrDim3 != weightDqAxisSize_),
            OPS_LOG_E(context_->opName, "shape of weightUqQr should be [%u, %u, %u, %u], but is [%ld, %ld, %ld, %ld].",
                numHeadQcAndRopeAxisSize, headSizeCqAxisSize1, fixAxisSize_, weightDqAxisSize_, weightUqQrDim0, weightUqQrDim1, 
                weightUqQrDim2, weightUqQrDim3), return ge::GRAPH_FAILED);
    } else {
        OPS_LOG_E(context_->opName, "Only support weightUqQr dim num (4, 2), actually is %lu", weightUqQrDimNum);
        return ge::GRAPH_FAILED;
    }

    auto weightUkDim0 = context_->weightUk.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
    auto weightUkDim1 = context_->weightUk.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
    auto weightUkDim2 = context_->weightUk.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
    switch (weightUkDim0) {
        case 1:     // 1: TP128
        case 2:     // 2: TP64
        case 4:     // 4: TP32
        case 8:     // 8: TP16
        case 16:    // 16: TP8
        case 32:    // 32: TP4
        case 64:    // 64: TP2
        case 128:   // 128: TP1
            break;
        default:
            OPS_LOG_E(context_->opName, "N supports 1, 2, 4, 8, 16, 32, 64, 128 only, got %ld", weightUkDim0);
            return ge::GRAPH_FAILED;
    }
    constexpr uint32_t FIXED_D { 128 };
    OPS_ERR_IF(weightUkDim1 != FIXED_D, OPS_LOG_E(context_->opName, "D supports 128 only, got %ld", weightUkDim1),
        return ge::GRAPH_FAILED);
    constexpr uint32_t FIXED_HCKV { 512 };
    OPS_ERR_IF(weightUkDim2 != FIXED_HCKV,
        OPS_LOG_E(context_->opName, "Hckv supports 512 only, got %ld", weightUkDim2),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        (weightUkDim0 != numHeadSize_) || (weightUkDim1 != dimHeadSizeQc_) || (weightUkDim2 != headSizeCkv_), OPS_LOG_E(context_->opName, "shape of weightUk should be [%u, %u, %u], but is [%ld, %ld, %ld].",
        numHeadSize_, dimHeadSizeQc_, headSizeCkv_,  weightUkDim0, weightUkDim1, weightUkDim2),
        return ge::GRAPH_FAILED);

    auto weightDkvKrDimNum = context_->weightDkvKr.shape->GetStorageShape().GetDimNum();
    auto weightDkvKrDim0 = context_->weightDkvKr.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
    auto weightDkvKrDim1 = context_->weightDkvKr.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
    if (weightDkvKrDimNum == MLA_PROLOG_DIM_NUM_2) {
        OPS_ERR_IF(
            (weightDkvKrDim0 != headSizeX_) || (weightDkvKrDim1 != (headSizeCkv_ + dimHeadRope_)), OPS_LOG_E(context_->opName, "shape of weightDkvKr should be [%u, %u], but is [%ld, %ld].",
                headSizeX_, (headSizeCkv_ + dimHeadRope_), weightDkvKrDim0, weightDkvKrDim1), return ge::GRAPH_FAILED);
    } else if (weightDkvKrDimNum == MLA_PROLOG_DIM_NUM_4) {
        auto headSizeXAxisSize1 = headSizeX_ / fixAxisSize_;
        auto weightDkvKrDataType = context_->weightDkvKr.desc->GetDataType();
        if (ge::GetSizeByDataType(weightDkvKrDataType) == 0) {
            OPS_LOG_E(context_->opName, "weightDkvKr datatype size is 0.");
            return ge::GRAPH_FAILED;
        }
        weightDkvKrAxisSize_ = 32U / ge::GetSizeByDataType(weightDkvKrDataType);
        auto ckvAndDrAxisSize = (headSizeCkv_ + dimHeadRope_) / weightDkvKrAxisSize_;
        auto weightDkvKrDim2 = context_->weightDkvKr.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        auto weightDkvKrDim3 = context_->weightDkvKr.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_3);
        OPS_ERR_IF((weightDkvKrDim0 != ckvAndDrAxisSize) || (weightDkvKrDim1 != headSizeXAxisSize1) ||
            (weightDkvKrDim2 != fixAxisSize_) || (weightDkvKrDim3 != weightDkvKrAxisSize_),
            OPS_LOG_E(context_->opName, "shape of weightDkvKr should be [%u, %u, %u, %u], but is [%ld, %ld, %ld, %ld].",
                ckvAndDrAxisSize, headSizeXAxisSize1, fixAxisSize_, weightDkvKrAxisSize_, weightDkvKrDim0, weightDkvKrDim1, 
                weightDkvKrDim2, weightDkvKrDim3), return ge::GRAPH_FAILED);
    } else {
        OPS_LOG_E(context_->opName, "Only support weightDkvKr dim num (4, 2), actually is %lu", weightDkvKrDimNum);
        return ge::GRAPH_FAILED;
    }

    auto rmsnormGammaCqDim0 = context_->rmsnormGammaCq.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
    constexpr uint32_t FIXED_HCQ { 1536 };
    OPS_ERR_IF(rmsnormGammaCqDim0 != FIXED_HCQ, OPS_LOG_E(context_->opName, "Hcq supports 1536 only, got %ld", rmsnormGammaCqDim0),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF((rmsnormGammaCqDim0 != headSizeCq_), OPS_LOG_E(context_->opName, "shape of rmsnormGammaCq should be [%u], but is [%ld].",
        headSizeCq_, rmsnormGammaCqDim0),
        return ge::GRAPH_FAILED);

    auto rmsnormGammaCkvDim0 = context_->rmsnormGammaCkv.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
    OPS_ERR_IF((rmsnormGammaCkvDim0 != headSizeCkv_), OPS_LOG_E(context_->opName, "shape of rmsnormGammaCkv should be [%u], but is [%ld].",
        headSizeCkv_, rmsnormGammaCkvDim0),
        return ge::GRAPH_FAILED);

    auto ropeSinDim0 = context_->ropeSin.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
    auto ropeSinDim1 = context_->ropeSin.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
    constexpr long int FIXED_DR { 64 };
    if (batchSeqFusedFlag_) {
        OPS_ERR_IF((ropeSinDim0 != tokenSize_) || (ropeSinDim1 != dimHeadRope_), OPS_LOG_E(context_->opName, "shape of ropeSin should be [%u, %u], but is [%ld, %ld].",
            tokenSize_, dimHeadRope_, ropeSinDim0, ropeSinDim1), return ge::GRAPH_FAILED);
    } else {
        auto ropeSinDim2 = context_->ropeSin.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        OPS_ERR_IF(ropeSinDim2 != FIXED_DR,
            OPS_LOG_E(context_->opName, "Dr supports 64 only, got %ld",
                ropeSinDim2),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            (ropeSinDim0 != batchSize_) || (ropeSinDim1 != seq1Size_) || (ropeSinDim2 != dimHeadRope_), OPS_LOG_E(context_->opName, "shape of ropeSin should be [%u, %u, %u], but is [%ld, %ld, %ld].",
            batchSize_, seq1Size_, dimHeadRope_, ropeSinDim0, ropeSinDim1, ropeSinDim2),
            return ge::GRAPH_FAILED);
    }

    auto ropeCosDim0 = context_->ropeCos.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
    auto ropeCosDim1 = context_->ropeCos.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
    if (batchSeqFusedFlag_) {
        OPS_ERR_IF((ropeCosDim0 != tokenSize_) || (ropeCosDim1 != dimHeadRope_), OPS_LOG_E(context_->opName, "shape of ropeCos should be [%u, %u], but is [%ld, %ld].",
            tokenSize_, dimHeadRope_, ropeCosDim0, ropeCosDim1), return ge::GRAPH_FAILED);
    } else {
        auto ropeCosDim2 = context_->ropeCos.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        OPS_ERR_IF(ropeCosDim2 != FIXED_DR,
            OPS_LOG_E(context_->opName, "Dr supports 64 only, got %ld",
                ropeCosDim2),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF((ropeCosDim0 != batchSize_) || (ropeCosDim1 != seq1Size_) || (ropeCosDim2 != dimHeadRope_), OPS_LOG_E(context_->opName, "shape of ropeCos should be [%u, %u, %u], but is [%ld, %ld, %ld].",
            batchSize_, seq1Size_, dimHeadRope_, ropeCosDim0, ropeCosDim1, ropeCosDim2),
            return ge::GRAPH_FAILED);
    }

    auto cacheIndexDim0 = context_->cacheIndex.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
    if (batchSeqFusedFlag_) {
        OPS_ERR_IF((cacheIndexDim0 != tokenSize_), OPS_LOG_E(context_->opName, "shape of cacheIndex should be [%u], but is [%ld].",
            tokenSize_, cacheIndexDim0), return ge::GRAPH_FAILED);
    } else {
        auto cacheIndexDim1 = context_->cacheIndex.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        OPS_ERR_IF((cacheIndexDim0 != batchSize_) || (cacheIndexDim1 != seq1Size_), OPS_LOG_E(context_->opName, "shape of cacheIndex should be [%u, %u], but is [%ld, %ld].",
            batchSize_, seq1Size_, cacheIndexDim0, cacheIndexDim1),
            return ge::GRAPH_FAILED);
    }

    auto cacheMode = std::string(context_->cacheMode);
    if (cacheMode == "BNSD") {
        cacheMode_ = CACHE_MODE_BNSD;
        // kvCache : [B, Nkv, Skv, Hckv] -> [batchSize_, numHeadKvSize_, seq2Size_, headSizeCkv_]
        // krCache : [B, Nkv, Skv, Dr] ->  [batchSize_, numHeadKvSize_, seq2Size_, dimHeadRope_]
        numHeadKvSize_ = context_->kvCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        seq2Size_ = context_->kvCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);

        auto kvCacheDim0 = context_->kvCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
        auto kvCacheDim1 = context_->kvCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        auto kvCacheDim2 = context_->kvCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        auto kvCacheDim3 = context_->kvCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_3);
        OPS_ERR_IF((kvCacheDim0 != batchSize_) || (kvCacheDim1 != numHeadKvSize_) ||
            (kvCacheDim2 != seq2Size_) || (kvCacheDim3 != headSizeCkv_), OPS_LOG_E(context_->opName, "shape of kvCache should be [%u, %u, %u, %u], but is [%ld, %ld, %ld, %ld].",
            batchSize_, numHeadKvSize_, seq2Size_, headSizeCkv_, kvCacheDim0, kvCacheDim1, kvCacheDim2, kvCacheDim3),
            return ge::GRAPH_FAILED);
    
        auto krCacheDim0 = context_->krCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
        auto krCacheDim1 = context_->krCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        auto krCacheDim2 = context_->krCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        auto krCacheDim3 = context_->krCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_3);
        OPS_ERR_IF((krCacheDim0 != batchSize_) || (krCacheDim1 != numHeadKvSize_) ||
            (krCacheDim2 != seq2Size_) || (krCacheDim3 != dimHeadRope_), OPS_LOG_E(context_->opName, "shape of krCache should be [%u, %u, %u, %u], but is [%ld, %ld, %ld, %ld].",
            batchSize_, numHeadKvSize_, seq2Size_, dimHeadRope_, krCacheDim0, krCacheDim1, krCacheDim2, krCacheDim3),
            return ge::GRAPH_FAILED);
    
        auto kvCacheOutDim0 = context_->kvCacheOut.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
        auto kvCacheOutDim1 = context_->kvCacheOut.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        auto kvCacheOutDim2 = context_->kvCacheOut.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        auto kvCacheOutDim3 = context_->kvCacheOut.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_3);
        OPS_ERR_IF((kvCacheOutDim0 != batchSize_) || (kvCacheOutDim1 != numHeadKvSize_) ||
            (kvCacheOutDim2 != seq2Size_) || (kvCacheOutDim3 != headSizeCkv_), OPS_LOG_E(context_->opName, "shape of kvCacheOut should be [%u, %u, %u, %u], but is [%ld, %ld, %ld, %ld].",
            batchSize_, numHeadKvSize_, seq2Size_, headSizeCkv_, kvCacheOutDim0, kvCacheOutDim1, kvCacheOutDim2, kvCacheOutDim3),
            return ge::GRAPH_FAILED);

        auto krCacheOutDim0 = context_->krCacheOut.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
        auto krCacheOutDim1 = context_->krCacheOut.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        auto krCacheOutDim2 = context_->krCacheOut.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        auto krCacheOutDim3 = context_->krCacheOut.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_3);
        OPS_ERR_IF((krCacheOutDim0 != batchSize_) || (krCacheOutDim1 != numHeadKvSize_) ||
            (krCacheOutDim2 != seq2Size_) || (krCacheOutDim3 != dimHeadRope_), OPS_LOG_E(context_->opName, "shape of krCacheOut should be [%u, %u, %u, %u], but is [%ld, %ld, %ld, %ld].",
            batchSize_, numHeadKvSize_, seq2Size_, dimHeadRope_, krCacheOutDim0, krCacheOutDim1, krCacheOutDim2, krCacheOutDim3),
            return ge::GRAPH_FAILED);
    } else {
        auto kvCacheDim0 = context_->kvCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
        auto kvCacheDim1 = context_->kvCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        auto kvCacheDim2 = context_->kvCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        auto kvCacheDim3 = context_->kvCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_3);
        OPS_ERR_IF(kvCacheDim1 != 16 && kvCacheDim1 != 128,
            OPS_LOG_E(context_->opName, "blocksize supports 16 or 128 only, got %ld", kvCacheDim1),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(kvCacheDim2 != 1,
            OPS_LOG_E(context_->opName, "Nkv supports 1 only, got %ld", kvCacheDim2),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF((kvCacheDim0 != blockNum_) || (kvCacheDim1 != blockSize_) ||
            (kvCacheDim2 != numHeadKvSize_) || (kvCacheDim3 != headSizeCkv_), OPS_LOG_E(context_->opName, "shape of kvCache should be [%u, %u, %u, %u], but is [%ld, %ld, %ld, %ld].",
            blockNum_, blockSize_, numHeadKvSize_, headSizeCkv_, kvCacheDim0, kvCacheDim1, kvCacheDim2, kvCacheDim3),
            return ge::GRAPH_FAILED);
    
        auto krCacheDim0 = context_->krCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
        auto krCacheDim1 = context_->krCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        auto krCacheDim2 = context_->krCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        auto krCacheDim3 = context_->krCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_3);
        OPS_ERR_IF((krCacheDim0 != blockNum_) || (krCacheDim1 != blockSize_) ||
            (krCacheDim2 != numHeadKvSize_) || (krCacheDim3 != dimHeadRope_), OPS_LOG_E(context_->opName, "shape of krCache should be [%u, %u, %u, %u], but is [%ld, %ld, %ld, %ld].",
            blockNum_, blockSize_, numHeadKvSize_, dimHeadRope_, krCacheDim0, krCacheDim1, krCacheDim2, krCacheDim3),
            return ge::GRAPH_FAILED);
    
        auto kvCacheOutDim0 = context_->kvCacheOut.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
        auto kvCacheOutDim1 = context_->kvCacheOut.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        auto kvCacheOutDim2 = context_->kvCacheOut.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        auto kvCacheOutDim3 = context_->kvCacheOut.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_3);
        OPS_ERR_IF((kvCacheOutDim0 != blockNum_) || (kvCacheOutDim1 != blockSize_) ||
            (kvCacheOutDim2 != numHeadKvSize_) || (kvCacheOutDim3 != headSizeCkv_), OPS_LOG_E(context_->opName, "shape of kvCacheOut should be [%u, %u, %u, %u], but is [%ld, %ld, %ld, %ld].",
            blockNum_, blockSize_, numHeadKvSize_, headSizeCkv_, kvCacheOutDim0, kvCacheOutDim1, kvCacheOutDim2, kvCacheOutDim3),
            return ge::GRAPH_FAILED);

        auto krCacheOutDim0 = context_->krCacheOut.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
        auto krCacheOutDim1 = context_->krCacheOut.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        auto krCacheOutDim2 = context_->krCacheOut.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        auto krCacheOutDim3 = context_->krCacheOut.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_3);
        OPS_ERR_IF((krCacheOutDim0 != blockNum_) || (krCacheOutDim1 != blockSize_) ||
            (krCacheOutDim2 != numHeadKvSize_) || (krCacheOutDim3 != dimHeadRope_), OPS_LOG_E(context_->opName, "shape of krCacheOut should be [%u, %u, %u, %u], but is [%ld, %ld, %ld, %ld].",
            blockNum_, blockSize_, numHeadKvSize_, dimHeadRope_, krCacheOutDim0, krCacheOutDim1, krCacheOutDim2, krCacheOutDim3),
            return ge::GRAPH_FAILED);
    }

    if (batchSeqFusedFlag_) {
        auto queryDim0 = context_->query.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
        auto queryDim1 = context_->query.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        auto queryDim2 = context_->query.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        OPS_ERR_IF((queryDim0 != tokenSize_) || (queryDim1 != numHeadSize_) || (queryDim2 != headSizeCkv_),  OPS_LOG_E(context_->opName, "shape of query should be [%u, %u, %u], but is [%ld, %ld, %ld].",
            tokenSize_, numHeadSize_, headSizeCkv_, queryDim0, queryDim1, queryDim2),
            return ge::GRAPH_FAILED);
    } else {
        auto queryDim0 = context_->query.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
        auto queryDim1 = context_->query.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        auto queryDim2 = context_->query.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        auto queryDim3 = context_->query.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_3);
        OPS_ERR_IF((queryDim0 != batchSize_) || (queryDim1 != seq1Size_) ||
            (queryDim2 != numHeadSize_) || (queryDim3 != headSizeCkv_), OPS_LOG_E(context_->opName, "shape of query should be [%u, %u, %u, %u], but is [%ld, %ld, %ld, %ld].",
            batchSize_, seq1Size_, numHeadSize_, headSizeCkv_, queryDim0, queryDim1, queryDim2, queryDim3),
            return ge::GRAPH_FAILED);
    }

    if (batchSeqFusedFlag_) {
        auto queryRopeDim0 = context_->queryRope.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
        auto queryRopeDim1 = context_->queryRope.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        auto queryRopeDim2 = context_->queryRope.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        OPS_ERR_IF((queryRopeDim0 != tokenSize_) || (queryRopeDim1 != numHeadSize_) || (queryRopeDim2 != dimHeadRope_), OPS_LOG_E(context_->opName, "shape of queryRope should be [%u, %u, %u], but is [%ld, %ld, %ld].",
            tokenSize_, numHeadSize_, dimHeadRope_, queryRopeDim0, queryRopeDim1, queryRopeDim2),
            return ge::GRAPH_FAILED);
    } else {
        auto queryRopeDim0 = context_->queryRope.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
        auto queryRopeDim1 = context_->queryRope.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        auto queryRopeDim2 = context_->queryRope.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        auto queryRopeDim3 = context_->queryRope.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_3);
        OPS_ERR_IF((queryRopeDim0 != batchSize_) || (queryRopeDim1 != seq1Size_) ||
            (queryRopeDim2 != numHeadSize_) || (queryRopeDim3 != dimHeadRope_), OPS_LOG_E(context_->opName, "shape of queryRope should be [%u, %u, %u, %u], but is [%ld, %ld, %ld, %ld].",
            batchSize_, seq1Size_, numHeadSize_, dimHeadRope_, queryRopeDim0, queryRopeDim1, queryRopeDim2, queryRopeDim3),
            return ge::GRAPH_FAILED);
    }

    if (!isV1Flag_ && isQuantCkvFlag_) {
        auto dequantScaleQNopeShape = context_->dequantScaleQNope.shape;
        auto dequantScaleQNopeDim0 = dequantScaleQNopeShape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
        auto dequantScaleQNopeDim1 = dequantScaleQNopeShape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        auto dequantScaleQNopeDim2 = dequantScaleQNopeShape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        OPS_ERR_IF(((dequantScaleQNopeDim0 != tokenSize_) || (dequantScaleQNopeDim1 != weightUkDim0) ||
            (dequantScaleQNopeDim2 != MLA_PROLOG_SHAPE_NUM_1)),
            OPS_LOG_E(context_->opName, "shape of dequantScaleQNope should be [%u, %ld, %u], but is [%ld, %ld, %ld].",
                tokenSize_, weightUkDim0, MLA_PROLOG_SHAPE_NUM_1,
                dequantScaleQNopeDim0, dequantScaleQNopeDim0, dequantScaleQNopeDim2),
                return ge::GRAPH_FAILED);
    }

    // optional input
    if (context_->dequantScaleX.desc != nullptr && context_->dequantScaleX.shape != nullptr) {
        auto dequantScaleXDim0 = context_->dequantScaleX.shape->GetStorageShape().GetDim(0);
        auto dequantScaleXDim1 = context_->dequantScaleX.shape->GetStorageShape().GetDim(1);
        OPS_ERR_IF((dequantScaleXDim0 != tokenSize_) || (dequantScaleXDim1 != MLA_PROLOG_SHAPE_NUM_1), OPS_LOG_E(context_->opName, "shape of dequantScaleX should be [%u, %u], but is [%ld, %ld].",
                tokenSize_, MLA_PROLOG_SHAPE_NUM_1, dequantScaleXDim0, dequantScaleXDim1), return ge::GRAPH_FAILED);
    }

    if (context_->dequantScaleWDq.desc != nullptr && context_->dequantScaleWDq.shape != nullptr) {
        auto dequantScaleWDqDim0 = context_->dequantScaleWDq.shape->GetStorageShape().GetDim(0);
        auto dequantScaleWDqDim1 = context_->dequantScaleWDq.shape->GetStorageShape().GetDim(1);
        OPS_ERR_IF((dequantScaleWDqDim0 != MLA_PROLOG_SHAPE_NUM_1) || (dequantScaleWDqDim1 != headSizeCq_), OPS_LOG_E(context_->opName, "shape of dequantScaleWDq should be [%u, %u], but is [%ld, %ld].",
                MLA_PROLOG_SHAPE_NUM_1, headSizeCq_, dequantScaleWDqDim0, dequantScaleWDqDim1), return ge::GRAPH_FAILED);
    }

    if (context_->dequantScaleWUqQr.desc != nullptr && context_->dequantScaleWUqQr.shape != nullptr) {
        auto dequantScaleWUqQrDim0 = context_->dequantScaleWUqQr.shape->GetStorageShape().GetDim(0);
        auto dequantScaleWUqQrDim1 = context_->dequantScaleWUqQr.shape->GetStorageShape().GetDim(1);
        OPS_ERR_IF((dequantScaleWUqQrDim0 != MLA_PROLOG_SHAPE_NUM_1) || (dequantScaleWUqQrDim1 != numHeadQcAndRope), OPS_LOG_E(context_->opName, "shape of dequantScaleWUqQr should be [%u, %u], but is [%ld, %ld].",
                MLA_PROLOG_SHAPE_NUM_1, numHeadQcAndRope, dequantScaleWUqQrDim0, dequantScaleWUqQrDim1), return ge::GRAPH_FAILED);
    }

    if (context_->dequantScaleWDkvKr.desc != nullptr && context_->dequantScaleWDkvKr.shape != nullptr) {
        auto dequantScaleWDkvKrDim0 = context_->dequantScaleWDkvKr.shape->GetStorageShape().GetDim(0);
        auto dequantScaleWDkvKrDim1 = context_->dequantScaleWDkvKr.shape->GetStorageShape().GetDim(1);
        OPS_ERR_IF((dequantScaleWDkvKrDim0 != MLA_PROLOG_SHAPE_NUM_1) || (dequantScaleWDkvKrDim1 != (headSizeCkv_ + dimHeadRope_)), OPS_LOG_E(context_->opName, "shape of dequantScaleWDkvKr should be [%u, %u], but is [%ld, %ld].",
                MLA_PROLOG_SHAPE_NUM_1, (headSizeCkv_ + dimHeadRope_), dequantScaleWDkvKrDim0, dequantScaleWDkvKrDim1), return ge::GRAPH_FAILED);
    }

    if (context_->quantScaleCkv.desc != nullptr && context_->quantScaleCkv.shape != nullptr) {
        auto quantScaleCkvDim0 = context_->quantScaleCkv.shape->GetStorageShape().GetDim(0);
        auto quantScaleCkvDim1 = context_->quantScaleCkv.shape->GetStorageShape().GetDim(1);
        OPS_ERR_IF((quantScaleCkvDim0 != MLA_PROLOG_SHAPE_NUM_1) || (quantScaleCkvDim1 != headSizeCkv_), OPS_LOG_E(context_->opName, "shape of quantScaleCkv should be [%u, %u], but is [%ld, %ld].",
                MLA_PROLOG_SHAPE_NUM_1, headSizeCkv_, quantScaleCkvDim0, quantScaleCkvDim1), return ge::GRAPH_FAILED);
    }

    if (context_->quantScaleCkr.desc != nullptr && context_->quantScaleCkr.shape != nullptr) {
        auto quantScaleCkrDim0 = context_->quantScaleCkr.shape->GetStorageShape().GetDim(0);
        auto quantScaleCkrDim1 = context_->quantScaleCkr.shape->GetStorageShape().GetDim(1);
        OPS_ERR_IF((quantScaleCkrDim0 != MLA_PROLOG_SHAPE_NUM_1) || (quantScaleCkrDim1 != dimHeadRope_), OPS_LOG_E(context_->opName, "shape of quantScaleCkr should be [%u, %u], but is [%ld, %ld].",
                MLA_PROLOG_SHAPE_NUM_1, dimHeadRope_, quantScaleCkrDim0, quantScaleCkrDim1), return ge::GRAPH_FAILED);
    }

    if (context_->smoothScalesCq.desc != nullptr && context_->smoothScalesCq.shape != nullptr) {
        auto smoothScalesCqDim0 = context_->smoothScalesCq.shape->GetStorageShape().GetDim(0);
        auto smoothScalesCqDim1 = context_->smoothScalesCq.shape->GetStorageShape().GetDim(1);
        OPS_ERR_IF((smoothScalesCqDim0 != MLA_PROLOG_SHAPE_NUM_1) || (smoothScalesCqDim1 != headSizeCq_), OPS_LOG_E(context_->opName, "shape of smoothScalesCq should be [%u, %u], but is [%ld, %ld].",
                MLA_PROLOG_SHAPE_NUM_1, headSizeCq_, smoothScalesCqDim0, smoothScalesCqDim1), return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MlaPrologTiling::ProcessBaseInputs()
{
    // tokenX : [B, S, He] -> [batchSize_, seq1Size_, headSizeX_], int8/bf16
    // tokenX : [T, He] -> [TokenSize, headSizeX_], int8/bf16
    if (batchSeqFusedFlag_) {
        tokenSize_ = context_->tokenX.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
        headSizeX_ = context_->tokenX.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        batchSize_ = context_->kvCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);  // BS合轴场景，batch取kv第一个维度
    } else {
        batchSize_ = context_->tokenX.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
        seq1Size_ = context_->tokenX.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        headSizeX_ = context_->tokenX.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
        tokenSize_ = batchSize_ * seq1Size_;
    }
    auto headSizeCqNimNum = context_->weightDq.shape->GetStorageShape().GetDimNum();
    if (headSizeCqNimNum == MLA_PROLOG_DIM_NUM_4) {
        // weightDq INT8: weightDqAxisSize_=32  BF16: weightDqAxisSize_=16
        weightDqAxisSize_ = 32U / ge::GetSizeByDataType(context_->weightDq.desc->GetDataType());
        // weightDq : [He, Hcq] -> [Hcq / 16, He / 16, 16, 16] || [Hcq / 32, He / 16, 16, 32]
        headSizeCq_ = weightDqAxisSize_ * context_->weightDq.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
    } else if (headSizeCqNimNum == MLA_PROLOG_DIM_NUM_2) {
        // weightDq : [He, Hcq] -> [He, Hcq]
        headSizeCq_ = context_->weightDq.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
    } else {
        OPS_LOG_E(context_->opName, "Only support weightDq dim num (4, 2), actually is %lu", headSizeCqNimNum);
        return ge::GRAPH_FAILED;
    }

    // weightUk : [N, D, Hckv] -> [numHeadSize_, dimHeadSizeQc_, headSizeCkv_]
    numHeadSize_ = context_->weightUk.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
    dimHeadSizeQc_ = context_->weightUk.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
    headSizeCkv_ = context_->weightUk.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);

    // weightUqQr : [Hcq, N * (D + Dr)] -> [headSizeCq_, numHeadSize_, N * (dimHeadSizeQc_ + dimHeadRope_)];
    // -> [(dimHeadSizeQc_ + dimHeadRope_) / 16, headSizeCq_ / 16, 16, 16] || [(dimHeadSizeQc_ + dimHeadRope_) / 32, headSizeCq_ / 16, 16, 32];
    headSizeQc_ = dimHeadSizeQc_ * numHeadSize_;

    // weightDkvKr : [He, Hckv + Dr] -> [headSizeX_, headSizeCkv_ + dimHeadRope_];

    // ropeSin/ropeCos BF16 : [B, S, Dr] -> [batchSize_, seq1Size_, dimHeadRope_];
    // ropeSin/ropeCos INT8 : [T, Dr] -> [TokenSize, dimHeadRope_]
    if (batchSeqFusedFlag_) {
        dimHeadRope_ = context_->ropeCos.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
    } else {
        dimHeadRope_ = context_->ropeCos.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
    }
    headSizeKr_ = dimHeadRope_;
    headSizeQr_ = dimHeadRope_ * numHeadSize_;

    // cacheIndex : [B, S] -> [batchSize_, seq1Size_]
    OPS_ERR_IF((headSizeCq_ == 0) || (headSizeCkv_ == 0), 
        OPS_LOG_E(context_->opName, "headSizeCq(%u) and headSizeCq(%u) should not be 0", headSizeCq_, headSizeCkv_),
        return ge::GRAPH_FAILED);
    reciprocalCq_ = 1.0f / (headSizeCq_);
    epsilonCq_ = *context_->rmsNormEspilonCq;
    reciprocalCkv_ = 1.0f / (headSizeCkv_);
    epsilonCkv_ = *context_->rmsNormEspilonCkv;

    auto cacheMode = std::string(context_->cacheMode);
    if (cacheMode == "PA_BSND") {
        cacheMode_ = CACHE_MODE_PA_BSND;
        // kvCache : [B, Nkv, Skv, Hckv] -> [blockNum_, blockSize_, numHeadKvSize_, headSizeCkv_]
        // krCache : [B, Nkv, Skv, Dr] -> [blockNum_, blockSize_, numHeadKvSize_, dimHeadRope_]
        blockNum_ = context_->kvCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
        blockSize_ = context_->kvCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        numHeadKvSize_ = context_->kvCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
    } else if (cacheMode == "PA_NZ") {
        cacheMode_ = CACHE_MODE_PA_NZ;
        // kvCache : [B, Nkv, Skv, Hckv] -> [blockNum_, blockSize_, numHeadKvSize_, headSizeCkv_]
        // krCache : [B, Nkv, Skv, Dr] -> [blockNum_, blockSize_, numHeadKvSize_, dimHeadRope_]
        blockNum_ = context_->kvCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_0);
        blockSize_ = context_->kvCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_1);
        numHeadKvSize_ = context_->kvCache.shape->GetStorageShape().GetDim(MLA_PROLOG_DIM_INDEX_2);
    } else {
        OPS_LOG_E(context_->opName, "Only support cacheMode (PA_BSND, PA_NZ), actually is %s", cacheMode.c_str());
        return ge::GRAPH_FAILED;
    }

    stepBatchSize_ = std::min(128U, tokenSize_);
    if (dimHeadSizeQc_ == 128) {
        stepNumHeadDequant_ = std::min(64U, numHeadSize_);
    } else {
        stepNumHeadDequant_ = std::min(16U, numHeadSize_);
    }
    vectorBlockNum_ = std::min(stepBatchSize_, aivNum_);

    // 算力分组开关，仅当半量化场景，BS=1，G=8时，可用核数大于等于16时，进入分支
    if (qcQrPerTokenQuant_ && tokenSize_ == 1 && numHeadSize_ == 8 && 
            aivNum_ >= 32 && aicNum_ >= 16) {
        enableGroupComputeOpt_ = true;
        aivNum_ = 32;
        aicNum_ = 16;
    } else if (context_->weightUqQr.desc->GetDataType() == ge::DT_INT8 && numHeadSize_ >= 8U) {
        // N大于等于8时通过切N处理mm3，mm4之后的操作例如Rope，DynamicQuant等经测试会有性能收益
        enableDequantOpt_ = true;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MlaPrologTiling::FillTiling()
{
    baseParams_->set_batchSize(batchSize_);
    baseParams_->set_stepBatchSize(stepBatchSize_);
    baseParams_->set_stepNumHeadDequant(stepNumHeadDequant_);
    baseParams_->set_ubBufferSize(ubBufferSize_);
    baseParams_->set_tokenSize(tokenSize_);
    baseParams_->set_seq1Size(seq1Size_);
    baseParams_->set_seq2Size(seq2Size_);
    baseParams_->set_headSizeX(headSizeX_);
    baseParams_->set_headSizeCq(headSizeCq_);
    baseParams_->set_headSizeCkv(headSizeCkv_);
    baseParams_->set_headSizeQc(headSizeQc_);
    baseParams_->set_headSizeQr(headSizeQr_);
    baseParams_->set_headSizeKr(headSizeKr_);
    baseParams_->set_numHeadSize(numHeadSize_);
    baseParams_->set_numHeadKvSize(numHeadKvSize_);
    baseParams_->set_dimHeadSizeQc(dimHeadSizeQc_);
    baseParams_->set_dimHeadRope(dimHeadRope_);
    baseParams_->set_blockNum(blockNum_);
    baseParams_->set_blockSize(blockSize_);
    baseParams_->set_mm1BlockNum(mm1BlockNum_);
    baseParams_->set_mm2BlockNum(mm2BlockNum_);
    baseParams_->set_mm3BlockNum(mm3BlockNum_);
    baseParams_->set_mm4BlockNum(mm4BlockNum_);
    baseParams_->set_mm1SingleCoreN(singlecoreHeadSizeCq_);
    baseParams_->set_mm2SingleCoreN(singlecoreHeadSizeCkvKr_);
    baseParams_->set_mm3SingleCoreN(singlecoreHeadSizeQcQr_);
    baseParams_->set_mm4SingleCoreBatch(singlecoreNumHeadSize_);
    baseParams_->set_vectorBlockNum(vectorBlockNum_);
    baseParams_->set_reciprocalCq(reciprocalCq_);
    baseParams_->set_epsilonCq(epsilonCq_);
    baseParams_->set_reciprocalCkv(reciprocalCkv_);
    baseParams_->set_epsilonCkv(epsilonCkv_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MlaPrologTiling::CalcWorkSpace()
{
    workspaceSize_ = libapiSize_;
    if (context_->tokenX.desc->GetDataType() == ge::DT_INT8) {
        workspaceSize_ += static_cast<size_t>(stepBatchSize_) * static_cast<size_t>(headSizeCq_) *
            static_cast<size_t>(NUM_BYTES_INT32);
        workspaceSize_ += static_cast<size_t>(stepBatchSize_) * static_cast<size_t>(headSizeCq_) *
            static_cast<size_t>(NUM_BYTES_BF16);
        workspaceSize_ += static_cast<size_t>(stepBatchSize_) * static_cast<size_t>(headSizeCkv_ + dimHeadRope_) *
            static_cast<size_t>(NUM_BYTES_INT32);
        if (kvCacheQuantFlag_) {
            // 全量化场景mmQnRes输出到workspace, B, S1, N, Hckv, BF16
            workspaceSize_ += static_cast<size_t>(stepBatchSize_) * static_cast<size_t>(numHeadSize_) * 
                static_cast<size_t>(headSizeCkv_) * static_cast<size_t>(NUM_BYTES_BF16);
        }
    } else {
        workspaceSize_ += static_cast<size_t>(stepBatchSize_) * static_cast<size_t>(headSizeCq_) *
            static_cast<size_t>(NUM_BYTES_BF16) * static_cast<size_t>(2);        // 2: double
        workspaceSize_ += static_cast<size_t>(stepBatchSize_) * static_cast<size_t>(headSizeCkv_ + dimHeadRope_) *
            static_cast<size_t>(NUM_BYTES_BF16);
    }
    workspaceSize_ += static_cast<size_t>(stepBatchSize_) * static_cast<size_t>(headSizeQc_ + headSizeQr_) *
        static_cast<size_t>(NUM_BYTES_INT32);
    workspaceSize_ += static_cast<size_t>(stepBatchSize_) * static_cast<size_t>(numHeadSize_) * 
        static_cast<size_t>(dimHeadSizeQc_) * static_cast<size_t>(NUM_BYTES_BF16);

    if (enableGroupComputeOpt_ || enableDequantOpt_) {
        workspaceSize_ += static_cast<size_t>(stepBatchSize_) * static_cast<size_t>(BLOCK_SIZE);
    }
    if (context_->workSpaces) {
        context_->workSpaces[0] = workspaceSize_;
    }
    OPS_LOG_I(context_->opName, "Tiling info: workspaceSize_ = %zu", workspaceSize_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MlaPrologTiling::CalcUbBufferSize()
{
    uint32_t gatherBufferSize = 2 * dimHeadRope_ * NUM_BYTES_BF16 * CeilDiv(stepBatchSize_, aivNum_);
    uint32_t rmsNormCqBufferSize = 24 * 2024 + 2048 * 4;
    uint32_t rmsNormCkvBufSize = 8 * 1024 + 128 * 4;
    uint32_t ropeKrBufferSize = 8 * 1024;
    uint32_t ropeQrBufferSize = headSizeQr_ * (4 * NUM_BYTES_FP32 + NUM_BYTES_BF16);
    uint32_t mmQnPreDequantBufferSize = (stepNumHeadDequant_ * dimHeadSizeQc_ + 16) *
        (NUM_BYTES_FP32 * 2 + NUM_BYTES_INT32 + NUM_BYTES_BF16);

    uint32_t mmQnDynamicQuantStepSize = std::min(16U, (stepBatchSize_ >> 1));
    uint32_t mmQnRopeMulStepSize = std::min(64U, (stepBatchSize_ >> 1));
    uint32_t mmQnDynamicQuantComputeTimes = 3U;
    uint32_t mmQnDynamicQuantScaleBrcbTimes = 9U;
    uint32_t mmQnRopeMulUbBankOptTimes = 2U;
    uint32_t mmQnDynamicQuantBufferSize = NUM_BYTES_BF16 * (mmQnDynamicQuantStepSize * headSizeCkv_) +
        NUM_BYTES_FP32 * (mmQnDynamicQuantStepSize * headSizeCkv_ * mmQnDynamicQuantComputeTimes +
            (mmQnDynamicQuantStepSize + (stepBatchSize_ >> 1)) * mmQnDynamicQuantScaleBrcbTimes);

    if (enableGroupComputeOpt_) {
        gatherBufferSize = std::max(2 * dimHeadRope_ * NUM_BYTES_BF16 * CeilDiv(stepBatchSize_, aivNum_), 
            2 * stepBatchSize_ * dimHeadRope_ * NUM_BYTES_BF16);
        ropeQrBufferSize = numHeadSize_ / 8 * dimHeadRope_ * (4 * NUM_BYTES_FP32 + NUM_BYTES_BF16);
        mmQnPreDequantBufferSize = (stepBatchSize_ * headSizeQc_ / 16 + 16) *
            (NUM_BYTES_FP32 + NUM_BYTES_INT32 + NUM_BYTES_BF16) + headSizeQc_ / 16 * NUM_BYTES_FP32;
    }
    if (enableDequantOpt_) {
        ropeQrBufferSize = 0u;
        mmQnPreDequantBufferSize = (stepBatchSize_ * dimHeadSizeQc_ / 2 + 16) *
            (NUM_BYTES_FP32 + NUM_BYTES_INT32);
        mmQnDynamicQuantBufferSize = NUM_BYTES_BF16 * (mmQnDynamicQuantStepSize * headSizeCkv_ +
            (stepBatchSize_ >> 1) * dimHeadRope_ + BLOCK_SIZE * mmQnRopeMulUbBankOptTimes + mmQnRopeMulStepSize *  dimHeadRope_) +
            NUM_BYTES_FP32 * (mmQnDynamicQuantStepSize * headSizeCkv_ * mmQnDynamicQuantComputeTimes +
                (mmQnDynamicQuantStepSize + (stepBatchSize_ >> 1)) * mmQnDynamicQuantScaleBrcbTimes);
    }

    std::vector<uint32_t> bufferSizeList = {gatherBufferSize, rmsNormCqBufferSize, rmsNormCkvBufSize, ropeKrBufferSize,
        ropeQrBufferSize, mmQnPreDequantBufferSize, mmQnDynamicQuantBufferSize};
    ubBufferSize_ = *std::max_element(bufferSizeList.begin(), bufferSizeList.end());
    if (ubBufferSize_ > ubSize_) {
        OPS_LOG_E(context_->opName, "exceed ub buffer limits, need %u, only have %zu", ubBufferSize_, ubSize_);
        return ge::GRAPH_FAILED;
    }
    OPS_LOG_I(context_->opName, "Tiling info: ubBufferSize_ = %u", ubBufferSize_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MlaPrologTiling::GenTilingKey() const
{
    uint32_t typeValue = 0;
    auto weightUqQrType = context_->weightUqQr.desc->GetDataType();
    switch (weightUqQrType) {
        case ge::DT_FLOAT16:
            typeValue = 0;
            break;
        case ge::DT_BF16:
            typeValue = 1U;
            break;   
        case ge::DT_INT8:
            typeValue = 2U;
            break;
        default:
            OPS_LOG_E(context_->opName, "not support weightUqQr Type%d", weightUqQrType);
            return ge::GRAPH_FAILED;
    }
    uint32_t quantType = 0;
    if (typeValue == 2U) {
        // kvCache量化场景，对应tiling key为1(半量化:0 + kv量化:1)或3(全量化:2 + kv量化:1)
        // 全量化场景，对应tiling key为2+0(全量化:2)或2+1（全量化:2+ kv量化:1）
        if (kvCacheQuantFlag_) {
            quantType += 1U;
        }
        if (cqCkvKrPerTokenQuant_) {
            quantType += 2U;
        }
    }

    uint32_t cacheModeValue = 0;
    switch (cacheMode_) {
        case CACHE_MODE_BNSD:
            cacheModeValue = 0;
            break;
        case CACHE_MODE_PA_BSND:
            cacheModeValue = 1U;
            break;
        case CACHE_MODE_PA_NZ:
            cacheModeValue = 2U;
            break;
        default:
            OPS_LOG_E(context_->opName, "not support cacheMode_%d", cacheMode_);
            return ge::GRAPH_FAILED;
    }

    context_->tilingKey = MLA_PROLOG_TILINGKEY_BASE_OFFSET + quantType * MLA_PROLOG_QUANT_TYPE_OFFSET + 
                          typeValue * MLA_PROLOG_TYPE_OFFSET + cacheModeValue +
                          static_cast<uint64_t>(enableDequantOpt_) * MLA_PROLOG_ENABLE_DEQUANT_OPT_OFFSET +
                          static_cast<uint64_t>(enableGroupComputeOpt_) * MLA_PROLOG_ENABLE_GROUP_COMPUTE_OPT_OFFSET;
    OPS_LOG_D(context_->opName, "MlaProlog tilingKey:%lu", context_->tilingKey);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MlaPrologTiling::RunBigKernelTiling(MlaPrologContext &context, MlaPrologTilingData &tilingData, bool isWorkspace)
{
    this->context_ = &context;
    this->bmm1TilingData_ = &tilingData.bmm1TilingData;
    this->bmm2TilingData_ = &tilingData.bmm2TilingData;
    this->bmm3TilingData_ = &tilingData.bmm3TilingData;
    this->bmm4TilingData_ = &tilingData.bmm4TilingData;
    this->baseParams_ = &tilingData.baseParams;
    this->isWorkspace_ = isWorkspace;

    using StatusFunction = std::function<ge::graphStatus()>;

    std::vector<StatusFunction> tilingFuncs {
        std::bind(&MlaPrologTiling::GetNpuInfo, this),
        std::bind(&MlaPrologTiling::SetScenarioFlag, this),
        std::bind(&MlaPrologTiling::CheckRequiresParams, this),
        std::bind(&MlaPrologTiling::CheckOptionalParams, this),
        std::bind(&MlaPrologTiling::CheckAllInputInfo, this),
        std::bind(&MlaPrologTiling::CheckDataType, this),
        std::bind(&MlaPrologTiling::CheckFormat, this),
        std::bind(&MlaPrologTiling::CheckDimNum, this),
        std::bind(&MlaPrologTiling::PreventEmptyTensor, this),
        std::bind(&MlaPrologTiling::ProcessBaseInputs, this),
        std::bind(&MlaPrologTiling::CheckShape, this),
        std::bind(&MlaPrologTiling::FillMatmul1Tiling, this),
        std::bind(&MlaPrologTiling::FillMatmul2Tiling, this),
        std::bind(&MlaPrologTiling::FillMatmul3Tiling, this),
        std::bind(&MlaPrologTiling::FillMatmul4Tiling, this),
        std::bind(&MlaPrologTiling::CalcUbBufferSize, this),
        std::bind(&MlaPrologTiling::FillTiling, this),
        std::bind(&MlaPrologTiling::CalcWorkSpace, this),
        std::bind(&MlaPrologTiling::GenTilingKey, this)
    };

    for (const auto& func: tilingFuncs) {
        if (func() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }

    context_->blockDim = aicNum_;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MlaPrologTiling::ConvertContext(gert::TilingContext &context, MlaPrologContext &mlaPrologContext)
{
    if (context.GetNodeName() == nullptr) {
        OPS_LOG_E("MlaProlog", "opName got from TilingContext is nullptr");
        return ge::GRAPH_FAILED;
    }

    mlaPrologContext.opName = context.GetNodeName();
    mlaPrologContext.opType = context.GetNodeType();
    mlaPrologContext.platformInfo = context.GetPlatformInfo();
    mlaPrologContext.tokenX.desc = context.GetInputDesc(TOKEN_X_INPUT_INDEX);
    mlaPrologContext.tokenX.shape = context.GetInputShape(TOKEN_X_INPUT_INDEX);
    mlaPrologContext.weightDq.desc = context.GetInputDesc(WEIGHT_DQ_INPUT_INDEX);
    mlaPrologContext.weightDq.shape = context.GetInputShape(WEIGHT_DQ_INPUT_INDEX);
    mlaPrologContext.weightUqQr.desc = context.GetInputDesc(WEIGHT_UQ_QR_INPUT_INDEX);
    mlaPrologContext.weightUqQr.shape = context.GetInputShape(WEIGHT_UQ_QR_INPUT_INDEX);
    mlaPrologContext.weightUk.desc = context.GetInputDesc(WEIGHT_UK_INPUT_INDEX);
    mlaPrologContext.weightUk.shape = context.GetInputShape(WEIGHT_UK_INPUT_INDEX);
    mlaPrologContext.weightDkvKr.desc = context.GetInputDesc(WEIGHT_DKV_KR_INPUT_INDEX);
    mlaPrologContext.weightDkvKr.shape = context.GetInputShape(WEIGHT_DKV_KR_INPUT_INDEX);
    mlaPrologContext.rmsnormGammaCq.desc = context.GetInputDesc(RMSNORM_GAMMA_CQ_INPUT_INDEX);
    mlaPrologContext.rmsnormGammaCq.shape = context.GetInputShape(RMSNORM_GAMMA_CQ_INPUT_INDEX);
    mlaPrologContext.rmsnormGammaCkv.desc = context.GetInputDesc(RMS_NORM_GAMMA_CKV_INPUT_INDEX);
    mlaPrologContext.rmsnormGammaCkv.shape = context.GetInputShape(RMS_NORM_GAMMA_CKV_INPUT_INDEX);
    mlaPrologContext.ropeSin.desc = context.GetInputDesc(ROPE_SIN_INPUT_INDEX);
    mlaPrologContext.ropeSin.shape = context.GetInputShape(ROPE_SIN_INPUT_INDEX);
    mlaPrologContext.ropeCos.desc = context.GetInputDesc(ROPE_COS_INPUT_INDEX);
    mlaPrologContext.ropeCos.shape = context.GetInputShape(ROPE_COS_INPUT_INDEX);
    mlaPrologContext.cacheIndex.desc = context.GetInputDesc(CACHE_INDEX_INPUT_INDEX);
    mlaPrologContext.cacheIndex.shape = context.GetInputShape(CACHE_INDEX_INPUT_INDEX);
    mlaPrologContext.kvCache.desc = context.GetInputDesc(KV_CACHE_INPUT_INDEX);
    mlaPrologContext.kvCache.shape = context.GetInputShape(KV_CACHE_INPUT_INDEX);
    mlaPrologContext.krCache.desc = context.GetInputDesc(KR_CACHE_INPUT_INDEX);
    mlaPrologContext.krCache.shape = context.GetInputShape(KR_CACHE_INPUT_INDEX);
    mlaPrologContext.dequantScaleX.desc = context.GetOptionalInputDesc(DEQUANT_SCALE_X_INDEX);
    mlaPrologContext.dequantScaleX.shape = context.GetOptionalInputShape(DEQUANT_SCALE_X_INDEX);
    mlaPrologContext.dequantScaleWDq.desc = context.GetOptionalInputDesc(DEQUANT_SCALE_W_DQ_INDEX);
    mlaPrologContext.dequantScaleWDq.shape = context.GetOptionalInputShape(DEQUANT_SCALE_W_DQ_INDEX);
    mlaPrologContext.dequantScaleWUqQr.desc = context.GetOptionalInputDesc(DEQUANT_SCALE_W_UQ_QR_INDEX);
    mlaPrologContext.dequantScaleWUqQr.shape = context.GetOptionalInputShape(DEQUANT_SCALE_W_UQ_QR_INDEX);
    mlaPrologContext.dequantScaleWDkvKr.desc = context.GetOptionalInputDesc(DEQUANT_SCALE_W_DKV_KR_INDEX);
    mlaPrologContext.dequantScaleWDkvKr.shape = context.GetOptionalInputShape(DEQUANT_SCALE_W_DKV_KR_INDEX);
    mlaPrologContext.quantScaleCkv.desc = context.GetOptionalInputDesc(QUANT_SCALE_CKV_INDEX);
    mlaPrologContext.quantScaleCkv.shape = context.GetOptionalInputShape(QUANT_SCALE_CKV_INDEX);
    mlaPrologContext.quantScaleCkr.desc = context.GetOptionalInputDesc(QUANT_SCALE_CKR_INDEX);
    mlaPrologContext.quantScaleCkr.shape = context.GetOptionalInputShape(QUANT_SCALE_CKR_INDEX);
    mlaPrologContext.smoothScalesCq.desc = context.GetOptionalInputDesc(SMOOTH_SCALES_CQ_INDEX);
    mlaPrologContext.smoothScalesCq.shape = context.GetOptionalInputShape(SMOOTH_SCALES_CQ_INDEX);
    mlaPrologContext.query.desc = context.GetOutputDesc(QUERY_OUTPUT_INDEX);
    mlaPrologContext.query.shape = context.GetOutputShape(QUERY_OUTPUT_INDEX);
    mlaPrologContext.queryRope.desc = context.GetOutputDesc(QUERY_ROPE_OUTPUT_INDEX);
    mlaPrologContext.queryRope.shape = context.GetOutputShape(QUERY_ROPE_OUTPUT_INDEX);
    mlaPrologContext.kvCacheOut.desc = context.GetOutputDesc(KV_CACHE_OUT_OUTPUT_INDEX);
    mlaPrologContext.kvCacheOut.shape = context.GetOutputShape(KV_CACHE_OUT_OUTPUT_INDEX);
    mlaPrologContext.krCacheOut.desc = context.GetOutputDesc(KR_CACHE_OUT_OUTPUT_INDEX);
    mlaPrologContext.krCacheOut.shape = context.GetOutputShape(KR_CACHE_OUT_OUTPUT_INDEX);

    // only v1 does not support dequantScaleQNope
    if (strcmp(mlaPrologContext.opType, "MlaProlog") == 0) {
        mlaPrologContext.dequantScaleQNope.desc = nullptr;
        mlaPrologContext.dequantScaleQNope.shape = nullptr;
    } else {
        mlaPrologContext.dequantScaleQNope.desc = context.GetOutputDesc(DEQUANT_SCALE_Q_NOPE_OUTPUT_INDEX);
        mlaPrologContext.dequantScaleQNope.shape = context.GetOutputShape(DEQUANT_SCALE_Q_NOPE_OUTPUT_INDEX);
    }

    auto attrs = context.GetAttrs();
    OPS_ERR_IF(attrs == nullptr, OPS_LOG_E(context.GetNodeName(), "attrs got from ge is nullptr"),
               return ge::GRAPH_FAILED);
    mlaPrologContext.rmsNormEspilonCq = attrs->GetAttrPointer<float>(RMS_NORM_EPSILON_CQ_ATTR_INDEX);
    mlaPrologContext.rmsNormEspilonCkv = attrs->GetAttrPointer<float>(RMS_NORM_EPSILON_CKV_ATTR_INDEX);
    mlaPrologContext.cacheMode = attrs->GetStr(CACHE_MODE_ATTR_INDEX);

    OPS_ERR_IF(context.GetWorkspaceSizes(1) == nullptr,
               OPS_REPORT_VECTOR_INNER_ERR(context.GetNodeName(), "workSpaceSize got from ge is nullptr"),
               return ge::GRAPH_FAILED);
    mlaPrologContext.workSpaces = context.GetWorkspaceSizes(1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MlaPrologTiling::MlaPrologSetTilingData(gert::TilingContext &context, MlaPrologTilingData &tilingData)
{
    OPS_ERR_IF(context.GetRawTilingData() == nullptr,
               OPS_REPORT_VECTOR_INNER_ERR(context.GetNodeName(), "RawTilingData got from ge context is nullptr."),
               return ge::GRAPH_FAILED);
    tilingData.SaveToBuffer(context.GetRawTilingData()->GetData(), context.GetRawTilingData()->GetCapacity());
    context.GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

MLA_EXTERN_C ge::graphStatus TilingMlaProlog(gert::TilingContext *context)
{
    OPS_ERR_IF(context == nullptr, OPS_REPORT_VECTOR_INNER_ERR("MlaProlog", "Context is nullptr."),return ge::GRAPH_FAILED);

    MlaPrologContext mlaPrologContext{};
    if (MlaPrologTiling::ConvertContext(*context, mlaPrologContext) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(context->GetNodeName(), "Error occurred while converting tilingContext to MlaProlog context");
        return ge::GRAPH_FAILED;
    }

    MlaPrologTiling mlaPrologTiling;
    MlaPrologTilingData tilingData;
    if (mlaPrologTiling.RunBigKernelTiling(mlaPrologContext, tilingData) == ge::SUCCESS) {
        context->SetTilingKey(mlaPrologContext.tilingKey);
        context->SetBlockDim(mlaPrologContext.blockDim);
        mlaPrologTiling.MlaPrologSetTilingData(*context, tilingData);
        return ge::GRAPH_SUCCESS;
    }
    return ge::GRAPH_FAILED;
}
} // namespace optiling
