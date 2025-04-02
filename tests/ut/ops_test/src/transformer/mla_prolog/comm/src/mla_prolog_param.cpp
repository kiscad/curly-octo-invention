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
 * \file mla_prolog_param.cpp
 * \brief MlaProlog 参数信息.
 */

#include "mla_prolog_param.h"
#include "tests/utils/log.h"

using Tensor = ops::adv::tests::utils::Tensor;

using namespace ops::adv::tests::MlaProlog;

MlaPrologParam::MlaPrologParam(int64_t pB, int64_t pS, int64_t pHe, int64_t pHcq, int64_t pHckv, int64_t pN, int64_t pD, int64_t pDr, int64_t pSkv, int64_t pNkv, int64_t pBlockSize, int64_t pBlockNum,
    CacheModeType pCacheModeType, float pRmsnormEpsilonCq, float pRmsnormEpsilonCkv)
    : MlaPrologParam(pB, pS, pHe, pHcq, pHckv, pN, pD, pDr, pSkv, pNkv, pBlockSize, pBlockNum, pCacheModeType,
        pRmsnormEpsilonCq, pRmsnormEpsilonCkv, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})
{
}

MlaPrologParam::MlaPrologParam(int64_t pB, int64_t pS, int64_t pHe, int64_t pHcq, int64_t pHckv, int64_t pN,
    int64_t pD, int64_t pDr, int64_t pSkv, int64_t pNkv, int64_t pBlockSize, int64_t pBlockNum,
    CacheModeType pCacheModeType, float pRmsnormEpsilonCq, float pRmsnormEpsilonCkv,
    std::vector<Tensor> pTokenXData, std::vector<Tensor> pWeightDqData,
    std::vector<Tensor> pWeightUqQrData, std::vector<Tensor> pWeightUkData,
    std::vector<Tensor> pWeightDkvKrData, std::vector<Tensor> pRmsnormGammaCqData,
    std::vector<Tensor> pRmsnormGammaCkvData, std::vector<Tensor> pRopeSinData,
    std::vector<Tensor> pRopeCosData, std::vector<Tensor> pCacheIndexData,
    std::vector<Tensor> pKvCacheData, std::vector<Tensor> pKrCacheData,
    std::vector<Tensor> pDequantScaleXData, std::vector<Tensor> pDequantScaleWDqData,
    std::vector<Tensor> pDequantScaleWUqQrData, std::vector<Tensor> pDequantScaleWDkvKrData,
    std::vector<Tensor> pQuantScaleCkvData, std::vector<Tensor> pQuantScaleCkrData,
    std::vector<Tensor> pSmoothScalesCqData)
    : B(pB), S(pS), He(pHe), Hcq(pHcq), Hckv(pHckv), N(pN), D(pD), Dr(pDr), Skv(pSkv),
      Nkv(pNkv), BlockSize(pBlockSize), BlockNum(pBlockNum), cacheModeType(pCacheModeType),
      rmsnormEpsilonCq(pRmsnormEpsilonCq), rmsnormEpsilonCkv(pRmsnormEpsilonCkv),
      tokenXData(std::move(pTokenXData)), weightDqData(std::move(pWeightDqData)),
      weightUqQrData(std::move(pWeightUqQrData)), weightUkData(std::move(pWeightUkData)),
      weightDkvKrData(std::move(pWeightDkvKrData)), rmsnormGammaCqData(std::move(pRmsnormGammaCqData)),
      rmsnormGammaCkvData(std::move(pRmsnormGammaCkvData)), ropeSinData(std::move(pRopeSinData)),
      ropeCosData(std::move(pRopeCosData)), cacheIndexData(std::move(pCacheIndexData)),
      kvCacheData(std::move(pKvCacheData)), krCacheData(std::move(pKrCacheData)),
      dequantScaleXData(std::move(pDequantScaleXData)), dequantScaleWDqData(std::move(pDequantScaleWDqData)),
      dequantScaleWUqQrData(std::move(pDequantScaleWUqQrData)),
      dequantScaleWDkvKrData(std::move(pDequantScaleWDkvKrData)),
      quantScaleCkvData(std::move(pQuantScaleCkvData)),
      quantScaleCkrData(std::move(pQuantScaleCkrData)),
      smoothScalesCqData(std::move(pSmoothScalesCqData))
{
}

bool MlaPrologParam::Init()
{
    std::vector<int64_t> shape1;
    std::vector<int64_t> shape2;
    switch (cacheModeType) {
        case CacheModeType::PA_BSND:
            cacheMode = "PA_BSND";
            shape1 = {BlockNum, BlockSize, Nkv, Hckv};
            shape2 = {BlockNum, BlockSize, Nkv, Dr};
            break;
        case CacheModeType::PA_NZ:
            cacheMode = "PA_NZ";
            shape1 = {BlockNum, BlockSize, Nkv, Hckv};
            shape2 = {BlockNum, BlockSize, Nkv, Dr};
            break;
        default:
            LOG_ERR("Unknown CacheModeType=%d", static_cast<int32_t>(cacheModeType));
            return false;
    }

    tokenX = Tensor("tokenX", {B, S, He}, "1", ge::DataType::DT_BF16, ge::FORMAT_ND, Tensor::TensorType::REQUIRED_INPUT);
    weightDq = Tensor("weightDq", {Hcq/16, He/16, 16, 16}, "1", ge::DataType::DT_BF16, ge::FORMAT_FRACTAL_NZ, Tensor::TensorType::REQUIRED_INPUT);
    weightUqQr = Tensor("weightUqQr", {N*(D+Dr)/16, Hcq/16, 16, 16}, "1", ge::DataType::DT_BF16, ge::FORMAT_FRACTAL_NZ, Tensor::TensorType::REQUIRED_INPUT);
    weightUqQr = Tensor("weightUqQr", {N*(D+Dr)/16, Hcq/16, 16, 16}, "1", ge::DataType::DT_BF16, ge::FORMAT_FRACTAL_NZ, Tensor::TensorType::REQUIRED_INPUT);
    weightUk = Tensor("weightUk", {N, D, Hckv}, "1", ge::DataType::DT_BF16, ge::FORMAT_ND, Tensor::TensorType::REQUIRED_INPUT);
    weightDkvKr = Tensor("weightDkvKr", {(Hckv+Dr)/16, He/16, 16, 16}, "1", ge::DataType::DT_BF16, ge::FORMAT_FRACTAL_NZ, Tensor::TensorType::REQUIRED_INPUT);
    rmsnormGammaCq = Tensor("rmsnormGammaCq", {Hcq}, "1", ge::DataType::DT_BF16, ge::FORMAT_ND, Tensor::TensorType::REQUIRED_INPUT);
    rmsnormGammaCkv = Tensor("rmsnormGammaCkv", {Hckv}, "1", ge::DataType::DT_BF16, ge::FORMAT_ND, Tensor::TensorType::REQUIRED_INPUT);
    ropeSin = Tensor("ropeSin", {B, S, Dr}, "1", ge::DataType::DT_BF16, ge::FORMAT_ND, Tensor::TensorType::REQUIRED_INPUT);
    ropeCos = Tensor("ropeCos", {B, S, Dr}, "1", ge::DataType::DT_BF16, ge::FORMAT_ND, Tensor::TensorType::REQUIRED_INPUT);
    cacheIndex = Tensor("cacheIndex", {B, S}, "1", ge::DataType::DT_INT64, ge::FORMAT_ND, Tensor::TensorType::REQUIRED_INPUT);
    kvCache = Tensor("kvCache", shape1, cacheMode.c_str(), ge::DataType::DT_BF16, ge::FORMAT_ND, Tensor::TensorType::REQUIRED_INPUT);
    krCache = Tensor("krCache", shape2, cacheMode.c_str(), ge::DataType::DT_BF16, ge::FORMAT_ND, Tensor::TensorType::REQUIRED_INPUT);

    dequantScaleX = Tensor("dequantScaleX", {}, "1", ge::DataType::DT_FLOAT, ge::FORMAT_ND, Tensor::TensorType::OPTIONAL_INPUT);
    dequantScaleWDq = Tensor("dequantScaleWDq", {}, "1", ge::DataType::DT_FLOAT, ge::FORMAT_ND, Tensor::TensorType::OPTIONAL_INPUT);
    dequantScaleWUqQr = Tensor("dequantScaleWUqQr", {}, "1", ge::DataType::DT_FLOAT, ge::FORMAT_ND, Tensor::TensorType::OPTIONAL_INPUT);
    dequantScaleWDkvKr = Tensor("dequantScaleWDkvKr", {}, "1", ge::DataType::DT_FLOAT, ge::FORMAT_ND, Tensor::TensorType::OPTIONAL_INPUT);
    quantScaleCkv = Tensor("quantScaleCkv", {}, "1", ge::DataType::DT_FLOAT, ge::FORMAT_ND, Tensor::TensorType::OPTIONAL_INPUT);
    quantScaleCkr = Tensor("quantScaleCkr", {}, "1", ge::DataType::DT_FLOAT, ge::FORMAT_ND, Tensor::TensorType::OPTIONAL_INPUT);
    smoothScalesCq = Tensor("smoothScalesCq", {}, "1", ge::DataType::DT_FLOAT, ge::FORMAT_ND, Tensor::TensorType::OPTIONAL_INPUT);

    kvCacheOut = Tensor("kvCacheOut", shape1, cacheMode.c_str(), ge::DataType::DT_BF16, ge::FORMAT_ND, Tensor::TensorType::REQUIRED_OUTPUT);
    krCacheOut = Tensor("krCacheOut", shape2, cacheMode.c_str(), ge::DataType::DT_BF16, ge::FORMAT_ND, Tensor::TensorType::REQUIRED_OUTPUT);

    queryOut = Tensor("query", {B, S, N, Hckv}, "1", ge::DataType::DT_BF16, ge::FORMAT_ND, Tensor::TensorType::REQUIRED_OUTPUT);
    queryRopeOut = Tensor("queryRope", {B, S, N, Dr}, "1", ge::DataType::DT_BF16, ge::FORMAT_ND, Tensor::TensorType::REQUIRED_OUTPUT);

    return InitParam();
}

bool MlaPrologParam::InitParam()
{
    std::vector<std::vector<Tensor>> paramListData = {tokenXData, weightDqData, weightUqQrData, weightUkData, weightDkvKrData,
        rmsnormGammaCqData, rmsnormGammaCkvData, ropeSinData, ropeCosData, cacheIndexData, kvCacheData, krCacheData,
        dequantScaleXData, dequantScaleWDqData, dequantScaleWUqQrData, dequantScaleWDkvKrData, quantScaleCkvData,
        quantScaleCkrData, smoothScalesCqData};

    std::vector<Tensor> paramList = {tokenX, weightDq, weightUqQr, weightUk, weightDkvKr,
        rmsnormGammaCq, rmsnormGammaCkv, ropeSin, ropeCos, cacheIndex, kvCache, krCache,
        dequantScaleX, dequantScaleWDq, dequantScaleWUqQr, dequantScaleWDkvKr, quantScaleCkv,
        quantScaleCkr, smoothScalesCq};

    if (paramListData.size() != paramList.size())
    {
        LOG_ERR("paramListData size %zu is not equal to paramList size %zu", paramListData.size(), paramList.size());
        return false;
    }

    for (size_t i = 0; i < paramListData.size(); i++) {
        if (!paramListData[i].empty()) {
            paramList[i] = paramListData[i][0];
        }
    }
    return true;
}
