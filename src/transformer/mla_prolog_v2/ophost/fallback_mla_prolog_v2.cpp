/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "error/ops_error.h"
#include "fallback_comm.h"
#include "fallback.h"

#ifdef __cplusplus
extern "C" {
#endif
namespace fallback {

using namespace ge;
using namespace gert;
static const size_t TOKEN_X_INDEX = 0;
static const size_t WEIGHT_DQ_INDEX = 1;
static const size_t WEIGHT_UQ_QR_INDEX = 2;
static const size_t WEIGHT_UK_INDEX = 3;
static const size_t WEIGHT_DKV_KR_INDEX = 4;
static const size_t RMSNORM_GAMMA_CQ_INDEX = 5;
static const size_t RMSNORM_GAMMA_CKV_INDEX = 6;
static const size_t ROPE_SIN_INDEX = 7;
static const size_t ROPE_COS_INDEX = 8;
static const size_t CACHE_INDEX_INDEX = 9;
static const size_t KV_CACHE_INDEX = 10;
static const size_t KR_CACHE_INDEX = 11;
static const size_t DEQUANT_SCALE_X_INDEX = 12;
static const size_t DEQUANT_SCALE_W_DQ_INDEX = 13;
static const size_t DEQUANT_SCALE_W_UQ_QR_INDEX = 14;
static const size_t DEQUANT_SCALE_W_DKV_KR_INDEX = 15;
static const size_t QUANT_SCALE_CKV_INDEX = 16;
static const size_t QUANT_SCALE_CKR_INDEX = 17;
static const size_t SMOOTH_SCALES_CQ_INDEX = 18;

static const size_t ATTR_RMSNORM_EPSILON_CQ_INDEX = 0;
static const size_t ATTR_RMSNORM_EPSILON_CKV_INDEX = 1;
static const size_t ATTR_CACHE_MODE_INDEX = 2;

static const size_t QUERY_INDEX = 0;
static const size_t QUERY_ROPE_INDEX = 1;
static const size_t KV_CACHE_OUT_INDEX = 2;
static const size_t KR_CACHE_OUT_INDEX = 3;
static const size_t DEQUANT_SCALE_Q_NOPE_INDEX = 4;

static graphStatus MlaV2HostExecuteFunc(OpExecuteContext *host_api_ctx)
{
    OPS_ERR_IF(host_api_ctx == nullptr, OPS_LOG_E("aclnnfallback", "host_api_ctx is null"), return GRAPH_FAILED);

    auto tokenX = host_api_ctx->GetInputTensor(TOKEN_X_INDEX);
    OPS_ERR_IF(tokenX == nullptr, OPS_LOG_E("aclnnfallback", "tokenX is null"), return GRAPH_FAILED);

    auto weightDq = host_api_ctx->GetInputTensor(WEIGHT_DQ_INDEX);
    OPS_ERR_IF(weightDq == nullptr, OPS_LOG_E("aclnnfallback", "weightDq is null"), return GRAPH_FAILED);

    auto weightUqQr = host_api_ctx->GetInputTensor(WEIGHT_UQ_QR_INDEX);
    OPS_ERR_IF(weightUqQr == nullptr, OPS_LOG_E("aclnnfallback", "weightUqQr is null"), return GRAPH_FAILED);

    auto weightUk = host_api_ctx->GetInputTensor(WEIGHT_UK_INDEX);
    OPS_ERR_IF(weightUk == nullptr, OPS_LOG_E("aclnnfallback", "weightUk is null"), return GRAPH_FAILED);

    auto weightDkvKr = host_api_ctx->GetInputTensor(WEIGHT_DKV_KR_INDEX);
    OPS_ERR_IF(weightDkvKr == nullptr, OPS_LOG_E("aclnnfallback", "weightDkvKr is null"), return GRAPH_FAILED);
    
    auto rmsnormGammaCq = host_api_ctx->GetInputTensor(RMSNORM_GAMMA_CQ_INDEX);
    OPS_ERR_IF(rmsnormGammaCq == nullptr, OPS_LOG_E("aclnnfallback", "rmsnormGammaCq is null"), return GRAPH_FAILED);
    
    auto rmsnormGammaCkv = host_api_ctx->GetInputTensor(RMSNORM_GAMMA_CKV_INDEX);
    OPS_ERR_IF(rmsnormGammaCkv == nullptr, OPS_LOG_E("aclnnfallback", "rmsnormGammaCkv is null"), return GRAPH_FAILED);

    auto ropeSin = host_api_ctx->GetInputTensor(ROPE_SIN_INDEX);
    OPS_ERR_IF(ropeSin == nullptr, OPS_LOG_E("aclnnfallback", "ropeSin is null"), return GRAPH_FAILED);

    auto ropeCos = host_api_ctx->GetInputTensor(ROPE_COS_INDEX);
    OPS_ERR_IF(ropeCos == nullptr, OPS_LOG_E("aclnnfallback", "ropeCos is null"), return GRAPH_FAILED);

    auto cacheIndex = host_api_ctx->GetInputTensor(CACHE_INDEX_INDEX);
    OPS_ERR_IF(cacheIndex == nullptr, OPS_LOG_E("aclnnfallback", "cacheIndex is null"), return GRAPH_FAILED);

    auto kvCache = host_api_ctx->GetInputTensor(KV_CACHE_INDEX);
    OPS_ERR_IF(kvCache == nullptr, OPS_LOG_E("aclnnfallback", "kvCache is null"), return GRAPH_FAILED);

    auto krCache = host_api_ctx->GetInputTensor(KR_CACHE_INDEX);
    OPS_ERR_IF(krCache == nullptr, OPS_LOG_E("aclnnfallback", "krCache is null"), return GRAPH_FAILED);

    auto query = host_api_ctx->GetOutputTensor(QUERY_INDEX);
    OPS_ERR_IF(query == nullptr, OPS_LOG_E("aclnnfallback", "query is null"), return GRAPH_FAILED);

    auto queryRope = host_api_ctx->GetOutputTensor(QUERY_ROPE_INDEX);
    OPS_ERR_IF(queryRope == nullptr, OPS_LOG_E("aclnnfallback", "queryRope is null"), return GRAPH_FAILED);

    auto kvCacheOut = host_api_ctx->GetOutputTensor(KV_CACHE_OUT_INDEX);
    OPS_ERR_IF(kvCacheOut == nullptr, OPS_LOG_E("aclnnfallback", "kvCacheOut is null"), return GRAPH_FAILED);

    auto krCacheOut = host_api_ctx->GetOutputTensor(KR_CACHE_OUT_INDEX);
    OPS_ERR_IF(krCacheOut == nullptr, OPS_LOG_E("aclnnfallback", "krCacheOut is null"), return GRAPH_FAILED);

    auto dequantScaleQNope = host_api_ctx->GetOutputTensor(DEQUANT_SCALE_Q_NOPE_INDEX);
    OPS_ERR_IF(dequantScaleQNope == nullptr, OPS_LOG_E("aclnnfallback", "dequantScaleQNope is null"), return GRAPH_FAILED);

    auto dequantScaleX = host_api_ctx->GetOptionalInputTensor(DEQUANT_SCALE_X_INDEX);
    auto dequantScaleWDq = host_api_ctx->GetOptionalInputTensor(DEQUANT_SCALE_W_DQ_INDEX);
    auto dequantScaleWUqQr = host_api_ctx->GetOptionalInputTensor(DEQUANT_SCALE_W_UQ_QR_INDEX);
    auto dequantScaleWDkvKr = host_api_ctx->GetOptionalInputTensor(DEQUANT_SCALE_W_DKV_KR_INDEX);
    auto quantScaleCkv = host_api_ctx->GetOptionalInputTensor(QUANT_SCALE_CKV_INDEX);
    auto quantScaleCkr = host_api_ctx->GetOptionalInputTensor(QUANT_SCALE_CKR_INDEX);
    auto smoothScalesCq = host_api_ctx->GetOptionalInputTensor(SMOOTH_SCALES_CQ_INDEX);

    auto attrs = host_api_ctx->GetAttrs();
    const double *getRmsnormEpsilonCq = attrs->GetAttrPointer<double>(ATTR_RMSNORM_EPSILON_CQ_INDEX);
    const double *getRmsnormEpsilonCkv = attrs->GetAttrPointer<double>(ATTR_RMSNORM_EPSILON_CKV_INDEX);
    const char *getCacheMode = attrs->GetAttrPointer<char>(ATTR_CACHE_MODE_INDEX);

    double rmsnormEpsilonCq = *getRmsnormEpsilonCq;
    double rmsnormEpsilonCkv = *getRmsnormEpsilonCkv;
    char cacheMode = *getCacheMode;

    OPS_LOG_D("aclnnFallback", "MlaProlog fallback begin, RmsnormEpsilonCq = %f, RmsnormEpsilonCkv = %f", 
              rmsnormEpsilonCq, rmsnormEpsilonCkv);

    auto apiRet = EXEC_OPAPI_CMD(
        aclnnMlaPrologV2WeightNz, tokenX, weightDq, weightUqQr, weightUk, weightDkvKr, rmsnormGammaCq,
        rmsnormGammaCkv, ropeSin, ropeCos, cacheIndex, kvCache, krCache, dequantScaleX,
        dequantScaleWDq, dequantScaleWUqQr, dequantScaleWDkvKr, quantScaleCkv, quantScaleCkr, smoothScalesCq,
        rmsnormEpsilonCq, rmsnormEpsilonCkv, cacheMode, query, queryRope, kvCacheOut, krCacheOut, dequantScaleQNope);

    OPS_ERR_IF(apiRet != GRAPH_SUCCESS, OPS_LOG_E("aclnnfallback", "apiRet faild:%u", apiRet), return GRAPH_FAILED);

    return GRAPH_SUCCESS;
}

IMPL_OP(MlaPrologV2).OpExecuteFunc(MlaV2HostExecuteFunc);
} // namespace fallback

#ifdef __cplusplus
}
#endif