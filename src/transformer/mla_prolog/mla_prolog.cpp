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
 * \file mla_prolog.cpp
 * \brief
 */

#include "kernel_mla_prolog_vec_s1_cub_s2.h"

using namespace MlaProlog; 

#ifdef __DAV_C220_CUBE__
#define COPY_TILING_DATA_BASE_PARAMS(tiling)                                                                           \
    GET_TILING_DATA_WITH_STRUCT(MlaPrologTilingData, tilingDataIn, tiling);                                            \
    const MlaPrologTilingData* __restrict tilingData = &tilingDataIn;                                                  \
    const MlaPrologBaseParams *__restrict tilingDataBaseParams = &(tilingDataIn.baseParams);
#else
#define COPY_TILING_DATA_BASE_PARAMS(tiling)                                                                           \
    GET_TILING_DATA_MEMBER(MlaPrologTilingData, baseParams, tilingDataIn, tiling);                                     \
    const MlaPrologTilingData* __restrict tilingData = nullptr;                                                        \
    const MlaPrologBaseParams *__restrict tilingDataBaseParams = &tilingDataIn;
#endif

#define INVOKE_MLA_PROLOG_NO_KFC_OP_IMPL(templateClass, ...)                                                           \
    do {                                                                                                               \
        COPY_TILING_DATA_BASE_PARAMS(tiling);                                                                          \
        templateClass<MLAPType<__VA_ARGS__>> op(&pipe, tilingData, tilingDataBaseParams);                              \
        op.Init(tokenX, weightDq, weightUqQr, weightUk, weightDkvKr, rmsnormGammaCq, rmsnormGammaCkv, ropeSin,         \
                ropeCos, cacheIndex, kvCacheOut, krCacheOut, dequantScaleCq, dequantScaleQcQr,                         \
                dequantScaleCkvKr, quantScaleCq, queryOut, queryRopeOut, workspace);                                   \
        op.Process();                                                                                                  \
    } while (0)

extern "C" __global__ __aicore__ void mla_prolog(__gm__ uint8_t *tokenX, __gm__ uint8_t *weightDq,
                                                 __gm__ uint8_t *weightUqQr, __gm__ uint8_t *weightUk,
                                                 __gm__ uint8_t *weightDkvKr, __gm__ uint8_t *rmsnormGammaCq,
                                                 __gm__ uint8_t *rmsnormGammaCkv, __gm__ uint8_t *ropeSin,
                                                 __gm__ uint8_t *ropeCos, __gm__ uint8_t *cacheIndex,
                                                 __gm__ uint8_t *kvCache, __gm__ uint8_t *krCache,
                                                 __gm__ uint8_t *dequantScaleCq, __gm__ uint8_t *dequantScaleQcQr,
                                                 __gm__ uint8_t *dequantScaleCkvKr, __gm__ uint8_t *quantScaleCq, 
                                                 __gm__ uint8_t *queryOut, __gm__ uint8_t *queryRopeOut,
                                                 __gm__ uint8_t *kvCacheOut, __gm__ uint8_t *krCacheOut,
                                                 __gm__ uint8_t *workspace, __gm__ uint8_t *tiling) {

    TPipe pipe;

    if (TILING_KEY_IS(10000000000000000)) {
        // input int8, cache_mode BNSD
        INVOKE_MLA_PROLOG_NO_KFC_OP_IMPL(MlaPrologVecS1CubS2, int8_t, CACHE_MODE::CACHE_MODE_BNSD);
    } else if (TILING_KEY_IS(10000000000000001)) {
        // input int8, cache_mode PA_BSND
        INVOKE_MLA_PROLOG_NO_KFC_OP_IMPL(MlaPrologVecS1CubS2, int8_t, CACHE_MODE::CACHE_MODE_PA_BSND);
    } else if (TILING_KEY_IS(10000000000000002)) {
        // input int8, cache_mode PA_NZ
        INVOKE_MLA_PROLOG_NO_KFC_OP_IMPL(MlaPrologVecS1CubS2, int8_t, CACHE_MODE::CACHE_MODE_PA_NZ);
    } else if (TILING_KEY_IS(10000000000000010)) {
        // input bfloat16_t, cache_mode BNSD
        INVOKE_MLA_PROLOG_NO_KFC_OP_IMPL(MlaPrologVecS1CubS2, bfloat16_t, CACHE_MODE::CACHE_MODE_BNSD);
    } else if (TILING_KEY_IS(10000000000000011)) {
        // input bfloat16_t, cache_mode PA_BSND
        INVOKE_MLA_PROLOG_NO_KFC_OP_IMPL(MlaPrologVecS1CubS2, bfloat16_t, CACHE_MODE::CACHE_MODE_PA_BSND);
    } else if (TILING_KEY_IS(10000000000000012)) {
        // input bfloat16_t, cache_mode PA_NZ
        INVOKE_MLA_PROLOG_NO_KFC_OP_IMPL(MlaPrologVecS1CubS2, bfloat16_t, CACHE_MODE::CACHE_MODE_PA_NZ);
    }
}