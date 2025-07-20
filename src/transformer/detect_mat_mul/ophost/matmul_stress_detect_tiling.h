/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file matmul_stress_detect_tiling.h
 * \brief
 */
#ifndef __OP_HOST_MATMUL_STRESS_DETECT_TILING_H__
#define __OP_HOST_MATMUL_STRESS_DETECT_TILING_H__
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(DetectL2cacheUseInfo)
  TILING_DATA_FIELD_DEF(uint32_t, l2CacheFlag);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DetectL2cacheUseInfoOp, DetectL2cacheUseInfo);

BEGIN_TILING_DATA_DEF(DetectL2cacheTilePara)
  TILING_DATA_FIELD_DEF(uint32_t, mTileCntL2);
  TILING_DATA_FIELD_DEF(uint32_t, nTileCntL2);
  TILING_DATA_FIELD_DEF(uint32_t, mTileBlock);
  TILING_DATA_FIELD_DEF(uint32_t, nTileBlock);
  TILING_DATA_FIELD_DEF(uint32_t, calOrder);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DetectL2cacheTileParaOp, DetectL2cacheTilePara)

BEGIN_TILING_DATA_DEF(DetectMatMulRunInfo)
  TILING_DATA_FIELD_DEF(uint32_t, transA);
  TILING_DATA_FIELD_DEF(uint32_t, transB);
  TILING_DATA_FIELD_DEF(uint32_t, nd2nzA);
  TILING_DATA_FIELD_DEF(uint32_t, nd2nzB);
  TILING_DATA_FIELD_DEF(uint32_t, isHf32);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DetectMatMulRunInfoOp, DetectMatMulRunInfo)

BEGIN_TILING_DATA_DEF(DetectMatmulTilingData)
  TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, matmulTiling);
  TILING_DATA_FIELD_DEF_STRUCT(DetectL2cacheTilePara, tileL2cacheTiling);
  TILING_DATA_FIELD_DEF_STRUCT(DetectMatMulRunInfo, matmulRunInfo);
  TILING_DATA_FIELD_DEF_STRUCT(DetectL2cacheUseInfo, l2cacheUseInfo);
  TILING_DATA_FIELD_DEF(uint32_t, baseAN);
  TILING_DATA_FIELD_DEF(uint32_t, baseAD);
  TILING_DATA_FIELD_DEF(uint32_t, baseBN);
  TILING_DATA_FIELD_DEF(uint32_t, baseBD);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DetectMatMul, DetectMatmulTilingData)
REGISTER_TILING_DATA_CLASS(DetectMatmulTilingDataOp, DetectMatmulTilingData)
}
#endif // __OP_HOST_MATMUL_STRESS_DETECT_TILING_H__