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
 * \file mla_prolog_comm.h
 * \brief
 */

#ifndef MLA_PROLOG_COMM_H
#define MLA_PROLOG_COMM_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"

using namespace AscendC;
using AscendC::AIC;
using AscendC::AIV;
using AscendC::GlobalTensor;
using AscendC::LocalTensor;
using AscendC::SetFlag;
using AscendC::ShapeInfo;
using AscendC::SoftmaxConfig;
using AscendC::WaitFlag;
using matmul::Matmul;
using matmul::MatmulType;

#define USE_MM_API_MLAP
// 
enum CACHE_MODE {
    CACHE_MODE_BNSD = 0,
    CACHE_MODE_PA_BSND = 1,
    CACHE_MODE_PA_NZ = 2,
};

template <typename X_T, CACHE_MODE C_M, typename... Args>
struct MLAPType {
    using mmInputType = bfloat16_t;        // tokenX的类型与weight的类型一致
    using mmCqOutputType = bfloat16_t;     // matmul计算Cq的输出类型
    using mmCkvKrOutputType = bfloat16_t;  // matmul计算CkvKr的输出类型
    using mmQcQrOutputType = bfloat16_t;   // matmul计算QcQr的输出类型
    using mmQnOutputType = bfloat16_t;     // matmul计算Qn的输出类型
    using rmsNormGammaType = bfloat16_t;   // gamma的输入类型
    using rmsNormComputType = float;       //
    using rmsNormCqOutputType = bfloat16_t;   //
    using rmsNormCkvOutputType = bfloat16_t;  //
    using ropeSinCosType = bfloat16_t;     // sin cos的输入类型
    using ropeComputType = float;
    using ropeOutputType = bfloat16_t;     // 
    using cacheType = bfloat16_t;          // query query_rope kvcache krcahe的类型一致
    static constexpr CACHE_MODE cacheMode = C_M;
};

// template <CACHE_MODE C_M, typename... Args>
// struct MLAPType<int8_t, C_M> {
//     using mmInputType = int8_t;          // tokenX的类型与weight的类型一致
//     using mmCqOutputType = half;      // matmul计算Cq的输出类型
//     using mmCkvKrOutputType = half;   // matmul计算CkvKr的输出类型
//     using mmQcQrOutputType = half;    // matmul计算QcQr的输出类型
//     using mmQnOutputType = half;      // matmul计算Qn的输出类型
//     using rmsNormGammaType = half;    // gamma的输入类型
//     using rmsNormComputType = float;  //
//     using rmsNormCqOutputType = int8_t; // 支持量化
//     using rmsNormCkvOutputType = half;  //
//     using ropeSinCosType = half;      // sin cos的输入类型
//     using ropeComputType = float;   
//     using ropeOutputType = half;      // 
//     using cacheType = half;           // query query_rope kvcache krcahe的类型一致
//     static constexpr CACHE_MODE cacheMode = C_M;
// };

using MMParams = struct MMParams {
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t orgM;
  uint32_t orgN;
  uint32_t orgKa;
  uint32_t orgKb;
  uint32_t orgKc;
  uint32_t baseM;
  uint32_t baseN;
  uint32_t baseK;
  uint32_t needSetOrgShape;
};

constexpr MatmulConfig CFG_MDL_EXCEED_INIT{.doNorm = false,
                                           .doBasicBlock = false,
                                           .doMultiDataLoad = true,
                                           .basicM = 0,
                                           .basicN = 0,
                                           .basicK = 0,
                                           .intrinsicsCheck = true,
                                           .isNBatch = false,
                                           .enVecND2NZ = false,
                                           .doSpecialBasicBlock = false,
                                           .doMTE2Preload = false,
                                           .singleCoreM = 0,
                                           .singleCoreN = 0,
                                           .singleCoreK = 0,
                                           .stepM = 0,
                                           .stepN = 0,
                                           .baseMN = 0,
                                           .singleCoreMN = 0,
                                           .enUnitFlag = false,
                                           .isPerTensor = false,
                                           .hasAntiQuantOffset = false,
                                           .doIBShareNorm = false,
                                           .doSpecialMDL = false,
                                           .enableInit = false,
                                           .batchMode = BatchMode::NONE,
                                           .enableEnd = false,
                                           .enableGetTensorC = false,
                                           .enableSetOrgShape = true,
                                           .enableSetBias = false,
                                           .enableSetTail = true,
                                           .enableQuantVector = false,
                                           .enableSetDefineData = true,
                                           .iterateMode = IterateMode::ITERATE_MODE_ALL};

#endif