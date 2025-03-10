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
 * \file grouped_matmul_swiglu.cpp
 * \brief
 */
#include <typeinfo>
#include "grouped_matmul_swiglu.h"

using namespace AscendC;
using namespace matmul;
using namespace GROUPED_MATMUL_SWIGLU;
constexpr MatmulConfig NZ_CFG_MDL = GetMDLConfig(false, false, 0, true, false, false, false);
constexpr MatmulConfig GetMMCFG() { 
    MatmulConfig MM_CFG = NZ_CFG_MDL;
    MM_CFG.singleCoreM = 128; MM_CFG.singleCoreN= 128; MM_CFG.singleCoreK= 7168;
    MM_CFG.basicM= 128; MM_CFG.basicN= 128; MM_CFG.basicK= 256;
    return MM_CFG;}
#define MM_DTYPE_Y int32_t

template<class AT_, class BT_, class CT_, class BiasT_, const MatmulConfig& MM_CFG>
struct MMImplType {
  using AT = AT_;
  using BT = BT_;
  using CT = CT_;
  using BiasT = BiasT_;
  static constexpr MatmulConfig cfg = GetMMCFG();
  static constexpr auto mdl = GetMatmulApiTiling<AT, BT, CT, BiasT>(cfg);
  using MT = matmul::MatmulImpl<AT, BT, CT, BiasT, mdl>;
};

template <bool trans = false>
using xType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, DTYPE_X>;

template <bool trans = false>
using weightType = MatmulType<AscendC::TPosition::GM, CubeFormat::NZ, DTYPE_WEIGHT>;

using yType = MatmulType<AscendC::TPosition::GM, CubeFormat::ND, MM_DTYPE_Y>;

#define GMM_CV_SPLIT_IMP(computeClass, dtypeC, transA, transB, sync, cfg, aType, bType, cType)                             \
    do {                                                                                                           \
        using matmulType = MMImplType<aType<transA>, bType<transB>, cType, cType, cfg>;                            \
        matmulType::MT mm;                                                                                         \
        GET_TILING_DATA_MEMBER(GMMSwigluTilingData, gmmSwigluBaseParams, gmmSwigluBaseParams_, tiling);            \
        GET_TILING_DATA_MEMBER(GMMSwigluTilingData, mmTilingData, mmTilingData_, tiling);                          \
        GET_TILING_DATA_MEMBER(GMMSwigluTilingData, gmmSwiglu, gmmSwiglu_, tiling);                                \
        if ASCEND_IS_AIC {                                                                                         \
        mm.SetSubBlockIdx(0);                                                                                      \
        mm.Init(&mmTilingData_, &tPipe);                                                                           \
        }                                                                                                          \
        computeClass<matmulType, sync, dtypeC> computeOp(mm);                                                      \
        computeOp.Init(x, weight, perChannelScale, perTokenScale, groupList, quantOutput, quantScaleOutput,        \
                       user1, &gmmSwigluBaseParams_, &mmTilingData_, &gmmSwiglu_, &tPipe);                         \
        computeOp.Process();                                                                                       \
    } while (0)

extern "C" __global__ __aicore__ void grouped_matmul_swiglu(GM_ADDR x, GM_ADDR weight, GM_ADDR perChannelScale, GM_ADDR perTokenScale, 
                                                            GM_ADDR groupList, GM_ADDR quantOutput, GM_ADDR quantScaleOutput, 
                                                            GM_ADDR workspace, GM_ADDR tiling) {
    TPipe tPipe;
    AscendCUtils::SetOverflow(1);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GM_ADDR user1 = GetUserWorkspace(workspace);
    if (TILING_KEY_IS(0)) {  // antiquant msd
        KERNEL_TASK_TYPE(0, KERNEL_TYPE_MIX_AIC_1_2);
        GMM_CV_SPLIT_IMP(
            GMMSwigluCompute, // computeClass
            DTYPE_PERCHANNELSCALE,
            false,              // transA
            false,              // transB
            false,              // sync
            NZ_CFG_MDL,         // cfg
            xType,              // aType
            weightType,         // bType
            yType);             // cType
    }

}
