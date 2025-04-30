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
* \file grouped_matmul_kernel.h
* \brief
*/

#ifndef NON_QUANT_GROUPED_MATMUL_BASIC_KERNEL_ACT
#define NON_QUANT_GROUPED_MATMUL_BASIC_KERNEL_ACT

#include "include/matmul/kernel/kernel_grouped_matmul.h"
#include "include/matmul/block/block_grouped_matmul_builder.h"
#include "include/matmul/block/block_scheduler_grouped_matmul_aswt.h"
#include "../../grouped_matmul_utils.h"

using namespace Act::Gemm;
using namespace Act::Gemm::Kernel;

namespace GROUPED_MATMUL {

template<typename layoutA, typename layoutB>
__aicore__ inline void GmmNoQuantAswt(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR groupList, GM_ADDR y, GM_ADDR tiling)
{
    GET_TILING_DATA_MEMBER(GMMTilingData, gmmBaseParams, gmmBaseParams_, tiling);
    GET_TILING_DATA_MEMBER(GMMTilingData, mmTilingData, mmTilingData_, tiling);
    GET_TILING_DATA_MEMBER_ADDR(GMMTilingData, gmmArray, gmmArrayAddr_, tiling);
    // 定义L1和L0的TileShape
    using L1TileShape = AscendC::Shape<_128, _256, _256>;
    using L0TileShape = AscendC::Shape<_128, _256, _64>;
    // 定义矩阵的类型和布局
    using AType = DTYPE_X;
    using BType = DTYPE_X;
    using CType = DTYPE_Y;
    using BiasType = DTYPE_BIAS;
    using LayoutA = layoutA;
    using LayoutB = layoutB;
    using LayoutC = layout::RowMajor;
    using LayoutBias = layout::RowMajor;
    // 定义scheduler类型
    using BlockScheduler = GroupedMatmulAswtScheduler;
    // 定义MMAD类型
    using BlockMmad = Block::BlockGroupedMatmulBuilder<
            AType, LayoutA, BType, LayoutB, CType, LayoutC, BiasType, LayoutBias,
            L1TileShape, L0TileShape, BlockScheduler, MatmulMultiBlockBias<>>;
    // 定义BlockEpilogue类型
    using BlockEpilogue = Block::BlockEpilogueEmpty;
    // 定义shape的形状，tuple保存 m n k batch
    using ProblemShape = MatmulShape;
    // 定义Kernel类型
    using GroupedMatmulKernel = Kernel::KernelGroupedMatmul<ProblemShape, BlockMmad, BlockEpilogue, BlockScheduler>;
    using Params = typename GroupedMatmulKernel::Params;
    using GMMTiling = typename GroupedMatmulKernel::GMMTiling;
    GMMTiling gmmParams {gmmBaseParams_.groupNum, gmmBaseParams_.groupType, gmmBaseParams_.groupListType,
        mmTilingData_.baseM, mmTilingData_.baseN, mmTilingData_.baseK,
        gmmBaseParams_.singleX, gmmBaseParams_.singleWeight, gmmBaseParams_.singleY, gmmBaseParams_.hasBias};
    gmmParams.matmulTiling = &mmTilingData_;
    gmmParams.gmmArrayAddrIn = gmmArrayAddr_;
    Params params = {
        // template shape, gmm shape can not get now
        {1, 1, 1, 1},
        // mmad args
        {x, weight, y, bias, groupList},
        // epilogue args
        {},
        // gmm tiling data
        gmmParams
    };
    GroupedMatmulKernel op;
    op(params);
}
}
#endif