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
 * \file gqmm_act_pertile_kernel.h
 * \brief
 */
#ifndef GQMM_ACT_PERTILE_KERNEL_H
#define GQMM_ACT_PERTILE_KERNEL_H

#include "include/epilogue/block_epilogue_pertile.h"
#include "include/matmul/block/block_mmad_builder.h"
#include "include/matmul/block/block_scheduler_policy.h"
#include "include/matmul/kernel/kernel_qgmm_pertile.h"
#include "include/matmul/policy/dispatch_policy.h"
#include "../../grouped_matmul_utils.h"
#include "quant_utils.h"
#include "gqmm_act_aswt_block_sch.h"

template <class xType, class wType, class biasType, class scaleType, class ptScaleType, class yType, class xLayout,
          class wLayout, class yLayout, class l0cType>
__aicore__ inline void
GmmActPerTileKernel(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR scale, GM_ADDR groupList, GM_ADDR perTokenScale,
                    GM_ADDR y, GM_ADDR workspace, const GMMQuantParams *__restrict gmmBaseParamsIn,
                    const TCubeTiling *__restrict mmTilingDataIn, TILING_TYPE *gmmArrayAddrIn, TPipe *que)
{
    // 定义L1和L0的TileShape
    using L1TileShape = AscendC::Shape<Act::Gemm::_0, Act::Gemm::_0, Act::Gemm::_0>;
    using L0TileShape = AscendC::Shape<Act::Gemm::_0, Act::Gemm::_0, Act::Gemm::_0>;

    // 定义矩阵的类型和布局
    using AType = xType;
    using BType = wType;
    using CType = l0cType;
    using BiasType = biasType;
    using ScaleType = scaleType;
    using PtScaleType = ptScaleType;
    using YType = yType;

    using LayoutA = xLayout;
    using LayoutB = wLayout;
    using LayoutC = yLayout;
    using LayoutY = yLayout;
    using LayoutBias = yLayout;

    // 定义scheduler类型
    using BlockSchedulerPolicy = Act::Gemm::GroupedMatmulPerTileAswtScheduler;
    using BlockMmadPolicy = Act::Gemm::GMMPerTile<>;

    // 定义MMAD类型
    using BlockMmad =
        Act::Gemm::Block::BlockMmadBuilder<AType, LayoutA, BType, LayoutB, CType, LayoutC, BiasType, LayoutBias,
                                           L1TileShape, L0TileShape, BlockSchedulerPolicy, BlockMmadPolicy>;

    // 定义Fusion类型
    using FusionOp = Act::Gemm::Block::DefaultFusion<YType, YType>;

    // 定义BlockEpilogue类型
    using BlockEpilogue = Act::Gemm::Block::BlockEpiloguePerTile<L0TileShape, YType, CType, ScaleType, PtScaleType>;

    // 定义shape的形状，tuple保存 m n k batch
    using ProblemShape = Act::Gemm::MatmulShape;

    // 定义Kernel类型
    using GmmKernel =
        Act::Gemm::Kernel::QuantMmGroupedPerTile<ProblemShape, BlockMmad, BlockEpilogue, BlockSchedulerPolicy>;
    using Params = typename GmmKernel::Params;
    Params params = {{1, 1, 1, 1},      // shape
                     {x, weight, y, bias, groupList},                    // gm addr
                     {scale, perTokenScale, nullptr, y},                 // epilogue args
                     {gmmBaseParamsIn, mmTilingDataIn, gmmArrayAddrIn}}; // scheduler args
    GmmKernel gmm;
    gmm(params);
}
#endif