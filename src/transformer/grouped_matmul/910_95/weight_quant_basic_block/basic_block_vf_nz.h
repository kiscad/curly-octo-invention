/**
 * Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file basic_block_vf_nz.h
 * \brief
 */
#ifndef GROUPED_MATMUL_WEIGHT_QUANT_BASIC_BLOCK_VF_NZ_H
#define GROUPED_MATMUL_WEIGHT_QUANT_BASIC_BLOCK_VF_NZ_H

#include "basic_block_config.h"
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "tool.h"

namespace MicroAPI = AscendC::MicroAPI;
using AscendC::BLOCK_CUBE;
using AscendC::VECTOR_REG_WIDTH;
using AscendC::MicroAPI::AddrReg;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::RegTensor;

namespace WeightQuantBatchMatmulV2 {

template <typename xType, typename wType>
struct Int4NzParams {
    uint64_t loopN1;
    uint64_t loopInnerNum;
    uint64_t innerDstStride;
    uint64_t loopN1DstStride;
    __local_mem__ xType *antiQuantScaleBasePhyAddr;
    __local_mem__ xType *antiQuantOffsetBasePhyAddr;
    __local_mem__ wType *weightLowBitPhyAddr;
    __local_mem__ xType *weightF16PhyAddr;
};

static constexpr MicroAPI::CastTrait CAST_S4_TO_F16_TRAIT = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                             MicroAPI::MaskMergeMode::ZEROING,
                                                             AscendC::RoundMode::UNKNOWN};

template <typename xType, typename wType, bool hasAntiQuantOffset, uint64_t ubMte2InnerSize, bool useVag>
__aicore__ inline void AntiQuantInt4NzKnVf(Int4NzParams<xType, wType> &int4NzParams)
{
    RegTensor<xType> antiQuantScaleVreg;
    RegTensor<xType> antiQuantOffsetVreg;
    RegTensor<int4x2_t> weightS4Vreg;
    RegTensor<xType> weightF16Vreg;
    MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<uint8_t, AscendC::MicroAPI::MaskPattern::ALL>();

    for (uint16_t LoopN1Idx = 0; LoopN1Idx < int4NzParams.loopN1; LoopN1Idx++) {
        // DIST_BLK 的含义为读取一个32B(即16个数)的数据，广播到256B(即128个数)
        MicroAPI::DataCopy<xType, MicroAPI::LoadDist::DIST_BLK>(
            antiQuantScaleVreg, int4NzParams.antiQuantScaleBasePhyAddr + LoopN1Idx * BLOCK_CUBE);
        if constexpr (hasAntiQuantOffset) {
            MicroAPI::DataCopy<xType, MicroAPI::LoadDist::DIST_BLK>(
                antiQuantOffsetVreg, int4NzParams.antiQuantOffsetBasePhyAddr + LoopN1Idx * BLOCK_CUBE);
        }

        for (uint16_t LoopInnerNumIdx = 0; LoopInnerNumIdx < int4NzParams.loopInnerNum; LoopInnerNumIdx++) {
            // DIST_UNPACK4_B8 表示搬运模式如下，Vn中一个数字4bit(0.5Byte)：
            // Vn 0 1 2 3 4 5 6 7 8 9 a b c d e f
            // Vd 0 1 x x x x x x 2 3 x x x x x x
            MicroAPI::DataCopy<int4x2_t, MicroAPI::LoadDist::DIST_UNPACK4_B8>(
                weightS4Vreg, (__local_mem__ int4x2_t *)(int4NzParams.weightLowBitPhyAddr +
                                                         LoopN1Idx * (BLOCK_CUBE >> 1) * ubMte2InnerSize +
                                                         LoopInnerNumIdx * (VECTOR_REG_WIDTH >> 2)));
            // PART_P0 表示按照如下形式处理做cast：
            // Vn 0 1 x x x x x x 2 3 x x x x x x
            // Vd 0 0 0 0 1 1 1 1 2 2 2 2 3 3 3 3
            MicroAPI::Cast<xType, int4x2_t, CAST_S4_TO_F16_TRAIT>(weightF16Vreg, weightS4Vreg, maskAll);
            if constexpr (hasAntiQuantOffset) {
                MicroAPI::Add(weightF16Vreg, weightF16Vreg, antiQuantOffsetVreg, maskAll);
            }
            MicroAPI::Mul(weightF16Vreg, weightF16Vreg, antiQuantScaleVreg, maskAll);

            if constexpr (useVag) {
                AddrReg weightF16PhyAddrReg = MicroAPI::CreateAddrReg<xType>(
                    LoopN1Idx, int4NzParams.loopN1DstStride, LoopInnerNumIdx, int4NzParams.innerDstStride);
                MicroAPI::DataCopy<xType, MicroAPI::StoreDist::DIST_NORM_B16>(
                    int4NzParams.weightF16PhyAddr, weightF16Vreg, weightF16PhyAddrReg, maskAll);
            } else {
                MicroAPI::DataCopy<xType, MicroAPI::StoreDist::DIST_NORM_B16>(
                    int4NzParams.weightF16PhyAddr + LoopN1Idx * int4NzParams.loopN1DstStride +
                        LoopInnerNumIdx * int4NzParams.innerDstStride,
                    weightF16Vreg, maskAll);
            }
        }
    }
}
} // namespace WeightQuantBatchMatmulV2
#endif  // GROUPED_MATMUL_WEIGHT_QUANT_BASIC_BLOCK_VF_NZ_H