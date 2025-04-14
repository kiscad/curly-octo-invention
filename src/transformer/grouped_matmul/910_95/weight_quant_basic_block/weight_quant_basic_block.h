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
 * \file weight_quant_basic_block.h
 * \brief
 */
#ifndef GROUPED_MATMUL_WEIGHT_QUANT_BASIC_BLOCK_H
#define GROUPED_MATMUL_WEIGHT_QUANT_BASIC_BLOCK_H

#include "tool.h"
#include "basic_block_config.h"
#include "weight_quant_vec_compute.h"
#include "weight_quant_cube_compute.h"
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "lib/matmul_intf.h"

using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;
using AscendC::GetBlockIdx;
using AscendC::GetSubBlockIdx;
using AscendC::IsSameType;
using AscendC::LocalTensor;
using AscendC::TBuf;
using AscendC::TPipe;
using AscendC::TPosition;

namespace WeightQuantBatchMatmulV2 {

template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
class WeightQuantMatmulBasicBlock {
  public:
    __aicore__ inline WeightQuantMatmulBasicBlock(){};
    __aicore__ inline void Init(uint64_t aPreloadSize, const TCubeTiling *__restrict matmulTiling, TPipe *tPipe);
    __aicore__ inline void UpdateGlobalAddr(__gm__ xType *x, __gm__ wType *weight, __gm__ xType *antiquantScale,
                                            __gm__ xType *antiquantOffset, __gm__ uint64_t *quantScale,
                                            __gm__ biasType *bias, __gm__ yType *y, const bool hasBias,
                                            const bool weightL2Cacheable);
    __aicore__ inline void ComputeBasicBlock(const BasicBlockOffsetParam &offsetParam);
    __aicore__ inline void End();

protected:
  __aicore__ inline void SetMte2Attrs(uint64_t &curVecCoreMte2RealN, uint64_t &vecMte2KSize,
                                      const BasicBlockOffsetParam &offsetParam);
  __aicore__ inline void SetAivToAic();
  __aicore__ inline void WaitAivToAic();
  __aicore__ inline void SetAicToAiv();
  __aicore__ inline void WaitAicToAiv();
  __aicore__ inline void Consume(const BasicBlockOffsetParam &offsetParam, uint64_t curVecCoreMte2RealN,
                                 uint64_t curVecCoreMte2RealK, uint64_t mte2RealK, uint64_t kMte2Offset);
  __aicore__ inline void VectorProcess(const BasicBlockOffsetParam &offsetParam, uint64_t antiquantRealK,
                                       uint64_t curVecCoreMte2RealN, uint64_t antiquantKOffset, uint64_t mte2RealK);
  __aicore__ inline void CubeProcess(const BasicBlockOffsetParam &offsetParam, uint64_t antiquantRealK,
                                     uint64_t kMte2Offset, uint64_t antiquantKOffset, uint64_t mte2RealK);

  BasicBlockLibVectorAntiQuantCompute<xType, wType, wqmmConfig, vecConfig> vectorCompute_;
  WeightQuantBatchMatmulV2CubeCompute<xType, wType, biasType, yType, wqmmConfig> cubeCompute_;

  TPipe *pipe_;
  uint64_t curBlockIdx_;
  bool hasBias_;
  uint64_t cvLoopIdx_ = 0;
  uint64_t nL1Offset_ = 0; // 由cube分配到当前vector核计算的数据在N方向的偏移

  TBuf<TPosition::TSCM> l1Tbuf_;
  LocalTensor<xType> aF16L1_;
  LocalTensor<xType> weightF16L1_;
  LocalTensor<biasType> biasL1_;
  L1DbConfig l1DbConfig_;
};

template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
__aicore__ inline void WeightQuantMatmulBasicBlock<xType, wType, biasType, yType, wqmmConfig, vecConfig>::Init(
    uint64_t aPreloadSize, const TCubeTiling *__restrict matmulTiling, TPipe *tPipe)
{
    pipe_ = tPipe;
    curBlockIdx_ = GetBlockIdx();

    // L1空间分配策略：当前L1上默认B为两块buffer
    //(1) L1上只有A和B，不包含bias和quantScale
    //  ① AL1 使能 2 buffer 时
    //    L1 (0~256KB):   WeightL1_P0 | AL1_P0 |
    //    L1 (256~512KB): AL1_P1 | WeightL1_P1 |
    //  ② AL1 使能 1 buffer 时
    //    L1 (0~512KB):   WeightL1_P0 | AL1_P0 | WeightL1_P1|
    // (2) L1上有bias或quantScale, quantScale预留
    //  ① AL1 使能 2 buffer 时
    //    L1 (0~512KB):   WeightL1_P0 | Bias_P0(4KB) |AL1_P0 | AL1_P1 | Bias_P0(4KB) | WeightL1_P1 | quantScale(8KB)
    //  ② AL1 使能 1 buffer 时
    //    L1 (0~512KB):   WeightL1_P0 | Bias_P0(4KB) |AL1_P0 | Bias_P0(4KB) | WeightL1_P1 | quantScale(8KB)

    uint64_t weightL1Space = matmulTiling->baseN * matmulTiling->stepKb * matmulTiling->baseK;  // weight单块大小
    uint64_t biasL1Space = matmulTiling->isBias ? 4 * HALF_DATA_BENCHMARK : 0;  // bias单块分配4K空间
    uint64_t aF16L1Offset = weightL1Space + biasL1Space;  // A要跳过WeightL1_P0 + Bias_P0
    if (matmulTiling->isBias || IsSameType<yType, int8_t>::value) {
        uint64_t aF16L1Space = 504 * HALF_DATA_BENCHMARK - DOUBLE_BUFFER_NUM * aF16L1Offset;  // L1上A可占据剩余空间
        pipe_->InitBuffer(l1Tbuf_, 504 * 1024);  // 除去quantScale, 共使用504KB
        l1DbConfig_.aF16L1DbOffset = aF16L1Space >> 1;
        l1DbConfig_.weightF16L1DbOffset = 504 * HALF_DATA_BENCHMARK - weightL1Space;
        if (matmulTiling->isBias) {
            if constexpr (IsSameType<biasType, float>::value) {
                biasL1_ = l1Tbuf_.Get<biasType>()[weightL1Space >> 1];
                l1DbConfig_.biasL1DbOffset = (aF16L1Space + biasL1Space) >> 1;
            } else {
                biasL1_ = l1Tbuf_.Get<biasType>()[weightL1Space];
                l1DbConfig_.biasL1DbOffset = aF16L1Space + biasL1Space;
            }
        }
    } else {
        pipe_->InitBuffer(l1Tbuf_, 512 * 1024);
        l1DbConfig_.aF16L1DbOffset = 256 * HALF_DATA_BENCHMARK - weightL1Space;
        l1DbConfig_.weightF16L1DbOffset = 512 * HALF_DATA_BENCHMARK - weightL1Space;
    }
    aF16L1_ = l1Tbuf_.Get<xType>()[aF16L1Offset];
    weightF16L1_ = l1Tbuf_.Get<xType>();
    if ASCEND_IS_AIC {
        cubeCompute_.Init(aPreloadSize, matmulTiling, tPipe, aF16L1_);
    } else {
        vectorCompute_.Init(tPipe);
    }
}

template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
__aicore__ inline void
WeightQuantMatmulBasicBlock<xType, wType, biasType, yType, wqmmConfig, vecConfig>::UpdateGlobalAddr(
    __gm__ xType *x, __gm__ wType *weight, __gm__ xType *antiquantScale, __gm__ xType *antiquantOffset,
    __gm__ uint64_t *quantScale, __gm__ biasType *bias, __gm__ yType *y, const bool hasBias,
    const bool weightL2Cacheable)
{
    if ASCEND_IS_AIC {
        cubeCompute_.UpdateGlobalAddr(x, y, bias, quantScale, hasBias);
    } else {
        vectorCompute_.UpdateGlobalAddr(weight, antiquantScale, antiquantOffset, weightL2Cacheable);
    }
}

template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
__aicore__ inline void WeightQuantMatmulBasicBlock<xType, wType, biasType, yType, wqmmConfig, vecConfig>::SetMte2Attrs(
    uint64_t &curVecCoreMte2RealN, uint64_t &vecMte2KSize, const BasicBlockOffsetParam &offsetParam) {
    if constexpr (wqmmConfig.weightFormat != CubeFormat::NZ) {
        // ND TransB = True N方向到两个vector核计算
        // ND TransB = False K方向到两个vector核计算
        if constexpr (!wqmmConfig.bTrans) {
            curVecCoreMte2RealN = offsetParam.nL1Size;
            nL1Offset_ = 0;
            vecMte2KSize = offsetParam.kbL1Size;
        } else {
#if defined(__DAV_310R6__)
            curVecCoreMte2RealN = offsetParam.nL1Size;
#else
            curVecCoreMte2RealN = offsetParam.nL1Size >> 1;
#endif
            nL1Offset_ = GetSubBlockIdx() * curVecCoreMte2RealN;
            curVecCoreMte2RealN =
                GetSubBlockIdx() == 0 ? curVecCoreMte2RealN : offsetParam.nL1Size - curVecCoreMte2RealN;
            vecMte2KSize = vecConfig.ubMte2InnerSize;
        }
    } else {
        // NZ TransB = False n1方向到两个vector核计算
        curVecCoreMte2RealN = offsetParam.nL1Size > BLOCK_CUBE
                                  ? CeilAlign(offsetParam.nL1Size >> 1, static_cast<uint64_t>(BLOCK_CUBE))
                                  : offsetParam.nL1Size;
        nL1Offset_ = GetSubBlockIdx() * curVecCoreMte2RealN;
        curVecCoreMte2RealN = GetSubBlockIdx() == 0 ? curVecCoreMte2RealN : offsetParam.nL1Size - curVecCoreMte2RealN;
        vecMte2KSize = vecConfig.ubMte2InnerSize;
    }
}

/*
 * 该函数作用为根据转置属性，L1上shape大小以及vecconfig确定vec核的实际搬运量
 * ND TransB = True  两个vec核的mte2搬运量为 (curVecCoreMte2RealN, curVecCoreMte2RealK)
 * ND TransB = False 两个vec核的mte2搬运量为 (curVecCoreMte2RealK, curVecCoreMte2RealN)
 * NZ TransB = False 两个vec核的mte2搬运量为 (CeilDiv(curVecCoreMte2RealN,16), CeilDiv(curVecCoreMte2RealK,16), 16 ,16)
 */
template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
__aicore__ inline void
WeightQuantMatmulBasicBlock<xType, wType, biasType, yType, wqmmConfig, vecConfig>::ComputeBasicBlock(
    const BasicBlockOffsetParam &offsetParam) {

    uint64_t curVecCoreMte2RealN;
    uint64_t curVecCoreMte2RealK;
    uint64_t vecMte2KSize; // vec总共需要搬运的K方向的标准量

    SetMte2Attrs(curVecCoreMte2RealN, vecMte2KSize, offsetParam);

    for (uint64_t kMte2Offset = 0; kMte2Offset < offsetParam.kSize; kMte2Offset += vecMte2KSize) {
        uint64_t mte2RealK = (kMte2Offset + vecMte2KSize) > offsetParam.kSize
                                 ? offsetParam.kSize - kMte2Offset
                                 : vecMte2KSize; // vec总共需要搬运的K方向的实际量（考虑尾块）
        uint64_t kMte2RealOffset;
        if constexpr (wqmmConfig.weightFormat != CubeFormat::NZ && !wqmmConfig.bTrans) {
#if defined(__DAV_310R6__)
            curVecCoreMte2RealK = mte2RealK;
#else
            curVecCoreMte2RealK = mte2RealK >> 1;
#endif
            kMte2RealOffset = kMte2Offset + GetSubBlockIdx() * (mte2RealK >> 1);
            curVecCoreMte2RealK = GetSubBlockIdx() == 0 ? curVecCoreMte2RealK : mte2RealK - curVecCoreMte2RealK;
        } else {
            curVecCoreMte2RealK = mte2RealK;
            kMte2RealOffset = kMte2Offset;
        }

        if ASCEND_IS_AIV {
            vectorCompute_.WaitVToMTE2();
            vectorCompute_.CopyGmToUb(curVecCoreMte2RealN, curVecCoreMte2RealK, offsetParam.nOffset + nL1Offset_,
                                      kMte2RealOffset, offsetParam);
        }

        Consume(offsetParam, curVecCoreMte2RealN, curVecCoreMte2RealK, mte2RealK, kMte2Offset);
        if ASCEND_IS_AIV {
            vectorCompute_.SetVToMTE2();
        }
    }

    if ASCEND_IS_AIC {
        cubeCompute_.GetTensorC(offsetParam);
        cubeCompute_.ClearAFullLoadFlag(); // 清除A全载时之前循环的set同步标记
    }
}

/*
 * 该函数作用为根据转置属性，L1上shape大小以及vecconfig确定vec核的需要计算的量
 * 当前方案下，不会出现N方向计算量小于载入量的情况，所以每次计算的N方向大小为载入量curVecCoreMte2RealN,
 * 计算的K方向大小为 antiquantRealK，即L1上要求vec计算的K方向大小， 考虑尾块场景。
 */
template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
__aicore__ inline void WeightQuantMatmulBasicBlock<xType, wType, biasType, yType, wqmmConfig, vecConfig>::Consume(
    const BasicBlockOffsetParam &offsetParam, uint64_t curVecCoreMte2RealN, uint64_t curVecCoreMte2RealK,
    uint64_t mte2RealK, uint64_t kMte2Offset) {
    uint64_t consumeKSize; // 单次cube/vector计算的K方向大小
    if constexpr (wqmmConfig.weightFormat != CubeFormat::NZ && !wqmmConfig.bTrans) {
#if defined(__DAV_310R6__)
        consumeKSize = offsetParam.kbL1Size;
#else
        consumeKSize = offsetParam.kbL1Size >> 1;
#endif
        if (curVecCoreMte2RealK == 0) {
            // 补充当前核无计算任务时的cv同步
            if ASCEND_IS_AIV {
                if (cvLoopIdx_ > 1) {
                    WaitAicToAiv();
                }
                SetAivToAic();
            }
        }
    } else {
        consumeKSize = offsetParam.kbL1Size;
    }

    // 当前方案下，不会出现N方向计算量小于载入量的情况，所以没有N的循环
    for (uint64_t antiquantKOffset = 0; antiquantKOffset < curVecCoreMte2RealK;
         antiquantKOffset += consumeKSize, cvLoopIdx_++) {
        uint64_t antiquantRealK = (antiquantKOffset + consumeKSize) >= curVecCoreMte2RealK
                                      ? curVecCoreMte2RealK - antiquantKOffset
                                      : consumeKSize;
        if ASCEND_IS_AIV {
            if (cvLoopIdx_ > 1) {
                WaitAicToAiv();
            }
            VectorProcess(offsetParam, antiquantRealK, curVecCoreMte2RealN, antiquantKOffset, mte2RealK);
            SetAivToAic(); // 对应的等待在CubeProcess中
        } else {
            CubeProcess(offsetParam, antiquantRealK, kMte2Offset, antiquantKOffset, mte2RealK);
            SetAicToAiv();
        }
    }
}

template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
__aicore__ inline void WeightQuantMatmulBasicBlock<xType, wType, biasType, yType, wqmmConfig, vecConfig>::CubeProcess(
    const BasicBlockOffsetParam &offsetParam, uint64_t antiquantRealK, uint64_t kMte2Offset, uint64_t antiquantKOffset,
    uint64_t mte2RealK) {
    uint64_t cubeCalculateKSize;
    if constexpr (wqmmConfig.weightFormat != CubeFormat::NZ && !wqmmConfig.bTrans) {
        cubeCalculateKSize = mte2RealK;
    } else {
        cubeCalculateKSize = antiquantRealK;
    }
    cubeCompute_.WaitMTE1ToMTE2(cvLoopIdx_);
    cubeCompute_.CopyAAndBiasGmToL1(l1DbConfig_, offsetParam, aF16L1_, biasL1_, kMte2Offset + antiquantKOffset,
                                    cubeCalculateKSize, offsetParam.nL1Size, cvLoopIdx_);
    WaitAivToAic();

    cubeCompute_.LaunchMatmul(aF16L1_, weightF16L1_, biasL1_, antiquantKOffset + kMte2Offset, cubeCalculateKSize,
                              offsetParam, l1DbConfig_, cvLoopIdx_); // mte1 mmad fixp流水
    cubeCompute_.SetMTE1ToMTE2(cvLoopIdx_);
}

template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
__aicore__ inline void WeightQuantMatmulBasicBlock<xType, wType, biasType, yType, wqmmConfig, vecConfig>::VectorProcess(
    const BasicBlockOffsetParam &offsetParam, uint64_t antiquantRealK, uint64_t curVecCoreMte2RealN,
    uint64_t antiquantKOffset, uint64_t mte2RealK) {
    UbConsumeConfig ubConsumeConfig;
    L1ConsumeConfig l1ConsumeConfig;
    ubConsumeConfig.l1RequireVfComputeRealK = antiquantRealK;
    ubConsumeConfig.l1RequireVfComputeRealN = curVecCoreMte2RealN;
    ubConsumeConfig.kWeightLowBitUbOffset = antiquantKOffset;
    ubConsumeConfig.nWeightLowBitUbOffset = 0;
    if constexpr (wqmmConfig.weightFormat != CubeFormat::NZ && !wqmmConfig.bTrans) {
        l1ConsumeConfig.l1SplitTwoVecExternalOffset = GetSubBlockIdx() * (mte2RealK >> 1);
        l1ConsumeConfig.l1RealExternalLen = mte2RealK;
    } else {
        l1ConsumeConfig.l1SplitTwoVecExternalOffset = nL1Offset_;
        l1ConsumeConfig.l1RealExternalLen = offsetParam.nL1Size;
    }

    vectorCompute_.WeightAntiQuantCompute(
        ubConsumeConfig, weightF16L1_[(cvLoopIdx_ & 1) * l1DbConfig_.weightF16L1DbOffset], l1ConsumeConfig);
}

template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
__aicore__ inline void WeightQuantMatmulBasicBlock<xType, wType, biasType, yType, wqmmConfig, vecConfig>::End() {
    if ASCEND_IS_AIC {
        cubeCompute_.EndSync(cvLoopIdx_);
    } else {
        if (cvLoopIdx_ > 0) {
            WaitAicToAiv();
        }
        if (cvLoopIdx_ > 1) {
            WaitAicToAiv();
        }
        vectorCompute_.End();
    }
}

template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
__aicore__ inline void
WeightQuantMatmulBasicBlock<xType, wType, biasType, yType, wqmmConfig, vecConfig>::SetAivToAic() {
#ifndef __CCE_KT_TEST__
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE3>(WeightQuantBatchMatmulV2::SYNC_AIC_AIV_FLAG);
#endif
}

template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
__aicore__ inline void
WeightQuantMatmulBasicBlock<xType, wType, biasType, yType, wqmmConfig, vecConfig>::WaitAivToAic() {
#ifndef __CCE_KT_TEST__
#ifndef __DAV_310R6__
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIC_AIV_FLAG + FLAG_ID_MAX);
#endif
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIC_AIV_FLAG);
#endif
}

template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
__aicore__ inline void
WeightQuantMatmulBasicBlock<xType, wType, biasType, yType, wqmmConfig, vecConfig>::SetAicToAiv() {
#ifndef __CCE_KT_TEST__
#if !defined(__DAV_310R6__)
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG + FLAG_ID_MAX);
#endif
    CrossCoreSetFlag<SYNC_MODE4, PIPE_MTE1>(SYNC_AIV_AIC_FLAG);
#endif
}

template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
__aicore__ inline void
WeightQuantMatmulBasicBlock<xType, wType, biasType, yType, wqmmConfig, vecConfig>::WaitAicToAiv() {
#ifndef __CCE_KT_TEST__
    CrossCoreWaitFlag<SYNC_MODE4, PIPE_MTE3>(SYNC_AIV_AIC_FLAG);
#endif
}
} // namespace WeightQuantBatchMatmulV2

#endif // GROUPED_MATMUL_WEIGHT_QUANT_BASIC_BLOCK_H
