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
 * \file weight_quant_vec_compute.h
 * \brief
 */
#ifndef GROUPED_MATMUL_WEIGHT_QUANT_VEC_COMPUTE_H
#define GROUPED_MATMUL_WEIGHT_QUANT_VEC_COMPUTE_H

#include "basic_block_config.h"
#include "basic_block_vf_nd.h"
#include "basic_block_vf_nz.h"
#include "kernel_operator.h"
#include "kernel_operator_intf.h"
#include "tool.h"

using AscendC::BLOCK_CUBE;
using AscendC::CacheMode;
using AscendC::DataCopyParams;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::IsSameType;
using AscendC::LocalTensor;
using AscendC::SetFlag;
using AscendC::TBuf;
using AscendC::TEventID;
using AscendC::TPipe;
using AscendC::VECTOR_REG_WIDTH;
using AscendC::WaitFlag;
namespace MicroAPI = AscendC::MicroAPI;
using AscendC::MicroAPI::AddrReg;
using AscendC::MicroAPI::GetRound;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::TypeGet;

namespace WeightQuantBatchMatmulV2 {

template <typename xType, typename wType, const WqmmConfig &wqmmConfig, const VecAntiQuantConfig &vecConfig>
class BasicBlockLibVectorAntiQuantCompute {
public:
    __aicore__ inline BasicBlockLibVectorAntiQuantCompute(){};

    __aicore__ inline void UpdateGlobalAddr(__gm__ wType *weight, __gm__ xType *antiQuantScale,
                                            __gm__ xType *antiQuantOffset, const bool weightL2Cacheable);
    __aicore__ inline void Init(TPipe *tPipe);
    __aicore__ inline void WaitVToMTE2();
    __aicore__ inline void SetVToMTE2();
    __aicore__ inline void CopyGmToUb(uint64_t ubMte2NSize, uint64_t ubMte2KSize, uint64_t ubMte2NOffset,
                                      uint64_t ubMte2KOffset, const BasicBlockOffsetParam &offsetParam);
    __aicore__ inline void WeightAntiQuantCompute(const UbConsumeConfig &ubConsumeConfig,
                                                  const LocalTensor<xType> &weightF16L1,
                                                  const L1ConsumeConfig &l1ConsumeConfig);
    __aicore__ inline void End();

private:
    __aicore__ inline void CopyWeightGmToUb(uint64_t ubMte2NSize, uint64_t ubMte2KSize, uint64_t ubMte2NOffset,
                                            uint64_t ubMte2KOffset, const BasicBlockOffsetParam &offsetParam);
    __aicore__ inline void CopyAntiQuantParamsGmToUb(uint64_t ubMte2NSize, uint64_t ubMte2NOffset,
                                                     const BasicBlockOffsetParam &offsetParam);
    __aicore__ inline void AntiQuantProcess(uint64_t vfExternalRealLen, uint64_t vfInnerRealLen,
                                            uint64_t nWeightLowBitUbOffset, uint64_t kWeightLowBitUbOffset);
    __aicore__ inline void AntiQuantProcessNd(uint64_t vfExternalRealLen, uint64_t vfInnerRealLen,
                                            uint64_t nWeightLowBitUbOffset, uint64_t kWeightLowBitUbOffset);
    __aicore__ inline void AntiQuantProcessNz(uint64_t vfExternalRealLen, uint64_t vfInnerRealLen,
                                            uint64_t nWeightLowBitUbOffset, uint64_t kWeightLowBitUbOffset);
    __aicore__ inline void CalLocalAddrForVf(uint64_t nWeightLowBitUbOffset, uint64_t kWeightLowBitUbOffset,
                                             LocalAddressParam<xType, wType> &localAddressParam);
    __aicore__ inline void CalInt4NzKnLocalAddrForVf(uint64_t nWeightLowBitUbOffset, uint64_t kWeightLowBitUbOffset,
                                                     Int4NzParams<xType, wType> &int4NzParams);
    __aicore__ inline void WeightF16UbToL1(uint64_t weightF16L1Offset, uint64_t antiQuantRealN, uint64_t antiQuantRealK,
                                           const LocalTensor<xType> &weightF16L1, uint64_t l1RealExternalLen);
    __aicore__ inline uint64_t ComputeWeightF16L1Offset(
    uint64_t antiQuantNOffset, uint64_t antiQuantKOffset, uint64_t kRealLen, const L1ConsumeConfig &l1ConsumeConfig);

    // mte2搬运计数，用于控制weight输入的buffer和 mte2&&V间同步控制
    uint64_t ubMte2LoopIdx_ = 0;
    // vf中标准计算单元(64,256)的计数，用于控制weight反量化后输出的buffer和V&&mte3间同步控制
    uint64_t ubComputeLoopIdx_ = 0;

    TBuf<> ubBuffer_;

    TEventID vecEventIdVToMte2_[QUADRUPLE_BUFFER_NUM];
    TEventID vecEventIdMte3ToV_[QUADRUPLE_BUFFER_NUM];

    xType scaleValue_;
    xType offsetValue_;

    GlobalTensor<wType> wGlobal_;
    GlobalTensor<xType> antiQuantOffsetGlobal_;
    GlobalTensor<xType> antiQuantScaleGlobal_;

    LocalTensor<int8_t> ubWeightInputLowBitTotalBuffer_;
    LocalTensor<xType> ubWeightOutputF16TotalBuffer_;
    LocalTensor<xType> ubAntiQuantScaleTotalBuffer_;
    LocalTensor<xType> ubAntiQuantOffsetTotalBuffer_;

    constexpr static uint64_t UB_WEIGHT_OUTPUT_F16BUFFER_NUM =
        wqmmConfig.weightFormat != CubeFormat::NZ ? DOUBLE_BUFFER_NUM : QUADRUPLE_BUFFER_NUM;

    constexpr static uint64_t UB_AVAILABLE_SIZE = 248 * INT8_DATA_BENCHMARK;
    constexpr static uint64_t WEIGHT_INPUT_LOWBIT_UB_TOTAL_BUFFER_SIZE =
        wqmmConfig.weightFormat != CubeFormat::NZ ? 174 * INT8_DATA_BENCHMARK : 64 * INT8_DATA_BENCHMARK;
    constexpr static uint64_t WEIGHT_OUTPUT_F16_UB_TOTAL_BUFFER_SIZE =
        wqmmConfig.weightFormat != CubeFormat::NZ ? 66 * HALF_DATA_BENCHMARK : 128 * HALF_DATA_BENCHMARK;
    constexpr static uint64_t ANTI_QUANT_SCALE_UB_TOTAL_BUFFER_SIZE = 4 * HALF_DATA_BENCHMARK;
    constexpr static uint64_t ANTI_QUANT_OFFSET_UB_TOTAL_BUFFER_SIZE = 4 * HALF_DATA_BENCHMARK;

    constexpr static uint64_t WEIGHT_INPUT_LOW_BIT_UB_SINGLE_BUFFER_SIZE =
        WEIGHT_INPUT_LOWBIT_UB_TOTAL_BUFFER_SIZE / vecConfig.ubMte2BufferNum;
    constexpr static uint64_t ANTI_QUANT_SCALE_UB_SINGLE_BUFFER_SIZE =
        ANTI_QUANT_SCALE_UB_TOTAL_BUFFER_SIZE / vecConfig.ubMte2BufferNum;
    constexpr static uint64_t ANTI_QUANT_OFFSET_UB_SINGLE_BUFFER_SIZE =
        ANTI_QUANT_OFFSET_UB_TOTAL_BUFFER_SIZE / vecConfig.ubMte2BufferNum;
    constexpr static uint64_t WEIGHT_OUTPUT_F16_UB_SINGLE_BUFFER_SIZE =
        WEIGHT_OUTPUT_F16_UB_TOTAL_BUFFER_SIZE / UB_WEIGHT_OUTPUT_F16BUFFER_NUM;
    constexpr static uint64_t VF_N_STANDARD_LEN =
        (wqmmConfig.weightFormat != CubeFormat::NZ) ? (wqmmConfig.bTrans ? 64 : VECTOR_REG_WIDTH) : 64;
    constexpr static uint64_t VF_K_STANDARD_LEN =
        (wqmmConfig.weightFormat != CubeFormat::NZ) ? (wqmmConfig.bTrans ? VECTOR_REG_WIDTH : 64) : VECTOR_REG_WIDTH;
    constexpr static uint64_t VEC_MAX_ELEM_B16 = VECTOR_REG_WIDTH / sizeof(xType);
};

template <typename xType, typename wType, const WqmmConfig &wqmmConfig, const VecAntiQuantConfig &vecConfig>
__aicore__ inline void BasicBlockLibVectorAntiQuantCompute<xType, wType, wqmmConfig, vecConfig>::UpdateGlobalAddr(
    __gm__ wType *weight, __gm__ xType *antiQuantScale, __gm__ xType *antiQuantOffset, const bool weightL2Cacheable)
{
    wGlobal_.SetGlobalBuffer(weight);
    antiQuantScaleGlobal_.SetGlobalBuffer(antiQuantScale);
    antiQuantOffsetGlobal_.SetGlobalBuffer(antiQuantOffset);

    if (!weightL2Cacheable) {
        wGlobal_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
}

/*
 * 初始化buffer和同步所需的EventID
 */
template <typename xType, typename wType, const WqmmConfig &wqmmConfig, const VecAntiQuantConfig &vecConfig>
__aicore__ inline void BasicBlockLibVectorAntiQuantCompute<xType, wType, wqmmConfig, vecConfig>::Init(TPipe *tPipe)
{
    tPipe->InitBuffer(ubBuffer_, UB_AVAILABLE_SIZE);
    if constexpr (wqmmConfig.weightFormat != CubeFormat::NZ) {
        ubWeightInputLowBitTotalBuffer_ =
            ubBuffer_.template GetWithOffset<int8_t>(WEIGHT_INPUT_LOWBIT_UB_TOTAL_BUFFER_SIZE,
                                                     0);  // 174KB
        ubWeightOutputF16TotalBuffer_ = ubBuffer_.template GetWithOffset<xType>(WEIGHT_OUTPUT_F16_UB_TOTAL_BUFFER_SIZE,
                                                                                174 * INT8_DATA_BENCHMARK);  // 33KB*2
        ubAntiQuantScaleTotalBuffer_ = ubBuffer_.template GetWithOffset<xType>(ANTI_QUANT_SCALE_UB_TOTAL_BUFFER_SIZE,
                                                                               240 * INT8_DATA_BENCHMARK);  // 4KB
        ubAntiQuantOffsetTotalBuffer_ = ubBuffer_.template GetWithOffset<xType>(ANTI_QUANT_OFFSET_UB_TOTAL_BUFFER_SIZE,
                                                                                244 * INT8_DATA_BENCHMARK);  // 4KB
    } else {
        ubWeightInputLowBitTotalBuffer_ =
            ubBuffer_.template GetWithOffset<int8_t>(WEIGHT_INPUT_LOWBIT_UB_TOTAL_BUFFER_SIZE,
                                                     0);  // 64KB
        ubWeightOutputF16TotalBuffer_ = ubBuffer_.template GetWithOffset<xType>(WEIGHT_OUTPUT_F16_UB_TOTAL_BUFFER_SIZE,
                                                                                64 * INT8_DATA_BENCHMARK);  // 32KB*4
        ubAntiQuantScaleTotalBuffer_ = ubBuffer_.template GetWithOffset<xType>(ANTI_QUANT_SCALE_UB_TOTAL_BUFFER_SIZE,
                                                                               192 * INT8_DATA_BENCHMARK);  // 4KB
        ubAntiQuantOffsetTotalBuffer_ = ubBuffer_.template GetWithOffset<xType>(ANTI_QUANT_OFFSET_UB_TOTAL_BUFFER_SIZE,
                                                                                196 * INT8_DATA_BENCHMARK);  // 4KB
    }

    for (uint16_t i = 0; i < vecConfig.ubMte2BufferNum; ++i) {
        vecEventIdVToMte2_[i] = GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>();
    }

    for (uint16_t i = 0; i < UB_WEIGHT_OUTPUT_F16BUFFER_NUM; ++i) {
        vecEventIdMte3ToV_[i] = GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>();
    }
}

template <typename xType, typename wType, const WqmmConfig &wqmmConfig, const VecAntiQuantConfig &vecConfig>
__aicore__ inline void BasicBlockLibVectorAntiQuantCompute<xType, wType, wqmmConfig, vecConfig>::WaitVToMTE2()
{
    // 用临时变量接一下，优化编译的作用
    TEventID vecEventIdVToMte2[QUADRUPLE_BUFFER_NUM] = {vecEventIdVToMte2_[0], vecEventIdVToMte2_[1],
                                                        vecEventIdVToMte2_[2], vecEventIdVToMte2_[3]};
    if (likely(ubMte2LoopIdx_ > vecConfig.ubMte2BufferNum - 1)) {
        WaitFlag<HardEvent::V_MTE2>(vecEventIdVToMte2[ubMte2LoopIdx_ & (vecConfig.ubMte2BufferNum - 1)]);
    }
}

template <typename xType, typename wType, const WqmmConfig &wqmmConfig, const VecAntiQuantConfig &vecConfig>
__aicore__ inline void BasicBlockLibVectorAntiQuantCompute<xType, wType, wqmmConfig, vecConfig>::SetVToMTE2()
{
    // 用临时变量接一下，优化编译的作用
    TEventID vecEventIdVToMte2[QUADRUPLE_BUFFER_NUM] = {vecEventIdVToMte2_[0], vecEventIdVToMte2_[1],
                                                        vecEventIdVToMte2_[2], vecEventIdVToMte2_[3]};
    SetFlag<HardEvent::V_MTE2>(vecEventIdVToMte2[(ubMte2LoopIdx_ - 1) & (vecConfig.ubMte2BufferNum - 1)]);
}

template <typename xType, typename wType, const WqmmConfig &wqmmConfig, const VecAntiQuantConfig &vecConfig>
__aicore__ inline void BasicBlockLibVectorAntiQuantCompute<xType, wType, wqmmConfig, vecConfig>::CopyGmToUb(
    uint64_t ubMte2NSize, uint64_t ubMte2KSize, uint64_t ubMte2NOffset, uint64_t ubMte2KOffset,
    const BasicBlockOffsetParam &offsetParam)
{
    // ubMte2NSize和ubMte2KSize为实际MTE2搬运到UB的有效数据，
    // 其按照ubMte2InnerSize进行跳写，垃圾数据无需操作，搬出的时搬运有效数据即可。
    if (ubMte2NSize == 0 || ubMte2KSize == 0) {
        ubMte2LoopIdx_++;  // 避免当前核无任务时，SetVToMTE2()对同一个flagID重复SetFlag的问题
        return;
    }
    CopyWeightGmToUb(ubMte2NSize, ubMte2KSize, ubMte2NOffset, ubMte2KOffset, offsetParam);
    CopyAntiQuantParamsGmToUb(ubMte2NSize, ubMte2NOffset, offsetParam);
    event_t eventIdMTE2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::MTE2_V>());
    SetFlag<HardEvent::MTE2_V>(eventIdMTE2ToV);
    WaitFlag<HardEvent::MTE2_V>(eventIdMTE2ToV);
    ubMte2LoopIdx_++;
}

/**
 * @brief 该函数搬运weight数据从GM进入UB上ubWeightInputLowBitTotalBuffer_中
 *        其分为vecConfig.ubMte2BufferNum块 每块大小为weightInputLowBitUbSingleBufferSize_
 * @param ubMte2NSize 从GM上搬运到UB的N方向大小
 * @param ubMte2KSize 从GM上搬运到UB的K方向大小
 * @param ubMte2NOffset 从GM上搬运到UB时, GM上N方向的偏移
 * @param ubMte2KOffset 从GM上搬运到UB时, GM上N方向的偏移
 * @param offsetParam 存储Weight矩阵的原始N,K,kAlign信息,用于搬运时GM上地址偏移的计算
 */
template <typename xType, typename wType, const WqmmConfig &wqmmConfig, const VecAntiQuantConfig &vecConfig>
__aicore__ inline void BasicBlockLibVectorAntiQuantCompute<xType, wType, wqmmConfig, vecConfig>::CopyWeightGmToUb(
    uint64_t ubMte2NSize, uint64_t ubMte2KSize, uint64_t ubMte2NOffset, uint64_t ubMte2KOffset,
    const BasicBlockOffsetParam &offsetParam)
{
    if constexpr (wqmmConfig.weightFormat != CubeFormat::NZ) {
        if constexpr (!wqmmConfig.bTrans) {
            DataCopyPad2D(ubWeightInputLowBitTotalBuffer_[(ubMte2LoopIdx_ % vecConfig.ubMte2BufferNum) *
                                                          WEIGHT_INPUT_LOW_BIT_UB_SINGLE_BUFFER_SIZE]
                              .template ReinterpretCast<wType>(),
                          wGlobal_[ubMte2KOffset * offsetParam.nSize + ubMte2NOffset], ubMte2KSize, ubMte2NSize,
                          vecConfig.ubMte2InnerSize, offsetParam.nSize);
        } else {
            DataCopyPad2D(ubWeightInputLowBitTotalBuffer_[(ubMte2LoopIdx_ % vecConfig.ubMte2BufferNum) *
                                                          WEIGHT_INPUT_LOW_BIT_UB_SINGLE_BUFFER_SIZE]
                              .template ReinterpretCast<wType>(),
                          wGlobal_[ubMte2NOffset * offsetParam.kSize + ubMte2KOffset], ubMte2NSize, ubMte2KSize,
                          vecConfig.ubMte2InnerSize, offsetParam.kSize);
        }
    } else {
        DataCopyPad2D(ubWeightInputLowBitTotalBuffer_[(ubMte2LoopIdx_ % vecConfig.ubMte2BufferNum) *
                                                      WEIGHT_INPUT_LOW_BIT_UB_SINGLE_BUFFER_SIZE]
                          .template ReinterpretCast<wType>(),
                      wGlobal_[ubMte2NOffset * offsetParam.kAlign + ubMte2KOffset * static_cast<uint64_t>(BLOCK_CUBE)],
                      CeilDiv(ubMte2NSize, static_cast<uint64_t>(BLOCK_CUBE)),
                      CeilAlign(ubMte2KSize, static_cast<uint64_t>(BLOCK_CUBE)) * BLOCK_CUBE,
                      vecConfig.ubMte2InnerSize * BLOCK_CUBE, offsetParam.kAlign * BLOCK_CUBE);
    }
}

/**
 * @brief 该函数搬运scale和offset数据从GM进入UB上ubAntiQuantScaleTotalBuffer_中
 *        pertensor场景读取单个数据即可，perchannel场景下搬运[1, ubMte2NSize]大小, 按照VECTOR_REG_WIDTH(256)对齐写入
 * @param ubMte2NSize 从GM上搬运到UB的N方向大小
 * @param ubMte2NOffset 从GM上搬运到UB时, GM上N方向的偏移
 * @param offsetParam 存储Weight矩阵的原始N信息,用于搬运时GM上地址偏移的计算
 */
template <typename xType, typename wType, const WqmmConfig &wqmmConfig, const VecAntiQuantConfig &vecConfig>
__aicore__ inline void
BasicBlockLibVectorAntiQuantCompute<xType, wType, wqmmConfig, vecConfig>::CopyAntiQuantParamsGmToUb(
    uint64_t ubMte2NSize, uint64_t ubMte2NOffset, const BasicBlockOffsetParam &offsetParam)
{
    if constexpr (wqmmConfig.antiQuantType == QuantType::PER_CHANNEL) {
        DataCopyPad2D(ubAntiQuantScaleTotalBuffer_[(ubMte2LoopIdx_ % vecConfig.ubMte2BufferNum) *
                                                   ANTI_QUANT_SCALE_UB_SINGLE_BUFFER_SIZE],
                      antiQuantScaleGlobal_[ubMte2NOffset], 1, ubMte2NSize,
                      CeilAlign(ubMte2NSize, static_cast<uint64_t>(VECTOR_REG_WIDTH)), offsetParam.nSize);
        if constexpr (wqmmConfig.hasAntiQuantOffset) {
            DataCopyPad2D(ubAntiQuantOffsetTotalBuffer_[(ubMte2LoopIdx_ % vecConfig.ubMte2BufferNum) *
                                                        ANTI_QUANT_OFFSET_UB_SINGLE_BUFFER_SIZE],
                          antiQuantOffsetGlobal_[ubMte2NOffset], 1, ubMte2NSize,
                          CeilAlign(ubMte2NSize, static_cast<uint64_t>(VECTOR_REG_WIDTH)), offsetParam.nSize);
        }

    } else if constexpr (wqmmConfig.antiQuantType == QuantType::PER_TENSOR) {
        scaleValue_ = antiQuantScaleGlobal_.GetValue(0);
        if constexpr (wqmmConfig.hasAntiQuantOffset) {
            offsetValue_ = antiQuantOffsetGlobal_.GetValue(0);
        }
    } else {
        // PERGROUP
    }
}

/**
* @brief 该函数作用为对于搬运到UB的weight,scale, offst,按照标准VF计算单元(64,256)进行多次循环计算,总计算量为L1所需的大小
         每一个VF计算单元的结果放置于ubWeightOutputF16TotalBuffer_中，其计算和MTE3搬运使用vecEventIdMte3ToV_控制同步
* @param ubConsumeConfig 其中l1RequireVfComputeRealN,l1RequireVfComputeRealK表示L1上需要VEC计算的实际数据量
                         nWeightLowBitUbOffset, kWeightLowBitUbOffset表示在搬运到UB上的weight上的偏移
* @param weightF16L1     L1上的weight地址，用于反量化结束后存放
* @param l1ConsumeConfig 其中l1RealExternalLen为L1上真实外轴长度, SplitTwoVecExternalOffset为L1上切分给两个VEC核的外轴偏
                         移大小，用于搬运到L1的dst地址偏移计算。
*/
template <typename xType, typename wType, const WqmmConfig &wqmmConfig, const VecAntiQuantConfig &vecConfig>
__aicore__ inline void BasicBlockLibVectorAntiQuantCompute<xType, wType, wqmmConfig, vecConfig>::WeightAntiQuantCompute(
    const UbConsumeConfig &ubConsumeConfig, const LocalTensor<xType> &weightF16L1,
    const L1ConsumeConfig &l1ConsumeConfig)
{
    uint64_t weightF16L1Offset;
    uint64_t nRealLen;
    uint64_t kRealLen;
    TEventID vecEventIdMte3ToV[QUADRUPLE_BUFFER_NUM];

    // 用临时变量接一下，优化编译的作用
    if constexpr (wqmmConfig.weightFormat != CubeFormat::NZ) {
        vecEventIdMte3ToV[0] = vecEventIdMte3ToV_[0];
        vecEventIdMte3ToV[1] = vecEventIdMte3ToV_[1];
    } else {
        vecEventIdMte3ToV[0] = vecEventIdMte3ToV_[0];
        vecEventIdMte3ToV[1] = vecEventIdMte3ToV_[1];
        vecEventIdMte3ToV[2] = vecEventIdMte3ToV_[2];
        vecEventIdMte3ToV[3] = vecEventIdMte3ToV_[3];
    }
    for (uint64_t antiQuantKOffset = 0; antiQuantKOffset < ubConsumeConfig.l1RequireVfComputeRealK;
         antiQuantKOffset += VF_K_STANDARD_LEN) {
        for (uint64_t antiQuantNOffset = 0; antiQuantNOffset < ubConsumeConfig.l1RequireVfComputeRealN;
             antiQuantNOffset += VF_N_STANDARD_LEN) {
            if (likely(ubComputeLoopIdx_ > UB_WEIGHT_OUTPUT_F16BUFFER_NUM - 1)) {
                WaitFlag<HardEvent::MTE3_V>(
                    vecEventIdMte3ToV[ubComputeLoopIdx_ & (UB_WEIGHT_OUTPUT_F16BUFFER_NUM - 1)]);
            }
            nRealLen = antiQuantNOffset + VF_N_STANDARD_LEN >= ubConsumeConfig.l1RequireVfComputeRealN
                           ? ubConsumeConfig.l1RequireVfComputeRealN - antiQuantNOffset
                           : VF_N_STANDARD_LEN;
            kRealLen = antiQuantKOffset + VF_K_STANDARD_LEN >= ubConsumeConfig.l1RequireVfComputeRealK
                           ? ubConsumeConfig.l1RequireVfComputeRealK - antiQuantKOffset
                           : VF_K_STANDARD_LEN;
            weightF16L1Offset = ComputeWeightF16L1Offset(antiQuantNOffset, antiQuantKOffset, kRealLen, l1ConsumeConfig);
            if constexpr ((wqmmConfig.weightFormat != CubeFormat::NZ && !wqmmConfig.bTrans)) {
                AntiQuantProcess(kRealLen, nRealLen, ubConsumeConfig.nWeightLowBitUbOffset + antiQuantNOffset,
                                 ubConsumeConfig.kWeightLowBitUbOffset + antiQuantKOffset);
            } else if constexpr ((wqmmConfig.weightFormat != CubeFormat::NZ && wqmmConfig.bTrans) ||
                                 (wqmmConfig.weightFormat == CubeFormat::NZ && !wqmmConfig.bTrans)) {
                AntiQuantProcess(nRealLen, kRealLen, ubConsumeConfig.nWeightLowBitUbOffset + antiQuantNOffset,
                                 ubConsumeConfig.kWeightLowBitUbOffset + antiQuantKOffset);
            }
            event_t eventIdVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID<HardEvent::V_MTE3>());
            SetFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVToMTE3);
            WeightF16UbToL1(weightF16L1Offset, nRealLen, kRealLen, weightF16L1, l1ConsumeConfig.l1RealExternalLen);
            SetFlag<HardEvent::MTE3_V>(vecEventIdMte3ToV[ubComputeLoopIdx_ & (UB_WEIGHT_OUTPUT_F16BUFFER_NUM - 1)]);
            ubComputeLoopIdx_++;
        }
    }
}

template <typename xType, typename wType, const WqmmConfig &wqmmConfig, const VecAntiQuantConfig &vecConfig>
__aicore__ inline uint64_t
BasicBlockLibVectorAntiQuantCompute<xType, wType, wqmmConfig, vecConfig>::ComputeWeightF16L1Offset(
    uint64_t antiQuantNOffset, uint64_t antiQuantKOffset, uint64_t kRealLen, const L1ConsumeConfig &l1ConsumeConfig)
{
    if constexpr (wqmmConfig.weightFormat != CubeFormat::NZ) {
        uint64_t l1RealExternalLenAlign =
            CeilAlign(l1ConsumeConfig.l1RealExternalLen, static_cast<uint64_t>(BLOCK_CUBE));
        if constexpr (!wqmmConfig.bTrans) {
            return l1RealExternalLenAlign * antiQuantNOffset +
                   (antiQuantKOffset + l1ConsumeConfig.l1SplitTwoVecExternalOffset) * static_cast<uint64_t>(BLOCK_CUBE);
        } else {
            return l1RealExternalLenAlign * antiQuantKOffset +
                   (antiQuantNOffset + l1ConsumeConfig.l1SplitTwoVecExternalOffset) * static_cast<uint64_t>(BLOCK_CUBE);
        }
    } else {
        uint64_t kRealLenAlign = CeilAlign(kRealLen, static_cast<uint64_t>(BLOCK_CUBE));
        return kRealLenAlign * (antiQuantNOffset + l1ConsumeConfig.l1SplitTwoVecExternalOffset) +
               antiQuantKOffset * static_cast<uint64_t>(BLOCK_CUBE);
    }
}

template <typename xType, typename wType, const WqmmConfig &wqmmConfig, const VecAntiQuantConfig &vecConfig>
__aicore__ inline void BasicBlockLibVectorAntiQuantCompute<xType, wType, wqmmConfig, vecConfig>::AntiQuantProcess(
    uint64_t vfExternalRealLen, uint64_t vfInnerRealLen, uint64_t nWeightLowBitUbOffset, uint64_t kWeightLowBitUbOffset)
{
    if constexpr (wqmmConfig.weightFormat != CubeFormat::NZ) {
        AntiQuantProcessNd(vfExternalRealLen, vfInnerRealLen, nWeightLowBitUbOffset, kWeightLowBitUbOffset);
    } else {
        AntiQuantProcessNz(vfExternalRealLen, vfInnerRealLen, nWeightLowBitUbOffset, kWeightLowBitUbOffset);
    }
}

template <typename xType, typename wType, const WqmmConfig &wqmmConfig, const VecAntiQuantConfig &vecConfig>
__aicore__ inline void BasicBlockLibVectorAntiQuantCompute<xType, wType, wqmmConfig, vecConfig>::AntiQuantProcessNd(
    uint64_t vfExternalRealLen, uint64_t vfInnerRealLen, uint64_t nWeightLowBitUbOffset, uint64_t kWeightLowBitUbOffset)
{
    LocalAddressParam<xType, wType> addressParam;
    CalLocalAddrForVf(nWeightLowBitUbOffset, kWeightLowBitUbOffset, addressParam);
    if constexpr (IsSameType<wType, int8_t>::value || IsSameType<wType, hifloat8_t>::value) {
        if constexpr (wqmmConfig.bTrans) {
            AntiQuantB8CommonNdNk<xType, wType, wqmmConfig, vecConfig>(
                addressParam.antiQuantScaleBasePhyAddr, addressParam.antiQuantOffsetBasePhyAddr,
                addressParam.weightLowBitPhyAddr0, addressParam.weightF16PhyAddr0, scaleValue_, offsetValue_,
                vfExternalRealLen);
        } else {
            AntiQuantB8CommonNdKn<xType, wType, wqmmConfig, vecConfig>(
                addressParam.antiQuantScaleBasePhyAddr, addressParam.antiQuantOffsetBasePhyAddr,
                addressParam.weightLowBitPhyAddr0, addressParam.weightF16PhyAddr0, scaleValue_, offsetValue_,
                vfExternalRealLen);
        }
    } else if constexpr (IsSameType<wType, float8_e5m2_t>::value || IsSameType<wType, float8_e4m3_t>::value) {
        CalculateParam<xType> calculateParam;
        calculateParam.offsetValue = offsetValue_;
        calculateParam.scaleValue = scaleValue_;
        calculateParam.ubLoop = vfExternalRealLen;
        if constexpr (wqmmConfig.bTrans) {
            AscendC::VF_CALL<AntiQuantFP8NdNkVf<xType, wType, wqmmConfig.hasAntiQuantOffset, vecConfig.ubMte2InnerSize,
                                                wqmmConfig.antiQuantType>>(addressParam, calculateParam);
        } else {
            AscendC::VF_CALL<AntiQuantFP8NdKnVf<xType, wType, wqmmConfig.hasAntiQuantOffset, vecConfig.ubMte2InnerSize,
                                                wqmmConfig.antiQuantType>>(addressParam, calculateParam);
        }
    } else {
        if constexpr (wqmmConfig.bTrans) {
            AntiQuantInt4NdNk<xType, wType, wqmmConfig, vecConfig>(
                addressParam.antiQuantScaleBasePhyAddr, addressParam.antiQuantOffsetBasePhyAddr,
                addressParam.weightLowBitPhyAddr0, addressParam.weightF16PhyAddr0, scaleValue_, offsetValue_,
                vfExternalRealLen);
        } else {
            AntiQuantInt4NdKn<xType, wType, wqmmConfig, vecConfig>(
                addressParam.antiQuantScaleBasePhyAddr, addressParam.antiQuantOffsetBasePhyAddr,
                addressParam.weightLowBitPhyAddr0, addressParam.weightF16PhyAddr0, scaleValue_, offsetValue_,
                vfExternalRealLen);
        }
    }
}

template <typename xType, typename wType, const WqmmConfig &wqmmConfig, const VecAntiQuantConfig &vecConfig>
__aicore__ inline void BasicBlockLibVectorAntiQuantCompute<xType, wType, wqmmConfig, vecConfig>::AntiQuantProcessNz(
    uint64_t vfExternalRealLen, uint64_t vfInnerRealLen, uint64_t nWeightLowBitUbOffset, uint64_t kWeightLowBitUbOffset)
{
    if constexpr (!wqmmConfig.bTrans) {
        Int4NzParams<xType, wType> int4NzParams;
        CalInt4NzKnLocalAddrForVf(nWeightLowBitUbOffset, kWeightLowBitUbOffset, int4NzParams);
        int4NzParams.loopN1 = CeilDiv(vfExternalRealLen, static_cast<uint64_t>(BLOCK_CUBE));
        int4NzParams.loopInnerNum =
            CeilDiv(CeilAlign(vfInnerRealLen, static_cast<uint64_t>(BLOCK_CUBE)) * BLOCK_CUBE, VEC_MAX_ELEM_B16);
        int4NzParams.innerDstStride = VEC_MAX_ELEM_B16 * UB_WEIGHT_OUTPUT_F16BUFFER_NUM;
        int4NzParams.loopN1DstStride = int4NzParams.loopInnerNum * int4NzParams.innerDstStride;

        if (int4NzParams.loopN1 == 1) {
            AscendC::VF_CALL<
                AntiQuantInt4NzKnVf<xType, wType, wqmmConfig.hasAntiQuantOffset, vecConfig.ubMte2InnerSize, false>>(
                int4NzParams);
        } else {
            AscendC::VF_CALL<
                AntiQuantInt4NzKnVf<xType, wType, wqmmConfig.hasAntiQuantOffset, vecConfig.ubMte2InnerSize, true>>(
                int4NzParams);
        }
    }
}

template <typename xType, typename wType, const WqmmConfig &wqmmConfig, const VecAntiQuantConfig &vecConfig>
__aicore__ inline void
BasicBlockLibVectorAntiQuantCompute<xType, wType, wqmmConfig, vecConfig>::CalInt4NzKnLocalAddrForVf(
    uint64_t nWeightLowBitUbOffset, uint64_t kWeightLowBitUbOffset, Int4NzParams<xType, wType> &int4NzParams)
{
    uint64_t ubMte2BufferIdx = (ubMte2LoopIdx_ - 1) & (vecConfig.ubMte2BufferNum - 1);

    int4NzParams.antiQuantScaleBasePhyAddr =
        (__local_mem__ xType *)ubAntiQuantScaleTotalBuffer_[ubMte2BufferIdx * ANTI_QUANT_SCALE_UB_SINGLE_BUFFER_SIZE +
                                                            nWeightLowBitUbOffset]
            .GetPhyAddr();
    int4NzParams.antiQuantOffsetBasePhyAddr =
        (__local_mem__ xType *)ubAntiQuantOffsetTotalBuffer_[ubMte2BufferIdx * ANTI_QUANT_SCALE_UB_SINGLE_BUFFER_SIZE +
                                                             nWeightLowBitUbOffset]
            .GetPhyAddr();

    int4NzParams.weightLowBitPhyAddr =
        (__local_mem__ wType *)
            ubWeightInputLowBitTotalBuffer_[ubMte2BufferIdx * WEIGHT_INPUT_LOW_BIT_UB_SINGLE_BUFFER_SIZE]
                .GetPhyAddr() +
        ((nWeightLowBitUbOffset * vecConfig.ubMte2InnerSize + kWeightLowBitUbOffset * BLOCK_CUBE) >> 1);

    int4NzParams.weightF16PhyAddr =
        (__local_mem__ xType *)
            ubWeightOutputF16TotalBuffer_[(ubComputeLoopIdx_ & (UB_WEIGHT_OUTPUT_F16BUFFER_NUM - 1)) * VEC_MAX_ELEM_B16]
                .GetPhyAddr();
}

template <typename xType, typename wType, const WqmmConfig &wqmmConfig, const VecAntiQuantConfig &vecConfig>
__aicore__ inline void BasicBlockLibVectorAntiQuantCompute<xType, wType, wqmmConfig, vecConfig>::CalLocalAddrForVf(
    uint64_t nWeightLowBitUbOffset, uint64_t kWeightLowBitUbOffset, LocalAddressParam<xType, wType> &localAddressParam)
{
    uint64_t mte2BufIdx = (ubMte2LoopIdx_ - 1) & (vecConfig.ubMte2BufferNum - 1);
    uint64_t antiquantParamOffset = mte2BufIdx * ANTI_QUANT_SCALE_UB_SINGLE_BUFFER_SIZE + nWeightLowBitUbOffset;
    localAddressParam.antiQuantScaleBasePhyAddr =
        (__local_mem__ xType *)ubAntiQuantScaleTotalBuffer_.GetPhyAddr(antiquantParamOffset);
    localAddressParam.antiQuantScaleBasePhyAddr1 = localAddressParam.antiQuantScaleBasePhyAddr + VEC_MAX_ELEM_B16;
    localAddressParam.antiQuantOffsetBasePhyAddr =
        (__local_mem__ xType *)ubAntiQuantOffsetTotalBuffer_.GetPhyAddr(antiquantParamOffset);
    localAddressParam.antiQuantOffsetBasePhyAddr1 = localAddressParam.antiQuantOffsetBasePhyAddr + VEC_MAX_ELEM_B16;

    uint64_t weightLowBitOffset;
    if constexpr (wqmmConfig.bTrans) {
        weightLowBitOffset = nWeightLowBitUbOffset * vecConfig.ubMte2InnerSize + kWeightLowBitUbOffset;
    } else {
        weightLowBitOffset = kWeightLowBitUbOffset * vecConfig.ubMte2InnerSize + nWeightLowBitUbOffset;
    }

    if constexpr (IsSameType<wType, int4b_t>::value) {
        weightLowBitOffset = weightLowBitOffset >> 1;
    }

    uint64_t weightLowBitBufOffset = mte2BufIdx * WEIGHT_INPUT_LOW_BIT_UB_SINGLE_BUFFER_SIZE;
    localAddressParam.weightLowBitPhyAddr0 =
        (__local_mem__ wType *)ubWeightInputLowBitTotalBuffer_.GetPhyAddr(weightLowBitBufOffset) + weightLowBitOffset;
    if constexpr (IsSameType<wType, int4b_t>::value) {
        // int4每次处理128个数即为64B, 256>>2=64
        localAddressParam.weightLowBitPhyAddr1 = localAddressParam.weightLowBitPhyAddr0 + (VECTOR_REG_WIDTH >> 2);
    } else {
        localAddressParam.weightLowBitPhyAddr1 = localAddressParam.weightLowBitPhyAddr0 + (VECTOR_REG_WIDTH >> 1);
    }

    uint64_t weightF16BufIdx = ubComputeLoopIdx_ & 1;
    localAddressParam.weightF16PhyAddr0 = (__local_mem__ xType *)ubWeightOutputF16TotalBuffer_.GetPhyAddr(
        weightF16BufIdx * WEIGHT_OUTPUT_F16_UB_SINGLE_BUFFER_SIZE);
    localAddressParam.weightF16PhyAddr1 =
        localAddressParam.weightF16PhyAddr0 + WEIGHT_F16_UB_NZ_STRIDE * (VECTOR_REG_WIDTH >> 1);
}

template <typename xType, typename wType, const WqmmConfig &wqmmConfig, const VecAntiQuantConfig &vecConfig>
__aicore__ inline void BasicBlockLibVectorAntiQuantCompute<xType, wType, wqmmConfig, vecConfig>::WeightF16UbToL1(
    uint64_t weightF16L1Offset, uint64_t antiQuantRealN, uint64_t antiQuantRealK, const LocalTensor<xType> &weightF16L1,
    uint64_t l1RealExternalLen)
{
    DataCopyParams params;
    if constexpr (wqmmConfig.weightFormat != CubeFormat::NZ) {
        if constexpr (wqmmConfig.bTrans) {
            params.blockLen = antiQuantRealN;
            params.blockCount = CeilDiv(antiQuantRealK, static_cast<uint64_t>(BLOCK_CUBE));
            params.srcStride = WEIGHT_F16_UB_NZ_STRIDE - antiQuantRealN;
            params.dstStride = CeilAlign(l1RealExternalLen, static_cast<uint64_t>(BLOCK_CUBE)) - antiQuantRealN;
        } else {
            params.blockLen = antiQuantRealK;
            params.blockCount = CeilDiv(antiQuantRealN, static_cast<uint64_t>(BLOCK_CUBE));
            params.srcStride = WEIGHT_F16_UB_NZ_STRIDE - antiQuantRealK;
            params.dstStride = CeilAlign(l1RealExternalLen, static_cast<uint64_t>(BLOCK_CUBE)) - antiQuantRealK;
        }
        DataCopy(weightF16L1[weightF16L1Offset],
                 ubWeightOutputF16TotalBuffer_[(ubComputeLoopIdx_ & 1) * WEIGHT_OUTPUT_F16_UB_SINGLE_BUFFER_SIZE],
                 params);
    } else {
        params.blockCount = CeilAlign(antiQuantRealK, static_cast<uint64_t>(BLOCK_CUBE)) *
                            CeilAlign(antiQuantRealN, static_cast<uint64_t>(BLOCK_CUBE)) / VEC_MAX_ELEM_B16;
        params.blockLen = VEC_MAX_ELEM_B16 / BLOCK_CUBE;
        params.srcStride = (UB_WEIGHT_OUTPUT_F16BUFFER_NUM - 1) * params.blockLen;
        params.dstStride = 0;  // dst地址连续
        DataCopy(weightF16L1[weightF16L1Offset],
                 ubWeightOutputF16TotalBuffer_[(ubComputeLoopIdx_ & (UB_WEIGHT_OUTPUT_F16BUFFER_NUM - 1)) *
                                               VEC_MAX_ELEM_B16],
                 params);
    }
}

template <typename xType, typename wType, const WqmmConfig &wqmmConfig, const VecAntiQuantConfig &vecConfig>
__aicore__ inline void BasicBlockLibVectorAntiQuantCompute<xType, wType, wqmmConfig, vecConfig>::End()
{
    TEventID vecEventIdVToMte2[QUADRUPLE_BUFFER_NUM] = {vecEventIdVToMte2_[0], vecEventIdVToMte2_[1],
                                                        vecEventIdVToMte2_[2], vecEventIdVToMte2_[3]};
    TEventID vecEventIdMte3ToV[QUADRUPLE_BUFFER_NUM] = {vecEventIdMte3ToV_[0], vecEventIdMte3ToV_[1],
                                                        vecEventIdMte3ToV_[2], vecEventIdMte3ToV_[3]};

    for (uint16_t idx = 0; idx < ubComputeLoopIdx_ && idx < UB_WEIGHT_OUTPUT_F16BUFFER_NUM; idx++) {
        WaitFlag<HardEvent::MTE3_V>(vecEventIdMte3ToV[idx]);
    }

    for (uint16_t idx = 0; idx < ubMte2LoopIdx_ && idx < vecConfig.ubMte2BufferNum; idx++) {
        WaitFlag<HardEvent::V_MTE2>(vecEventIdVToMte2[idx]);
    }

    for (uint16_t idx = 0; idx < vecConfig.ubMte2BufferNum; idx++) {
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(vecEventIdVToMte2[idx]);
    }

    for (uint16_t idx = 0; idx < UB_WEIGHT_OUTPUT_F16BUFFER_NUM; idx++) {
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(vecEventIdMte3ToV[idx]);
    }
}

}  // namespace WeightQuantBatchMatmulV2

#endif  // GROUPED_MATMUL_WEIGHT_QUANT_VEC_COMPUTE_H
