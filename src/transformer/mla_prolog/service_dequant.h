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
 * \file service_dequant.h
 * \brief
 */

#ifndef SERVICE_DEQUANT_H
#define SERVICE_DEQUANT_H

#include "mla_prolog_comm.h"

namespace MlaProlog {

template <typename T, typename C, typename O>
__aicore__ inline void Dequant(const GlobalTensor<T> &inputGm, const GlobalTensor<C> &scale1Gm,
                               C scale2, uint32_t row, uint32_t col, uint32_t oriRow, uint32_t stride,
                               const GlobalTensor<O> &outputGm, const LocalTensor<uint8_t> &shareTmpUb) {
    int64_t count = row * col;
    int64_t oriCol = col + stride;

    LocalTensor<T> inputLocal = shareTmpUb.ReinterpretCast<T>(); // count * sizeof(T)
    LocalTensor<C> scaleLocal = inputLocal[count + 16].template ReinterpretCast<C>(); // count * sizeof(C)
    LocalTensor<C> computeLocal = scaleLocal[count + 16].template ReinterpretCast<C>(); // count * sizeof(C)
    LocalTensor<O> outputLocal = computeLocal[count + 16].template ReinterpretCast<O>(); // count * sizeof(O)

    DataCopyParams copyParams {
        static_cast<uint16_t>(row),
        static_cast<uint16_t>(col * sizeof(T) / 32U),
        static_cast<uint16_t>(stride * sizeof(T) / 32U),
        0};

    for (int64_t rowOffset = 0; rowOffset < oriRow; rowOffset += row) {
        int64_t inputOffset = rowOffset * oriCol;
        int64_t outputOffset = rowOffset * col;
        // copy in
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        DataCopy(inputLocal, inputGm[inputOffset], copyParams);
        DataCopy(scaleLocal, scale1Gm[inputOffset], copyParams);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        // compute
        // cast
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        Cast(computeLocal, inputLocal, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        // muls & mul
        Muls(computeLocal, computeLocal, scale2, count);
        PipeBarrier<PIPE_V>();
        Mul(computeLocal, computeLocal, scaleLocal, count);
        PipeBarrier<PIPE_V>();
        // cast
        Cast(outputLocal, computeLocal, RoundMode::CAST_RINT, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        // copy out
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopy(outputGm[outputOffset], outputLocal, count);
    }
}

template <typename T, typename C, typename O>
__aicore__ inline void DequantSplitN(const GlobalTensor<T> &inputGm, const GlobalTensor<C> &scale1Gm,
        const LocalTensor<float> &scale2Local, uint32_t row, uint32_t colCube, uint32_t colQc, uint32_t colQr,
        uint32_t oriCol, uint32_t srcStride, uint32_t dstStride,
        const GlobalTensor<O> &outputGm, const LocalTensor<uint8_t> &shareTmpUb, uint32_t subBlockIdx_) {
    int64_t colQcSingle = colQc >> 1;
    int64_t count = row * colQcSingle;     // stepBatchSize * 128/2
    uint8_t blockNumPerRowEachLoop = colQcSingle / (ALIGN_BLOCK_SIZE / sizeof(C));
    LocalTensor<T> inputLocal = shareTmpUb.ReinterpretCast<T>(); // count * sizeof(T)
    LocalTensor<C> scaleLocal = inputLocal[count + 16].template ReinterpretCast<C>(); // count * sizeof(C)
    LocalTensor<C> computeLocal = scaleLocal[count + 16].template ReinterpretCast<C>(); // count * sizeof(C)
    LocalTensor<O> outputLocal = computeLocal[count + 16].template ReinterpretCast<O>(); // count * sizeof(O)

    DataCopyParams inputCopyParams {
        static_cast<uint16_t>(row),
        static_cast<uint16_t>(colQcSingle * sizeof(T) / ALIGN_BLOCK_SIZE),
        static_cast<uint16_t>(srcStride * sizeof(T) / ALIGN_BLOCK_SIZE),
        0};
    DataCopyParams outputCopyParams {
        static_cast<uint16_t>(row),
        static_cast<uint16_t>(colQcSingle * sizeof(O) / ALIGN_BLOCK_SIZE),
        0,
        static_cast<uint16_t>(dstStride * sizeof(O) / ALIGN_BLOCK_SIZE)};

    int64_t colOffsetCube = 0;
    int64_t colOffsetVec = 0;
    int64_t inputOffset = subBlockIdx_ * colQcSingle;
    int64_t outputOffset = inputOffset;
    // cube一次处理row*colCube，对应的两个vec一次处理row*colQc, 两vec之间切colQc
    // 等cube生产足够数据了以后，vec开始消费
    while (colOffsetCube < oriCol) {    // 循环CeilDiv(oriCol, colCube)次
        colOffsetCube += colCube;
        if (colOffsetCube > oriCol) {   // 当oriCol不被colCube整除时，mm最后一个base块需要刷新col end
            colOffsetCube = oriCol;
        }
        CrossCoreWaitFlag(FINISH_MM3_SPLIT_N_EVENT);
        while (colOffsetVec + colQc <= colOffsetCube) {   // 循环singleNumHeadSize次
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            DataCopy(inputLocal, inputGm[inputOffset], inputCopyParams);
            DataCopy(scaleLocal, scale1Gm[inputOffset], colQc >> 1);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            // cast
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Cast(computeLocal, inputLocal, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
            // 类型C为float每次最多操作64个，colQc = 128，一个核处理64
            Mul<C, true>(computeLocal, computeLocal, scaleLocal, colQc >> 1, row, {1, 1, 1, blockNumPerRowEachLoop, blockNumPerRowEachLoop, 0});
            PipeBarrier<PIPE_V>();
            Mul<C, true>(computeLocal, computeLocal, scale2Local, colQc >> 1, row, {1, 1, 0, blockNumPerRowEachLoop, blockNumPerRowEachLoop, 1});
            PipeBarrier<PIPE_V>();
            // cast
            Cast(outputLocal, computeLocal, RoundMode::CAST_RINT, count);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            // copy out
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopy(outputGm[outputOffset], outputLocal, outputCopyParams);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(FINISH_QC_DEQUANT_EVENT);
            colOffsetVec += colQc + colQr;
            inputOffset += colQc + colQr;
            outputOffset += colQc;
        }
    }
}

// 用于enableGroupComputeOpt场景
template <typename T, typename C, typename O>
__aicore__ inline void DequantSplitN(const GlobalTensor<T> &inputGm, const GlobalTensor<C> &scale1Gm,
                               C scale2, uint32_t row, uint32_t col, uint32_t oriCol, uint32_t srcStride, uint32_t dstStride,
                               const GlobalTensor<O> &outputGm, const LocalTensor<uint8_t> &shareTmpUb, uint32_t subBlockIdx_) {
    int64_t count = col * 1;
    LocalTensor<T> inputLocal = shareTmpUb.ReinterpretCast<T>(); // count * sizeof(T)
    LocalTensor<C> scaleLocal = inputLocal[count + 16].template ReinterpretCast<C>(); // count * sizeof(C)
    LocalTensor<C> computeLocal = scaleLocal[count + 16].template ReinterpretCast<C>(); // count * sizeof(C)
    LocalTensor<O> outputLocal = computeLocal[count + 16].template ReinterpretCast<O>(); // count * sizeof(O)

    DataCopyParams inputCopyParams {
        static_cast<uint16_t>(1),
        static_cast<uint16_t>(count * sizeof(T) / 32U),
        static_cast<uint16_t>(srcStride * sizeof(T) / 32U),
        0};

    DataCopyParams outputCopyParams {
        static_cast<uint16_t>(1),
        static_cast<uint16_t>(count * sizeof(O) / 32U),
        0,
        static_cast<uint16_t>(dstStride * sizeof(O) / 32U)};

    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    int64_t scaleOffset = subBlockIdx_ * count;
    DataCopy(scaleLocal, scale1Gm[scaleOffset], col);
    for (int64_t rowOffset = 0; rowOffset < row; rowOffset++) {
        int64_t inputOffset = rowOffset * oriCol + subBlockIdx_ * count;
        int64_t outputOffset = rowOffset * oriCol + subBlockIdx_ * count;
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        DataCopy(inputLocal, inputGm[inputOffset], inputCopyParams);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        Cast(computeLocal, inputLocal, RoundMode::CAST_RINT, count);
        PipeBarrier<PIPE_V>();
        // muls & mul
        Muls(computeLocal, computeLocal, scale2, count);
        PipeBarrier<PIPE_V>();
        Mul(computeLocal, computeLocal, scaleLocal, count);
        PipeBarrier<PIPE_V>();
        // cast
        Cast(outputLocal, computeLocal, RoundMode::CAST_RINT, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
        // copy out
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
        DataCopy(outputGm[outputOffset], outputLocal, count);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }   
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
}

}
#endif
