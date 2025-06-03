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
 * \file service_dynamic_quant.h
 * \brief
 */

#ifndef SERVICE_DYNAMIC_QUANT_H
#define SERVICE_DYNAMIC_QUANT_H

#include "mla_prolog_comm.h"

namespace MlaProlog {

// T = mmQnOutputType -> bf16
// C = dequantScaleQNopeType -> float
// O = queryOutputType -> int8
// scaleOut = rowMax(abs(x)) / 127
// out = round(x / scaleOut)
template <typename T, typename C, typename O>
__aicore__ inline void DynamicQuantPerhead(const GlobalTensor<T>& inputGm,  uint64_t row, uint64_t col, LocalTensor<uint8_t>& shareTmpUb, 
                                    const GlobalTensor<C>& scaleOutputGm, const GlobalTensor<O>& outputGm, uint64_t scaleOutStride, uint64_t queryOutStride) {
    uint64_t subRow = row < 16 ? row : 16;          // 单次最大处理16行，可优化
    uint64_t loopCnt = CeilDivT(row, subRow);
    uint64_t lastSubRow = row - (loopCnt - 1) * subRow;
    uint64_t computeSize = subRow * col;   // 16*512 = 8192
    constexpr uint64_t blockAlign = ALIGN_BLOCK_SIZE / sizeof(C);
    uint64_t brcbCnt = Align(subRow, blockAlign);

    LocalTensor<T> inputHalf = shareTmpUb.ReinterpretCast<T>();
    LocalTensor<C> inputLocal = inputHalf[computeSize].template ReinterpretCast<C>();
    LocalTensor<C> inputCopy = inputLocal[computeSize];
    LocalTensor<C> outputLocal = inputCopy[computeSize];
    LocalTensor<C> maxInt8Tensor = outputLocal[computeSize];
    LocalTensor<C> rowMaxBrcb = maxInt8Tensor[brcbCnt];
    LocalTensor<C> scaleOutputLocal = rowMaxBrcb[brcbCnt * blockAlign];
    LocalTensor<C> scaleBrcb = scaleOutputLocal[Align(row, blockAlign)];

    Duplicate(maxInt8Tensor, static_cast<C>(127.0), subRow);
    pipe_barrier(PIPE_V);

    constexpr uint32_t EVENT_V_MTE2_0 = EVENT_ID0;
    constexpr uint32_t EVENT_MTE3_V_0 = EVENT_ID0;
    constexpr uint32_t EVENT_MTE3_V_1 = EVENT_ID3;
    SetFlag<HardEvent::V_MTE2>(EVENT_V_MTE2_0);
    SetFlag<HardEvent::MTE3_V>(EVENT_MTE3_V_0);
    SetFlag<HardEvent::MTE3_V>(EVENT_MTE3_V_1);

    WaitFlag<HardEvent::MTE3_V>(EVENT_MTE3_V_0);
    // (queryOutStride - col) / (ALIGN_BLOCK_SIZE / sizeof(O)) = (N * Hckv - Hckv) / 4 <= 65536
    //  ==>  N - 1 <= 65536 * 4 / 512 = 512, 此处限制N不能超过512，后续要在tiling里面加拦截
    DataCopyParams outParams;
    outParams.blockLen = col / (ALIGN_BLOCK_SIZE / sizeof(O));
    outParams.blockCount = subRow;
    outParams.dstStride = (queryOutStride - col) / (ALIGN_BLOCK_SIZE / sizeof(O));
    outParams.srcStride = 0;

    DataCopyParams inputParams;
    inputParams.blockLen = col / (ALIGN_BLOCK_SIZE / sizeof(T));
    inputParams.blockCount = subRow;
    inputParams.dstStride = 0;
    inputParams.srcStride = (queryOutStride - col) / (ALIGN_BLOCK_SIZE / sizeof(T));

    uint64_t inputGmOffset = 0;
    uint64_t scaleOffset = 0;
    for (uint64_t loopIdx = 0; loopIdx < loopCnt; loopIdx++) {
        if ((loopIdx == loopCnt - 1) && (lastSubRow != subRow)) {
            subRow = lastSubRow;
            computeSize = subRow * col;
            outParams.blockCount = subRow;
            inputParams.blockCount = subRow;
        }

        WaitFlag<HardEvent::V_MTE2>(EVENT_V_MTE2_0);
        DataCopy(inputHalf, inputGm[inputGmOffset], inputParams);
        SetFlag<HardEvent::MTE2_V>(EVENT_V_MTE2_0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_V_MTE2_0);

        Cast(inputLocal, inputHalf, RoundMode::CAST_NONE, computeSize);
        SetFlag<HardEvent::V_MTE2>(EVENT_V_MTE2_0);
        pipe_barrier(PIPE_V);

        // abs(x)
        Abs(inputCopy, inputLocal, computeSize);
        pipe_barrier(PIPE_V);

        // rowMax(abs(x)
        WaitFlag<HardEvent::MTE3_V>(EVENT_MTE3_V_1);
        RowMax(inputCopy, inputCopy, subRow, col, col);
        pipe_barrier(PIPE_V);

        // scaleOut = rowMax(abs(x)) / 127
        Div(scaleOutputLocal[scaleOffset], inputCopy, maxInt8Tensor, subRow);

        // 1 / scaleOut = 127 / rowMax(abs(x))
        Div(inputCopy, maxInt8Tensor, inputCopy, subRow);
        pipe_barrier(PIPE_V);

        Brcb(rowMaxBrcb, inputCopy, CeilDivT(subRow, blockAlign), {1, blockAlign});
        pipe_barrier(PIPE_V);

        // x * 1/scaleOut
        RowMuls(outputLocal, inputLocal, rowMaxBrcb, subRow, col, col);
        pipe_barrier(PIPE_V);

        // float -> half -> int
        LocalTensor<half> tmpf16Ub = outputLocal.template ReinterpretCast<half>();
        Cast(tmpf16Ub, outputLocal, AscendC::RoundMode::CAST_ROUND, computeSize);
        pipe_barrier(PIPE_V);

        // out = round(x / scaleOut)
        LocalTensor<O> tmpMMResCastTensor = outputLocal.template ReinterpretCast<O>();
        Cast(tmpMMResCastTensor, tmpf16Ub, AscendC::RoundMode::CAST_ROUND, computeSize);
        SetFlag<HardEvent::V_MTE3>(EVENT_MTE3_V_1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_MTE3_V_1);

        DataCopy(outputGm[inputGmOffset], tmpMMResCastTensor,  outParams);
        SetFlag<HardEvent::MTE3_V>(EVENT_MTE3_V_1);
        inputGmOffset += subRow * queryOutStride;
        scaleOffset += subRow;
    }
    Brcb(scaleBrcb, scaleOutputLocal, CeilDivT(row, blockAlign), {1, blockAlign});
    pipe_barrier(PIPE_V);

    SetFlag<HardEvent::V_MTE3>(EVENT_MTE3_V_0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_MTE3_V_0);

    DataCopyParams scaleOutCopyParams;
    scaleOutCopyParams.blockCount = row;
    scaleOutCopyParams.blockLen = sizeof(C);
    scaleOutCopyParams.srcStride = 0;
    scaleOutCopyParams.dstStride = (scaleOutStride - 1) * sizeof(C);
    DataCopyPad(scaleOutputGm, scaleBrcb, scaleOutCopyParams);
    SetFlag<HardEvent::MTE3_V>(EVENT_MTE3_V_0);

    WaitFlag<HardEvent::MTE3_V>(EVENT_MTE3_V_0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_MTE3_V_1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_V_MTE2_0);
}

}

#endif