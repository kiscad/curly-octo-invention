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
    constexpr float maxInt8 = 127.0;

    LocalTensor<T> inputHalf = shareTmpUb.ReinterpretCast<T>();
    LocalTensor<C> inputLocal = inputHalf[computeSize].template ReinterpretCast<C>();
    LocalTensor<C> inputCopy = inputLocal[computeSize];
    LocalTensor<C> outputLocal = inputCopy[computeSize];
    LocalTensor<C> maxInt8Tensor = outputLocal[computeSize];
    LocalTensor<C> rowMaxBrcb = maxInt8Tensor[brcbCnt];
    LocalTensor<C> scaleOutputLocal = rowMaxBrcb[brcbCnt * blockAlign];
    LocalTensor<C> scaleBrcb = scaleOutputLocal[Align(row, blockAlign)];

    Duplicate(maxInt8Tensor, static_cast<C>(maxInt8), subRow);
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

template <typename T, typename C, typename O>
__aicore__ inline void DynamicQuantWithRopePostProcess(
    // Dynamic Quant 入参
    const GlobalTensor<T>& inputGm,  uint64_t row, uint64_t col, LocalTensor<uint8_t>& shareTmpUb, 
    const GlobalTensor<C>& scaleOutputGm, const GlobalTensor<O>& outputGm, uint64_t scaleOutStride, uint64_t queryOutStride,
    // Rope Post Process 入参
    const GlobalTensor<T>& inputGmRope, float quantScaleCkvRope, uint64_t colRope,
    const GlobalTensor<T>& outputGmRope, uint64_t qrOutputStrideRope) {
    // 常量
    constexpr uint64_t computeBlockAlign = (ALIGN_BLOCK_SIZE / sizeof(C));
    constexpr uint64_t inputBlockAlign = (ALIGN_BLOCK_SIZE / sizeof(T));
    constexpr uint64_t outputBlockAlign = (ALIGN_BLOCK_SIZE / sizeof(O));
    constexpr float maxInt8 = 127.0;
    // Dynamic Quant 局部变量
    uint64_t rowStepSize = 16; // 单次处理最大行数
    uint64_t subRow = row < rowStepSize ? row : rowStepSize;
    uint64_t loopCnt = CeilDivT(row, subRow);
    uint64_t lastSubRow = row - (loopCnt - 1) * subRow;
    uint32_t computeSize = subRow * col;
    uint32_t brcbCnt = Align(subRow, computeBlockAlign);

    // Rope Post Process 局部变量
    uint64_t rowStepSizeRope = 64; // 单次处理最大行数
    uint64_t subRowRope = row < rowStepSizeRope ? row : rowStepSizeRope;
    uint64_t loopCntRope = CeilDivT(row, subRowRope);
    uint64_t lastSubRowRope = row - (loopCntRope - 1) * subRowRope;
    uint32_t brcbCntRope = Align(subRowRope, computeBlockAlign);
    uint32_t computeSizeRope = subRowRope * colRope;
    uint32_t loadRopeGmSize = row * colRope;

    // Dynamic Quant & Rope Post Process UB Buffer分配
    LocalTensor<T> inputHalf = shareTmpUb.ReinterpretCast<T>();
    LocalTensor<T> qrInputLocal = inputHalf[computeSize];
    LocalTensor<T> outputLocalRope = qrInputLocal[loadRopeGmSize + inputBlockAlign];

    LocalTensor<C> inputLocal = outputLocalRope[computeSizeRope + inputBlockAlign].template ReinterpretCast<C>();
    LocalTensor<C> inputCopy = inputLocal[computeSize];
    LocalTensor<C> outputLocal = inputCopy[computeSize];
    LocalTensor<C> maxInt8Tensor = outputLocal[computeSize];
    LocalTensor<C> rowMaxBrcb = maxInt8Tensor[brcbCnt];
    LocalTensor<C> scaleOutputLocal = rowMaxBrcb[brcbCnt * computeBlockAlign];
    LocalTensor<C> scaleBrcb = scaleOutputLocal[Align(row, computeBlockAlign)];

    // Rope Post Process流程在Dynamic Quant流程结束，两者UB Buffer不会同时使用，故可以从起始位置开始重新计算，减少UB Buffer使用
    LocalTensor<C> qrFp32Local = inputLocal;
    LocalTensor<C> reciprocalLocal = qrFp32Local[computeSizeRope + computeBlockAlign];

    // Dynamic Quant
    Duplicate(maxInt8Tensor, static_cast<C>(maxInt8), brcbCnt);
    pipe_barrier(PIPE_V);

    constexpr uint32_t EVENT_V_MTE2_0 = EVENT_ID0;
    constexpr uint32_t EVENT_V_MTE2_1 = EVENT_ID3;
    constexpr uint32_t EVENT_MTE3_V_0 = EVENT_ID0;
    constexpr uint32_t EVENT_MTE3_V_1 = EVENT_ID3;
    constexpr uint32_t EVENT_MTE3_V_2 = EVENT_ID4;

    DataCopyParams outParams;
    outParams.blockLen = col / outputBlockAlign;
    outParams.blockCount = subRow;
    outParams.dstStride = (queryOutStride - col) / outputBlockAlign;
    outParams.srcStride = 0;

    DataCopyParams inputParams;
    inputParams.blockLen = col / inputBlockAlign;
    inputParams.blockCount = subRow;
    inputParams.dstStride = 0;
    inputParams.srcStride = (queryOutStride - col) / inputBlockAlign;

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

        Brcb(rowMaxBrcb, inputCopy, CeilDivT(subRow, computeBlockAlign), {1, computeBlockAlign});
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
    Brcb(scaleBrcb, scaleOutputLocal, CeilDivT(row, computeBlockAlign), {1, computeBlockAlign});
    pipe_barrier(PIPE_V);

    DataCopyParams scaleOutCopyParams;
    scaleOutCopyParams.blockCount = row;
    scaleOutCopyParams.blockLen = sizeof(C);
    scaleOutCopyParams.srcStride = 0;
    scaleOutCopyParams.dstStride = (scaleOutStride - 1) * sizeof(C);

    SetFlag<HardEvent::V_MTE3>(EVENT_MTE3_V_0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_MTE3_V_0);
    DataCopyPad(scaleOutputGm, scaleBrcb, scaleOutCopyParams);

    // Rope Post Process
    LocalTensor<C> dequantScaleBrcbLocal = scaleBrcb;

    DataCopyParams inputParamsRope;
    inputParamsRope.blockLen = colRope / inputBlockAlign;
    inputParamsRope.blockCount = row;
    inputParamsRope.srcStride = (qrOutputStrideRope - colRope) / inputBlockAlign;
    inputParamsRope.dstStride = 0;

    DataCopyParams outputParamsRope;
    outputParamsRope.blockLen = colRope / inputBlockAlign;
    outputParamsRope.blockCount = subRowRope;
    outputParamsRope.srcStride = 0;
    outputParamsRope.dstStride = (qrOutputStrideRope - colRope) / inputBlockAlign;

    uint64_t inputGmRopeOffset = 0;
    uint64_t dequantScaleOffset = 0;
    uint64_t inputLocalRopeOffset = 0;

    WaitFlag<HardEvent::V_MTE2>(EVENT_V_MTE2_1);
    DataCopy(qrInputLocal, inputGmRope, inputParamsRope);

    // BS 循环
    for (uint64_t loopIdx = 0; loopIdx < loopCntRope; loopIdx++) {
        if (loopIdx == (loopCntRope - 1) && subRowRope != lastSubRowRope) {
            subRowRope = lastSubRowRope;
            computeSizeRope = subRowRope * colRope;
            outputParamsRope.blockCount = subRowRope;
        }

        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);

        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

        Cast(qrFp32Local, qrInputLocal[inputLocalRopeOffset], RoundMode::CAST_NONE, computeSizeRope);
        pipe_barrier(PIPE_V);

        Duplicate(reciprocalLocal, quantScaleCkvRope, subRowRope * computeBlockAlign);
        pipe_barrier(PIPE_V);

        // cal: quantScaleCkv / dequantScaleQn
        Div(reciprocalLocal, reciprocalLocal, dequantScaleBrcbLocal[dequantScaleOffset], subRowRope * computeBlockAlign);
        pipe_barrier(PIPE_V);

        // cal: x * quantScaleCkv / dequantScaleQn
        RowMuls(qrFp32Local, qrFp32Local, reciprocalLocal, (uint32_t)subRowRope, (uint32_t)colRope, (uint32_t)colRope);
        pipe_barrier(PIPE_V);

        Cast(outputLocalRope, qrFp32Local, RoundMode::CAST_RINT, computeSizeRope);
        pipe_barrier(PIPE_V);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);

        DataCopy(outputGmRope[inputGmRopeOffset], outputLocalRope, outputParamsRope);

        inputLocalRopeOffset += subRowRope * colRope;
        inputGmRopeOffset += subRowRope * qrOutputStrideRope;
        dequantScaleOffset += subRowRope * computeBlockAlign;
    }

    SetFlag<HardEvent::V_MTE2>(EVENT_V_MTE2_1);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_MTE3_V_0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_MTE3_V_0);
}

}

#endif