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
 * \file service_rotary_position_embedding.h
 * \brief
 */

#ifndef SERVICE_ROTARY_POSITION_EMBEDDING_H
#define SERVICE_ROTARY_POSITION_EMBEDDING_H

#include "mla_prolog_comm.h"

namespace MlaProlog {

// 只支持对单个batch的处理 row为1
template <typename T, typename C, typename O>
__aicore__ inline void RotaryPosEmb(const GlobalTensor<T>& inputGm, const LocalTensor<C>& cosLocal,
                                    const LocalTensor<C>& sinLocal, int64_t stride, int64_t strideScale, int64_t row, int64_t col, 
                                    LocalTensor<uint8_t>& shareTmpUb, LocalTensor<O>& outputLocal,
                                    GlobalTensor<C> channelDeqScaleGm = GlobalTensor<C>(), float deQuantScale = -1) {

    int64_t cnt = row * col;

    // load kLocal [row, col]
    LocalTensor<T> kLocal = shareTmpUb.ReinterpretCast<T>();
    DataCopyExtParams copyParams{
        static_cast<uint16_t>(row),
        static_cast<uint32_t>(col * sizeof(T)),
        static_cast<uint32_t>((stride - col) * sizeof(T)),
        0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(kLocal, inputGm, copyParams, padParams);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    int64_t baseOffset;
    if constexpr (std::is_same<T, int32_t>::value){
        baseOffset = cnt;
    } else {
        baseOffset = cnt / 2;
    }
    // cast input to fp32
    LocalTensor<C> kFp32Local = shareTmpUb.ReinterpretCast<C>()[baseOffset];
    Cast(kFp32Local, kLocal, RoundMode::CAST_NONE, cnt);
    pipe_barrier(PIPE_V);


    LocalTensor<C> kFp32ReArrLocal = shareTmpUb.ReinterpretCast<C>()[baseOffset + cnt];
    LocalTensor<C> kFp32OutputLocal = shareTmpUb.ReinterpretCast<C>()[baseOffset + cnt * 2];
    uint64_t rsvdCnt = 0;
    if constexpr (std::is_same<T, int32_t>::value) { // 反量化
        DataCopyExtParams copyParams1{static_cast<uint16_t>(row), static_cast<uint32_t>(col * sizeof(C)),
                                      static_cast<uint32_t>((strideScale - col) * sizeof(C)), 0, 0};
        DataCopyPadExtParams<C> padParams1{false, 0, 0, 0};
        DataCopyPad(kFp32ReArrLocal, channelDeqScaleGm, copyParams1, padParams1); // 复用内存
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

        Muls(kFp32Local, kFp32Local, deQuantScale, cnt);
        pipe_barrier(PIPE_V);
        Mul(kFp32Local, kFp32Local, kFp32ReArrLocal, cnt);
        pipe_barrier(PIPE_V);
    }
    LocalTensor<C> kFp32OutputLocalSinTmp = shareTmpUb.ReinterpretCast<C>()[baseOffset + cnt * 3];
    GatherMask(kFp32ReArrLocal, kFp32Local, 1, true, 
                col * row, {1, 1, 0, 0}, rsvdCnt);
    GatherMask(kFp32ReArrLocal[cnt >> 1], kFp32Local, 2, true, 
                col * row, {1, 1, 0, 0}, rsvdCnt);
    pipe_barrier(PIPE_V);
    uint8_t blockNumPerRow = col / (32 / sizeof(C));
    uint8_t blockNumPerRowHalf = blockNumPerRow >> 1;
    Mul<C, true>(kFp32OutputLocal, kFp32ReArrLocal, cosLocal, col >> 1, row,
                 {1, 1, 1, blockNumPerRow, blockNumPerRowHalf, 0});
    Mul<C, true>(kFp32OutputLocal[col >> 1], kFp32ReArrLocal[cnt >> 1], cosLocal[col >> 1], 
                 col >> 1, row, {1, 1, 1, blockNumPerRow, blockNumPerRowHalf, 0});
    Mul<C, true>(kFp32OutputLocalSinTmp, kFp32ReArrLocal[cnt >> 1], sinLocal, 
                 col >> 1, row, {1, 1, 1, blockNumPerRow, blockNumPerRowHalf, 0});
    Mul<C, true>(kFp32OutputLocalSinTmp[col >> 1], kFp32ReArrLocal, sinLocal[col >> 1], 
                 col >> 1, row, {1, 1, 1, blockNumPerRow, blockNumPerRowHalf, 0});
    pipe_barrier(PIPE_V);
    Add(kFp32OutputLocal, kFp32OutputLocal, kFp32OutputLocalSinTmp, cnt);
    pipe_barrier(PIPE_V);

    if constexpr (std::is_same<O,C>::value) {
        DataCopy(outputLocal, kFp32OutputLocal, cnt);
        PipeBarrier<PIPE_V>();
    } else {
        Cast(outputLocal, kFp32OutputLocal, RoundMode::CAST_RINT, cnt);
        PipeBarrier<PIPE_V>();
    }
}

template <typename T, typename C, typename O>
__aicore__ inline void RotaryPosEmbPerHead(const GlobalTensor<T>& inputGm, const LocalTensor<C>& cosLocal,
                                    const LocalTensor<C>& sinLocal, int64_t stride, int64_t strideScale, int64_t row, int64_t col,
                                    LocalTensor<uint8_t>& shareTmpUb, LocalTensor<O>& outputLocal,
                                    GlobalTensor<C> channelDeqScaleGm = GlobalTensor<C>(), LocalTensor<float> deQuantScale = LocalTensor<float>()) {
    if (row == 0) {
        return;
    }

    int64_t cnt = row * col;
    LocalTensor<T> kLocal = shareTmpUb.ReinterpretCast<T>();
    DataCopyExtParams copyParams{
        static_cast<uint16_t>(row),
        static_cast<uint32_t>(col * sizeof(T)),
        static_cast<uint32_t>((stride - col) * sizeof(T)),
        0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(kLocal, inputGm, copyParams, padParams);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    int64_t baseOffset;
    if constexpr (std::is_same<T, int32_t>::value){
        baseOffset = cnt;
    } else {
        // C是ropeComputType始终是float类型，如果T是bf16类型其偏移只用float一半即可。
        baseOffset = cnt / 2;
    }

    // cast input to fp32
    LocalTensor<C> kFp32Local = shareTmpUb.ReinterpretCast<C>()[baseOffset];
    Cast(kFp32Local, kLocal, RoundMode::CAST_NONE, cnt);
    pipe_barrier(PIPE_V);

    LocalTensor<C> kFp32ReArrLocal = shareTmpUb.ReinterpretCast<C>()[baseOffset + cnt];
    LocalTensor<C> kFp32OutputLocal = shareTmpUb.ReinterpretCast<C>()[baseOffset + cnt * 2];
    uint64_t rsvdCnt = 0;
    if constexpr (std::is_same<T, int32_t>::value) { // 反量化
        DataCopyExtParams copyParams1{static_cast<uint16_t>(1), static_cast<uint32_t>(col * sizeof(C)),
                                      static_cast<uint32_t>((strideScale - col) * sizeof(C)), 0, 0};
        DataCopyPadExtParams<C> padParams1{false, 0, 0, 0};
        DataCopyPad(kFp32ReArrLocal, channelDeqScaleGm, copyParams1, padParams1); // 复用内存
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);

        uint8_t blockNumPerRow = col / (ALIGN_BLOCK_SIZE / sizeof(C));
        Mul(kFp32Local, kFp32Local, deQuantScale, col, row, {1, 1, 0, blockNumPerRow, blockNumPerRow, 1});
        pipe_barrier(PIPE_V);
        Mul(kFp32Local, kFp32Local, kFp32ReArrLocal, col, row, {1, 1, 1, blockNumPerRow, blockNumPerRow, 0});
        pipe_barrier(PIPE_V);
    }
    LocalTensor<C> kFp32OutputLocalSinTmp = shareTmpUb.ReinterpretCast<C>()[baseOffset + cnt * 3];
    GatherMask(kFp32ReArrLocal, kFp32Local, 1, true, col * row, {1, 1, 0, 0}, rsvdCnt);
    GatherMask(kFp32ReArrLocal[cnt >> 1], kFp32Local, 2, true, col * row, {1, 1, 0, 0}, rsvdCnt);
    pipe_barrier(PIPE_V);

    uint8_t blockNumPerRow = col / (ALIGN_BLOCK_SIZE / sizeof(C));
    uint8_t blockNumPerRowHalf = blockNumPerRow >> 1;
    uint8_t sinCosRepStride = col / (ALIGN_BLOCK_SIZE / sizeof(C));
    Mul<C, true>(kFp32OutputLocal, kFp32ReArrLocal, cosLocal, col >> 1, row,
                 {1, 1, 1, blockNumPerRow, blockNumPerRowHalf, sinCosRepStride});
    Mul<C, true>(kFp32OutputLocal[col >> 1], kFp32ReArrLocal[cnt >> 1], cosLocal[col >> 1], 
                 col >> 1, row, {1, 1, 1, blockNumPerRow, blockNumPerRowHalf, sinCosRepStride});
    Mul<C, true>(kFp32OutputLocalSinTmp, kFp32ReArrLocal[cnt >> 1], sinLocal, 
                 col >> 1, row, {1, 1, 1, blockNumPerRow, blockNumPerRowHalf, sinCosRepStride});
    Mul<C, true>(kFp32OutputLocalSinTmp[col >> 1], kFp32ReArrLocal, sinLocal[col >> 1], 
                 col >> 1, row, {1, 1, 1, blockNumPerRow, blockNumPerRowHalf, sinCosRepStride});
    pipe_barrier(PIPE_V);
    Add(kFp32OutputLocal, kFp32OutputLocal, kFp32OutputLocalSinTmp, cnt);
    pipe_barrier(PIPE_V);

    if constexpr (std::is_same<O,C>::value) {
        DataCopy(outputLocal, kFp32OutputLocal, cnt);
        PipeBarrier<PIPE_V>();
    } else {
        Cast(outputLocal, kFp32OutputLocal, RoundMode::CAST_RINT, cnt);
        PipeBarrier<PIPE_V>();
    }
}

template <typename I, typename T, typename C, typename O>
__aicore__ inline void RotaryPosEmbDequant(const GlobalTensor<T>& inputGm, const LocalTensor<C>& cosLocal,
                                    const LocalTensor<C>& sinLocal, int64_t stride, int64_t row, int64_t col, 
                                    LocalTensor<uint8_t>& shareTmpUb, LocalTensor<I>& outputLocal,
                                    const GlobalTensor<float> &dequantScale1Gm, float dequantScaleX) {
    int64_t cnt = row * col;

    // load kLocal [row, col]
    LocalTensor<T> kLocal = shareTmpUb.ReinterpretCast<T>();
    LocalTensor<C> xFp32Local = shareTmpUb.ReinterpretCast<C>();
    DataCopyExtParams copyParams{
        static_cast<uint16_t>(row),
        static_cast<uint32_t>(col * sizeof(T)),
        static_cast<uint32_t>((stride - col) * sizeof(T)),
        0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(kLocal, inputGm, copyParams, padParams);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    int64_t baseOffset;
    if constexpr (std::is_same<T, int32_t>::value){
        baseOffset = cnt;
    } else {
        baseOffset = cnt / 2;
    }
    // cast input to fp32
    LocalTensor<C> kFp32Local = shareTmpUb.ReinterpretCast<C>()[baseOffset];
    Cast(kFp32Local, kLocal, RoundMode::CAST_NONE, cnt);
    pipe_barrier(PIPE_V);


    LocalTensor<C> kFp32ReArrLocal = shareTmpUb.ReinterpretCast<C>()[baseOffset + cnt];
    LocalTensor<C> kFp32OutputLocal = shareTmpUb.ReinterpretCast<C>()[baseOffset + cnt * 2];
    uint64_t rsvdCnt = 0;
    if constexpr (std::is_same<T, int32_t>::value) { // 反量化
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(col * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

        LocalTensor<T> xInt32Local = shareTmpUb.ReinterpretCast<T>();
        LocalTensor<float> dequantScale1Local = xInt32Local[cnt + 8].template ReinterpretCast<float>();
        DataCopyPad(xInt32Local, inputGm, copyParams, padParams);

        DataCopyExtParams dequantCopyParams{1, static_cast<uint32_t>(col * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> dequantPadParams{false, 0, 0, 0};
        DataCopyPad(dequantScale1Local, dequantScale1Gm, dequantCopyParams, dequantPadParams);

        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        Cast(xFp32Local, xInt32Local, RoundMode::CAST_NONE, cnt);
        pipe_barrier(PIPE_V);
        Muls(xFp32Local, xFp32Local, dequantScaleX, cnt);
        pipe_barrier(PIPE_V);
        Mul(xFp32Local, xFp32Local, dequantScale1Local, cnt);
        pipe_barrier(PIPE_V);
    }
    LocalTensor<C> kFp32OutputLocalSinTmp = shareTmpUb.ReinterpretCast<C>()[baseOffset + cnt * 3];
    GatherMask(kFp32ReArrLocal, kFp32Local, 1, true,
                col*row, {1, 1, 0, 0}, rsvdCnt);
    GatherMask(kFp32ReArrLocal[cnt >> 1], kFp32Local, 2, true,
            col*row, {1, 1, 0, 0}, rsvdCnt);
    pipe_barrier(PIPE_V);
    uint8_t blockNumPerRow = col / (32 / sizeof(C));
    uint8_t blockNumPerRowHalf = blockNumPerRow >> 1;
    Mul<C,true>(kFp32OutputLocal, kFp32ReArrLocal, cosLocal, col >> 1, row,
                {1, 1, 1, blockNumPerRow, blockNumPerRowHalf, 0});
    Mul<C,true>(kFp32OutputLocal[col >> 1], kFp32ReArrLocal[cnt >> 1], cosLocal[col >> 1],
                col >> 1, row, {1, 1, 1, blockNumPerRow, blockNumPerRowHalf, 0});
    Mul<C,true>(kFp32OutputLocalSinTmp, kFp32ReArrLocal[cnt >> 1], sinLocal,
                col >> 1, row, {1, 1, 1, blockNumPerRow, blockNumPerRowHalf, 0});
    Mul<C,true>(kFp32OutputLocalSinTmp[col >> 1], kFp32ReArrLocal, sinLocal[col >> 1],
                col >> 1, row, {1, 1, 1, blockNumPerRow, blockNumPerRowHalf, 0});
    pipe_barrier(PIPE_V);
    Add(kFp32OutputLocal, kFp32OutputLocal, kFp32OutputLocalSinTmp, cnt);
    pipe_barrier(PIPE_V);

    if constexpr (std::is_same<O,C>::value){
        DataCopy(outputLocal, kFp32OutputLocal, cnt);
        PipeBarrier<PIPE_V>();
    }else{
        Cast(outputLocal, kFp32OutputLocal, RoundMode::CAST_RINT, cnt);
        PipeBarrier<PIPE_V>();
    }
}

template <typename T, typename C, typename O>
__aicore__ inline void RopePostQuantPerChannel(LocalTensor<T> &inputLocal, GlobalTensor<C> &quantScaleGm,
                                               int64_t stride, int64_t row, int64_t col,
                                               LocalTensor<uint8_t> &shareTmpUb, LocalTensor<O> &outputLocal) {
    int64_t cnt = row * col;
    LocalTensor<C> quantScaleLocal = shareTmpUb.ReinterpretCast<C>();
    DataCopyExtParams copyParams{static_cast<uint16_t>(row), static_cast<uint32_t>(col * sizeof(C)),
                                 static_cast<uint32_t>((stride - col) * sizeof(C)), 0, 0};
    DataCopyPadExtParams<C> padParams{false, 0, 0, 0};
    DataCopyPad(quantScaleLocal, quantScaleGm, copyParams, padParams);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    LocalTensor<C> inFp32;
    if constexpr (std::is_same<T,float>::value) {
        inFp32 = inputLocal;
    } else {
        inFp32 = shareTmpUb.ReinterpretCast<C>()[cnt];
        Cast(inFp32, inputLocal, RoundMode::CAST_NONE, cnt);
        pipe_barrier(PIPE_V);
    }
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    Mul(inFp32, inFp32, quantScaleLocal, cnt);
    pipe_barrier(PIPE_V);

    LocalTensor<int32_t> tmpInt32 = shareTmpUb.ReinterpretCast<int32_t>();
    LocalTensor<half> tmpHalf = shareTmpUb.ReinterpretCast<half>()[cnt];
    pipe_barrier(PIPE_V);
    Cast(tmpInt32, inFp32, RoundMode::CAST_RINT, cnt);
    pipe_barrier(PIPE_V);
    SetDeqScale(static_cast<half>(1.0));
    pipe_barrier(PIPE_V);
    Cast(tmpHalf, tmpInt32, RoundMode::CAST_ROUND, cnt);
    pipe_barrier(PIPE_V);
    Cast(outputLocal, tmpHalf, RoundMode::CAST_TRUNC, cnt);
    pipe_barrier(PIPE_V);
}

// Qr post process for Qn quant output, mapping the value range to quant scale range
// T = QrOutputType -> bf16
// C = dequantScaleQNopeType -> fp32
// out = x * quantScaleCkv / dequantScaleQn
// where x.shape = [row, col], quantScaleCkv.shape = [1, 1], dequantScaleQn.shape = [row, 1]
template <typename T, typename C>
__aicore__ inline void RotaryPostProcess(const GlobalTensor<T>& inputGm, const GlobalTensor<C>& dequantScaleQnGm,
                                         LocalTensor<uint8_t>& shareTmpUb, float quantScaleCkv, int64_t row, int64_t col,
                                         const GlobalTensor<T>& outputGm, int64_t qrOutputStride, int64_t dequantScaleStride) {
    constexpr uint8_t inputBlockElementNum = (ALIGN_BLOCK_SIZE / sizeof(T));
    constexpr uint8_t computeBlockElementNum = (ALIGN_BLOCK_SIZE / sizeof(C));

    uint64_t rowStepSize = 64; // 64: maximum rows per step
    uint64_t subRow = row < rowStepSize ? row : rowStepSize;
    uint64_t loopCnt = (row + subRow - 1) / subRow;
    uint64_t lastSubRow = row - (loopCnt - 1) * subRow;
    uint32_t brcbCnt = subRow * (ALIGN_BLOCK_SIZE / sizeof(C));
    uint32_t computeSize = subRow * col;

    uint16_t copyBlockLen = col / inputBlockElementNum;
    uint16_t copyStride = (qrOutputStride - col) / inputBlockElementNum;

    LocalTensor<T> qrInputLocal = shareTmpUb.ReinterpretCast<T>();
    LocalTensor<T> outputLocal = qrInputLocal[computeSize + inputBlockElementNum];
    LocalTensor<C> qrFp32Local = outputLocal[computeSize + inputBlockElementNum].template ReinterpretCast<C>();
    LocalTensor<C> dequantScaleLocal = qrFp32Local[computeSize+ computeBlockElementNum];
    LocalTensor<C> dequantScaleBrcbLocal = dequantScaleLocal[brcbCnt + computeBlockElementNum];
    LocalTensor<C> reciprocalLocal = dequantScaleBrcbLocal[brcbCnt + computeBlockElementNum];

    DataCopyParams inputParams;
    inputParams.blockCount = subRow;
    inputParams.blockLen = copyBlockLen;
    inputParams.srcStride = copyStride;
    inputParams.dstStride = 0;

    DataCopyExtParams dequantCopyParams;
    dequantCopyParams.blockCount = subRow;
    dequantCopyParams.blockLen = sizeof(C);
    dequantCopyParams.srcStride = (dequantScaleStride - 1) * sizeof(C);
    dequantCopyParams.dstStride = 0;
    DataCopyPadExtParams<C> dequantPadParams{false, 0, 0, 0};

    DataCopyParams outputParams;
    outputParams.blockCount = subRow;
    outputParams.blockLen = copyBlockLen;
    outputParams.srcStride = 0;
    outputParams.dstStride = copyStride;

    uint64_t inputGmOffset = 0;
    uint64_t dequantScaleGmOffset = 0;

    // BS 循环
    for (uint64_t loopIdx = 0; loopIdx < loopCnt; loopIdx++) {
        if (loopIdx == (loopCnt - 1) && subRow != lastSubRow) {
            subRow = lastSubRow;
            computeSize = subRow * col;
            outputParams.blockCount = subRow;
            inputParams.blockCount = subRow;
        }

        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);

        DataCopy(qrInputLocal, inputGm[inputGmOffset], inputParams);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        DataCopyPad(dequantScaleBrcbLocal, dequantScaleQnGm[dequantScaleGmOffset], dequantCopyParams, dequantPadParams);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID3);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Cast(qrFp32Local, qrInputLocal, RoundMode::CAST_NONE, computeSize);

        Duplicate(reciprocalLocal, quantScaleCkv, subRow * computeBlockElementNum);
        pipe_barrier(PIPE_V);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
        // cal: quantScaleCkv / dequantScaleQn
        Div(reciprocalLocal, reciprocalLocal, dequantScaleBrcbLocal, subRow * computeBlockElementNum);
        pipe_barrier(PIPE_V);

        // cal: x * quantScaleCkv / dequantScaleQn
        RowMuls(qrFp32Local, qrFp32Local, reciprocalLocal, (uint32_t)subRow, (uint32_t)col, (uint32_t)col);
        pipe_barrier(PIPE_V);

        Cast(outputLocal, qrFp32Local, RoundMode::CAST_RINT, computeSize);
        pipe_barrier(PIPE_V);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        DataCopy(outputGm[inputGmOffset], outputLocal, outputParams);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);

        inputGmOffset += subRow * qrOutputStride;
        dequantScaleGmOffset += subRow * dequantScaleStride;
    }
}

}

#endif