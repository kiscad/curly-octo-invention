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
                                    const LocalTensor<C>& sinLocal, int64_t stride, int64_t row, int64_t col, 
                                    LocalTensor<uint8_t>& shareTmpUb, LocalTensor<O>& outputLocal) {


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

    // cast input to fp32
    LocalTensor<C> kFp32Local = shareTmpUb.ReinterpretCast<C>()[cnt / 2];
    Cast(kFp32Local, kLocal, RoundMode::CAST_NONE, cnt);
    pipe_barrier(PIPE_V);


    LocalTensor<C> kFp32ReArrLocal = shareTmpUb.ReinterpretCast<C>()[cnt / 2 + cnt];
    LocalTensor<C> kFp32OutputLocal = shareTmpUb.ReinterpretCast<C>()[cnt / 2 + cnt * 2];
    uint64_t rsvdCnt = 0;
    for (int64_t i = 0; i < row; ++i) {
        GatherMask(kFp32ReArrLocal[i * col], kFp32Local[i * col], 1, true, 
            col, {1, 1, static_cast<uint16_t>(row), 0}, rsvdCnt);
        pipe_barrier(PIPE_V);
        GatherMask(kFp32ReArrLocal[i * col + col / 2], kFp32Local[i * col], 2, true, 
            col, {1, 1, static_cast<uint16_t>(row), 0}, rsvdCnt);
        pipe_barrier(PIPE_V);
        Mul<C>(kFp32OutputLocal[i * col], kFp32ReArrLocal[i * col], cosLocal, col);
        pipe_barrier(PIPE_V);
    }

    for (int64_t i = 0; i < row; ++i) {
        GatherMask(kFp32ReArrLocal[i * col], kFp32Local[i * col], 2, true, 
            col, {1, 1, static_cast<uint16_t>(row), 0}, rsvdCnt);
        pipe_barrier(PIPE_V);
        GatherMask(kFp32ReArrLocal[i * col + col / 2], kFp32Local[i * col], 1, true, 
            col, {1, 1, static_cast<uint16_t>(row), 0}, rsvdCnt);
        pipe_barrier(PIPE_V);
        Muls<C>(kFp32ReArrLocal[i * col], kFp32ReArrLocal[i * col], -1.0f, col /2);
        pipe_barrier(PIPE_V);
        Mul<C>(kFp32ReArrLocal[i * col], kFp32ReArrLocal[i * col], sinLocal, col);
        pipe_barrier(PIPE_V);
    }

    Add(kFp32OutputLocal, kFp32OutputLocal, kFp32ReArrLocal, cnt);
    PipeBarrier<PIPE_V>();

    Cast(outputLocal, kFp32OutputLocal, RoundMode::CAST_RINT, cnt);
    PipeBarrier<PIPE_V>();
}

}

#endif