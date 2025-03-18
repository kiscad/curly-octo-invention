/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file grouped_matmul_antiquant_a8w4_msd_pre.h
 * \brief
 */

#ifndef ASCENDC_GROUPED_MATMUL_ANTIQUANT_A8W4_MSD_PRE_H
#define ASCENDC_GROUPED_MATMUL_ANTIQUANT_A8W4_MSD_PRE_H

#include "kernel_operator.h"
#ifdef GMM_ANTI_QUANT_A8W4_MSD
namespace GROUPED_MATMUL{
using namespace AscendC;
#define BUFFER_NUM_A8W4_PRE 1
class GMMA8W4PreProcess {
public:
    __aicore__ inline GMMA8W4PreProcess(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GMMBaseParams& tilingData, TPipe *pipe);
    __aicore__ inline void Process();
private:
    TQue<QuePosition::VECIN, BUFFER_NUM_A8W4_PRE> vecInQueueX, vecInQueueXBak;
    TQue<QuePosition::VECOUT, BUFFER_NUM_A8W4_PRE> vecOutQueueA1;
    TQue<QuePosition::VECOUT, BUFFER_NUM_A8W4_PRE> vecOutQueueA2;

    TQue<QuePosition::VECOUT, BUFFER_NUM_A8W4_PRE> vecOutQueueA3;
    TQue<QuePosition::VECOUT, BUFFER_NUM_A8W4_PRE> vecOutQueueA4;
    TQue<QuePosition::VECOUT, BUFFER_NUM_A8W4_PRE> vecOutQueueA5;
    TQue<QuePosition::VECOUT, BUFFER_NUM_A8W4_PRE> vecOutQueue0F;

    LocalTensor<int8_t> xTensor;
    LocalTensor<half> xHighHalfTensor;
    LocalTensor<half> xLowHalfTensor;
    LocalTensor<half> xLowHalfTensor2;
    LocalTensor<int4b_t> xHighI4Tensor;
    LocalTensor<int4b_t> xLowI4Tensor;
    LocalTensor<int16_t> xLowI16Tensor;
    GlobalTensor<int8_t> xGm;
    GlobalTensor<int8_t> yGm;
    uint32_t vM;
    uint32_t vK;
    uint32_t vKAlign;
    uint32_t usedCoreNum;
    uint32_t eachCoreTask; // = vM / usedCoreNum
    uint32_t tailCoreId; // = vM - usedCoreNum * eachCoreTask;
    uint32_t coreId;
    uint32_t currentNum;
    uint32_t startNum;
    const int TWO = 2;
    const int EIGHT = 8;
};

__aicore__ inline void GMMA8W4PreProcess::Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GMMBaseParams& tilingData, TPipe *pipe){
    xGm.SetGlobalBuffer(GetTensorAddr<int8_t>(0, x));
    yGm.SetGlobalBuffer(GetTensorAddr<int8_t>(0, y));

    vM = tilingData.m;
    vK = tilingData.k;
    pipe->InitBuffer(vecInQueueX, BUFFER_NUM_A8W4_PRE, vK * sizeof(int8_t)); // 2KB
    pipe->InitBuffer(vecOutQueueA1, BUFFER_NUM_A8W4_PRE, vK * sizeof(int4b_t)); // 1KB
    
    pipe->InitBuffer(vecOutQueueA2, BUFFER_NUM_A8W4_PRE, vK * sizeof(int4b_t)); // 1KB
    
    pipe->InitBuffer(vecOutQueueA3, BUFFER_NUM_A8W4_PRE, vK * sizeof(half)); // 4 KB
    pipe->InitBuffer(vecOutQueueA4, BUFFER_NUM_A8W4_PRE, vK * sizeof(half)); // 4 KB
    pipe->InitBuffer(vecOutQueueA5, BUFFER_NUM_A8W4_PRE, vK * sizeof(half)); // 4 KB

    constexpr int BUFFER_SIZE_256B = 128 * sizeof(int16_t);
    pipe->InitBuffer(vecOutQueue0F, BUFFER_NUM_A8W4_PRE, BUFFER_SIZE_256B); // 256 B

    usedCoreNum = tilingData.usedCoreNumA8W4Pre;
    eachCoreTask = tilingData.eachCoreTaskA8W4Pre;
    tailCoreId = tilingData.tailCoreIdA8W4Pre;

    coreId = GetBlockIdx();
    currentNum = coreId < tailCoreId ? eachCoreTask : eachCoreTask - 1;
    startNum = coreId < tailCoreId ? eachCoreTask * coreId : (eachCoreTask-1) * (coreId) + tailCoreId;
}

__aicore__ inline void GMMA8W4PreProcess::Process()
{
    if (coreId >= usedCoreNum) { return; }
    constexpr int32_t MASK = 128;
    xTensor = vecInQueueX.AllocTensor<int8_t>();
    xHighI4Tensor = vecOutQueueA1.AllocTensor<int4b_t>();
    xLowI4Tensor = vecOutQueueA2.AllocTensor<int4b_t>();

    xHighHalfTensor = vecOutQueueA3.AllocTensor<half>();
    xLowHalfTensor = vecOutQueueA4.AllocTensor<half>();
    xLowHalfTensor2 = vecOutQueueA5.AllocTensor<half>();
    xLowI16Tensor = vecOutQueue0F.AllocTensor<int16_t>();
    Duplicate(xLowI16Tensor, static_cast<int16_t>(0x0F0F), MASK);   // get rid of high 4 bits in every int8

    const size_t LEN_128 = 128;     // 16bit operator
    const size_t LEN_VK = (vK / 2) / 128;   // align to 128
    const half one_eight = static_cast<half>(0.0625);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    for(int xloop = startNum; xloop < startNum + currentNum; xloop++){
        uint64_t startAddr = xloop * vK;
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopy(xTensor, xGm[startAddr], vK);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(xHighHalfTensor, xTensor, AscendC::RoundMode::CAST_NONE, vK);
        pipe_barrier(PIPE_V);
        Muls(xHighHalfTensor, xHighHalfTensor, one_eight, vK);
        pipe_barrier(PIPE_V);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        Cast(xHighI4Tensor, xHighHalfTensor, AscendC::RoundMode::CAST_FLOOR, vK);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm[startAddr], xHighI4Tensor.ReinterpretCast<int8_t>(), vK / 2);  // 2: size int8 -> int4
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        And(xLowHalfTensor.ReinterpretCast<int16_t>(), xTensor.ReinterpretCast<int16_t>(), xLowI16Tensor, LEN_128, LEN_VK, {1,1,1,8,8,0});
        pipe_barrier(PIPE_V);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        Cast(xLowHalfTensor2.ReinterpretCast<half>(), xLowHalfTensor.ReinterpretCast<int8_t>(), AscendC::RoundMode::CAST_NONE, vK);
        pipe_barrier(PIPE_V);
        const half MINUS_EIGHT = static_cast<half>(-8);     // shrink 0~15 to -8~7
        Adds(xHighHalfTensor, xLowHalfTensor2, MINUS_EIGHT, vK);
        pipe_barrier(PIPE_V);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        Cast(xLowI4Tensor, xHighHalfTensor.ReinterpretCast<half>(), AscendC::RoundMode::CAST_NONE, vK);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        DataCopy(yGm[startAddr + vK / TWO], xLowI4Tensor.ReinterpretCast<int8_t>(), vK / TWO);                          
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);

    vecInQueueX.FreeTensor(xTensor);
    vecOutQueueA1.FreeTensor(xHighI4Tensor);
    vecOutQueueA2.FreeTensor(xLowI4Tensor);

    vecOutQueueA3.FreeTensor(xHighHalfTensor);
    vecOutQueueA4.FreeTensor(xLowHalfTensor);
    vecOutQueueA5.FreeTensor(xLowHalfTensor2);
    vecOutQueue0F.FreeTensor(xLowI16Tensor);
}

} // namespace
#endif
#endif