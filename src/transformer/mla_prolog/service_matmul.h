/* *
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file service_matmul.h
 * \brief
 */

#ifndef SERVICE_MATMUL_H
#define SERVICE_MATMUL_H

#include "mla_prolog_comm.h"

namespace MlaProlog {
#ifdef USE_MM_API_MLAP
template <typename T, typename O, typename MMType>
__aicore__ inline void Matmul(MMType &mm, const GlobalTensor<T> &tensorAGm, const GlobalTensor<T> &tensorBGm,
    const GlobalTensor<O> &tensorCGm, const MMParams &para)
{
    // mmQn实际计算单核k=128, 输入orgk为192
    if (para.needSetOrgShape) {
      mm.SetOrgShape(para.orgM, para.orgN, para.orgKa, para.orgKb, para.orgKc);
    }
    mm.SetSingleShape(para.m, para.n, para.k);
    mm.SetTensorA(tensorAGm);
    mm.SetTensorB(tensorBGm);
    mm.IterateAll(tensorCGm);
    mm.End();
}
#else
template <typename T, typename O>
__aicore__ inline void Matmul(const GlobalTensor<T> &tensorAGm, const GlobalTensor<T> &tensorBGm,
    const GlobalTensor<O> &tensorCGm, const MMParm &para)
{
  uint32_t mInput = 32;
  uint32_t nInput = 64;
  uint32_t kInput = 1024;
  
  uint32_t mSize = Align(mInput, 16U);
  uint32_t nSize = BlockAlign<T>(nInput);

  // 原始矩阵k较大，切k到512， 保证加载到L1有足够空间
  uint32_t kL1SplitSize = 512;
  uint32_t kL1loops = (kInput + kL1SplitSize - 1) / kL1SplitSize;
  uint32_t subKL1Size = kL1SplitSize;

  WaitFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
  LocalTensor<O> cL0Tensor = cL0TensorPingPong[(cL0BufIter % 2) * (L0C_PP_SIZE / sizeof(O))];
  for (uint32_t kL1 = 0; kL1 < kL1loops; kL1++) {
    if (kL1 == kL1loops - 1) {
      subKL1Size = Align(kL1Tail, 16U);
    }
    WaitFlag<HardEvent::MTE1_MTE2>(P_EVENT0 + (pL1BufIter % 2));
    LocalTensor<T> aL1Tensor = pL1Tensor[(pL1BufIter % 2) * (L1_P_SIZE / sizeof(T))];
    auto tensorAGmForL1 = tensorAGm[kL1 * kL1SplitSize];
    CopyGmToL1(aL1Tensor, tensorAGmForL1, mSize, subKL1Size, kInput);
    SetFlag<HardEvent::MTE2_MTE1>(P_EVENT0 + (pL1BufIter % 2)); 
    WaitFlag<HardEvent::MTE2_MTE1>(P_EVENT0 + (pL1BufIter % 2)); 

    WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + (kvL1BufIter % 2));
    LocalTensor<T> bL1Tensor = kvL1Tensor[(kvL1BufIter % 2) * (L1_KV_SIZE / sizeof(T))];
    auto tensorBGmForL1 = tensorBGm[kL1 * nInput * kL1SplitSize];
    CopyGmToL1(bL1Tensor, tensorBGmForL1, subKL1Size, nInput, nInput);
    SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + (kvL1BufIter % 2)); 
    WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + (kvL1BufIter % 2));

    // 切k
    uint32_t kSplitSize = 256;
    uint32_t kloops = (subKL1Size + kSplitSize - 1) / kSplitSize;
    uint32_t kTail = subKL1Size - (kloops - 1) * kSplitSize;
    uint32_t subKSize = kSplitSize;
    uint32_t subKSizeAct = kSplitSize;

    for (uint32_t k  = 0; k < kloops; k++) {
      if (k == kloops - 1) {
        subKSizeAct = kTail;
        subKSize = Align(kTail, 16U);
      }
        WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
        LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[(aL0BufIter % 2) *(L0A_PP_SIZE / sizeof(T))];
        LoadDataMm2A(aL0Tensor, aL1Tensor, k, subKSize);
        SetFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);
        WaitFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);

        WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
        LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[(bL0BufIter % 2) *(L0B_PP_SIZE / sizeof(T))];
        LoadDataMm2B(bL0Tensor, bL1Tensor, k, nInput, subKSize);
        SetFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);
        WaitFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);
        
        MmadParams mmadParams;
        mmadParams.m = mSize;
        mmadParams.n = nInput;
        mmadParams.k = subKSize;
        mmadParams.cmatrixInitVal = ((kL1 == 0) && (k == 0));
        mmadParams.cmatrixSource = false;

        LocalTensor<O> destL0C = cL0Tensor;

        Mmad(destL0C, aL0Tensor, bL0Tensor, mmadParams);

        PipeBarrier<PIPE_M>();

        SetFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
        bL0BufIter++;

        SetFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
        aL0BufIter++;
      }
      SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + (kvL1BufIter % 2));
      kvL1BufIter++;
      SetFlag<HardEvent::MTE1_MTE2>(P_EVENT0 + (pL1BufIter % 2));
      pL1BufIter++;
  }

  SetFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);
  WaitFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);

  FixpipeParamsV220 fixParams;
  fixParams.nSize = nInput; // 实现切片大小
  fixParams.mSize = mInput; // msdIterNum * gSize; // 有效数据不足16行，只需要输出部分行即可
  fixParams.srcStride = mSize; // ((fixParams.mSize + 15) / 16) * 16
  fixParams.dstStride = nInput; // headdimAlign mm2ResGm两行之间的间隔
  fixParams.ndNum = 1;

  fixParams.quantPre = QuantMode_t::F322F16;
  Fixpipe(tensorCGm, cL0Tensor, fixParams);

  SetFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
  cL0BufIter++;
}
#endif
}


#endif