/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ifa_service_matmul_kv_nz_amla.h
 * \brief
 */
#ifndef IFA_SERVICE_MATMUL_KV_NZ_AMLA_H
#define IFA_SERVICE_MATMUL_KV_NZ_AMLA_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "ifa_public_define.h"

template <typename IFAT>
class IfaMatmulKvNzAmla {
public:
    // 中间计算数据类型为float，高精度模式
    using T = float;
    using N_UPDATE_T = int32_t;

    using Q_T = typename IFAT::queryType;
    using KV_T = typename IFAT::kvType;
    using OUT_T = typename IFAT::outputType;
    using ORIGIN_T = typename IFAT::orginalType;
    static constexpr bool PAGE_ATTENTION = IFAT::pageAttention;
    static constexpr bool KV_CONTINUOUS = IFAT::kvContinuous;
    static constexpr bool FLASH_DECODE = IFAT::flashDecode;
    static constexpr LAYOUT LAYOUT_T = IFAT::layout;
    static constexpr LAYOUT KV_LAYOUT_T = IFAT::kvLayout;
    static constexpr uint8_t PER_CHANNEL_MODE = 0; // 伪量化: K V per-channel
    static constexpr uint8_t PER_TOKEN_MODE = 1; // 伪量化: K V per-token
    static constexpr uint8_t PER_CHANNEL_TOKEN_MODE = 2; // 伪量化: K per-channel and V per-token
    static constexpr uint8_t ANTIQUANT_MODE = IFAT::antiquantMode;
    static constexpr bool SHARED_PREFIX = IFAT::sharedPrefix;
    static constexpr AMLAMODE AMLA = IFAT::isAMla;

    static constexpr bool ANTIQUANT = !IsSameType<Q_T, KV_T>::value;
    static constexpr bool KVINT4 = IsSameType<KV_T, int4b_t>::value;
    static constexpr bool QUANT = (IsSameType<Q_T, KV_T>::value && IsSameType<KV_T, int8_t>::value);
    static constexpr bool ANTIQUANT_PER_CHANNEL_TOKEN = (ANTIQUANT && (ANTIQUANT_MODE == PER_CHANNEL_TOKEN_MODE));
    static constexpr bool ANTIQUANT_PER_TOKEN = (ANTIQUANT && (ANTIQUANT_MODE == PER_TOKEN_MODE));
    static constexpr bool ANTIQUANT_PER_CHANNEL = (ANTIQUANT && (ANTIQUANT_MODE == PER_CHANNEL_MODE));
    using ANTIQ_PARAMS_T = typename AscendC::Conditional<ANTIQUANT_PER_TOKEN, T, Q_T>::type;
    // define pse datetype
    using pseShiftType = typename AscendC::Conditional<AscendC::IsSameType<Q_T, int8_t>::value, half, Q_T>::type;
    // 后接量化的条件需要重新审视
    static constexpr bool POST_QUANT = IsSameType<OUT_T, int8_t>::value;
    using MM_OUT_T = typename AscendC::Conditional<(ANTIQUANT || QUANT), int32_t, T>::type;

    __aicore__ inline IfaMatmulKvNzAmla() {};
    __aicore__ inline void InitParams(uint64_t qHeadNum, uint64_t kvHeadNum, uint64_t headDim, uint64_t headDimRope,
                                      uint64_t qSeqSize, uint32_t mmResUbSize, uint32_t bmm2ResUbSize);
    __aicore__ inline void InitMm1GlobalTensor(GlobalTensor<Q_T> queryGm, GlobalTensor<Q_T> qRopeGm,
        GlobalTensor<KV_T> keyGm, GlobalTensor<KV_T> kRopeGm, GlobalTensor<MM_OUT_T> mm1ResGm);
    __aicore__ inline void InitMm2GlobalTensor(GlobalTensor<KV_T> vec1ResGm, GlobalTensor<KV_T> valueGm,
        GlobalTensor<MM_OUT_T> mm2ResGm, GlobalTensor<OUT_T> attentionOutGm);
    __aicore__ inline void InitPageAttentionInfo(GlobalTensor<int32_t> blockTableGm, uint32_t blockSize,
        uint32_t maxBlockNumPerBatch);
    __aicore__ inline void InitNUpdateGlobalTensor(GlobalTensor<N_UPDATE_T> nUpdateGm);
    __aicore__ inline void InitBuffers(TPipe *pipe);
    __aicore__ inline void UpdateKey(GlobalTensor<KV_T> keyGm);
    __aicore__ inline void UpdateValue(GlobalTensor<KV_T> valueGm);

    __aicore__ inline void AllocEventID();
    __aicore__ inline void FreeEventID();
    __aicore__ inline void ComputeMm1(const ExtraInfoMla &info);
    __aicore__ inline void ComputeMm2(const ExtraInfoMla &info);
    __aicore__ inline void UpdatePreMm2Res(const ExtraInfoMla &info, LocalTensor<N_UPDATE_T> btC2Tensor, uint32_t mSize);
    __aicore__ inline void AddNUpdateToOutput(const ExtraInfoMla &info);

protected:
    template <typename T> __aicore__ inline T Align(T num, T rnd)
    {
        return (((rnd) == 0) ? 0 : (((num) + (rnd)-1) / (rnd) * (rnd)));
    }

    template <typename T> __aicore__ inline size_t BlockAlign(size_t s)
    {
        if constexpr (IsSameType<T, int4b_t>::value) {
            return (s + 63) / 64 * 64;
        }
        size_t n = (32 / sizeof(KV_T));
        return (s + n - 1) / n * n;
    }

    __aicore__ inline void CopyGmToL1(LocalTensor<KV_T> &l1Tensor, GlobalTensor<KV_T> &gmSrcTensor, uint32_t srcN,
                                      uint32_t srcD, uint32_t srcDstride);
    __aicore__ inline void CopyInMm1AToL1(LocalTensor<KV_T>& aL1Tensor, const ExtraInfoMla &info);
    __aicore__ inline void CopyInMm1ARopeToL1(LocalTensor<KV_T>& aL1Tensor, const ExtraInfoMla &info);
    __aicore__ inline void CopyInMm1BToL1(LocalTensor<KV_T>& bL1Tensor, const ExtraInfoMla &info, uint32_t subNid, uint32_t subNSize);
    __aicore__ inline void CopyInMm1BRopeToL1(LocalTensor<KV_T>& bL1Tensor, const ExtraInfoMla &info, uint32_t subNid, uint32_t subNSize);
    __aicore__ inline void CopyInMm1BToL1ForPA(LocalTensor<KV_T>& bL1Tensor, const uint64_t keyGmBaseOffset,
        uint32_t copyTotalRowCntAlign, uint32_t copyStartRowCnt, uint32_t nActCopyRowCount);
    __aicore__ inline void CopyInMm1BRopeToL1ForPA(LocalTensor<KV_T>& bL1Tensor, const uint64_t keyGmBaseOffset,
        uint32_t copyTotalRowCntAlign, uint32_t copyStartRowCnt, uint32_t nActCopyRowCount);
    __aicore__ inline void CopyInMm2AToL1(LocalTensor<KV_T>& aL1Tensor, const ExtraInfoMla &info);
    __aicore__ inline void CopyInMm2BToL1(LocalTensor<KV_T>& aL1Tensor, const ExtraInfoMla &info, uint32_t subKid,
        uint32_t kSplitSize, uint32_t subNid, uint32_t nSplitSize, uint32_t subKSize, uint32_t subNSize);
    __aicore__ inline void CopyInMm2BToL1ForPA(LocalTensor<KV_T>& bL1Tensor, const uint64_t valueGmBaseOffset,
        uint32_t copyTotalRowCntAlign, uint32_t copyStartRowCnt, uint32_t nActCopyRowCount,
        uint32_t copyStartColumnCount, uint32_t copyColumnCount);

    __aicore__ inline void LoadDataMm1A(LocalTensor<KV_T>& aL0Tensor, LocalTensor<KV_T>& aL1Tensor, uint32_t idx, uint32_t kSplitSize, uint32_t mSize, uint32_t kSize);
    __aicore__ inline void LoadDataMm1B(LocalTensor<KV_T>& bL0Tensor, LocalTensor<KV_T>& bL1Tensor, uint32_t idx, uint32_t kSplitSize, uint32_t kSize, uint32_t nSize);

protected:
    // mm1
    GlobalTensor<Q_T> queryGm;
    GlobalTensor<Q_T> qRopeGm;
    GlobalTensor<KV_T> keyGm;
    GlobalTensor<KV_T> kRopeGm;
    GlobalTensor<MM_OUT_T> mm1ResGm;

    // mm2
    GlobalTensor<KV_T> vec1ResGm;
    GlobalTensor<KV_T> valueGm;
    GlobalTensor<MM_OUT_T> mm2ResGm;
    GlobalTensor<OUT_T> attentionOutGm;
    GlobalTensor<N_UPDATE_T> nUpdateGm;
    GlobalTensor<int32_t> mm2ResInt32Gm;

    // pageAttention
    uint32_t kvCacheBlockSize = 0;
    uint32_t maxBlockNumPerBatch = 0;
    // block_table
    GlobalTensor<int32_t> blockTableGm;

    // params
    uint32_t mmResUbSize = 0U;
    uint32_t bmm2ResUbSize = 0U;

    uint64_t qHeadNum = 0ULL;
    static constexpr uint64_t kvHeadNum = 1ULL;
    uint64_t gSize = 0ULL;

    uint64_t qSeqSize = 1ULL;
    static constexpr uint64_t headDim = 512ULL;
    static constexpr uint64_t headDimRope = 64ULL;

private:
    static constexpr uint32_t G_MAX = 128;
    static constexpr uint32_t BT_PP_SIZE = (2 * 1024);
    // L1 buffer size
    static constexpr uint32_t L1_KP_SIZE = (128 * (512 + 64) * sizeof(KV_T));
    static constexpr uint32_t L1_V_SIZE = (128 * 128 * sizeof(KV_T));
    static constexpr uint32_t L1_Q_SIZE = (128 * (512 + 64) * sizeof(Q_T));
    static constexpr uint32_t L1 = 128;

    // L0 buffer size
    static constexpr uint32_t L0A_PP_SIZE = (32 * 1024);
    static constexpr uint32_t L0B_PP_SIZE = (32 * 1024);
    static constexpr uint32_t L0C_PP_SIZE = (64 * 1024);

    // mte2 <> mte1 EventID
    static constexpr uint32_t KP_EVENT0 = EVENT_ID4;
    static constexpr uint32_t KP_EVENT1 = EVENT_ID5;
    static constexpr uint32_t V_EVENT0 = EVENT_ID2;
    static constexpr uint32_t V_EVENT1 = EVENT_ID3;
    static constexpr uint32_t Q_EVENT1 = EVENT_ID6;
    static constexpr uint32_t BIAS_EVENT0 = EVENT_ID7;
    // static constexpr uint32_t BIAS_EVENT1 = EVENT_ID7;

    // m <> mte1 EventID
    static constexpr uint32_t L0A_EVENT0 = EVENT_ID3;
    static constexpr uint32_t L0A_EVENT1 = EVENT_ID4;
    // static constexpr uint32_t L0B_EVENT0 = EVENT_ID5;
    // static constexpr uint32_t L0B_EVENT1 = EVENT_ID6;

    static constexpr uint32_t BT_EVENT0 = EVENT_ID5;
    static constexpr uint32_t BT_EVENT1 = EVENT_ID6;

    // fix <> m EventID
    static constexpr uint32_t L0C_EVENT0 = EVENT_ID3;
    static constexpr uint32_t L0C_EVENT1 = EVENT_ID4;

    // L1
    // KP复用kpL1Tensor
    TBuf<TPosition::A1> kpBufL1;
    LocalTensor<KV_T> kpL1Tensor;
    // V复用Q的buffer,组成DB
    TBuf<TPosition::A1> valueBufL1;
    LocalTensor<KV_T> vL1Tensor;
    // Q的buffer仅一块,不组成DB
    TBuf<TPosition::A1> queryBufL1;
    LocalTensor<Q_T> qL1Tensor;
    // bias的buffer,组DB
    TBuf<TPosition::C1> biasBufL1;
    LocalTensor<N_UPDATE_T> biasL1Tensor;

    // L0_A
    TBuf<TPosition::A2> tmpBufL0A;
    LocalTensor<KV_T> aL0TensorPingPong;
    // L0_B
    TBuf<TPosition::B2> tmpBufL0B;
    LocalTensor<KV_T> bL0TensorPingPong;
    // L0_C
    TBuf<TPosition::CO1> tmpBufL0C;
    LocalTensor<MM_OUT_T> cL0TensorPingPong;
    // BT buffer
    TBuf<TPosition::C2> tmpBufBias;
    LocalTensor<N_UPDATE_T> biasBTTensorPingPong;

    uint32_t kpL1BufIter = 0; // double buffer
    uint32_t vL1BufIter = 0; // double buffer
    uint32_t qL1BufIter = 0; // single buffer
    uint32_t aL0BufIter = 0;
    uint32_t bL0BufIter = 0;
    uint32_t cL0BufIter = 0;
    uint32_t biasL1BufIter = 0; // double buffer
    uint32_t btBufIter = 0; // double buffer
};

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::InitParams(uint64_t qHeadNum, uint64_t kvHeadNum, uint64_t headDim,
                                                       uint64_t headDimRope, uint64_t qSeqSize, uint32_t mmResUbSize,
                                                       uint32_t bmm2ResUbSize)
{
    this->qHeadNum = qHeadNum;
    // this->kvHeadNum = kvHeadNum;
    // this->headDim = headDim;
    // this->headDimRope = headDimRope;
    this->qSeqSize = qSeqSize;
    this->mmResUbSize = mmResUbSize;
    this->bmm2ResUbSize = bmm2ResUbSize;
    this->gSize = qHeadNum / kvHeadNum;
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::InitMm1GlobalTensor(GlobalTensor<Q_T> queryGm, GlobalTensor<Q_T> qRopeGm,
                                                                GlobalTensor<KV_T> keyGm, GlobalTensor<KV_T> kRopeGm,
                                                                GlobalTensor<MM_OUT_T> mm1ResGm)
{
    // mm1
    this->queryGm = queryGm;
    this->qRopeGm = qRopeGm;
    this->keyGm = keyGm;
    this->kRopeGm = kRopeGm;
    this->mm1ResGm = mm1ResGm;
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::InitMm2GlobalTensor(
    GlobalTensor<KV_T> vec1ResGm, GlobalTensor<KV_T> valueGm,
    GlobalTensor<MM_OUT_T> mm2ResGm, GlobalTensor<OUT_T> attentionOutGm)
{
    // mm2
    this->vec1ResGm = vec1ResGm;
    this->valueGm = valueGm;
    this->mm2ResGm = mm2ResGm;
    this->attentionOutGm = attentionOutGm;
    this->mm2ResInt32Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(mm2ResGm.GetPhyAddr(0)));
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::InitPageAttentionInfo(GlobalTensor<int32_t> blockTableGm,
                                                                  uint32_t blockSize, uint32_t maxBlockNumPerBatch)
{
    this->blockTableGm = blockTableGm;
    this->kvCacheBlockSize = blockSize;
    this->maxBlockNumPerBatch = maxBlockNumPerBatch;
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::InitNUpdateGlobalTensor(GlobalTensor<N_UPDATE_T> nUpdateGm)
{
    this->nUpdateGm = nUpdateGm;
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::InitBuffers(TPipe *pipe)
{
    // L1
    pipe->InitBuffer(kpBufL1, L1_KP_SIZE * 2); // (128K + 16K) * 2
    kpL1Tensor = kpBufL1.Get<KV_T>();

    pipe->InitBuffer(valueBufL1, L1_V_SIZE * 2); // 32K * 2
    vL1Tensor = valueBufL1.Get<KV_T>();

    pipe->InitBuffer(queryBufL1, L1_Q_SIZE); // 128K + 16K
    qL1Tensor = queryBufL1.Get<Q_T>();

    // L0A
    pipe->InitBuffer(tmpBufL0A, L0A_PP_SIZE * 2); // 64K
    aL0TensorPingPong = tmpBufL0A.Get<KV_T>();
    // L0B
    pipe->InitBuffer(tmpBufL0B, L0B_PP_SIZE * 2); // 64K
    bL0TensorPingPong = tmpBufL0B.Get<KV_T>();
    // L0C
    pipe->InitBuffer(tmpBufL0C, L0C_PP_SIZE * 2); // 128K
    cL0TensorPingPong = tmpBufL0C.Get<MM_OUT_T>();

    // BIAS
    pipe->InitBuffer(biasBufL1, BT_PP_SIZE * 2);
    biasL1Tensor = biasBufL1.Get<N_UPDATE_T>();
    // BT 最大4k
    pipe->InitBuffer(tmpBufBias, BT_PP_SIZE * 2);
    biasBTTensorPingPong = tmpBufBias.Get<N_UPDATE_T>();
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::UpdateKey(GlobalTensor<KV_T> keyGm)
{
    this->keyGm = keyGm;
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::UpdateValue(GlobalTensor<KV_T> valueGm)
{
    this->valueGm = valueGm;
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::AllocEventID()
{
    SetFlag<HardEvent::MTE1_MTE2>(KP_EVENT0);
    SetFlag<HardEvent::MTE1_MTE2>(KP_EVENT1);
    SetFlag<HardEvent::MTE1_MTE2>(V_EVENT0);
    SetFlag<HardEvent::MTE1_MTE2>(V_EVENT1);
    SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT1);
    SetFlag<HardEvent::MTE1_MTE2>(BIAS_EVENT0);
    // SetFlag<HardEvent::MTE1_MTE2>(BIAS_EVENT1);

    SetFlag<HardEvent::M_MTE1>(L0A_EVENT0);
    SetFlag<HardEvent::M_MTE1>(L0A_EVENT1);
    // SetFlag<HardEvent::M_MTE1>(L0B_EVENT0);
    // SetFlag<HardEvent::M_MTE1>(L0B_EVENT1);
    SetFlag<HardEvent::M_MTE1>(BT_EVENT0);
    SetFlag<HardEvent::M_MTE1>(BT_EVENT1);

    SetFlag<HardEvent::FIX_M>(L0C_EVENT0);
    SetFlag<HardEvent::FIX_M>(L0C_EVENT1);
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::FreeEventID()
{
    WaitFlag<HardEvent::MTE1_MTE2>(KP_EVENT0);
    WaitFlag<HardEvent::MTE1_MTE2>(KP_EVENT1);
    WaitFlag<HardEvent::MTE1_MTE2>(V_EVENT0);
    WaitFlag<HardEvent::MTE1_MTE2>(V_EVENT1);
    WaitFlag<HardEvent::MTE1_MTE2>(Q_EVENT1);
    WaitFlag<HardEvent::MTE1_MTE2>(BIAS_EVENT0);
    // WaitFlag<HardEvent::MTE1_MTE2>(BIAS_EVENT1);

    WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0);
    WaitFlag<HardEvent::M_MTE1>(L0A_EVENT1);
    // WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0);
    // WaitFlag<HardEvent::M_MTE1>(L0B_EVENT1);
    WaitFlag<HardEvent::M_MTE1>(BT_EVENT0);
    WaitFlag<HardEvent::M_MTE1>(BT_EVENT1);

    WaitFlag<HardEvent::FIX_M>(L0C_EVENT0);
    WaitFlag<HardEvent::FIX_M>(L0C_EVENT1);
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::CopyGmToL1(LocalTensor<KV_T>& l1Tensor, GlobalTensor<KV_T> &gmSrcTensor,
                                                     uint32_t srcN, uint32_t srcD, uint32_t srcDstride)
{
    Nd2NzParams nd2nzPara;
    nd2nzPara.ndNum = 1;
    nd2nzPara.nValue = srcN; // 行数
    if constexpr (KVINT4) {
        nd2nzPara.dValue = srcD / 2;
        nd2nzPara.srcDValue = srcDstride / 2;
    } else {
        nd2nzPara.dValue = srcD;
        nd2nzPara.srcDValue = srcDstride;
    }
    nd2nzPara.dstNzC0Stride = (srcN + 15) / 16 * 16; // 对齐到16 单位block
    nd2nzPara.dstNzNStride = 1;
    nd2nzPara.srcNdMatrixStride = 0;
    nd2nzPara.dstNzMatrixStride = 0;
    DataCopy(l1Tensor, gmSrcTensor, nd2nzPara);
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::CopyInMm1AToL1(LocalTensor<KV_T> &l1Tensor,
                                                                                const ExtraInfoMla &info)
{
    auto srcGm = queryGm[info.tensorAOffset];
    CopyGmToL1(l1Tensor, srcGm, info.gSize * info.s1Size, headDim, headDim);
    // if constexpr (LAYOUT_T != LAYOUT::TND) {
    //     if (qSeqSize == 1 || LAYOUT_T == LAYOUT::BNSD) {
    //         CopyGmToL1(l1Tensor, srcGm, info.gSize * info.s1Size, headDim, headDim);
    //         return;
    //     }
    // }

    // if (gSize == 128) { // gSize为128场景会有srcNdMatrixStride搬运越界情况
    //     for  (uint32_t i = 0; i < info.s1Size; i++) {
    //         Nd2NzParams nd2nzPara;
    //         nd2nzPara.ndNum = 1;
    //         nd2nzPara.nValue = info.gSize;
    //         nd2nzPara.dValue = headDim;
    //         nd2nzPara.srcDValue = headDim;
    //         nd2nzPara.dstNzC0Stride = Align((info.s1Size * info.gSize), 16U);
    //         nd2nzPara.dstNzNStride = 1;
    //         nd2nzPara.srcNdMatrixStride = 0;
    //         nd2nzPara.dstNzMatrixStride = 0;
    //         DataCopy(l1Tensor[i * info.gSize * 32 / sizeof(Q_T)], srcGm[i * gSize * headDim], nd2nzPara);
    //     }
    //     return;
    // }
    // Nd2NzParams nd2nzPara;
    // nd2nzPara.ndNum = info.s1Size;
    // nd2nzPara.nValue = info.gSize;
    // nd2nzPara.dValue = headDim;
    // nd2nzPara.srcDValue = headDim;
    // nd2nzPara.dstNzC0Stride = Align((info.s1Size * info.gSize), 16U);
    // nd2nzPara.dstNzNStride = 1;
    // nd2nzPara.srcNdMatrixStride = gSize * headDim;
    // nd2nzPara.dstNzMatrixStride = info.gSize * 32 / sizeof(Q_T);
    // DataCopy(l1Tensor, srcGm, nd2nzPara);
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::CopyInMm1ARopeToL1(LocalTensor<KV_T> &l1Tensor,
                                                                                    const ExtraInfoMla &info)
{
    auto srcGm = qRopeGm[info.tensorARopeOffset];
    CopyGmToL1(l1Tensor, srcGm, info.gSize * info.s1Size, headDimRope, headDimRope);
    // if (qSeqSize == 1 || LAYOUT_T == LAYOUT::BNSD) {
    //     CopyGmToL1(l1Tensor, srcGm, info.gSize * info.s1Size, headDimRope, headDimRope);
    //     return;
    // }
    
    // Nd2NzParams nd2nzPara;
    // nd2nzPara.ndNum = info.s1Size;
    // nd2nzPara.nValue = info.gSize;
    // nd2nzPara.dValue = headDimRope;
    // nd2nzPara.srcDValue = headDimRope;
    // nd2nzPara.dstNzC0Stride = Align((info.s1Size * info.gSize), 16U);
    // nd2nzPara.dstNzNStride = 1;
    // nd2nzPara.srcNdMatrixStride = gSize * headDimRope;
    // nd2nzPara.dstNzMatrixStride = info.gSize * 32 / sizeof(Q_T);
    // DataCopy(l1Tensor, srcGm, nd2nzPara);
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::CopyInMm1BToL1(LocalTensor<KV_T>& bL1Tensor,
                                                                                const ExtraInfoMla &info, uint32_t subNid, uint32_t subNSize)
{
    uint64_t dStride = headDim;
    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND || LAYOUT_T == LAYOUT::TND) {
        dStride = headDim * kvHeadNum;
    }
    auto srcGm = keyGm[info.tensorBOffset + subNid * 64 * dStride];
    CopyGmToL1(bL1Tensor, srcGm, subNSize, headDim, dStride);
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::CopyInMm1BRopeToL1(LocalTensor<KV_T>& bL1Tensor,
                                                                                    const ExtraInfoMla &info, uint32_t subNid, uint32_t subNSize)
{
    uint64_t dStride = headDimRope;
    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND || LAYOUT_T == LAYOUT::TND) {
        dStride = headDimRope * kvHeadNum;
    }
    auto srcGm = kRopeGm[info.tensorBRopeOffset + 64 * subNid * dStride];
    CopyGmToL1(bL1Tensor, srcGm, subNSize, headDimRope, dStride);
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::CopyInMm1BToL1ForPA(
    LocalTensor<KV_T>& bL1Tensor, const uint64_t keyGmBaseOffset, uint32_t copyTotalRowCntAlign,
    uint32_t copyStartRowCnt, uint32_t nActCopyRowCount)
{
    if constexpr (KV_LAYOUT_T == LAYOUT::NZ) {
        uint32_t blockElementCnt = 32 / sizeof(KV_T);
        if constexpr (KVINT4) {
            blockElementCnt = 64;
        }

        DataCopyParams intriParams;
        intriParams.blockLen = nActCopyRowCount;
        intriParams.blockCount = headDim / blockElementCnt;
        intriParams.dstStride = copyTotalRowCntAlign - nActCopyRowCount;
        intriParams.srcStride = kvCacheBlockSize - nActCopyRowCount;
        DataCopy(bL1Tensor[copyStartRowCnt * blockElementCnt], keyGm[keyGmBaseOffset], intriParams);
    } else {
        uint64_t dStride = headDim;
        if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND || LAYOUT_T == LAYOUT::TND) {
            dStride = headDim * kvHeadNum;
        }

        uint32_t blockElementCnt = 32 / sizeof(KV_T);
        if constexpr (KVINT4) {
            blockElementCnt = 64;
        }

        Nd2NzParams mm1Nd2NzParamsForB;
        mm1Nd2NzParamsForB.ndNum = 1;
        mm1Nd2NzParamsForB.nValue = nActCopyRowCount;
        if constexpr (KVINT4) {
            mm1Nd2NzParamsForB.dValue = headDim / 2;
            mm1Nd2NzParamsForB.srcDValue = dStride / 2;
        } else {
            mm1Nd2NzParamsForB.dValue = headDim;
            mm1Nd2NzParamsForB.srcDValue = dStride;
        }
        mm1Nd2NzParamsForB.dstNzC0Stride = copyTotalRowCntAlign;
        mm1Nd2NzParamsForB.dstNzNStride = 1;
        mm1Nd2NzParamsForB.srcNdMatrixStride = 0;
        mm1Nd2NzParamsForB.dstNzMatrixStride = 0;
        DataCopy(bL1Tensor[copyStartRowCnt * blockElementCnt], keyGm[keyGmBaseOffset], mm1Nd2NzParamsForB);
    }
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::CopyInMm1BRopeToL1ForPA(
    LocalTensor<KV_T>& bL1Tensor, const uint64_t kRopeGmBaseOffset, uint32_t copyTotalRowCntAlign,
    uint32_t copyStartRowCnt, uint32_t nActCopyRowCount)
{
    if constexpr (KV_LAYOUT_T == LAYOUT::NZ) {
        uint32_t blockElementCnt = 32 / sizeof(KV_T);
        if constexpr (KVINT4) {
            blockElementCnt = 64;
        }

        DataCopyParams intriParams;
        intriParams.blockLen = nActCopyRowCount;
        intriParams.blockCount = headDimRope / blockElementCnt;
        intriParams.dstStride = copyTotalRowCntAlign - nActCopyRowCount;
        intriParams.srcStride = kvCacheBlockSize - nActCopyRowCount;
        DataCopy(bL1Tensor[copyStartRowCnt * blockElementCnt], kRopeGm[kRopeGmBaseOffset], intriParams);
    } else {
        uint64_t dStride = headDimRope;
        if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND || LAYOUT_T == LAYOUT::TND) {
            dStride = headDimRope * kvHeadNum;
        }

        uint32_t blockElementCnt = 32 / sizeof(KV_T);
        if constexpr (KVINT4) {
            blockElementCnt = 64;
        }

        Nd2NzParams mm1Nd2NzParamsForB;
        mm1Nd2NzParamsForB.ndNum = 1;
        mm1Nd2NzParamsForB.nValue = nActCopyRowCount;
        if constexpr (KVINT4) {
            mm1Nd2NzParamsForB.dValue = headDimRope / 2;
            mm1Nd2NzParamsForB.srcDValue = dStride / 2;
        } else {
            mm1Nd2NzParamsForB.dValue = headDimRope;
            mm1Nd2NzParamsForB.srcDValue = dStride;
        }
        mm1Nd2NzParamsForB.dstNzC0Stride = copyTotalRowCntAlign;
        mm1Nd2NzParamsForB.dstNzNStride = 1;
        mm1Nd2NzParamsForB.srcNdMatrixStride = 0;
        mm1Nd2NzParamsForB.dstNzMatrixStride = 0;
        DataCopy(bL1Tensor[copyStartRowCnt * blockElementCnt], kRopeGm[kRopeGmBaseOffset], mm1Nd2NzParamsForB);
    }
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::LoadDataMm1A(LocalTensor<KV_T>& aL0Tensor,
    LocalTensor<KV_T>& aL1Tensor, uint32_t idx, uint32_t kSplitSize, uint32_t mSize, uint32_t kSize)
{
    LocalTensor<KV_T> srcTensor = aL1Tensor[mSize * kSplitSize * idx];
    LoadData3DParamsV2<KV_T> loadData3DParams;
    // SetFmatrixParams
    loadData3DParams.l1H = mSize / 16; // Hin=M1=8
    loadData3DParams.l1W = 16; // Win=M0
    loadData3DParams.padList[0] = 0;
    loadData3DParams.padList[1] = 0;
    loadData3DParams.padList[2] = 0;
    loadData3DParams.padList[3] = 255; // 尾部数据不影响滑窗的结果
    // SetLoadToA0Params
    loadData3DParams.mExtension = mSize; // M
    loadData3DParams.kExtension = kSize; // K
    loadData3DParams.mStartPt = 0;
    loadData3DParams.kStartPt = 0;
    loadData3DParams.strideW = 1;
    loadData3DParams.strideH = 1;
    loadData3DParams.filterW = 1;
    loadData3DParams.filterSizeW = (1 >> 8) & 255;
    loadData3DParams.filterH = 1;
    loadData3DParams.filterSizeH = (1 >> 8) & 255;
    loadData3DParams.dilationFilterW = 1;
    loadData3DParams.dilationFilterH = 1;
    loadData3DParams.enTranspose = 0;
    loadData3DParams.fMatrixCtrl = 0;
    loadData3DParams.channelSize = kSize; // Cin=K
    LoadData(aL0Tensor, srcTensor, loadData3DParams);
}

// template <typename IFAT>
// __aicore__ inline void IfaMatmulKvNzAmla<IFAT>::LoadDataMm1A(LocalTensor<KV_T>& aL0Tensor,
//     LocalTensor<KV_T>& aL1Tensor, uint32_t idx, uint32_t kSplitSize, uint32_t mSize, uint32_t kSize)
// {
//     uint32_t mLoops = mSize / 16;
//     LocalTensor<KV_T> srcTensor = aL1Tensor[mSize * kSplitSize * idx];

//     for (uint32_t i = 0; i < mLoops; i++) {
//         LoadData2DParams loadData2DParams;
//         loadData2DParams.startIndex = 0;

//         if constexpr (KVINT4) {
//             loadData2DParams.repeatTimes = kSize / 64;
//         } else {
//             loadData2DParams.repeatTimes = kSize / (32 / sizeof(KV_T));
//         }
//         loadData2DParams.srcStride = mSize / 16;
//         loadData2DParams.dstGap = 0;
//         loadData2DParams.ifTranspose = false;

//         LocalTensor<KV_T> tmpSrcTensor;
//         if constexpr (KVINT4) {
//             tmpSrcTensor = srcTensor[i * 16 * 64];
//         } else {
//             tmpSrcTensor = srcTensor[i * 16 * (32 / sizeof(KV_T))];
//         }
//         LoadData(aL0Tensor[i * 16 * kSize], tmpSrcTensor, loadData2DParams);
//     }
// }

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::LoadDataMm1B(LocalTensor<KV_T> &l0Tensor,
    LocalTensor<KV_T> &l1Tensor, uint32_t idx, uint32_t kSplitSize, uint32_t kSize, uint32_t nSize)
{
    // N 方向全载
    LocalTensor<KV_T> srcTensor = l1Tensor[nSize * kSplitSize * idx];

    LoadData2DParams loadData2DParams;
    loadData2DParams.startIndex = 0;
    if constexpr (KVINT4) {
        loadData2DParams.repeatTimes = (nSize + 15) / 16 * kSize / 64;
    } else {
        loadData2DParams.repeatTimes = (nSize + 15) / 16 * kSize / (32 / sizeof(KV_T));
    }

    loadData2DParams.srcStride = 1;
    loadData2DParams.dstGap = 0;
    loadData2DParams.ifTranspose = false;
    LoadData(l0Tensor, srcTensor, loadData2DParams);
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::CopyInMm2AToL1(LocalTensor<KV_T> &aL1Tensor,
                                                                                const ExtraInfoMla &info)
{
    // 全量拷贝
    auto srcGm = vec1ResGm[(info.loop % PRE_LOAD_NUM_MLA) * mmResUbSize];
    CopyGmToL1(aL1Tensor, srcGm, info.gSize * info.s1Size, info.actualSingleProcessSInnerSize,
               info.actualSingleProcessSInnerSizeAlign);
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::CopyInMm2BToL1(LocalTensor<KV_T> &bL1Tensor, const ExtraInfoMla &info,
    uint32_t subKid, uint32_t kSplitSize, uint32_t subNid, uint32_t nSplitSize, uint32_t subKSize, uint32_t subNSize)
{
    uint64_t dStride = headDim;
    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND || LAYOUT_T == LAYOUT::TND) {
        dStride = headDim * kvHeadNum;
    }
    // 拷贝 128 * 256
    auto srcGm = keyGm[info.tensorBOffset + subKid * kSplitSize * dStride + subNid * nSplitSize];
    CopyGmToL1(bL1Tensor, srcGm, subKSize, subNSize, dStride);
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::CopyInMm2BToL1ForPA(LocalTensor<KV_T>& bL1Tensor,
    const uint64_t valueGmBaseOffset, uint32_t copyTotalRowCntAlign, uint32_t copyStartRowCnt, uint32_t nActCopyRowCount,
    uint32_t copyStartColumnCount, uint32_t copyColumnCount)
{
    if constexpr (KV_LAYOUT_T == LAYOUT::NZ) {
        // copyStartColumnCount和copyColumnCount都需要blockElementCnt对齐
        uint32_t blockElementCnt = 32 / sizeof(KV_T);
        if constexpr (KVINT4) {
            blockElementCnt = 64;
        }

        DataCopyParams intriParams;
        intriParams.blockLen = nActCopyRowCount;
        intriParams.blockCount = copyColumnCount / blockElementCnt;
        intriParams.dstStride = copyTotalRowCntAlign - nActCopyRowCount;
        intriParams.srcStride = kvCacheBlockSize - nActCopyRowCount;
        DataCopy(bL1Tensor[copyStartRowCnt * blockElementCnt], valueGm[valueGmBaseOffset + copyStartColumnCount * kvCacheBlockSize], intriParams);
    } else {
        uint64_t step = headDim;
        if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND || LAYOUT_T == LAYOUT::TND) {
            step = headDim * kvHeadNum;
        }

        uint32_t blockElementCnt = 32 / sizeof(KV_T);
        if constexpr (KVINT4) {
            blockElementCnt = 64;
        }

        Nd2NzParams mm1Nd2NzParamsForB;
        mm1Nd2NzParamsForB.ndNum = 1;
        mm1Nd2NzParamsForB.nValue = nActCopyRowCount;
        if constexpr (KVINT4) {
            mm1Nd2NzParamsForB.dValue = copyColumnCount / 2;
            mm1Nd2NzParamsForB.srcDValue = step / 2;
        } else {
            mm1Nd2NzParamsForB.dValue = copyColumnCount;
            mm1Nd2NzParamsForB.srcDValue = step;
        }
        mm1Nd2NzParamsForB.dstNzC0Stride = copyTotalRowCntAlign;
        mm1Nd2NzParamsForB.dstNzNStride = 1;
        mm1Nd2NzParamsForB.srcNdMatrixStride = 0;
        mm1Nd2NzParamsForB.dstNzMatrixStride = 0;
        DataCopy(bL1Tensor[copyStartRowCnt * blockElementCnt], valueGm[valueGmBaseOffset + copyStartColumnCount], mm1Nd2NzParamsForB);
    }
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::ComputeMm1(const ExtraInfoMla &info)
{
    uint32_t mSizeAct = info.gSize * info.s1Size;
    uint32_t mSize = Align(mSizeAct, 16U);
    LocalTensor<Q_T> qTensor = qL1Tensor;
    LocalTensor<Q_T> qRopeTensor = qTensor[mSize * BlockAlign<Q_T>(headDim)];

    if (info.isFirstSInnerLoop) {
        WaitFlag<HardEvent::MTE1_MTE2>(Q_EVENT1);
        CopyInMm1AToL1(qTensor, info);
        CopyInMm1ARopeToL1(qRopeTensor, info);
        SetFlag<HardEvent::MTE2_MTE1>(Q_EVENT1);
        WaitFlag<HardEvent::MTE2_MTE1>(Q_EVENT1);
    }

    const uint32_t nSplitSize = 128; // n方向切分
    uint32_t nloops = (info.actualSingleProcessSInnerSize + nSplitSize - 1) / nSplitSize;
    uint32_t nTail = info.actualSingleProcessSInnerSize - (nloops - 1) * nSplitSize;
    uint32_t subNSize = nSplitSize;
    uint32_t subNSizeAct = nSplitSize;

    for (uint32_t n = 0; n < nloops; n++) {
        if (n == nloops - 1) {
            subNSizeAct = nTail;
            subNSize = Align(nTail, 16U);
        }

        WaitFlag<HardEvent::MTE1_MTE2>(KP_EVENT0 + (kpL1BufIter % 2));
        LocalTensor<KV_T> kTensor = kpL1Tensor[(kpL1BufIter % 2) * (L1_KP_SIZE / sizeof(KV_T))];
        LocalTensor<KV_T> kRopeTensor = kTensor[subNSize * BlockAlign<KV_T>(headDim)];

        if constexpr (PAGE_ATTENTION) {
            uint64_t blockTableBaseOffset = info.bIdx * maxBlockNumPerBatch;
            uint32_t curSeqIdx = info.s2BatchOffset + n * nSplitSize;
            uint32_t copyFinishRowCnt = 0;
            while (copyFinishRowCnt < subNSizeAct) {
                uint64_t blockIdOffset = curSeqIdx / kvCacheBlockSize; // 获取blcok table上的索引
                uint64_t reaminRowCnt = curSeqIdx % kvCacheBlockSize;  // 获取在单个块上超出的行数
                uint64_t idInBlockTable =
                    blockTableGm.GetValue(blockTableBaseOffset + blockIdOffset); // 从block table上的获取编号
                // 计算可以拷贝行数
                uint32_t copyRowCnt = kvCacheBlockSize - reaminRowCnt;
                if (copyFinishRowCnt + copyRowCnt > subNSizeAct) {
                    copyRowCnt = subNSizeAct - copyFinishRowCnt;
                }
                uint64_t keyOffset = idInBlockTable * kvCacheBlockSize * headDim * kvHeadNum;
                uint64_t kRopeOffset = idInBlockTable * kvCacheBlockSize * headDimRope * kvHeadNum;
                if constexpr (KV_LAYOUT_T == LAYOUT::NZ) {
                    uint32_t blockElementCnt = 32 / sizeof(KV_T);
                    if constexpr (KVINT4) {
                        blockElementCnt = 64;
                    }
                    keyOffset += (uint64_t)(info.n2Idx * headDim * kvCacheBlockSize) + reaminRowCnt * blockElementCnt;
                    kRopeOffset += (uint64_t)(info.n2Idx * headDimRope * kvCacheBlockSize) + reaminRowCnt * blockElementCnt;
                } else {
                    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND || LAYOUT_T == LAYOUT::TND) {
                        keyOffset += (uint64_t)(info.n2Idx * headDim) + reaminRowCnt * headDim * kvHeadNum;
                        kRopeOffset += (uint64_t)(info.n2Idx * headDimRope) + reaminRowCnt * headDimRope * kvHeadNum;
                    } else {
                        keyOffset += (uint64_t)(info.n2Idx * headDim * kvCacheBlockSize) + reaminRowCnt * headDim;
                        kRopeOffset += (uint64_t)(info.n2Idx * headDimRope * kvCacheBlockSize) + reaminRowCnt * headDimRope;
                    }
                }
                CopyInMm1BToL1ForPA(kTensor, keyOffset, subNSize, copyFinishRowCnt, copyRowCnt);
                CopyInMm1BRopeToL1ForPA(kRopeTensor, kRopeOffset, subNSize, copyFinishRowCnt, copyRowCnt);

                // 更新循环变量
                copyFinishRowCnt += copyRowCnt;
                curSeqIdx += copyRowCnt;
            }
        } else {
            CopyInMm1BToL1(kTensor, info, n, subNSizeAct); // 拷贝 64 * 512
            CopyInMm1BRopeToL1(kRopeTensor, info, n, subNSizeAct); // 拷贝 64 * 64
        }
        SetFlag<HardEvent::MTE2_MTE1>(KP_EVENT0 + (kpL1BufIter % 2));
        WaitFlag<HardEvent::MTE2_MTE1>(KP_EVENT0 + (kpL1BufIter % 2));

        uint32_t kSplitSize = 128;
        uint32_t kSize = BlockAlign<KV_T>(headDim) + BlockAlign<KV_T>(headDimRope);
        uint32_t kLoops = (kSize + kSplitSize - 1) / kSplitSize;
        uint32_t subKSize = kSplitSize;

        WaitFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
        LocalTensor cL0Tensor = cL0TensorPingPong[(cL0BufIter % 2) * (L0C_PP_SIZE / sizeof(MM_OUT_T))];

        for (uint32_t k = 0; k < kLoops; k++) {
            if (k + 1 == kLoops) {
                subKSize = kSize - (kLoops - 1) * kSplitSize;
            }

            WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
            LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[(aL0BufIter % 2) * (L0A_PP_SIZE / sizeof(KV_T))];

            LoadDataMm1A(aL0Tensor, qTensor, k, kSplitSize, mSize, subKSize);

            // WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
            LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[(bL0BufIter % 2) * (L0B_PP_SIZE / sizeof(KV_T))];

            LoadDataMm1B(bL0Tensor, kTensor, k, kSplitSize, subKSize, subNSize);

            SetFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);
            WaitFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);

            // SetFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);
            // WaitFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);

            MmadParams mmadParams;
            mmadParams.m = mSizeAct;
            if (mmadParams.m == 1) {
                mmadParams.m = 16;
            }
            mmadParams.n = subNSize;
            mmadParams.k = subKSize;
            mmadParams.cmatrixInitVal = (k == 0);
            mmadParams.cmatrixSource = false;

            Mmad(cL0Tensor, aL0Tensor, bL0Tensor, mmadParams);
            PipeBarrier<PIPE_M>();

            SetFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
            aL0BufIter++;

            // SetFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
            bL0BufIter++;
        }

        SetFlag<HardEvent::MTE1_MTE2>(KP_EVENT0 + (kpL1BufIter % 2));
        kpL1BufIter++;

        SetFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);
        WaitFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);

        FixpipeParamsV220 fixParams;
        fixParams.nSize = subNSize;
        fixParams.mSize = mSizeAct;
        fixParams.srcStride = mSize;
        fixParams.dstStride = info.actualSingleProcessSInnerSizeAlign; // mm1ResGm两行之间的间隔
        fixParams.ndNum = 1;
        Fixpipe(mm1ResGm[(info.loop % (PRE_LOAD_NUM_MLA)) * mmResUbSize + n * nSplitSize], cL0Tensor, fixParams);

        SetFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
        cL0BufIter++;
    }

    if (info.s2Idx + 1 == info.curSInnerLoopTimes) {
        SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT1);
    }
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::UpdatePreMm2Res(const ExtraInfoMla &info, LocalTensor<N_UPDATE_T> btC2Tensor, uint32_t mSize)
{
    WaitFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
    LocalTensor<MM_OUT_T> cL0Tensor = cL0TensorPingPong[(cL0BufIter % 2) * (L0C_PP_SIZE / sizeof(MM_OUT_T))];
    LocalTensor<N_UPDATE_T> cInt32L0Tensor = cL0Tensor.template ReinterpretCast<N_UPDATE_T>();

    {
        InitConstValueParams<int32_t> params(1, 8, 0, 0);

        WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
        LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[(aL0BufIter % 2) * (L0A_PP_SIZE / sizeof(KV_T))];
        LocalTensor<int8_t> aInt8L0Tensor = aL0Tensor.template ReinterpretCast<int8_t>();
        LocalTensor<int32_t> aInt32L0Tensor = aL0Tensor.template ReinterpretCast<int32_t>();
        InitConstValue(aInt32L0Tensor, params);

        // WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
        LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[(bL0BufIter % 2) * (L0B_PP_SIZE / sizeof(KV_T))];
        LocalTensor<int8_t> bInt8L0Tensor = bL0Tensor.template ReinterpretCast<int8_t>();
        LocalTensor<int32_t> bInt32L0Tensor = bL0Tensor.template ReinterpretCast<int32_t>();
        InitConstValue(bInt32L0Tensor, params);

        SetFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);
        WaitFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);
        // SetFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);
        // WaitFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);

        {
            MmadParams mmadParams;
            mmadParams.m = 128;
            mmadParams.n = mSize;
            mmadParams.k = 32;
            mmadParams.cmatrixInitVal = false;
            mmadParams.cmatrixSource = true;
            Mmad(cInt32L0Tensor, aInt8L0Tensor, bInt8L0Tensor, btC2Tensor, mmadParams);
        }

        SetFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
        aL0BufIter++;

        // SetFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
        bL0BufIter++;
    }

    SetFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);
    WaitFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);

    {
        SetAtomicAdd<int32_t>();
        // mm2的结果不需要多块了，都往一个地方累加
        uint64_t baseOffset = (info.bn2IdxInCurCore % (PRE_LOAD_NUM_MLA)) * bmm2ResUbSize;

        // FixpipeParamsV220 fixParams;
        // fixParams.nSize = mSize;
        // fixParams.mSize = 128;
        // fixParams.srcStride = 128;
        // fixParams.dstStride = mSize;
        // fixParams.ndNum = 4;
        // fixParams.srcNdStride = 0;
        // fixParams.dstNdStride = 128 * mSize;
        // Fixpipe(mm2ResInt32Gm[baseOffset], cInt32L0Tensor, fixParams);

        // FixpipeParamsV220 fixParams;
        // fixParams.nSize = mSize;
        // fixParams.mSize = 128;
        // fixParams.srcStride = 128;
        // fixParams.dstStride = mSize;
        // fixParams.ndNum = 1;
        // for (uint32_t i = 0; i < 4; i++) {
        //     Fixpipe(mm2ResInt32Gm[baseOffset + i * 128 * mSize], cInt32L0Tensor, fixParams);
        // }

        // // NZ
        // FixpipeParamsV220 fixParams;
        // fixParams.nSize = mSize;
        // fixParams.mSize = 128;
        // fixParams.srcStride = 128;
        // fixParams.dstStride = headDim * AscendC::BLOCK_CUBE * sizeof(N_UPDATE_T) / AscendC::ONE_BLK_SIZE; // 注意:不使能NZ2ND时,这个参数的单位为datablock(32B)
        // fixParams.ndNum = 1;
        // uint32_t loopTimes = headDim / 128; // 不考虑D不是128倍数
        // for (uint32_t i = 0; i < loopTimes; i++) {
        //     Fixpipe<N_UPDATE_T, N_UPDATE_T, CFG_NZ>(mm2ResInt32Gm[baseOffset + i * 128 * 16], cInt32L0Tensor, fixParams);
        // }

        // GNZ
        FixpipeParamsV220 fixParams;
        constexpr uint32_t dSplit = 128;
        fixParams.nSize = 16 * (headDim / dSplit);
        fixParams.mSize = dSplit * (mSize / 16);
        fixParams.srcStride = 0;
        fixParams.dstStride = dSplit * mSize * sizeof(N_UPDATE_T) / AscendC::ONE_BLK_SIZE; // 注意:不使能NZ2ND时,这个参数的单位为datablock(32B)
        fixParams.ndNum = 1;
        Fixpipe<N_UPDATE_T, N_UPDATE_T, CFG_NZ>(mm2ResInt32Gm[baseOffset], cInt32L0Tensor, fixParams);

        SetAtomicNone();
    }

    SetFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
    cL0BufIter++;
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::AddNUpdateToOutput(const ExtraInfoMla &info)
{
    uint32_t mSizeAct = info.gSize * info.s1Size;
    uint32_t mSize = Align(mSizeAct, 16U);
    WaitFlag<HardEvent::M_MTE1>(BT_EVENT0 + btBufIter % 2);
    LocalTensor<N_UPDATE_T> btC2Tensor = biasBTTensorPingPong[(btBufIter % 2) * (BT_PP_SIZE / sizeof(N_UPDATE_T))];

    {
        // 将Nupdate按int32的方式累积到Oi-1, 一次搬运两个vector计算的结果
        WaitFlag<HardEvent::MTE1_MTE2>(BIAS_EVENT0 + biasL1BufIter % 2);
        LocalTensor<N_UPDATE_T> biasTensor = biasL1Tensor[(biasL1BufIter % 2) * (BT_PP_SIZE / sizeof(N_UPDATE_T))];
        DataCopy(biasTensor, nUpdateGm[(info.loop % PRE_LOAD_NUM_MLA) * G_MAX], mSize);
        SetFlag<HardEvent::MTE2_MTE1>(BIAS_EVENT0 + biasL1BufIter % 2);
        WaitFlag<HardEvent::MTE2_MTE1>(BIAS_EVENT0 + biasL1BufIter % 2);
        DataCopy(btC2Tensor, biasTensor, mSize);
        SetFlag<HardEvent::MTE1_MTE2>(BIAS_EVENT0 + biasL1BufIter % 2);
        // biasL1BufIter++;
    }

    SetFlag<HardEvent::MTE1_M>(BT_EVENT0 + btBufIter % 2);
    WaitFlag<HardEvent::MTE1_M>(BT_EVENT0 + btBufIter % 2);

    UpdatePreMm2Res(info, btC2Tensor, mSize);

    SetFlag<HardEvent::M_MTE1>(BT_EVENT0 + btBufIter % 2);
    // btBufIter++;
}

template <typename IFAT>
__aicore__ inline void IfaMatmulKvNzAmla<IFAT>::ComputeMm2(const ExtraInfoMla &info)
{
    if (!info.isFirstSInnerLoop) {
        AddNUpdateToOutput(info);
        PipeBarrier<PIPE_FIX>();
    }

    uint32_t mSizeAct = info.gSize * info.s1Size;
    uint32_t mSize = Align(mSizeAct, 16U);
    uint32_t nSize = BlockAlign<KV_T>(headDim);

    LocalTensor<KV_T> pTensor = kpL1Tensor[(kpL1BufIter % 2) * L1_KP_SIZE / sizeof(KV_T)];

    WaitFlag<HardEvent::MTE1_MTE2>(KP_EVENT0 + kpL1BufIter % 2);
    CopyInMm2AToL1(pTensor, info);
    SetFlag<HardEvent::MTE2_MTE1>(KP_EVENT0 + kpL1BufIter % 2);
    WaitFlag<HardEvent::MTE2_MTE1>(KP_EVENT0 + kpL1BufIter % 2);

    uint32_t nSplitSize = 128;
    uint32_t nLoops = (nSize + nSplitSize - 1) / nSplitSize;
    uint32_t nTail = nSize - (nLoops - 1) * nSplitSize;
    uint32_t subNSize = nSplitSize;

    for (uint32_t n = 0; n < nLoops; n++) {
        if (n == nLoops - 1) {
            subNSize = nTail;
        }

        // 切K
        uint32_t kSplitSize = 128;
        uint32_t kloops = (info.actualSingleProcessSInnerSize + kSplitSize - 1) / kSplitSize;
        uint32_t kTail = info.actualSingleProcessSInnerSize - (kloops - 1) * kSplitSize;
        uint32_t subKSize = kSplitSize;
        uint32_t subKSizeAct = kSplitSize;

        // wait_flag l0c
        WaitFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
        LocalTensor<MM_OUT_T> cL0Tensor = cL0TensorPingPong[(cL0BufIter % 2) * (L0C_PP_SIZE / sizeof(MM_OUT_T))];

        for (uint32_t k = 0; k < kloops; k++) { // 128 循环
            if (k == kloops - 1) {
                subKSizeAct = kTail;
                subKSize = Align(kTail, 16U);
            }

            WaitFlag<HardEvent::MTE1_MTE2>(V_EVENT0 + (vL1BufIter % 2));
            LocalTensor vTensor = vL1Tensor[(vL1BufIter % 2) * (L1_V_SIZE / sizeof(KV_T))];

            if constexpr (PAGE_ATTENTION) {
                uint64_t blockTableBaseOffset = info.bIdx * maxBlockNumPerBatch;
                uint32_t curSeqIdx = info.s2BatchOffset + k * kSplitSize;
                uint32_t copyFinishRowCnt = 0;
                while (copyFinishRowCnt < subKSizeAct) {
                    uint64_t blockIdOffset = curSeqIdx / kvCacheBlockSize; // 获取blcok table上的索引
                    uint64_t reaminRowCnt = curSeqIdx % kvCacheBlockSize;  // 获取在单个块上超出的行数
                    uint64_t idInBlockTable =
                        blockTableGm.GetValue(blockTableBaseOffset + blockIdOffset); // 从block table上的获取编号
                    // 计算可以拷贝行数
                    uint32_t copyRowCnt = kvCacheBlockSize - reaminRowCnt;
                    if (copyFinishRowCnt + copyRowCnt > subKSizeAct) {
                        copyRowCnt = subKSizeAct - copyFinishRowCnt;
                    }
                    uint64_t valueOffset = idInBlockTable * kvCacheBlockSize * headDim * kvHeadNum;
                    if constexpr (KV_LAYOUT_T == LAYOUT::NZ) {
                        uint32_t blockElementCnt = 32 / sizeof(KV_T);
                        if constexpr (KVINT4) {
                            blockElementCnt = 64;
                        }
                        valueOffset += (uint64_t)(info.n2Idx * headDim * kvCacheBlockSize) + reaminRowCnt * blockElementCnt;
                    } else {
                        if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND || LAYOUT_T == LAYOUT::TND) {
                            valueOffset += (uint64_t)(info.n2Idx * headDim) + reaminRowCnt * headDim * kvHeadNum;
                        } else {
                            valueOffset += (uint64_t)(info.n2Idx * headDim * kvCacheBlockSize) + reaminRowCnt * headDim;
                        }
                    }
                    CopyInMm2BToL1ForPA(vTensor, valueOffset, subKSize, copyFinishRowCnt, copyRowCnt, n * nSplitSize, subNSize);

                    // 更新循环变量
                    copyFinishRowCnt += copyRowCnt;
                    curSeqIdx += copyRowCnt;
                }
            } else {
                CopyInMm2BToL1(vTensor, info, k, kSplitSize, n, nSplitSize, subKSizeAct, subNSize); // 128 * 256
            }

            SetFlag<HardEvent::MTE2_MTE1>(V_EVENT0 + (vL1BufIter % 2));
            WaitFlag<HardEvent::MTE2_MTE1>(V_EVENT0 + (vL1BufIter % 2));

            uint32_t baseK = 128;
            uint32_t baseN = 128;
            uint32_t kL0LoopTimes = kSplitSize / baseK;
            for (uint32_t kL0Loop = 0; kL0Loop < kL0LoopTimes; kL0Loop++) {
                WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
                // WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
                LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[(bL0BufIter % 2) * (L0B_PP_SIZE / sizeof(KV_T))];
                LoadData2DParams loadData2DParamsForB;
                loadData2DParamsForB.startIndex = 0;
                loadData2DParamsForB.repeatTimes = (mSize / 16) * (baseK / (32 / sizeof(KV_T)));
                loadData2DParamsForB.srcStride = 1;
                loadData2DParamsForB.dstGap = 0;
                loadData2DParamsForB.ifTranspose = false;
                LoadData(bL0Tensor, pTensor[(k * kSplitSize + kL0Loop * baseK) * mSize], loadData2DParamsForB);
                // SetFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);
                // WaitFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);

                LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[(aL0BufIter % 2) * (L0A_PP_SIZE / sizeof(KV_T))];
                LoadData2DParams loadData2DParamsForA;
                loadData2DParamsForA.startIndex = 0;
                loadData2DParamsForA.repeatTimes = (baseK / 16) * (baseN / (32 / sizeof(KV_T)));
                loadData2DParamsForA.srcStride = 1;
                loadData2DParamsForA.dstGap = 0;
                loadData2DParamsForA.ifTranspose = true;
                LoadData(aL0Tensor, vTensor[kL0Loop * baseK * baseN], loadData2DParamsForA);

                SetFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);
                WaitFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);

                MmadParams mmadParams;
                mmadParams.m = baseN;
                mmadParams.n = mSize;
                mmadParams.k = subKSizeAct; // 适配S非对齐,需修改
                mmadParams.cmatrixInitVal = (k == 0);
                mmadParams.cmatrixSource = false;
                Mmad(cL0Tensor, aL0Tensor, bL0Tensor, mmadParams);

                PipeBarrier<PIPE_M>();

                SetFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
                aL0BufIter++;

                // SetFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
                bL0BufIter++;
            }

            // uint32_t baseK = 128;
            // uint32_t baseN = 128;
            // uint32_t kL0Loops = (subKSizeAct + baseK - 1) / baseK;
            // uint32_t kL0SizeTail = subKSizeAct - (kL0Loops - 1) * baseK;
            // for (uint32_t kL0Loop = 0, kL0SizeAct = baseK, kL0SizeAlign = baseK; kL0Loop < kL0Loops; kL0Loop++) {
            //     if (kL0Loop + 1 == kL0Loops) {
            //         kL0SizeAct = kL0SizeTail;
            //         kL0SizeAlign = Align(kL0SizeTail, 16U);
            //     }
            //     WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
            //     LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[(bL0BufIter % 2) * (L0B_PP_SIZE / sizeof(KV_T))];

            //     LoadData2DParams loadData2DParamsForB;
            //     loadData2DParamsForB.startIndex = 0;
            //     loadData2DParamsForB.repeatTimes = (mSize / 16) * (kL0SizeAlign / (32 / sizeof(KV_T)));
            //     loadData2DParamsForB.srcStride = 1;
            //     loadData2DParamsForB.dstGap = 0;
            //     loadData2DParamsForB.ifTranspose = false;
            //     LoadData(bL0Tensor, pTensor[(k * kSplitSize + kL0Loop * baseK) * mSize], loadData2DParamsForB);

            //     SetFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);
            //     WaitFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);

            //     uint32_t nL0Loops = nSplitSize / baseN; // 要求nSplitSize是baseN整数倍
            //     for (uint32_t i = 0; i < nL0Loops; i++) { // nSplitSize(256) 按照 128 切分两份，这里需要处理尾块
            //         WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
            //         LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[(aL0BufIter % 2) * (L0A_PP_SIZE / sizeof(KV_T))];

            //         LoadData2DParams loadData2DParamsForA;
            //         loadData2DParamsForA.startIndex = 0;
            //         loadData2DParamsForA.repeatTimes = (baseN / 16) * (kL0SizeAlign / (32 / sizeof(KV_T)));
            //         loadData2DParamsForA.srcStride = 1;
            //         loadData2DParamsForA.dstGap = 0;
            //         loadData2DParamsForA.ifTranspose = true;
            //         LoadData(aL0Tensor, vTensor, loadData2DParamsForA);

            //         SetFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);
            //         WaitFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);

            //         MmadParams mmadParams;
            //         mmadParams.m = baseN;
            //         mmadParams.n = mSize;
            //         mmadParams.k = kL0SizeAct;
            //         mmadParams.cmatrixInitVal = (k == 0) && (kL0Loop == 0);
            //         mmadParams.cmatrixSource = false;

            //         LocalTensor<MM_OUT_T> destL0C = cL0Tensor[mSize * baseN * i]; // 64 * 128

            //         Mmad(destL0C, aL0Tensor, bL0Tensor, mmadParams);

            //         SetFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
            //         aL0BufIter++;
            //     }

            //     SetFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
            //     bL0BufIter++;

            //     PipeBarrier<PIPE_M>();
            // }

            SetFlag<HardEvent::MTE1_MTE2>(V_EVENT0 + (vL1BufIter % 2));
            vL1BufIter++;
        }

        SetFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);
        WaitFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);

        if constexpr (AMLA != AMLAMODE::NORMAL) {
            if (!info.isFirstSInnerLoop) {
                SetAtomicAdd<MM_OUT_T>();
            }
            // // ND
            // FixpipeParamsV220 fixParams;
            // fixParams.nSize = mSizeAct;
            // fixParams.mSize = subNSize;
            // fixParams.srcStride = subNSize;
            // fixParams.dstStride = mSize;
            // fixParams.ndNum = 1;
            // Fixpipe(mm2ResGm[(info.bn2IdxInCurCore % (PRE_LOAD_NUM_MLA)) * bmm2ResUbSize + nSplitSize * n * mSize], cL0Tensor, fixParams);

            // // NZ
            // FixpipeParamsV220 fixParams;
            // fixParams.nSize = mSize;
            // fixParams.mSize = subNSize;
            // fixParams.srcStride = subNSize;
            // fixParams.dstStride = headDim * AscendC::BLOCK_CUBE * sizeof(MM_OUT_T) / AscendC::ONE_BLK_SIZE; // 注意:不使能NZ2ND时,这个参数的单位为datablock(32B)
            // fixParams.ndNum = 1;
            // Fixpipe<MM_OUT_T, MM_OUT_T, CFG_NZ>(mm2ResGm[(info.bn2IdxInCurCore % (PRE_LOAD_NUM_MLA)) * bmm2ResUbSize + nSplitSize * n * 16], cL0Tensor, fixParams);

            // GNZ
            FixpipeParamsV220 fixParams;
            fixParams.nSize = mSize; // 注意:不使能NZ2ND时,nSize必须为16倍数
            fixParams.mSize = subNSize;
            fixParams.srcStride = subNSize;
            fixParams.dstStride = subNSize * AscendC::BLOCK_CUBE * sizeof(MM_OUT_T) / AscendC::ONE_BLK_SIZE; // 注意:不使能NZ2ND时,这个参数的单位为datablock(32B)
            fixParams.ndNum = 1;
            Fixpipe<MM_OUT_T, MM_OUT_T, CFG_NZ>(mm2ResGm[(info.bn2IdxInCurCore % (PRE_LOAD_NUM_MLA)) * bmm2ResUbSize + nSplitSize * n * mSize], cL0Tensor, fixParams);
            if (!info.isFirstSInnerLoop) {
                SetAtomicNone();
            }
        } else {
            FixpipeParamsV220 fixParams;
            fixParams.nSize = mSizeAct;
            fixParams.mSize = subNSize;
            fixParams.srcStride = subNSize;
            fixParams.dstStride = mSize;
            fixParams.ndNum = 1;
            if (info.isBmm2Output) {
                if constexpr (IsSameType<OUT_T, bfloat16_t>::value) {
                    fixParams.quantPre = QuantMode_t::F322BF16;
                } else {
                    fixParams.quantPre = QuantMode_t::F322F16;
                }
                
                if (qSeqSize == 1) {
                    Fixpipe(attentionOutGm[info.attenOutOffset + nSplitSize * n], cL0Tensor, fixParams);
                } else {
                    if (LAYOUT_T == LAYOUT::BNSD) {
                        Fixpipe(attentionOutGm[info.attenOutOffset + nSplitSize * n], cL0Tensor, fixParams);
                    } else {
                        for (uint32_t i = 0; i < info.s1Size; i++) {
                            fixParams.mSize = info.gSize;
                            Fixpipe(attentionOutGm[info.attenOutOffset + nSplitSize * n + i * gSize * headDim],
                                    cL0Tensor[info.gSize * 16 * i], fixParams);
                        }
                    }
                }   
            } else {
                Fixpipe(mm2ResGm[(info.loop % (PRE_LOAD_NUM_MLA)) * bmm2ResUbSize + nSplitSize * n * mSize], cL0Tensor, fixParams);
            }
        }

        SetFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
        cL0BufIter++;
    }

    SetFlag<HardEvent::MTE1_MTE2>(KP_EVENT0 + kpL1BufIter % 2);
    kpL1BufIter++;

    PipeBarrier<PIPE_FIX>();
}

#endif