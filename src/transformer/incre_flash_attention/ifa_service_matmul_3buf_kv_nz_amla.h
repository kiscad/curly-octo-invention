/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ifa_service_matmul_3buf_kv_nz_amla.h
 * \brief
 */
#ifndef IFA_SERVICE_MATMUL_3BUF_KV_NZ_AMLA_H
#define IFA_SERVICE_MATMUL_3BUF_KV_NZ_AMLA_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "ifa_public_define.h"

template <typename IFAT>
class IfaMatmul3bufKvNzAmla {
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

    __aicore__ inline IfaMatmul3bufKvNzAmla() {};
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
    __aicore__ inline void UpdatePreMm2Res(const ExtraInfoMla &info, LocalTensor<N_UPDATE_T> btC2Tensor, uint32_t mIdx, uint32_t subMSize);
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

    // mte2 <> mte1 EventID   {EVENT_ID2, EVENT_ID3, EVENT_ID3}
    __aicore__ inline uint32_t Mte21EventId(uint32_t idx)
    {
        return (L1_EVENT0 + idx);
    }

    // L0AB m <> mte1 EventID 
    __aicore__ inline uint32_t Mte1MmABEventId(uint32_t idx)
    {
        return (L0AB_EVENT0 + idx);
    }

    // fix <> m EventID
    __aicore__ inline uint32_t MmFixpEventId(uint32_t idx)
    {
        return (L0C_EVENT0 + idx);
    }

    __aicore__ inline uint32_t GetL1BufFreeIdx(uint32_t aIdx, uint32_t bIdx)
    {
        // 0,1 -> 2
        // 0,2 -> 1
        // 1,2 -> 0
        // 1,0 -> 2
        // 2,0 -> 1
        // 2,1 -> 0
        return ((~(aIdx | bIdx)) & 0x3);
    }

    __aicore__ inline void CopyGmToL1(LocalTensor<KV_T> &l1Tensor, GlobalTensor<KV_T> &gmSrcTensor, uint32_t srcN,
                                      uint32_t srcD, uint32_t srcDstride);
    __aicore__ inline void CopyInMm1AToL1(LocalTensor<KV_T>& aL1Tensor, const ExtraInfoMla &info, uint32_t mSeqIdx, uint32_t mSizeAct);
    __aicore__ inline void CopyInMm1ARopeToL1(LocalTensor<KV_T>& aL1Tensor, const ExtraInfoMla &info, uint32_t mSeqIdx, uint32_t mSizeAct);
    __aicore__ inline void CopyInMm1BToL1ForPA(LocalTensor<KV_T>& bL1Tensor, const uint64_t keyGmBaseOffset,
        uint32_t copyTotalRowCntAlign, uint32_t copyStartRowCnt, uint32_t nActCopyRowCount);
    __aicore__ inline void CopyInMm1BRopeToL1ForPA(LocalTensor<KV_T>& bL1Tensor, const uint64_t keyGmBaseOffset,
        uint32_t copyTotalRowCntAlign, uint32_t copyStartRowCnt, uint32_t nActCopyRowCount);
    __aicore__ inline void CopyInMm2AToL1(LocalTensor<KV_T>& aL1Tensor, const ExtraInfoMla &info, uint32_t mSeqIdx, uint32_t subMSizeAct);
    __aicore__ inline void CopyInMm2BToL1ForPA(LocalTensor<KV_T>& bL1Tensor, const uint64_t valueGmBaseOffset,
        uint32_t copyTotalRowCntAlign, uint32_t copyStartRowCnt, uint32_t nActCopyRowCount,
        uint32_t copyStartColumnCount, uint32_t copyColumnCount);
    __aicore__ inline void LoadDataMm1A(LocalTensor<KV_T>& aL0Tensor, LocalTensor<KV_T>& aL1Tensor, uint32_t idx, uint32_t kSplitSize, uint32_t mSize, uint32_t kSize);
    __aicore__ inline void LoadDataMm1B(LocalTensor<KV_T>& bL0Tensor, LocalTensor<KV_T>& bL1Tensor, uint32_t idx, uint32_t kSplitSize, uint32_t kSize, uint32_t nSize);
    __aicore__ inline void LoadDataMm2A(LocalTensor<KV_T>& aL0Tensor, LocalTensor<KV_T>& aL1Tensor, uint32_t mSize, uint32_t startKL1, uint32_t kL0SizeAlign);
    __aicore__ inline void LoadDataMm2B(LocalTensor<KV_T> &bL0Tensor, LocalTensor<KV_T> &bL1Tensor, uint32_t bL1Offset,
                                        uint32_t nSize, uint32_t kSize, uint32_t kL1Size);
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
    uint64_t kvHeadNum = 0ULL;
    uint64_t gSize = 0ULL;

    uint64_t qSeqSize = 1ULL;
    uint64_t headDim = 0ULL;
    uint64_t headDimRope = 64ULL;

private:
    static constexpr uint32_t M_SPLIT_SIZE = 128; // m方向切分
    static constexpr uint32_t N_SPLIT_SIZE = 128; // n方向切分

    static constexpr uint32_t G_MAX = 512;
    static constexpr uint32_t BT_PP_SIZE = (2 * 1024);
    // L1 buffer size
    // 3 buf方案只针对非量化场景，如果是量化，或者是伪量化
    static constexpr uint32_t L1_BLOCK_SIZE = (128 * (512 + 64) * sizeof(Q_T));
    static constexpr uint32_t L1_BLOCK_OFFSET = 128 * (512 + 64);

    // L0 buffer size
    static constexpr uint32_t L0A_PP_SIZE = (32 * 1024);
    static constexpr uint32_t L0B_PP_SIZE = (32 * 1024);
    static constexpr uint32_t L0C_PP_SIZE = (64 * 1024);

    // mte2 <> mte1 EventID
    // L1 3buf, 使用3个eventId
    static constexpr uint32_t L1_EVENT0 = EVENT_ID2;
    static constexpr uint32_t L1_EVENT1 = EVENT_ID3;
    static constexpr uint32_t L1_EVENT2 = EVENT_ID4;

    static constexpr uint32_t BIAS_EVENT0 = EVENT_ID7;

    // m <> mte1 EventID
    static constexpr uint32_t L0AB_EVENT0 = EVENT_ID3;
    static constexpr uint32_t L0AB_EVENT1 = EVENT_ID4;

    static constexpr uint32_t BT_EVENT0 = EVENT_ID5;
    static constexpr uint32_t BT_EVENT1 = EVENT_ID6;

    // fix <> m EventID
    static constexpr uint32_t L0C_EVENT0 = EVENT_ID3;
    static constexpr uint32_t L0C_EVENT1 = EVENT_ID4;

    static constexpr IsResetLoad3dConfig LOAD3DV2_CONFIG = {false, false};

    // L1
    TBuf<TPosition::A1> bufL1;
    LocalTensor<Q_T> l1BlockTensor;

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

    // L1分成3块buf，用于记录
    uint32_t aL1BufIter = 0;
    uint32_t bL1BufIter = 1;
    uint32_t freeL1BufIter = 2;
    uint32_t abL0BufIter = 0;
    uint32_t cL0BufIter = 0;
    uint32_t biasL1BufIter = 0; // double buffer
    uint32_t btBufIter = 0; // double buffer
};

template <typename IFAT>
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::InitParams(uint64_t qHeadNum, uint64_t kvHeadNum, uint64_t headDim,
                                                       uint64_t headDimRope, uint64_t qSeqSize, uint32_t mmResUbSize,
                                                       uint32_t bmm2ResUbSize)
{
    this->qHeadNum = qHeadNum;
    this->kvHeadNum = kvHeadNum;
    this->headDim = headDim;
    this->headDimRope = headDimRope;
    this->qSeqSize = qSeqSize;
    this->mmResUbSize = mmResUbSize;
    this->bmm2ResUbSize = bmm2ResUbSize;
    this->gSize = qHeadNum / kvHeadNum;
}

template <typename IFAT>
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::InitMm1GlobalTensor(GlobalTensor<Q_T> queryGm, GlobalTensor<Q_T> qRopeGm,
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
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::InitMm2GlobalTensor(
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
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::InitPageAttentionInfo(GlobalTensor<int32_t> blockTableGm,
                                                                  uint32_t blockSize, uint32_t maxBlockNumPerBatch)
{
    this->blockTableGm = blockTableGm;
    this->kvCacheBlockSize = blockSize;
    this->maxBlockNumPerBatch = maxBlockNumPerBatch;
}

template <typename IFAT>
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::InitNUpdateGlobalTensor(GlobalTensor<N_UPDATE_T> nUpdateGm)
{
    this->nUpdateGm = nUpdateGm;
}

template <typename IFAT>
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::InitBuffers(TPipe *pipe)
{
    // L1
    pipe->InitBuffer(bufL1, L1_BLOCK_SIZE * 3); // (128K + 16K) * 3
    l1BlockTensor = bufL1.Get<Q_T>();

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
    // BT 最大4k TOdo:LOC最大1K
    pipe->InitBuffer(tmpBufBias, 1024); // bias 最大1K
    biasBTTensorPingPong = tmpBufBias.Get<N_UPDATE_T>();
}

template <typename IFAT>
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::UpdateKey(GlobalTensor<KV_T> keyGm)
{
    this->keyGm = keyGm;
}

template <typename IFAT>
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::UpdateValue(GlobalTensor<KV_T> valueGm)
{
    this->valueGm = valueGm;
}

template <typename IFAT>
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::AllocEventID()
{
    SetFlag<HardEvent::MTE1_MTE2>(L1_EVENT0);
    SetFlag<HardEvent::MTE1_MTE2>(L1_EVENT1);
    SetFlag<HardEvent::MTE1_MTE2>(L1_EVENT2);
    SetFlag<HardEvent::MTE1_MTE2>(BIAS_EVENT0);
    SetFlag<HardEvent::M_MTE1>(L0AB_EVENT0);
    SetFlag<HardEvent::M_MTE1>(L0AB_EVENT1);
    SetFlag<HardEvent::M_MTE1>(BT_EVENT0);
    SetFlag<HardEvent::M_MTE1>(BT_EVENT1);
    SetFlag<HardEvent::FIX_M>(L0C_EVENT0);
    SetFlag<HardEvent::FIX_M>(L0C_EVENT1);
}

template <typename IFAT>
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::FreeEventID()
{
    WaitFlag<HardEvent::MTE1_MTE2>(L1_EVENT0);
    WaitFlag<HardEvent::MTE1_MTE2>(L1_EVENT1);
    WaitFlag<HardEvent::MTE1_MTE2>(L1_EVENT2);
    WaitFlag<HardEvent::MTE1_MTE2>(BIAS_EVENT0);
    WaitFlag<HardEvent::M_MTE1>(L0AB_EVENT0);
    WaitFlag<HardEvent::M_MTE1>(L0AB_EVENT1);
    WaitFlag<HardEvent::M_MTE1>(BT_EVENT0);
    WaitFlag<HardEvent::M_MTE1>(BT_EVENT1);
    WaitFlag<HardEvent::FIX_M>(L0C_EVENT0);
    WaitFlag<HardEvent::FIX_M>(L0C_EVENT1);
}

template <typename IFAT>
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::LoadDataMm2A(LocalTensor<KV_T> &aL0Tensor, LocalTensor<KV_T> &aL1Tensor,
                                                         uint32_t mSize, uint32_t startKL1, uint32_t kL0SizeAlign)
{
    // 加载 64 * 128
    uint32_t mLoops = mSize / 16; // mSize需16对齐

    LocalTensor<KV_T> aL1SrcTensor = aL1Tensor[mSize * startKL1];

    for (uint32_t i = 0; i < mLoops; i++) {
        LoadData2DParams loadData2DParams;
        loadData2DParams.startIndex = 0;

        if constexpr (KVINT4) {
            loadData2DParams.repeatTimes = kL0SizeAlign / 64;
        } else {
            loadData2DParams.repeatTimes = kL0SizeAlign / (32 / sizeof(KV_T));
        }
        loadData2DParams.srcStride = mSize / 16;
        loadData2DParams.dstGap = 0;
        loadData2DParams.ifTranspose = false;

        LocalTensor<KV_T> tmpSrcTensor;
        if constexpr (KVINT4) {
            tmpSrcTensor = aL1SrcTensor[i * 16 * 64];
        } else {
            tmpSrcTensor = aL1SrcTensor[i * 16 * (32 / sizeof(KV_T))];
        }
        LoadData(aL0Tensor[i * 16 * kL0SizeAlign], tmpSrcTensor, loadData2DParams);
    }
}

template <typename IFAT>
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::LoadDataMm2B(LocalTensor<KV_T> &bL0Tensor, LocalTensor<KV_T> &bL1Tensor,
                                                         uint32_t bL1Offset, uint32_t nSize, uint32_t kSize,
                                                         uint32_t kL1Size)
{
    // L1 128 * 256; L0 64 * 128
    // kSize为16对齐, nSize为C0对齐
    uint32_t kloops = kSize / 16;

    LocalTensor<KV_T> srcTensor = bL1Tensor[bL1Offset];
    for (uint32_t i = 0; i < kloops; i++) {
        LoadData2DParams loadData2DParams;
        loadData2DParams.startIndex = 0;
        if constexpr (KVINT4) {
            loadData2DParams.repeatTimes = nSize / 64;
        } else {
            loadData2DParams.repeatTimes = nSize / (32 / sizeof(KV_T));
        }

        loadData2DParams.srcStride = kL1Size / 16;
        loadData2DParams.dstGap = 0;
        loadData2DParams.ifTranspose = true;

        LocalTensor<KV_T> tmpSrcTensor;
        if constexpr (KVINT4) {
            tmpSrcTensor = srcTensor[i * 16 * 64];
        } else {
            tmpSrcTensor = srcTensor[i * 16 * (32 / sizeof(KV_T))];
        }
        LoadData(bL0Tensor[i * 16 * nSize], tmpSrcTensor, loadData2DParams);
    }
}

template <typename IFAT>
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::CopyGmToL1(LocalTensor<KV_T>& l1Tensor, GlobalTensor<KV_T> &gmSrcTensor,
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
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::CopyInMm1AToL1(LocalTensor<KV_T> &l1Tensor,
                                                                   const ExtraInfoMla &info,
                                                                   uint32_t mSeqIdx, uint32_t mSizeAct)
{
    auto srcGm = queryGm[info.tensorAOffset + mSeqIdx * headDim];
    CopyGmToL1(l1Tensor, srcGm, mSizeAct, headDim, headDim);
}

template <typename IFAT>
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::CopyInMm1ARopeToL1(LocalTensor<KV_T> &l1Tensor,
                                                                       const ExtraInfoMla &info,
                                                                       uint32_t mSeqIdx, uint32_t mSizeAct)
{
    auto srcGm = qRopeGm[info.tensorARopeOffset + mSeqIdx * headDimRope];
    CopyGmToL1(l1Tensor, srcGm, mSizeAct, headDimRope, headDimRope);
}

template <typename IFAT>
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::CopyInMm1BToL1ForPA(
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
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::CopyInMm1BRopeToL1ForPA(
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
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::LoadDataMm1A(LocalTensor<KV_T>& aL0Tensor,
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

template <typename IFAT>
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::LoadDataMm1B(LocalTensor<KV_T> &l0Tensor,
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
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::CopyInMm2AToL1(LocalTensor<KV_T> &aL1Tensor,
                                                const ExtraInfoMla &info, uint32_t mSeqIdx, uint32_t subMSizeAct)
{
    // 全量拷贝 // 确认是否是紧密排布, actualSingleProcessSInnerSize是否需要32B对齐
    auto srcGm = vec1ResGm[(info.loop % PRE_LOAD_NUM_MLA) * mmResUbSize + mSeqIdx * info.actualSingleProcessSInnerSizeAlign]; 
    CopyGmToL1(aL1Tensor, srcGm, subMSizeAct, info.actualSingleProcessSInnerSize,
               info.actualSingleProcessSInnerSizeAlign);
}

template <typename IFAT>
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::CopyInMm2BToL1ForPA(LocalTensor<KV_T>& bL1Tensor,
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
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::ComputeMm1(const ExtraInfoMla &info)
{
    uint32_t mSizeAct = info.gSize * info.s1Size;
    uint32_t mloops = (mSizeAct + M_SPLIT_SIZE - 1) / M_SPLIT_SIZE;
    uint32_t mTail = mSizeAct - (mloops - 1) * M_SPLIT_SIZE;
    uint32_t subMSize = M_SPLIT_SIZE;     // 16对齐
    uint32_t subMSizeAct = M_SPLIT_SIZE;  // m的实际大小
    uint32_t mSeqIdx = 0;  // m方向的token记数，从0开始，每一轮m循环增加M_SPLIT_SIZE

    uint32_t nloops = (info.actualSingleProcessSInnerSize + N_SPLIT_SIZE - 1) / N_SPLIT_SIZE;
    uint32_t nTail = info.actualSingleProcessSInnerSize - (nloops - 1) * N_SPLIT_SIZE;
    uint32_t subNSize = N_SPLIT_SIZE;     // 16对齐
    uint32_t subNSizeAct = N_SPLIT_SIZE;  // n的实际大小
    int32_t nSnakeIdx = 0;  // n方向的token记数，从0开始，每一轮m循环增加M_SPLIT_SIZE
    int32_t nSnakeStep = 1;

    LocalTensor<KV_T> kTensor;      // kTensor需要跨m复用，需要定义在外面
    LocalTensor<KV_T> kRopeTensor;  // kRopeTensor需要跨m复用，需要定义在外面

    for (uint32_t m = 0; m < mloops; m++) {
        if (m == (mloops - 1)) {
            subMSizeAct = mTail;
            subMSize = Align(mTail, 16U);
        }
        mSeqIdx = m * M_SPLIT_SIZE;

        WaitFlag<HardEvent::MTE1_MTE2>(Mte21EventId(aL1BufIter));
        LocalTensor<Q_T> qTensor = l1BlockTensor[aL1BufIter * L1_BLOCK_OFFSET];
        LocalTensor<Q_T> qRopeTensor = qTensor[subMSize * BlockAlign<Q_T>(headDim)];
        CopyInMm1AToL1(qTensor, info, mSeqIdx, subMSizeAct);
        CopyInMm1ARopeToL1(qRopeTensor, info, mSeqIdx, subMSizeAct);
        SetFlag<HardEvent::MTE2_MTE1>(Mte21EventId(aL1BufIter));
        WaitFlag<HardEvent::MTE2_MTE1>(Mte21EventId(aL1BufIter));
    
        for (uint32_t n = 0; n < nloops; n++) {
            if (nSnakeIdx == (nloops - 1)) { // 处理n的尾块，需要通过nSnakeIdx来判断，nSnakeIdx才是表示实际的n方向的位置
                subNSizeAct = nTail;
                subNSize = Align(nTail, 16U);
            }
            if ((m == 0) || (n > 0)) { // m首轮，B存储到L1，其他n的首轮都复用前一轮的B
                WaitFlag<HardEvent::MTE1_MTE2>(Mte21EventId(bL1BufIter));
                // CopyB keTnesor
                kTensor = l1BlockTensor[bL1BufIter * L1_BLOCK_OFFSET];
                kRopeTensor = kTensor[subNSize * BlockAlign<KV_T>(headDim)];

                if constexpr (PAGE_ATTENTION) {
                    uint64_t blockTableBaseOffset = info.bIdx * maxBlockNumPerBatch;
                    uint32_t curSeqIdx = info.s2BatchOffset + nSnakeIdx * N_SPLIT_SIZE; // 使用nSnakeIdx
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
                }

                SetFlag<HardEvent::MTE2_MTE1>(Mte21EventId(bL1BufIter));
                WaitFlag<HardEvent::MTE2_MTE1>(Mte21EventId(bL1BufIter));
            }

            // K轴 循环
            uint32_t kSplitSize = 112;
            uint32_t kSize = BlockAlign<KV_T>(headDim) + BlockAlign<KV_T>(headDimRope);
            uint32_t kloops = (kSize - 128 + kSplitSize - 1) / kSplitSize + 1; //前4次112, 最后一次128
            uint32_t subKSize = kSplitSize;
            WaitFlag<HardEvent::FIX_M>(MmFixpEventId(cL0BufIter % 2));
            LocalTensor cL0Tensor = cL0TensorPingPong[(cL0BufIter % 2) * (L0C_PP_SIZE / sizeof(MM_OUT_T))];
            for (uint32_t k = 0; k < kloops; k++) {
                if (k + 1 == kloops) {
                    subKSize = kSize - (kloops - 1) * kSplitSize;
                }

                WaitFlag<HardEvent::M_MTE1>(Mte1MmABEventId(abL0BufIter % 2));
                LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[(abL0BufIter % 2) * (L0A_PP_SIZE / sizeof(KV_T))];
                LoadDataMm1A(aL0Tensor, qTensor, k, kSplitSize, subMSize, subKSize);
                LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[(abL0BufIter % 2) * (L0B_PP_SIZE / sizeof(KV_T))];
                LoadDataMm1B(bL0Tensor, kTensor, k, kSplitSize, subKSize, subNSize);
                SetFlag<HardEvent::MTE1_M>(Mte1MmABEventId(abL0BufIter % 2));
                WaitFlag<HardEvent::MTE1_M>(Mte1MmABEventId(abL0BufIter % 2));

                MmadParams mmadParams;
                mmadParams.m = subMSizeAct;
                mmadParams.n = subNSize;
                mmadParams.k = subKSize;
                mmadParams.cmatrixInitVal = (k == 0);
                mmadParams.cmatrixSource = false;
    
                Mmad(cL0Tensor, aL0Tensor, bL0Tensor, mmadParams);
                if ((mmadParams.m / 16) * (mmadParams.n / 16) < 10) {
                    PipeBarrier<PIPE_M>();
                }
    
                SetFlag<HardEvent::M_MTE1>(Mte1MmABEventId(abL0BufIter % 2));
                abL0BufIter++;
            }

            if (n != (nloops - 1)) { // n最后一轮，需要将B驻留在L1中，用于下一轮的计算
                SetFlag<HardEvent::MTE1_MTE2>(Mte21EventId(bL1BufIter)); // 反向同步，表示L1中的B被mte1消费完
                bL1BufIter = freeL1BufIter;
                freeL1BufIter = GetL1BufFreeIdx(aL1BufIter, bL1BufIter);
                // nSnakeIdx += nSnakeStep;
            } else { // n最后一轮，如snake般调转遍历方向
                nSnakeStep *= -1;
            }

            SetFlag<HardEvent::M_FIX>(MmFixpEventId(cL0BufIter % 2));
            WaitFlag<HardEvent::M_FIX>(MmFixpEventId(cL0BufIter % 2));
    
            FixpipeParamsV220 fixParams;
            fixParams.nSize = subNSize;
            fixParams.mSize = subMSizeAct;
            fixParams.srcStride = subMSize;
            fixParams.dstStride = info.actualSingleProcessSInnerSizeAlign; // mm1ResGm两行之间的间隔
            fixParams.ndNum = 1;
            Fixpipe(mm1ResGm[(info.loop % (PRE_LOAD_NUM_MLA)) * mmResUbSize + m * info.actualSingleProcessSInnerSizeAlign * M_SPLIT_SIZE + nSnakeIdx * N_SPLIT_SIZE], cL0Tensor, fixParams);
            if (n != (nloops - 1)) {
                nSnakeIdx += nSnakeStep;
            }
            SetFlag<HardEvent::FIX_M>(MmFixpEventId(cL0BufIter % 2));
            cL0BufIter++;
        }

        SetFlag<HardEvent::MTE1_MTE2>(Mte21EventId(aL1BufIter)); // 反向同步，表示L1中的A已经被mte1消费完
        aL1BufIter = freeL1BufIter;
        freeL1BufIter = GetL1BufFreeIdx(aL1BufIter, bL1BufIter);
        if (m == (mloops - 1)) { // m最后一轮，把L1中的B释放掉
            SetFlag<HardEvent::MTE1_MTE2>(Mte21EventId(bL1BufIter)); // 反向同步，表示L1已经被mte1消费完
            bL1BufIter = freeL1BufIter;
            freeL1BufIter = GetL1BufFreeIdx(aL1BufIter, bL1BufIter);
        }
    }
}

template <typename IFAT>
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::UpdatePreMm2Res(const ExtraInfoMla &info, LocalTensor<N_UPDATE_T> btC2Tensor, uint32_t mIdx, uint32_t subMSize)
{
    WaitFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
    LocalTensor<MM_OUT_T> cL0Tensor = cL0TensorPingPong[(cL0BufIter % 2) * (L0C_PP_SIZE / sizeof(MM_OUT_T))];
    LocalTensor<N_UPDATE_T> cInt32L0Tensor = cL0Tensor.template ReinterpretCast<N_UPDATE_T>();
    uint32_t nSize = BlockAlign<KV_T>(headDim);
        InitConstValueParams<int32_t> params(1, 8, 0, 0);

        WaitFlag<HardEvent::M_MTE1>(L0AB_EVENT0 + abL0BufIter % 2);
        LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[(abL0BufIter % 2) * (L0A_PP_SIZE / sizeof(KV_T))];
        LocalTensor<int8_t> aInt8L0Tensor = aL0Tensor.template ReinterpretCast<int8_t>();
        LocalTensor<int32_t> aInt32L0Tensor = aL0Tensor.template ReinterpretCast<int32_t>();
        InitConstValue(aInt32L0Tensor, params);

        LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[(abL0BufIter % 2) * (L0B_PP_SIZE / sizeof(KV_T))];
        LocalTensor<int8_t> bInt8L0Tensor = bL0Tensor.template ReinterpretCast<int8_t>();
        LocalTensor<int32_t> bInt32L0Tensor = bL0Tensor.template ReinterpretCast<int32_t>();
        InitConstValue(bInt32L0Tensor, params);

        SetFlag<HardEvent::MTE1_M>(L0AB_EVENT0 + abL0BufIter % 2);
        WaitFlag<HardEvent::MTE1_M>(L0AB_EVENT0 + abL0BufIter % 2);

        {
            MmadParams mmadParams;
            mmadParams.m = 128;
            mmadParams.n = subMSize;
            mmadParams.k = 32;
            mmadParams.cmatrixInitVal = false;
            mmadParams.cmatrixSource = true;
            Mmad(cInt32L0Tensor, aInt8L0Tensor, bInt8L0Tensor, btC2Tensor, mmadParams);
        }

        SetFlag<HardEvent::M_MTE1>(L0AB_EVENT0 + abL0BufIter % 2);
        abL0BufIter++;

        SetFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);
        WaitFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);

        SetAtomicAdd<int32_t>();
        // mm2的结果不需要多块了，都往一个地方累加
        uint64_t baseOffset = (info.bn2IdxInCurCore % (PRE_LOAD_NUM_MLA)) * bmm2ResUbSize + mIdx * nSize * M_SPLIT_SIZE;

        // GNZ GU broadcast m 1->128
        FixpipeParamsV220 fixParams;
        constexpr uint32_t dSplit = 128;
        fixParams.nSize = 16 * (headDim / dSplit);
        fixParams.mSize = dSplit * (subMSize / 16);
        fixParams.srcStride = 0;
        fixParams.dstStride = dSplit * subMSize * sizeof(N_UPDATE_T) / AscendC::ONE_BLK_SIZE; // 注意:不使能NZ2ND时,这个参数的单位为datablock(32B)
        fixParams.ndNum = 1;
        Fixpipe<N_UPDATE_T, N_UPDATE_T, CFG_NZ>(mm2ResInt32Gm[baseOffset], cInt32L0Tensor, fixParams);
        SetAtomicNone();

    SetFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
    cL0BufIter++;
}

template <typename IFAT>
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::AddNUpdateToOutput(const ExtraInfoMla &info)
{
    uint32_t mSizeAct = info.gSize * info.s1Size;
    uint32_t mSize = Align(mSizeAct, 16U);

    // 将Nupdate按int32的方式累积到Oi-1, 一次搬运两个vector计算的结果
    WaitFlag<HardEvent::MTE1_MTE2>(BIAS_EVENT0 + biasL1BufIter % 2);
    LocalTensor<N_UPDATE_T> biasTensor = biasL1Tensor[(biasL1BufIter % 2) * (BT_PP_SIZE / sizeof(N_UPDATE_T))];
    DataCopy(biasTensor, nUpdateGm[(info.loop % PRE_LOAD_NUM_MLA) * G_MAX], mSize);
    SetFlag<HardEvent::MTE2_MTE1>(BIAS_EVENT0 + biasL1BufIter % 2);
    WaitFlag<HardEvent::MTE2_MTE1>(BIAS_EVENT0 + biasL1BufIter % 2);
    uint32_t mloops = (mSizeAct + M_SPLIT_SIZE - 1) / M_SPLIT_SIZE;
    uint32_t mTail = mSizeAct - (mloops - 1) * M_SPLIT_SIZE;
    uint32_t subMSizeAct = M_SPLIT_SIZE;
    uint32_t subMSize = M_SPLIT_SIZE;
    for (int m = 0; m < mloops; m++) {
        if (m == (mloops - 1)) {
            subMSizeAct = mTail;
            subMSize = Align(mTail, 16U);
        }
        WaitFlag<HardEvent::M_MTE1>(BT_EVENT0 + btBufIter % 2);
        LocalTensor<N_UPDATE_T> btC2Tensor = biasBTTensorPingPong[(btBufIter % 2) * (BT_PP_SIZE / sizeof(N_UPDATE_T))];
        DataCopy(btC2Tensor, biasTensor[m * M_SPLIT_SIZE], subMSize);

        SetFlag<HardEvent::MTE1_M>(BT_EVENT0 + btBufIter % 2);
        WaitFlag<HardEvent::MTE1_M>(BT_EVENT0 + btBufIter % 2);

        UpdatePreMm2Res(info, btC2Tensor, m, subMSize);
        SetFlag<HardEvent::M_MTE1>(BT_EVENT0 + btBufIter % 2);
        // btBufIter++;
    }
    SetFlag<HardEvent::MTE1_MTE2>(BIAS_EVENT0 + biasL1BufIter % 2);
    // biasL1BufIter++;
}

template <typename IFAT>
__aicore__ inline void IfaMatmul3bufKvNzAmla<IFAT>::ComputeMm2(const ExtraInfoMla &info)
{
    uint32_t mSizeAct = info.gSize * info.s1Size;
    uint32_t mSize = (info.gSize * info.s1Size + 16 - 1) / 16;
    uint32_t mloops = (mSizeAct + M_SPLIT_SIZE - 1) / M_SPLIT_SIZE;
    uint32_t mTail = mSizeAct - (mloops - 1) * M_SPLIT_SIZE;
    uint32_t subMSize = M_SPLIT_SIZE;     // 16对齐
    uint32_t subMSizeAct = M_SPLIT_SIZE;  // m的实际大小
    uint32_t mSeqIdx = 0;  // m方向的token记数，从0开始，每一轮m循环增加M_SPLIT_SIZE

    uint32_t nSize = BlockAlign<KV_T>(headDim);
    uint32_t nloops = (nSize + N_SPLIT_SIZE - 1) / N_SPLIT_SIZE;
    uint32_t nTail = nSize - (nloops - 1) * N_SPLIT_SIZE;
    uint32_t subNSize = N_SPLIT_SIZE;     // 16对齐
    uint32_t subNSizeAct = N_SPLIT_SIZE;  // n的实际大小
    int32_t nSnakeIdx = 0;  // n方向的token记数，从0开始，每一轮m循环增加M_SPLIT_SIZE
    int32_t nSnakeStep = 1;
    // K轴 循环
    uint32_t kSplitSize = 128;
    uint32_t kloops = (info.actualSingleProcessSInnerSize + kSplitSize - 1) / kSplitSize;
    uint32_t kTail = info.actualSingleProcessSInnerSize - (kloops - 1) * kSplitSize;
    uint32_t subKSize = kSplitSize;
    uint32_t subKSizeAct = kSplitSize;
    uint32_t subKSizeAlign = kSplitSize;
    LocalTensor<KV_T> vTensor;      // vTensor需要跨m复用，需要定义在外面
    LocalTensor<KV_T> subvTensor;      // subvTensor需要跨m复用，需要定义在外面
    if (!info.isFirstSInnerLoop) {  // 轮训m/N_SIPLIT_SIZE次
        AddNUpdateToOutput(info);
        PipeBarrier<PIPE_FIX>();
    }
    for (uint32_t m = 0; m < mloops; m++) {
        if (m == (mloops - 1)) {
            subMSizeAct = mTail;
            subMSize = Align(mTail, 16U);
        }
        mSeqIdx = m * M_SPLIT_SIZE;

        WaitFlag<HardEvent::MTE1_MTE2>(Mte21EventId(aL1BufIter));
        LocalTensor<KV_T> pTensor = l1BlockTensor[aL1BufIter * L1_BLOCK_OFFSET];
        CopyInMm2AToL1(pTensor, info, mSeqIdx, subMSizeAct);
        SetFlag<HardEvent::MTE2_MTE1>(Mte21EventId(aL1BufIter));
        WaitFlag<HardEvent::MTE2_MTE1>(Mte21EventId(aL1BufIter));
        
        // k轴大小
        uint32_t kSize = BlockAlign<KV_T>(info.actualSingleProcessSInnerSize);
        uint32_t kSizeAct = info.actualSingleProcessSInnerSize;

        for (uint32_t n = 0; n < nloops; n++) {
            if (nSnakeIdx == (nloops - 1)) { // 处理n的尾块，需要通过nSnakeIdx来判断，nSnakeIdx才是表示实际的n方向的位置
                subNSizeAct = nTail;
                subNSize = Align(nTail, 16U);
            }
            if ((m == 0) || (n > 0)) { // m首轮，B存储到L1，其他n的首轮都复用前一轮的B
                WaitFlag<HardEvent::MTE1_MTE2>(Mte21EventId(bL1BufIter));
                // CopyB keTnesor
                vTensor = l1BlockTensor[bL1BufIter * L1_BLOCK_OFFSET];
                for (uint32_t k = 0; k < kloops; k++) { // 128 循环
                    if (k == kloops - 1) {
                        subKSizeAct = kTail;
                        subKSize = Align(kTail, 16U);
                    }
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
                            subvTensor = vTensor[k * kSplitSize * N_SPLIT_SIZE];
                            CopyInMm2BToL1ForPA(subvTensor, valueOffset, subKSize, copyFinishRowCnt, copyRowCnt, nSnakeIdx * N_SPLIT_SIZE, subNSize);
                            // 更新循环变量
                            copyFinishRowCnt += copyRowCnt;
                            curSeqIdx += copyRowCnt;
                        }
                    }
                }
                SetFlag<HardEvent::MTE2_MTE1>(Mte21EventId(bL1BufIter));
                WaitFlag<HardEvent::MTE2_MTE1>(Mte21EventId(bL1BufIter));
            }

            WaitFlag<HardEvent::FIX_M>(MmFixpEventId(cL0BufIter % 2));
            LocalTensor cL0Tensor = cL0TensorPingPong[(cL0BufIter % 2) * (L0C_PP_SIZE / sizeof(MM_OUT_T))];
            uint32_t baseK = 128;
            uint32_t baseN = 128;
            for (uint32_t k = 0; k < kloops; k++) {
                if (k + 1 == kloops) {
                    subKSizeAct = kTail;
                    subKSizeAlign = Align(kTail, 16U);
                }
                WaitFlag<HardEvent::M_MTE1>(Mte1MmABEventId(abL0BufIter % 2));
                LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[(abL0BufIter % 2) * (L0B_PP_SIZE / sizeof(KV_T))];
                LoadData2DParams loadData2DParamsForB;
                loadData2DParamsForB.startIndex = 0;
                loadData2DParamsForB.repeatTimes = (subMSize / 16) * (baseK / (32 / sizeof(KV_T)));
                loadData2DParamsForB.srcStride = 1;
                loadData2DParamsForB.dstGap = 0;
                loadData2DParamsForB.ifTranspose = false;
                LoadData(bL0Tensor, pTensor[k * kSplitSize * subMSize], loadData2DParamsForB);
                // SetFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);
                // WaitFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);

                LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[(abL0BufIter % 2) * (L0A_PP_SIZE / sizeof(KV_T))];
                LoadData2DParams loadData2DParamsForA;
                loadData2DParamsForA.startIndex = 0;
                loadData2DParamsForA.repeatTimes = (baseK / 16) * (baseN / (32 / sizeof(KV_T)));
                loadData2DParamsForA.srcStride = 1;
                loadData2DParamsForA.dstGap = 0;
                loadData2DParamsForA.ifTranspose = true;
                LoadData(aL0Tensor, vTensor[k * baseK * baseN], loadData2DParamsForA);
                SetFlag<HardEvent::MTE1_M>(Mte1MmABEventId(abL0BufIter % 2));
                WaitFlag<HardEvent::MTE1_M>(Mte1MmABEventId(abL0BufIter % 2));

                MmadParams mmadParams;  // 参数确认
                mmadParams.m = subNSize;
                mmadParams.n = subMSize;
                mmadParams.k = subKSizeAct;
                mmadParams.cmatrixInitVal = (k == 0);
                mmadParams.cmatrixSource = false;

                Mmad(cL0Tensor, aL0Tensor, bL0Tensor, mmadParams);
                if ((mmadParams.m / 16) * (mmadParams.n / 16) < 10) {
                    PipeBarrier<PIPE_M>();
                }
                SetFlag<HardEvent::M_MTE1>(Mte1MmABEventId(abL0BufIter % 2));
                abL0BufIter++;
            }

            if (n != (nloops - 1)) { // n最后一轮，需要将B驻留在L1中，用于下一轮的计算
                SetFlag<HardEvent::MTE1_MTE2>(Mte21EventId(bL1BufIter)); // 反向同步，表示L1中的B被mte1消费完
                bL1BufIter = freeL1BufIter;
                freeL1BufIter = GetL1BufFreeIdx(aL1BufIter, bL1BufIter);
                // nSnakeIdx += nSnakeStep;
            } else { // n最后一轮，如snake般调转遍历方向
                nSnakeStep *= -1;
            }

            SetFlag<HardEvent::M_FIX>(MmFixpEventId(cL0BufIter % 2));
            WaitFlag<HardEvent::M_FIX>(MmFixpEventId(cL0BufIter % 2));

        if constexpr (AMLA != AMLAMODE::NORMAL) {
            if (!info.isFirstSInnerLoop) {
                SetAtomicAdd<MM_OUT_T>();
            }
            // GNZ
            FixpipeParamsV220 fixParams;
            fixParams.nSize = subMSize;
            fixParams.mSize = subNSize;
            fixParams.srcStride = subNSize;
            fixParams.dstStride = subNSize * AscendC::BLOCK_CUBE * sizeof(MM_OUT_T) / AscendC::ONE_BLK_SIZE; // 注意:不使能NZ2ND时,这个参数的单位为datablock(32B)
            fixParams.ndNum = 1;
            Fixpipe<MM_OUT_T, MM_OUT_T, CFG_NZ>(mm2ResGm[(info.bn2IdxInCurCore % (PRE_LOAD_NUM_MLA)) * bmm2ResUbSize +
                                                m * nSize * M_SPLIT_SIZE + N_SPLIT_SIZE * nSnakeIdx * subMSize],
                                                cL0Tensor, fixParams);
            if (n != (nloops - 1)) {
                nSnakeIdx += nSnakeStep;
            }
            if (!info.isFirstSInnerLoop) {
                SetAtomicNone();
            } 
        } else {
            FixpipeParamsV220 fixParams;
            fixParams.nSize = mSizeAct;
            fixParams.mSize = subNSize;
            fixParams.srcStride = subNSize;
            fixParams.dstStride = subMSize;
            fixParams.ndNum = 1;

            if (info.isBmm2Output) {
                if constexpr (IsSameType<OUT_T, bfloat16_t>::value) {
                    fixParams.quantPre = QuantMode_t::F322BF16;
                } else {
                    fixParams.quantPre = QuantMode_t::F322F16;
                }
                
                if (qSeqSize == 1) {
                    Fixpipe(attentionOutGm[info.attenOutOffset + N_SPLIT_SIZE * n], cL0Tensor, fixParams);
                } else {
                    if (LAYOUT_T == LAYOUT::BNSD) {
                        Fixpipe(attentionOutGm[info.attenOutOffset + N_SPLIT_SIZE * n], cL0Tensor, fixParams);
                    } else {
                        for (uint32_t i = 0; i < info.s1Size; i++) {
                            fixParams.mSize = info.gSize;
                            Fixpipe(attentionOutGm[info.attenOutOffset + N_SPLIT_SIZE * n + i * gSize * headDim],
                                    cL0Tensor[info.gSize * 16 * i], fixParams);
                        }
                    }
                }   
            } else {
                Fixpipe(mm2ResGm[(info.loop % (PRE_LOAD_NUM_MLA)) * bmm2ResUbSize + N_SPLIT_SIZE * n * subMSize], cL0Tensor, fixParams);
            }
        }

            SetFlag<HardEvent::FIX_M>(MmFixpEventId(cL0BufIter % 2));
            cL0BufIter++;
        }

        SetFlag<HardEvent::MTE1_MTE2>(Mte21EventId(aL1BufIter)); // 反向同步，表示L1中的A已经被mte1消费完
        aL1BufIter = freeL1BufIter;
        freeL1BufIter = GetL1BufFreeIdx(aL1BufIter, bL1BufIter);
        if (m == (mloops - 1)) { // m最后一轮，把L1中的B释放掉
            SetFlag<HardEvent::MTE1_MTE2>(Mte21EventId(bL1BufIter)); // 反向同步，表示L1已经被mte1消费完
            bL1BufIter = freeL1BufIter;
            freeL1BufIter = GetL1BufFreeIdx(aL1BufIter, bL1BufIter);
        }
    }
}

#endif