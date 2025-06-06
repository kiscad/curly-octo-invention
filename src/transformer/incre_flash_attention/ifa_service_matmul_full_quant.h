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
 * \file ifa_service_matmul_kv_nd_s8.h
 * \brief
 */
#ifndef IFA_SERVICE_MATMUL_FULL_QUANT_H
#define IFA_SERVICE_MATMUL_FULL_QUANT_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "ifa_public_define.h"

template <typename IFAT>
class IfaMatmulFullQuant {
public:
    // 中间计算数据类型为float，高精度模式
    using T = float;

    using KV_T = typename IFAT::kvType;
    using OUT_T = typename IFAT::outputType;

    using ROPE_T = typename IFAT::orginalType;

    static constexpr bool PAGE_ATTENTION = IFAT::pageAttention;
    static constexpr LAYOUT LAYOUT_T = IFAT::layout;
    static constexpr LAYOUT KV_LAYOUT_T = IFAT::kvLayout;
    static constexpr bool KVINT4 = IsSameType<KV_T, int4b_t>::value;
    static constexpr bool QUANT = (IsSameType<KV_T, KV_T>::value && IsSameType<KV_T, int8_t>::value);

    using MMAD_OUT_T = typename AscendC::Conditional<QUANT, int32_t, T>::type;
    using MM1_OUT_T = typename AscendC::Conditional<QUANT, int32_t, T>::type;
#ifdef QUANT_MM2_FP16
    using MM2_OUT_T = typename AscendC::Conditional<QUANT, half, T>::type;
#else
    using MM2_OUT_T = typename AscendC::Conditional<QUANT, int32_t, T>::type;
#endif

    __aicore__ inline IfaMatmulFullQuant() {};
    __aicore__ inline void InitParams(uint64_t qHeadNum, uint64_t kvHeadNum, uint64_t headDim, uint64_t headDimRope,
                                      uint64_t qSeqSize, uint32_t mmResUbSize, uint32_t bmm2ResUbSize);
    __aicore__ inline void InitMm1GlobalTensor(GlobalTensor<KV_T> queryGm, GlobalTensor<ROPE_T> qRopeGm,
        GlobalTensor<KV_T> keyGm, GlobalTensor<ROPE_T> kRopeGm, GlobalTensor<MM1_OUT_T> mm1ResGm);
    __aicore__ inline void InitMm2GlobalTensor(GlobalTensor<KV_T> vec1ResGm, GlobalTensor<KV_T> valueGm,
        GlobalTensor<MM2_OUT_T> mm2ResGm, GlobalTensor<OUT_T> attentionOutGm);
    __aicore__ inline void InitPageAttentionInfo(GlobalTensor<int32_t> blockTableGm, uint32_t blockSize,
        uint32_t maxBlockNumPerBatch);
    __aicore__ inline void InitBuffers(TPipe *pipe);
    __aicore__ inline void UpdateKey(GlobalTensor<KV_T> keyGm);
    __aicore__ inline void UpdateValue(GlobalTensor<KV_T> valueGm);

    __aicore__ inline void AllocEventID();
    __aicore__ inline void FreeEventID();
    __aicore__ inline void ComputeMm1(const ExtraInfoMla &info);
    __aicore__ inline void ComputeMm2(const ExtraInfoMla &info);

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

    template <typename DT>
    __aicore__ inline void CopyGmToL1(LocalTensor<DT> &l1Tensor, GlobalTensor<DT> &gmSrcTensor, uint32_t srcN,
                                      uint32_t srcD, uint32_t srcDstride, uint32_t dstNAlign = 16);
    __aicore__ inline void CopyInMm1AToL1(LocalTensor<KV_T>& aL1Tensor, const ExtraInfoMla &info);
    __aicore__ inline void CopyInMm1ARopeToL1(LocalTensor<ROPE_T>& aL1Tensor, const ExtraInfoMla &info);
    __aicore__ inline void CopyInMm1BToL1(LocalTensor<KV_T>& bL1Tensor, const ExtraInfoMla &info, uint32_t subNid, uint32_t subNSize, uint32_t nSplitSize);
    __aicore__ inline void CopyInMm1BRopeToL1(LocalTensor<ROPE_T>& bL1Tensor, const ExtraInfoMla &info, uint32_t subNid, uint32_t subNSize, uint32_t nSplitSize);
    __aicore__ inline void CopyInMm1BToL1ForPA(LocalTensor<KV_T>& bL1Tensor, const uint64_t keyGmBaseOffset,
        uint32_t copyTotalRowCntAlign, uint32_t copyStartRowCnt, uint32_t nActCopyRowCount);
    __aicore__ inline void CopyInMm1BRopeToL1ForPA(LocalTensor<ROPE_T>& bL1Tensor, const uint64_t keyGmBaseOffset,
        uint32_t copyTotalRowCntAlign, uint32_t copyStartRowCnt, uint32_t nActCopyRowCount);
    __aicore__ inline void CopyInMm2AToL1(LocalTensor<KV_T>& aL1Tensor, const ExtraInfoMla &info);
    __aicore__ inline void CopyInMm2BToL1(LocalTensor<KV_T>& aL1Tensor, const ExtraInfoMla &info, uint32_t subKid,
        uint32_t kSplitSize, uint32_t subNid, uint32_t nSplitSize, uint32_t subKSize, uint32_t subNSize);
    __aicore__ inline void CopyInMm2BToL1ForPA(LocalTensor<KV_T>& bL1Tensor, const uint64_t valueGmBaseOffset,
        uint32_t copyTotalRowCntAlign, uint32_t copyStartRowCnt, uint32_t nActCopyRowCount,
        uint32_t copyStartColumnCount, uint32_t copyColumnCount);

    template <typename DT>
    __aicore__ inline void LoadDataMm1A(LocalTensor<DT>& aL0Tensor, const LocalTensor<DT>& aL1Tensor, uint32_t kidx, uint32_t kSplitSize, uint32_t mSize, uint32_t subMSize, uint32_t subkSize);
    template <typename DT>
    __aicore__ inline void LoadDataMm1B(LocalTensor<DT>& bL0Tensor, LocalTensor<DT>& bL1Tensor, uint32_t idx, uint32_t kSplitSize, uint32_t kSize, uint32_t nSize);
    __aicore__ inline void LoadDataMm2A(LocalTensor<KV_T>& aL0Tensor, const LocalTensor<KV_T>& aL1Tensor, uint32_t mSize, uint32_t subMSize, uint32_t subKid, uint32_t subKSize, uint32_t kSplitSize);
    __aicore__ inline void LoadDataMm2B(LocalTensor<KV_T>& bL0Tensor, LocalTensor<KV_T>& bL1Tensor, uint32_t idx, uint32_t nSize, uint32_t subkSize, uint32_t kSplitSize, uint32_t kSize);

    __aicore__ inline void AddValToL0c(const ExtraInfoMla &info, LocalTensor<T> &cL0TensorFp32, uint32_t mSize, uint32_t nSize);

protected:
    // mm1
    GlobalTensor<KV_T> queryGm;
    GlobalTensor<ROPE_T> qRopeGm;
    GlobalTensor<KV_T> keyGm;
    GlobalTensor<ROPE_T> kRopeGm;
    GlobalTensor<MM1_OUT_T> mm1ResGm;

    // mm2
    GlobalTensor<KV_T> vec1ResGm;
    GlobalTensor<KV_T> valueGm;
    GlobalTensor<MM2_OUT_T> mm2ResGm;
    GlobalTensor<OUT_T> attentionOutGm;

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
    // L1
    static constexpr uint32_t L1_Q_SIZE = (256 * 512 + 256 * 64 * 2);   // Q常驻：256*512 + 256*64*2 = 160K    
    static constexpr uint32_t L1_KV_SIZE = (128 * 512 + 128 * 64 * 2);  // K开DB：128*512 + 128*64*2 = 80K * 2 = 160K
    static constexpr uint32_t L1_P_SIZE  = (256 * 512); // P全载L1，只分配1份L1空间：256*512 = 128K

    static constexpr uint32_t BT_PP_SIZE = (2 * 1024);

    // L0
    static constexpr uint32_t L0A_PP_SIZE = (32 * 1024);
    static constexpr uint32_t L0B_PP_SIZE = (32 * 1024);
    static constexpr uint32_t L0C_PP_SIZE = (64 * 1024);

    // mte2 <> mte1
    static constexpr uint32_t Q_EVENT0 = EVENT_ID2;
    static constexpr uint32_t KV_EVENT0 = EVENT_ID3;
    static constexpr uint32_t KV_EVENT1 = EVENT_ID4;
    static constexpr uint32_t P_EVENT0 = EVENT_ID5;
    static constexpr uint32_t BIAS_EVENT0 = EVENT_ID7;

    // m <> mte1
    static constexpr uint32_t L0A_EVENT0 = EVENT_ID3;
    static constexpr uint32_t L0A_EVENT1 = EVENT_ID4;
    // static constexpr uint32_t L0B_EVENT0 = EVENT_ID5;
    // static constexpr uint32_t L0B_EVENT1 = EVENT_ID6;

    static constexpr uint32_t BT_EVENT0 = EVENT_ID5;
    static constexpr uint32_t BT_EVENT1 = EVENT_ID6;

    // fix <> m
    static constexpr uint32_t L0C_EVENT0 = EVENT_ID3;
    static constexpr uint32_t L0C_EVENT1 = EVENT_ID4;

    TBuf<TPosition::A1> queryBufL1;
    LocalTensor<KV_T> qL1Tensor;

    TBuf<TPosition::A1> kvBufL1;
    LocalTensor<KV_T> kvL1Tensor;

    TBuf<TPosition::A1> pBufL1;
    LocalTensor<KV_T> pL1Tensor;

    // bias的buffer,组DB
    TBuf<TPosition::C1> biasBufL1;
    LocalTensor<int32_t> biasL1Tensor;

    TBuf<TPosition::A2> tmpBufL0A;
    LocalTensor<KV_T> aL0TensorPingPong;

    // L0_B
    TBuf<TPosition::B2> tmpBufL0B;
    LocalTensor<KV_T> bL0TensorPingPong;

    // L0_C
    TBuf<TPosition::CO1> tmpBufL0C;
    LocalTensor<MMAD_OUT_T> cL0TensorPingPong;

    // BT buffer
    TBuf<TPosition::C2> tmpBufBias;
    LocalTensor<int32_t> biasBTTensorPingPong;

    uint32_t qL1BufIter = 0;
    uint32_t kvL1BufIter = 0;
    uint32_t aL0BufIter = 0;
    uint32_t bL0BufIter = 0;
    uint32_t cL0BufIter = 0;
    uint32_t biasL1BufIter = 0; // double buffer
    uint32_t btBufIter = 0; // double buffer    
};

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::InitParams(uint64_t qHeadNum, uint64_t kvHeadNum, uint64_t headDim,
                                                       uint64_t headDimRope, uint64_t qSeqSize, uint32_t mmResUbSize,
                                                       uint32_t bmm2ResUbSize)
{
    this->qHeadNum = qHeadNum;
    //this->kvHeadNum = kvHeadNum;
    //this->headDim = headDim;
    //this->headDimRope = headDimRope;
    this->qSeqSize = qSeqSize;
    this->mmResUbSize = mmResUbSize;
    this->bmm2ResUbSize = bmm2ResUbSize;
    this->gSize = qHeadNum / kvHeadNum;
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::InitMm1GlobalTensor(GlobalTensor<KV_T> queryGm, GlobalTensor<ROPE_T> qRopeGm,
                                                                GlobalTensor<KV_T> keyGm, GlobalTensor<ROPE_T> kRopeGm,
                                                                GlobalTensor<MM1_OUT_T> mm1ResGm)
{
    // mm1
    this->queryGm = queryGm;
    this->qRopeGm = qRopeGm;
    this->keyGm = keyGm;
    this->kRopeGm = kRopeGm;
    this->mm1ResGm = mm1ResGm;
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::InitMm2GlobalTensor(
    GlobalTensor<KV_T> vec1ResGm, GlobalTensor<KV_T> valueGm,
    GlobalTensor<MM2_OUT_T> mm2ResGm, GlobalTensor<OUT_T> attentionOutGm)
{
    // mm2
    this->vec1ResGm = vec1ResGm;
    this->valueGm = valueGm;
    this->mm2ResGm = mm2ResGm;
    this->attentionOutGm = attentionOutGm;
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::InitPageAttentionInfo(GlobalTensor<int32_t> blockTableGm,
                                                                  uint32_t blockSize, uint32_t maxBlockNumPerBatch)
{
    this->blockTableGm = blockTableGm;
    this->kvCacheBlockSize = blockSize;
    this->maxBlockNumPerBatch = maxBlockNumPerBatch;
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::InitBuffers(TPipe *pipe)
{
    pipe->InitBuffer(queryBufL1, L1_Q_SIZE);
    qL1Tensor = queryBufL1.Get<KV_T>();

    pipe->InitBuffer(kvBufL1, L1_KV_SIZE * 2);
    kvL1Tensor = kvBufL1.Get<KV_T>();

    pipe->InitBuffer(pBufL1, L1_P_SIZE);
    pL1Tensor = pBufL1.Get<KV_T>();

    pipe->InitBuffer(tmpBufL0A, L0A_PP_SIZE * 2); // 64K
    aL0TensorPingPong = tmpBufL0A.Get<KV_T>();
    // L0B
    pipe->InitBuffer(tmpBufL0B, L0B_PP_SIZE * 2); // 64K
    bL0TensorPingPong = tmpBufL0B.Get<KV_T>();
    // L0C
    pipe->InitBuffer(tmpBufL0C, L0C_PP_SIZE * 2); // 128K
    cL0TensorPingPong = tmpBufL0C.Get<MMAD_OUT_T>();
    // BIAS
    pipe->InitBuffer(biasBufL1, BT_PP_SIZE * 2);
    biasL1Tensor = biasBufL1.Get<int32_t>();
    // BT 最大4k
    pipe->InitBuffer(tmpBufBias, BT_PP_SIZE * 2);
    biasBTTensorPingPong = tmpBufBias.Get<int32_t>();
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::UpdateKey(GlobalTensor<KV_T> keyGm)
{
    this->keyGm = keyGm;
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::UpdateValue(GlobalTensor<KV_T> valueGm)
{
    this->valueGm = valueGm;
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::AllocEventID()
{
    SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT0);
    SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0);
    SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT1);
    SetFlag<HardEvent::MTE1_MTE2>(P_EVENT0);

    SetFlag<HardEvent::M_MTE1>(L0A_EVENT0);
    SetFlag<HardEvent::M_MTE1>(L0A_EVENT1);
    // SetFlag<HardEvent::M_MTE1>(L0B_EVENT0);
    // SetFlag<HardEvent::M_MTE1>(L0B_EVENT1);

    SetFlag<HardEvent::FIX_M>(L0C_EVENT0);
    SetFlag<HardEvent::FIX_M>(L0C_EVENT1);

    SetFlag<HardEvent::MTE1_MTE2>(BIAS_EVENT0);

    SetFlag<HardEvent::M_MTE1>(BT_EVENT0);
    SetFlag<HardEvent::M_MTE1>(BT_EVENT1);

}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::FreeEventID()
{
    WaitFlag<HardEvent::MTE1_MTE2>(Q_EVENT0);
    WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0);
    WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT1);
    WaitFlag<HardEvent::MTE1_MTE2>(P_EVENT0);

    WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0);
    WaitFlag<HardEvent::M_MTE1>(L0A_EVENT1);
    // WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0);
    // WaitFlag<HardEvent::M_MTE1>(L0B_EVENT1);

    WaitFlag<HardEvent::FIX_M>(L0C_EVENT0);
    WaitFlag<HardEvent::FIX_M>(L0C_EVENT1);

    WaitFlag<HardEvent::MTE1_MTE2>(BIAS_EVENT0);

    WaitFlag<HardEvent::M_MTE1>(BT_EVENT0);
    WaitFlag<HardEvent::M_MTE1>(BT_EVENT1);
}

template <typename IFAT>
template <typename DT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::CopyGmToL1(LocalTensor<DT>& l1Tensor, GlobalTensor<DT> &gmSrcTensor,
                                                     uint32_t srcN, uint32_t srcD, uint32_t srcDstride, uint32_t dstNAlign)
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
    nd2nzPara.dstNzC0Stride = (srcN + dstNAlign - 1) / dstNAlign * dstNAlign; // 对齐到16 单位block
    nd2nzPara.dstNzNStride = 1;
    nd2nzPara.srcNdMatrixStride = 0;
    nd2nzPara.dstNzMatrixStride = 0;
    DataCopy(l1Tensor, gmSrcTensor, nd2nzPara);
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::CopyInMm1AToL1(LocalTensor<KV_T> &l1Tensor, const ExtraInfoMla &info)
{
    auto srcGm = queryGm[info.tensorAOffset];
    CopyGmToL1(l1Tensor, srcGm, info.gSize * info.s1Size, headDim, headDim);
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::CopyInMm1ARopeToL1(LocalTensor<ROPE_T> &l1Tensor,
                                                                 const ExtraInfoMla &info)
{
    auto srcGm = qRopeGm[info.tensorARopeOffset];
    CopyGmToL1(l1Tensor, srcGm, info.gSize * info.s1Size, headDimRope, headDimRope);
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::CopyInMm1BToL1(LocalTensor<KV_T>& bL1Tensor,
                                                                                const ExtraInfoMla &info, uint32_t subNid, uint32_t subNSize, uint32_t nSplitSize)
{
    uint64_t dStride = headDim;
    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
        dStride = headDim * kvHeadNum;
    }

    auto srcGm = keyGm[info.tensorBOffset + subNid * nSplitSize * dStride];
    CopyGmToL1(bL1Tensor, srcGm, subNSize, headDim, dStride);
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::CopyInMm1BRopeToL1(LocalTensor<ROPE_T>& bL1Tensor,
                                                                                    const ExtraInfoMla &info, uint32_t subNid, uint32_t subNSize, uint32_t nSplitSize)
{
    uint64_t dStride = headDimRope;
    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
        dStride = headDimRope * kvHeadNum;
    }
    auto srcGm = kRopeGm[info.tensorBRopeOffset + nSplitSize * subNid * dStride];
    CopyGmToL1(bL1Tensor, srcGm, subNSize, headDimRope, dStride);
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::CopyInMm1BToL1ForPA(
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
        if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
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
__aicore__ inline void IfaMatmulFullQuant<IFAT>::CopyInMm1BRopeToL1ForPA(
    LocalTensor<ROPE_T>& bL1Tensor, const uint64_t kRopeGmBaseOffset, uint32_t copyTotalRowCntAlign,
    uint32_t copyStartRowCnt, uint32_t nActCopyRowCount)
{
    if constexpr (KV_LAYOUT_T == LAYOUT::NZ) {
        uint32_t blockElementCnt = 32 / sizeof(ROPE_T);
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
        if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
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
template <typename DT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::LoadDataMm1A(LocalTensor<DT>& aL0Tensor,
    const LocalTensor<DT>& aL1Tensor, uint32_t kIdx, uint32_t kSplitSize, uint32_t mSize,  uint32_t subMSize, uint32_t subkSize)
{
    uint32_t mLoops = subMSize / 16;
    LocalTensor<DT> srcTensor = aL1Tensor[mSize * kSplitSize * kIdx];

    for (uint32_t i = 0; i < mLoops; i++) {
        LoadData2DParams loadData2DParams;
        loadData2DParams.startIndex = 0;

        if constexpr (KVINT4) {
            loadData2DParams.repeatTimes = subkSize / 64;
        } else {
            loadData2DParams.repeatTimes = subkSize / (32 / sizeof(DT));
        }
        loadData2DParams.srcStride = mSize / 16;
        loadData2DParams.dstGap = 0;
        loadData2DParams.ifTranspose = false;

        LocalTensor<DT> tmpSrcTensor;
        if constexpr (KVINT4) {
            tmpSrcTensor = srcTensor[i * 16 * 64];
        } else {
            tmpSrcTensor = srcTensor[i * 16 * (32 / sizeof(DT))];
        }
        LoadData(aL0Tensor[i * 16 * subkSize], tmpSrcTensor, loadData2DParams);
    }
}

template <typename IFAT>
template <typename DT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::LoadDataMm1B(LocalTensor<DT> &l0Tensor,
    LocalTensor<DT> &l1Tensor, uint32_t idx, uint32_t kSplitSize, uint32_t kSize, uint32_t nSize)
{
    // N 方向全载
    LocalTensor<DT> srcTensor = l1Tensor[nSize * kSplitSize * idx];

    LoadData2DParams loadData2DParams;
    loadData2DParams.startIndex = 0;
    if constexpr (KVINT4) {
        loadData2DParams.repeatTimes = (nSize + 15) / 16 * kSize / 64;
    } else {
        loadData2DParams.repeatTimes = (nSize + 15) / 16 * kSize / (32 / sizeof(DT));
    }

    loadData2DParams.srcStride = 1;
    loadData2DParams.dstGap = 0;
    loadData2DParams.ifTranspose = false;
    LoadData(l0Tensor, srcTensor, loadData2DParams);
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::CopyInMm2AToL1(LocalTensor<KV_T> &aL1Tensor,
                                                                                const ExtraInfoMla &info)
{
    // 全量拷贝
    auto srcGm = vec1ResGm[(info.loop % PRE_LOAD_NUM_MLA) * mmResUbSize];
    CopyGmToL1(aL1Tensor, srcGm, info.gSize * info.s1Size, info.actualSingleProcessSInnerSize,
               info.actualSingleProcessSInnerSizeAlign);
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::CopyInMm2BToL1(LocalTensor<KV_T> &bL1Tensor, const ExtraInfoMla &info,
    uint32_t subKid, uint32_t kSplitSize, uint32_t subNid, uint32_t nSplitSize, uint32_t subKSize, uint32_t subNSize)
{
    uint64_t dStride = headDim;
    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
        dStride = headDim * kvHeadNum;
    }
    // 拷贝 128 * 256
    auto srcGm = keyGm[info.tensorBOffset + subKid * kSplitSize * dStride + subNid * nSplitSize];
    CopyGmToL1(bL1Tensor, srcGm, subKSize, subNSize, dStride, 32U);
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::CopyInMm2BToL1ForPA(LocalTensor<KV_T>& bL1Tensor,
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
        if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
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
__aicore__ inline void IfaMatmulFullQuant<IFAT>::LoadDataMm2A(LocalTensor<KV_T> &aL0Tensor, const LocalTensor<KV_T> &aL1Tensor,
                                                           uint32_t mSize, uint32_t subMSize, uint32_t subKidx,
                                                           uint32_t subKSize, uint32_t kSplitSize)
{
    // 加载 64 * 128
    uint32_t mLoops = subMSize / 16;


    LocalTensor<KV_T> aL1SrcTensor = aL1Tensor[mSize * kSplitSize * subKidx];

    for (uint32_t i = 0; i < mLoops; i++) {
        LoadData2DParams loadData2DParams;
        loadData2DParams.startIndex = 0;

        if constexpr (KVINT4) {
            loadData2DParams.repeatTimes = subKSize / 64;
        } else {
            loadData2DParams.repeatTimes = subKSize / (32 / sizeof(KV_T));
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
        LoadData(aL0Tensor[i * 16 * subKSize], tmpSrcTensor, loadData2DParams);
    }
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::LoadDataMm2B(LocalTensor<KV_T> &bL0Tensor, LocalTensor<KV_T> &bL1Tensor,
                                                           uint32_t idx, uint32_t nSize, uint32_t subkSize,
                                                           uint32_t kSplitSize, uint32_t kSize)
{
 
    // L1 128 * 256; L0 64 * 128
    uint32_t kloops = subkSize / 32;

    LocalTensor<KV_T> srcTensor = bL1Tensor[idx * kSplitSize * 32 / sizeof(KV_T)];
    for (uint32_t i = 0; i < kloops; i++) {
        LoadData2dTransposeParams loadData2DParams;
        loadData2DParams.startIndex = 0;
        if constexpr (KVINT4) {
            loadData2DParams.repeatTimes = nSize / 64;
        } else {
            loadData2DParams.repeatTimes = nSize / (32 / sizeof(KV_T));
        }

        loadData2DParams.srcStride = kSize / 32;
        loadData2DParams.dstGap = 1;
        loadData2DParams.dstFracGap = 0;
  
        LocalTensor<KV_T> tmpSrcTensor;
        if constexpr (KVINT4) {
            tmpSrcTensor = srcTensor[i * 16 * 64]; // TODO
        } else {
            tmpSrcTensor = srcTensor[i * 32 * (32 / sizeof(KV_T))];
        }

        LoadDataWithTranspose(bL0Tensor[i * 32 * nSize], tmpSrcTensor, loadData2DParams);
    }
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::AddValToL0c(
    const ExtraInfoMla &info, LocalTensor<T> &cL0TensorFp32, uint32_t mSize, uint32_t nSize)
{
    // A*B=float(- 2^21 - 2^23) = -2^21 * (1 + 4)
    float aVal = -2097152.0; // -2^21
    float bVal = 5.0; // 5
    InitConstValueParams<float> paramsA(1, 32, 0, aVal); // n*k*4/512B=128*32*4/512
    InitConstValueParams<float> paramsB(1, 32, 0, bVal); // n*k*4/512B=128*32*4/512

    WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
    LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[(aL0BufIter % 2) * (L0A_PP_SIZE / sizeof(KV_T))];
    LocalTensor<float> aL0TensorFp32 = aL0Tensor.template ReinterpretCast<float>();
    InitConstValue(aL0TensorFp32, paramsA);

    // WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
    LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[(bL0BufIter % 2) * (L0B_PP_SIZE / sizeof(KV_T))];
    LocalTensor<float> bL0TensorFp32 = bL0Tensor.template ReinterpretCast<float>();
    InitConstValue(bL0TensorFp32, paramsB);

    SetFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);
    WaitFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);
    // SetFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);
    // WaitFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);

    {
        MmadParams mmadParams;
        mmadParams.m = mSize;
        mmadParams.n = nSize;
        mmadParams.k = 1;
        mmadParams.cmatrixInitVal = false;
        mmadParams.cmatrixSource = false;
        Mmad(cL0TensorFp32, aL0TensorFp32, bL0TensorFp32, mmadParams);
    }

    SetFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
    aL0BufIter++;

    // SetFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
    bL0BufIter++;
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::ComputeMm1(const ExtraInfoMla &info)
{
    uint32_t mSizeAct = info.gSize * info.s1Size;
    
    if (info.isChangeBatch) {
        // InitKeyGm(info.bIdx);
    }

    uint32_t mSize = Align(mSizeAct, 16U);
    LocalTensor<KV_T> qTensor = qL1Tensor;
    LocalTensor<KV_T> tmpQRopeTensor = qTensor[mSize * BlockAlign<KV_T>(headDim)];
    LocalTensor<ROPE_T> qRopeTensor = tmpQRopeTensor.template ReinterpretCast<ROPE_T>();

    if (info.isFirstSInnerLoop) {
        WaitFlag<HardEvent::MTE1_MTE2>(Q_EVENT0);
        CopyInMm1AToL1(qTensor, info);
        CopyInMm1ARopeToL1(qRopeTensor, info);
        SetFlag<HardEvent::MTE2_MTE1>(Q_EVENT0);
        WaitFlag<HardEvent::MTE2_MTE1>(Q_EVENT0);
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

        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + (kvL1BufIter % 2));
        LocalTensor<KV_T> kTensor = kvL1Tensor[(kvL1BufIter % 2) * (L1_KV_SIZE / sizeof(KV_T))];
        LocalTensor<KV_T> tmpkRopeTensor = kTensor[subNSize * BlockAlign<KV_T>(headDim)];
        LocalTensor<ROPE_T> kRopeTensor = tmpkRopeTensor.template ReinterpretCast<ROPE_T>();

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
                    uint32_t ropeBlockElementCnt = 32 / sizeof(ROPE_T);

                    keyOffset += (uint64_t)(info.n2Idx * headDim * kvCacheBlockSize) + reaminRowCnt * blockElementCnt;
                    kRopeOffset += (uint64_t)(info.n2Idx * headDimRope * kvCacheBlockSize) + reaminRowCnt * ropeBlockElementCnt;
                } else {
                    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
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
            CopyInMm1BToL1(kTensor, info, n, subNSizeAct, nSplitSize); // 拷贝 128 * 512
            CopyInMm1BRopeToL1(kRopeTensor, info, n, subNSizeAct, nSplitSize); // 拷贝 128 * 64
        }

        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + (kvL1BufIter % 2));
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + (kvL1BufIter % 2));

        const uint32_t mSplitSizeL0 = 128U;
        uint32_t mLoops = (mSizeAct + mSplitSizeL0 - 1) / mSplitSizeL0;
        uint32_t mTail = mSizeAct - (mLoops - 1) * mSplitSizeL0;
        
        uint32_t subMSize = mSplitSizeL0;
        uint32_t subMSizeAct = mSplitSizeL0;

        for (uint32_t m = 0; m < mLoops; m++) {
            if (m == mLoops - 1) {
                subMSizeAct = mTail;
                subMSize = Align(subMSizeAct, 16U);
            }

#if defined(MM1_RES_ADD) && defined(MM1_DATO)
            // nope 计算
            uint32_t kSplitSize = 256;
            uint32_t kSize = BlockAlign<KV_T>(headDim);
            uint32_t kLoops = (kSize + kSplitSize - 1) / kSplitSize;
            uint32_t subKSize = kSplitSize;

            WaitFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
            LocalTensor<MMAD_OUT_T> cL0Tensor = cL0TensorPingPong[(cL0BufIter % 2) * (L0C_PP_SIZE / sizeof(MMAD_OUT_T))];
            LocalTensor<T> cFp32L0Tensor = cL0Tensor.template ReinterpretCast<T>();

            int32_t biasValue = 1260388352; // 2^21 + 150 * 2^23
            InitConstValueParams<int32_t> params(1, 16, 0, biasValue); // nSplitSize * 4 / 32B = 16
            WaitFlag<HardEvent::MTE1_MTE2>(BIAS_EVENT0 + biasL1BufIter % 2);
            LocalTensor<int32_t> biasTensor = biasL1Tensor[(biasL1BufIter % 2) * (BT_PP_SIZE / 4)];
            InitConstValue(biasTensor, params);
            SetFlag<HardEvent::MTE2_MTE1>(BIAS_EVENT0 + biasL1BufIter % 2);
            WaitFlag<HardEvent::MTE2_MTE1>(BIAS_EVENT0 + biasL1BufIter % 2);
            LocalTensor<int32_t> btC2Tensor = biasBTTensorPingPong[(btBufIter % 2) * (BT_PP_SIZE / 4)];
            DataCopy(btC2Tensor, biasTensor, nSplitSize);
            SetFlag<HardEvent::MTE1_MTE2>(BIAS_EVENT0 + biasL1BufIter % 2);

            for (uint32_t k = 0; k < kLoops; k++) {
                if (k + 1 == kLoops) {
                    subKSize = kSize - (kLoops - 1) * kSplitSize;
                }

                WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
                LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[(aL0BufIter % 2) * (L0A_PP_SIZE / sizeof(KV_T))];

                LoadDataMm1A(aL0Tensor, qTensor[(m * mSplitSizeL0 * 32) / sizeof(KV_T)], k, kSplitSize, mSize, subMSize, subKSize);


                // WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
                LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[(bL0BufIter % 2) * (L0B_PP_SIZE / sizeof(KV_T))];

                LoadDataMm1B(bL0Tensor, kTensor, k, kSplitSize, subKSize, subNSize);

                SetFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);
                WaitFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);

                // SetFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);
                // WaitFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);

                MmadParams mmadParams;
                mmadParams.m = subMSize;
                mmadParams.n = subNSize;
                mmadParams.k = subKSize;
                mmadParams.cmatrixInitVal = false;
                mmadParams.cmatrixSource = (k == 0);

                if (k == 0) {
                    Mmad(cL0Tensor, aL0Tensor, bL0Tensor, btC2Tensor, mmadParams);
                } else {
                    Mmad(cL0Tensor, aL0Tensor, bL0Tensor, mmadParams);
                }
                PipeBarrier<PIPE_M>();

                SetFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
                aL0BufIter++;

                // SetFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
                bL0BufIter++;
            }

            // [mSize, 1] * [1, subNSize] fp32, A = -2^21, B = 5
            AddValToL0c(info, cFp32L0Tensor, mSize, subNSize);
            PipeBarrier<PIPE_M>();

            // ROPE 计算
            {
                WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
                LocalTensor<KV_T> tmpaL0Tensor = aL0TensorPingPong[(aL0BufIter % 2) * (L0A_PP_SIZE / sizeof(KV_T))];
                LocalTensor<ROPE_T> aL0Tensor = tmpaL0Tensor.template ReinterpretCast<ROPE_T>();
                LoadDataMm1A(aL0Tensor, qRopeTensor[(m * mSplitSizeL0 * 32) / sizeof(ROPE_T)], 0, 0, mSize, subMSize, headDimRope);


                // WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
                LocalTensor<KV_T> tmpbL0Tensor = bL0TensorPingPong[(bL0BufIter % 2) * (L0B_PP_SIZE / sizeof(KV_T))];
                LocalTensor<ROPE_T> bL0Tensor = tmpbL0Tensor.template ReinterpretCast<ROPE_T>();
                LoadDataMm1B(bL0Tensor, kRopeTensor, 0, 0, headDimRope, subNSize);
                // SetFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);
                // WaitFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);
                SetFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);
                WaitFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);

                MmadParams mmadParams;
                mmadParams.m = subMSize;
                mmadParams.n = subNSize;
                mmadParams.k = headDimRope; // 64
                mmadParams.cmatrixInitVal = false; // true
                mmadParams.cmatrixSource = false; // Co1

                Mmad(cFp32L0Tensor, aL0Tensor, bL0Tensor, mmadParams);
                PipeBarrier<PIPE_M>();

                SetFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
                aL0BufIter++;

                // SetFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
                bL0BufIter++;
            }

            SetFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);
            WaitFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);

            FixpipeParamsV220 fixParams;
            fixParams.nSize = subNSize;
            fixParams.mSize = subMSizeAct;
            fixParams.srcStride = subMSize;
            fixParams.dstStride = info.actualSingleProcessSInnerSizeAlign; // mm1ResGm两行之间的间隔
            fixParams.ndNum = 1;

            size_t baseOffset = (info.loop % (PRE_LOAD_NUM_MLA)) * mmResUbSize;

            Fixpipe(mm1ResGm[baseOffset + m * mSplitSizeL0 * info.actualSingleProcessSInnerSizeAlign + n * nSplitSize], cL0Tensor,
                    fixParams);

            SetFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
            cL0BufIter++;
#else
            // ROPE 计算
            {
                WaitFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
                LocalTensor<MMAD_OUT_T> tmpcL0Tensor = cL0TensorPingPong[(cL0BufIter % 2) * (L0C_PP_SIZE / sizeof(MMAD_OUT_T))];
                LocalTensor<T> cL0Tensor = tmpcL0Tensor.template ReinterpretCast<T>();

                WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
                LocalTensor<KV_T> tmpaL0Tensor = aL0TensorPingPong[(aL0BufIter % 2) * (L0A_PP_SIZE / sizeof(KV_T))];
                LocalTensor<ROPE_T> aL0Tensor = tmpaL0Tensor.template ReinterpretCast<ROPE_T>();
                LoadDataMm1A(aL0Tensor, qRopeTensor[(m * mSplitSizeL0 * 32) / sizeof(ROPE_T)], 0, 0, mSize, subMSize, headDimRope);

                // WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
                LocalTensor<KV_T> tmpbL0Tensor = bL0TensorPingPong[(bL0BufIter % 2) * (L0B_PP_SIZE / sizeof(KV_T))];
                LocalTensor<ROPE_T> bL0Tensor = tmpbL0Tensor.template ReinterpretCast<ROPE_T>();
                LoadDataMm1B(bL0Tensor, kRopeTensor, 0, 0, headDimRope, subNSize);
                // SetFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);
                // WaitFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);

                SetFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);
                WaitFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);

                MmadParams mmadParams;
                mmadParams.m = subMSize;
                mmadParams.n = subNSize;
                mmadParams.k = headDimRope; // 64
                mmadParams.cmatrixInitVal = true;
                mmadParams.cmatrixSource = false;

                Mmad(cL0Tensor, aL0Tensor, bL0Tensor, mmadParams);
                PipeBarrier<PIPE_M>();

                SetFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
                aL0BufIter++;

                // SetFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
                bL0BufIter++;

                SetFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);
                WaitFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);

                FixpipeParamsV220 fixParams;
                fixParams.nSize = subNSize;
                fixParams.mSize = subMSizeAct;
                fixParams.srcStride = subMSize;
                fixParams.dstStride = info.actualSingleProcessSInnerSizeAlign; // mm1ResGm两行之间的间隔
                fixParams.ndNum = 1;

                // Rope 保存在下半块内存
                size_t offset = mSizeAct * info.actualSingleProcessSInnerSizeAlign;
                auto tmpDstGm = mm1ResGm[(info.loop % (PRE_LOAD_NUM_MLA)) * mmResUbSize + offset];
                auto ropeGmPtr = tmpDstGm.GetPhyAddr();
                GlobalTensor<T> dstGm;
                dstGm.SetGlobalBuffer((__gm__ T *)ropeGmPtr);
                Fixpipe(dstGm[m * mSplitSizeL0 * info.actualSingleProcessSInnerSizeAlign + n * nSplitSize], cL0Tensor, fixParams);

                SetFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
                cL0BufIter++;
            }

            // nope 计算
            {
                uint32_t kSplitSize = 256;
                uint32_t kSize = BlockAlign<KV_T>(headDim);
                uint32_t kLoops = (kSize + kSplitSize - 1) / kSplitSize;
                uint32_t subKSize = kSplitSize;

                WaitFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
                LocalTensor<MMAD_OUT_T> cL0Tensor = cL0TensorPingPong[(cL0BufIter % 2) * (L0C_PP_SIZE / sizeof(MMAD_OUT_T))];
                for (uint32_t k = 0; k < kLoops; k++) {
                    if (k + 1 == kLoops) {
                        subKSize = kSize - (kLoops - 1) * kSplitSize;
                    }

                    WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
                    LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[(aL0BufIter % 2) * (L0A_PP_SIZE / sizeof(KV_T))];

                    LoadDataMm1A(aL0Tensor, qTensor[(m * mSplitSizeL0 * 32) / sizeof(KV_T)], k, kSplitSize, mSize, subMSize, subKSize);

                    // WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
                    LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[(bL0BufIter % 2) * (L0B_PP_SIZE / sizeof(KV_T))];

                    LoadDataMm1B(bL0Tensor, kTensor, k, kSplitSize, subKSize, subNSize);

                    // SetFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);
                    // WaitFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);

                    SetFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);
                    WaitFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);

                    MmadParams mmadParams;
                    mmadParams.m = subMSize;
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

                SetFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);
                WaitFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);

                FixpipeParamsV220 fixParams;
                fixParams.nSize = subNSize;
                fixParams.mSize = subMSizeAct;
                fixParams.srcStride = subMSize;
                fixParams.dstStride = info.actualSingleProcessSInnerSizeAlign; // mm1ResGm两行之间的间隔
                fixParams.ndNum = 1;

                size_t baseOffset = (info.loop % (PRE_LOAD_NUM_MLA)) * mmResUbSize;

                Fixpipe(mm1ResGm[baseOffset + m * mSplitSizeL0 * info.actualSingleProcessSInnerSizeAlign + n * nSplitSize], cL0Tensor,
                        fixParams);

                SetFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
                cL0BufIter++;
            }
#endif
        }

        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + (kvL1BufIter % 2));
        kvL1BufIter++;
    }

    if (info.s2Idx == info.curSInnerLoopTimes - 1) {
        SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT0);
    }
}

template <typename IFAT>
__aicore__ inline void IfaMatmulFullQuant<IFAT>::ComputeMm2(const ExtraInfoMla &info)
{
    uint32_t mSizeAct = info.gSize * info.s1Size;
    if (info.isChangeBatch) {
        // InitValueGm(info.bIdx);
    }

    uint32_t mSize = Align(mSizeAct, 16U);
    uint32_t nSize = BlockAlign<KV_T>(headDim);

    LocalTensor<KV_T> pTensor = pL1Tensor;

    WaitFlag<HardEvent::MTE1_MTE2>(P_EVENT0);
    CopyInMm2AToL1(pTensor, info);
    SetFlag<HardEvent::MTE2_MTE1>(P_EVENT0);
    WaitFlag<HardEvent::MTE2_MTE1>(P_EVENT0);

    uint32_t nSplitSize = 128;
    uint32_t nLoops = (nSize + nSplitSize - 1) / nSplitSize;
    uint32_t nTail = nSize - (nLoops - 1) * nSplitSize;
    uint32_t subNSize = nSplitSize;

    for (uint32_t n = 0; n < nLoops; n++) {
        if (n == nLoops - 1) {
            subNSize = nTail;
        }

        // copyB：512 * 128
        WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + (kvL1BufIter % 2));
        LocalTensor vTensor = kvL1Tensor[(kvL1BufIter % 2) * (L1_KV_SIZE / sizeof(KV_T))];

        uint32_t kSizeAct = info.actualSingleProcessSInnerSize;
        uint32_t kSize = Align(kSizeAct, 32U);

        if constexpr (PAGE_ATTENTION) {
            uint64_t blockTableBaseOffset = info.bIdx * maxBlockNumPerBatch;
            uint32_t curSeqIdx = info.s2BatchOffset;
            uint32_t copyFinishRowCnt = 0;
            while (copyFinishRowCnt < kSizeAct) {
                uint64_t blockIdOffset = curSeqIdx / kvCacheBlockSize; // 获取blcok table上的索引
                uint64_t reaminRowCnt = curSeqIdx % kvCacheBlockSize;  // 获取在单个块上超出的行数
                uint64_t idInBlockTable =
                    blockTableGm.GetValue(blockTableBaseOffset + blockIdOffset); // 从block table上的获取编号
                // 计算可以拷贝行数
                uint32_t copyRowCnt = kvCacheBlockSize - reaminRowCnt;
                if (copyFinishRowCnt + copyRowCnt > kSizeAct) {
                    copyRowCnt = kSizeAct - copyFinishRowCnt;
                }
                uint64_t valueOffset = idInBlockTable * kvCacheBlockSize * headDim * kvHeadNum;
                if constexpr (KV_LAYOUT_T == LAYOUT::NZ) {
                    uint32_t blockElementCnt = 32 / sizeof(KV_T);
                    valueOffset += (uint64_t)(info.n2Idx * headDim * kvCacheBlockSize) + reaminRowCnt * blockElementCnt;
                } else {
                    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
                        valueOffset += (uint64_t)(info.n2Idx * headDim) + reaminRowCnt * headDim * kvHeadNum;
                    } else {
                        valueOffset += (uint64_t)(info.n2Idx * headDim * kvCacheBlockSize) + reaminRowCnt * headDim;
                    }
                }
                CopyInMm2BToL1ForPA(vTensor, valueOffset, kSize, copyFinishRowCnt, copyRowCnt, n * nSplitSize, subNSize);

                // 更新循环变量
                copyFinishRowCnt += copyRowCnt;
                curSeqIdx += copyRowCnt;
            }
        } else {
            CopyInMm2BToL1(vTensor, info, 0, 0, n, nSplitSize, kSizeAct, subNSize); // 128 * 512
        }

        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + (kvL1BufIter % 2));
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + (kvL1BufIter % 2));

        const uint32_t mSplitSizeL0 = 128;
        uint32_t mLoops = (mSizeAct + mSplitSizeL0 - 1) / mSplitSizeL0;
        uint32_t mTail = mSizeAct - (mLoops - 1) * mSplitSizeL0;
        uint32_t subMSize = mSplitSizeL0;
        uint32_t subMSizeAct = mSplitSizeL0;

        for (uint32_t m = 0; m < mLoops; m++) {
            if (m == mLoops - 1) {
                subMSizeAct = mTail;
                subMSize = Align(subMSizeAct, 16U);
            }

            // 切K
            uint32_t kSplitSize = 256;
            uint32_t kloops = (info.actualSingleProcessSInnerSize + kSplitSize - 1) / kSplitSize;
            uint32_t kTail = info.actualSingleProcessSInnerSize - (kloops - 1) * kSplitSize;
            uint32_t subKSize = kSplitSize;
            uint32_t subKSizeAct = kSplitSize;

            // wait_flag l0c
            WaitFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
            LocalTensor<MMAD_OUT_T> cL0Tensor = cL0TensorPingPong[(cL0BufIter % 2) * (L0C_PP_SIZE / sizeof(MMAD_OUT_T))];

            for (uint32_t k = 0; k < kloops; k++) {
                if (k == kloops - 1) {
                    subKSizeAct = kTail;
                    subKSize = Align(kTail, 32U);
                }

                WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
                LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[(aL0BufIter % 2) * (L0A_PP_SIZE / sizeof(KV_T))];

                LoadDataMm2A(aL0Tensor, pTensor[m * mSplitSizeL0 * 32 / sizeof(KV_T)], mSize, subMSize, k, subKSize, kSplitSize); // 64 * 128

                // WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
                LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[(bL0BufIter % 2) * (L0B_PP_SIZE / sizeof(KV_T))];

                LoadDataMm2B(bL0Tensor, vTensor, k, subNSize, subKSize, kSplitSize, kSize);

                // SetFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);
                // WaitFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);

                SetFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);
                WaitFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);

                MmadParams mmadParams;
                mmadParams.m = subMSize;
                mmadParams.n = subNSize;
                mmadParams.k = subKSizeAct;
                mmadParams.cmatrixInitVal = (k == 0);
                mmadParams.cmatrixSource = false;

                Mmad(cL0Tensor, aL0Tensor, bL0Tensor, mmadParams);

                // SetFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
                bL0BufIter++;

                PipeBarrier<PIPE_M>();

                SetFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
                aL0BufIter++;
            }

            SetFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);
            WaitFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);

            FixpipeParamsV220 fixParams;
            fixParams.nSize = subNSize; // 实现切片大小
            fixParams.mSize = subMSizeAct; // msdIterNum * gSize; // 有效数据不足16行，只需要输出部分行即可
            fixParams.srcStride = subMSize;   // ((fixParams.mSize + 15) / 16) * 16
            fixParams.dstStride = headDim; // headdimAlign mm2ResGm两行之间的间隔
            fixParams.ndNum = 1;
#ifdef QUANT_MM2_FP16
            fixParams.quantPre = QuantMode_t::DEQF16;
            fixParams.deqScalar = 0x3A800000; //117 << (10 + 13)=0x3A800000 float 1/1024  0x3F800000=1.0
#endif

            size_t baseOffset =(info.loop % (PRE_LOAD_NUM_MLA)) * bmm2ResUbSize;
            Fixpipe(mm2ResGm[ baseOffset + m * mSplitSizeL0 * headDim + nSplitSize * n], cL0Tensor, fixParams);

            SetFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
            cL0BufIter++;
        }
        
        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + (kvL1BufIter % 2));
        kvL1BufIter++;
    }
    SetFlag<HardEvent::MTE1_MTE2>(P_EVENT0);
}

#endif