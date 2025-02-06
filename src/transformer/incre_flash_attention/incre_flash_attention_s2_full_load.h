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
 * \file incre_flash_attention_s2_full_load.h
 * \brief
 */
#ifndef INCRE_FLASH_ATTENTION_S2_FULL_LOAD
#define INCRE_FLASH_ATTENTION_S2_FULL_LOAD

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "ifa_public_define.h"

using namespace matmul;
using AscendC::CacheMode;
using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;

constexpr uint32_t DEAL_BN2_NUM = 2; // PRE_LOAD_NUM必须为K的倍数，否则需要处理尾块
constexpr uint32_t N_BUFFER = 4;

struct BufferInfo {
    uint32_t bIdx = 0;
    uint32_t n2Idx = 0;
    uint64_t queryOffset = 0;
    uint64_t attenOutOffset = 0;
    uint32_t actDealBN2Num = 0;
    uint32_t s2BatchOffset = 0;
    BufferInfo() {
        bIdx = 0;
        n2Idx = 0;
        queryOffset = 0;
        attenOutOffset = 0;
        actDealBN2Num = 0;
        s2BatchOffset = 0;
    }
};

enum class ANTIQ_PARAMS_PROC_MODE {
    VecMulMat = 0,
    VecMulBlkMat
};

template <typename IFAT> class IncreFlashAttentionAttenS2FullLoad {
public:
    __aicore__ inline IncreFlashAttentionAttenS2FullLoad(){};
    __aicore__ inline void Init(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
                                __gm__ uint8_t *pseShift, __gm__ uint8_t *attenMask, __gm__ uint8_t *actualSeqLengths,
                                __gm__ uint8_t *blockTable, __gm__ uint8_t *kvPaddingSize, __gm__ uint8_t *attentionOut,
                                __gm__ uint8_t *softmaxLse, __gm__ uint8_t *workspace,
                                const IncreFlashAttentionTilingData *__restrict tiling, __gm__ uint8_t *gmTiling,
                                TPipe *tPipe, bool isPrefix = false);
    __aicore__ inline void InitQuant(__gm__ uint8_t *deqScale1, __gm__ uint8_t *quantScale1, __gm__ uint8_t *deqScale2,
                                     __gm__ uint8_t *quantScale2, __gm__ uint8_t *quantOffset2,
                                     __gm__ uint8_t *antiquantScale, __gm__ uint8_t *antiquantOffset,
                                     __gm__ uint8_t *keyAntiquantScale, __gm__ uint8_t *keyAntiquantOffset,
                                     __gm__ uint8_t *valueAntiquantScale, __gm__ uint8_t *valueAntiquantOffset,
                                     __gm__ uint8_t *workspace);
    __aicore__ inline void Process();

    // 中间计算数据类型为float，高精度模式
    using T = float;

    using Q_T = typename IFAT::queryType;
    using KV_T = typename IFAT::kvType;
    using OUT_T = typename IFAT::outputType;
    using ORIGIN_T = typename IFAT::orginalType;
    static constexpr bool PAGE_ATTENTION = IFAT::pageAttention;
    static constexpr bool FLASH_DECODE = IFAT::flashDecode;
    static constexpr LAYOUT LAYOUT_T = IFAT::layout;
    static constexpr uint8_t PER_CHANNEL_MODE = 0; // 伪量化: K V per-channel
    static constexpr uint8_t PER_TOKEN_MODE = 1; // 伪量化: K V per-token
    static constexpr uint8_t PER_CHANNEL_TOKEN_MODE = 2; // 伪量化: K per-channel and V per-token
    static constexpr uint8_t ANTIQUANT_MODE = IFAT::antiquantMode;
    static constexpr bool SHARED_PREFIX = IFAT::sharedPrefix;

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

#ifdef USE_MM_API
    using AType = MatmulType<TPosition::GM, CubeFormat::ND, KV_T, false>;
    // define matmul1
    typedef MatmulType<TPosition::GM, CubeFormat::ND, KV_T, true> b1Type;
    typedef MatmulType<TPosition::GM, CubeFormat::ND, float> bias1Type;
    typedef MatmulType<TPosition::GM, CubeFormat::ND_ALIGN, MM_OUT_T> c1Type;
    MatmulImpl<AType, b1Type, c1Type, bias1Type, CFG_MDL_EXCEED_INIT> mm;

    // define matmul2
    typedef MatmulType<TPosition::GM, CubeFormat::ND, KV_T, false> b2Type;
    typedef MatmulType<TPosition::GM, CubeFormat::ND, float> bias2Type;
    typedef MatmulType<TPosition::GM, CubeFormat::ND, MM_OUT_T> c2Type;
    MatmulImpl<AType, b2Type, c2Type, bias2Type, CFG_NORM_EXCEED_INIT> bmm2;
#endif

protected:
    const IncreFlashAttentionTilingData *__restrict tilingData = nullptr;
    TPipe *pipe = nullptr;

#ifndef USE_MM_API
    TQue<QuePosition::A1, 1> inputQueL1A;
    TQue<QuePosition::B1, 1> inputQueL1B;

    // // L1_A
    // TBuf<TPosition::A1> tmpBufL1A;
    // LocalTensor<KV_T> aL1TensorPingPong[2];
    // BufferManager<TPosition::A1, 2> l1aBufferManager;
    // // L1_B
    // TBuf<TPosition::B1> tmpBufL1B;
    // LocalTensor<KV_T> bL1TensorPingPong[2];
    // BufferManager<TPosition::B1, 2> l1bBufferManager;
    // L0_A
    TBuf<TPosition::A2> tmpBufL0A;
    LocalTensor<KV_T> aL0TensorPingPong[2];
    BufferManager<TPosition::A2, 2> l0aBufferManager;
    // L0_B
    TBuf<TPosition::B2> tmpBufL0B;
    LocalTensor<KV_T> bL0TensorPingPong[2];
    BufferManager<TPosition::B2, 2> l0bBufferManager;
    // L0_C
    TBuf<TPosition::CO1> tmpBufL0C;
    LocalTensor<MM_OUT_T> cL0TensorPingPong[2];
    BufferManager<TPosition::CO1, 2> l0cBufferManager;
#endif
    /* UB Start */
    // queue
    TQue<QuePosition::VECIN, 1> inputQue1;   // 32K, inque
    TQue<QuePosition::VECIN, 1> inputQue2;   // 16K, inque
    TQue<QuePosition::VECIN, 1> inputQue3;
    TQue<QuePosition::VECOUT, 1> outputQue1; // 32K, outque
    // TQue<QuePosition::VECOUT, 1> outputQue2; // 8K, outque

    // 临时tbuf
    TBuf<> tmpBuff1; // 32K
    TBuf<> tmpBuff2; // 32K
    TBuf<> tmpBuff3; // 2K

    // TBuf<> qAmaxBuff[N_BUFFER];   // N_BUFFER * (2K + 256B)
    // TBuf<> softmaxResAmaxBuff[N_BUFFER];        // 2K + 256B
    /* UB End */


    // antiquant msd
    // LocalTensor<T> aMaxBmm1Ub[N_BUFFER];
    // LocalTensor<T> aMaxBmm2Ub[N_BUFFER];

    GlobalTensor<Q_T> queryGm;
    GlobalTensor<KV_T> keyGm;
    GlobalTensor<KV_T> valueGm;
    GlobalTensor<OUT_T> attentionOutGm;
    GlobalTensor<float> softmaxLseGm;
    GlobalTensor<int32_t> blockTableGm;

    // atten mask
    GlobalTensor<bool> attenMaskBoolGm;

    // PSE
    GlobalTensor<pseShiftType> pseShiftGm;

    // kv_left_padding
    GlobalTensor<int64_t> kvPaddingSizeGm;

    // antiquant
    GlobalTensor<ANTIQ_PARAMS_T> keyAntiqOffsetGm;
    GlobalTensor<ANTIQ_PARAMS_T> keyAntiqScaleGm;
    GlobalTensor<ANTIQ_PARAMS_T> valueAntiqOffsetGm;
    GlobalTensor<ANTIQ_PARAMS_T> valueAntiqScaleGm;
    GlobalTensor<uint64_t> actualSeqLengthsGm;
    // out quant
    GlobalTensor<float> quantScale2Gm;
    GlobalTensor<float> quantOffset2Gm;
    GlobalTensor<bfloat16_t> quantScale2Bf16Gm;
    GlobalTensor<bfloat16_t> quantOffset2Bf16Gm;
    // workspace
    GlobalTensor<KV_T> queryPreProcessResGm;
    GlobalTensor<MM_OUT_T> mm1ResGm;
    GlobalTensor<KV_T> vec1ResGm;
    GlobalTensor<MM_OUT_T> mm2ResGm;
    GlobalTensor<T> vec2ResGm;

    GlobalTensor<T> aMaxBmm1Gm; // query amax
    GlobalTensor<T> qRowSumGm; // query rowsum
    GlobalTensor<T> softmaxResAMaxBmm2Gm; // softmaxRes amx
    GlobalTensor<T> softmaxResRowSumGm; // softmaxRes rowsum
    GlobalTensor<T> softmaxSumGm;

    static constexpr uint64_t SYNC_MODE2 = 2;
    static constexpr uint64_t SYNC_V0_C1_FLAG = 6;
    static constexpr uint64_t SYNC_C1_V1_FLAG = 7;
    static constexpr uint64_t SYNC_V1_C2_FLAG = 8;
    static constexpr uint64_t SYNC_C2_V2_FLAG = 9;

    static constexpr uint32_t BLOCK_ELEMENT_NUM = BYTE_BLOCK / sizeof(T);
    static constexpr uint32_t REPEAT_ELEMENT_NUM = REPEAT_BLOCK_BYTE / sizeof(T);
    static constexpr uint32_t BASE_BLOCK_MAX_ELEMENT_NUM = BUFFER_SIZE_BYTE_32K / sizeof(T);
    static constexpr uint32_t ADDRESS_ALIGN_NUM = 512 / sizeof(KV_T);
    static constexpr uint32_t ADDRESS_ALIGN_NUM_THRESHLOD = 128 / sizeof(KV_T);
    static constexpr T antiquantExpandCoeff = KVINT4 ? 14.98 : 254;
    static constexpr T antiqCoeff1 = KVINT4 ? 7.49 : 127;
    static constexpr T antiqCoeff2 = 1 / antiqCoeff1;
    static constexpr T SOFTMAX_MIN_NUM = -2e38;
    static constexpr T BOOL_ATTEN_MASK_SCALAR_VALUE = -1000000000000.0; // 用于mask为bool类型
    static constexpr T FP16_ATTEN_MASK_SCALAR_VALUE = -10000;           // 用于mask为fp16类型
    static constexpr uint32_t KV_LOAD_TO_L1_ROW_NUM = 512 / sizeof(KV_T);

    bool antiqOffsetExistFlag = false;
    uint32_t msdIterNum = 0U;
    bool antiquantPerHeadFlag = false;
    bool antiquantParamsInPagedAttentionFlag = false;
    uint32_t antiquantPerTensorFlag = 0U;
    uint64_t sUnitSize = 0;

    // kv_left_padding
    uint32_t kvPaddingFlag = 0;
    uint64_t kvPaddingBeginOffset = 0;

    // out quant
    bool isPerChnU8Out = false;
    bool isOutQuantTypeBf16 = false;
    float quantScale2Value = 0;
    float quantOffset2Value = 0;
    bool isQuantOffset2Exist = false;

    // for workspace pingpong
    const uint32_t dbWorkspaceRatio = N_BUFFER;

    __gm__ uint8_t *keyPtr;
    __gm__ uint8_t *valuePtr;

    __gm__ uint8_t *key_;
    __gm__ uint8_t *value_;

    uint32_t tmpBlockIdx;
    uint32_t aiCoreIdx;
    __gm__ uint8_t *blocktablePtr;

    // tilingdata
    uint64_t singleProcessSInnerSize = 0U;
    uint64_t singleProcessSInnerSizeAlign = 0U;
    uint32_t dealBN2Num = DEAL_BN2_NUM;
    uint32_t dealBN2NumForWorkspaceInit = DEAL_BN2_NUM;
    uint32_t sInnerLoopTimes = 0U;
    uint64_t singleProcessSInnerSizeTail = 0U;
    uint32_t formerCoreNum = 0U;
    uint32_t usedCoreNum = 0U;

    uint32_t mmResUbSize = 0U;
    uint32_t bmm2ResUbSize = 0U;
    uint32_t batchContinuous = 0U;

    uint32_t batchSize = 0ULL;
    uint32_t qHeadNum = 0ULL;
    uint32_t kvHeadNum = 0ULL;
    uint32_t gSize = 0ULL;
    uint32_t gSizeStart = 0ULL;
    uint32_t gSizeVector = 0ULL;
    uint32_t gSizeCube = 0ULL;
    uint32_t kvSeqSize = 0ULL;
    uint32_t headDim = 0ULL;
    uint32_t headDimAlign = 0ULL;
    uint64_t kvStep;

    // 是否返回lse
    bool softmaxLseFlag;

    // attention mask
    bool attenMaskFlag = false;
    uint64_t attenMaskSize = 0ULL;
    uint32_t selectWithByteMaskTmpMinSize = 0U;
    // pse mask
    bool pseShiftFlag = false;
    uint32_t pseShiftB = 0U;
    uint32_t pseShiftS = 0U;
    uint64_t pseShiftOffset = 0U;
    uint64_t pseShiftCoreOffset = 0ULL;
    uint32_t pseMaskSizeAlign = 0U;

    uint64_t antiqSeqSize = 0ULL;

    uint32_t beforeBlockSplitBn2Nums = 0U;
    uint32_t bn2LoopTimes = 0U;

    uint32_t actualLenDims = 0U;

    BufferInfo extraInfo[N_BUFFER]{};
    uint32_t vec0LoopCombineCnt;
    uint32_t vec1LoopCombineCnt;
    uint32_t vec2LoopCombineCnt;

    // pageAttention
    uint32_t kvCacheBlockSize = 0;
    uint32_t maxBlockNumPerBatch = 0;
    uint64_t s2BatchBaseOffset = 0;

    template <typename T> __aicore__ inline T Align(T num, T rnd)
    {
        return (((rnd) == 0) ? 0 : (((num) + (rnd)-1) / (rnd) * (rnd)));
    }

    __aicore__ inline void SetDealBN2Num();
    __aicore__ inline bool ComputeKVPaddingBeginOffset(uint32_t curActualSeqLen);
    __aicore__ inline void InitCalcParamsEach();
    __aicore__ inline uint64_t GetActualSeqLen(uint32_t bIdx);
    __aicore__ inline uint64_t SeqLenFromTensorList(uint32_t bIdx);
    __aicore__ inline uint32_t CalcLoopCombineCnt(uint32_t maxElementNum, uint32_t columnCount, uint32_t maxLoopCombineCnt);
    __aicore__ inline void InitTilingData();
    __aicore__ inline void InitValueGm(uint32_t bIdx);
    __aicore__ inline void InitKeyGm(uint32_t bIdx);
    __aicore__ inline void InitWorkSpace(__gm__ uint8_t *workspace);
    __aicore__ inline void InitBuffers();

    __aicore__ inline void InitAntiquant(__gm__ uint8_t *antiquantScale, __gm__ uint8_t *antiquantOffset,
                                     __gm__ uint8_t *keyAntiquantScale, __gm__ uint8_t *keyAntiquantOffset,
                                     __gm__ uint8_t *valueAntiquantScale, __gm__ uint8_t *valueAntiquantOffse);
    __aicore__ inline void InitPostQuant(__gm__ uint8_t *deqScale1, __gm__ uint8_t *quantScale1, __gm__ uint8_t *deqScale2,
                                     __gm__ uint8_t *quantScale2, __gm__ uint8_t *quantOffset2);
    __aicore__ inline bool IsFinish(uint32_t loop);
    __aicore__ inline void CalcParams(uint32_t loop);
    __aicore__ inline void ProcessVec0(uint32_t loop);
    __aicore__ inline void ProcessVec1(uint32_t loop);
    __aicore__ inline void ProcessVec2(uint32_t loop);
    __aicore__ inline void ProcessMm1(uint32_t loop);
    __aicore__ inline void ProcessMm2(uint32_t loop);

    __aicore__ inline void CopyAntiqQuery(LocalTensor<T> &queryCastUb, uint64_t qOffset,
        uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount,
        uint32_t combineHeadStart, uint32_t combineHeadNum, uint32_t gStart);
    __aicore__ inline void DealBaseBlockVec0(uint32_t loop, uint32_t gStart, uint32_t dealGSize,
        uint32_t dealHeadSize, uint32_t headSizeSplit);
    __aicore__ inline void QueryPreProcess(uint32_t loop, uint32_t gStart, uint32_t dealGSize,
        uint32_t combineHeadStart, uint32_t combineHeadNum);
    __aicore__ inline void QueryPreProcessPerToken(uint32_t loop, uint32_t gStart, uint32_t dealGSize,
        uint32_t combineHeadStart, uint32_t combineHeadNum);
    __aicore__ inline void AntiquantMatmulPreProcess(
        GlobalTensor<KV_T> dstGm, GlobalTensor<T> aMaxBmm1Gm, LocalTensor<T> srcUb, LocalTensor<T> tmpAFloorUb,
        uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount,
        uint32_t combineHeadNum, uint32_t outGmStride);
    __aicore__ inline void AntiquantAIterExpand(
        GlobalTensor<KV_T> dstGm, LocalTensor<T> &tmpA1, LocalTensor<T> &tmpA2,
        uint32_t calcSize, bool isFirst, uint64_t outOffset, uint32_t combineHeadNum, uint32_t outGmStride);
    __aicore__ inline void AbsRowMax(
        LocalTensor<T> &tmpAMaxRes, LocalTensor<T> &srcUb, LocalTensor<T> tmpAUb, uint32_t dealRowCount,
        uint32_t columnCount, uint32_t actualColumnCount);

    __aicore__ inline uint64_t GetKeyAndValueOffset(uint32_t bIdx, uint32_t nIdx);
    __aicore__ inline void ComputeMm1(uint32_t loop);
    __aicore__ inline void ComputeMm2(uint32_t loop);
    __aicore__ inline uint32_t GetAntiquantParamOffset(uint32_t n2Idx);

#ifndef USE_MM_API
    __aicore__ inline void CopyInMm1AToL1(LocalTensor<KV_T>& aL1Tensor, uint64_t queryGmOffset);
    __aicore__ inline void CopyInMm1BToL1(LocalTensor<KV_T>& bL1Tensor, uint64_t tensorBOffset, uint32_t nCopyIdx, uint32_t nCopyRowCount, uint32_t nActCopyRowCount, uint32_t nActCopyRowCountAlign);
    __aicore__ inline void CopyInMm1BToL1ForPA(LocalTensor<KV_T>& bL1Tensor, uint64_t keyGmBaseOffset, uint32_t copyTotalRowCnt, uint32_t copyStartRowCnt, uint32_t nActCopyRowCount);
    __aicore__ inline void LoadDataMm1A(LocalTensor<KV_T>& aL0Tensor, LocalTensor<KV_T>& aL1Tensor);
    __aicore__ inline void LoadDataMm1B(LocalTensor<KV_T>& bL0Tensor, LocalTensor<KV_T>& bL1Tensor);
    __aicore__ inline void ComputeSingleMm1(uint32_t bIdx, uint32_t n2Idx, uint32_t s2BatchOffset, uint64_t queryGmOffset, uint64_t keyGmOffset, uint64_t mm1ResGmOffset);

    __aicore__ inline void CopyInMm2AToL1(LocalTensor<KV_T>& aL1Tensor, uint64_t vec1ResGmOffset, uint32_t kCopyIdx, uint32_t kCopyRowCount, uint32_t kActCopyRowCount);
    __aicore__ inline void CopyInMm2BToL1(LocalTensor<KV_T>& bL1Tensor, uint64_t tensorBOffset, uint32_t kCopyIdx, uint32_t kCopyRowCount, uint32_t kActCopyRowCount);
    __aicore__ inline void CopyInMm2BToL1ForPA(LocalTensor<KV_T>& bL1Tensor, uint64_t valueGmBaseOffset, uint32_t copyTotalRowCnt, uint32_t copyStartRowCnt, uint32_t kActCopyRowCount);
    __aicore__ inline void LoadDataMm2A(LocalTensor<KV_T> aL0Tensor, LocalTensor<KV_T> aL1Tensor, uint32_t kSize);
    __aicore__ inline void LoadDataMm2B(LocalTensor<KV_T>& bL0Tensor, LocalTensor<KV_T>& bL1Tensor);
    __aicore__ inline void ComputeSingleMm2(uint32_t bIdx, uint32_t n2Idx, uint32_t s2BatchOffset,uint64_t vec1ResGmOffset, uint64_t valueGmOffset, uint64_t mm2ResGmOffset);
#endif

    __aicore__ inline void DealBaseBlockVec1(
        uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t dealHeadSize, uint32_t headSizeSplit);
    __aicore__ inline void DealAntiqBmm1ResBaseBlock(
        uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t combineHeadStart, uint32_t combineHeadNum);
    __aicore__ inline void DealBmm1ResBaseBlock(
        uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t combineHeadStart, uint32_t combineHeadNum);
    __aicore__ inline void DealAntiqBmm1ResBaseBlockPerToken(
        uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t combineHeadStart, uint32_t combineHeadNum);
    __aicore__ inline void DealAntiquantParamsPerToken(BufferInfo& info,
        GlobalTensor<ANTIQ_PARAMS_T> srcGm, LocalTensor<ANTIQ_PARAMS_T>& dstUb, LocalTensor<ANTIQ_PARAMS_T> srcUb, 
        uint32_t dealGSize, uint32_t combineHeadStart, uint32_t combineHeadNum,
        uint32_t columnCount, uint32_t actualColumnCount, ANTIQ_PARAMS_PROC_MODE mode);
    __aicore__ inline void AntiquantMatmulResCombine(
        LocalTensor<T> bmmResUb, GlobalTensor<MM_OUT_T> srcGm, uint32_t startRow, uint32_t dealRowCount,
        uint32_t columnCount, uint32_t actualColumnCount, uint32_t combineHeadNum, uint64_t inGmStride);
    __aicore__ inline void ElewiseCompute(
        uint32_t loop, LocalTensor<T> &mmResUb, TBuf<> &tmpBuf, uint32_t startRow, uint32_t dealRowCount,
        uint32_t columnCount, uint32_t actualColumnCount, uint32_t combineHeadStart, uint32_t combineHeadNum);
    __aicore__ inline void CopyMask(LocalTensor<bool> maskUb, uint64_t offset, uint32_t attenMaskSizeAlign,
        uint32_t actualColumnCount);
    __aicore__ inline void SoftmaxFlashV2Compute(uint32_t loop,
        LocalTensor<T> &mmResUb, LocalTensor<uint8_t> &softmaxTmpUb, uint32_t startRow, uint32_t dealRowCount,
        uint32_t columnCount, uint32_t actualColumnCount, uint32_t combineHeadStart, uint32_t combineHeadNum);
    __aicore__ inline void AntiquantSoftmaxResPreProcess(
        GlobalTensor<KV_T> dstGm, LocalTensor<T> srcUb, LocalTensor<T> tmpAFloorUb, uint32_t startRow,
        uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount,
        uint32_t combineHeadNum, uint64_t outGmStride);
    
    __aicore__ inline void DealBaseBlockVec2(
        uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t dealHeadSize, uint32_t headSizeSplit);
    __aicore__ inline void DealAntiqBmm2ResBaseBlock(
        uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t combineHeadStart, uint32_t combineHeadNum);
    __aicore__ inline void DealBmm2ResBaseBlock(
        uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t combineHeadStart, uint32_t combineHeadNum);
    __aicore__ inline void DealAntiqBmm2ResBaseBlockPerToken(
        uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t combineHeadStart, uint32_t combineHeadNum);
    __aicore__ inline void Bmm2CastAndCopyOut(
        BufferInfo& info, LocalTensor<T> &bmm2ResUb, uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount,
        uint32_t actualColumnCount, uint32_t combineHeadStart, uint32_t combineHeadNum, uint64_t outStride);
    __aicore__ inline void PostQuant(uint64_t perChannelQuantOffset, LocalTensor<T> bmm2ResUb,
        LocalTensor<int8_t> bmm2ResUbInt8, uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount,
        uint32_t actualColumnCount);
    __aicore__ inline void CopyPseShift(LocalTensor<pseShiftType> pseShiftUb, uint64_t pseShiftOffset, uint32_t startRow, 
        uint32_t rowCount, uint32_t pseMaskSizeAlign, uint32_t actualColumnCount);
};

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::Init(
    __gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *pseShift,
    __gm__ uint8_t *attenMask, __gm__ uint8_t *actualSeqLengths, __gm__ uint8_t *blockTable,
    __gm__ uint8_t *kvPaddingSize, __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxLse, __gm__ uint8_t *workspace,
    const IncreFlashAttentionTilingData *__restrict tiling, __gm__ uint8_t *gmTiling, TPipe *tPipe, bool isPrefix)
{
    if ASCEND_IS_AIV {
        tmpBlockIdx = GetBlockIdx(); // vec:0-47
        aiCoreIdx = tmpBlockIdx / 2;
    } else {
        tmpBlockIdx = GetBlockIdx(); // cube:0-23
        aiCoreIdx = tmpBlockIdx;
    }
    // // Only one vector core use one cube core when B*N number is less than half of core number
    // if (tmpBlockIdx & 0x1) {
    //     // KERNEL_TYPE_MIX_AIC_1_1启用,使用opc编译时GetTaskRation()为1,ccec编译时GetTaskRation()为2
    //     tmpBlockIdx = (tmpBlockIdx + GetBlockNum() * GetTaskRation()) / 2;
    // } else {
    //     tmpBlockIdx = tmpBlockIdx / 2;
    // }

#ifdef USE_MM_API
    if ASCEND_IS_AIC {
        mm.SetSubBlockIdx(0);
        mm.Init(&tiling->bmm1TilingData, tPipe);
        bmm2.SetSubBlockIdx(0);
        bmm2.Init(&tiling->bmm2TilingData, tPipe);
    }
#endif

    pipe = tPipe;
    // init tiling data
    tilingData = tiling;
    InitTilingData();

    // init global buffer
    queryGm.SetGlobalBuffer((__gm__ Q_T *)query);
    blocktablePtr = blockTable;
    keyPtr = key;
    valuePtr = value;
    // batch连续时,只需要初始化一次;不连续时,需要在使用时根据batchIdx初始化
    if (batchContinuous) {
        InitKeyGm(0);
        InitValueGm(0);
    }
    attentionOutGm.SetGlobalBuffer((__gm__ OUT_T *)attentionOut);

    // GM for pse
    if (pseShiftFlag) {
        pseShiftGm.SetGlobalBuffer((__gm__ pseShiftType *)pseShift);
    }

    if (attenMaskFlag) {
        attenMaskBoolGm.SetGlobalBuffer((__gm__ bool *)attenMask);
    }

    if (kvPaddingFlag == 1) {
        kvPaddingSizeGm.SetGlobalBuffer((__gm__ int64_t *)kvPaddingSize);
    }

    if constexpr (PAGE_ATTENTION) {
        blockTableGm.SetGlobalBuffer((__gm__ int32_t *)blockTable);
    }

    actualLenDims = tilingData->baseParams.actualLenDims;
    if (actualLenDims != 0) {
        actualSeqLengthsGm.SetGlobalBuffer((__gm__ uint64_t *)actualSeqLengths, actualLenDims);
    }

    InitCalcParamsEach();

    InitWorkSpace(workspace);

    if (pipe != nullptr) {
        InitBuffers();
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::SetDealBN2Num()
{
    uint32_t elemNum = singleProcessSInnerSizeAlign * ((gSize + 1) / 2);
    dealBN2Num = (BASE_BLOCK_MAX_ELEMENT_NUM + elemNum - 1) / elemNum;
    if (dealBN2Num < DEAL_BN2_NUM) {
        dealBN2Num = DEAL_BN2_NUM;
    }
    // 需要确保在workspace初始化之前,所有Core上计算得到的dealBN2Num相同
    dealBN2NumForWorkspaceInit = dealBN2Num;
    if (bn2LoopTimes != 0 && dealBN2Num > bn2LoopTimes) {
        dealBN2Num = bn2LoopTimes;
    }
}

template <typename IFAT>
__aicore__ inline bool IncreFlashAttentionAttenS2FullLoad<IFAT>::ComputeKVPaddingBeginOffset(uint32_t curActualSeqLen)
{
    if (kvPaddingFlag != 1) {
        return true;
    }
    int64_t paddingSize = kvPaddingSizeGm.GetValue(0);
    if (paddingSize < 0) {
        paddingSize = 0;
    }

    int64_t startPosition = kvSeqSize - paddingSize - curActualSeqLen;

    if (startPosition < 0) {
        return false;
    }

    kvPaddingBeginOffset = static_cast<uint64_t>(startPosition);
    return true;
}

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::InitCalcParamsEach()
{
    // 这里是编译器优化写法，定义一个局部数组变量coreSidxEnd(存在栈上)，使用copy_data_align64接口
    // 可以只从ub中拷贝tiling中coreSidxEnd的内容到栈上，而非将整个increFlashAttentionCoreParams
    // 内容拷贝到栈，减少拷贝时间。
#ifdef ASCENDC_CPU_DEBUG
    const uint32_t *coreSidxEnd = tilingData->increFlashAttentionCoreParams.coreSidxEnd;
#else
    uint32_t coreSidxEnd[50];
    copy_data_align64((uint8_t *)coreSidxEnd, (uint8_t *)(tilingData->increFlashAttentionCoreParams.coreSidxEnd),
                      sizeof(coreSidxEnd));
#endif
    bn2LoopTimes = coreSidxEnd[aiCoreIdx + 1] - coreSidxEnd[aiCoreIdx];
    beforeBlockSplitBn2Nums = coreSidxEnd[aiCoreIdx];

    gSizeCube = gSize;
    if ASCEND_IS_AIV {
        if (tmpBlockIdx % 2 == 0) {
            gSizeVector = (gSize + 1) / 2;
            gSizeStart = 0;
            // gSizeVector = gSize;
            // gSizeStart = 0;
        } else {
            gSizeVector = gSize / 2;
            gSizeStart = (gSize + 1) / 2;
            // gSizeVector = 0;
            // gSizeStart = gSize;
        }
    }

    if constexpr (LAYOUT_T == LAYOUT::BSH) {
        kvStep = headDim * kvHeadNum;
    } else {
        kvStep = headDim;
    }

    // 仅支持所有batch的actual_seq_lens相同
    singleProcessSInnerSize = GetActualSeqLen(0); // 修正Sinner
    singleProcessSInnerSizeAlign = Align(singleProcessSInnerSize, (uint64_t)BYTE_BLOCK);
    (void)ComputeKVPaddingBeginOffset(singleProcessSInnerSize);
    SetDealBN2Num();

    vec0LoopCombineCnt = CalcLoopCombineCnt(BASE_BLOCK_MAX_ELEMENT_NUM, headDimAlign, N_BUFFER);
    vec1LoopCombineCnt = CalcLoopCombineCnt(BASE_BLOCK_MAX_ELEMENT_NUM, singleProcessSInnerSizeAlign, vec0LoopCombineCnt);
    vec2LoopCombineCnt = CalcLoopCombineCnt(BASE_BLOCK_MAX_ELEMENT_NUM, headDimAlign, vec1LoopCombineCnt);
    // PRINTF("vec0LoopCombineCnt:%d vec1LoopCombineCnt:%d vec2LoopCombineCnt:%d\n",
    //     vec0LoopCombineCnt, vec1LoopCombineCnt, vec2LoopCombineCnt);
}

template <typename IFAT> __aicore__ inline uint32_t IncreFlashAttentionAttenS2FullLoad<IFAT>::CalcLoopCombineCnt(
    uint32_t maxElementNum, uint32_t columnCount, uint32_t maxLoopCombineCnt)
{
    return 1;
    // uint32_t loopCombineCnt = maxElementNum / columnCount / gSizeVector / dealBN2Num;
    // // loopCombineCnt需要在[1, N_BUFFER]之间, 并且为N_BUFFER的约数
    // if (loopCombineCnt == 0) {
    //     loopCombineCnt = 1;
    // } else {
    //     if (loopCombineCnt > maxLoopCombineCnt) {
    //         loopCombineCnt = maxLoopCombineCnt;
    //     }
    //     while (maxLoopCombineCnt % loopCombineCnt != 0) {
    //         loopCombineCnt--;
    //     }
    // }
    // return loopCombineCnt;
}

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::InitTilingData()
{
    singleProcessSInnerSize = tilingData->increFlashAttentionSingleCoreParams.singleProcessSInnerSize;
    usedCoreNum = tilingData->increFlashAttentionSingleCoreParams.usedCoreNum;

    mmResUbSize = tilingData->increFlashAttentionSingleCoreTensorSize.mmResUbSize;
    bmm2ResUbSize = tilingData->increFlashAttentionSingleCoreTensorSize.bmm2ResUbSize;

    batchSize = tilingData->baseParams.batchSize;
    kvHeadNum = tilingData->baseParams.kvHeadNum;
    qHeadNum = tilingData->baseParams.qHeadNum;
    gSize = tilingData->baseParams.nNumOfQInOneGroup;
    kvSeqSize = tilingData->baseParams.seqSize;
    headDim = tilingData->baseParams.headSize;
    batchContinuous = tilingData->baseParams.batchContinuousFlag;
    msdIterNum = tilingData->baseParams.msdIterNum;
    antiquantPerTensorFlag = tilingData->baseParams.antiquantPerTensorFlag;
    antiquantPerHeadFlag = (tilingData->baseParams.antiquantPerHeadFlag == 1);
    antiquantParamsInPagedAttentionFlag = (tilingData->baseParams.antiquantParamsInPagedAttentionFlag == 1);

    headDimAlign = Align((uint64_t)headDim, (uint64_t)BYTE_BLOCK);

    attenMaskFlag = (tilingData->baseParams.attenMaskFlag != 0) ? true : false;
    attenMaskSize = tilingData->baseParams.attenMaskSize;
    selectWithByteMaskTmpMinSize = tilingData->baseParams.selectWithByteMaskTmpMinSize;

    antiqSeqSize = tilingData->baseParams.antiqSeqSize;

    pseShiftFlag = (tilingData->baseParams.pseShiftFlag == 1) ? true : false;
    if (pseShiftFlag) {
        pseShiftB = tilingData->baseParams.pseShiftB;
        pseShiftS = tilingData->baseParams.pseShiftS;
    }

    kvPaddingFlag = tilingData->baseParams.kvPaddingFlag;

    // out quant
    isPerChnU8Out = tilingData->outputParams.isPerChnOut == 0 ? false : true;
    isOutQuantTypeBf16 = tilingData->outputParams.isOutQuantTypeBf16 == 0 ? false : true;

    maxBlockNumPerBatch = tilingData->baseParams.maxBlockNumPerBatch;
    kvCacheBlockSize = tilingData->baseParams.blockSize;
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::InitKeyGm(uint32_t bIdx)
{
    ListTensorDesc keyListTensorDesc((__gm__ void *)keyPtr);
    key_ = (__gm__ uint8_t *)keyListTensorDesc.GetDataPtr<__gm__ uint8_t>(bIdx);

    keyGm.SetGlobalBuffer((__gm__ KV_T *)key_);

    if (tilingData->baseParams.l2CacheOffFlag) {
        // 关闭K、V的L2 Cache
#ifndef ASCENDC_OOM
        keyGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
#endif
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::InitValueGm(uint32_t bIdx)
{
    ListTensorDesc valueListTensorDesc((__gm__ void *)valuePtr);
    value_ = (__gm__ uint8_t *)valueListTensorDesc.GetDataPtr<__gm__ uint8_t>(bIdx);

    valueGm.SetGlobalBuffer((__gm__ KV_T *)value_);

    if (tilingData->baseParams.l2CacheOffFlag) {
        // 关闭K、V的L2 Cache
#ifndef ASCENDC_OOM
        valueGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
#endif
    }
}

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::InitWorkSpace(__gm__ uint8_t *workspace)
{
    uint64_t offset = 0;
    if constexpr (ANTIQUANT) {
        if constexpr (KVINT4) {
        } else {
            queryPreProcessResGm.SetGlobalBuffer(
                    (__gm__ KV_T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio * bmm2ResUbSize * sizeof(KV_T)));
            offset += GetBlockNum() * dbWorkspaceRatio * bmm2ResUbSize * sizeof(KV_T);

            aMaxBmm1Gm.SetGlobalBuffer(
                    (__gm__ T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio * dealBN2NumForWorkspaceInit * gSize * BLOCK_ELEMENT_NUM * sizeof(T))); // Gmax=64, 32:one block
            offset += GetBlockNum() * dbWorkspaceRatio * dealBN2NumForWorkspaceInit * gSize * BLOCK_ELEMENT_NUM * sizeof(T);
 
            if constexpr (ANTIQUANT_PER_TOKEN) {
                qRowSumGm.SetGlobalBuffer(
                        (__gm__ T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio * dealBN2NumForWorkspaceInit * gSize * BLOCK_ELEMENT_NUM * sizeof(T)));
                offset += GetBlockNum() * dbWorkspaceRatio * dealBN2NumForWorkspaceInit * gSize * BLOCK_ELEMENT_NUM * sizeof(T);

                softmaxResAMaxBmm2Gm.SetGlobalBuffer(
                        (__gm__ T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio * dealBN2NumForWorkspaceInit * gSize * BLOCK_ELEMENT_NUM * sizeof(T)));
                offset += GetBlockNum() * dbWorkspaceRatio * dealBN2NumForWorkspaceInit * gSize * BLOCK_ELEMENT_NUM * sizeof(T);

                softmaxResRowSumGm.SetGlobalBuffer(
                        (__gm__ T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio * dealBN2NumForWorkspaceInit * gSize * BLOCK_ELEMENT_NUM * sizeof(T)));
                offset += GetBlockNum() * dbWorkspaceRatio * dealBN2NumForWorkspaceInit * gSize * BLOCK_ELEMENT_NUM * sizeof(T);
            }
        }
    }

    mm1ResGm.SetGlobalBuffer(
            (__gm__ MM_OUT_T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio * mmResUbSize * sizeof(MM_OUT_T)));
    offset += GetBlockNum() * dbWorkspaceRatio * mmResUbSize * sizeof(MM_OUT_T);

    if constexpr (KVINT4) {
    } else {
        vec1ResGm.SetGlobalBuffer(
                (__gm__ KV_T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio * mmResUbSize * sizeof(KV_T)));
        offset += GetBlockNum() * dbWorkspaceRatio * mmResUbSize * sizeof(KV_T);

        softmaxSumGm.SetGlobalBuffer(
                    (__gm__ T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio * dealBN2NumForWorkspaceInit * gSize * BLOCK_ELEMENT_NUM * sizeof(T))); // Gmax=64, 32:one block
            offset += GetBlockNum() * dbWorkspaceRatio * dealBN2NumForWorkspaceInit * gSize * BLOCK_ELEMENT_NUM * sizeof(T);
    }

    mm2ResGm.SetGlobalBuffer(
            (__gm__ MM_OUT_T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio * bmm2ResUbSize * sizeof(MM_OUT_T)));
    offset += GetBlockNum() * dbWorkspaceRatio * bmm2ResUbSize * sizeof(MM_OUT_T);

    vec2ResGm.SetGlobalBuffer(
            (__gm__ T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio* bmm2ResUbSize * sizeof(T)));
    offset += GetBlockNum() * dbWorkspaceRatio * bmm2ResUbSize * sizeof(T);
}

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::InitBuffers()
{
    if ASCEND_IS_AIV {
        // queue
        pipe->InitBuffer(inputQue1, 2, BUFFER_SIZE_BYTE_32K);
        pipe->InitBuffer(inputQue2, 1, BUFFER_SIZE_BYTE_16K); // vec0 in query
        pipe->InitBuffer(inputQue3, 2, BUFFER_SIZE_BYTE_1K); // vec0 in antiquant_param
        pipe->InitBuffer(outputQue1, 2, BUFFER_SIZE_BYTE_16K);
        // pipe->InitBuffer(outputQue2, 2, BUFFER_SIZE_BYTE_8K + BUFFER_SIZE_BYTE_256B); // vec0 out queryPreProcess

        // tmpBuff
        pipe->InitBuffer(tmpBuff1, BUFFER_SIZE_BYTE_32K); // vec0 compute
        pipe->InitBuffer(tmpBuff2, BUFFER_SIZE_BYTE_32K);
        pipe->InitBuffer(tmpBuff3, BUFFER_SIZE_BYTE_2K);
    } else {
#ifndef USE_MM_API
        // L1
        pipe->InitBuffer(inputQueL1A, 2, 32 * KV_LOAD_TO_L1_ROW_NUM * sizeof(KV_T)); // mm1:msdIterNum * gSize * headDimAlign, mm2:msdIterNum * gSize * singleProcessSInnerSize
        pipe->InitBuffer(inputQueL1B, 2, KV_LOAD_TO_L1_ROW_NUM * headDimAlign * sizeof(KV_T));
        // L1A
        // pipe->InitBuffer(tmpBufL1A, 2 * 16 * 1024); // mm1:msdIterNum * gSize * headDimAlign, mm2:msdIterNum * gSize * singleProcessSInnerSize
        // aL1TensorPingPong[0] = tmpBufL1A.Get<KV_T>();
        // aL1TensorPingPong[1] = aL1TensorPingPong[0][16 * 1024];
        // // L1B
        // pipe->InitBuffer(tmpBufL1B, 2 * 1024 * headDimAlign);
        // bL1TensorPingPong[0] = tmpBufL1B.Get<KV_T>();
        // bL1TensorPingPong[1] = bL1TensorPingPong[0][1024 * headDimAlign];
        // L0A
        pipe->InitBuffer(tmpBufL0A, 2 * 32 * 256); // mm1:16*128, mm2:16*256
        aL0TensorPingPong[0] = tmpBufL0A.Get<KV_T>();
        aL0TensorPingPong[1] = aL0TensorPingPong[0][32 * 256 / sizeof(KV_T)];
        // L0B
        pipe->InitBuffer(tmpBufL0B, 2 * 256 * 128);
        bL0TensorPingPong[0] = tmpBufL0B.Get<KV_T>();
        bL0TensorPingPong[1] = bL0TensorPingPong[0][256 / sizeof(KV_T) * 128];
        // L0C
        pipe->InitBuffer(tmpBufL0C, 2 * 32 * KV_LOAD_TO_L1_ROW_NUM * sizeof(MM_OUT_T)); // mm1:16*1024*4, mm2:16*128*4
        cL0TensorPingPong[0] = tmpBufL0C.Get<MM_OUT_T>();
        cL0TensorPingPong[1] = cL0TensorPingPong[0][32 * KV_LOAD_TO_L1_ROW_NUM];
#endif
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::InitQuant(
    __gm__ uint8_t *deqScale1, __gm__ uint8_t *quantScale1, __gm__ uint8_t *deqScale2, __gm__ uint8_t *quantScale2,
    __gm__ uint8_t *quantOffset2, __gm__ uint8_t *antiquantScale, __gm__ uint8_t *antiquantOffset,
    __gm__ uint8_t *keyAntiquantScale, __gm__ uint8_t *keyAntiquantOffset, __gm__ uint8_t *valueAntiquantScale,
    __gm__ uint8_t *valueAntiquantOffset, __gm__ uint8_t *workspace)
{
    InitAntiquant(antiquantScale, antiquantOffset, keyAntiquantScale, keyAntiquantOffset, valueAntiquantScale, valueAntiquantOffset);
    InitPostQuant(deqScale1, quantScale1, deqScale2, quantScale2, quantOffset2);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::InitAntiquant(
    __gm__ uint8_t *antiquantScale, __gm__ uint8_t *antiquantOffset, __gm__ uint8_t *keyAntiquantScale,
    __gm__ uint8_t *keyAntiquantOffset, __gm__ uint8_t *valueAntiquantScale, __gm__ uint8_t *valueAntiquantOffset)
{
    if ASCEND_IS_AIC {
        return;
    }
    if constexpr (ANTIQUANT) {
        if (keyAntiquantScale == nullptr) {
            int64_t antiValueOffsetInitPos = kvHeadNum * headDim;
            if (antiquantPerTensorFlag == 1) {
                antiValueOffsetInitPos = 1;
            }
            if constexpr (ANTIQUANT_PER_TOKEN) {
                antiValueOffsetInitPos = batchSize * antiqSeqSize;
            }
            keyAntiqScaleGm.SetGlobalBuffer((__gm__ ANTIQ_PARAMS_T *)antiquantScale);
            valueAntiqScaleGm.SetGlobalBuffer(((__gm__ ANTIQ_PARAMS_T *)antiquantScale) + antiValueOffsetInitPos);
            antiqOffsetExistFlag = (antiquantOffset != nullptr);
            if (antiqOffsetExistFlag) {
                keyAntiqOffsetGm.SetGlobalBuffer((__gm__ ANTIQ_PARAMS_T *)antiquantOffset);
                valueAntiqOffsetGm.SetGlobalBuffer(((__gm__ ANTIQ_PARAMS_T *)antiquantOffset) + antiValueOffsetInitPos);
            }
        } else {
            keyAntiqScaleGm.SetGlobalBuffer((__gm__ ANTIQ_PARAMS_T *)keyAntiquantScale);
            valueAntiqScaleGm.SetGlobalBuffer((__gm__ ANTIQ_PARAMS_T *)valueAntiquantScale);
            antiqOffsetExistFlag = (keyAntiquantOffset != nullptr);
            if (antiqOffsetExistFlag) {
                keyAntiqOffsetGm.SetGlobalBuffer((__gm__ ANTIQ_PARAMS_T *)keyAntiquantOffset);
                valueAntiqOffsetGm.SetGlobalBuffer((__gm__ ANTIQ_PARAMS_T *)valueAntiquantOffset);
            }
        }
        // for (int i = 0; i < N_BUFFER; i++) {
        //     aMaxBmm1Ub[i] = qAmaxBuff[i].Get<T>();
        //     aMaxBmm2Ub[i] = softmaxResAmaxBuff[i].Get<T>();
        // }
        // if constexpr (ANTIQUANT_PER_TOKEN) {
        //     // qRowSumUb = qRowSumBuff.Get<T>();
        //     // softmaxScaleResRowSumUb = softmaxResRowSumBuff.Get<T>();
        // } else if constexpr (ANTIQUANT_PER_CHANNEL) {
        //     // qRowSumUb = qRowSumBuff.Get<T>();
        //     // softmaxResRowSumUb = softmaxResRowSumBuff.Get<T>();
        //     antiqScaleUb = antiqScaleBuff.Get<T>();
        //     antiqOffsetUb = antiqOffsetBuff.Get<T>();
        // }
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::InitPostQuant(__gm__ uint8_t *deqScale1,
    __gm__ uint8_t *quantScale1, __gm__ uint8_t *deqScale2, __gm__ uint8_t *quantScale2, __gm__ uint8_t *quantOffset2)
{
    if constexpr (POST_QUANT) {
        if (!isPerChnU8Out && !isOutQuantTypeBf16) {
            if (quantScale2 != nullptr) {
                quantScale2Gm.SetGlobalBuffer((__gm__ float *)quantScale2);
                quantScale2Value = quantScale2Gm.GetValue(0);
            }
            if (quantOffset2 != nullptr) {
                quantOffset2Gm.SetGlobalBuffer((__gm__ float *)quantOffset2);
                quantOffset2Value = quantOffset2Gm.GetValue(0);
            } else {
                quantOffset2Value = 0;
            }
        }
        if (quantScale2 != nullptr && !isPerChnU8Out && isOutQuantTypeBf16) {
            quantScale2Bf16Gm.SetGlobalBuffer((__gm__ bfloat16_t *)quantScale2);
            quantScale2Value = ToFloat(quantScale2Bf16Gm.GetValue(0));
        }
        if (!isPerChnU8Out && isOutQuantTypeBf16) {
            if (quantOffset2 != nullptr) {
                quantOffset2Bf16Gm.SetGlobalBuffer((__gm__ bfloat16_t *)quantOffset2);
                quantOffset2Value = ToFloat(quantOffset2Bf16Gm.GetValue(0));
            } else {
                quantOffset2Value = 0;
            }
        }

        if (isPerChnU8Out && !isOutQuantTypeBf16) {
            if (quantScale2 != nullptr) {
                quantScale2Gm.SetGlobalBuffer((__gm__ float *)quantScale2);
            }
            if (quantOffset2 != nullptr) {
                isQuantOffset2Exist = true;
                quantOffset2Gm.SetGlobalBuffer((__gm__ float *)quantOffset2);
            }
        }

        if (isPerChnU8Out && isOutQuantTypeBf16) {
            if (quantScale2 != nullptr) {
                quantScale2Bf16Gm.SetGlobalBuffer((__gm__ bfloat16_t *)quantScale2);
            }
            if (quantOffset2 != nullptr) {
                isQuantOffset2Exist = true;
                quantOffset2Bf16Gm.SetGlobalBuffer((__gm__ bfloat16_t *)quantOffset2);
            }
        }
    }
}

template <typename IFAT>
__aicore__ inline uint64_t IncreFlashAttentionAttenS2FullLoad<IFAT>::GetActualSeqLen(uint32_t bIndex)
{
    uint64_t actualSeqLen = kvSeqSize;
    if (actualLenDims == 0) {
        actualSeqLen = kvSeqSize;
        if (!batchContinuous) {
            actualSeqLen = SeqLenFromTensorList(bIndex);
        }
    } else if (actualLenDims == 1) {
        actualSeqLen = actualSeqLengthsGm.GetValue(0);
    } else {
        actualSeqLen = actualSeqLengthsGm.GetValue(bIndex);
    }
    return actualSeqLen;
}

template <typename IFAT>
__aicore__ inline uint64_t IncreFlashAttentionAttenS2FullLoad<IFAT>::SeqLenFromTensorList(uint32_t bIndex)
{
    uint64_t dimInfo[4]; // this mem is used to set shapeinfo, BSH(3) or BNSD(4)
    AscendC::TensorDesc<__gm__ uint8_t> keyTensorDesc;
    ListTensorDesc keyListTensorDesc((__gm__ void *)keyPtr);
    keyTensorDesc.SetShapeAddr(&dimInfo[0]);
    keyListTensorDesc.GetDesc(keyTensorDesc, bIndex);
    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
        return keyTensorDesc.GetShape(1); // BSH, idx of s is 1
    } else {
        return keyTensorDesc.GetShape(2); // BNSD, idx of s is 2
    }
}

template <typename IFAT>
__aicore__ inline uint64_t IncreFlashAttentionAttenS2FullLoad<IFAT>::GetKeyAndValueOffset(uint32_t bIdx, uint32_t nIdx)
{
    uint64_t keyAndValueOffset;
    if constexpr (LAYOUT_T == LAYOUT::BNSD) {
        // B,N2,S2,D
        if (batchContinuous) {
            keyAndValueOffset = bIdx * kvHeadNum * kvSeqSize * headDim + nIdx * kvSeqSize * headDim;
        } else {
            uint64_t seqSize = SeqLenFromTensorList(bIdx);
            keyAndValueOffset = nIdx * seqSize * headDim;
        }
        keyAndValueOffset += kvPaddingBeginOffset * headDim;
    } else {
        // B,S2,N2,D
        if (batchContinuous) {
            keyAndValueOffset = bIdx * kvSeqSize * kvHeadNum * headDim + nIdx * headDim;
        } else {
            keyAndValueOffset = nIdx * headDim;
        }
        keyAndValueOffset += kvPaddingBeginOffset * kvHeadNum * headDim;
    }
    return keyAndValueOffset;
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::CalcParams(uint32_t loop)
{
    BufferInfo& info = extraInfo[loop % (N_BUFFER)];
    info.bIdx = (beforeBlockSplitBn2Nums + loop * dealBN2Num) / kvHeadNum;
    info.n2Idx = (beforeBlockSplitBn2Nums + loop * dealBN2Num) % kvHeadNum;
    if ((loop + 1) * dealBN2Num <= bn2LoopTimes) {
        info.actDealBN2Num = dealBN2Num;
    } else {
        info.actDealBN2Num = bn2LoopTimes - loop * dealBN2Num;
    }
    info.queryOffset = info.bIdx * qHeadNum * headDim + info.n2Idx * gSize * headDim;
    info.attenOutOffset = info.queryOffset;
    info.s2BatchOffset = s2BatchBaseOffset;
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::AbsRowMax(
    LocalTensor<T> &tmpAMaxRes, LocalTensor<T> &srcUb, LocalTensor<T> tmpAUb, uint32_t dealRowCount,
    uint32_t columnCount, uint32_t actualColumnCount)
{
    Abs(tmpAUb, srcUb, dealRowCount * columnCount);
    pipe_barrier(PIPE_V);
    LocalTensor<T> tmpRowMaxUb = tmpBuff3.Get<T>();
    RowMaxForLongColumnCount(tmpRowMaxUb, tmpAUb, dealRowCount, columnCount, actualColumnCount);
    pipe_barrier(PIPE_V);
    Brcb(tmpAMaxRes, tmpRowMaxUb, (dealRowCount + 7) / 8, {1, 8});
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::AntiquantAIterExpand(
    GlobalTensor<KV_T> dstGm, LocalTensor<T> &tmpA1, LocalTensor<T> &tmpA2,
    uint32_t calcSize, bool isFirst, uint64_t outOffset, uint32_t combineHeadNum, uint32_t outGmStride)
{
    uint32_t combineCalcSize = combineHeadNum * calcSize;
    if (!isFirst) {
        Sub(tmpA1, tmpA1, tmpA2, combineCalcSize);
        pipe_barrier(PIPE_V);
        Muls(tmpA1, tmpA1, antiquantExpandCoeff, combineCalcSize);
        pipe_barrier(PIPE_V);
    }

    Cast(tmpA2, tmpA1, RoundMode::CAST_ROUND, combineCalcSize);
    pipe_barrier(PIPE_V);

    // cast-fp16
    LocalTensor<half> aResOutUb = outputQue1.template AllocTensor<half>();
    Cast(aResOutUb, tmpA2, RoundMode::CAST_ROUND, combineCalcSize);
    pipe_barrier(PIPE_V);

    // cast-int8
    LocalTensor<KV_T> aResOutUbI8 = aResOutUb.template ReinterpretCast<KV_T>();
    aResOutUbI8.SetSize(aResOutUb.GetSize());
    Cast(aResOutUbI8, aResOutUb, RoundMode::CAST_ROUND, combineCalcSize);

    // copyOut Ak
    outputQue1.template EnQue(aResOutUbI8);
    outputQue1.template DeQue<KV_T>();
    // TODO:优化为一条指令
    for (uint32_t i = 0; i < combineHeadNum; i++) {
        if constexpr (KVINT4) {
            DataCopy(dstGm[outOffset + i * outGmStride], aResOutUbI8[i * calcSize], calcSize >> 1);
        } else {
            DataCopy(dstGm[outOffset + i * outGmStride], aResOutUbI8[i * calcSize], calcSize);
        }
    }
    outputQue1.FreeTensor(aResOutUbI8);
}

template <typename IFAT>
__aicore__ inline uint32_t IncreFlashAttentionAttenS2FullLoad<IFAT>::GetAntiquantParamOffset(uint32_t n2Idx)
{
    uint32_t curAntiqParamOffset = n2Idx * headDim;
    if (antiquantPerTensorFlag == 1) {
        curAntiqParamOffset = 0;
    }

    if (antiquantPerHeadFlag) {
        curAntiqParamOffset = n2Idx;
    }
    return curAntiqParamOffset;
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::AntiquantMatmulPreProcess(
    GlobalTensor<KV_T> dstGm, GlobalTensor<T> aMaxBmm1Gm, LocalTensor<T> srcUb, LocalTensor<T> tmpAFloorUb,
    uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount,
    uint32_t combineHeadNum, uint32_t outGmStride)
{
    uint32_t step = gSize * columnCount;
    uint32_t baseOffset = startRow * columnCount;
    uint32_t calcSize = dealRowCount * columnCount;

    LocalTensor<T> tmpAMaxRes = outputQue1.template AllocTensor<T>();
    AbsRowMax(tmpAMaxRes, srcUb, tmpAFloorUb, combineHeadNum * dealRowCount, columnCount, actualColumnCount);
    pipe_barrier(PIPE_V);

    // 128/(1.001*Amax)*A
    Duplicate(tmpAFloorUb, antiqCoeff1, combineHeadNum * dealRowCount * BLOCK_ELEMENT_NUM);
    pipe_barrier(PIPE_V);
    Div(tmpAFloorUb, tmpAFloorUb, tmpAMaxRes, combineHeadNum * dealRowCount * BLOCK_ELEMENT_NUM);
    {
        outputQue1.template EnQue(tmpAMaxRes);
        outputQue1.template DeQue<T>();
        DataCopyParams repeatParams;
        repeatParams.blockCount = combineHeadNum;
        repeatParams.dstStride = gSize - dealRowCount;
        repeatParams.blockLen = dealRowCount;
        repeatParams.srcStride = 0;
        DataCopy(aMaxBmm1Gm[startRow * BLOCK_ELEMENT_NUM], tmpAMaxRes, repeatParams);
        outputQue1.FreeTensor(tmpAMaxRes);
    }
    pipe_barrier(PIPE_V);
    RowMuls(srcUb, srcUb, tmpAFloorUb, combineHeadNum * dealRowCount, columnCount, actualColumnCount);
    pipe_barrier(PIPE_V);

    for (uint32_t i = 0; i < msdIterNum; i++) {
        AntiquantAIterExpand(dstGm, srcUb, tmpAFloorUb, calcSize, (i == 0 ? true : false), step * i + baseOffset, combineHeadNum, outGmStride);
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::QueryPreProcess(
    uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t combineHeadStart, uint32_t combineHeadNum)
{
    BufferInfo& info = extraInfo[loop % (N_BUFFER)];

    // 拷贝Query
    LocalTensor<T> queryCastUb = tmpBuff1.Get<T>();
    CopyAntiqQuery(queryCastUb, info.queryOffset, dealGSize, headDimAlign, headDim, combineHeadStart, combineHeadNum, gStart);
    pipe_barrier(PIPE_V);

    // 逐个Head执行Query*scale
    LocalTensor<T> tmpBufUb = tmpBuff2.Get<T>();
    uint32_t curN2Idx = (info.n2Idx + combineHeadStart) % kvHeadNum;
    uint32_t oldN2Idx = curN2Idx;
    for (uint32_t i = 0; i < combineHeadNum; i++) {
        uint32_t scaleUbOffset = i * headDimAlign;
        uint32_t queryUbOffset = i * dealGSize * headDimAlign;
        if ((i == 0) || (curN2Idx != oldN2Idx)) { // 首次、N2Idx改变时需要从GM拷贝; 否则直接拷贝上一份参数
            oldN2Idx = curN2Idx;
            uint32_t curAntiqParamOffset = GetAntiquantParamOffset(curN2Idx);
            LocalTensor<Q_T> inputUb = inputQue3.AllocTensor<Q_T>();
            if (antiquantPerHeadFlag || antiquantPerTensorFlag == 1) {
                Duplicate(inputUb, keyAntiqScaleGm.GetValue(curAntiqParamOffset), headDim);
                pipe_barrier(PIPE_V);
            } else {
                DataCopy(inputUb, keyAntiqScaleGm[curAntiqParamOffset], headDim);
                inputQue3.template EnQue(inputUb);

                inputUb = inputQue3.DeQue<Q_T>();
            }

            Cast(tmpBufUb[scaleUbOffset], inputUb, RoundMode::CAST_NONE, headDim);
            inputQue3.FreeTensor(inputUb);
        } else {
            DataCopy(tmpBufUb[scaleUbOffset], tmpBufUb[scaleUbOffset - headDimAlign], headDim);
        }
        pipe_barrier(PIPE_V);
        // mul scale
        VecMulMat(queryCastUb[queryUbOffset], tmpBufUb[scaleUbOffset], queryCastUb[queryUbOffset],
            dealGSize, headDimAlign, headDim);

        curN2Idx = (curN2Idx + 1) % kvHeadNum;
    }
    pipe_barrier(PIPE_V);

    uint64_t preProcessOutOffset = (loop % (N_BUFFER)) * bmm2ResUbSize + combineHeadStart * msdIterNum * gSize * headDimAlign;
    uint64_t aMaxBmm1OutOffset = (loop % (N_BUFFER)) * dealBN2Num * gSize * BLOCK_ELEMENT_NUM + combineHeadStart * gSize * BLOCK_ELEMENT_NUM;
    AntiquantMatmulPreProcess(queryPreProcessResGm[preProcessOutOffset], aMaxBmm1Gm[aMaxBmm1OutOffset],
        queryCastUb, tmpBufUb, gStart, dealGSize, headDimAlign, headDim, combineHeadNum, msdIterNum * gSize * headDimAlign);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::CopyAntiqQuery(
    LocalTensor<T> &queryCastUb, uint64_t qOffset,
    uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount,
    uint32_t combineHeadStart, uint32_t combineHeadNum, uint32_t gStart)
{
    uint32_t qTypeElementSize = BYTE_BLOCK / sizeof(Q_T);
    DataCopyExtParams copyInParams;
    copyInParams.blockCount = dealRowCount;
    copyInParams.blockLen = actualColumnCount * sizeof(Q_T);
    copyInParams.srcStride = 0;
    copyInParams.dstStride = (columnCount - actualColumnCount) / qTypeElementSize;
 
    DataCopyPadExtParams<Q_T> copyInPadParams;
    copyInPadParams.isPad = true;
    copyInPadParams.leftPadding = 0;
    copyInPadParams.rightPadding = (columnCount - actualColumnCount) % qTypeElementSize;
    copyInPadParams.paddingValue = 0;

    LocalTensor<Q_T> inputUb = inputQue2.AllocTensor<Q_T>();
    uint64_t queryGmBaseOffset = qOffset + combineHeadStart * (uint64_t)gSize * actualColumnCount +
        (uint64_t)gStart * actualColumnCount;
    for (uint32_t i = 0; i < combineHeadNum; i++) {
        DataCopyPad(inputUb[i * dealRowCount * columnCount],
                    queryGm[queryGmBaseOffset + i * (uint64_t)gSize * actualColumnCount],
                    copyInParams, copyInPadParams);
    }
    inputQue2.template EnQue(inputUb);
    inputQue2.template DeQue<Q_T>();
    Cast(queryCastUb, inputUb, RoundMode::CAST_NONE, combineHeadNum * dealRowCount * columnCount);
    inputQue2.FreeTensor(inputUb);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::QueryPreProcessPerToken(
    uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t combineHeadStart, uint32_t combineHeadNum)
{
    BufferInfo& info = extraInfo[loop % N_BUFFER];
 
    // copyIn Query && cast
    LocalTensor<T> queryCastUb = tmpBuff1.Get<T>();
    CopyAntiqQuery(queryCastUb, info.queryOffset, dealGSize, headDimAlign, headDim, combineHeadStart, combineHeadNum, gStart);
    pipe_barrier(PIPE_V);
 
    uint64_t qRowReduceOutOffset = (loop % N_BUFFER) * dealBN2Num * gSize * BLOCK_ELEMENT_NUM + combineHeadStart * gSize * BLOCK_ELEMENT_NUM;
    LocalTensor<T> aFloorUb = tmpBuff2.Get<T>();
    if (antiqOffsetExistFlag) {
        // adds 0 暂存queryCastUb
        uint64_t dealRowCount = combineHeadNum * dealGSize;
        Adds(aFloorUb, queryCastUb, (T)0, dealRowCount * headDimAlign);
        pipe_barrier(PIPE_V);
        LocalTensor<T> tmpRowSumUb = tmpBuff3.Get<T>();
        RowSum(tmpRowSumUb, aFloorUb, dealRowCount, headDimAlign, headDim);
        pipe_barrier(PIPE_V);
        LocalTensor<T> qRowSumUb = outputQue1.template AllocTensor<T>();
        Brcb(qRowSumUb, tmpRowSumUb, (dealRowCount + 7) / 8, {1, 8});
        outputQue1.template EnQue(qRowSumUb);
        outputQue1.template DeQue<T>();
        DataCopyParams repeatParams;
        repeatParams.blockCount = combineHeadNum;
        repeatParams.blockLen = dealGSize;
        repeatParams.srcStride = 0;
        repeatParams.dstStride = gSize - dealGSize;
        // 由于处理了多个N，UB无法常驻，需要搬到GM
        DataCopy(qRowSumGm[qRowReduceOutOffset + gStart * BLOCK_ELEMENT_NUM], qRowSumUb, repeatParams);
        outputQue1.FreeTensor(qRowSumUb);
    }
 
    uint64_t preProcessOutOffset = (loop % N_BUFFER) * bmm2ResUbSize + combineHeadStart * msdIterNum * gSize * headDimAlign;
    // query预处理
    AntiquantMatmulPreProcess(queryPreProcessResGm[preProcessOutOffset], aMaxBmm1Gm[qRowReduceOutOffset],
        queryCastUb, aFloorUb, gStart, dealGSize, headDimAlign, headDim, combineHeadNum, msdIterNum * gSize * headDimAlign);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::DealBaseBlockVec0(
    uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t dealHeadSize, uint32_t headSizeSplit)
{
    // gStart: 处理单个head内的起始行
    // dealGSize: 单个head内需要处理的行数
    // dealHeadSize: 需要处理的head总个数
    // headSizeSplit: 合并处理的head个数
    uint32_t headLoopTimes = (dealHeadSize + headSizeSplit - 1) / headSizeSplit;
    uint32_t headSizeSplitTail = dealHeadSize - (headLoopTimes - 1) * headSizeSplit;
    for (uint32_t j = 0, actHeadSizeSplit = headSizeSplit; j < headLoopTimes; j++) {
        if (j + 1 == headLoopTimes) {
            actHeadSizeSplit = headSizeSplitTail;
        }
        if constexpr (ANTIQUANT_PER_CHANNEL) {
            QueryPreProcess(loop, gStart, dealGSize, j * headSizeSplit, actHeadSizeSplit);
        } else if constexpr (ANTIQUANT_PER_TOKEN) {
            QueryPreProcessPerToken(loop, gStart, dealGSize, j * headSizeSplit, actHeadSizeSplit);
        }
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::ProcessVec0(uint32_t loop)
{
    if (gSizeVector == 0) {
        return;
    }

    if (loop % vec0LoopCombineCnt != 0) {
        return;
    }

    // 情况1: headGSizeSplit >= gSizeVector 时, gLoopTimes = 1, actGSizeSplit = gSizeSplitTail = gSizeVector
    //   a. headGSizeSplit >= 2 * gSizeVector 时, headSizeSplit >= 2, CombineProcessVec0会将多个head合并处理
    //   b. 2 * gSizeVector > headGSizeSplit >= gSizeVector 时, headSizeSplit = 1, CombineProcessVec0会逐个head处理
    // 情况2: headGSizeSplit < gSizeVector 时, gLoopTimes > 1, gSizeSplitTail < headGSizeSplit
    //   a.对于非尾块, actGSizeSplit = headGSizeSplit, headSizeSplit = 1, CombineProcessVec0会逐个head处理
    //   b.对于尾块, 与情况1类似
    uint32_t headGSizeSplit = BASE_BLOCK_MAX_ELEMENT_NUM / headDimAlign; // 可以处理的最大行数
    uint32_t gLoopTimes = (gSizeVector + headGSizeSplit - 1) / headGSizeSplit;
    uint32_t gSizeSplitTail = gSizeVector - (gLoopTimes - 1) * headGSizeSplit;
    for (uint32_t i = 0, actGSizeSplit = headGSizeSplit; i < gLoopTimes; i++) {
        if (i + 1 == gLoopTimes) {
            actGSizeSplit = gSizeSplitTail;
        }
        uint32_t headSizeSplit = headGSizeSplit / actGSizeSplit;
        // 行数不能超过255
        if (headSizeSplit * actGSizeSplit >= 256) {
            headSizeSplit = (256 - 1) / actGSizeSplit;
        }
        DealBaseBlockVec0(loop, gSizeStart + i * headGSizeSplit, actGSizeSplit,
            (vec0LoopCombineCnt - 1) * dealBN2Num + extraInfo[loop % N_BUFFER].actDealBN2Num, headSizeSplit);
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::AntiquantMatmulResCombine(
    LocalTensor<T> bmmResUb, GlobalTensor<MM_OUT_T> srcGm, uint32_t startRow, uint32_t dealRowCount,
    uint32_t columnCount, uint32_t actualColumnCount, uint32_t combineHeadNum, uint64_t inGmStride)
{
    uint32_t step = gSize * columnCount;
    uint32_t baseOffset = startRow * columnCount;
    uint32_t copySize = dealRowCount * columnCount;

    // if constexpr (SHARED_PREFIX) {
    //     if (calcSysPrefixFlag) {
    //         baseOffset += bIdx * gSize * msdIterNum * columnCount;
    //     }
    // }

    T scale = 1;
    uint32_t offset = baseOffset;
    for (uint32_t i = 0; i < msdIterNum; i++) {
        LocalTensor<MM_OUT_T> tmpCInt = inputQue1.AllocTensor<MM_OUT_T>();
        for (uint32_t j = 0; j < combineHeadNum; j++) {
            DataCopy(tmpCInt[j * copySize], srcGm[offset + j * inGmStride], copySize); // offset = i * step + baseOffset
        }
        inputQue1.template EnQue(tmpCInt);

        tmpCInt = inputQue1.DeQue<MM_OUT_T>();
        if (i == 0) {
            Cast(bmmResUb, tmpCInt, AscendC::RoundMode::CAST_NONE, combineHeadNum * copySize);
        } else {
            LocalTensor<T> tmpCFp;
            tmpCFp = tmpCInt.template ReinterpretCast<T>();
            tmpCFp.SetSize(tmpCInt.GetSize());
            Cast(tmpCFp, tmpCInt, AscendC::RoundMode::CAST_NONE, combineHeadNum * copySize);
            pipe_barrier(PIPE_V);
            Muls(tmpCFp, tmpCFp, scale, combineHeadNum * copySize);
            pipe_barrier(PIPE_V);
            Add(bmmResUb, bmmResUb, tmpCFp, combineHeadNum * copySize);
        }
        inputQue1.FreeTensor(tmpCInt);

        offset += step;
        scale = scale / antiquantExpandCoeff;
    }
    pipe_barrier(PIPE_V);

    // muls 1/antiqCoeff1
    Muls(bmmResUb, bmmResUb, antiqCoeff2, combineHeadNum * copySize);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::CopyMask(
    LocalTensor<bool> maskUb, uint64_t offset, uint32_t attenMaskSizeAlign, uint32_t actualColumnCount)
{
    if (actualColumnCount % 32 == 0) {
        DataCopy(maskUb, attenMaskBoolGm[offset], attenMaskSizeAlign);
    } else {
        uint32_t typeElementSize = BYTE_BLOCK / sizeof(bool);
        DataCopyExtParams intriParams;
        intriParams.blockLen = actualColumnCount * sizeof(bool);
        intriParams.blockCount = 1;
        intriParams.dstStride = (attenMaskSizeAlign - actualColumnCount) / typeElementSize;
        intriParams.srcStride = 0;
        DataCopyPadExtParams<bool> padParams;
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.rightPadding = (attenMaskSizeAlign - actualColumnCount) % typeElementSize;
        padParams.paddingValue = 0;
        DataCopyPad(maskUb, attenMaskBoolGm[offset], intriParams, padParams);
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::CopyPseShift(
    LocalTensor<pseShiftType> pseShiftUb, uint64_t pseShiftOffset, uint32_t startRow,
    uint32_t rowCount, uint32_t pseMaskSizeAlign, uint32_t actualColumnCount)
{
    if (actualColumnCount % 16 == 0) {
        for (uint32_t i = 0; i < rowCount; ++i) {
            DataCopy(pseShiftUb[i * pseMaskSizeAlign],
                     pseShiftGm[pseShiftOffset + startRow * pseShiftS + i * pseShiftS], pseMaskSizeAlign);
        }
    } else {
        uint32_t typeElementSize = BYTE_BLOCK / sizeof(pseShiftType);
        DataCopyExtParams intriParams;
        intriParams.blockLen = actualColumnCount * sizeof(pseShiftType);
        intriParams.blockCount = 1;
        intriParams.dstStride = (pseMaskSizeAlign - actualColumnCount) / typeElementSize;
        intriParams.srcStride = 0;
        DataCopyPadExtParams<pseShiftType> padParams;
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.rightPadding = (pseMaskSizeAlign - actualColumnCount) % typeElementSize;
        padParams.paddingValue = 0;
        for (uint32_t i = 0; i < rowCount; ++i) {
            DataCopyPad(pseShiftUb[i * pseMaskSizeAlign],
                        pseShiftGm[pseShiftOffset + startRow * pseShiftS + i * pseShiftS], intriParams, padParams);
        }
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::ElewiseCompute(
    uint32_t loop, LocalTensor<T> &mmResUb, TBuf<> &tmpBuf, uint32_t startRow, uint32_t dealRowCount,
    uint32_t columnCount, uint32_t actualColumnCount, uint32_t combineHeadStart, uint32_t combineHeadNum)
{
    BufferInfo& info = extraInfo[loop % (N_BUFFER)];
    Muls(mmResUb, mmResUb, static_cast<T>(tilingData->baseParams.scaleValue), combineHeadNum * dealRowCount * columnCount);
    pipe_barrier(PIPE_V);

    // pse shift mask
    if (pseShiftFlag) {
        LocalTensor<pseShiftType> pseShiftUb = inputQue1.AllocTensor<pseShiftType>();
        pseMaskSizeAlign = Align(actualColumnCount, 16U);
        pseShiftUb.SetSize(combineHeadNum * dealRowCount * pseMaskSizeAlign);
        //(B,Q_N = Kv_N * G,1,Kv_s) (B, Kv_N, G, kv_S) G 
        uint32_t curBN2Idx = info.bIdx * kvHeadNum + info.n2Idx + combineHeadStart;
        
        for (uint32_t i = 0; i < combineHeadNum; i++) {
            uint32_t curN2Idx = (curBN2Idx + i) % kvHeadNum;
            uint32_t curBIdx = (curBN2Idx + i) / kvHeadNum;
            uint64_t pseShiftOffset = 0;
            if (pseShiftB == 1) {
                pseShiftOffset = curN2Idx * gSize * pseShiftS;
            } else {
                pseShiftOffset = curBIdx * qHeadNum * pseShiftS + curN2Idx * gSize * pseShiftS;
            }
            CopyPseShift(pseShiftUb[i * dealRowCount * pseMaskSizeAlign], pseShiftOffset + kvPaddingBeginOffset, startRow, dealRowCount, pseMaskSizeAlign, actualColumnCount);
        }

        inputQue1.EnQue(pseShiftUb);
        
        inputQue1.DeQue<pseShiftType>();

        LocalTensor<float> pseShiftUbFloat = tmpBuf.Get<float>();
        
        for (uint32_t i = 0; i < combineHeadNum * dealRowCount; ++i) {
            uint32_t pseShiftUbIdx = i % (pseShiftB * kvHeadNum);
            Cast(pseShiftUbFloat[i * columnCount], pseShiftUb[i * pseMaskSizeAlign], AscendC::RoundMode::CAST_NONE,
                pseMaskSizeAlign);
        }
        inputQue1.FreeTensor(pseShiftUb);
        pipe_barrier(PIPE_V);
        Add(mmResUb, mmResUb, pseShiftUbFloat, combineHeadNum * dealRowCount * columnCount);
        pipe_barrier(PIPE_V);
    }

    // attenMask
    if (attenMaskFlag == 1) {
        LocalTensor<bool> attenMaskUb = inputQue2.AllocTensor<bool>();
        uint32_t attenMaskSizeAlign = Align(actualColumnCount, 32U);
        attenMaskUb.SetSize(combineHeadNum * dealRowCount * attenMaskSizeAlign);

        uint32_t curBN2Idx = info.bIdx * kvHeadNum + info.n2Idx + combineHeadStart;
        for (uint32_t i = 0; i < combineHeadNum; i++) {
            uint32_t curBIdx = (curBN2Idx + i) / kvHeadNum;
            CopyMask(attenMaskUb[i * dealRowCount * attenMaskSizeAlign], curBIdx * attenMaskSize + kvPaddingBeginOffset,
                attenMaskSizeAlign, actualColumnCount);
        }
        inputQue2.template EnQue(attenMaskUb);
        inputQue2.DeQue<bool>();
        for (uint32_t i = 0; i < combineHeadNum; i++) {
            for (int j = 1; j < dealRowCount; j++) {
                DataCopy(attenMaskUb[(i * dealRowCount + j) * attenMaskSizeAlign],
                    attenMaskUb[i * dealRowCount * attenMaskSizeAlign], attenMaskSizeAlign);
            }
        }
        pipe_barrier(PIPE_V);

        LocalTensor<uint8_t> ubWorkSpace = tmpBuf.Get<uint8_t>();
        SelectWithBytesMaskShapeInfo selectWithBytesMaskShapeInfo;
        selectWithBytesMaskShapeInfo.firstAxis = combineHeadNum * dealRowCount;
        selectWithBytesMaskShapeInfo.srcLastAxis = columnCount;
        selectWithBytesMaskShapeInfo.maskLastAxis = attenMaskSizeAlign;
        attenMaskUb.SetSize(combineHeadNum * dealRowCount * attenMaskSizeAlign); // Select接口要求mask size与参数匹配
        mmResUb.SetSize(combineHeadNum * dealRowCount * columnCount);            // Select接口要求src size与参数匹配
        SelectWithBytesMask(mmResUb, mmResUb, BOOL_ATTEN_MASK_SCALAR_VALUE, attenMaskUb, ubWorkSpace,
                            selectWithBytesMaskShapeInfo);
        mmResUb.SetSize(BUFFER_SIZE_BYTE_32K / sizeof(T)); // mmResUb Size复原,mask不用复原,与原来一致
        inputQue2.FreeTensor(attenMaskUb);

        pipe_barrier(PIPE_V);
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::SoftmaxFlashV2Compute(uint32_t loop,
    LocalTensor<T> &mmResUb, LocalTensor<uint8_t> &softmaxTmpUb, uint32_t startRow, uint32_t dealRowCount,
    uint32_t columnCount, uint32_t actualColumnCount, uint32_t combineHeadStart, uint32_t combineHeadNum)
{
    // SoftMaxShapeInfo srcShape{combineHeadNum * dealRowCount, columnCount, combineHeadNum * dealRowCount, actualColumnCount};
    // SoftMax<T>(mmResUb, mmResUb, softmaxTmpUb, tilingData->softmaxFlashTilingData, srcShape);
    // // LocalTensor<T> tmpUb = softmaxTmpUb.template ReinterpretCast<T>();
    // // LocalTensor<T> softmaxSumUb = tmpUb[0];
    // // LocalTensor<T> softmaxMaxUb = tmpUb[combineHeadNum * dealRowCount * BLOCK_ELEMENT_NUM];
    // // LocalTensor<T> softmaxExpUb = tmpUb[combineHeadNum * dealRowCount * BLOCK_ELEMENT_NUM * 2];
    // // Duplicate(softmaxMaxUb, SOFTMAX_MIN_NUM, combineHeadNum * dealRowCount * 32 / sizeof(T));
    // // Duplicate(softmaxSumUb, FLOAT_ZERO, combineHeadNum * dealRowCount * 32 / sizeof(T));
    // // pipe_barrier(PIPE_V);
    // // SoftmaxFlash<T, true>(mmResUb, softmaxSumUb, softmaxMaxUb,
    // //   mmResUb, softmaxExpUb, softmaxSumUb, softmaxMaxUb,
    // //   tilingData->softmaxFlashTilingData, true, srcShape);

    LocalTensor<T> softmaxMaxUb = softmaxTmpUb.template ReinterpretCast<T>();
    LocalTensor<T> softmaxExpUb = softmaxMaxUb[combineHeadNum * dealRowCount * BLOCK_ELEMENT_NUM];
    LocalTensor<uint8_t> sharedTmpBuffer = softmaxTmpUb[2 * combineHeadNum * dealRowCount * BLOCK_ELEMENT_NUM * sizeof(T)];

    SoftMaxShapeInfo srcShape{combineHeadNum * dealRowCount, columnCount, combineHeadNum * dealRowCount, actualColumnCount};
    SoftMaxTiling newTiling =
        SoftMaxFlashV2TilingFunc(srcShape, sizeof(T), sizeof(T), sharedTmpBuffer.GetSize(), false, false);

    LocalTensor<T> softmaxSumUb = outputQue1.template AllocTensor<T>();
    LocalTensor<T> inSumTensor = softmaxSumUb;
    LocalTensor<T> inMaxTensor = softmaxMaxUb;
    SoftmaxFlashV2<T, false, false, false, false, IFA_SOFTMAX_FLASHV2_CFG>(
        mmResUb, softmaxSumUb, softmaxMaxUb, mmResUb, softmaxExpUb,
        inSumTensor, inMaxTensor, softmaxTmpUb, newTiling, srcShape);

    outputQue1.template EnQue(softmaxSumUb);
    outputQue1.template DeQue<T>();
    DataCopyParams repeatParams;
    repeatParams.blockCount = combineHeadNum;
    repeatParams.dstStride = gSize - dealRowCount;
    repeatParams.blockLen = dealRowCount;
    repeatParams.srcStride = 0;
    uint64_t softmaxSumOutOffset = (loop % (N_BUFFER)) * dealBN2Num * gSize * BLOCK_ELEMENT_NUM + (combineHeadStart * gSize + startRow) * BLOCK_ELEMENT_NUM;
    DataCopy(softmaxSumGm[softmaxSumOutOffset], softmaxSumUb, repeatParams);
    outputQue1.FreeTensor(softmaxSumUb);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::AntiquantSoftmaxResPreProcess(
    GlobalTensor<KV_T> dstGm, LocalTensor<T> srcUb, LocalTensor<T> tmpAFloorUb, uint32_t startRow,
    uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount, uint32_t combineHeadNum, uint64_t outGmStride)
{
    uint32_t step = gSize * columnCount;
    uint32_t baseOffset = startRow * columnCount;
    uint32_t calcSize = dealRowCount * columnCount;

    Muls(srcUb, srcUb, antiqCoeff1, combineHeadNum * calcSize);
    pipe_barrier(PIPE_V);

    for (uint32_t i = 0; i < msdIterNum; i++) {
        AntiquantAIterExpand(dstGm, srcUb, tmpAFloorUb, calcSize, (i == 0 ? true : false), step * i + baseOffset,
            combineHeadNum, outGmStride);
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::DealAntiqBmm1ResBaseBlock(
    uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t combineHeadStart, uint32_t combineHeadNum)
{
    BufferInfo& info = extraInfo[loop % (N_BUFFER)];
    LocalTensor<T> mmResUb = tmpBuff1.Get<T>();
    uint64_t mmResInOffset = (loop % (N_BUFFER)) * mmResUbSize +
        combineHeadStart * msdIterNum * gSize * singleProcessSInnerSizeAlign;
    AntiquantMatmulResCombine(mmResUb, mm1ResGm[mmResInOffset],
        gStart, dealGSize, singleProcessSInnerSizeAlign, singleProcessSInnerSize,
        combineHeadNum, msdIterNum * gSize * singleProcessSInnerSizeAlign);
    pipe_barrier(PIPE_V);

    {
        LocalTensor<T> aMax = inputQue1.AllocTensor<T>(); // 8K+256B即可
        DataCopyParams repeatParams;
        repeatParams.blockCount = combineHeadNum;
        repeatParams.dstStride = 0;
        repeatParams.blockLen = dealGSize;
        repeatParams.srcStride = gSize - dealGSize;
        uint64_t aMaxBmm1InOffset = (loop % (N_BUFFER)) * dealBN2Num * gSize * BLOCK_ELEMENT_NUM + (combineHeadStart * gSize + gStart) * BLOCK_ELEMENT_NUM;
        DataCopy(aMax, aMaxBmm1Gm[aMaxBmm1InOffset], repeatParams);
        inputQue1.template EnQue(aMax);
    }
    LocalTensor<T> aMax = inputQue1.DeQue<T>();
    RowMuls(mmResUb, mmResUb, aMax, combineHeadNum * dealGSize, singleProcessSInnerSizeAlign, singleProcessSInnerSize);
    inputQue1.FreeTensor(aMax);

    pipe_barrier(PIPE_V);
    // mul scalar and mask
    ElewiseCompute(loop, mmResUb, tmpBuff2, gStart, dealGSize, singleProcessSInnerSizeAlign, singleProcessSInnerSize, combineHeadStart, combineHeadNum);
    LocalTensor<T> tmpAFloorUb = tmpBuff2.Get<T>();
    LocalTensor<uint8_t> softmaxTmpUb = tmpAFloorUb.template ReinterpretCast<uint8_t>();
    SoftmaxFlashV2Compute(loop, mmResUb, softmaxTmpUb, gStart, dealGSize, singleProcessSInnerSizeAlign, singleProcessSInnerSize, combineHeadStart, combineHeadNum);
    pipe_barrier(PIPE_V);

    uint64_t vec1ResOutOffset = (loop % (N_BUFFER)) * mmResUbSize + combineHeadStart * msdIterNum * gSize * singleProcessSInnerSizeAlign;
    AntiquantSoftmaxResPreProcess(vec1ResGm[vec1ResOutOffset], mmResUb, tmpAFloorUb,
        gStart, dealGSize, singleProcessSInnerSizeAlign, singleProcessSInnerSize,
        combineHeadNum, msdIterNum * gSize * singleProcessSInnerSizeAlign);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::DealBmm1ResBaseBlock(
    uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t combineHeadStart, uint32_t combineHeadNum)
{
    // gStart: 处理单个head内的起始行
    // dealGSize: 单个head内需要处理的行数
    // combineHeadStart: 已经处理完head数
    // combineHeadNum: 该次合并处理的head数
    BufferInfo& info = extraInfo[loop % (N_BUFFER)];
    uint32_t computeSize = dealGSize * singleProcessSInnerSizeAlign; // 单个head的计算元素数
    uint32_t inOutGmStride = gSize * singleProcessSInnerSizeAlign; // 相邻head间stride
    LocalTensor<T> mmResUb = tmpBuff1.Get<T>();
    uint64_t inOutGmOffset = (loop % (N_BUFFER)) * mmResUbSize +
        combineHeadStart * inOutGmStride + gStart * singleProcessSInnerSizeAlign;
    size_t batchBase = 0;

    LocalTensor<MM_OUT_T> tmpMmResUb = inputQue1.AllocTensor<MM_OUT_T>();
    for (uint32_t i = 0; i < combineHeadNum; i++) {
        DataCopy(tmpMmResUb[i * computeSize], mm1ResGm[inOutGmOffset + batchBase + i * inOutGmStride], computeSize);
    }
    inputQue1.EnQue(tmpMmResUb);
    inputQue1.DeQue<MM_OUT_T>();
    DataCopy(mmResUb, tmpMmResUb, combineHeadNum * computeSize);
    inputQue1.FreeTensor(tmpMmResUb);
    pipe_barrier(PIPE_V);
    // mul scalar and mask
    ElewiseCompute(loop, mmResUb, tmpBuff2, gStart, dealGSize, singleProcessSInnerSizeAlign, singleProcessSInnerSize, combineHeadStart, combineHeadNum);
    LocalTensor<T> tmpAFloorUb = tmpBuff2.Get<T>();
    LocalTensor<uint8_t> softmaxTmpUb = tmpAFloorUb.template ReinterpretCast<uint8_t>();
    SoftmaxFlashV2Compute(loop, mmResUb, softmaxTmpUb, gStart, dealGSize, singleProcessSInnerSizeAlign, singleProcessSInnerSize, combineHeadStart, combineHeadNum);
    pipe_barrier(PIPE_V);

    LocalTensor<KV_T> tmpMMResCastTensor = outputQue1.AllocTensor<KV_T>();
    Cast(tmpMMResCastTensor, mmResUb, AscendC::RoundMode::CAST_ROUND, combineHeadNum * computeSize);
    outputQue1.EnQue(tmpMMResCastTensor);
    outputQue1.DeQue<KV_T>();
    for (uint32_t i = 0; i < combineHeadNum; i++) {
        DataCopy(vec1ResGm[inOutGmOffset + batchBase + i * inOutGmStride], tmpMMResCastTensor[i * computeSize], computeSize);
    }
    outputQue1.FreeTensor(tmpMMResCastTensor);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::DealAntiquantParamsPerToken(BufferInfo& info,
    GlobalTensor<ANTIQ_PARAMS_T> srcGm, LocalTensor<ANTIQ_PARAMS_T>& dstUb, LocalTensor<ANTIQ_PARAMS_T> srcUb, 
    uint32_t dealGSize, uint32_t combineHeadStart, uint32_t combineHeadNum,
    uint32_t columnCount, uint32_t actualColumnCount, ANTIQ_PARAMS_PROC_MODE mode)
{
    // copy in antiquant params and mul
    LocalTensor<ANTIQ_PARAMS_T> antiqParamsUb = inputQue1.AllocTensor<ANTIQ_PARAMS_T>();
 
    DataCopyExtParams copyInParams;
    DataCopyPadExtParams<ANTIQ_PARAMS_T> copyInPadParams;
    copyInParams.blockCount = 1;
    copyInParams.blockLen = actualColumnCount * sizeof(ANTIQ_PARAMS_T);
    copyInParams.srcStride = 0;
    copyInParams.dstStride = 0;
    copyInPadParams.isPad = true;
    copyInPadParams.leftPadding = 0;
    copyInPadParams.rightPadding = (columnCount - actualColumnCount) % BLOCK_ELEMENT_NUM;
    copyInPadParams.paddingValue = 0;
 
    uint32_t curBN2Idx = info.bIdx * kvHeadNum + info.n2Idx + combineHeadStart;
    uint32_t curBIdx = curBN2Idx / kvHeadNum;
    uint32_t curN2Idx = curBN2Idx % kvHeadNum;
    uint32_t oldBIdx = curBIdx;
    uint32_t oldN2Idx = curN2Idx;
    for (uint32_t i = 0; i < combineHeadNum; i++) {
        uint64_t offsetUbOffset = i * columnCount;
        bool changeBNIdx = curBIdx != oldBIdx; // 换B
        // 开启actual_seqlen时，actualColumnCount不等于参数的s2，所以用antiqSeqSize来计算offset
        uint64_t curAntiqParamOffset = curBIdx * antiqSeqSize;
        if (antiquantPerHeadFlag) {
            changeBNIdx = curBIdx != oldBIdx || curN2Idx != oldN2Idx; // 换B或换N
            curAntiqParamOffset = curBIdx * kvHeadNum * antiqSeqSize + curN2Idx * antiqSeqSize;
        }
 
        // 首次、N2Idx改变、BIdx改变时需要从GM拷贝; 否则直接拷贝上一份参数
        if (i == 0 || changeBNIdx) {
            oldBIdx = curBIdx;
            oldN2Idx = curN2Idx;
            DataCopyPad(antiqParamsUb[offsetUbOffset], srcGm[curAntiqParamOffset + kvPaddingBeginOffset], copyInParams, copyInPadParams);
            inputQue1.template EnQue(antiqParamsUb);
            inputQue1.template DeQue<ANTIQ_PARAMS_T>();
        } else {
            // ub to ub, 复制前一行
            DataCopy(antiqParamsUb[offsetUbOffset], antiqParamsUb[offsetUbOffset - columnCount], columnCount);
            pipe_barrier(PIPE_V);
        }
 
        uint64_t resOffset = i * dealGSize * columnCount;
        if (mode == ANTIQ_PARAMS_PROC_MODE::VecMulMat) {
            // 原始srcUb为(n`,g`,col), antiqParams * srcUb = (1,col) * (g`,col) = (g`, col)
            VecMulMat(dstUb[resOffset], antiqParamsUb[offsetUbOffset], srcUb[resOffset], dealGSize, columnCount, actualColumnCount);
        } else if (mode == ANTIQ_PARAMS_PROC_MODE::VecMulBlkMat) {
            // 原始qRowSum为(n`,g`,8), antiqParams * qRowSum = (1,col) * (g`,8) = (g`, col)
            VecMulBlkMat(dstUb[resOffset], antiqParamsUb[offsetUbOffset], srcUb[i * dealGSize * BLOCK_ELEMENT_NUM], dealGSize, columnCount, actualColumnCount);
        }
 
        curBN2Idx += 1;
        curBIdx = curBN2Idx / kvHeadNum;
        curN2Idx = curBN2Idx % kvHeadNum;
    }
    inputQue1.FreeTensor(antiqParamsUb);
    pipe_barrier(PIPE_V);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::DealAntiqBmm1ResBaseBlockPerToken(
    uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t combineHeadStart, uint32_t combineHeadNum)
{
    BufferInfo& info = extraInfo[loop % N_BUFFER];

    LocalTensor<T> mmResUb = tmpBuff1.Get<T>();
    uint64_t mmResInOffset = (loop % N_BUFFER) * mmResUbSize + combineHeadStart * msdIterNum * gSize * singleProcessSInnerSizeAlign;
    // [S1+S2*(1/254)]*(1/127)
    AntiquantMatmulResCombine(mmResUb, mm1ResGm[mmResInOffset], gStart, dealGSize, singleProcessSInnerSizeAlign, singleProcessSInnerSize,
        combineHeadNum, msdIterNum * gSize * singleProcessSInnerSizeAlign);
    pipe_barrier(PIPE_V);
 
    // copyIn aMax && S*aMax
    DataCopyParams aRowReduceCopyParams;
    aRowReduceCopyParams.blockCount = combineHeadNum;
    aRowReduceCopyParams.blockLen = dealGSize;
    aRowReduceCopyParams.srcStride = gSize - dealGSize;
    aRowReduceCopyParams.dstStride = 0;
    uint64_t aRowReduceInBaseOffset = (loop % N_BUFFER) * dealBN2Num * gSize * BLOCK_ELEMENT_NUM + combineHeadStart * gSize * BLOCK_ELEMENT_NUM;
    uint64_t aRowReduceInOffset = aRowReduceInBaseOffset + gStart * BLOCK_ELEMENT_NUM;

    // S*aMax + C*offsetK
    if (antiqOffsetExistFlag) {
        LocalTensor<T> tmpOffset = tmpBuff2.Get<T>();
        // copyIn aRowsum: (n`,g`,8)
        LocalTensor<T> aRowSum = inputQue2.AllocTensor<T>();
        DataCopy(aRowSum, qRowSumGm[aRowReduceInOffset], aRowReduceCopyParams);
        inputQue2.template EnQue(aRowSum);
        inputQue2.template DeQue<T>();
        // copyIn keyAntiqOffset &&  qRowSum * keyAntiqOffset, output: (n`,g`,S)
        DealAntiquantParamsPerToken(info, keyAntiqOffsetGm, tmpOffset, aRowSum, dealGSize, combineHeadStart, combineHeadNum,
            singleProcessSInnerSizeAlign, singleProcessSInnerSize, ANTIQ_PARAMS_PROC_MODE::VecMulBlkMat);
        inputQue2.FreeTensor(aRowSum);

        // S * Amax = (n`,g`,S) * (n`,g`,8)
        LocalTensor<T> aMax = inputQue2.AllocTensor<T>();
        DataCopy(aMax, aMaxBmm1Gm[aRowReduceInOffset], aRowReduceCopyParams);
        inputQue2.template EnQue(aMax);
        inputQue2.template DeQue<T>();
        RowMuls(mmResUb, mmResUb, aMax, combineHeadNum * dealGSize, singleProcessSInnerSizeAlign, singleProcessSInnerSize);
        pipe_barrier(PIPE_V);
        inputQue2.FreeTensor(aMax);
        // S * Amax + qRowSum * keyAntiqOffset = (n`,g`,S) + (n`,g`,S)
        Add(mmResUb, mmResUb, tmpOffset, combineHeadNum * dealGSize * singleProcessSInnerSizeAlign);
        pipe_barrier(PIPE_V);
    } else {
        // S * Amax = (n`,g`,S) * (n`,g`,8)
        LocalTensor<T> aMax = inputQue2.AllocTensor<T>();
        DataCopy(aMax, aMaxBmm1Gm[aRowReduceInOffset], aRowReduceCopyParams);
        inputQue2.template EnQue(aMax);
        inputQue2.template DeQue<T>();
        RowMuls(mmResUb, mmResUb, aMax, combineHeadNum * dealGSize, singleProcessSInnerSizeAlign, singleProcessSInnerSize);
        pipe_barrier(PIPE_V);
        inputQue2.FreeTensor(aMax);
    }

    // copyIn ScaleK && S*ScaleK, output: (n`,g`,S)
    DealAntiquantParamsPerToken(info, keyAntiqScaleGm, mmResUb, mmResUb, dealGSize, combineHeadStart, combineHeadNum,
        singleProcessSInnerSizeAlign, singleProcessSInnerSize, ANTIQ_PARAMS_PROC_MODE::VecMulMat);

    // elewise compute && softmax
    ElewiseCompute(loop, mmResUb, tmpBuff2, gStart, dealGSize, singleProcessSInnerSizeAlign, singleProcessSInnerSize, combineHeadStart, combineHeadNum);
    LocalTensor<T> tmpAFloorUb = tmpBuff2.Get<T>();
    LocalTensor<uint8_t> softmaxTmpUb = tmpAFloorUb.template ReinterpretCast<uint8_t>();
    SoftmaxFlashV2Compute(loop, mmResUb, softmaxTmpUb, gStart, dealGSize, singleProcessSInnerSizeAlign, singleProcessSInnerSize, combineHeadStart, combineHeadNum);
    pipe_barrier(PIPE_V);

    // softmaxResPreProcess
    // copyIn scaleV && A` = A * scaleV, output: (n`,g`,S)
    DealAntiquantParamsPerToken(info, valueAntiqScaleGm, mmResUb, mmResUb, dealGSize, combineHeadStart, combineHeadNum,
        singleProcessSInnerSizeAlign, singleProcessSInnerSize, ANTIQ_PARAMS_PROC_MODE::VecMulMat);

    if (antiqOffsetExistFlag) {
        uint64_t dealRowCount = combineHeadNum * dealGSize;
        // Adds 0 暂存A`
        Adds(tmpAFloorUb, mmResUb, (T)0, dealRowCount * singleProcessSInnerSizeAlign); // mmResUb need to be stored
        pipe_barrier(PIPE_V);
        // copyIn OffsetV && A` x offsetV, output: (n`,g`,S)
        DealAntiquantParamsPerToken(info, valueAntiqOffsetGm, tmpAFloorUb, tmpAFloorUb, dealGSize, combineHeadStart, combineHeadNum,
            singleProcessSInnerSizeAlign, singleProcessSInnerSize, ANTIQ_PARAMS_PROC_MODE::VecMulMat);
        // rowSum = A` · offsetV
        LocalTensor<T> tmpRowSumUb = tmpBuff3.Get<T>();
        RowSumForLongColumnCount(tmpRowSumUb, tmpAFloorUb, dealRowCount, singleProcessSInnerSizeAlign, singleProcessSInnerSize);
        pipe_barrier(PIPE_V);
        // brcb
        LocalTensor<T> softmaxResRowSumUb = outputQue1.template AllocTensor<T>();
        Brcb(softmaxResRowSumUb, tmpRowSumUb, (dealRowCount + 7) / 8, {1, 8});
        // copyOut softmaxResRowsum
        outputQue1.template EnQue(softmaxResRowSumUb);
        outputQue1.template DeQue<T>();
        DataCopyParams copyOutParams;
        copyOutParams.blockCount = combineHeadNum;
        copyOutParams.blockLen = dealGSize;
        copyOutParams.srcStride = 0;
        copyOutParams.dstStride = gSize - dealGSize;
        // 由于处理了多个N，UB无法常驻，需要搬到GM
        DataCopy(softmaxResRowSumGm[aRowReduceInOffset], softmaxResRowSumUb, copyOutParams);
        outputQue1.FreeTensor(softmaxResRowSumUb);
    }

    // softmaxRes预处理
    uint64_t vec1ResOutOffset = (loop % N_BUFFER) * mmResUbSize + combineHeadStart * msdIterNum * gSize * singleProcessSInnerSizeAlign;
    tmpAFloorUb = tmpBuff2.Get<T>();
    AntiquantMatmulPreProcess(vec1ResGm[vec1ResOutOffset], softmaxResAMaxBmm2Gm[aRowReduceInBaseOffset],
        mmResUb, tmpAFloorUb, gStart, dealGSize, singleProcessSInnerSizeAlign, singleProcessSInnerSize, combineHeadNum, msdIterNum * gSize * singleProcessSInnerSizeAlign);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::DealBaseBlockVec1(
    uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t dealHeadSize, uint32_t headSizeSplit)
{
    // gStart: 处理单个head内的起始行
    // dealGSize: 单个head内需要处理的行数
    // dealHeadSize: 需要处理的head总个数
    // headSizeSplit: 合并处理的head个数
    uint32_t headLoopTimes = (dealHeadSize + headSizeSplit - 1) / headSizeSplit;
    uint32_t headSizeSplitTail = dealHeadSize - (headLoopTimes - 1) * headSizeSplit;
    for (uint32_t j = 0, actHeadSizeSplit = headSizeSplit; j < headLoopTimes; j++) {
        if (j + 1 == headLoopTimes) {
            actHeadSizeSplit = headSizeSplitTail;
        }
        if constexpr (ANTIQUANT) {
            if constexpr (ANTIQUANT_PER_CHANNEL) {
                DealAntiqBmm1ResBaseBlock(loop, gStart, dealGSize, j * headSizeSplit, actHeadSizeSplit);
            } else if constexpr (ANTIQUANT_PER_TOKEN) {
                DealAntiqBmm1ResBaseBlockPerToken(loop, gStart, dealGSize, j * headSizeSplit, actHeadSizeSplit);
            }
        } else {
            DealBmm1ResBaseBlock(loop, gStart, dealGSize, j * headSizeSplit, actHeadSizeSplit);
        }
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::ProcessVec1(uint32_t loop)
{
    if (gSizeVector == 0) {
        return;
    }

    // 情况1: headGSizeSplit >= gSizeVector 时, gLoopTimes = 1, actGSizeSplit = gSizeSplitTail = gSizeVector
    //   a. headGSizeSplit >= 2 * gSizeVector 时, headSizeSplit >= 2, CombineProcessVec0会将多个head合并处理
    //   b. 2 * gSizeVector > headGSizeSplit >= gSizeVector 时, headSizeSplit = 1, CombineProcessVec0会逐个head处理
    // 情况2: headGSizeSplit < gSizeVector 时, gLoopTimes > 1, gSizeSplitTail < headGSizeSplit
    //   a.对于非尾块, actGSizeSplit = headGSizeSplit, headSizeSplit = 1, CombineProcessVec0会逐个head处理
    //   b.对于尾块, 与情况1类似
    uint32_t headGSizeSplit = BASE_BLOCK_MAX_ELEMENT_NUM / singleProcessSInnerSizeAlign; // 可以处理的最大行数
    uint32_t gLoopTimes = (gSizeVector + headGSizeSplit - 1) / headGSizeSplit;  // 单个head内循环处理次数
    uint32_t gSizeSplitTail = gSizeVector - (gLoopTimes - 1) * headGSizeSplit;  // 单个head尾块
    for (uint32_t i = 0, actGSizeSplit = headGSizeSplit; i < gLoopTimes; i++) {
        if (i + 1 == gLoopTimes) {
            actGSizeSplit = gSizeSplitTail; // 单个head内当前处理的实际行数
        }
        uint32_t headSizeSplit = headGSizeSplit / actGSizeSplit;  // 可以合并处理的head数 dealBN2Num总共需要处理的head数=2 
        // 行数不能超过255
        if (headSizeSplit * actGSizeSplit >= 256) {
            headSizeSplit = (256 - 1) / actGSizeSplit;
        }
        DealBaseBlockVec1(loop, gSizeStart + i * headGSizeSplit, actGSizeSplit, extraInfo[loop % N_BUFFER].actDealBN2Num, headSizeSplit);
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::PostQuant(
    uint64_t perChannelQuantOffset, LocalTensor<T> bmm2ResUb, LocalTensor<int8_t> bmm2ResUbInt8,
    uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    uint32_t copySize = dealRowCount * columnCount;
    if (!isPerChnU8Out) {
        LocalTensor<uint8_t> sharedTempBuffer = tmpBuff2.Get<uint8_t>(); // AscendQuant接口要求sharedTempBuffer不能太小
        AscendQuant(bmm2ResUbInt8, bmm2ResUb, sharedTempBuffer, quantScale2Value, quantOffset2Value, copySize);
    } else {
        if (!isOutQuantTypeBf16) { // fp32
            DataCopyExtParams copyInParams;
            DataCopyPadExtParams<float> copyInPadParams;
            copyInParams.blockCount = dealRowCount;
            copyInParams.blockLen = actualColumnCount * sizeof(float);
            copyInParams.srcStride = 0;
            copyInParams.dstStride = (columnCount - actualColumnCount) / BLOCK_ELEMENT_NUM;

            copyInPadParams.isPad = true;
            copyInPadParams.leftPadding = 0;
            copyInPadParams.rightPadding = (columnCount - actualColumnCount) % BLOCK_ELEMENT_NUM;
            copyInPadParams.paddingValue = 0;
            {
                LocalTensor<float> quantScale2Ub = inputQue1.AllocTensor<float>();
                DataCopyPad(quantScale2Ub, quantScale2Gm[perChannelQuantOffset],
                            copyInParams, copyInPadParams);
                inputQue1.EnQue(quantScale2Ub);
                inputQue1.DeQue<float>();

                Mul(bmm2ResUb, quantScale2Ub, bmm2ResUb, copySize);
                inputQue1.FreeTensor(quantScale2Ub);
                pipe_barrier(PIPE_V);
            }
            if (isQuantOffset2Exist) {
                LocalTensor<float> quantOffset2Ub = inputQue1.AllocTensor<float>();
                DataCopyPad(quantOffset2Ub, quantOffset2Gm[perChannelQuantOffset],
                            copyInParams, copyInPadParams);
                inputQue1.EnQue(quantOffset2Ub);
                inputQue1.DeQue<float>();

                Add(bmm2ResUb, quantOffset2Ub, bmm2ResUb, copySize);
                inputQue1.FreeTensor(quantOffset2Ub);
                pipe_barrier(PIPE_V);
            }
        } else {
            uint32_t typeElementSize = BYTE_BLOCK / sizeof(bfloat16_t);
            DataCopyExtParams copyInParams;
            DataCopyPadExtParams<bfloat16_t> copyInPadParams;
            copyInParams.blockCount = dealRowCount;
            copyInParams.blockLen = actualColumnCount * sizeof(bfloat16_t);
            copyInParams.srcStride = 0;
            copyInParams.dstStride = (columnCount - actualColumnCount) / typeElementSize;

            copyInPadParams.isPad = true;
            copyInPadParams.leftPadding = 0;
            copyInPadParams.rightPadding = (columnCount - actualColumnCount) % typeElementSize;
            copyInPadParams.paddingValue = 0;
            LocalTensor<float> tempCastUb = tmpBuff2.Get<float>(copySize);
            {
                LocalTensor<bfloat16_t> quantScale2Ub = inputQue1.AllocTensor<bfloat16_t>();
                DataCopyPad(quantScale2Ub, quantScale2Bf16Gm[perChannelQuantOffset],
                            copyInParams, copyInPadParams);
                inputQue1.EnQue(quantScale2Ub);
                inputQue1.DeQue<bfloat16_t>();

                Cast(tempCastUb, quantScale2Ub, RoundMode::CAST_NONE, copySize);
                inputQue1.FreeTensor(quantScale2Ub);
                pipe_barrier(PIPE_V);
            }

            Mul(bmm2ResUb, tempCastUb, bmm2ResUb, copySize);
            pipe_barrier(PIPE_V);
            if (isQuantOffset2Exist) {
                LocalTensor<bfloat16_t> quantOffset2Ub = inputQue2.AllocTensor<bfloat16_t>();
                DataCopyPad(quantOffset2Ub, quantOffset2Bf16Gm[perChannelQuantOffset],
                            copyInParams, copyInPadParams);
                inputQue2.EnQue(quantOffset2Ub);
                inputQue2.DeQue<bfloat16_t>();

                Cast(tempCastUb, quantOffset2Ub, RoundMode::CAST_NONE, copySize);
                inputQue2.FreeTensor(quantOffset2Ub);
                pipe_barrier(PIPE_V);

                Add(bmm2ResUb, tempCastUb, bmm2ResUb, copySize);
                pipe_barrier(PIPE_V);
            }
        }
        LocalTensor<half> quantResultHalf = tmpBuff1.Get<half>(copySize);
        Cast(quantResultHalf, bmm2ResUb, RoundMode::CAST_ROUND, copySize);
        pipe_barrier(PIPE_V);

        Cast(bmm2ResUbInt8, quantResultHalf, RoundMode::CAST_ROUND, copySize);
        pipe_barrier(PIPE_V);
    }
}

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenS2FullLoad<IFAT>::Bmm2CastAndCopyOut(
    BufferInfo& info, LocalTensor<T> &bmm2ResUb, uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount,
    uint32_t actualColumnCount, uint32_t combineHeadStart, uint32_t combineHeadNum, uint64_t outStride)
{
    LocalTensor<OUT_T> outTensor = outputQue1.AllocTensor<OUT_T>();
    if constexpr (POST_QUANT) {
        for (uint32_t i = 0; i < combineHeadNum; i++) {
            uint32_t curN2Idx = (info.n2Idx + combineHeadStart + i) % kvHeadNum;
            uint64_t perChannelQuantOffset = curN2Idx * gSize * headDim + startRow * headDim;
            uint32_t offset = i * dealRowCount * columnCount;
            PostQuant(perChannelQuantOffset, bmm2ResUb[offset], outTensor[offset], startRow,
                dealRowCount, columnCount, actualColumnCount);
        }
    } else {
        if constexpr (IsSameType<OUT_T, bfloat16_t>::value) { // bf16 采取四舍六入五成双模式
            Cast(outTensor, bmm2ResUb, AscendC::RoundMode::CAST_RINT, combineHeadNum * dealRowCount * columnCount);
        } else {
            Cast(outTensor, bmm2ResUb, AscendC::RoundMode::CAST_ROUND, combineHeadNum * dealRowCount * columnCount);
        }
    }
    outputQue1.EnQue(outTensor);
    outputQue1.DeQue<OUT_T>();
    uint64_t outGmBaseOffset = info.attenOutOffset + combineHeadStart * outStride + startRow * actualColumnCount;
    for (uint32_t i = 0; i < combineHeadNum; i++) {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = dealRowCount;
        dataCopyParams.blockLen = actualColumnCount * sizeof(OUT_T);
        dataCopyParams.srcStride = (columnCount - actualColumnCount) / (BYTE_BLOCK / sizeof(OUT_T));
        dataCopyParams.dstStride = 0;
        DataCopyPad(attentionOutGm[outGmBaseOffset + i * outStride],
            outTensor[i * dealRowCount * columnCount], dataCopyParams);
    }
    outputQue1.FreeTensor(outTensor);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::DealAntiqBmm2ResBaseBlock(
    uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t combineHeadStart, uint32_t combineHeadNum)
{
    BufferInfo& info = extraInfo[loop % (N_BUFFER)];

    LocalTensor<T> bmm2ResUb = tmpBuff1.Get<T>();
    // mm2
    uint64_t mm2ResInOffset = (loop % (N_BUFFER)) * bmm2ResUbSize +
        combineHeadStart * msdIterNum * gSize * headDimAlign;
    AntiquantMatmulResCombine(bmm2ResUb, mm2ResGm[mm2ResInOffset],
        gStart, dealGSize, headDimAlign, headDim,
        combineHeadNum, msdIterNum * gSize * headDimAlign);
    pipe_barrier(PIPE_V);

    // Div softmaxSum
    LocalTensor<T> softmaxSumUb = inputQue1.AllocTensor<T>();
    DataCopyParams repeatParams;
    repeatParams.blockCount = combineHeadNum;
    repeatParams.dstStride = 0;
    repeatParams.blockLen = dealGSize;
    repeatParams.srcStride = gSize - dealGSize;
    uint64_t softmaxSumInOffset = (loop % (N_BUFFER)) * dealBN2Num * gSize * BLOCK_ELEMENT_NUM + (combineHeadStart * gSize + gStart) * BLOCK_ELEMENT_NUM;
    DataCopy(softmaxSumUb, softmaxSumGm[softmaxSumInOffset], repeatParams);
    inputQue1.template EnQue(softmaxSumUb);
    inputQue1.DeQue<T>();
    RowDivs(bmm2ResUb, bmm2ResUb, softmaxSumUb, combineHeadNum * dealGSize, headDimAlign, headDim);
    inputQue1.FreeTensor(softmaxSumUb);

    if (antiqOffsetExistFlag) {
        // bmm2Res + offsetV
        LocalTensor<T> tmpBufUb = tmpBuff2.Get<T>();
        uint32_t curN2Idx = (info.n2Idx + combineHeadStart) % kvHeadNum;
        uint32_t oldN2Idx = curN2Idx;
        for (uint32_t i = 0; i < combineHeadNum; i++) {
            uint32_t offsetUbOffset = i * headDimAlign;
            uint32_t bmm2ResOffset = i * dealGSize * headDimAlign;
            if ((i == 0) || (curN2Idx != oldN2Idx)) { // 首次、N2Idx改变时需要从GM拷贝; 否则直接拷贝上一份参数
                oldN2Idx = curN2Idx;
                uint32_t curAntiqParamOffset = GetAntiquantParamOffset(curN2Idx);
                LocalTensor<ANTIQ_PARAMS_T> inputUb = inputQue3.AllocTensor<ANTIQ_PARAMS_T>();
                if (antiquantPerHeadFlag || antiquantPerTensorFlag == 1) {
                    Duplicate(inputUb, valueAntiqOffsetGm.GetValue(curAntiqParamOffset), headDim);
                    pipe_barrier(PIPE_V);
                } else {
                    DataCopy(inputUb, valueAntiqOffsetGm[curAntiqParamOffset], headDim);
                    inputQue3.template EnQue(inputUb);

                    inputUb = inputQue3.DeQue<ANTIQ_PARAMS_T>();
                }

                Cast(tmpBufUb[offsetUbOffset], inputUb, RoundMode::CAST_NONE, headDim);
                inputQue3.FreeTensor(inputUb);
            } else {
                DataCopy(tmpBufUb[offsetUbOffset], tmpBufUb[offsetUbOffset - headDimAlign], headDim);
            }
            pipe_barrier(PIPE_V);
            // mul scale
            VecAddMat(bmm2ResUb[bmm2ResOffset], tmpBufUb[offsetUbOffset], bmm2ResUb[bmm2ResOffset],
                dealGSize, headDimAlign, headDim);

            curN2Idx = (curN2Idx + 1) % kvHeadNum;
        }
        pipe_barrier(PIPE_V);
    }

    // 逐个Head执行Query*scale
    LocalTensor<T> tmpBufUb = tmpBuff2.Get<T>();
    uint32_t curN2Idx = (info.n2Idx + combineHeadStart) % kvHeadNum;
    uint32_t oldN2Idx = curN2Idx;
    for (uint32_t i = 0; i < combineHeadNum; i++) {
        uint32_t scaleUbOffset = i * headDimAlign;
        uint32_t bmm2ResOffset = i * dealGSize * headDimAlign;
        if ((i == 0) || (curN2Idx != oldN2Idx)) { // 首次、N2Idx改变时需要从GM拷贝; 否则直接拷贝上一份参数
            oldN2Idx = curN2Idx;
            uint32_t curAntiqParamOffset = GetAntiquantParamOffset(curN2Idx);
            LocalTensor<ANTIQ_PARAMS_T> inputUb = inputQue3.AllocTensor<ANTIQ_PARAMS_T>();
            if (antiquantPerHeadFlag || antiquantPerTensorFlag == 1) {
                Duplicate(inputUb, valueAntiqScaleGm.GetValue(curAntiqParamOffset), headDim);
                pipe_barrier(PIPE_V);
            } else {
                DataCopy(inputUb, valueAntiqScaleGm[curAntiqParamOffset], headDim);
                inputQue3.template EnQue(inputUb);

                inputUb = inputQue3.DeQue<ANTIQ_PARAMS_T>();
            }

            Cast(tmpBufUb[scaleUbOffset], inputUb, RoundMode::CAST_NONE, headDim);
            inputQue3.FreeTensor(inputUb);
        } else {
            DataCopy(tmpBufUb[scaleUbOffset], tmpBufUb[scaleUbOffset - headDimAlign], headDim);
        }
        pipe_barrier(PIPE_V);
        // mul scale
        VecMulMat(bmm2ResUb[bmm2ResOffset], tmpBufUb[scaleUbOffset], bmm2ResUb[bmm2ResOffset],
            dealGSize, headDimAlign, headDim);

        curN2Idx = (curN2Idx + 1) % kvHeadNum;
    }
    pipe_barrier(PIPE_V);

    Bmm2CastAndCopyOut(info, bmm2ResUb, gStart, dealGSize, headDimAlign, headDim, combineHeadStart, combineHeadNum, gSize * headDim);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::DealBmm2ResBaseBlock(
    uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t combineHeadStart, uint32_t combineHeadNum)
{
    BufferInfo& info = extraInfo[loop % (N_BUFFER)];
    uint32_t computeSize = dealGSize * headDimAlign;
    uint32_t inOutGmStride = gSize * headDimAlign;
    LocalTensor<T> bmm2ResUb = tmpBuff1.Get<T>();
    bmm2ResUb.SetSize(combineHeadNum * computeSize);
    size_t batchBase = 0;
    // mm2resGm -> mm2resUb
    uint64_t mm2ResInOffset = (loop % (N_BUFFER)) * bmm2ResUbSize + combineHeadStart * inOutGmStride + gStart * headDimAlign;
    LocalTensor<MM_OUT_T> tmpBmm2ResUb = inputQue1.AllocTensor<MM_OUT_T>();
    for (uint32_t i = 0; i < combineHeadNum; i++) {
        DataCopy(tmpBmm2ResUb[i * computeSize], mm2ResGm[mm2ResInOffset + batchBase + i * inOutGmStride], computeSize);
    }
    inputQue1.EnQue(tmpBmm2ResUb);
    inputQue1.DeQue<MM_OUT_T>();
    DataCopy(bmm2ResUb, tmpBmm2ResUb, combineHeadNum * computeSize);
    inputQue1.FreeTensor(tmpBmm2ResUb);
    pipe_barrier(PIPE_V);

    // Div softmaxSum
    LocalTensor<T> softmaxSumUb = inputQue1.AllocTensor<T>();
    DataCopyParams repeatParams;
    repeatParams.blockCount = combineHeadNum;
    repeatParams.dstStride = 0;
    repeatParams.blockLen = dealGSize;
    repeatParams.srcStride = gSize - dealGSize;
    uint64_t softmaxSumInOffset = (loop % (N_BUFFER)) * dealBN2Num * gSize * BLOCK_ELEMENT_NUM + (combineHeadStart * gSize + gStart) * BLOCK_ELEMENT_NUM;
    DataCopy(softmaxSumUb, softmaxSumGm[softmaxSumInOffset], repeatParams);
    inputQue1.template EnQue(softmaxSumUb);
    inputQue1.DeQue<T>();
    RowDivs(bmm2ResUb, bmm2ResUb, softmaxSumUb, combineHeadNum * dealGSize, headDimAlign, headDim);
    inputQue1.FreeTensor(softmaxSumUb);
    pipe_barrier(PIPE_V);

    Bmm2CastAndCopyOut(info, bmm2ResUb, gStart, dealGSize, headDimAlign, headDim, combineHeadStart, combineHeadNum, gSize * headDim);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::DealAntiqBmm2ResBaseBlockPerToken(
    uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t combineHeadStart, uint32_t combineHeadNum)
{
    BufferInfo& info = extraInfo[loop % N_BUFFER];
 
    LocalTensor<T> bmm2ResUb = tmpBuff1.Get<T>();
    // tmp2` = (O1 + O2/254) / 127
    uint64_t mm2ResInOffset = (loop % N_BUFFER) * bmm2ResUbSize + combineHeadStart * msdIterNum * gSize * headDimAlign;
    AntiquantMatmulResCombine(bmm2ResUb, mm2ResGm[mm2ResInOffset], gStart, dealGSize, headDimAlign, headDim, combineHeadNum, msdIterNum * gSize * headDimAlign);
    pipe_barrier(PIPE_V);
 
    uint32_t dtypeMask = REPEAT_ELEMENT_NUM;
    int32_t mulLoop = headDim / dtypeMask;
    int32_t mulRemain = headDim % dtypeMask;
    uint64_t dealRowCount = combineHeadNum * dealGSize;
    BinaryRepeatParams repeatParams;
 
    DataCopyParams aRowReduceCopyParams;
    aRowReduceCopyParams.blockCount = combineHeadNum;
    aRowReduceCopyParams.blockLen = dealGSize;
    aRowReduceCopyParams.srcStride = gSize - dealGSize;
    aRowReduceCopyParams.dstStride = 0;
    uint64_t aRowReduceInOffset = (loop % N_BUFFER) * dealBN2Num * gSize * BLOCK_ELEMENT_NUM + (combineHeadStart * gSize + gStart) * BLOCK_ELEMENT_NUM;
 
    LocalTensor<T> aRowMax = inputQue2.AllocTensor<T>();
    DataCopy(aRowMax, softmaxResAMaxBmm2Gm[aRowReduceInOffset], aRowReduceCopyParams);
    inputQue2.template EnQue(aRowMax);
    inputQue2.template DeQue<T>();
    if (antiqOffsetExistFlag) {
        // tmp2 = tmp2` * Amax + softmaxResRowSum(A`·OffsetV) = (n`,g`,8)*(n`,g`,col)+(n`,g`,8)
        LocalTensor<T> softmaxResRowSum = inputQue1.AllocTensor<T>();
        DataCopy(softmaxResRowSum, softmaxResRowSumGm[aRowReduceInOffset], aRowReduceCopyParams);
        inputQue1.template EnQue(softmaxResRowSum);
        inputQue1.template DeQue<T>();
 
        repeatParams.src0BlkStride = 0;
        repeatParams.src0RepStride = 1;
        repeatParams.src1BlkStride = 0;
        repeatParams.src1RepStride = 1;
        repeatParams.dstBlkStride = 1;
        repeatParams.dstRepStride = headDimAlign / BLOCK_ELEMENT_NUM;
        for (int j = 0; j < mulLoop; j++) {
            FusedMulAdd(bmm2ResUb[j * dtypeMask], aRowMax, softmaxResRowSum, dtypeMask, dealRowCount, repeatParams);
        }
        if (mulRemain > 0) {
            FusedMulAdd(bmm2ResUb[mulLoop * dtypeMask], aRowMax, softmaxResRowSum, mulRemain, dealRowCount, repeatParams);
        }
        inputQue1.FreeTensor(softmaxResRowSum);
    } else {
        // tmp2 = Amax * tmp2` = (n`, g`, 8) * (n`, g`, col)
        repeatParams.src0BlkStride = 0;
        repeatParams.src0RepStride = 1;
        repeatParams.src1BlkStride = 1;
        repeatParams.src1RepStride = headDimAlign / BLOCK_ELEMENT_NUM;
        repeatParams.dstBlkStride = 1;
        repeatParams.dstRepStride = headDimAlign / BLOCK_ELEMENT_NUM;
        for (int i = 0; i < mulLoop; i++) {
            Mul(bmm2ResUb[i * dtypeMask], aRowMax, bmm2ResUb[i * dtypeMask], dtypeMask, dealRowCount, repeatParams);
        }
        if (mulRemain > 0) {
            Mul(bmm2ResUb[mulLoop * dtypeMask], aRowMax, bmm2ResUb[mulLoop * dtypeMask], mulRemain, dealRowCount, repeatParams);
        }
    }
    inputQue2.FreeTensor(aRowMax);
    pipe_barrier(PIPE_V);
 
    // Div softmaxSum
    LocalTensor<T> softmaxSumUb = inputQue1.AllocTensor<T>();
    DataCopy(softmaxSumUb, softmaxSumGm[aRowReduceInOffset], aRowReduceCopyParams);
    inputQue1.template EnQue(softmaxSumUb);
    inputQue1.template DeQue<T>();
    RowDivs(bmm2ResUb, bmm2ResUb, softmaxSumUb, dealRowCount, headDimAlign, headDim);
    inputQue1.FreeTensor(softmaxSumUb);
    pipe_barrier(PIPE_V);
 
    // cast && copyOut
    Bmm2CastAndCopyOut(info, bmm2ResUb, gStart, dealGSize, headDimAlign, headDim, combineHeadStart, combineHeadNum, gSize * headDim);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::DealBaseBlockVec2(
    uint32_t loop, uint32_t gStart, uint32_t dealGSize, uint32_t dealHeadSize, uint32_t headSizeSplit)
{
    // gStart: 处理单个head内的起始行
    // dealGSize: 单个head内需要处理的行数
    // dealHeadSize: 需要处理的head总个数
    // headSizeSplit: 合并处理的head个数
    uint32_t headLoopTimes = (dealHeadSize + headSizeSplit - 1) / headSizeSplit;
    uint32_t headSizeSplitTail = dealHeadSize - (headLoopTimes - 1) * headSizeSplit;
    for (uint32_t j = 0, actHeadSizeSplit = headSizeSplit; j < headLoopTimes; j++) {
        if (j + 1 == headLoopTimes) {
            actHeadSizeSplit = headSizeSplitTail;
        }
        if constexpr (ANTIQUANT) {
            if constexpr (ANTIQUANT_PER_CHANNEL) {
                DealAntiqBmm2ResBaseBlock(loop, gStart, dealGSize, j * headSizeSplit, actHeadSizeSplit);
            } else if constexpr (ANTIQUANT_PER_TOKEN) {
                DealAntiqBmm2ResBaseBlockPerToken(loop, gStart, dealGSize, j * headSizeSplit, actHeadSizeSplit);
            }
        } else {
            DealBmm2ResBaseBlock(loop, gStart, dealGSize, j * headSizeSplit, actHeadSizeSplit);
        }
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::ProcessVec2(uint32_t loop)
{
    if (gSizeVector == 0) {
        return;
    }

    // 情况1: headGSizeSplit >= gSizeVector 时, gLoopTimes = 1, actGSizeSplit = gSizeSplitTail = gSizeVector
    //   a. headGSizeSplit >= 2 * gSizeVector 时, headSizeSplit >= 2, CombineProcessVec0会将多个head合并处理
    //   b. 2 * gSizeVector > headGSizeSplit >= gSizeVector 时, headSizeSplit = 1, CombineProcessVec0会逐个head处理
    // 情况2: headGSizeSplit < gSizeVector 时, gLoopTimes > 1, gSizeSplitTail < headGSizeSplit
    //   a.对于非尾块, actGSizeSplit = headGSizeSplit, headSizeSplit = 1, CombineProcessVec0会逐个head处理
    //   b.对于尾块, 与情况1类似
    uint32_t headGSizeSplit = BASE_BLOCK_MAX_ELEMENT_NUM / headDimAlign; // 可以处理的最大行数
    uint32_t gLoopTimes = (gSizeVector + headGSizeSplit - 1) / headGSizeSplit;
    uint32_t gSizeSplitTail = gSizeVector - (gLoopTimes - 1) * headGSizeSplit;
    for (uint32_t i = 0, actGSizeSplit = headGSizeSplit; i < gLoopTimes; i++) {
        if (i + 1 == gLoopTimes) {
            actGSizeSplit = gSizeSplitTail;
        }
        uint32_t headSizeSplit = headGSizeSplit / actGSizeSplit;
        // 行数不能超过255
        if (headSizeSplit * actGSizeSplit >= 256) {
            headSizeSplit = (256 - 1) / actGSizeSplit;
        }
        DealBaseBlockVec2(loop, gSizeStart + i * headGSizeSplit, actGSizeSplit, extraInfo[loop % N_BUFFER].actDealBN2Num, headSizeSplit);
    }
}


#ifndef USE_MM_API
template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::CopyInMm1AToL1(LocalTensor<KV_T>& aL1Tensor, uint64_t queryGmOffset) {
    // ND[msdIterNum * gSize, headDimAlign]->NZ[headDimAlign / 32, 16, 32]
    uint32_t mmRowCount = msdIterNum * gSize;
    uint32_t copyStride = 16 * headDimAlign;
    uint32_t copyIterNum = (mmRowCount + 15) / 16;
    for(int i = 0; i < copyIterNum; i++){
        Nd2NzParams mm1Nd2NzParamsForA;
        mm1Nd2NzParamsForA.ndNum = 1; // ND矩阵的个数
        if(i == copyIterNum - 1) {
            mm1Nd2NzParamsForA.nValue = msdIterNum * gSize - i * 16;
        }
        else {
            mm1Nd2NzParamsForA.nValue = 16; // 单个ND矩阵的行数, 单位为元素个数  16
        }
        if constexpr (KVINT4) {
            mm1Nd2NzParamsForA.dValue = headDimAlign / 2;
            mm1Nd2NzParamsForA.srcDValue = headDimAlign / 2; // 同一个ND矩阵中相邻行起始地址之间的偏移, 单位为元素个数
        } else {
            mm1Nd2NzParamsForA.dValue = headDimAlign; // 单个ND矩阵的列数, 单位为元素个数   128
            mm1Nd2NzParamsForA.srcDValue = headDimAlign; // 同一个ND矩阵中相邻行起始地址之间的偏移, 单位为元素个数  128
        }
        mm1Nd2NzParamsForA.srcNdMatrixStride = 0; // 相邻ND矩阵起始地址之间的偏移, 单位为元素个数
        mm1Nd2NzParamsForA.dstNzC0Stride = 16; // 转换为NZ矩阵后，相邻Block起始地址之间的偏移, 单位为Block个数  16
        mm1Nd2NzParamsForA.dstNzNStride = 1; // 转换为NZ矩阵后，ND中之前相邻两行在NZ矩阵中起始地址之间的偏移
        mm1Nd2NzParamsForA.dstNzMatrixStride = 0; // 两个NZ矩阵，起始地址之间的偏移   
        if constexpr (ANTIQUANT) {
            DataCopy(aL1Tensor[i * copyStride], queryPreProcessResGm[queryGmOffset + i * copyStride], mm1Nd2NzParamsForA);
        } else {
            DataCopy(aL1Tensor, queryGm[queryGmOffset], mm1Nd2NzParamsForA);
        }
    }
}

// nCopyRowCount需要32元素对齐
template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::CopyInMm1BToL1(
    LocalTensor<KV_T>& bL1Tensor, uint64_t tensorBOffset, uint32_t nCopyIdx,
    uint32_t nCopyRowCount, uint32_t nActCopyRowCount, uint32_t nActCopyRowCountAlign)
{
    uint64_t step = headDim;
    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
        step = headDim * kvHeadNum;
    }
    uint64_t keyGmBaseOffset = tensorBOffset + nCopyIdx * nCopyRowCount * step;

#ifdef L1_LAYOUT_zN
    Nd2NzParams mm1Nd2NzParamsForB;
    mm1Nd2NzParamsForB.ndNum = 1;
    mm1Nd2NzParamsForB.nValue = nActCopyRowCount;
    if constexpr (KVINT4) {
        mm1Nd2NzParamsForB.dValue = headDim / 2;
        mm1Nd2NzParamsForB.srcDValue = step / 2;
    } else {
        mm1Nd2NzParamsForB.dValue = headDim;
        mm1Nd2NzParamsForB.srcDValue = step;
    }
    mm1Nd2NzParamsForB.dstNzC0Stride = nActCopyRowCountAlign;
    mm1Nd2NzParamsForB.dstNzNStride = 1;
    mm1Nd2NzParamsForB.srcNdMatrixStride = 0;
    mm1Nd2NzParamsForB.dstNzMatrixStride = 0;
    DataCopy(bL1Tensor, keyGm[keyGmBaseOffset], mm1Nd2NzParamsForB);
#else
    uint32_t baseN = 256 / sizeof(KV_T);
    uint32_t ndNum_tmp = nActCopyRowCount / baseN;
    uint32_t nTail = nActCopyRowCount % baseN;
    uint32_t nTailAlign = nActCopyRowCountAlign - ndNum_tmp * baseN;

    Nd2NzParams mm1Nd2NzParamsForB;
    if (ndNum_tmp != 0){
        mm1Nd2NzParamsForB.nValue = baseN; // 单个ND矩阵的行数, 单位为元素个数   256
        if constexpr (KVINT4) {
            mm1Nd2NzParamsForB.dValue = headDim / 2; // 单个ND矩阵的列数, 单位为元素个数   128
            mm1Nd2NzParamsForB.srcDValue = step / 2; // 同一个ND矩阵中相邻行起始地址之间的偏移, 单位为元素个数  // 128
        } else {
            mm1Nd2NzParamsForB.dValue = headDim; // 单个ND矩阵的列数, 单位为元素个数   128
            mm1Nd2NzParamsForB.srcDValue = step; // 同一个ND矩阵中相邻行起始地址之间的偏移, 单位为元素个数  // 128
        }
        mm1Nd2NzParamsForB.dstNzC0Stride = baseN;// 转换为NZ矩阵后，相邻Block起始地址之间的偏移, 单位为Block个数   256
        mm1Nd2NzParamsForB.dstNzNStride = 1; // 转换为NZ矩阵后，ND中之前相邻两行在NZ矩阵中起始地址之间的偏移, 单位为Block个数

        if ((LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) && (baseN * step > 65535)) {
            mm1Nd2NzParamsForB.ndNum = 1;
            mm1Nd2NzParamsForB.srcNdMatrixStride = 0; // 相邻ND矩阵起始地址之间的偏移, 单位为元素个数 256*128
            mm1Nd2NzParamsForB.dstNzMatrixStride = 0; // 两个NZ矩阵，起始地址之间的偏移, 单位为元素个数 256*128
            for (uint32_t i = 0; i < ndNum_tmp; i++) {
                DataCopy(bL1Tensor[i * baseN * headDimAlign], keyGm[keyGmBaseOffset + i * baseN * step], mm1Nd2NzParamsForB);
            }
        } else {
            mm1Nd2NzParamsForB.ndNum = ndNum_tmp;
            if constexpr (KVINT4) {
                mm1Nd2NzParamsForB.srcNdMatrixStride = baseN * step / 2; // 相邻ND矩阵起始地址之间的偏移, 单位为元素个数 256*128
                mm1Nd2NzParamsForB.dstNzMatrixStride = baseN * headDimAlign / 2; // 两个NZ矩阵，起始地址之间的偏移, 单位为元素个数 256*128
            } else {
                mm1Nd2NzParamsForB.srcNdMatrixStride = baseN * step; // 相邻ND矩阵起始地址之间的偏移, 单位为元素个数 256*128
                mm1Nd2NzParamsForB.dstNzMatrixStride = baseN * headDimAlign; // 两个NZ矩阵，起始地址之间的偏移, 单位为元素个数 256*128
            }
            DataCopy(bL1Tensor, keyGm[keyGmBaseOffset], mm1Nd2NzParamsForB);
        }
    }

    if (nTail != 0){
        mm1Nd2NzParamsForB.ndNum = 1;
        mm1Nd2NzParamsForB.nValue = nTail; // 单个ND矩阵的行数, 单位为元素个数   actualSingleProcessSInnerSizeAlign为32对齐，nTail已经是32对齐
        if constexpr (KVINT4) {
            mm1Nd2NzParamsForB.dValue = headDim / 2; // 单个ND矩阵的列数, 单位为元素个数   128
            mm1Nd2NzParamsForB.srcDValue = step / 2; // 同一个ND矩阵中相邻行起始地址之间的偏移, 单位为元素个数  // 128
        } else {
            mm1Nd2NzParamsForB.dValue = headDim; // 单个ND矩阵的列数, 单位为元素个数   128
            mm1Nd2NzParamsForB.srcDValue = step; // 同一个ND矩阵中相邻行起始地址之间的偏移, 单位为元素个数  // 128
        }
        mm1Nd2NzParamsForB.srcNdMatrixStride = 0; // 相邻ND矩阵起始地址之间的偏移, 单位为元素个数 0
        mm1Nd2NzParamsForB.dstNzC0Stride = nTailAlign;// 转换为NZ矩阵后，相邻Block起始地址之间的偏移, 单位为Block个数 
        mm1Nd2NzParamsForB.dstNzNStride = 1; // 转换为NZ矩阵后，ND中之前相邻两行在NZ矩阵中起始地址之间的偏移, 单位为Block个数
        mm1Nd2NzParamsForB.dstNzMatrixStride = 0; // 两个NZ矩阵，起始地址之间的偏移, 单位为元素个数  0

        DataCopy(bL1Tensor[ndNum_tmp * baseN * headDimAlign], keyGm[keyGmBaseOffset + ndNum_tmp * baseN * step],
                 mm1Nd2NzParamsForB);  //需要调整偏移地址，bL1Tensor的偏移， keyGm的偏移
    }
#endif
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::CopyInMm1BToL1ForPA(
    LocalTensor<KV_T>& bL1Tensor, uint64_t keyGmBaseOffset, uint32_t copyTotalRowCnt, uint32_t copyStartRowCnt, uint32_t nActCopyRowCount)
{
    uint32_t baseN = 256 / sizeof(KV_T);
    uint64_t step = headDim;
    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
        step = headDim * kvHeadNum;
    }

    uint32_t nHead = 0;
    uint32_t nTail = 0;
    uint32_t midNdNum = 0;
    uint32_t copyStartRowCntInBaseN = copyStartRowCnt % baseN;
    uint32_t copyStartRowCntInBaseNTail = 0;
    if (copyStartRowCntInBaseN + nActCopyRowCount <= baseN) {
        nHead = 0;
        midNdNum = 0;
        nTail = nActCopyRowCount;
        copyStartRowCntInBaseNTail = copyStartRowCntInBaseN;
    } else {
        if (copyStartRowCntInBaseN == 0) {
            nHead = 0;
        } else {
            nHead = baseN - copyStartRowCntInBaseN;
        }
        midNdNum = (nActCopyRowCount - nHead) / baseN;
        nTail = (nActCopyRowCount - nHead) % baseN;
        copyStartRowCntInBaseNTail = 0;
    }

    uint32_t dstNzC0StrideTail = baseN;
    if (copyTotalRowCnt % baseN != 0) {
        if ((copyStartRowCnt + nActCopyRowCount) > (copyTotalRowCnt / baseN * baseN)) {
            dstNzC0StrideTail = copyTotalRowCnt % baseN;
        }
    }

    Nd2NzParams mm1Nd2NzParamsForB;
    if (nHead != 0) {
        mm1Nd2NzParamsForB.ndNum = 1;
        mm1Nd2NzParamsForB.nValue = nHead; // 单个ND矩阵的行数, 单位为元素个数
        mm1Nd2NzParamsForB.dValue = headDim; // 单个ND矩阵的列数, 单位为元素个数
        mm1Nd2NzParamsForB.srcNdMatrixStride = 0; // 相邻ND矩阵起始地址之间的偏移, 单位为元素个数
        mm1Nd2NzParamsForB.srcDValue = step; // 同一个ND矩阵中相邻行起始地址之间的偏移, 单位为元素个数
        mm1Nd2NzParamsForB.dstNzC0Stride = baseN;// 转换为NZ矩阵后，相邻Block起始地址之间的偏移, 单位为Block个数 
        mm1Nd2NzParamsForB.dstNzNStride = 1; // 转换为NZ矩阵后，ND中之前相邻两行在NZ矩阵中起始地址之间的偏移, 单位为Block个数
        mm1Nd2NzParamsForB.dstNzMatrixStride = 0; // 两个NZ矩阵，起始地址之间的偏移, 单位为元素个数

        uint32_t ndNumFinish = copyStartRowCnt / baseN;
        DataCopy(bL1Tensor[ndNumFinish * baseN * headDimAlign + copyStartRowCntInBaseN * (32 / sizeof(KV_T))], keyGm[keyGmBaseOffset],
                mm1Nd2NzParamsForB);
    }

    if (midNdNum != 0) {
        mm1Nd2NzParamsForB.nValue = baseN; // 单个ND矩阵的行数, 单位为元素个数   256
        mm1Nd2NzParamsForB.dValue = headDim; // 单个ND矩阵的列数, 单位为元素个数   128
        mm1Nd2NzParamsForB.srcDValue = step; // 同一个ND矩阵中相邻行起始地址之间的偏移, 单位为元素个数  // 128
        mm1Nd2NzParamsForB.dstNzC0Stride = baseN;// 转换为NZ矩阵后，相邻Block起始地址之间的偏移, 单位为Block个数   256
        mm1Nd2NzParamsForB.dstNzNStride = 1; // 转换为NZ矩阵后，ND中之前相邻两行在NZ矩阵中起始地址之间的偏移, 单位为Block个数

        int32_t ndNumFinish = (copyStartRowCnt + nHead) / baseN;
        if ((LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) && (baseN * step > 65535)) {
            mm1Nd2NzParamsForB.ndNum = 1;
            mm1Nd2NzParamsForB.srcNdMatrixStride = 0; // 相邻ND矩阵起始地址之间的偏移, 单位为元素个数 256*128
            mm1Nd2NzParamsForB.dstNzMatrixStride = 0; // 两个NZ矩阵，起始地址之间的偏移, 单位为元素个数 256*128
            for (uint32_t i = 0; i < midNdNum; i++) {
                DataCopy(bL1Tensor[(ndNumFinish + i) * baseN * headDimAlign], keyGm[keyGmBaseOffset + nHead * step + i * baseN * step], mm1Nd2NzParamsForB);
            }
        } else {
            mm1Nd2NzParamsForB.ndNum = midNdNum;
            mm1Nd2NzParamsForB.srcNdMatrixStride = baseN * step; // 相邻ND矩阵起始地址之间的偏移, 单位为元素个数 256*128
            mm1Nd2NzParamsForB.dstNzMatrixStride = baseN * headDimAlign; // 两个NZ矩阵，起始地址之间的偏移, 单位为元素个数 256*128

            DataCopy(bL1Tensor[ndNumFinish * baseN * headDimAlign], keyGm[keyGmBaseOffset + nHead * step], mm1Nd2NzParamsForB);
        }
    }

    if (nTail != 0) {
        mm1Nd2NzParamsForB.ndNum = 1;
        mm1Nd2NzParamsForB.nValue = nTail; // 单个ND矩阵的行数, 单位为元素个数   actualSingleProcessSInnerSizeAlign为32对齐，nTail已经是32对齐
        mm1Nd2NzParamsForB.dValue = headDim; // 单个ND矩阵的列数, 单位为元素个数   128
        mm1Nd2NzParamsForB.srcNdMatrixStride = 0; // 相邻ND矩阵起始地址之间的偏移, 单位为元素个数 0
        mm1Nd2NzParamsForB.srcDValue = step; // 同一个ND矩阵中相邻行起始地址之间的偏移, 单位为元素个数  // 128
        mm1Nd2NzParamsForB.dstNzC0Stride = dstNzC0StrideTail;// 转换为NZ矩阵后，相邻Block起始地址之间的偏移, 单位为Block个数 
        mm1Nd2NzParamsForB.dstNzNStride = 1; // 转换为NZ矩阵后，ND中之前相邻两行在NZ矩阵中起始地址之间的偏移, 单位为Block个数
        mm1Nd2NzParamsForB.dstNzMatrixStride = 0; // 两个NZ矩阵，起始地址之间的偏移, 单位为元素个数  0

        int32_t ndNumFinish = (copyStartRowCnt + nHead) / baseN + midNdNum;
        DataCopy(bL1Tensor[ndNumFinish * baseN * headDimAlign + copyStartRowCntInBaseNTail * (32 / sizeof(KV_T))], keyGm[keyGmBaseOffset + (nHead + midNdNum * baseN) * step],
                 mm1Nd2NzParamsForB);  //需要调整偏移地址，bL1Tensor的偏移， keyGm的偏移
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::LoadDataMm1A(LocalTensor<KV_T>& aL0Tensor, LocalTensor<KV_T>& aL1Tensor) {
    LoadData2DParams loadData2DParams;
    loadData2DParams.startIndex = 0;
    if constexpr (KVINT4) {
        loadData2DParams.repeatTimes = (msdIterNum * gSize + 15) / 16 * headDimAlign / 64;
    } else {
        loadData2DParams.repeatTimes = (msdIterNum * gSize + 15) / 16 * headDimAlign / (32 / sizeof(KV_T));
    }
    loadData2DParams.srcStride = 1;
    loadData2DParams.dstGap = 0;
    loadData2DParams.ifTranspose = false;
    LoadData(aL0Tensor, aL1Tensor, loadData2DParams);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::LoadDataMm1B(LocalTensor<KV_T>& bL0Tensor, LocalTensor<KV_T>& bL1Tensor) {
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::ComputeSingleMm1(
    uint32_t bIdx, uint32_t n2Idx, uint32_t s2BatchOffset, uint64_t queryGmOffset, uint64_t keyGmOffset, uint64_t mm1ResGmOffset)
{
    LocalTensor<KV_T> aL1Tensor = inputQueL1A.AllocTensor<KV_T>();
    // LocalTensor<KV_T> aL1Tensor = aL1TensorPingPong[l1aBufferManager.GetBuffer()];
    CopyInMm1AToL1(aL1Tensor, queryGmOffset);
    inputQueL1A.EnQue(aL1Tensor);
    // l1aBufferManager.EnQue();
    inputQueL1A.DeQue<KV_T>();
    // l1aBufferManager.DeQue();

    constexpr uint32_t nCopyRowCount = KV_LOAD_TO_L1_ROW_NUM;
    uint32_t nCopyTimes = (singleProcessSInnerSize + nCopyRowCount - 1) / nCopyRowCount;
    uint32_t nTailCopyRowCount = singleProcessSInnerSize - (nCopyTimes - 1) * nCopyRowCount;
    uint32_t nTailCopyRowCountAlign = singleProcessSInnerSizeAlign - (nCopyTimes - 1) * nCopyRowCount;
    for (uint32_t nCopyIdx = 0, nActCopyRowCount = nCopyRowCount, nActCopyRowCountAlign = nCopyRowCount; nCopyIdx < nCopyTimes; nCopyIdx++) {
        if (nCopyIdx + 1 == nCopyTimes) {
            nActCopyRowCount = nTailCopyRowCount;
            nActCopyRowCountAlign = nTailCopyRowCountAlign;
        }
        // A:16*128 B:1024*128 A*B^T INT8  M=16 N=1024 K128 baseM=16 baseN=256 baseK=128
        // A、B全载到L1，B的N方向按照256切分，计算4次
        LocalTensor<KV_T> bL1Tensor = inputQueL1B.AllocTensor<KV_T>();
        // LocalTensor<KV_T> bL1Tensor = bL1TensorPingPong[l1bBufferManager.GetBuffer()];

        if constexpr (PAGE_ATTENTION) {
            uint64_t blockTableBaseOffset = bIdx * maxBlockNumPerBatch;
            uint32_t curSeqIdx = s2BatchOffset + nCopyIdx * nCopyRowCount;
            uint32_t copyFinishRowCnt = 0;
            while (copyFinishRowCnt < nActCopyRowCount) {
                uint64_t blockIdOffset = curSeqIdx / kvCacheBlockSize; // 获取blcok table上的索引
                uint64_t reaminRowCnt = curSeqIdx % kvCacheBlockSize;  // 获取在单个块上超出的行数
                uint64_t idInBlockTable =
                    blockTableGm.GetValue(blockTableBaseOffset + blockIdOffset); // 从block table上的获取编号
                // 计算可以拷贝行数
                uint32_t copyRowCnt = kvCacheBlockSize - reaminRowCnt;
                if (copyFinishRowCnt + copyRowCnt > nActCopyRowCount) {
                    copyRowCnt = nActCopyRowCount - copyFinishRowCnt;
                }
                uint64_t keyOffset = idInBlockTable * kvCacheBlockSize * headDim * kvHeadNum;
                if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
                    keyOffset += (uint64_t)(n2Idx * headDim) + reaminRowCnt * headDim * kvHeadNum;
                } else {
                    keyOffset += (uint64_t)(n2Idx * headDim * kvCacheBlockSize) + reaminRowCnt * headDim;
                }
                CopyInMm1BToL1ForPA(bL1Tensor, keyOffset, nActCopyRowCountAlign, copyFinishRowCnt, copyRowCnt);
                // 更新循环变量
                copyFinishRowCnt += copyRowCnt;
                curSeqIdx += copyRowCnt;
            }
        } else {
            CopyInMm1BToL1(bL1Tensor, keyGmOffset, nCopyIdx, nCopyRowCount, nActCopyRowCount, nActCopyRowCountAlign);
        }
        inputQueL1B.EnQue(bL1Tensor);
        // l1bBufferManager.EnQue();
        inputQueL1B.DeQue<KV_T>();
        // l1bBufferManager.DeQue();

        LocalTensor<MM_OUT_T> cL0Tensor = cL0TensorPingPong[l0cBufferManager.GetBuffer()];
        {

            LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[l0aBufferManager.GetBuffer()];
            LoadDataMm1A(aL0Tensor, aL1Tensor);
            l0aBufferManager.EnQue();
            l0aBufferManager.DeQue();

            constexpr uint32_t baseN = 256 / sizeof(KV_T);
            uint32_t nLoopTimes = (nActCopyRowCountAlign + baseN - 1) / baseN;
            uint32_t nTail = nActCopyRowCountAlign - (nLoopTimes - 1) * baseN;
            for (uint32_t i = 0, actualBaseN = baseN; i < nLoopTimes; i++) {
                if (i + 1 == nLoopTimes) {
                    actualBaseN = nTail;
                }
                LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[l0bBufferManager.GetBuffer()];
                uint32_t blockElementCnt = 32 / sizeof(KV_T);
                if constexpr (KVINT4) {
                    blockElementCnt = 64;
                }
                LoadData2DParams loadData2DParamsForB;
                loadData2DParamsForB.startIndex = 0;
                loadData2DParamsForB.srcStride = 1;
                loadData2DParamsForB.dstGap = 0;
                loadData2DParamsForB.ifTranspose = false;
#ifdef L1_LAYOUT_zN
                loadData2DParamsForB.repeatTimes = actualBaseN / 16;
                uint32_t loadLoopTimes = headDimAlign / blockElementCnt;
                for(uint32_t j = 0; j < loadLoopTimes; j++){
                    LoadData(bL0Tensor[j * actualBaseN * blockElementCnt],
                        bL1Tensor[(i * baseN + j * nActCopyRowCountAlign) * blockElementCnt], loadData2DParamsForB);
                }
#else
                loadData2DParamsForB.repeatTimes = (actualBaseN / 16) * (headDimAlign / blockElementCnt);
                LoadData(bL0Tensor, bL1Tensor[baseN * headDimAlign * i], loadData2DParamsForB);
#endif
                l0bBufferManager.EnQue();
                l0bBufferManager.DeQue();
                MmadParams mmadParams;
                mmadParams.m = msdIterNum * gSize;
                if (mmadParams.m == 1) {  //m等于1会默认开GEMV模式，文档上没有写怎么关闭GEMV，所以规避当作矩阵计算
                    mmadParams.m = 16;
                }
                mmadParams.n = actualBaseN; // 无效数据不参与计算
                mmadParams.k = 128;
                mmadParams.cmatrixInitVal = true;
                mmadParams.cmatrixSource = false;
                Mmad(cL0Tensor[((mmadParams.m + 15) / 16) * 16 * baseN * i], aL0Tensor, bL0Tensor, mmadParams);
                l0bBufferManager.ReleaseBuffer();
            }

            l0aBufferManager.ReleaseBuffer();
        }
        inputQueL1B.FreeTensor(bL1Tensor);
        // l1bBufferManager.ReleaseBuffer();

        l0cBufferManager.EnQue();
        l0cBufferManager.DeQue();
        FixpipeParamsV220 fixParams;
        fixParams.nSize = nActCopyRowCountAlign;
        fixParams.mSize = msdIterNum * gSize; // 有效数据不足16行，只需要输出部分行即可
        fixParams.srcStride = ((fixParams.mSize + 15) / 16) * 16;
        fixParams.dstStride = singleProcessSInnerSizeAlign; // mm1ResGm两行之间的间隔
        fixParams.ndNum = 1;
        Fixpipe(mm1ResGm[mm1ResGmOffset + nCopyIdx * nCopyRowCount], cL0Tensor, fixParams);
        l0cBufferManager.ReleaseBuffer();
    }
    inputQueL1A.FreeTensor(aL1Tensor);
    // l1aBufferManager.ReleaseBuffer();
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::ComputeMm1(uint32_t loop) {
    BufferInfo& info = extraInfo[loop % (N_BUFFER)];
    gSize = gSizeCube;

    uint64_t queryBaseOffset;
    uint64_t queryHeadStride;
    if constexpr (ANTIQUANT) {
        uint32_t queryBufferIdx = loop;
        queryBaseOffset = (queryBufferIdx % (N_BUFFER)) * bmm2ResUbSize;
        queryHeadStride = msdIterNum * gSize * headDimAlign;
    } else {
        queryBaseOffset = info.queryOffset;
        queryHeadStride = gSize * headDim;
    }
    uint64_t mm1ResBaseOffset = (loop % (N_BUFFER)) * mmResUbSize;
    uint64_t mm1ResHeadStride = msdIterNum * gSize * singleProcessSInnerSizeAlign;

    uint32_t curBIdx = info.bIdx;
    uint32_t curNIdx = info.n2Idx;
    uint64_t keyValueOffset;
    for (uint32_t headIdx = 0; headIdx < info.actDealBN2Num; headIdx++) {
        if (!batchContinuous && (loop == 0 || curNIdx == 0)) { // 非连续场景，首次循环、或者n2Idx=0时需要重新设置K/V GM
            InitKeyGm(curBIdx);
        }
        keyValueOffset = GetKeyAndValueOffset(curBIdx, curNIdx);

        ComputeSingleMm1(curBIdx, curNIdx, info.s2BatchOffset, queryBaseOffset + headIdx * queryHeadStride, keyValueOffset, mm1ResBaseOffset + headIdx * mm1ResHeadStride);

        curBIdx += (curNIdx + 1) / kvHeadNum;
        curNIdx = (curNIdx + 1) % kvHeadNum;
    }
}
#else
template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::ComputeMm1(uint32_t loop) {
    BufferInfo& info = extraInfo[loop % (N_BUFFER)];
    gSize = gSizeCube;

    uint32_t orgKa;
    uint64_t queryBaseOffset;
    uint64_t queryHeadStride;
    if constexpr (ANTIQUANT) {
        uint32_t queryBufferIdx = loop;
        queryBaseOffset = (queryBufferIdx % (N_BUFFER)) * bmm2ResUbSize;
        queryHeadStride = msdIterNum * gSize * headDimAlign;
        orgKa = headDimAlign;
    } else {
        queryBaseOffset = info.queryOffset;
        queryHeadStride = gSize * headDim;
        orgKa = headDim;
    }
    uint64_t mm1ResBaseOffset = (loop % (N_BUFFER)) * mmResUbSize;
    uint64_t mm1ResHeadStride = msdIterNum * gSize * singleProcessSInnerSizeAlign;

    mm.SetOrgShape(msdIterNum * gSize, tilingData->baseParams.seqSize, orgKa, kvStep, singleProcessSInnerSizeAlign);

    uint32_t curBIdx = info.bIdx;
    uint32_t curNIdx = info.n2Idx;
    uint64_t keyValueOffset;
    for (uint32_t i = 0; i < info.actDealBN2Num; i++) {
        if (!batchContinuous && (loop == 0 || curNIdx == 0)) { // 非连续场景，首次循环、或者n2Idx=0时需要重新设置K/V GM
            InitKeyGm(curBIdx);
        }
        keyValueOffset = GetKeyAndValueOffset(curBIdx, curNIdx);
        if constexpr (ANTIQUANT) {
            mm.SetTensorA(queryPreProcessResGm[queryBaseOffset + i * queryHeadStride]);
        } else {
            mm.SetTensorA(queryGm[queryBaseOffset + i * queryHeadStride]);
        }
        mm.SetTensorB(keyGm[keyValueOffset], true);

        mm.SetTail(msdIterNum * gSize, singleProcessSInnerSize, headDim);
        mm.template IterateAll<false>(mm1ResGm[mm1ResBaseOffset + i * mm1ResHeadStride], false, false, true);
        mm.End();

        curBIdx += (curNIdx + 1) / kvHeadNum;
        curNIdx = (curNIdx + 1) % kvHeadNum;
    }
}
#endif

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::ProcessMm1(uint32_t loop)
{
    ComputeMm1(loop);
}

#ifndef USE_MM_API
template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::CopyInMm2AToL1(LocalTensor<KV_T>& aL1Tensor, uint64_t vec1ResGmOffset, uint32_t kCopyIdx, uint32_t kCopyRowCount, uint32_t kActCopyRowCount) {
    // ND:[msdIterNum * gSize, info.actualSingleProcessSInnerSizeAlign]->NZ:[info.actualSingleProcessSInnerSizeAlign / 32, 16, 32]
    uint32_t mmRowCount = msdIterNum * gSize;
    uint32_t copyStrideL1 = 16 * kActCopyRowCount;
    uint32_t copyStrideGm = 16 * singleProcessSInnerSizeAlign;
    uint32_t copyIterNum = (mmRowCount + 15) / 16;
    for(int i = 0; i < copyIterNum; i++){
        Nd2NzParams mm1Nd2NzParamsForA;
        mm1Nd2NzParamsForA.ndNum = 1; // ND矩阵的个数
        if(i == copyIterNum - 1) {
            mm1Nd2NzParamsForA.nValue = msdIterNum * gSize - i * 16;
        }
        else {
            mm1Nd2NzParamsForA.nValue = 16; // 单个ND矩阵的行数, 单位为元素个数  16
        }
        mm1Nd2NzParamsForA.dValue = kActCopyRowCount; // 单个ND矩阵的列数, 单位为元素个数
        mm1Nd2NzParamsForA.srcNdMatrixStride = 0; // 相邻ND矩阵起始地址之间的偏移, 单位为元素个数
        if constexpr (KVINT4) {
            mm1Nd2NzParamsForA.srcDValue = singleProcessSInnerSizeAlign / 2;
        } else {
            mm1Nd2NzParamsForA.srcDValue = singleProcessSInnerSizeAlign; // 同一个ND矩阵中相邻行起始地址之间的偏移, 单位为元素个数
        }
        mm1Nd2NzParamsForA.dstNzC0Stride = 16; // 转换为NZ矩阵后，相邻Block起始地址之间的偏移, 单位为Block个数
        mm1Nd2NzParamsForA.dstNzNStride = 1; // 转换为NZ矩阵后，ND中之前相邻两行在NZ矩阵中起始地址之间的偏移
        mm1Nd2NzParamsForA.dstNzMatrixStride = 0; // 两个NZ矩阵，起始地址之间的偏移
        DataCopy(aL1Tensor[i * copyStrideL1], vec1ResGm[vec1ResGmOffset + kCopyIdx * kCopyRowCount + i * copyStrideGm], mm1Nd2NzParamsForA);
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::CopyInMm2BToL1(LocalTensor<KV_T>& bL1Tensor, uint64_t tensorBOffset, uint32_t kCopyIdx, uint32_t kCopyRowCount, uint32_t kActCopyRowCount) {
    uint64_t step = headDim;
    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
        step = headDim * kvHeadNum;
    }
    uint64_t valueGmBaseOffset = tensorBOffset + kCopyIdx * kCopyRowCount * step;

#ifdef L1_LAYOUT_zN
    Nd2NzParams mm1Nd2NzParamsForB;
    mm1Nd2NzParamsForB.ndNum = 1;
    mm1Nd2NzParamsForB.nValue = kActCopyRowCount;
    if constexpr (KVINT4) {
        mm1Nd2NzParamsForB.dValue = headDim / 2;
        mm1Nd2NzParamsForB.srcDValue = step / 2;
    } else {
        mm1Nd2NzParamsForB.dValue = headDim;
        mm1Nd2NzParamsForB.srcDValue = step;
    }
    mm1Nd2NzParamsForB.dstNzC0Stride = Align(kActCopyRowCount, 32U);
    mm1Nd2NzParamsForB.dstNzNStride = 1;
    mm1Nd2NzParamsForB.srcNdMatrixStride = 0;
    mm1Nd2NzParamsForB.dstNzMatrixStride = 0;
    DataCopy(bL1Tensor, valueGm[valueGmBaseOffset], mm1Nd2NzParamsForB);
#else
    uint32_t blockK = 32 / sizeof(KV_T); // 单个ND矩阵的行数
    if constexpr (KVINT4) {
        blockK = 64;
    }
    uint32_t kTail = kActCopyRowCount % blockK;
    uint32_t ndNum_tmp = kActCopyRowCount / blockK;

    Nd2NzParams mm1Nd2NzParamsForB;
    if constexpr (KVINT4) {
        mm1Nd2NzParamsForB.dValue = headDim / 2;
        mm1Nd2NzParamsForB.srcDValue = step / 2;
    } else {
        mm1Nd2NzParamsForB.dValue = headDim;
        mm1Nd2NzParamsForB.srcDValue = step; // 同一个ND矩阵中相邻行起始地址之间的偏移, 单位为元素个数  // 128
    }
    mm1Nd2NzParamsForB.dstNzC0Stride = blockK;
    mm1Nd2NzParamsForB.dstNzNStride = 1;
    if (ndNum_tmp != 0){
        if ((LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) && (blockK * step > 65535)) {
            mm1Nd2NzParamsForB.ndNum = 1;
            mm1Nd2NzParamsForB.nValue = blockK;
            mm1Nd2NzParamsForB.srcNdMatrixStride = 0;
            mm1Nd2NzParamsForB.dstNzMatrixStride = 0;
            for (uint32_t i = 0; i < ndNum_tmp; i++) {
                DataCopy(bL1Tensor[i * blockK * headDimAlign], valueGm[valueGmBaseOffset + i * blockK * step], mm1Nd2NzParamsForB);
            }
        } else {
            mm1Nd2NzParamsForB.ndNum = ndNum_tmp;
            mm1Nd2NzParamsForB.nValue = blockK;
            if constexpr (KVINT4) {
                mm1Nd2NzParamsForB.srcNdMatrixStride = blockK * step / 2;
                mm1Nd2NzParamsForB.dstNzMatrixStride = blockK * headDimAlign / 2;
            } else {
                mm1Nd2NzParamsForB.srcNdMatrixStride = blockK * step;
                mm1Nd2NzParamsForB.dstNzMatrixStride = blockK * headDimAlign;
            }
            DataCopy(bL1Tensor, valueGm[valueGmBaseOffset], mm1Nd2NzParamsForB);
        }
    }
    if (kTail != 0){
        mm1Nd2NzParamsForB.ndNum = 1;
        mm1Nd2NzParamsForB.nValue = kTail;
        mm1Nd2NzParamsForB.srcNdMatrixStride = 0;
        mm1Nd2NzParamsForB.dstNzMatrixStride = 0;
        DataCopy(bL1Tensor[ndNum_tmp * blockK * headDimAlign], valueGm[valueGmBaseOffset + ndNum_tmp * blockK * step], mm1Nd2NzParamsForB);
    }
#endif
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::CopyInMm2BToL1ForPA(
    LocalTensor<KV_T>& bL1Tensor, uint64_t valueGmBaseOffset, uint32_t copyTotalRowCnt, uint32_t copyStartRowCnt, uint32_t kActCopyRowCount)
{
    uint32_t blockK = 32 / sizeof(KV_T); // 单个ND矩阵的行数
    uint64_t step = headDim;
    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
        step = headDim * kvHeadNum;
    }

    uint32_t nHead = 0;
    uint32_t nTail = 0;
    uint32_t midNdNum = 0;
    uint32_t copyStartRowCntInBaseN = copyStartRowCnt % blockK;
    uint32_t copyStartRowCntInBaseNTail = 0;
    if (copyStartRowCntInBaseN + kActCopyRowCount <= blockK) {
        nHead = 0;
        midNdNum = 0;
        nTail = kActCopyRowCount;
        copyStartRowCntInBaseNTail = copyStartRowCntInBaseN;
    } else {
        if (copyStartRowCntInBaseN == 0) {
            nHead = 0;
        } else {
            nHead = blockK - copyStartRowCntInBaseN;
        }
        midNdNum = (kActCopyRowCount - nHead) / blockK;
        nTail = (kActCopyRowCount - nHead) % blockK;
        copyStartRowCntInBaseNTail = 0;
    }

    Nd2NzParams mm1Nd2NzParamsForB;
    mm1Nd2NzParamsForB.dValue = headDim;
    mm1Nd2NzParamsForB.srcDValue = step; // 同一个ND矩阵中相邻行起始地址之间的偏移, 单位为元素个数
    mm1Nd2NzParamsForB.dstNzC0Stride = blockK;
    mm1Nd2NzParamsForB.dstNzNStride = 1;
    if (nHead != 0) {
        mm1Nd2NzParamsForB.ndNum = 1;
        mm1Nd2NzParamsForB.nValue = nHead; // 单个ND矩阵的行数, 单位为元素个数
        mm1Nd2NzParamsForB.srcNdMatrixStride = 0; // 相邻ND矩阵起始地址之间的偏移, 单位为元素个数
        mm1Nd2NzParamsForB.dstNzMatrixStride = 0; // 两个NZ矩阵，起始地址之间的偏移, 单位为元素个数

        uint32_t ndNumFinish = copyStartRowCnt / blockK;
        DataCopy(bL1Tensor[ndNumFinish * blockK * headDimAlign + copyStartRowCntInBaseN * (32 / sizeof(KV_T))], valueGm[valueGmBaseOffset],
                mm1Nd2NzParamsForB);
    }

    if (midNdNum != 0) {
        int32_t ndNumFinish = (copyStartRowCnt + nHead) / blockK;
        if ((LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) && (blockK * step > 65535)) {
            mm1Nd2NzParamsForB.ndNum = 1;
            mm1Nd2NzParamsForB.nValue = blockK; // 单个ND矩阵的行数, 单位为元素个数
            mm1Nd2NzParamsForB.srcNdMatrixStride = 0; // 相邻ND矩阵起始地址之间的偏移, 单位为元素个数
            mm1Nd2NzParamsForB.dstNzMatrixStride = 0; // 两个NZ矩阵，起始地址之间的偏移, 单位为元素个数

            for (uint32_t i = 0; i < midNdNum; i++) {
                DataCopy(bL1Tensor[(ndNumFinish + i) * blockK * headDimAlign], valueGm[valueGmBaseOffset + nHead * step + i * blockK * step], mm1Nd2NzParamsForB);
            }
        } else {
            mm1Nd2NzParamsForB.ndNum = midNdNum;
            mm1Nd2NzParamsForB.nValue = blockK; // 单个ND矩阵的行数, 单位为元素个数
            mm1Nd2NzParamsForB.srcNdMatrixStride = blockK * step; // 相邻ND矩阵起始地址之间的偏移, 单位为元素个数
            mm1Nd2NzParamsForB.dstNzMatrixStride = blockK * headDimAlign; // 两个NZ矩阵，起始地址之间的偏移, 单位为元素个数

            DataCopy(bL1Tensor[ndNumFinish * blockK * headDimAlign], valueGm[valueGmBaseOffset + nHead * step], mm1Nd2NzParamsForB);
        }
    }

    if (nTail != 0) {
        mm1Nd2NzParamsForB.ndNum = 1;
        mm1Nd2NzParamsForB.nValue = nTail; // 单个ND矩阵的行数, 单位为元素个数
        mm1Nd2NzParamsForB.srcNdMatrixStride = 0; // 相邻ND矩阵起始地址之间的偏移, 单位为元素个数
        mm1Nd2NzParamsForB.dstNzMatrixStride = 0; // 两个NZ矩阵，起始地址之间的偏移, 单位为元素个数

        int32_t ndNumFinish = (copyStartRowCnt + nHead) / blockK + midNdNum;
        DataCopy(bL1Tensor[ndNumFinish * blockK * headDimAlign + copyStartRowCntInBaseNTail * (32 / sizeof(KV_T))], valueGm[valueGmBaseOffset + (nHead + midNdNum * blockK) * step],
                 mm1Nd2NzParamsForB);
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::LoadDataMm2A(LocalTensor<KV_T> aL0Tensor, LocalTensor<KV_T> aL1Tensor, uint32_t kSize) {
    LoadData2DParams loadData2DParams;
    loadData2DParams.startIndex = 0;
    if constexpr (KVINT4) {
        loadData2DParams.repeatTimes = kSize / 64;
    } else {
        loadData2DParams.repeatTimes = kSize / (32 / sizeof(KV_T));
    }
    loadData2DParams.srcStride = 1;
    loadData2DParams.dstGap = 0;
    loadData2DParams.ifTranspose = false;
    LoadData(aL0Tensor, aL1Tensor, loadData2DParams);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::LoadDataMm2B(LocalTensor<KV_T>& bL0Tensor, LocalTensor<KV_T>& bL1Tensor) {
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::ComputeSingleMm2(uint32_t bIdx, uint32_t n2Idx, uint32_t s2BatchOffset, uint64_t vec1ResGmOffset, uint64_t valueGmOffset, uint64_t mm2ResGmOffset) {

    constexpr uint32_t kCopyRowCount = KV_LOAD_TO_L1_ROW_NUM;
    uint32_t kCopyTimes = (singleProcessSInnerSize + kCopyRowCount - 1) / kCopyRowCount;
    uint32_t kTailCopyRowCount = singleProcessSInnerSize - (kCopyTimes - 1) * kCopyRowCount;
    uint32_t kTailCopyRowCountAlign = singleProcessSInnerSizeAlign - (kCopyTimes - 1) * kCopyRowCount;

    LocalTensor<MM_OUT_T> cL0Tensor = cL0TensorPingPong[l0cBufferManager.GetBuffer()];
    for (uint32_t kCopyIdx = 0, kActCopyRowCount = kCopyRowCount, kActCopyRowCountAlign = kCopyRowCount; kCopyIdx < kCopyTimes; kCopyIdx++) {
        if (kCopyIdx + 1 == kCopyTimes) {
            kActCopyRowCount = kTailCopyRowCount;
            kActCopyRowCountAlign = kTailCopyRowCountAlign;
        }
        // P[16, 1024] FP16/BF16; V[1024, 128] INT8
        LocalTensor<KV_T> aL1Tensor = inputQueL1A.AllocTensor<KV_T>();
        // LocalTensor<KV_T> aL1Tensor = aL1TensorPingPong[l1aBufferManager.GetBuffer()];
        CopyInMm2AToL1(aL1Tensor, vec1ResGmOffset, kCopyIdx, kCopyRowCount, kActCopyRowCountAlign);
        inputQueL1A.EnQue(aL1Tensor);
        // l1aBufferManager.EnQue();
        LocalTensor<KV_T> bL1Tensor = inputQueL1B.AllocTensor<KV_T>();
        // LocalTensor<KV_T> bL1Tensor = bL1TensorPingPong[l1bBufferManager.GetBuffer()];
        if constexpr (PAGE_ATTENTION) {
            uint64_t blockTableBaseOffset = bIdx * maxBlockNumPerBatch;
            uint32_t curSeqIdx = s2BatchOffset + kCopyIdx * kCopyRowCount;
            uint32_t copyFinishRowCnt = 0;
            while (copyFinishRowCnt < kActCopyRowCount) {
                uint64_t blockIdOffset = curSeqIdx / kvCacheBlockSize; // 获取blcok table上的索引
                uint64_t reaminRowCnt = curSeqIdx % kvCacheBlockSize;  // 获取在单个块上超出的行数
                uint64_t idInBlockTable =
                    blockTableGm.GetValue(blockTableBaseOffset + blockIdOffset); // 从block table上的获取编号
                // 计算可以拷贝行数
                uint32_t copyRowCnt = kvCacheBlockSize - reaminRowCnt;
                if (copyFinishRowCnt + copyRowCnt > kActCopyRowCount) {
                    copyRowCnt = kActCopyRowCount - copyFinishRowCnt;
                }
                uint64_t valueOffset = idInBlockTable * kvCacheBlockSize * headDim * kvHeadNum;
                if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
                    valueOffset += (uint64_t)(n2Idx * headDim) + reaminRowCnt * headDim * kvHeadNum;
                } else {
                    valueOffset += (uint64_t)(n2Idx * headDim * kvCacheBlockSize) + reaminRowCnt * headDim;
                }
                CopyInMm2BToL1ForPA(bL1Tensor, valueOffset, kActCopyRowCount, copyFinishRowCnt, copyRowCnt);

                // 更新循环变量
                copyFinishRowCnt += copyRowCnt;
                curSeqIdx += copyRowCnt;
            }
        } else {
            CopyInMm2BToL1(bL1Tensor, valueGmOffset, kCopyIdx, kCopyRowCount, kActCopyRowCount);
        }
        inputQueL1B.EnQue(bL1Tensor);
        // l1bBufferManager.EnQue();

        {
            LocalTensor<KV_T> aL1Tensor = inputQueL1A.DeQue<KV_T>();
            // l1aBufferManager.DeQue();
            LocalTensor<KV_T> bL1Tensor = inputQueL1B.DeQue<KV_T>();
            // l1bBufferManager.DeQue();

            constexpr uint32_t baseK = 256 / sizeof(KV_T);
            uint32_t kLoopTimes = (kActCopyRowCountAlign + baseK - 1) / baseK;
            uint32_t kTailAlign = kActCopyRowCountAlign - (kLoopTimes - 1) * baseK;
            uint32_t kTail = kActCopyRowCount - (kLoopTimes - 1) * baseK;
            for (uint32_t i = 0, actualBaseKAlign = baseK, actualBaseK = baseK; i < kLoopTimes; i++) {
                if (i + 1 == kLoopTimes) {
                    actualBaseKAlign = kTailAlign;
                    actualBaseK = kTail;
                }
                LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[l0aBufferManager.GetBuffer()];
                LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[l0bBufferManager.GetBuffer()];
                LocalTensor<KV_T> curAL1Tensor = aL1Tensor[16 * baseK * i];

                uint32_t mmRowCount = msdIterNum * gSize;
                uint32_t copyStrideL0 = 16 * actualBaseKAlign;
                uint32_t copyStrideL1 = 16 * kActCopyRowCountAlign;
                uint32_t copyIterNum = (mmRowCount + 15) / 16;
                for(int i = 0; i < copyIterNum; i++){
                    LoadDataMm2A(aL0Tensor[i * copyStrideL0], curAL1Tensor[i * copyStrideL1], actualBaseKAlign);
                }

                l0aBufferManager.EnQue();

                uint32_t blockElementCnt = 32 / sizeof(KV_T);
                if constexpr (KVINT4) {
                    blockElementCnt = 64;
                }
                LoadData2dTransposeParams loadData2DTransposeParamsForB;
                loadData2DTransposeParamsForB.startIndex = 0;
                loadData2DTransposeParamsForB.srcStride = 1;
                loadData2DTransposeParamsForB.dstFracGap = 0;
#ifdef L1_LAYOUT_zN
                loadData2DTransposeParamsForB.repeatTimes = actualBaseKAlign / blockElementCnt;
                loadData2DTransposeParamsForB.dstGap = headDimAlign / 16 - 1;
                uint32_t loadLoopTimes = headDimAlign / blockElementCnt;
                for(uint32_t j = 0; j < loadLoopTimes; j++){
                    LoadDataWithTranspose(bL0Tensor[j * blockElementCnt * blockElementCnt],
                        bL1Tensor[(i * baseK + j * kActCopyRowCountAlign) * blockElementCnt], loadData2DTransposeParamsForB);
                }
#else
                loadData2DTransposeParamsForB.repeatTimes = (actualBaseKAlign / blockElementCnt) * (headDimAlign / blockElementCnt);
                loadData2DTransposeParamsForB.dstGap = blockElementCnt / 16 - 1;
                uint32_t l1BaseOffset = baseK * headDimAlign * i;
                LoadDataWithTranspose(bL0Tensor, bL1Tensor[l1BaseOffset], loadData2DTransposeParamsForB);
#endif
                l0bBufferManager.EnQue();

                l0aBufferManager.DeQue();
                l0bBufferManager.DeQue();
                MmadParams mmadParams;
                mmadParams.m = msdIterNum * gSize;
                if (mmadParams.m == 1) {  //m等于1会默认开GEMV模式，文档上没有写怎么关闭GEMV，所以规避当作矩阵计算
                    mmadParams.m = 16;
                }
                mmadParams.n = 128;
                mmadParams.k = actualBaseK; // 无效数据不参与计算
                mmadParams.cmatrixInitVal = (kCopyIdx == 0) && (i == 0);
                mmadParams.cmatrixSource = false;
                Mmad(cL0Tensor, aL0Tensor, bL0Tensor, mmadParams);
                PipeBarrier<PIPE_M>();
                l0aBufferManager.ReleaseBuffer();
                l0bBufferManager.ReleaseBuffer();
            }

            inputQueL1A.FreeTensor(aL1Tensor);
            // l1aBufferManager.ReleaseBuffer();
            inputQueL1B.FreeTensor(bL1Tensor);
            // l1bBufferManager.ReleaseBuffer();
        }
    }

    l0cBufferManager.EnQue();
    l0cBufferManager.DeQue();
    FixpipeParamsV220 fixParams;
    fixParams.nSize = 128;
    fixParams.mSize = msdIterNum * gSize; // 有效数据不足16行，只需要输出部分行即可
    fixParams.srcStride = ((fixParams.mSize + 15) / 16) * 16;
    fixParams.dstStride = 128;
    fixParams.ndNum = 1;
    Fixpipe(mm2ResGm[mm2ResGmOffset], cL0Tensor, fixParams);
    l0cBufferManager.ReleaseBuffer();
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::ComputeMm2(uint32_t loop) {
    BufferInfo& info = extraInfo[loop % (N_BUFFER)];
    gSize = gSizeCube;

    uint64_t vec1ResBaseOffset = (loop % (N_BUFFER)) * mmResUbSize;
    uint64_t vec1ResHeadStride = msdIterNum * gSize * singleProcessSInnerSizeAlign;
    uint64_t mm2ResBaseOffset = (loop % (N_BUFFER)) * bmm2ResUbSize;
    uint64_t mm2ResHeadStride = msdIterNum * gSize * headDimAlign;

    uint32_t curBIdx = info.bIdx;
    uint32_t curNIdx = info.n2Idx;
    uint64_t keyValueOffset;
    for (uint32_t i = 0; i < info.actDealBN2Num; i++) {
        if (!batchContinuous && (loop == 0 || curNIdx == 0)) { // 非连续场景，首次循环、或者n2Idx=0时需要重新设置K/V GM
            InitValueGm(curBIdx);
        }
        keyValueOffset = GetKeyAndValueOffset(curBIdx, curNIdx);

        ComputeSingleMm2(curBIdx, curNIdx, info.s2BatchOffset, vec1ResBaseOffset + i * vec1ResHeadStride, keyValueOffset, mm2ResBaseOffset + i * mm2ResHeadStride);

        curBIdx += (curNIdx + 1) / kvHeadNum;
        curNIdx = (curNIdx + 1) % kvHeadNum;
    }
}
#else
template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::ComputeMm2(uint32_t loop) {
    BufferInfo& info = extraInfo[loop % (N_BUFFER)];
    gSize = gSizeCube;

    uint64_t vec1ResBaseOffset = (loop % (N_BUFFER)) * mmResUbSize;
    uint64_t vec1ResHeadStride = msdIterNum * gSize * singleProcessSInnerSizeAlign;
    uint64_t mm2ResBaseOffset = (loop % (N_BUFFER)) * bmm2ResUbSize;
    uint64_t mm2ResHeadStride = msdIterNum * gSize * headDimAlign;

    bmm2.SetOrgShape(msdIterNum * gSize, kvStep, singleProcessSInnerSizeAlign, tilingData->baseParams.seqSize, headDimAlign);

    uint32_t curBIdx = info.bIdx;
    uint32_t curNIdx = info.n2Idx;
    uint64_t keyValueOffset;
    for (uint32_t i = 0; i < info.actDealBN2Num; i++) {
        if (!batchContinuous && (loop == 0 || curNIdx == 0)) { // 非连续场景，首次循环、或者n2Idx=0时需要重新设置K/V GM
            InitValueGm(curBIdx);
        }
        keyValueOffset = GetKeyAndValueOffset(curBIdx, curNIdx);

        bmm2.SetTensorA(vec1ResGm[vec1ResBaseOffset + i * vec1ResHeadStride]);
        bmm2.SetTensorB(valueGm[keyValueOffset]);
        bmm2.SetTail(msdIterNum * gSize, headDim, singleProcessSInnerSize);
        bmm2.template IterateAll<false>(mm2ResGm[mm2ResBaseOffset + i * mm2ResHeadStride], false, false, true);
        bmm2.End();

        curBIdx += (curNIdx + 1) / kvHeadNum;
        curNIdx = (curNIdx + 1) % kvHeadNum;
    }
}
#endif

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::ProcessMm2(uint32_t loop)
{
    ComputeMm2(loop);
}

template <typename IFAT>
__aicore__ inline bool IncreFlashAttentionAttenS2FullLoad<IFAT>::IsFinish(uint32_t loop) {
    return (loop * dealBN2Num >= bn2LoopTimes);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenS2FullLoad<IFAT>::Process()
{
    if (aiCoreIdx >= usedCoreNum) {
        return;
    }

#ifndef USE_MM_API
    if ASCEND_IS_AIC {
        // mte1WaitMmadEventIds[0] = GetTPipePtr()->AllocEventID<HardEvent::M_MTE1>();
        // mte1WaitMmadEventIds[1] = GetTPipePtr()->AllocEventID<HardEvent::M_MTE1>();
        // mmadWaitMte1EventIds[0] = GetTPipePtr()->AllocEventID<HardEvent::MTE1_M>();
        // mmadWaitMte1EventIds[1] = GetTPipePtr()->AllocEventID<HardEvent::MTE1_M>();
        // fixpipeWaitMmadEventIds = GetTPipePtr()->AllocEventID<HardEvent::M_FIX>();
        // mmadWaitFixpipeEventIds = GetTPipePtr()->AllocEventID<HardEvent::FIX_M>();
        // l1aBufferManager.Init();
        // l1bBufferManager.Init();
        l0aBufferManager.Init();
        l0bBufferManager.Init();
        l0cBufferManager.Init();
    }
#endif

    uint32_t loopTimes = (bn2LoopTimes + dealBN2Num - 1) / dealBN2Num;
    for (uint32_t i = 0; i < loopTimes; i = i + N_BUFFER) {
        // stage1
        for (uint32_t j = 0; j < N_BUFFER; j++) {
            uint32_t loop = i + j;
            if ASCEND_IS_AIV {
                if (i != 0) {
                    if (!IsFinish(loop - N_BUFFER)) {
                        CrossCoreWaitFlag(SYNC_C2_V2_FLAG);
                        ProcessVec2(loop - N_BUFFER);
                    }
                }
            }

            if (!IsFinish(loop)) {
                CalcParams(loop);
                if ASCEND_IS_AIV {
                    if constexpr (ANTIQUANT) {
                        ProcessVec0(loop);
                        CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(SYNC_V0_C1_FLAG);
                    }
                }
                if ASCEND_IS_AIC {
                    if constexpr (ANTIQUANT) {
                        CrossCoreWaitFlag(SYNC_V0_C1_FLAG);
                    }
                    if constexpr (ANTIQUANT) {
                        DO_DUMP_DATA(queryPreProcessResGm[(loop % PRE_LOAD_NUM) * bmm2ResUbSize], 1, extraInfo[loop % PRE_LOAD_NUM].actDealBN2Num * msdIterNum * gSize * headDimAlign); 
                    }
                    ProcessMm1(loop);
                    DO_DUMP_DATA(mm1ResGm[(loop % PRE_LOAD_NUM) * mmResUbSize], 2, extraInfo[loop % PRE_LOAD_NUM].actDealBN2Num * msdIterNum * gSize * singleProcessSInnerSizeAlign);
                    CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_C1_V1_FLAG);
                }
            }
        }

        // stage2
        for (uint32_t j = 0; j < N_BUFFER; j++) {
            uint32_t loop = i + j;
            if (!IsFinish(loop)) {
                if ASCEND_IS_AIV {
                    CrossCoreWaitFlag(SYNC_C1_V1_FLAG);
                    ProcessVec1(loop);
                    CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(SYNC_V1_C2_FLAG);
                }
                if ASCEND_IS_AIC {
                    CrossCoreWaitFlag(SYNC_V1_C2_FLAG);
                    DO_DUMP_DATA(vec1ResGm[(loop % PRE_LOAD_NUM) * mmResUbSize], 3, extraInfo[loop % PRE_LOAD_NUM].actDealBN2Num * msdIterNum * gSize * singleProcessSInnerSizeAlign);
                    ProcessMm2(loop);
                    DO_DUMP_DATA(mm2ResGm[(loop % PRE_LOAD_NUM) * bmm2ResUbSize], 4, extraInfo[loop % PRE_LOAD_NUM].actDealBN2Num * msdIterNum * gSize * headDimAlign);
                    CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_C2_V2_FLAG);
                }
            }
        }

        // tail
        if ASCEND_IS_AIV {
            if (i + N_BUFFER >= loopTimes) {
                for (uint32_t j = 0; j < N_BUFFER; j++) {
                    uint32_t loop = i + j;
                    if (!IsFinish(loop)) {
                        CrossCoreWaitFlag(SYNC_C2_V2_FLAG);
                        ProcessVec2(loop);
                    }
                }
            }
        }
    }

#ifndef USE_MM_API
    if ASCEND_IS_AIC {
        // GetTPipePtr()->ReleaseEventID<HardEvent::M_MTE1>(mte1WaitMmadEventIds[0]);
        // GetTPipePtr()->ReleaseEventID<HardEvent::M_MTE1>(mte1WaitMmadEventIds[1]);
        // GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_M>(mmadWaitMte1EventIds[0]);
        // GetTPipePtr()->ReleaseEventID<HardEvent::MTE1_M>(mmadWaitMte1EventIds[1]);
        // GetTPipePtr()->ReleaseEventID<HardEvent::M_FIX>(fixpipeWaitMmadEventIds);
        // GetTPipePtr()->ReleaseEventID<HardEvent::FIX_M>(mmadWaitFixpipeEventIds);
        // l1aBufferManager.Destory();
        // l1bBufferManager.Destory();
        l0aBufferManager.Destory();
        l0bBufferManager.Destory();
        l0cBufferManager.Destory();
    }
#endif
}

#endif // INCRE_FLASH_ATTENTION_S2_FULL_LOAD
