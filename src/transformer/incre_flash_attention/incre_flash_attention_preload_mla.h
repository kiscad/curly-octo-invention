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
 * \file incre_flash_attention_preload_mla.h
 * \brief
 */
#ifndef INCRE_FLASH_ATTENTION_PRELOAD_MLA
#define INCRE_FLASH_ATTENTION_PRELOAD_MLA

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

#define PRE_LOAD_NUM_MLA 2
struct ExtraInfoMla {
    uint32_t loop;
    uint32_t bIdx;
    uint32_t n2Idx;
    uint32_t gIdx;
    uint32_t s2Idx;
    uint32_t bn2IdxInCurCore;
    uint32_t curSInnerLoopTimes;
    uint64_t tensorAOffset;
    uint64_t tensorBOffset;
    uint64_t tensorARopeOffset;
    uint64_t tensorBRopeOffset;
    uint64_t attenOutOffset;
    uint64_t pseShiftCoreOffset;
    uint64_t attenMaskOffset;
    uint64_t antiqKeyParamOffset;
    uint64_t antiqValueParamOffset;
    uint64_t antiqKeyParamOffsetPerToken;
    uint64_t antiqValueParamOffsetPerToken;
    uint64_t perChannelQuantOffset;
    uint32_t actualSingleProcessSInnerSize;
    uint32_t actualSingleProcessSInnerSizeAlign;
    bool isFirstSInnerLoop;
    bool needSetOrgShape;
    bool isChangeBatch;
    uint32_t s2BatchOffset;
    uint32_t gSize;
    uint32_t s1Size;
    uint32_t s2Size;
    uint32_t gSizeV;
    uint32_t gSizeVStart;
    // ExtraInfoMla() {
    //   loop = 0;
    //   bIdx = 0;
    //   n2Idx = 0;
    //   s2Idx = 0;
    //   bn2IdxInCurCore = 0;
    //   curSInnerLoopTimes = 0;
    //   tensorAOffset = 0;
    //   tensorBOffset = 0;
    //   attenOutOffset = 0;
    //   pseShiftCoreOffset = 0;
    //   attenMaskOffset = 0;
    //   antiqKeyParamOffset = 0;
    //   antiqValueParamOffset = 0;
    //   antiqKeyParamOffsetPerToken = 0;
    //   antiqValueParamOffsetPerToken = 0;
    //   perChannelQuantOffset = 0;
    //   actualSingleProcessSInnerSize = 0;
    //   actualSingleProcessSInnerSizeAlign = 0;
    //   isFirstSInnerLoop = false;
    //   needSetOrgShape = false;
    //   isChangeBatch = false;
    //   s2BatchOffset = 0;
    // }
};

typedef struct {
    uint32_t bidx;
    uint32_t nidx;
    uint32_t gidx;
    uint32_t s2idx;
    uint32_t s2loops;
    uint32_t s2SizeTail;
    uint32_t s1Size;
    uint32_t s2Size;
} TaskContext;


template <typename IFAT> class IncreFlashAttentionAttenPreloadMla {
public:
    __aicore__ inline IncreFlashAttentionAttenPreloadMla(){};
    __aicore__ inline void Init(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
                                __gm__ uint8_t *pseShift, __gm__ uint8_t *attenMask, __gm__ uint8_t *actualSeqLengths,
                                __gm__ uint8_t *blockTable, __gm__ uint8_t *kvPaddingSize,
                                __gm__ uint8_t *queryRope, __gm__ uint8_t *keyRope,
                                __gm__ uint8_t *attentionOut,
                                __gm__ uint8_t *softmaxLse, __gm__ uint8_t *workspace,
                                const IncreFlashAttentionTilingData *__restrict tiling, __gm__ uint8_t *gmTiling,
                                TPipe *tPipe, bool isPrefix = false);
    __aicore__ inline void InitQuant(__gm__ uint8_t *deqScale1, __gm__ uint8_t *quantScale1, __gm__ uint8_t *deqScale2,
                                     __gm__ uint8_t *quantScale2, __gm__ uint8_t *quantOffset2,
                                     __gm__ uint8_t *antiquantScale, __gm__ uint8_t *antiquantOffset,
                                     __gm__ uint8_t *keyAntiquantScale, __gm__ uint8_t *keyAntiquantOffset,
                                     __gm__ uint8_t *valueAntiquantScale, __gm__ uint8_t *valueAntiquantOffset,
                                     __gm__ uint8_t *workspace);
    __aicore__ inline void InitAntiquant(__gm__ uint8_t *antiquantScale, __gm__ uint8_t *antiquantOffset,
                                     __gm__ uint8_t *keyAntiquantScale, __gm__ uint8_t *keyAntiquantOffset,
                                     __gm__ uint8_t *valueAntiquantScale, __gm__ uint8_t *valueAntiquantOffse);
    __aicore__ inline void InitPostQuant(__gm__ uint8_t *deqScale1, __gm__ uint8_t *quantScale1, __gm__ uint8_t *deqScale2,
                                     __gm__ uint8_t *quantScale2, __gm__ uint8_t *quantOffset2);
    __aicore__ inline void Process();
    __aicore__ inline bool IsFinish(uint32_t loop);

    __aicore__ inline void InitPrefix(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
                                      __gm__ uint8_t *pseShift, __gm__ uint8_t *attenMask,
                                      __gm__ uint8_t *actualSeqLengths, __gm__ uint8_t *blockTable,
                                      __gm__ uint8_t *kvPaddingSize, __gm__ uint8_t *attentionOut,
                                      __gm__ uint8_t *softmaxLse, __gm__ uint8_t *workspace,
                                      const IncreFlashAttentionTilingDataPrefix *__restrict tiling,
                                      __gm__ uint8_t *gmTiling, TPipe *tPipe);
    __aicore__ inline void ProcessSysPrefixCombine();

    // 中间计算数据类型为float，高精度模式
    using T = float;

    using Q_T = typename IFAT::queryType;
    using KV_T = typename IFAT::kvType;
    using OUT_T = typename IFAT::outputType;
    using ORIGIN_T = typename IFAT::orginalType;
    static constexpr bool PAGE_ATTENTION = IFAT::pageAttention;
    static constexpr bool KV_CONTINUOUS = IFAT::kvContinuous;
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

protected:
    const IncreFlashAttentionTilingData *__restrict tilingData = nullptr;
    TPipe *pipe = nullptr;

    GlobalTensor<Q_T> queryGm;
    GlobalTensor<KV_T> keyGm;
    GlobalTensor<KV_T> valueGm;
    GlobalTensor<Q_T>  qRopeGm;
    GlobalTensor<KV_T> kRopeGm;

    GlobalTensor<OUT_T> attentionOutGm;
    GlobalTensor<float> softmaxLseGm;
    GlobalTensor<int32_t> blockTableGm;

    // atten mask
    GlobalTensor<bool> attenMaskBoolGm;

    // PSE
    GlobalTensor<pseShiftType> pseShiftGm;

    // antiquant
    // GlobalTensor<ANTIQ_PARAMS_T> keyAntiqOffsetGm[PRE_LOAD_NUM_MLA];
    // GlobalTensor<ANTIQ_PARAMS_T> keyAntiqScaleGm[PRE_LOAD_NUM_MLA];
    // GlobalTensor<ANTIQ_PARAMS_T> valueAntiqOffsetGm[PRE_LOAD_NUM_MLA];
    // GlobalTensor<ANTIQ_PARAMS_T> valueAntiqScaleGm[PRE_LOAD_NUM_MLA];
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
    GlobalTensor<Q_T> prefixQueryPreProcessResGm; // no
    GlobalTensor<KV_T> queryPreProcessResGm;
    GlobalTensor<MM_OUT_T> mm1ResGm;
    GlobalTensor<KV_T> vec1ResGm;
    GlobalTensor<MM_OUT_T> mm2ResGm;
    GlobalTensor<T> vec2ResGm;
    // GlobalTensor<KV_T> queryPreProcessResGm[PRE_LOAD_NUM_MLA];
    // GlobalTensor<MM_OUT_T> mm1ResGm[PRE_LOAD_NUM_MLA];
    // GlobalTensor<KV_T> vec1ResGm[PRE_LOAD_NUM_MLA];
    // GlobalTensor<MM_OUT_T> mm2ResGm[PRE_LOAD_NUM_MLA];
    // GlobalTensor<T> vec2ResGm[PRE_LOAD_NUM_MLA];
    GlobalTensor<T> accumOutGm; // no
    GlobalTensor<T> lseSumFdGm; // no
    GlobalTensor<T> lseMaxFdGm; // no

    GlobalTensor<uint32_t> bmm1CallBackDataGm;
    GlobalTensor<uint32_t> bmm2CallBackDataGm;

    // kv_left_padding
    GlobalTensor<int64_t> kvPaddingSizeGm;

    // queue
    TQue<QuePosition::VECIN, 1> inputQue1;   // 32K, inque
    TQue<QuePosition::VECIN, 1> inputQue2;   // 16K, inque
    TQue<QuePosition::VECOUT, 1> outputQue1; // 32K, outque
    TQue<QuePosition::VECOUT, 1> outputQue2; // 8K, outque

    TQue<QuePosition::A1, 1> inputQueL1A;
    TQue<QuePosition::B1, 1> inputQueL1B;

    TBuf<TPosition::A1> queryBufL1;
    LocalTensor<Q_T> qL1Tensor;
    // BufferManager<TPosition::A1, 1> qBufManager;

    TBuf<TPosition::A1> kvBufL1;
    LocalTensor<KV_T> kvL1Tensor;
    // BufferManager<TPosition::A1, 1> kvBufManager[2];

    TBuf<TPosition::A1> pBufL1;
    LocalTensor<KV_T> pL1Tensor;
    BufferManager<TPosition::A1, 2> pBufManager;

    TBuf<TPosition::A2> tmpBufL0A;
    LocalTensor<KV_T> aL0TensorPingPong;
    // BufferManager<TPosition::A2, 2> l0aBufferManager;
    // L0_B
    TBuf<TPosition::B2> tmpBufL0B;
    LocalTensor<KV_T> bL0TensorPingPong;
    // BufferManager<TPosition::B2, 2> l0bBufferManager;
    // L0_C
    TBuf<TPosition::CO1> tmpBufL0C;
    LocalTensor<MM_OUT_T> cL0TensorPingPong;
    // BufferManager<TPosition::CO1, 2> l0cBufferManager;

    // 临时tbuf
    TBuf<> tmpBuff1; // 32K
    TBuf<> tmpBuff2; // 32K
    TBuf<> tmpBuff3; // 2K

    // 常驻tbuf
    TBuf<> antiqScaleBuff;            // 4K
    TBuf<> antiqOffsetBuff;           // 4K
    TBuf<> qAmaxBuff[PRE_LOAD_NUM_MLA];   // PRE_LOAD_NUM_MLA * (2K + 256B)
    TBuf<> softmaxResAmaxBuff[PRE_LOAD_NUM_MLA];        // 2K + 256B
    TBuf<> qRowSumBuff[PRE_LOAD_NUM_MLA];               // 2K + 256B
    TBuf<> softmaxResRowSumBuff[PRE_LOAD_NUM_MLA];      // 2K + 256B
    // TBuf<> softmaxMaxBuff[PRE_LOAD_NUM_MLA]; // PRE_LOAD_NUM_MLA * 2K
    // TBuf<> softmaxExpBuff[PRE_LOAD_NUM_MLA]; // PRE_LOAD_NUM_MLA * 2K
    // TBuf<> softmaxSumBuff[PRE_LOAD_NUM_MLA]; // PRE_LOAD_NUM_MLA * 2K

    TBuf<> softmaxMaxBuff; // PRE_LOAD_NUM_MLA * 2K
    TBuf<> softmaxExpBuff; // PRE_LOAD_NUM_MLA * 2K
    TBuf<> softmaxSumBuff; // PRE_LOAD_NUM_MLA * 2K

    TBuf<> softmaxMaxDefaultBuff;     // 2K
    TBuf<> softmaxSumDefaultBuff;     // 2K
    TBuf<> bmm1PageAttentionDataBuff; // 64B
    TBuf<> bmm2PageAttentionDataBuff; // 64B

    // LocalTensor<T> softmaxMaxUb[PRE_LOAD_NUM_MLA];
    // LocalTensor<T> softmaxSumUb[PRE_LOAD_NUM_MLA];
    // LocalTensor<T> softmaxExpUb[PRE_LOAD_NUM_MLA];

    LocalTensor<T> softmaxMaxUb;
    LocalTensor<T> softmaxSumUb;
    LocalTensor<T> softmaxExpUb;

    LocalTensor<T> softmaxMaxDefaultUb;
    LocalTensor<T> softmaxSumDefaultUb;

    LocalTensor<uint32_t> bmm1PageAttentionDataUb;
    LocalTensor<uint32_t> bmm2PageAttentionDataUb;

    // antiquant msd
    LocalTensor<T> aMaxBmm1Ub[PRE_LOAD_NUM_MLA];
    LocalTensor<T> aMaxBmm2Ub[PRE_LOAD_NUM_MLA];
    // LocalTensor<T> softmaxResRowSumUb;
    LocalTensor<T> softmaxScaleResRowSumUb[PRE_LOAD_NUM_MLA];
    LocalTensor<T> antiqScaleUb;
    LocalTensor<T> antiqOffsetUb;
    LocalTensor<T> qRowSumUb[PRE_LOAD_NUM_MLA];

    // sys prefix tmpBuffer
    GlobalTensor<T> sysPrefixAttenOutGm;
    GlobalTensor<T> usrPromptAttenOutGm;
    GlobalTensor<T> lseSumGm;
    GlobalTensor<T> lseMaxGm;
    GlobalTensor<T> msdRowMax1Gm;
    GlobalTensor<T> msdRowMax2Gm;
    GlobalTensor<T> msdRowSum1Gm;
    GlobalTensor<T> msdRowSum2Gm;
    GlobalTensor<T> softmaxRowMaxGm;
    GlobalTensor<T> softmaxRowSumGm;
    GlobalTensor<T> softmaxRowExpGm;

    uint64_t msdRowMaxSize = 0;
    uint64_t msdRowSumSize = 0;
    uint64_t softmaxMaxSumExpSize = 0;

    uint64_t sysPrefixLen = 0;
    uint32_t formerCoreNumSp = 0;
    uint32_t blockSplitBn2RangeSp = 0;
    uint32_t tailBlockSplitBn2RangeSp = 0;
    uint32_t usedCoreNumSp = 0;
    bool calcSysPrefixFlag = false;
    uint32_t batchSizeQ = 0;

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

    // for workspace pingpong
    const uint32_t dbWorkspaceRatio = PRE_LOAD_NUM_MLA;

    __gm__ uint8_t *keyPtr = nullptr;
    __gm__ uint8_t *valuePtr = nullptr;

    __gm__ uint8_t *key_ = nullptr;
    __gm__ uint8_t *value_ = nullptr;

    uint32_t tmpBlockIdx = 0U;
    uint32_t aiCoreIdx = 0U;
    __gm__ uint8_t *blocktablePtr = nullptr;
    __gm__ uint32_t *bmm1CallBackDataPtr = nullptr;
    __gm__ uint32_t *bmm2CallBackDataPtr = nullptr;

    // tilingdata
    uint64_t singleProcessSInnerSize = 0U;
    uint32_t sInnerLoopTimes = 0U;
    uint64_t singleProcessSInnerSizeTail = 0U;
    uint32_t formerCoreNum = 0U;
    uint32_t usedCoreNum = 0U;
    uint32_t bIdx = 0U;
    uint32_t n2Idx = 0U;

    uint32_t mmResUbSize = 0U;
    uint32_t bmm2ResUbSize = 0U;
    uint32_t batchContinuous = 0U;

    uint64_t batchSize = 0ULL;
    uint64_t qHeadNum = 0ULL;
    uint64_t kvHeadNum = 0ULL;
    uint64_t gSize = 0ULL;
    
    uint64_t actS1Size = 1ULL;
    uint64_t gSizeSub = 0ULL;
    uint64_t gSizeTail = 0ULL;
    uint64_t gOuter = 1ULL;
    uint64_t gIdx = 0ULL;

    uint64_t gSizeVector = 0ULL;
    uint64_t gSizeStart = 0ULL;
    uint64_t kvSeqSize = 0ULL;
    uint64_t qSeqSize = 1ULL;
    uint64_t headDim = 0ULL;
    uint64_t headDimAlign = 0ULL;

    uint64_t headDimRope = 64ULL;

    // pageAttention
    uint32_t kvCacheBlockSize = 0;
    uint32_t maxBlockNumPerBatch = 0;
    uint64_t s2BatchBaseOffset = 0;

    // 是否返回lse
    bool softmaxLseFlag;

    // attention mask
    bool attenMaskFlag = false;
    uint32_t selectWithByteMaskTmpMinSize = 0U;
    uint32_t attenMaskSizeAlign = 0U;
    // pse mask
    bool pseShiftFlag = false;
    uint32_t pseShiftB = 0U;
    uint32_t pseShiftS = 0U;
    uint64_t pseShiftOffset = 0U;
    uint64_t pseShiftCoreOffset = 0ULL;
    uint32_t pseMaskSizeAlign = 0U;
    // offset
    uint64_t tensorACoreOffset = 0ULL;
    uint64_t tensorBCoreOffset = 0ULL;
    uint64_t tensorARopeCoreOffset = 0ULL;
    uint64_t tensorBRopeCoreOffset = 0ULL;
    uint64_t tensorBOffset = 0ULL;
    uint64_t valueOffset = 0ULL;
    uint64_t attenOutOffset = 0ULL;
    uint64_t antiqParamOffset = 0ULL;
    uint64_t attenMaskOffset = 0ULL;
    uint64_t attenMaskCoreOffset = 0ULL;
    uint64_t antiqKeyParamCoreOffsetPerToken = 0ULL;
    uint64_t antiqParamOffsetPerToken = 0ULL;
    uint64_t attenMaskSize = 0ULL;
    uint64_t antiqSeqSize = 0ULL;

    // splitKV
    uint32_t splitKVNum = 0U;
    uint32_t s2Idx = 0U;
    uint32_t s2IdxFD = 0U;
    uint64_t sInnerLoopSize = 0ULL;
    uint32_t actualCombineLoopSize = 0U;
    uint64_t combineLseOffset = 0ULL;
    uint64_t combineAccumOutOffset = 0ULL;
    bool flashDecodeFlag = false;

    uint64_t curActualSeqLen = 0ULL;
    uint64_t curSingleProcessSInnerSizeAlign = 0ULL;
    uint64_t actualSingleProcessSInnerSize = 0ULL;
    uint64_t actualSingleProcessSInnerSizeAlign = 0ULL;
    uint32_t beforeBlockSplitBn2Nums = 0U;
    uint32_t bn2LoopTimes = 0U;

    uint32_t actualLenDims = 0U;
    // out quant
    bool isPerChnU8Out = false;
    bool isOutQuantTypeBf16 = false;
    float quantScale2Value = 0;
    float quantOffset2Value = 0;
    bool isQuantOffset2Exist = false;
    uint64_t perChannelQuantOffset = 0ULL;
    /////////////////////////////////////////////////////////zzzzzzzzzzzzz

    // 记录当前轮的bIdx nIdx s2Idx actualLen
    uint32_t bn2IdxInCurCore = 0;
    uint32_t bn2s2LoopTimes = 0;

    uint32_t qL1BufIter = 0;
    uint32_t kvL1BufIter = 0;
    uint32_t pL1BufIter = 0;
    uint32_t aL0BufIter = 0;
    uint32_t bL0BufIter = 0;
    uint32_t cL0BufIter = 0;

    __aicore__ inline void InitValueGm(uint32_t bIdx);
    __aicore__ inline void InitKeyGm(uint32_t bIdx);
    __aicore__ inline void CalcParams(uint32_t loop, ExtraInfoMla &info, TaskContext &task);
    // __aicore__ inline void CopyKeyAntiquantParams(uint32_t loop);
    // __aicore__ inline void CopyValueAntiquantParams(uint32_t loop);
    // __aicore__ inline void AntiquantKey(uint32_t loop);
    // __aicore__ inline void AntiquantValue(uint32_t loop);
    // __aicore__ inline void CopyQueryToL1(uint32_t loop);
    __aicore__ inline void ComputeMm1(const ExtraInfoMla &info);
    __aicore__ inline void ProcessVec1L(const ExtraInfoMla &info);
    __aicore__ inline void ComputeMm2(const ExtraInfoMla &info);
    __aicore__ inline void ProcessVec2L(const ExtraInfoMla &info);
      __aicore__ inline void SetLoopTimes();
    __aicore__ inline void QueryPreProcessL(const ExtraInfoMla &info);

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
                                          uint32_t subNid, uint32_t subKSize, uint32_t subNSize);
    __aicore__ inline void CopyInMm2BToL1ForPA(LocalTensor<KV_T>& bL1Tensor, const uint64_t valueGmBaseOffset,
        uint32_t copyTotalRowCntAlign, uint32_t copyStartRowCnt, uint32_t nActCopyRowCount,
        uint32_t copyStartColumnCount, uint32_t copyColumnCount);

    __aicore__ inline void LoadDataMm1A(LocalTensor<KV_T>& aL0Tensor, LocalTensor<KV_T>& aL1Tensor, uint32_t idx, uint32_t mSize, uint32_t kSize);
    __aicore__ inline void LoadDataMm1B(LocalTensor<KV_T>& bL0Tensor, LocalTensor<KV_T>& bL1Tensor, uint32_t idx, uint32_t kSize, uint32_t nSize);
    __aicore__ inline void LoadDataMm2A(LocalTensor<KV_T>& aL0Tensor, LocalTensor<KV_T>& aL1Tensor, uint32_t mSize, uint32_t subKid, uint32_t subKSize);
    __aicore__ inline void LoadDataMm2B(LocalTensor<KV_T>& bL0Tensor, LocalTensor<KV_T>& bL1Tensor, uint32_t idx, uint32_t nSize, uint32_t kSize);
    /////////////////////////////////////////////////////////

    bool curActSeqLenIsZero = false;
    // PA
    const uint32_t mmPACallBackDataSize = 64U;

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

    __aicore__ inline void InitTilingData();
    __aicore__ inline void InitCalcParams();
    __aicore__ inline void InitCalcParamsEach();
    __aicore__ inline void InitBuffers();
    __aicore__ inline void InitActualSeqLen(__gm__ uint8_t *actualSeqLengths);
    __aicore__ inline void GetActualSeqLen(uint32_t bIdx);
    __aicore__ inline void UpdateInnerLoopCond();
    __aicore__ inline void DealActSeqLenIsZero(uint32_t bIdx, uint32_t n2Idx);
    __aicore__ inline void CalculateSUnitSize();
    __aicore__ inline bool ComputeKVPaddingBeginOffset();

    __aicore__ inline void GetBN2id(const uint32_t bn2Idx);
    __aicore__ inline void GetBN2Gid(const uint32_t bn2gIdx);


    __aicore__ inline void CalcBN2Offset();
    __aicore__ inline void CalcBN2Params();

    __aicore__ inline void CalcSInnerOffsetAndParams(const uint32_t sInnerLoopIdx);
    __aicore__ inline void UpdateOffsetsVec(uint32_t sInnerLoopIdx);

    __aicore__ inline void AttenMaskCopyIn(uint64_t offset, uint32_t dealRowCount, uint32_t actualColumnCount);
    __aicore__ inline void AttenMaskCopyIn(const ExtraInfoMla& info);

    __aicore__ inline void CopyAntiquantScale(LocalTensor<T> &castUb, GlobalTensor<Q_T> srcGm, uint64_t offset);

    __aicore__ inline void CopyAntiquantParamsPerToken(GlobalTensor<ANTIQ_PARAMS_T> srcGm, uint64_t offset,
                                                       uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void CopyAntiquantParamsPerTokenHead(GlobalTensor<ANTIQ_PARAMS_T> srcGm, uint64_t offset,
                                                           uint32_t columnCount);
    __aicore__ inline void CopyAntiquantParamsPerTokenParamsPagedAttention(GlobalTensor<ANTIQ_PARAMS_T> srcGm,
                                                                           uint64_t offset, uint32_t actualColumnCount);
    __aicore__ inline void CopyAntiqQuery(LocalTensor<T> &queryCastUb, uint64_t qOffset, uint32_t dealRowCount,
                                          uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void AbsRowMax(LocalTensor<T> &tmpAMaxRes, LocalTensor<T> &srcUb, LocalTensor<T> tmpAUb,
                                     uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void AntiquantAIterExpand(GlobalTensor<KV_T> dstGm, LocalTensor<T> &tmpA1, LocalTensor<T> &tmpA2,
                                                uint32_t calcSize, bool isFirst, uint64_t outOffset);
    __aicore__ inline void AntiquantMatmulPreProcess(GlobalTensor<KV_T> dstGm, LocalTensor<T> aMaxResUb,
                                                     LocalTensor<T> srcUb, LocalTensor<T> tmpAFloorUb,
                                                     uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount,
                                                     uint32_t actualColumnCount);
    __aicore__ inline void AntiquantSoftmaxResPreProcess(GlobalTensor<KV_T> dstGm, LocalTensor<T> srcUb,
                                                         LocalTensor<T> tmpAFloorUb, uint32_t startRow,
                                                         uint32_t dealRowCount, uint32_t columnCount,
                                                         uint32_t actualColumnCount);
    __aicore__ inline void DealQueryPreProcessBaseBlock(const ExtraInfoMla &info, uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount,
                                                        uint32_t actualColumnCount);
    __aicore__ inline void DealQueryPreProcessBaseBlockPerToken(const ExtraInfoMla &info, uint32_t startRow, uint32_t dealRowCount,
                                                                uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void QueryPreProcessInner(const ExtraInfoMla &info);

    __aicore__ inline void FlashDecodeCompute();
    __aicore__ inline void SetMMOrgShape();
    // __aicore__ inline void SetMMOrgShapeCommon(ExtraInfoMla &info);
    __aicore__ inline void SetMM1OrgShape(ExtraInfoMla &info);
    __aicore__ inline void SetMM2OrgShape(ExtraInfoMla &info);
    __aicore__ inline void SysPrefixSetMMOrgShape();
    __aicore__ inline void Bmm1Compute(const uint32_t bn2Idx, const uint32_t sInnerLoopIdx);
    __aicore__ inline void Bmm2Compute(const uint32_t bn2Idx, const uint32_t sInnerLoopIdx);
    __aicore__ inline void Bmm1ComputeCommon(const uint32_t bn2Idx, const uint32_t sInnerLoopIdx);
    __aicore__ inline void Bmm2ComputeCommon(const uint32_t bn2Idx, const uint32_t sInnerLoopIdx);
    __aicore__ inline void SysPrefixBmm1Compute(const uint32_t bn2Idx, const uint32_t sInnerLoopIdx);
    __aicore__ inline void SysPrefixBmm2Compute(const uint32_t bn2Idx, const uint32_t sInnerLoopIdx);

    __aicore__ inline void DealBmm1ResBaseBlock(const ExtraInfoMla &info, uint32_t startRow, uint32_t dealRowCount,
                                                uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void DealAntiqBmm1ResBaseBlock(const ExtraInfoMla &info, uint32_t startRow,
                                                     uint32_t dealRowCount, uint32_t columnCount,
                                                     uint32_t actualColumnCount);
    __aicore__ inline void DealAntiqBmm1ResBaseBlockPerToken(const ExtraInfoMla &info, uint32_t startRow,
                                                             uint32_t dealRowCount, uint32_t columnCount,
                                                             uint32_t actualColumnCount);
    __aicore__ inline void AntiquantMatmulResCombine(LocalTensor<T> bmmResUb, GlobalTensor<MM_OUT_T> srcGm,
                                                     uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount,
                                                     uint32_t actualColumnCount);
    // __aicore__ inline void ProcessVec1(const uint32_t sInnerLoopIdx);
    __aicore__ inline void ProcessVec1Inner(const ExtraInfoMla &info);
    __aicore__ inline void PreProcessVec1(uint32_t sInnerLoopIdx);
    __aicore__ inline void PostProcessVec1();

    __aicore__ inline void DealBmm2ResBaseBlock(const ExtraInfoMla &info, uint32_t startRow, uint32_t dealRowCount,
                                                uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void DealAntiqBmm2ResBaseBlock(const ExtraInfoMla &info, uint32_t startRow,
                                                     uint32_t dealRowCount, uint32_t columnCount,
                                                     uint32_t actualColumnCount);
    __aicore__ inline void DealAntiqBmm2ResBaseBlockPerToken(const ExtraInfoMla &info,  uint32_t startRow,
                                                             uint32_t dealRowCount, uint32_t columnCount,
                                                             uint32_t actualColumnCount);
    // __aicore__ inline void ProcessVec2(const uint32_t sInnerLoopIdx);
    __aicore__ inline void ProcessVec2Inner(const ExtraInfoMla &info);
    // __aicore__ inline void PreProcessVec2(uint32_t sInnerLoopIdx);
    // __aicore__ inline void SInnerLoopFunc(const uint32_t bn2Idx, const uint32_t sInnerLoopIdx);

    __aicore__ inline void SoftmaxFlashV2Compute(const ExtraInfoMla &info, LocalTensor<T> &mmResUb, LocalTensor<uint8_t> &softmaxTmpUb,
                                                 uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount,
                                                 uint32_t actualColumnCount);
    __aicore__ inline void PseShiftCopyIn(const ExtraInfoMla &info, uint32_t startRow, uint32_t rowCount, uint32_t actualColumnCount);
    __aicore__ inline void ElewiseCompute(const ExtraInfoMla &info, LocalTensor<T> &mmResUb, TBuf<> &tmpBuf, uint32_t startRow,
                                          uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);

    __aicore__ inline void Bmm2DataCopyOut(uint64_t attenOutOffset, LocalTensor<OUT_T> &attenOutUb, uint32_t startRow, uint32_t dealRowCount,
                                           uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void Bmm2DataCopyOutTrans(const ExtraInfoMla& info, LocalTensor<OUT_T> &attenOutUb, uint32_t startRow, uint32_t dealRowCount,
                                           uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void Bmm2CastAndCopyOut(const ExtraInfoMla &info, LocalTensor<T> &bmm2ResUb, uint32_t startRow, uint32_t dealRowCount,
                                              uint32_t columnCount, uint32_t actualColumnCount);

    __aicore__ inline void CombineSplitKVRes();
    __aicore__ inline void CopyAccumOutIn(uint32_t splitKVIndex, uint32_t startRow, uint32_t dealRowCount);
    __aicore__ inline void CopyLseIn(uint32_t startRow, uint32_t dealRowCount);
    __aicore__ inline void ComputeLogSumExpAndCopyToGm(const ExtraInfoMla &info, LocalTensor<T> &softmaxMaxUb, LocalTensor<T> &softmaxSumUb);
    __aicore__ inline void SoftmaxLseCopyOut(LocalTensor<T> &softmaxMaxUb, LocalTensor<T> &softmaxSumUb);
    __aicore__ inline void Bmm2FDDataCopyOut(const ExtraInfoMla &info, LocalTensor<T> &bmm2ResUb, uint32_t startRow, uint32_t dealRowCount,
                                             uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void ComputeScaleValue(LocalTensor<T> &lseSum, LocalTensor<T> &lseMax, uint32_t startRow,
                                             uint32_t dealRowCount);
    __aicore__ inline void ReduceFinalRes(LocalTensor<T> &dst, LocalTensor<T> &lseLocal, uint32_t startRow,
                                          uint32_t dealRowCount);
    __aicore__ inline void CopyFinalResOut(LocalTensor<T> &accumOutLocal, uint32_t startRow, uint32_t dealRowCount);
    __aicore__ inline void PostQuant(uint64_t perChannelQuantOffset, LocalTensor<T> &bmm2ResUb, LocalTensor<int8_t> &bmm2ResUbInt8, uint32_t startRow,
                                     uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);
    __aicore__ inline void InitAllZeroOutput(uint32_t bIdx, uint32_t n2Idx);
    __aicore__ inline void SysPrefixInitAllZeroOutput();
    __aicore__ inline void InitAllZeroInt8Output(uint32_t bIdx, uint32_t n2Idx);
    __aicore__ inline uint64_t SeqLenFromTensorList(uint32_t bIdx);

    __aicore__ inline void SysPrefixAttenResCombine();
    __aicore__ inline void SysPrefixLseToScales(LocalTensor<T> &lseSum, LocalTensor<T> &lseMax);
    __aicore__ inline void SysPrefixAttenReduce(LocalTensor<T> &dst, GlobalTensor<T> &atten1, GlobalTensor<T> &atten2,
                                                LocalTensor<T> scales, uint32_t startRow, uint32_t rows);
    __aicore__ inline void SysPrefixAttenOutput(GlobalTensor<OUT_T> &dst, LocalTensor<T> &attenOut, uint32_t startRow,
                                                uint32_t rows);
    __aicore__ inline void SysPrefixSaveLse(uint32_t bIndex, uint32_t n2Index, LocalTensor<T> &softmaxSumUb,
                                            LocalTensor<T> &softmaxMaxUb, uint32_t start, uint32_t count,
                                            bool isPrefix);
    __aicore__ inline void SysPrefixSaveLseFd(LocalTensor<T> &lseSum, LocalTensor<T> &lseMax, uint32_t start,
                                              uint32_t count);
    __aicore__ inline void SysPrefixSaveLseFA();
    __aicore__ inline void SysPrefixSaveAttenRes(uint32_t bIndex, uint32_t n2Index, LocalTensor<T> &bmm2ResUb,
                                                 uint32_t startRow, uint32_t rows, bool isPrefix);

    __aicore__ inline void SysPrefixSaveZeroLse(uint32_t bIndex, uint32_t n2Index, bool isPrefix);
    __aicore__ inline void SysPrefixSaveZeroAttenRes(uint32_t bIndex, uint32_t n2Index, bool isPrefix);

    __aicore__ inline void SysPrefixSaveMsdMax1(uint32_t bIndex);
    __aicore__ inline void SysPrefixLoadMsdMax1(uint32_t bIndex);

    __aicore__ inline void SysPrefixSaveMsdMax2(uint32_t bIndex);
    __aicore__ inline void SysPrefixLoadMsdMax2(uint32_t bIndex);

    __aicore__ inline void SysPrefixSaveMsdSum1(uint32_t bIndex);
    __aicore__ inline void SysPrefixLoadMsdSum1(uint32_t bIndex);

    __aicore__ inline void SysPrefixSaveMsdSum2(uint32_t bIndex);
    __aicore__ inline void SysPrefixLoadMsdSum2(uint32_t bIndex);

    __aicore__ inline void SysPrefixSaveSoftmaxMax(uint32_t bIndex);
    __aicore__ inline void SysPrefixLoadSoftmaxMax(uint32_t bIndex);

    __aicore__ inline void SysPrefixSaveSoftmaxSum(uint32_t bIndex);
    __aicore__ inline void SysPrefixLoadSoftmaxSum(uint32_t bIndex);

    __aicore__ inline void SysPrefixSaveSoftmaxExp(uint32_t bIndex);
    __aicore__ inline void SysPrefixLoadSoftmaxExp(uint32_t bIndex);

    __aicore__ inline void CopyDataInByQueue1(LocalTensor<T> &dst, const GlobalTensor<T> &src, size_t size);
    __aicore__ inline void CopyDataInByQueue2(LocalTensor<T> &dst, const GlobalTensor<T> &src, size_t size);

    __aicore__ inline void CopyGmToFixedUb(LocalTensor<T> &dst, const GlobalTensor<T> &src, size_t size);
    __aicore__ inline void CopyFixedUbToGm(const GlobalTensor<T> &dst, const LocalTensor<T> &src, size_t size);
    __aicore__ inline void SoftmaxLseOutput(LocalTensor<T> &lse);

    __aicore__ inline void DealKvInt4ColumnOdd(LocalTensor<T> mmResUb, uint32_t dealRowCount,
        uint32_t columnCount, uint32_t actualColumnCount);
};

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::InitTilingData()
{
    singleProcessSInnerSize = tilingData->increFlashAttentionSingleCoreParams.singleProcessSInnerSize;
    sInnerLoopTimes = tilingData->increFlashAttentionSingleCoreParams.sInnerLoopTimes;
    singleProcessSInnerSizeTail = tilingData->increFlashAttentionSingleCoreParams.singleProcessSInnerSizeTail;
    usedCoreNum = tilingData->increFlashAttentionSingleCoreParams.usedCoreNum;
    formerCoreNum = tilingData->increFlashAttentionSingleCoreParams.formerCoreNum;
    splitKVNum = tilingData->splitKVParams.s2;
    sInnerLoopSize = tilingData->splitKVParams.sInnerLoopSize;
    flashDecodeFlag = splitKVNum > 0;

    mmResUbSize = tilingData->increFlashAttentionSingleCoreTensorSize.mmResUbSize;
    bmm2ResUbSize = tilingData->increFlashAttentionSingleCoreTensorSize.bmm2ResUbSize;

    batchSize = tilingData->baseParams.batchSize;
    kvHeadNum = tilingData->baseParams.kvHeadNum;
    qHeadNum = tilingData->baseParams.qHeadNum;
    gSize = tilingData->baseParams.nNumOfQInOneGroup;
    
    gSizeSub = tilingData->increFlashAttentionSingleCoreParams.groupSplitSize; // 切块大小Gi
    gOuter = (gSize + gSizeSub - 1) / gSizeSub;
    gSizeTail = gSize - (gOuter - 1) * gSizeSub;    
    
    kvSeqSize = tilingData->baseParams.seqSize;
    qSeqSize = tilingData->baseParams.qSeqSize;
    headDim = tilingData->baseParams.headSize;
    batchContinuous = tilingData->baseParams.batchContinuousFlag;
    msdIterNum = tilingData->baseParams.msdIterNum;
    antiquantPerTensorFlag = tilingData->baseParams.antiquantPerTensorFlag;
    antiquantPerHeadFlag = (tilingData->baseParams.antiquantPerHeadFlag == 1);
    antiquantParamsInPagedAttentionFlag = (tilingData->baseParams.antiquantParamsInPagedAttentionFlag == 1);

    headDimAlign = Align(headDim, BYTE_BLOCK);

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

    // 是否输出lse
    softmaxLseFlag = tilingData->baseParams.softmaxLseFlag;

    maxBlockNumPerBatch = tilingData->baseParams.maxBlockNumPerBatch;
    kvCacheBlockSize = tilingData->baseParams.blockSize;
}

#define L1_Q_SIZE  (64 * (512 + 64) * sizeof(Q_T))
#define L1_KV_SIZE (64 * (512 + 64) * sizeof(KV_T))
#define L1_P_SIZE  (64 * 512 * sizeof(KV_T))
#define L0A_PP_SIZE (32 * 1024)
#define L0B_PP_SIZE (32 * 1024)
#define L0C_PP_SIZE (64 * 1024)

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::InitBuffers()
{
    // uint64_t start = (uint64_t)&this->extraInfo;
    // uint64_t size = sizeof(this->extraInfo);
    // uint32_t loops = (size + 63 + start % 64) / 64;

    // for (uint32_t i = 0; i < loops; i++) {
    //     dc_preload((uint64_t *)&this->extraInfo, i * 64);
    // }

    if ASCEND_IS_AIV {
        // queue
        pipe->InitBuffer(inputQue1, 1, BUFFER_SIZE_BYTE_32K);
        pipe->InitBuffer(inputQue2, 1, BUFFER_SIZE_BYTE_16K);
        pipe->InitBuffer(outputQue1, 1, BUFFER_SIZE_BYTE_32K);
        pipe->InitBuffer(outputQue2, 1, BUFFER_SIZE_BYTE_8K);

        // tmpBuff
        pipe->InitBuffer(tmpBuff1, BUFFER_SIZE_BYTE_32K);
        pipe->InitBuffer(tmpBuff2, BUFFER_SIZE_BYTE_32K);
        pipe->InitBuffer(tmpBuff3, BUFFER_SIZE_BYTE_2K);

        // 常驻buffer
        pipe->InitBuffer(antiqScaleBuff, BUFFER_SIZE_BYTE_4K);
        pipe->InitBuffer(antiqOffsetBuff, BUFFER_SIZE_BYTE_4K);
        // 预留空间2K = 64 * 32，支持 gSize = 64
        // brcb 操作每次操作8*32字节输出，startRow接近64时，
        // 输出最多可能超出2k空间7*32字节， 这里预留256B防止越界
        for (int i = 0; i < PRE_LOAD_NUM_MLA; i++) {
#if 0
            pipe->InitBuffer(qAmaxBuff[i], BUFFER_SIZE_BYTE_256B + BUFFER_SIZE_BYTE_256B);
            pipe->InitBuffer(softmaxResAmaxBuff[i], BUFFER_SIZE_BYTE_256B + BUFFER_SIZE_BYTE_256B); // perToken使用,perChannel不需要
            pipe->InitBuffer(qRowSumBuff[i], BUFFER_SIZE_BYTE_256B + BUFFER_SIZE_BYTE_256B); // perToken,systenfix,lse需要使用,perChannel不需要
            pipe->InitBuffer(softmaxResRowSumBuff[i], BUFFER_SIZE_BYTE_256B + BUFFER_SIZE_BYTE_256B); // perToken,systenfix需要使用,perChannel不需要
#endif
        }
        // for (int i = 0; i < PRE_LOAD_NUM_MLA; i++) {
        //     pipe->InitBuffer(softmaxMaxBuff[i], BUFFER_SIZE_BYTE_2K);
        //     pipe->InitBuffer(softmaxExpBuff[i], BUFFER_SIZE_BYTE_2K);
        //     pipe->InitBuffer(softmaxSumBuff[i], BUFFER_SIZE_BYTE_2K);
        // }

        pipe->InitBuffer(softmaxMaxBuff, BUFFER_SIZE_BYTE_2K * PRE_LOAD_NUM_MLA);
        pipe->InitBuffer(softmaxExpBuff, BUFFER_SIZE_BYTE_2K * PRE_LOAD_NUM_MLA);
        pipe->InitBuffer(softmaxSumBuff, BUFFER_SIZE_BYTE_2K * PRE_LOAD_NUM_MLA);

        pipe->InitBuffer(softmaxMaxDefaultBuff, BUFFER_SIZE_BYTE_2K);
        pipe->InitBuffer(softmaxSumDefaultBuff, BUFFER_SIZE_BYTE_2K);
    } else {
        pipe->InitBuffer(queryBufL1, L1_Q_SIZE * 2); // 128K + 16K
        qL1Tensor = queryBufL1.Get<Q_T>();

        pipe->InitBuffer(kvBufL1, L1_KV_SIZE * 2);
        kvL1Tensor = kvBufL1.Get<KV_T>();

        pipe->InitBuffer(pBufL1, L1_P_SIZE * 2);
        pL1Tensor = pBufL1.Get<KV_T>();

        pipe->InitBuffer(tmpBufL0A, L0A_PP_SIZE * 2); // 64K
        aL0TensorPingPong = tmpBufL0A.Get<KV_T>();
        // L0B
        pipe->InitBuffer(tmpBufL0B, L0B_PP_SIZE * 2); // 64K
        bL0TensorPingPong = tmpBufL0B.Get<KV_T>();
        // L0C
        pipe->InitBuffer(tmpBufL0C, L0C_PP_SIZE * 2); // 128K
        cL0TensorPingPong = tmpBufL0C.Get<MM_OUT_T>();
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::InitActualSeqLen(__gm__ uint8_t *actualSeqLengths)
{
    actualLenDims = tilingData->baseParams.actualLenDims;
    if (actualLenDims != 0) {
        actualSeqLengthsGm.SetGlobalBuffer((__gm__ uint64_t *)actualSeqLengths, actualLenDims);
    }
}

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::InitAllZeroInt8Output(uint32_t bIdx, uint32_t n2Idx)
{
    uint32_t gSplitSize = BASE_BLOCK_MAX_ELEMENT_NUM / headDimAlign;
    if (gSplitSize > gSize) {
        gSplitSize = gSize;
    }
    uint32_t loopCount = (gSize + gSplitSize - 1) / gSplitSize;
    uint32_t tailSplitSize = gSize - (loopCount - 1) * gSplitSize;

    for (uint32_t i = 0, dealSize = gSplitSize; i < loopCount; i++) {
        if (i == (loopCount - 1)) {
            dealSize = tailSplitSize;
        }
        uint32_t startRow = gSplitSize * i;
        uint32_t dealRowCount = dealSize;
        uint32_t columnCount = headDimAlign;
        uint32_t actualColumnCount = headDim;
        LocalTensor<T> bmm2ResUb = tmpBuff1.Get<T>(); // bmm2 result is zero
        Duplicate(bmm2ResUb, static_cast<float>(0), dealRowCount * columnCount);
        LocalTensor<OUT_T> bmm2ResUbInt8 = outputQue1.AllocTensor<OUT_T>();
        uint64_t perChannelQuantOffset = n2Idx * headDim * gSize;
        PostQuant(perChannelQuantOffset, bmm2ResUb, bmm2ResUbInt8, startRow, dealRowCount, columnCount, actualColumnCount);
        outputQue1.EnQue(bmm2ResUbInt8);
        outputQue1.DeQue<OUT_T>();
        uint64_t attenOutOffset = bIdx * qHeadNum * headDim + n2Idx * gSize * headDim;
        Bmm2DataCopyOut(attenOutOffset, bmm2ResUbInt8, startRow, dealRowCount, columnCount, actualColumnCount);
        outputQue1.FreeTensor(bmm2ResUbInt8);
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::InitAllZeroOutput(uint32_t bIdx, uint32_t n2Idx)
{
    uint32_t copySize = gSize * headDim;
    if constexpr (POST_QUANT) { // out int8
        InitAllZeroInt8Output(bIdx, n2Idx);
    } else {
        matmul::InitOutput<OUT_T>(attentionOutGm[(bIdx * kvHeadNum + n2Idx) * copySize], copySize, 0);
    }

    if (softmaxLseFlag) {
        LocalTensor<T> softmaxlseOut = outputQue1.template AllocTensor<T>();
        float minf = -3.40E+38;
        Duplicate(softmaxlseOut, minf, gSize);
        outputQue1.EnQue(softmaxlseOut);
        outputQue1.DeQue();
        DataCopyExtParams intriParams1;
        intriParams1.blockLen = sizeof(float) * gSize;
        intriParams1.blockCount = 1;
        intriParams1.srcStride = 0;
        intriParams1.dstStride = 0;
        DataCopyPad(softmaxLseGm[(bIdx * kvHeadNum + n2Idx) * gSize], softmaxlseOut, intriParams1);
        outputQue1.FreeTensor(softmaxlseOut);
    }
}

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::GetActualSeqLen(uint32_t bIdx)
{
    if (actualLenDims == 0) {
        curActualSeqLen = kvSeqSize;
        if (!batchContinuous) {
            curActualSeqLen = SeqLenFromTensorList(bIdx);
        }
    } else if (actualLenDims == 1) {
        curActualSeqLen = actualSeqLengthsGm.GetValue(0);
    } else {
        curActualSeqLen = actualSeqLengthsGm.GetValue(bIdx);
    }

    actS1Size = qSeqSize;
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::GetBN2id(const uint32_t bn2Idx)
{
    if (flashDecodeFlag) {
        bIdx = aiCoreIdx / (kvHeadNum * splitKVNum);
        n2Idx = (aiCoreIdx / splitKVNum) % kvHeadNum;
        s2IdxFD = aiCoreIdx % splitKVNum;
    } else {
        bIdx = (beforeBlockSplitBn2Nums + bn2Idx) / kvHeadNum;
        n2Idx = (beforeBlockSplitBn2Nums + bn2Idx) % kvHeadNum;
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::GetBN2Gid(const uint32_t bn2gIdx)
{
    if (flashDecodeFlag) { // TODO
        bIdx = aiCoreIdx / (kvHeadNum * splitKVNum);
        n2Idx = (aiCoreIdx / splitKVNum) % kvHeadNum;
        s2IdxFD = aiCoreIdx % splitKVNum;
    } else {
       uint32_t bn2g = beforeBlockSplitBn2Nums + bn2gIdx;
       uint32_t n2g = bn2g % (kvHeadNum * gOuter);
       bIdx = bn2g / (kvHeadNum * gOuter);
       n2Idx = n2g / gOuter;
       gIdx = n2g % gOuter;
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::DealActSeqLenIsZero(uint32_t bIdx, uint32_t n2Idx)
{
    if ASCEND_IS_AIV {
        if constexpr (SHARED_PREFIX) {
            SysPrefixInitAllZeroOutput();
        } else {
            InitAllZeroOutput(bIdx, n2Idx);
        }
    }
}

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::UpdateInnerLoopCond()
{
    if (curActualSeqLen == 0) {
        curActSeqLenIsZero = true;
        return;
    }
    curActSeqLenIsZero = false;

    int32_t remainSinnerSize = (int32_t)curActualSeqLen;
    int32_t computeSinnerSize = (int32_t)curActualSeqLen;
    if (flashDecodeFlag) {
        remainSinnerSize = (int32_t)curActualSeqLen - sInnerLoopSize * s2IdxFD;
        computeSinnerSize = remainSinnerSize >= sInnerLoopSize ? sInnerLoopSize : remainSinnerSize;
        if (aiCoreIdx >= batchSize * kvHeadNum * splitKVNum) {
            remainSinnerSize = 0;
        }
    }
    if (remainSinnerSize > 0) {
        if (computeSinnerSize <= singleProcessSInnerSize) {
            singleProcessSInnerSizeTail = computeSinnerSize;
            sInnerLoopTimes = 1;
        } else {
            sInnerLoopTimes = (computeSinnerSize + singleProcessSInnerSize - 1) / singleProcessSInnerSize;
            singleProcessSInnerSizeTail = computeSinnerSize - (sInnerLoopTimes - 1) * singleProcessSInnerSize;
        }
    } else {
        sInnerLoopTimes = 0;
    }
}

template <typename IFAT>
__aicore__ inline uint64_t IncreFlashAttentionAttenPreloadMla<IFAT>::SeqLenFromTensorList(uint32_t bIndex)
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

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CalculateSUnitSize()
{
    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
        sUnitSize = kvHeadNum * headDim;
    } else {
        sUnitSize = headDim;
    }
    return;
}

template <typename IFAT>
__aicore__ inline bool IncreFlashAttentionAttenPreloadMla<IFAT>::ComputeKVPaddingBeginOffset()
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

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::InitPrefix(
    __gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *pseShift,
    __gm__ uint8_t *attenMask, __gm__ uint8_t *actualSeqLengths, __gm__ uint8_t *blockTable,
    __gm__ uint8_t *kvPaddingSize, __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxLse, __gm__ uint8_t *workspace,
    const IncreFlashAttentionTilingDataPrefix *__restrict tiling, __gm__ uint8_t *gmTiling, TPipe *tPipe)
{
    sysPrefixLen = tiling->prefixLen;
    formerCoreNumSp = tiling->formerCoreNum;
    blockSplitBn2RangeSp = tiling->blockSplitBn2Range;
    tailBlockSplitBn2RangeSp = tiling->tailSplitedBatchRange;
    usedCoreNumSp = tiling->usedCoreNum;
    batchSizeQ = tiling->batchSizeQ;

    sysPrefixAttenOutGm.SetGlobalBuffer((__gm__ T *)(workspace + tiling->prefixAttenOutOffset));
    usrPromptAttenOutGm.SetGlobalBuffer((__gm__ T *)(workspace + tiling->userPromptAttenOutOffset));
    lseSumGm.SetGlobalBuffer((__gm__ T *)(workspace + tiling->tmpLseOffset));
    lseMaxGm.SetGlobalBuffer((__gm__ T *)(workspace + tiling->tmpLseOffset +
                                          2 * batchSizeQ * tiling->base.baseParams.qHeadNum * BYTE_BLOCK));

    Init(query, key, value, pseShift, attenMask, actualSeqLengths, blockTable, kvPaddingSize, nullptr, nullptr, attentionOut, softmaxLse,
         workspace, &tiling->base, gmTiling, tPipe, true);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::Init(
    __gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *pseShift,
    __gm__ uint8_t *attenMask, __gm__ uint8_t *actualSeqLengths, __gm__ uint8_t *blockTable,
    __gm__ uint8_t *kvPaddingSize,
    __gm__ uint8_t *queryRope,
    __gm__ uint8_t *keyRope,
    __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxLse, __gm__ uint8_t *workspace,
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

    // init tiling data
    tilingData = tiling;

    InitTilingData();
    // 初始化计算参数
    if (flashDecodeFlag) {
        InitCalcParams();
    } else {
        InitCalcParamsEach();
    }

    pipe = tPipe;
    keyPtr = key;
    valuePtr = value;
    blocktablePtr = blockTable;

    // PA 新增，一次性tiling信息配置
    // if constexpr (PAGE_ATTENTION) {
    //     mm.SetUserDefInfo(reinterpret_cast<uint64_t>(gmTiling));
    //     bmm2.SetUserDefInfo(reinterpret_cast<uint64_t>(gmTiling));
    // }
    calcSysPrefixFlag = isPrefix;
    curSingleProcessSInnerSizeAlign = 0ULL; // prefix场景计算user prompt前必须重新初始化
    actualSingleProcessSInnerSize = 0ULL;
    actualSingleProcessSInnerSizeAlign = 0ULL;

    // init global buffer
    queryGm.SetGlobalBuffer((__gm__ Q_T *)query);
    qRopeGm.SetGlobalBuffer((__gm__ Q_T *)queryRope);
    kRopeGm.SetGlobalBuffer((__gm__ KV_T *)keyRope);

    attentionOutGm.SetGlobalBuffer((__gm__ OUT_T *)attentionOut);
    // batch连续时,只需要初始化一次;不连续时,需要在使用时根据batchIdx初始化
    if (batchContinuous) {
        InitKeyGm(0);
        InitValueGm(0);
    }

    if (pipe != nullptr) {
        InitBuffers();
    }

    if (attenMaskFlag) {
        attenMaskBoolGm.SetGlobalBuffer((__gm__ bool *)attenMask);
    }

    InitActualSeqLen(actualSeqLengths);

    if (kvPaddingFlag == 1) {
        kvPaddingSizeGm.SetGlobalBuffer((__gm__ int64_t *)kvPaddingSize);
    }

    if constexpr (PAGE_ATTENTION) {
        blockTableGm.SetGlobalBuffer((__gm__ int32_t *)blockTable);
    }

    if ASCEND_IS_AIV {
        // for (int i = 0; i < PRE_LOAD_NUM_MLA; i++) {
        //     softmaxMaxUb[i] = softmaxMaxBuff[i].Get<T>();
        //     softmaxSumUb[i] = softmaxSumBuff[i].Get<T>();
        //     softmaxExpUb[i] = softmaxExpBuff[i].Get<T>();
        // }

        softmaxMaxUb = softmaxMaxBuff.Get<T>();
        softmaxSumUb = softmaxSumBuff.Get<T>();
        softmaxExpUb = softmaxExpBuff.Get<T>();

        softmaxMaxDefaultUb = softmaxMaxDefaultBuff.Get<T>();
        softmaxSumDefaultUb = softmaxSumDefaultBuff.Get<T>();
    }

    uint64_t offset = 0;
    if constexpr (ANTIQUANT) {
        if constexpr (KVINT4) {
            queryPreProcessResGm.SetGlobalBuffer(
                (__gm__ KV_T *)(workspace + offset + (aiCoreIdx * dbWorkspaceRatio * bmm2ResUbSize * sizeof(KV_T) >> 1)));
            offset += (GetBlockNum() * dbWorkspaceRatio * bmm2ResUbSize * sizeof(KV_T) >> 1);
        } else {
            queryPreProcessResGm.SetGlobalBuffer(
                (__gm__ KV_T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio * bmm2ResUbSize * sizeof(KV_T)));
            offset += GetBlockNum() * dbWorkspaceRatio * bmm2ResUbSize * sizeof(KV_T);
        }
    }

    mm1ResGm.SetGlobalBuffer(
            (__gm__ MM_OUT_T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio * mmResUbSize * sizeof(MM_OUT_T)));
    offset += GetBlockNum() * dbWorkspaceRatio * mmResUbSize * sizeof(MM_OUT_T);

    if constexpr (KVINT4) {
        vec1ResGm.SetGlobalBuffer(
            (__gm__ KV_T *)(workspace + offset + (aiCoreIdx * dbWorkspaceRatio * mmResUbSize * sizeof(KV_T) >> 1)));
        offset += (GetBlockNum() * dbWorkspaceRatio * mmResUbSize * sizeof(KV_T) >> 1);
    } else {
        vec1ResGm.SetGlobalBuffer(
            (__gm__ KV_T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio * mmResUbSize * sizeof(KV_T)));
        offset += GetBlockNum() * dbWorkspaceRatio * mmResUbSize * sizeof(KV_T);
    }

    mm2ResGm.SetGlobalBuffer(
            (__gm__ MM_OUT_T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio * bmm2ResUbSize * sizeof(MM_OUT_T)));
    offset += GetBlockNum() * dbWorkspaceRatio * bmm2ResUbSize * sizeof(MM_OUT_T);

    vec2ResGm.SetGlobalBuffer(
            (__gm__ T *)(workspace + offset + aiCoreIdx * dbWorkspaceRatio* bmm2ResUbSize * sizeof(T)));
    offset += GetBlockNum() * dbWorkspaceRatio * bmm2ResUbSize * sizeof(T);

    // GM for pse
    if (pseShiftFlag) {
        pseShiftGm.SetGlobalBuffer((__gm__ pseShiftType *)pseShift);
    }

    if (flashDecodeFlag) {
        accumOutGm.SetGlobalBuffer((__gm__ float *)(workspace + offset));
        offset = offset + tilingData->splitKVParams.accumOutSize * sizeof(float);
        lseSumFdGm.SetGlobalBuffer((__gm__ float *)(workspace + offset));
        lseMaxFdGm.SetGlobalBuffer((__gm__ float *)(workspace + offset) + tilingData->splitKVParams.logSumExpSize / 2);
        offset = offset + tilingData->splitKVParams.logSumExpSize * sizeof(float);
    }

    if (softmaxLseFlag) {
        softmaxLseGm.SetGlobalBuffer((__gm__ float *)softmaxLse);
    }

    if constexpr (PAGE_ATTENTION) {
        // dcci cacheline 64B 对齐
        bmm1CallBackDataGm.SetGlobalBuffer(
            (__gm__ uint32_t *)(workspace + offset + tmpBlockIdx * mmPACallBackDataSize));
        bmm1CallBackDataPtr = (__gm__ uint32_t *)(workspace + offset + tmpBlockIdx * mmPACallBackDataSize);
        offset = offset + GetBlockNum() * GetTaskRation() * mmPACallBackDataSize;

        bmm2CallBackDataGm.SetGlobalBuffer(
            (__gm__ uint32_t *)(workspace + offset + tmpBlockIdx * mmPACallBackDataSize));
        bmm2CallBackDataPtr = (__gm__ uint32_t *)(workspace + offset + tmpBlockIdx * mmPACallBackDataSize);
        offset = offset + GetBlockNum() * GetTaskRation() * mmPACallBackDataSize;
    }

    if constexpr (SHARED_PREFIX) {
        if (isPrefix) {
            if constexpr (ANTIQUANT) {
                size_t blockSize = gSize * BYTE_BLOCK * batchSizeQ;
                msdRowMax1Gm.SetGlobalBuffer((__gm__ T *)(workspace + offset + tmpBlockIdx * blockSize * 4));
                msdRowMax2Gm = msdRowMax1Gm[blockSize / sizeof(T)];
                msdRowSum1Gm = msdRowMax1Gm[2 * blockSize / sizeof(T)];
                msdRowSum2Gm = msdRowMax1Gm[3 * blockSize / sizeof(T)];
                offset = offset + GetBlockNum() * GetTaskRation() * blockSize * 4;
                msdRowMaxSize = gSize * BYTE_BLOCK / sizeof(T);
                msdRowSumSize = msdRowMaxSize;
            }

            size_t blockSize = gSize * BYTE_BLOCK * batchSizeQ;
            softmaxRowMaxGm.SetGlobalBuffer((__gm__ T *)(workspace + offset + tmpBlockIdx * blockSize * 3));
            softmaxRowSumGm = softmaxRowMaxGm[blockSize / sizeof(T)];
            softmaxRowExpGm = softmaxRowMaxGm[2 * blockSize / sizeof(T)];
            offset = offset + GetBlockNum() * GetTaskRation() * blockSize * 3;
            softmaxMaxSumExpSize = gSize * BYTE_BLOCK / sizeof(T);

            if constexpr (!ANTIQUANT) {
                size_t blockSize = batchSizeQ * gSize * headDimAlign * sizeof(Q_T);
                prefixQueryPreProcessResGm.SetGlobalBuffer(
                    (__gm__ Q_T *)(workspace + offset + tmpBlockIdx * blockSize));
                offset = offset + GetBlockNum() * GetTaskRation() * blockSize;
            }
        }
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::InitKeyGm(uint32_t bIdx)
{
    ListTensorDesc keyListTensorDesc((__gm__ void *)keyPtr);
    key_ = (__gm__ uint8_t *)keyListTensorDesc.GetDataPtr<__gm__ uint8_t>(bIdx);

    keyGm.SetGlobalBuffer((__gm__ KV_T *)key_);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::InitValueGm(uint32_t bIdx)
{
    ListTensorDesc valueListTensorDesc((__gm__ void *)valuePtr);
    value_ = (__gm__ uint8_t *)valueListTensorDesc.GetDataPtr<__gm__ uint8_t>(bIdx);

    valueGm.SetGlobalBuffer((__gm__ KV_T *)value_);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::InitQuant(
    __gm__ uint8_t *deqScale1, __gm__ uint8_t *quantScale1, __gm__ uint8_t *deqScale2, __gm__ uint8_t *quantScale2,
    __gm__ uint8_t *quantOffset2, __gm__ uint8_t *antiquantScale, __gm__ uint8_t *antiquantOffset,
    __gm__ uint8_t *keyAntiquantScale, __gm__ uint8_t *keyAntiquantOffset, __gm__ uint8_t *valueAntiquantScale,
    __gm__ uint8_t *valueAntiquantOffset, __gm__ uint8_t *workspace)
{
    InitAntiquant(antiquantScale, antiquantOffset, keyAntiquantScale, keyAntiquantOffset, valueAntiquantScale, valueAntiquantOffset);
    InitPostQuant(deqScale1, quantScale1, deqScale2, quantScale2, quantOffset2);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::InitAntiquant(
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
        for (int i = 0; i < PRE_LOAD_NUM_MLA; i++) {
            aMaxBmm1Ub[i] = qAmaxBuff[i].Get<T>();
            aMaxBmm2Ub[i] = softmaxResAmaxBuff[i].Get<T>();
        }
        if constexpr (ANTIQUANT_PER_TOKEN) {
            for (int i = 0; i < PRE_LOAD_NUM_MLA; i++) {
                qRowSumUb[i] = qRowSumBuff[i].Get<T>();
                softmaxScaleResRowSumUb[i] = softmaxResRowSumBuff[i].Get<T>();
            }
        } else if constexpr (ANTIQUANT_PER_CHANNEL) {
            // qRowSumUb = qRowSumBuff.Get<T>();
            // softmaxResRowSumUb = softmaxResRowSumBuff.Get<T>();
            antiqScaleUb = antiqScaleBuff.Get<T>();
            antiqOffsetUb = antiqOffsetBuff.Get<T>();
        }
    }
}
template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::InitPostQuant(__gm__ uint8_t *deqScale1,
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

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::InitCalcParams()
{
    bn2LoopTimes = tilingData->increFlashAttentionSingleCoreParams.blockSplitBn2Range;
    beforeBlockSplitBn2Nums = aiCoreIdx * tilingData->increFlashAttentionSingleCoreParams.blockSplitBn2Range;
    // tail core
    if (aiCoreIdx >= formerCoreNum) {
        bn2LoopTimes = tilingData->increFlashAttentionSingleCoreParams.tailSplitedBatchRange;
        beforeBlockSplitBn2Nums =
            formerCoreNum * tilingData->increFlashAttentionSingleCoreParams.blockSplitBn2Range +
            (aiCoreIdx - formerCoreNum) * tilingData->increFlashAttentionSingleCoreParams.tailSplitedBatchRange;
    }
}

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::InitCalcParamsEach()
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
}

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CalcBN2Offset()
{
    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
        // B,1,N2,G,D
        tensorACoreOffset = bIdx * qHeadNum * headDim + n2Idx * gSize * headDim;
        // B,S2,N2,D
        tensorBCoreOffset =
            bIdx * kvSeqSize * kvHeadNum * headDim + n2Idx * headDim + kvPaddingBeginOffset * kvHeadNum * headDim;

        if (!batchContinuous) {
            tensorBCoreOffset = n2Idx * headDim;
        }

        if (flashDecodeFlag) {
            tensorBCoreOffset += s2Idx * sInnerLoopSize * kvHeadNum * headDim;
        }
    } else {
        tensorACoreOffset = bIdx * qHeadNum * headDim + n2Idx * gSize * headDim;
        // B,N2,S2,D
        tensorBCoreOffset =
            bIdx * kvHeadNum * kvSeqSize * headDim + n2Idx * kvSeqSize * headDim + kvPaddingBeginOffset * headDim;

        if (!batchContinuous) {
            uint64_t seqSize = SeqLenFromTensorList(bIdx);
            tensorBCoreOffset = n2Idx * seqSize * headDim;
        }
        if (flashDecodeFlag) {
            tensorBCoreOffset += s2Idx * sInnerLoopSize * headDim;
        }
    }
}

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CalcBN2Params()
{
    attenMaskCoreOffset = bIdx * attenMaskSize + kvPaddingBeginOffset;
    if (flashDecodeFlag) {
        attenMaskCoreOffset += s2Idx * sInnerLoopSize;
    }
    // antiquant的offset和scale参数数据排列是先key后value
    if (antiquantPerTensorFlag == 1) {
        antiqParamOffset = 0;
    } else {
        antiqParamOffset = n2Idx * headDim;
    }
    antiqKeyParamCoreOffsetPerToken = bIdx * antiqSeqSize + kvPaddingBeginOffset;
    if (antiquantPerHeadFlag) {
        antiqKeyParamCoreOffsetPerToken = bIdx * antiqSeqSize * kvHeadNum + kvPaddingBeginOffset +
                                          n2Idx * antiqSeqSize;
    }
    if (flashDecodeFlag) {
        antiqKeyParamCoreOffsetPerToken += s2Idx * sInnerLoopSize;
    }
    if (antiquantPerHeadFlag) {
        antiqParamOffset = n2Idx;
    }
    // out quant
    perChannelQuantOffset = n2Idx * headDim * gSize;
    if (!batchContinuous) {
        ListTensorDesc keyListTensorDesc((__gm__ void *)keyPtr);
        ListTensorDesc valueListTensorDesc((__gm__ void *)valuePtr);
        __gm__ uint8_t *key = (__gm__ uint8_t *)keyListTensorDesc.GetDataPtr<__gm__ uint8_t>(bIdx);
        __gm__ uint8_t *value = (__gm__ uint8_t *)valueListTensorDesc.GetDataPtr<__gm__ uint8_t>(bIdx);

        keyGm.SetGlobalBuffer((__gm__ KV_T *)key);
        valueGm.SetGlobalBuffer((__gm__ KV_T *)value);
    }
    // 更新actualSingleProcessSInnerSize，防止尾块值，影响第二次loop
    actualSingleProcessSInnerSize = singleProcessSInnerSize;
    if constexpr (KVINT4) {
        actualSingleProcessSInnerSizeAlign = Align(singleProcessSInnerSize, 64UL);
    } else {
        actualSingleProcessSInnerSizeAlign = Align(singleProcessSInnerSize, BYTE_BLOCK);
    }

    if (pseShiftFlag) {
        pseShiftCoreOffset = (pseShiftB == 1) ? (n2Idx * gSize * pseShiftS) : (bIdx * qHeadNum * pseShiftS + n2Idx * gSize * pseShiftS);
        if (flashDecodeFlag) {
            pseShiftCoreOffset += s2Idx * sInnerLoopSize;
        }
        pseShiftCoreOffset += kvPaddingBeginOffset; // kv_padding_size
    }
}

// template <typename IFAT>
// __aicore__ inline void
// IncreFlashAttentionAttenPreloadMla<IFAT>::CalcSInnerOffsetAndParams(const uint32_t sInnerLoopIdx)
// {
//     uint64_t sInnerOffsetDataSize = sInnerLoopIdx * singleProcessSInnerSize;
//     if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
//       // B,Si,N2,D
//       tensorBOffset = tensorBCoreOffset + sInnerOffsetDataSize * kvHeadNum * headDim;
//     } else {
//       tensorBOffset = tensorBCoreOffset + sInnerOffsetDataSize * headDim;
//     }
//     attenOutOffset = tensorACoreOffset;
//     valueOffset = tensorBOffset;
//     attenMaskOffset = attenMaskCoreOffset + sInnerOffsetDataSize;
//     antiqParamOffsetPerToken = antiqKeyParamCoreOffsetPerToken + sInnerOffsetDataSize;
//     if constexpr (SHARED_PREFIX) {
//         if (!calcSysPrefixFlag) {
//             attenMaskOffset += sysPrefixLen;
//             antiqParamOffsetPerToken += sysPrefixLen;
//         }
//     }
//
//     // Calc Params
//     if (sInnerLoopIdx == sInnerLoopTimes - 1) {
//         actualSingleProcessSInnerSize = singleProcessSInnerSizeTail;
//         if constexpr (KVINT4) {
//             actualSingleProcessSInnerSizeAlign = Align(singleProcessSInnerSizeTail, 64UL);
//         } else {
//             actualSingleProcessSInnerSizeAlign = Align(singleProcessSInnerSizeTail, BYTE_BLOCK);
//         }
//     }
//
//     // pse offset
//     if (pseShiftFlag) {
//         pseShiftOffset = pseShiftCoreOffset + sInnerOffsetDataSize;
//         if constexpr (SHARED_PREFIX) {
//             if (!calcSysPrefixFlag)
//                 pseShiftOffset += sysPrefixLen;
//         }
//     }
// }

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::UpdateOffsetsVec(uint32_t sInnerLoopIdx)
{
    // antiquant的offset和scale参数数据排列是先key后value
    if (antiquantPerTensorFlag == 1) {
        antiqParamOffset = 0;
    } else {
        antiqParamOffset = n2Idx * headDim;
    }
    antiqKeyParamCoreOffsetPerToken = bIdx * antiqSeqSize + kvPaddingBeginOffset;
    if (antiquantPerHeadFlag) {
        antiqParamOffset = n2Idx;
        antiqKeyParamCoreOffsetPerToken = bIdx * kvHeadNum * antiqSeqSize + n2Idx * antiqSeqSize +
                                          kvPaddingBeginOffset;
    }
    if (flashDecodeFlag) {
        antiqKeyParamCoreOffsetPerToken += s2Idx * sInnerLoopSize;
    }
    // out quant
    perChannelQuantOffset = n2Idx * headDim * gSize;

    if (pseShiftFlag) {
        if (pseShiftB == 1) {
            pseShiftCoreOffset = n2Idx * gSize * pseShiftS;
        } else {
            pseShiftCoreOffset = bIdx * qHeadNum * pseShiftS + n2Idx * gSize * pseShiftS;
        }
        if (flashDecodeFlag) {
            pseShiftCoreOffset += s2Idx * sInnerLoopSize;
        }
    }

    uint64_t sInnerOffsetDataSize = sInnerLoopIdx * singleProcessSInnerSize;
    // attenOutOffset = bIdx * qHeadNum * headDim + n2Idx * gSize * headDim;

    attenMaskCoreOffset = bIdx * attenMaskSize; // 前缀不用考虑左kvpadding
    if (flashDecodeFlag) {
        attenMaskCoreOffset += s2Idx * sInnerLoopSize;
    }
    attenMaskOffset = attenMaskCoreOffset + sInnerOffsetDataSize;
    antiqParamOffsetPerToken = antiqKeyParamCoreOffsetPerToken + sInnerOffsetDataSize;

    // pse offset
    if (pseShiftFlag) {
        pseShiftOffset = pseShiftCoreOffset + sInnerOffsetDataSize;
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::AttenMaskCopyIn(uint64_t offset,
                                                                                     uint32_t dealRowCount,
                                                                                     uint32_t actualColumnCount)
{
    LocalTensor<bool> maskUb = inputQue2.AllocTensor<bool>();
    attenMaskSizeAlign = Align(actualColumnCount, 32U);
    maskUb.SetSize(dealRowCount * attenMaskSizeAlign);
#if (__CCE_AICORE__ > 200)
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
#else
    DataCopy(maskUb, attenMaskBoolGm[offset], attenMaskSizeAlign);
#endif
    inputQue2.template EnQue(maskUb);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::AttenMaskCopyIn(const ExtraInfoMla& info)
{
#define ATTENMASK_STRIDE  2048U
    uint32_t offset;
    int32_t delta = 0 - info.s2Idx * singleProcessSInnerSize + info.s2Size - info.s1Size; // s1idx = 0
    if (delta < 0) {
        offset = (-delta) < (int32_t)info.s1Size ? (-delta) : info.s1Size; // min (-delta, s1Size)
    } else  {
        offset = (delta < (int32_t)singleProcessSInnerSize ? delta : singleProcessSInnerSize) *
                 ATTENMASK_STRIDE; // min(delta, s2inner)
    }

    attenMaskSizeAlign = Align(info.actualSingleProcessSInnerSize, 32U);

    DataCopyParams dataCopyParams;
    dataCopyParams.blockCount = info.s1Size;
    dataCopyParams.blockLen = attenMaskSizeAlign * sizeof(bool) /32;
    dataCopyParams.srcStride = (ATTENMASK_STRIDE - attenMaskSizeAlign) * sizeof(bool) / 32;
    dataCopyParams.dstStride = 0;

    LocalTensor<bool> maskUb = inputQue2.AllocTensor<bool>();
    DataCopy(maskUb, attenMaskBoolGm[offset], dataCopyParams);

    inputQue2.template EnQue(maskUb);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyAntiquantScale(LocalTensor<T> &castUb,
                                                                                        GlobalTensor<Q_T> srcGm,
                                                                                        uint64_t offset)
{
    if (antiquantPerHeadFlag || antiquantPerTensorFlag == 1) {
        if constexpr (AscendC::IsSameType<Q_T, half>::value) {
            Duplicate(castUb, static_cast<T>(srcGm.GetValue(offset)), headDimAlign);
        } else if constexpr (AscendC::IsSameType<Q_T, bfloat16_t>::value) {
            Duplicate(castUb, ToFloat(srcGm.GetValue(offset)), headDimAlign);
        }
    } else {
        uint32_t qTypeElementSize = BYTE_BLOCK / sizeof(Q_T);
        DataCopyExtParams copyInParams;
        DataCopyPadExtParams<Q_T> copyInPadParams;
        // antiq scale copy in
        copyInParams.blockCount = 1;
        copyInParams.blockLen = headDim * sizeof(Q_T);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = (headDimAlign - headDim) / qTypeElementSize;

        copyInPadParams.isPad = true;
        copyInPadParams.leftPadding = 0;
        copyInPadParams.rightPadding = (headDimAlign - headDim) % qTypeElementSize;
        copyInPadParams.paddingValue = 0;

        LocalTensor<Q_T> inputUb = inputQue2.AllocTensor<Q_T>();
        DataCopyPad(inputUb, srcGm[offset], copyInParams, copyInPadParams);
        inputQue2.template EnQue(inputUb);

        inputUb = inputQue2.DeQue<Q_T>();
        Cast(castUb, inputUb, RoundMode::CAST_NONE, headDim);
        inputQue2.FreeTensor(inputUb);
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyAntiquantParamsPerTokenHead(
    GlobalTensor<ANTIQ_PARAMS_T> srcGm, uint64_t offset, uint32_t columnCount) {
    LocalTensor<ANTIQ_PARAMS_T> dstUb = inputQue1.AllocTensor<ANTIQ_PARAMS_T>();
    DataCopy(dstUb, srcGm[offset], columnCount);
    inputQue1.template EnQue(dstUb);
}


template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyAntiquantParamsPerTokenParamsPagedAttention(
    GlobalTensor<ANTIQ_PARAMS_T> srcGm, uint64_t offset, uint32_t actualColumnCount)
{
    uint64_t kvCacheBlockSize = tilingData->baseParams.blockSize;
    uint32_t maxBlockNumPerBatch = tilingData->baseParams.maxBlockNumPerBatch;
    uint32_t paramsTypeElementSize = BYTE_BLOCK / sizeof(ANTIQ_PARAMS_T);
    __gm__ int32_t *blockTableGmAddr = reinterpret_cast<__gm__ int32_t *>(blocktablePtr);

    DataCopyExtParams copyInParams;
    DataCopyPadExtParams<ANTIQ_PARAMS_T> copyInPadParams;
    copyInParams.blockCount = 1;
    copyInParams.srcStride = 0;
    copyInParams.dstStride = 0;

    copyInPadParams.isPad = true;
    copyInPadParams.leftPadding = 0;
    copyInPadParams.paddingValue = 0;

    uint64_t allBlockBaseIndex = bIdx * maxBlockNumPerBatch;
    uint64_t dstOffset = 0;
    uint32_t copyFinishElmeCnt = 0;
    uint64_t curSeqIdx = offset - bIdx * kvSeqSize;
    LocalTensor<ANTIQ_PARAMS_T> paramsUb = inputQue1.AllocTensor<ANTIQ_PARAMS_T>();

    while (copyFinishElmeCnt < actualColumnCount) {
        uint64_t blockIdOffset = curSeqIdx / kvCacheBlockSize;
        uint64_t reaminElemCnt = curSeqIdx % kvCacheBlockSize;
        uint32_t blockId = *(blockTableGmAddr + allBlockBaseIndex + blockIdOffset);
        uint32_t copyElemCnt = kvCacheBlockSize - reaminElemCnt;
        if (copyFinishElmeCnt + copyElemCnt > actualColumnCount) {
            copyElemCnt = actualColumnCount - copyFinishElmeCnt;
        }
        uint32_t copyElemCntAilgin = Align(copyElemCnt, paramsTypeElementSize);

        copyInPadParams.rightPadding = copyElemCntAilgin - copyElemCntAilgin;
        copyInParams.blockLen = copyElemCnt * sizeof(ANTIQ_PARAMS_T);
        uint64_t srcOffst = blockId * kvCacheBlockSize + reaminElemCnt;
        // 此处需注意paramsUb偏移量的合法性（UB地址需要32Byte对齐）
        // 在 (blockSize % sInnerSize) * sizeof(ANTIQ_PARAMS_T)不是32对齐时，可能出现非法偏移
        // 当前blockSize为16对齐，sInnerSize为1024对齐，ANTIQ_PARAMS_T为FP32，不会出现非法偏移
        // 后续上述三个元素限制有改动时，需要小心此处
        DataCopyPad(paramsUb[dstOffset], srcGm[srcOffst], copyInParams, copyInPadParams);

        dstOffset += copyElemCnt;
        copyFinishElmeCnt += copyElemCnt;
        curSeqIdx += copyElemCnt;
    }
    inputQue1.template EnQue(paramsUb);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyAntiquantParamsPerToken(
    GlobalTensor<ANTIQ_PARAMS_T> srcGm, uint64_t offset, uint32_t columnCount, uint32_t actualColumnCount)
{
    if (antiquantPerHeadFlag) {
        CopyAntiquantParamsPerTokenHead(srcGm, offset, columnCount);
        return;
    }
    if (antiquantParamsInPagedAttentionFlag) {
        CopyAntiquantParamsPerTokenParamsPagedAttention(srcGm, offset, actualColumnCount);
        return;
    }
    uint32_t paramsTypeElementSize = BYTE_BLOCK / sizeof(ANTIQ_PARAMS_T);
    DataCopyExtParams copyInParams;
    DataCopyPadExtParams<ANTIQ_PARAMS_T> copyInPadParams;
    // antiq scale copy in
    copyInParams.blockCount = 1;
    copyInParams.blockLen = actualColumnCount * sizeof(ANTIQ_PARAMS_T);
    copyInParams.srcStride = 0;
    copyInParams.dstStride = 0;

    copyInPadParams.isPad = true;
    copyInPadParams.leftPadding = 0;
    copyInPadParams.rightPadding = (columnCount - actualColumnCount) % paramsTypeElementSize;
    copyInPadParams.paddingValue = 0;

    LocalTensor<ANTIQ_PARAMS_T> paramsUb = inputQue1.AllocTensor<ANTIQ_PARAMS_T>();
    DataCopyPad(paramsUb, srcGm[offset], copyInParams, copyInPadParams);
    inputQue1.template EnQue(paramsUb);
}

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::CopyAntiqQuery(LocalTensor<T> &queryCastUb, uint64_t qOffset,
                                                             uint32_t dealRowCount, uint32_t columnCount,
                                                             uint32_t actualColumnCount)
{
    uint32_t qTypeElementSize = BYTE_BLOCK / sizeof(Q_T);
    DataCopyExtParams copyInParams;
    DataCopyPadExtParams<Q_T> copyInPadParams;
    // antiq scale copy in
    copyInParams.blockCount = dealRowCount;
    copyInParams.blockLen = actualColumnCount * sizeof(Q_T);
    copyInParams.srcStride = 0;
    copyInParams.dstStride = (columnCount - actualColumnCount) / qTypeElementSize;

    copyInPadParams.isPad = true;
    copyInPadParams.leftPadding = 0;
    copyInPadParams.rightPadding = (columnCount - actualColumnCount) % qTypeElementSize;
    copyInPadParams.paddingValue = 0;

    LocalTensor<Q_T> inputUb = inputQue1.AllocTensor<Q_T>();
    DataCopyPad(inputUb, queryGm[qOffset], copyInParams, copyInPadParams);
    inputQue1.template EnQue(inputUb);

    inputUb = inputQue1.DeQue<Q_T>();
    Cast(queryCastUb, inputUb, RoundMode::CAST_NONE, dealRowCount * columnCount);
    inputQue1.FreeTensor(inputUb);
}

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::AbsRowMax(LocalTensor<T> &tmpAMaxRes, LocalTensor<T> &srcUb,
                                                        LocalTensor<T> tmpAUb, uint32_t dealRowCount,
                                                        uint32_t columnCount, uint32_t actualColumnCount)
{
    Abs(tmpAUb, srcUb, dealRowCount * columnCount);
    pipe_barrier(PIPE_V);
    LocalTensor<T> tmpRowMaxUb = tmpBuff3.Get<T>();
    // RowMax(tmpRowMaxUb, tmpAUb, dealRowCount, columnCount, actualColumnCount);
    RowMaxForLongColumnCount(tmpRowMaxUb, tmpAUb, dealRowCount, columnCount, actualColumnCount);
    pipe_barrier(PIPE_V);
    Brcb(tmpAMaxRes, tmpRowMaxUb, (dealRowCount + 7) / 8, {1, 8});
}

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::AntiquantAIterExpand(GlobalTensor<KV_T> dstGm, LocalTensor<T> &tmpA1,
                                                                   LocalTensor<T> &tmpA2, uint32_t calcSize,
                                                                   bool isFirst, uint64_t outOffset)
{
    if (!isFirst) {
        Sub(tmpA1, tmpA1, tmpA2, calcSize);
        pipe_barrier(PIPE_V);
        Muls(tmpA1, tmpA1, antiquantExpandCoeff, calcSize);
        pipe_barrier(PIPE_V);
    }

    Cast(tmpA2, tmpA1, RoundMode::CAST_ROUND, calcSize);
    pipe_barrier(PIPE_V);

    // cast-fp16
    LocalTensor<half> aResOutUb = outputQue1.template AllocTensor<half>();
    Cast(aResOutUb, tmpA2, RoundMode::CAST_ROUND, calcSize);
    pipe_barrier(PIPE_V);

    // cast-int8
    LocalTensor<KV_T> aResOutUbI8 = aResOutUb.template ReinterpretCast<KV_T>();
    aResOutUbI8.SetSize(aResOutUb.GetSize());
    Cast(aResOutUbI8, aResOutUb, RoundMode::CAST_ROUND, calcSize);

    // copyOut Ak
    outputQue1.template EnQue(aResOutUbI8);
    outputQue1.template DeQue<KV_T>();
    if constexpr (KVINT4) {
        DataCopy(dstGm[outOffset], aResOutUbI8, calcSize >> 1);
    } else {
        DataCopy(dstGm[outOffset], aResOutUbI8, calcSize);
    }
    outputQue1.FreeTensor(aResOutUbI8);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::AntiquantMatmulPreProcess(
    GlobalTensor<KV_T> dstGm, LocalTensor<T> aMaxResUb, LocalTensor<T> srcUb, LocalTensor<T> tmpAFloorUb,
    uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    uint32_t step = gSize * columnCount;
    uint32_t baseOffset = startRow * columnCount;
    uint32_t calcSize = dealRowCount * columnCount;

    LocalTensor<T> tmpAMaxRes = aMaxResUb[startRow * BLOCK_ELEMENT_NUM];
    AbsRowMax(tmpAMaxRes, srcUb, tmpAFloorUb, dealRowCount, columnCount, actualColumnCount);
    pipe_barrier(PIPE_V);

    // 128/(1.001*Amax)*A
    Duplicate(tmpAFloorUb, antiqCoeff1, dealRowCount * BLOCK_ELEMENT_NUM);
    pipe_barrier(PIPE_V);
    Div(tmpAFloorUb, tmpAFloorUb, tmpAMaxRes, dealRowCount * BLOCK_ELEMENT_NUM);
    pipe_barrier(PIPE_V);
    RowMuls(srcUb, srcUb, tmpAFloorUb, dealRowCount, columnCount, actualColumnCount);
    pipe_barrier(PIPE_V);

    for (uint32_t i = 0; i < msdIterNum; i++) {
        AntiquantAIterExpand(dstGm, srcUb, tmpAFloorUb, calcSize, (i == 0 ? true : false), step * i + baseOffset);
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::AntiquantSoftmaxResPreProcess(
    GlobalTensor<KV_T> dstGm, LocalTensor<T> srcUb, LocalTensor<T> tmpAFloorUb, uint32_t startRow,
    uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    uint32_t step = gSize * columnCount;
    uint32_t baseOffset = startRow * columnCount;
    uint32_t calcSize = dealRowCount * columnCount;

    Muls(srcUb, srcUb, antiqCoeff1, calcSize);
    pipe_barrier(PIPE_V);

    for (uint32_t i = 0; i < msdIterNum; i++) {
        AntiquantAIterExpand(dstGm, srcUb, tmpAFloorUb, calcSize, (i == 0 ? true : false), step * i + baseOffset);
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::DealQueryPreProcessBaseBlock(
    const ExtraInfoMla &info, uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    uint64_t qOffset = info.bIdx * qHeadNum * headDim + info.n2Idx * gSize * headDim +
        (gSizeStart + startRow) * actualColumnCount;

    uint32_t bufferId = info.bn2IdxInCurCore % PRE_LOAD_NUM_MLA;
    LocalTensor<T> queryUb = tmpBuff1.Get<T>();
    LocalTensor<T> aFloorUb = tmpBuff2.Get<T>();
    CopyAntiqQuery(queryUb, qOffset, dealRowCount, columnCount, actualColumnCount);

    pipe_barrier(PIPE_V);
    // mul scale
    VecMulMat(queryUb, antiqScaleUb, queryUb, dealRowCount, columnCount, actualColumnCount);

    pipe_barrier(PIPE_V);

    // if (softmaxLseFlag && antiqOffsetExistFlag) {
    //     LocalTensor<T> tmpRowSumUb = tmpBuff2.Get<T>();
    //     VecMulMat(tmpRowSumUb, antiqOffsetUb, queryUb, dealRowCount, columnCount, actualColumnCount);
    //     pipe_barrier(PIPE_V);
    //     RowSum(tmpRowSumUb, tmpRowSumUb, dealRowCount, columnCount, actualColumnCount);
    //     pipe_barrier(PIPE_V);
    //     Brcb(qRowSumUb[startRow * BLOCK_ELEMENT_NUM], tmpRowSumUb, (dealRowCount + 7) / 8,
    //          {1, 8}); // fill eight data blocks in the result tensor with eight data blocks in the input tensor
    //     pipe_barrier(PIPE_V);
    // }

    // A pre process
    size_t dstOffset = bufferId * bmm2ResUbSize + gSizeStart * columnCount;
    // if constexpr (SHARED_PREFIX) {
    //     if (calcSysPrefixFlag) {
    //         dstOffset = bIdx * gSize * msdIterNum * columnCount;
    //     }
    // }
    AntiquantMatmulPreProcess(queryPreProcessResGm[dstOffset], aMaxBmm1Ub[bufferId],
        queryUb, aFloorUb, startRow, dealRowCount, columnCount, actualColumnCount);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::DealQueryPreProcessBaseBlockPerToken(const ExtraInfoMla &info,
    uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    uint32_t baseOffset = startRow * BLOCK_ELEMENT_NUM;
    uint64_t qOffset = info.bIdx * qHeadNum * headDim + info.n2Idx * gSize * headDim +
        (gSizeStart+ startRow) * actualColumnCount;

    uint32_t bufferId = info.bn2IdxInCurCore % PRE_LOAD_NUM_MLA;
    LocalTensor<T> queryUb = tmpBuff1.Get<T>();
    LocalTensor<T> aFloorUb = tmpBuff2.Get<T>();
    CopyAntiqQuery(queryUb, qOffset, dealRowCount, columnCount, actualColumnCount);
    pipe_barrier(PIPE_V);
    if (antiqOffsetExistFlag) {
        LocalTensor<T> tmpRowSumUb = tmpBuff3.Get<T>();
        Adds(aFloorUb, queryUb, (T)0, dealRowCount * columnCount); // queryUb数据需要保留
        pipe_barrier(PIPE_V);
        RowSum(tmpRowSumUb, aFloorUb, dealRowCount, columnCount, actualColumnCount);
        pipe_barrier(PIPE_V);
        Brcb(qRowSumUb[bufferId][baseOffset], tmpRowSumUb, (dealRowCount + 7) / 8, {1, 8});
        pipe_barrier(PIPE_V);
    }

    // A pre process
    size_t dstOffset = bufferId * bmm2ResUbSize + gSizeStart * columnCount;
    // if constexpr (SHARED_PREFIX) {
    //     if (calcSysPrefixFlag) {
    //         dstOffset = info.bIdx * gSize * msdIterNum * columnCount;
    //     }
    // }
    AntiquantMatmulPreProcess(queryPreProcessResGm[dstOffset], aMaxBmm1Ub[bufferId],
        queryUb, aFloorUb, startRow, dealRowCount, columnCount, actualColumnCount);
}

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::QueryPreProcessInner(const ExtraInfoMla &info)
{
    if (!info.isFirstSInnerLoop) {
        return;
    }

    if constexpr (ANTIQUANT_PER_CHANNEL) {
        CopyAntiquantScale(antiqScaleUb, keyAntiqScaleGm, info.antiqKeyParamOffset);
        if (softmaxLseFlag && antiqOffsetExistFlag) {
            CopyAntiquantScale(antiqOffsetUb, keyAntiqOffsetGm, info.antiqKeyParamOffset);
        }
    }

    uint32_t gSplitSize = BASE_BLOCK_MAX_ELEMENT_NUM / headDimAlign;
    if (gSplitSize > gSizeVector) {
        gSplitSize = gSizeVector;
    }
    uint32_t loopCount = (gSizeVector + gSplitSize - 1) / gSplitSize;
    uint32_t tailSplitSize = gSizeVector - (loopCount - 1) * gSplitSize;

    for (uint32_t i = 0, dealSize = gSplitSize; i < loopCount; i++) {
        if (i == (loopCount - 1)) {
            dealSize = tailSplitSize;
        }
        if constexpr (ANTIQUANT_PER_CHANNEL) {
            DealQueryPreProcessBaseBlock(info, i * gSplitSize, dealSize, headDimAlign, headDim);
        } else if constexpr (ANTIQUANT_PER_TOKEN) {
            DealQueryPreProcessBaseBlockPerToken(info, i * gSplitSize, dealSize, headDimAlign, headDim);
        }
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyLseIn(uint32_t startRow, uint32_t dealRowCount)
{
    LocalTensor<T> lseMax = inputQue1.AllocTensor<T>();
    LocalTensor<T> lseSum = inputQue2.AllocTensor<T>();

    combineLseOffset = (bIdx * kvHeadNum * splitKVNum + n2Idx * splitKVNum) * gSize * FP32_ONE_BLOCK_SIZE +
                       startRow * FP32_ONE_BLOCK_SIZE;
    for (uint32_t i = 0; i < actualCombineLoopSize; i++) {
        DataCopy(lseSum[i * dealRowCount * FP32_ONE_BLOCK_SIZE],
                 lseSumFdGm[combineLseOffset + i * gSize * FP32_ONE_BLOCK_SIZE], dealRowCount * FP32_ONE_BLOCK_SIZE);
        DataCopy(lseMax[i * dealRowCount * FP32_ONE_BLOCK_SIZE],
                 lseMaxFdGm[combineLseOffset + i * gSize * FP32_ONE_BLOCK_SIZE], dealRowCount * FP32_ONE_BLOCK_SIZE);
    }
    inputQue2.EnQue(lseSum);
    inputQue1.EnQue(lseMax);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyAccumOutIn(uint32_t splitKVIndex,
                                                                                    uint32_t startRow,
                                                                                    uint32_t dealRowCount)
{
    LocalTensor<T> accumOutLocal = inputQue1.AllocTensor<T>();

    DataCopyExtParams copyInParams;
    DataCopyPadExtParams<T> copyInPadParams;
    copyInParams.blockCount = dealRowCount;
    copyInParams.blockLen = headDim * sizeof(T);
    copyInParams.srcStride = 0;
    copyInParams.dstStride = (headDimAlign - headDim) / BLOCK_ELEMENT_NUM;

    copyInPadParams.isPad = true;
    copyInPadParams.leftPadding = 0;
    copyInPadParams.rightPadding = (headDimAlign - headDim) % BLOCK_ELEMENT_NUM;
    copyInPadParams.paddingValue = 0;

    combineAccumOutOffset =
        (bIdx * kvHeadNum * splitKVNum + n2Idx * splitKVNum + splitKVIndex) * gSize * headDim + startRow * headDim;
    DataCopyPad(accumOutLocal, accumOutGm[combineAccumOutOffset], copyInParams, copyInPadParams);
    inputQue1.EnQue(accumOutLocal);
}

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::ComputeScaleValue(LocalTensor<T> &lseSum, LocalTensor<T> &lseMax,
                                                                uint32_t startRow, uint32_t dealRowCount)
{
    LocalTensor<T> lseMaxUb = softmaxMaxUb[0];
    LocalTensor<T> lseSumUb = softmaxSumUb[0];
    LocalTensor<T> lseExpUb = tmpBuff1.Get<T>();

    // lseLocal的shape为[actualCombineLoopSize, dealRowCount * FP32_ONE_BLOCK_SIZE]
    Duplicate(lseMaxUb, -FLOAT_MAX, dealRowCount * FP32_ONE_BLOCK_SIZE);
    Duplicate(lseSumUb, FLOAT_ZERO, dealRowCount * FP32_ONE_BLOCK_SIZE);
    pipe_barrier(PIPE_V);
    for (uint32_t i = 0; i < actualCombineLoopSize; ++i) {
        Max(lseMaxUb, lseMaxUb, lseMax[i * dealRowCount * FP32_ONE_BLOCK_SIZE], dealRowCount * FP32_ONE_BLOCK_SIZE);
        pipe_barrier(PIPE_V);
    }
    for (uint32_t i = 0; i < actualCombineLoopSize; ++i) {
        Sub(lseExpUb[i * dealRowCount * FP32_ONE_BLOCK_SIZE], lseMax[i * dealRowCount * FP32_ONE_BLOCK_SIZE], lseMaxUb,
            dealRowCount * FP32_ONE_BLOCK_SIZE);
    }
    pipe_barrier(PIPE_V);
    Exp(lseExpUb, lseExpUb, actualCombineLoopSize * dealRowCount * FP32_ONE_BLOCK_SIZE);
    pipe_barrier(PIPE_V);

    Mul(lseSum, lseSum, lseExpUb, actualCombineLoopSize * dealRowCount * FP32_ONE_BLOCK_SIZE);
    pipe_barrier(PIPE_V);

    for (uint32_t i = 0; i < actualCombineLoopSize; ++i) {
        Add(lseSumUb, lseSumUb, lseSum[i * dealRowCount * FP32_ONE_BLOCK_SIZE], dealRowCount * FP32_ONE_BLOCK_SIZE);
        pipe_barrier(PIPE_V);
    }

    for (uint32_t i = 0; i < actualCombineLoopSize; ++i) {
        Div(lseSum[i * dealRowCount * FP32_ONE_BLOCK_SIZE], lseSum[i * dealRowCount * FP32_ONE_BLOCK_SIZE], lseSumUb,
            dealRowCount * FP32_ONE_BLOCK_SIZE);
    }
    pipe_barrier(PIPE_V);

    // if constexpr (SHARED_PREFIX) {
    //     SysPrefixSaveLseFd(lseSumUb, lseMaxUb, startRow, dealRowCount);
    // } else if (softmaxLseFlag) {
    //     LocalTensor<T> softmaxlseUb = outputQue2.template AllocTensor<T>();
    //     Log(softmaxlseUb, lseSumUb, dealRowCount * FP32_ONE_BLOCK_SIZE);
    //     pipe_barrier(PIPE_V);
    //     Add(softmaxlseUb, softmaxlseUb, lseMaxUb, dealRowCount * FP32_ONE_BLOCK_SIZE);
    //     pipe_barrier(PIPE_V);
    //     outputQue2.EnQue(softmaxlseUb);
    //     outputQue2.DeQue<T>();

    //     DataCopyExtParams intriParams1;
    //     intriParams1.blockLen = sizeof(T);
    //     intriParams1.blockCount = dealRowCount;
    //     intriParams1.srcStride = 0;
    //     intriParams1.dstStride = 0;
    //     DataCopyPad(softmaxLseGm[bIdx * kvHeadNum * gSize + n2Idx * gSize + startRow], softmaxlseUb, intriParams1);
    //     outputQue2.FreeTensor(softmaxlseUb);
    // }
}

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::ReduceFinalRes(LocalTensor<T> &dst, LocalTensor<T> &lseLocal,
                                                             uint32_t startRow, uint32_t dealRowCount)
{
    BinaryRepeatParams repeatParams;
    repeatParams.src0RepStride = 1;
    repeatParams.src0BlkStride = 0;
    repeatParams.src1RepStride = headDimAlign / FP32_ONE_BLOCK_SIZE;
    repeatParams.dstRepStride = headDimAlign / FP32_ONE_BLOCK_SIZE;
    int32_t dtypeMask = 256 / sizeof(float);
    int32_t mulLoop = headDimAlign / dtypeMask;
    int32_t mulRemain = headDimAlign % dtypeMask;

    // 第一次，mul结果直接放到dst里
    CopyAccumOutIn(0, startRow, dealRowCount);
    LocalTensor<T> accumOutLocal = inputQue1.DeQue<T>();
    for (int i = 0; i < mulLoop; i++) {
        Mul(dst[i * dtypeMask], lseLocal, accumOutLocal[i * dtypeMask], dtypeMask, dealRowCount, repeatParams);
    }
    if (mulRemain > 0) {
        Mul(dst[mulLoop * dtypeMask], lseLocal, accumOutLocal[mulLoop * dtypeMask], mulRemain, dealRowCount,
            repeatParams);
    }
    pipe_barrier(PIPE_V);
    inputQue1.FreeTensor(accumOutLocal);

    for (uint32_t j = 1; j < actualCombineLoopSize; ++j) {
        CopyAccumOutIn(j, startRow, dealRowCount);
        LocalTensor<T> accumOutLocal = inputQue1.DeQue<T>();
        for (int i = 0; i < mulLoop; i++) {
            Mul(accumOutLocal[i * dtypeMask], lseLocal[j * dealRowCount * FP32_ONE_BLOCK_SIZE],
                accumOutLocal[i * dtypeMask], dtypeMask, dealRowCount, repeatParams);
        }
        if (mulRemain > 0) {
            Mul(accumOutLocal[mulLoop * dtypeMask], lseLocal[j * dealRowCount * FP32_ONE_BLOCK_SIZE],
                accumOutLocal[mulLoop * dtypeMask], mulRemain, dealRowCount, repeatParams);
        }
        pipe_barrier(PIPE_V);
        Add(dst, dst, accumOutLocal, dealRowCount * headDimAlign);
        pipe_barrier(PIPE_V);
        // pipe_barrier(PIPI_V)与inputQue1.FreeTensor之间没有关系，这里的PIPE_V是为了让Add和接下来的VEC指令隔开
        inputQue1.FreeTensor(accumOutLocal);
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyFinalResOut(LocalTensor<T> &accumOutLocal,
                                                                                     uint32_t startRow,
                                                                                     uint32_t dealRowCount)
{
    if constexpr (!POST_QUANT) {
        LocalTensor<OUT_T> tmpBmm2ResCastTensor = outputQue1.AllocTensor<OUT_T>();
        uint32_t shapeArray[] = {dealRowCount, (uint32_t)headDim};
        tmpBmm2ResCastTensor.SetShapeInfo(ShapeInfo(2, shapeArray, DataFormat::ND));
        if constexpr (IsSameType<OUT_T, bfloat16_t>::value) { // bf16 采取四舍六入五成双模式
            Cast(tmpBmm2ResCastTensor, accumOutLocal, AscendC::RoundMode::CAST_RINT, dealRowCount * headDimAlign);
        } else {
            Cast(tmpBmm2ResCastTensor, accumOutLocal, AscendC::RoundMode::CAST_ROUND, dealRowCount * headDimAlign);
        }

        outputQue1.EnQue(tmpBmm2ResCastTensor);
        outputQue1.DeQue<OUT_T>();
        Bmm2DataCopyOut(attenOutOffset, tmpBmm2ResCastTensor, startRow, dealRowCount, headDimAlign, headDim);
        outputQue1.FreeTensor(tmpBmm2ResCastTensor);
    } else {
        LocalTensor<OUT_T> bmm2ResUbInt8 = outputQue1.AllocTensor<OUT_T>();
        uint32_t shapeArray[] = {dealRowCount, (uint32_t)headDim};
        bmm2ResUbInt8.SetShapeInfo(ShapeInfo(2, shapeArray, DataFormat::ND));
        PostQuant(perChannelQuantOffset, accumOutLocal, bmm2ResUbInt8, startRow, dealRowCount, headDimAlign, headDim);
        outputQue1.EnQue(bmm2ResUbInt8);
        outputQue1.DeQue<OUT_T>();
        Bmm2DataCopyOut(attenOutOffset, bmm2ResUbInt8, startRow, dealRowCount, headDimAlign, headDim);
        outputQue1.FreeTensor(bmm2ResUbInt8);
    }
}

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CombineSplitKVRes()
{
    if (curActualSeqLen != 0) {
        uint32_t gSplitSizeLse = BUFFER_SIZE_BYTE_16K / (BYTE_BLOCK * splitKVNum);
        uint32_t gSplitSizeAccumOut = BASE_BLOCK_MAX_ELEMENT_NUM / headDimAlign;
        // 取两者较小的，用来切g，保证ub够用
        uint32_t gSplitSize = (gSplitSizeLse < gSplitSizeAccumOut) ? gSplitSizeLse : gSplitSizeAccumOut;
        gSplitSize = (gSplitSize > gSize) ? gSize : gSplitSize; // 最大为gSize
        uint32_t loopCount = (gSize + gSplitSize - 1) / gSplitSize;
        uint32_t tailSplitSize = gSize - (loopCount - 1) * gSplitSize;

        // 尾块与非尾块都使用这些ub，减少处理次数
        for (uint32_t i = 0, actualGSplitSize = gSplitSize; i < loopCount; i++) {
            uint32_t startRow = i * gSplitSize;
            if ((i + 1) == loopCount) {
                actualGSplitSize = tailSplitSize;
            }
            CopyLseIn(startRow, actualGSplitSize);
            LocalTensor<T> lseSum = inputQue2.DeQue<T>();
            LocalTensor<T> lseMax = inputQue1.DeQue<T>();
            ComputeScaleValue(lseSum, lseMax, startRow, actualGSplitSize);
            inputQue1.FreeTensor(lseMax);

            uint32_t gSplitBmm2UbSize = headDimAlign * actualGSplitSize;
            LocalTensor<T> tmp1 = tmpBuff1.Get<T>(gSplitBmm2UbSize);
            ReduceFinalRes(tmp1, lseSum, startRow, actualGSplitSize);
            inputQue2.FreeTensor(lseSum);

            if constexpr (SHARED_PREFIX) {
                SysPrefixSaveAttenRes(bIdx, n2Idx, tmp1, startRow, actualGSplitSize, calcSysPrefixFlag);
            } else {
                CopyFinalResOut(tmp1, startRow, actualGSplitSize);
            }
        }
    }
}

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::FlashDecodeCompute()
{
    bIdx = tmpBlockIdx / kvHeadNum;
    n2Idx = tmpBlockIdx % kvHeadNum;
    attenOutOffset = bIdx * kvHeadNum * gSize * headDim + n2Idx * gSize * headDim;
    perChannelQuantOffset = n2Idx * headDim * gSize;
    gSizeStart = 0;
    if (tmpBlockIdx >= batchSize * kvHeadNum) {
        return;
    }

    if (actualLenDims == 0) {
        curActualSeqLen = kvSeqSize;
        if (!batchContinuous) {
            curActualSeqLen = SeqLenFromTensorList(bIdx);
        }
    } else if (actualLenDims == 1) {
        curActualSeqLen = actualSeqLengthsGm.GetValue(0);
    } else {
        curActualSeqLen = actualSeqLengthsGm.GetValue(bIdx);
    }

    actualCombineLoopSize = (curActualSeqLen + sInnerLoopSize - 1) / sInnerLoopSize;

    if (SHARED_PREFIX) {
        if (calcSysPrefixFlag) {
            for (bIdx = 0; bIdx < batchSizeQ; bIdx++) {
                CombineSplitKVRes();
            }
            return;
        }
    }

    CombineSplitKVRes();
}

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::ComputeLogSumExpAndCopyToGm(const ExtraInfoMla &info, LocalTensor<T> &softmaxSumUb,
                                                                          LocalTensor<T> &softmaxMaxUb)
{
    size_t size = gSizeVector * FP32_ONE_BLOCK_SIZE;
    size_t offset = info.bIdx * kvHeadNum * splitKVNum * gSize * FP32_ONE_BLOCK_SIZE +
                    info.n2Idx * splitKVNum * gSize * FP32_ONE_BLOCK_SIZE + 
                    s2IdxFD * gSize * FP32_ONE_BLOCK_SIZE + gSizeStart * FP32_ONE_BLOCK_SIZE;
    // lseSumFdGm: batchQ * kvHeadNum * splitKVNum * gSize * FP32_ONE_BLOCK_SIZE
    CopyFixedUbToGm(lseSumFdGm[offset], softmaxSumUb, size);

    // if constexpr (ANTIQUANT && ANTIQUANT_PER_CHANNEL) {
    //     if (softmaxLseFlag && antiqOffsetExistFlag) {
    //         // per chnnel msd mm1 计算优化舍弃了offset，输出lse需要补回，以保持和公式一致
    //         Muls(qRowSumUb, qRowSumUb, static_cast<T>(tilingData->baseParams.scaleValue), gSize * FP32_ONE_BLOCK_SIZE);
    //         pipe_barrier(PIPE_V);
    //         Add(softmaxMaxUb, softmaxMaxUb, qRowSumUb, gSize * FP32_ONE_BLOCK_SIZE);
    //         pipe_barrier(PIPE_V);
    //     }
    // }

    CopyFixedUbToGm(lseMaxFdGm[offset], softmaxMaxUb, size);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SoftmaxLseCopyOut(LocalTensor<T> &softmaxSumUb,
                                                                                       LocalTensor<T> &softmaxMaxUb)
{
    // LocalTensor<T> lseUb = tmpBuff3.Get<T>(gSize * FP32_ONE_BLOCK_SIZE);
    // Log(lseUb, softmaxSumUb, gSize * FP32_ONE_BLOCK_SIZE);
    // pipe_barrier(PIPE_V);
    // Add(lseUb, lseUb, softmaxMaxUb, gSize * FP32_ONE_BLOCK_SIZE);
    // pipe_barrier(PIPE_V);

    // if constexpr (ANTIQUANT && ANTIQUANT_PER_CHANNEL) {
    //     if (softmaxLseFlag && antiqOffsetExistFlag) {
    //         // per chnnel msd mm1 计算优化舍弃了offset，输出lse需要补回，以保持和公式一致
    //         Muls(qRowSumUb, qRowSumUb, static_cast<T>(tilingData->baseParams.scaleValue), gSize * FP32_ONE_BLOCK_SIZE);
    //         pipe_barrier(PIPE_V);
    //         Add(lseUb, lseUb, qRowSumUb, gSize * FP32_ONE_BLOCK_SIZE);
    //         pipe_barrier(PIPE_V);
    //     }
    // }

    // LocalTensor<T> softmaxlseUb = outputQue2.template AllocTensor<T>();
    // DataCopy(softmaxlseUb, lseUb, gSize * FP32_ONE_BLOCK_SIZE);
    // outputQue2.EnQue(softmaxlseUb);
    // outputQue2.DeQue<T>();

    // DataCopyExtParams intriParams1;
    // intriParams1.blockLen = sizeof(T);
    // intriParams1.blockCount = gSize;
    // intriParams1.srcStride = 0;
    // intriParams1.dstStride = 0;
    // DataCopyPad(softmaxLseGm[bIdx * kvHeadNum * gSize + n2Idx * gSize], softmaxlseUb, intriParams1);
    // outputQue2.FreeTensor(softmaxlseUb);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::Bmm1Compute(const uint32_t bn2Idx,
                                                                                 const uint32_t sInnerLoopIdx)
{
    if (SHARED_PREFIX) {
        if (calcSysPrefixFlag) {
            SysPrefixBmm1Compute(bn2Idx, sInnerLoopIdx);
            return;
        }
    }
    Bmm1ComputeCommon(bn2Idx, sInnerLoopIdx);
}
// template <typename IFAT>
// __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::Bmm1ComputeCommon(const uint32_t bn2Idx,
//                                                                                        const uint32_t sInnerLoopIdx)
// {
//     if constexpr (PAGE_ATTENTION) {
//         bmm1PageAttentionDataUb = bmm1PageAttentionDataBuff.Get<uint32_t>();
//         bmm1PageAttentionDataUb.SetValue(0, bIdx);
//         bmm1PageAttentionDataUb.SetValue(1, n2Idx);
//         bmm1PageAttentionDataUb.SetValue(2, sInnerLoopIdx);
//         // DataCopy 不支持64位拷贝，2个gm地址需在V侧设置时拆分，在回调里拼接
//         bmm1PageAttentionDataUb.SetValue(3, (uint32_t)((reinterpret_cast<uint64_t>(key_) >> 32) & 0x00000000ffffffff));
//         bmm1PageAttentionDataUb.SetValue(4, (uint32_t)(reinterpret_cast<uint64_t>(key_)));
//         bmm1PageAttentionDataUb.SetValue(
//             5, (uint32_t)((reinterpret_cast<uint64_t>(blocktablePtr) >> 32) & 0x00000000ffffffff));
//         bmm1PageAttentionDataUb.SetValue(6, (uint32_t)(reinterpret_cast<uint64_t>(blocktablePtr)));

//         event_t eventIDSToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
//         SetFlag<HardEvent::S_MTE3>(eventIDSToMTE3);
//         WaitFlag<HardEvent::S_MTE3>(eventIDSToMTE3);

//         DataCopy(bmm1CallBackDataGm, bmm1PageAttentionDataUb, 8); // 对齐

//         event_t eventIDMTE3ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
//         SetFlag<HardEvent::MTE3_S>(eventIDMTE3ToS);
//         WaitFlag<HardEvent::MTE3_S>(eventIDMTE3ToS);

//         mm.SetSelfDefineData(reinterpret_cast<uint64_t>(bmm1CallBackDataPtr));
//     }
    
//     if constexpr (ANTIQUANT) {
//         // mm.SetTensorA(queryPreProcessResGm);
//     } else {
//         mm.SetTensorA(queryGm[tensorACoreOffset]);
//     }
//     mm.SetTensorB(keyGm[tensorBOffset], true);

//     mm.SetTail(msdIterNum * gSize, actualSingleProcessSInnerSize, headDim);
//     // mm.template IterateAll<false>(mm1ResGm, false, false, true);
//     mm.WaitIterateAll();
//     mm.End();
// }

// template <typename IFAT>
// __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixBmm1Compute(const uint32_t bn2Idx,
//                                                                                           const uint32_t sInnerLoopIdx)
// {
//     if constexpr (ANTIQUANT) {
//         // mm1Sp.SetTensorA(queryPreProcessResGm);
//     } else {
//         mm1Sp.SetTensorA(prefixQueryPreProcessResGm);
//     }

//     mm1Sp.SetTensorB(keyGm[tensorBOffset], true);

//     uint32_t M = msdIterNum * gSize * batchSizeQ;

//     mm1Sp.SetTail(M, actualSingleProcessSInnerSize, headDim);
//     // mm1Sp.template IterateAll<false>(mm1ResGm, false, false, true);
//     mm1Sp.WaitIterateAll();
//     mm1Sp.End();
// }

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::Bmm2Compute(const uint32_t bn2Idx,
                                                                                 const uint32_t sInnerLoopIdx)
{
    if (SHARED_PREFIX) {
        if (calcSysPrefixFlag) {
            SysPrefixBmm2Compute(bn2Idx, sInnerLoopIdx);
            return;
        }
    }
    Bmm2ComputeCommon(bn2Idx, sInnerLoopIdx);
}
// template <typename IFAT>
// __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::Bmm2ComputeCommon(const uint32_t bn2Idx,
//                                                                                        const uint32_t sInnerLoopIdx)
// {
//     if constexpr (PAGE_ATTENTION) {
//         bmm2PageAttentionDataUb = bmm2PageAttentionDataBuff.Get<uint32_t>();
//         bmm2PageAttentionDataUb.SetValue(0, bIdx);
//         bmm2PageAttentionDataUb.SetValue(1, n2Idx);
//         bmm2PageAttentionDataUb.SetValue(2, sInnerLoopIdx);
//         // DataCopy 不支持64位拷贝，2个gm地址需在V侧设置时拆分，在回调里拼接
//         bmm2PageAttentionDataUb.SetValue(3,
//                                          (uint32_t)((reinterpret_cast<uint64_t>(value_) >> 32) & 0x00000000ffffffff));
//         bmm2PageAttentionDataUb.SetValue(4, (uint32_t)(reinterpret_cast<uint64_t>(value_)));
//         bmm2PageAttentionDataUb.SetValue(
//             5, (uint32_t)((reinterpret_cast<uint64_t>(blocktablePtr) >> 32) & 0x00000000ffffffff));
//         bmm2PageAttentionDataUb.SetValue(6, (uint32_t)(reinterpret_cast<uint64_t>(blocktablePtr)));

//         event_t eventIDSToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
//         SetFlag<HardEvent::S_MTE3>(eventIDSToMTE3);
//         WaitFlag<HardEvent::S_MTE3>(eventIDSToMTE3);

//         DataCopy(bmm2CallBackDataGm, bmm2PageAttentionDataUb, 8); // 对齐

//         event_t eventIDMTE3ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
//         SetFlag<HardEvent::MTE3_S>(eventIDMTE3ToS);
//         WaitFlag<HardEvent::MTE3_S>(eventIDMTE3ToS);

//         bmm2.SetSelfDefineData(reinterpret_cast<uint64_t>(bmm2CallBackDataPtr));
//     }
    
//     // bmm2.SetTensorA(vec1ResGm);
//     bmm2.SetTensorB(valueGm[valueOffset]);
//     if constexpr (KVINT4) {
//         if (actualSingleProcessSInnerSize % 2 == 1) {
//             bmm2.SetTail(msdIterNum * gSize, headDim, actualSingleProcessSInnerSize + 1);
//         } else {
//             bmm2.SetTail(msdIterNum * gSize, headDim, actualSingleProcessSInnerSize);
//         }
//     } else {
//         bmm2.SetTail(msdIterNum * gSize, headDim, actualSingleProcessSInnerSize);
//     }
//     //bmm2.template IterateAll<false>(mm2ResGm, false, false, true);
//     bmm2.WaitIterateAll();
//     bmm2.End();
// }

// template <typename IFAT>
// __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixBmm2Compute(const uint32_t bn2Idx,
//                                                                                           const uint32_t sInnerLoopIdx)
// {
//     // mm2Sp.SetTensorA(vec1ResGm);
//     mm2Sp.SetTensorB(valueGm[valueOffset]);

//     uint32_t M = msdIterNum * gSize * batchSizeQ;
//     if constexpr (KVINT4) {
//         if (actualSingleProcessSInnerSize % 2 == 1) {
//             mm2Sp.SetTail(M, headDim, actualSingleProcessSInnerSize + 1);
//         } else {
//             mm2Sp.SetTail(M, headDim, actualSingleProcessSInnerSize);
//         }
//     } else {
//         mm2Sp.SetTail(M, headDim, actualSingleProcessSInnerSize);
//     }
//     // mm2Sp.template IterateAll<false>(mm2ResGm, false, false, true);
//     mm2Sp.WaitIterateAll();
//     mm2Sp.End();
// }

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::ElewiseCompute(const ExtraInfoMla &info, LocalTensor<T> &mmResUb, TBuf<> &tmpBuf, uint32_t startRow,
                                                             uint32_t dealRowCount, uint32_t columnCount,
                                                             uint32_t actualColumnCount)
{
    Muls(mmResUb, mmResUb, static_cast<T>(tilingData->baseParams.scaleValue), dealRowCount * columnCount);
    pipe_barrier(PIPE_V);

    // return; // todo mask
    // pse shift mask
    if (pseShiftFlag) {
        PseShiftCopyIn(info, startRow, dealRowCount, actualColumnCount);
        LocalTensor<pseShiftType> pseShiftUb = inputQue1.DeQue<pseShiftType>();
        LocalTensor<float> pseShiftUbFloat = tmpBuf.Get<float>();
        for (uint32_t i = 0; i < dealRowCount; ++i) {
            Cast(pseShiftUbFloat[i * columnCount], pseShiftUb[i * pseMaskSizeAlign], AscendC::RoundMode::CAST_NONE,
                 pseMaskSizeAlign);
        }

        inputQue1.FreeTensor(pseShiftUb);
        pipe_barrier(PIPE_V);
        Add(mmResUb, mmResUb, pseShiftUbFloat, dealRowCount * columnCount);
        pipe_barrier(PIPE_V);
        pseShiftOffset = info.pseShiftCoreOffset + dealRowCount * columnCount;
    }

    // attenMask
    if (attenMaskFlag == 1) {
        LocalTensor<bool> attenMaskUb;
        if (qSeqSize > 1) {  // 投机推理模式
            AttenMaskCopyIn(info);
            attenMaskUb = inputQue2.DeQue<bool>();
            uint32_t maskBlockSize = info.s1Size * attenMaskSizeAlign;
            for (int32_t i = 0; i < dealRowCount / info.s1Size; i++) {
                DataCopy(attenMaskUb[i * maskBlockSize], attenMaskUb, maskBlockSize);
            }
        } else {
            AttenMaskCopyIn(info.attenMaskOffset, dealRowCount, actualColumnCount);
            attenMaskUb = inputQue2.DeQue<bool>();
            for (int i = 1; i < dealRowCount; i++) {
                DataCopy(attenMaskUb[i * attenMaskSizeAlign], attenMaskUb, attenMaskSizeAlign);
            }
        }

        pipe_barrier(PIPE_V);

        LocalTensor<uint8_t> ubWorkSpace = tmpBuf.Get<uint8_t>(selectWithByteMaskTmpMinSize);
        SelectWithBytesMaskShapeInfo selectWithBytesMaskShapeInfo;
        selectWithBytesMaskShapeInfo.firstAxis = dealRowCount;
        selectWithBytesMaskShapeInfo.srcLastAxis = columnCount;
        selectWithBytesMaskShapeInfo.maskLastAxis = attenMaskSizeAlign;
        attenMaskUb.SetSize(dealRowCount * attenMaskSizeAlign); // Select接口要求mask size与参数匹配
        mmResUb.SetSize(dealRowCount * columnCount);            // Select接口要求src size与参数匹配
        SelectWithBytesMask(mmResUb, mmResUb, BOOL_ATTEN_MASK_SCALAR_VALUE, attenMaskUb, ubWorkSpace,
                            selectWithBytesMaskShapeInfo);
        mmResUb.SetSize(BUFFER_SIZE_BYTE_32K / sizeof(T)); // mmResUb Size复原,mask不用复原,与原来一致
        inputQue2.FreeTensor(attenMaskUb);

        pipe_barrier(PIPE_V);
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SoftmaxFlashV2Compute(const ExtraInfoMla &info,
    LocalTensor<T> &mmResUb, LocalTensor<uint8_t> &softmaxTmpUb, uint32_t startRow, uint32_t dealRowCount,
    uint32_t columnCount, uint32_t actualColumnCount)
{
    uint32_t baseOffset = startRow * BLOCK_ELEMENT_NUM;
    SoftMaxShapeInfo srcShape{dealRowCount, columnCount, dealRowCount, actualColumnCount};
    SoftMaxTiling newTiling =
        SoftMaxFlashV2TilingFunc(srcShape, sizeof(T), sizeof(T), softmaxTmpUb.GetSize(), true, false);

    LocalTensor<T> inSumTensor;
    LocalTensor<T> inMaxTensor;
    uint32_t outIdx = info.loop % (PRE_LOAD_NUM_MLA);
    if (info.isFirstSInnerLoop) {
        inMaxTensor = softmaxMaxDefaultUb;
        inSumTensor = softmaxSumDefaultUb;
    } else {
        uint32_t inIdx = (info.loop -1) % (PRE_LOAD_NUM_MLA);
        inMaxTensor = softmaxMaxUb[inIdx * BUFFER_SIZE_BYTE_2K / sizeof(T) + baseOffset];
        inSumTensor = softmaxSumUb[inIdx * BUFFER_SIZE_BYTE_2K / sizeof(T) + baseOffset];
    }

    SoftmaxFlashV2<T, true, true, false, false, IFA_SOFTMAX_FLASHV2_CFG>(
        mmResUb, softmaxSumUb[outIdx * BUFFER_SIZE_BYTE_2K / sizeof(T) + baseOffset],
        softmaxMaxUb[outIdx * BUFFER_SIZE_BYTE_2K / sizeof(T) + baseOffset], mmResUb, softmaxExpUb[outIdx * BUFFER_SIZE_BYTE_2K / sizeof(T) + baseOffset],
        inSumTensor, inMaxTensor, softmaxTmpUb, newTiling, srcShape);
    if (!FLASH_DECODE && info.curSInnerLoopTimes == 1) {
        pipe_barrier(PIPE_V);
        RowDivs(mmResUb, mmResUb, softmaxSumUb[outIdx * BUFFER_SIZE_BYTE_2K / sizeof(T) + baseOffset], dealRowCount,
                columnCount, actualColumnCount);
    }
}

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::Bmm2FDDataCopyOut(const ExtraInfoMla &info, LocalTensor<T> &attenOutUb, uint32_t startRow,
                                                                uint32_t dealRowCount, uint32_t columnCount,
                                                                uint32_t actualColumnCount)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = dealRowCount;
    dataCopyParams.blockLen = actualColumnCount * sizeof(T);
    dataCopyParams.srcStride = (columnCount - actualColumnCount) / (BYTE_BLOCK / sizeof(T));
    dataCopyParams.dstStride = 0;

    LocalTensor<T> tmp = outputQue1.AllocTensor<T>();
    DataCopy(tmp, attenOutUb, columnCount * dealRowCount);
    outputQue1.EnQue(tmp);
    outputQue1.DeQue<T>();

    size_t base = (info.bIdx * qHeadNum + info.n2Idx * gSize) * splitKVNum * headDim;
    // accumOutGm: batchQ * kvHeadNum * gSize * kvSplitPart_ * headDimAlign_
    DataCopyPad(accumOutGm[base + s2IdxFD * gSize * actualColumnCount + 
                           startRow * actualColumnCount + gSizeStart * actualColumnCount], tmp, dataCopyParams);
    outputQue1.FreeTensor(tmp);
}

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::Bmm2DataCopyOut(uint64_t attenOutOffset, LocalTensor<OUT_T> &attenOutUb,
    uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = dealRowCount;
    dataCopyParams.blockLen = actualColumnCount * sizeof(OUT_T);
    dataCopyParams.srcStride = (columnCount - actualColumnCount) / (BYTE_BLOCK / sizeof(OUT_T));
    dataCopyParams.dstStride = 0;
    DataCopyPad(attentionOutGm[attenOutOffset + (gSizeStart + startRow) * actualColumnCount], attenOutUb, dataCopyParams);
}

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::Bmm2DataCopyOutTrans(const ExtraInfoMla &info, LocalTensor<OUT_T> &attenOutUb,
                                                               uint32_t startRow, uint32_t dealRowCount,
                                                               uint32_t columnCount, uint32_t actualColumnCount)
{
   if (qSeqSize == 1 || LAYOUT_T == LAYOUT::BNSD) {
      DataCopyExtParams dataCopyParams;
      dataCopyParams.blockCount = dealRowCount;
      dataCopyParams.blockLen = actualColumnCount * sizeof(OUT_T);
      dataCopyParams.srcStride = (columnCount - actualColumnCount) / (BYTE_BLOCK / sizeof(OUT_T));
      dataCopyParams.dstStride = 0;
      DataCopyPad(attentionOutGm[info.attenOutOffset + (gSizeStart * info.s1Size + startRow) * actualColumnCount], attenOutUb, dataCopyParams);
      return;
   }

   GlobalTensor<OUT_T> dst =
       attentionOutGm[info.attenOutOffset + (gSizeStart + startRow / info.s1Size) * actualColumnCount];

   for (uint32_t i = 0; i < info.s1Size; i++) {
      DataCopyExtParams dataCopyParams;
      dataCopyParams.blockCount = dealRowCount / info.s1Size;
      dataCopyParams.blockLen = actualColumnCount * sizeof(OUT_T);
      dataCopyParams.srcStride = (info.s1Size - 1) * columnCount / (BYTE_BLOCK / sizeof(OUT_T));
      dataCopyParams.dstStride = 0;

      DataCopyPad(dst[i * actualColumnCount * gSize], attenOutUb[i * columnCount], dataCopyParams);
   }
}

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::Bmm2CastAndCopyOut(const ExtraInfoMla &info, LocalTensor<T> &bmm2ResUb, uint32_t startRow,
                                                                 uint32_t dealRowCount, uint32_t columnCount,
                                                                 uint32_t actualColumnCount)
{
    if constexpr (FLASH_DECODE) {
        if (flashDecodeFlag) {
            Bmm2FDDataCopyOut(info, bmm2ResUb, startRow, dealRowCount, columnCount, actualColumnCount);
            return;
        }
    }

    if constexpr (SHARED_PREFIX) {
        SysPrefixSaveAttenRes(bIdx, n2Idx, bmm2ResUb, startRow, dealRowCount, calcSysPrefixFlag);
    } else {
        if constexpr (!POST_QUANT) {
            LocalTensor<OUT_T> tmpBmm2ResCastTensor = outputQue1.AllocTensor<OUT_T>();
            if constexpr (IsSameType<OUT_T, bfloat16_t>::value) { // bf16 采取四舍六入五成双模式
                Cast(tmpBmm2ResCastTensor, bmm2ResUb, AscendC::RoundMode::CAST_RINT, dealRowCount * columnCount);
            } else {
                Cast(tmpBmm2ResCastTensor, bmm2ResUb, AscendC::RoundMode::CAST_ROUND, dealRowCount * columnCount);
            }
            outputQue1.EnQue(tmpBmm2ResCastTensor);
            outputQue1.DeQue<OUT_T>();
            Bmm2DataCopyOutTrans(info, tmpBmm2ResCastTensor, startRow, dealRowCount, columnCount, actualColumnCount);
            outputQue1.FreeTensor(tmpBmm2ResCastTensor);
        } else {
            LocalTensor<OUT_T> bmm2ResUbInt8 = outputQue1.AllocTensor<OUT_T>();
            PostQuant(info.perChannelQuantOffset, bmm2ResUb, bmm2ResUbInt8, startRow, dealRowCount, columnCount, actualColumnCount);
            outputQue1.EnQue(bmm2ResUbInt8);
            outputQue1.DeQue<OUT_T>();
            Bmm2DataCopyOut(info.attenOutOffset, bmm2ResUbInt8, startRow, dealRowCount, columnCount, actualColumnCount);
            outputQue1.FreeTensor(bmm2ResUbInt8);
        }
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::PseShiftCopyIn(const ExtraInfoMla &info,  uint32_t startRow,
                                                                                    uint32_t rowCount,
                                                                                    uint32_t actualColumnCount)
{
    pseShiftOffset = info.pseShiftCoreOffset + gSizeStart * pseShiftS;
    LocalTensor<pseShiftType> pseShiftUb = inputQue1.AllocTensor<pseShiftType>();
    pseMaskSizeAlign = Align(actualColumnCount, 16U); // 16: align to 32bytes
    uint32_t computeSize = rowCount * pseMaskSizeAlign;
    pseShiftUb.SetSize(computeSize);
#if (__CCE_AICORE__ > 200)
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
#else
    for (uint32_t i = 0; i < rowCount; ++i) {
        DataCopy(pseShiftUb[i * pseMaskSizeAlign], pseShiftGm[pseShiftOffset + startRow * pseShiftS + i * pseShiftS],
                 pseMaskSizeAlign);
    }
#endif
    inputQue1.EnQue(pseShiftUb);
}

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::DealBmm1ResBaseBlock(const ExtraInfoMla &info, uint32_t startRow,
                                                                   uint32_t dealRowCount, uint32_t columnCount,
                                                                   uint32_t actualColumnCount)
{
    uint32_t computeSize = dealRowCount * columnCount;
    LocalTensor<T> mmResUb = tmpBuff1.Get<T>();

    size_t batchBase = 0;
    // if constexpr (SHARED_PREFIX) {
    //     if (calcSysPrefixFlag) {
    //         batchBase = bIdx * gSize * columnCount;
    //     }
    // }



    uint64_t inOutGmOffset = (info.loop % PRE_LOAD_NUM_MLA) * mmResUbSize + (gSizeStart * info.s1Size + startRow) * columnCount;

    LocalTensor<MM_OUT_T> tmpMmResUb = inputQue1.AllocTensor<MM_OUT_T>();
    
    if (qSeqSize == 1){
        DataCopy(tmpMmResUb, mm1ResGm[inOutGmOffset + batchBase], computeSize);
    } else {
         if constexpr (LAYOUT_T == LAYOUT::BNSD) {
            DataCopy(tmpMmResUb, mm1ResGm[inOutGmOffset + batchBase], computeSize);
         } else {
             uint64_t gmOffset =
                 (info.loop % PRE_LOAD_NUM_MLA) * mmResUbSize + (gSizeStart + startRow / info.s1Size) * columnCount;

             for (uint32_t i = 0; i < info.s1Size; i++) {
                 DataCopyParams dataCopyParams;
                 dataCopyParams.blockCount = dealRowCount / info.s1Size;
                 dataCopyParams.blockLen = columnCount * sizeof(MM_OUT_T) / 32U;
                 dataCopyParams.srcStride = 0;
                 dataCopyParams.dstStride = columnCount * (info.s1Size - 1) * sizeof(MM_OUT_T) / 32U;

                 GlobalTensor<MM_OUT_T> src = mm1ResGm[gmOffset + i * columnCount * info.gSize + batchBase];
                 DataCopy(tmpMmResUb[i * columnCount], src, dataCopyParams);
            }
         }
    }
    
    inputQue1.EnQue(tmpMmResUb);
    inputQue1.DeQue<MM_OUT_T>();
    DataCopy(mmResUb, tmpMmResUb, computeSize);
    inputQue1.FreeTensor(tmpMmResUb);
    pipe_barrier(PIPE_V);

    ElewiseCompute(info, mmResUb, tmpBuff2, startRow, dealRowCount, columnCount, actualColumnCount);

    LocalTensor<T> tmpAFloorUb = tmpBuff2.Get<T>();
    LocalTensor<uint8_t> softmaxTmpUb = tmpAFloorUb.template ReinterpretCast<uint8_t>();
    SoftmaxFlashV2Compute(info, mmResUb, softmaxTmpUb, startRow, dealRowCount, columnCount, actualColumnCount);
    pipe_barrier(PIPE_V);

    LocalTensor<KV_T> tmpMMResCastTensor = outputQue1.AllocTensor<KV_T>();
    Cast(tmpMMResCastTensor, mmResUb, AscendC::RoundMode::CAST_ROUND, computeSize);

    outputQue1.EnQue(tmpMMResCastTensor);
    outputQue1.DeQue<KV_T>();
    if (qSeqSize == 1) {
        DataCopy(vec1ResGm[inOutGmOffset + batchBase], tmpMMResCastTensor, computeSize);
    } else {
        if (!FLASH_DECODE && info.curSInnerLoopTimes == 1 && LAYOUT_T != LAYOUT::BNSD) {
            // GiSD == > SGiD
            uint64_t offset = (info.loop % PRE_LOAD_NUM_MLA) * mmResUbSize + (gSizeStart + startRow / info.s1Size) * columnCount;
            GlobalTensor<KV_T> dst = vec1ResGm[offset];
            for (uint32_t i = 0; i < info.s1Size; i++) {
                DataCopyParams dataCopyParams;
                dataCopyParams.blockCount = dealRowCount / info.s1Size;
                dataCopyParams.blockLen = columnCount * sizeof(KV_T) / BYTE_BLOCK;
                dataCopyParams.srcStride = (info.s1Size - 1) * columnCount * sizeof(KV_T) / BYTE_BLOCK;
                dataCopyParams.dstStride = 0;
                DataCopy(dst[i * columnCount * info.gSize], tmpMMResCastTensor[i * columnCount], dataCopyParams);
            }

        } else {
            DataCopy(vec1ResGm[inOutGmOffset + batchBase], tmpMMResCastTensor, computeSize);
        }
    }
    outputQue1.FreeTensor(tmpMMResCastTensor);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::AntiquantMatmulResCombine(
    LocalTensor<T> bmmResUb, GlobalTensor<MM_OUT_T> srcGm, uint32_t startRow, uint32_t dealRowCount,
    uint32_t columnCount, uint32_t actualColumnCount)
{
    uint32_t step = gSize * columnCount;
    uint32_t baseOffset = startRow * columnCount;
    uint32_t copySize = dealRowCount * columnCount;

    if constexpr (SHARED_PREFIX) {
        if (calcSysPrefixFlag) {
            baseOffset += bIdx * gSize * msdIterNum * columnCount;
        }
    }

    T scale = 1;
    uint32_t offset = baseOffset;
    for (uint32_t i = 0; i < msdIterNum; i++) {
        LocalTensor<MM_OUT_T> tmpCInt = inputQue1.AllocTensor<MM_OUT_T>();
        DataCopy(tmpCInt, srcGm[offset], copySize); // offset = i * step + baseOffset
        inputQue1.template EnQue(tmpCInt);

        tmpCInt = inputQue1.DeQue<MM_OUT_T>();
        if (i == 0) {
            Cast(bmmResUb, tmpCInt, AscendC::RoundMode::CAST_NONE, copySize);
        } else {
            LocalTensor<T> tmpCFp;
            tmpCFp = tmpCInt.template ReinterpretCast<T>();
            tmpCFp.SetSize(tmpCInt.GetSize());
            Cast(tmpCFp, tmpCInt, AscendC::RoundMode::CAST_NONE, copySize);
            pipe_barrier(PIPE_V);
            Muls(tmpCFp, tmpCFp, scale, copySize);
            pipe_barrier(PIPE_V);
            Add(bmmResUb, bmmResUb, tmpCFp, copySize);
        }
        inputQue1.FreeTensor(tmpCInt);

        offset += step;
        scale = scale / antiquantExpandCoeff;
    }
    pipe_barrier(PIPE_V);

    // muls 1/antiqCoeff1
    Muls(bmmResUb, bmmResUb, antiqCoeff2, copySize);
}

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::DealAntiqBmm1ResBaseBlock(const ExtraInfoMla &info, uint32_t startRow,
                                                                        uint32_t dealRowCount, uint32_t columnCount,
                                                                        uint32_t actualColumnCount)
{
    LocalTensor<T> mmResUb = tmpBuff1.Get<T>();
    uint64_t srcGmOffset = (info.loop % PRE_LOAD_NUM_MLA) * mmResUbSize + gSizeStart * columnCount;
    AntiquantMatmulResCombine(mmResUb, mm1ResGm[srcGmOffset], startRow, dealRowCount, columnCount, actualColumnCount);
    pipe_barrier(PIPE_V);

    LocalTensor<T> aMax = aMaxBmm1Ub[info.bn2IdxInCurCore % (PRE_LOAD_NUM_MLA)][startRow * BLOCK_ELEMENT_NUM];
    RowMuls(mmResUb, mmResUb, aMax, dealRowCount, columnCount, actualColumnCount);
    pipe_barrier(PIPE_V);

    // mul scalar and mask
    ElewiseCompute(info, mmResUb, tmpBuff2, startRow, dealRowCount, columnCount, actualColumnCount);
    LocalTensor<T> tmpAFloorUb = tmpBuff2.Get<T>();
    LocalTensor<uint8_t> softmaxTmpUb = tmpAFloorUb.template ReinterpretCast<uint8_t>();
    SoftmaxFlashV2Compute(info, mmResUb, softmaxTmpUb, startRow, dealRowCount, columnCount, actualColumnCount);
    pipe_barrier(PIPE_V);
    DealKvInt4ColumnOdd(mmResUb, dealRowCount, columnCount, actualColumnCount);

    size_t dstOffset = (info.loop % PRE_LOAD_NUM_MLA) * mmResUbSize + gSizeStart * columnCount;
    // if constexpr (SHARED_PREFIX) {
    //     if (calcSysPrefixFlag) {
    //         dstOffset = bIdx * gSize * msdIterNum * columnCount;
    //     }
    // }
    AntiquantSoftmaxResPreProcess(vec1ResGm[dstOffset], mmResUb, tmpAFloorUb, startRow, dealRowCount, columnCount,
                                  actualColumnCount);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::DealAntiqBmm1ResBaseBlockPerToken(const ExtraInfoMla &info,
    uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    LocalTensor<T> mmResUb = tmpBuff1.Get<T>();
    uint64_t srcGmOffset = (info.loop % PRE_LOAD_NUM_MLA) * mmResUbSize + gSizeStart * columnCount;
    AntiquantMatmulResCombine(mmResUb, mm1ResGm[srcGmOffset], startRow, dealRowCount, columnCount, actualColumnCount);

    uint32_t baseOffset = startRow * BLOCK_ELEMENT_NUM;
    LocalTensor<T> aMax = aMaxBmm1Ub[info.bn2IdxInCurCore % (PRE_LOAD_NUM_MLA)][baseOffset];
    LocalTensor<T> aRowSum = qRowSumUb[info.bn2IdxInCurCore % (PRE_LOAD_NUM_MLA)][baseOffset];
    uint32_t dtypeMask = REPEAT_ELEMENT_NUM;
    uint32_t mulLoop = actualColumnCount / dtypeMask;
    uint32_t mulRemain = actualColumnCount % dtypeMask;
    BinaryRepeatParams repeatParams;

    if (columnCount < REPEATE_STRIDE_UP_BOUND * BLOCK_ELEMENT_NUM) {
        if (antiqOffsetExistFlag) {
            CopyAntiquantParamsPerToken(keyAntiqOffsetGm, info.antiqKeyParamOffsetPerToken, columnCount, actualColumnCount);
            LocalTensor<T> antiqOffsetPerTokenUb = inputQue1.DeQue<T>();
            LocalTensor<T> tmpOffset = tmpBuff2.Get<T>();

            // rowsum(A) * offset
            repeatParams.src0RepStride = 1;
            repeatParams.src0BlkStride = 0;
            repeatParams.src1RepStride = 0;
            repeatParams.src1BlkStride = 1;
            repeatParams.dstRepStride = columnCount / BLOCK_ELEMENT_NUM;
            repeatParams.dstBlkStride = 1;
            for (uint32_t i = 0; i < mulLoop; i++) {
                Mul(tmpOffset[i * dtypeMask], aRowSum, antiqOffsetPerTokenUb[i * dtypeMask], dtypeMask, dealRowCount,
                    repeatParams);
            }
            if (mulRemain > 0) {
                Mul(tmpOffset[mulLoop * dtypeMask], aRowSum, antiqOffsetPerTokenUb[mulLoop * dtypeMask], mulRemain,
                    dealRowCount, repeatParams);
            }
            inputQue1.FreeTensor(antiqOffsetPerTokenUb);

            // Amax * C + rowsum(A) * offset
            repeatParams.src0RepStride = 1;
            repeatParams.src0BlkStride = 0;
            repeatParams.src1RepStride = columnCount / BLOCK_ELEMENT_NUM;
            repeatParams.src1BlkStride = 1;
            repeatParams.dstRepStride = columnCount / BLOCK_ELEMENT_NUM;
            repeatParams.dstBlkStride = 1;
            pipe_barrier(PIPE_V);
            for (uint32_t j = 0; j < mulLoop; j++) {
                FusedMulAdd(mmResUb[j * dtypeMask], aMax, tmpOffset[j * dtypeMask], dtypeMask, dealRowCount,
                            repeatParams);
            }
            if (mulRemain > 0) {
                FusedMulAdd(mmResUb[mulLoop * dtypeMask], aMax, tmpOffset[mulLoop * dtypeMask], mulRemain,
                            dealRowCount, repeatParams);
            }
        } else {
            // Amax * C
            repeatParams.src0RepStride = 1;
            repeatParams.src0BlkStride = 0;
            repeatParams.src1RepStride = columnCount / BLOCK_ELEMENT_NUM;
            repeatParams.src1BlkStride = 1;
            repeatParams.dstRepStride = columnCount / BLOCK_ELEMENT_NUM;
            repeatParams.dstBlkStride = 1;
            pipe_barrier(PIPE_V);
            for (int i = 0; i < mulLoop; i++) {
                Mul(mmResUb[i * dtypeMask], aMax, mmResUb[i * dtypeMask], dtypeMask, dealRowCount, repeatParams);
            }
            if (mulRemain > 0) {
                Mul(mmResUb[mulLoop * dtypeMask], aMax, mmResUb[mulLoop * dtypeMask], mulRemain, dealRowCount,
                    repeatParams);
            }
        }
    } else {
        repeatParams.src0RepStride = 8;
        repeatParams.src0BlkStride = 1;
        repeatParams.src1RepStride = 0;
        repeatParams.src1BlkStride = 0;
        repeatParams.dstRepStride = 8;
        repeatParams.dstBlkStride = 1;
        pipe_barrier(PIPE_V);
        for (uint32_t i = 0; i < dealRowCount; i++) {
            // Amax * C
            Mul(mmResUb[i * columnCount], mmResUb[i * columnCount], aMax[i * BLOCK_ELEMENT_NUM],
                dtypeMask, mulLoop, repeatParams);
            if (mulRemain > 0) {
                // Amax * C, deal column tail
                Mul(mmResUb[i * columnCount + mulLoop * dtypeMask], mmResUb[i * columnCount + mulLoop * dtypeMask],
                    aMax[i * BLOCK_ELEMENT_NUM], mulRemain, 1, repeatParams);
            }
        }

        if (antiqOffsetExistFlag) {
            CopyAntiquantParamsPerToken(keyAntiqOffsetGm, info.antiqKeyParamOffsetPerToken, columnCount, actualColumnCount);
            LocalTensor<T> antiqOffsetPerTokenUb = inputQue1.DeQue<T>();
            LocalTensor<T> tmpOffset = tmpBuff2.Get<T>();
            for (uint32_t i = 0; i < dealRowCount; i++) {
                // rowsum(A) * offset
                Mul(tmpOffset[i * columnCount], antiqOffsetPerTokenUb, aRowSum[i * BLOCK_ELEMENT_NUM],
                    dtypeMask, mulLoop, repeatParams);
                if (mulRemain > 0) {
                    // rowsum(A) * offset, deal column tail
                    Mul(tmpOffset[i * columnCount + mulLoop * dtypeMask], antiqOffsetPerTokenUb[mulLoop * dtypeMask],
                        aRowSum[i * BLOCK_ELEMENT_NUM], mulRemain, 1, repeatParams);
                }
            }
            inputQue1.FreeTensor(antiqOffsetPerTokenUb);

            pipe_barrier(PIPE_V);
            // Amax * C + rowsum(A) * offset
            Add(mmResUb, mmResUb, tmpOffset, dealRowCount * columnCount);
        }
    }
    pipe_barrier(PIPE_V);

    CopyAntiquantParamsPerToken(keyAntiqScaleGm, info.antiqKeyParamOffsetPerToken, columnCount, actualColumnCount);
    LocalTensor<T> antiqScalePerTokenUb = inputQue1.DeQue<T>();
    // (Amax * C + rowsum(A) * offset) * scale
    VecMulMat(mmResUb, antiqScalePerTokenUb, mmResUb, dealRowCount, columnCount, actualColumnCount);
    pipe_barrier(PIPE_V);
    inputQue1.FreeTensor(antiqScalePerTokenUb);

    // mul scalar and mask
    ElewiseCompute(info, mmResUb, tmpBuff2, startRow, dealRowCount, columnCount, actualColumnCount);

    LocalTensor<T> tmpAFloorUb = tmpBuff2.Get<T>();
    LocalTensor<uint8_t> softmaxTmpUb = tmpAFloorUb.template ReinterpretCast<uint8_t>();
    SoftmaxFlashV2Compute(info, mmResUb, softmaxTmpUb, startRow, dealRowCount, columnCount, actualColumnCount);
    pipe_barrier(PIPE_V);
    DealKvInt4ColumnOdd(mmResUb, dealRowCount, columnCount, actualColumnCount);

    // mmResUb mul scale
    CopyAntiquantParamsPerToken(valueAntiqScaleGm, info.antiqValueParamOffsetPerToken, columnCount, actualColumnCount);
    antiqScalePerTokenUb = inputQue1.DeQue<T>();
    VecMulMat(mmResUb, antiqScalePerTokenUb, mmResUb, dealRowCount, columnCount, actualColumnCount);
    pipe_barrier(PIPE_V);
    inputQue1.FreeTensor(antiqScalePerTokenUb);

    Adds(tmpAFloorUb, mmResUb, (T)0, dealRowCount * columnCount); // mmResUb need to be stored
    pipe_barrier(PIPE_V);
    if (antiqOffsetExistFlag) {
        LocalTensor<T> tmpAMax = tmpBuff3.Get<T>();

        // (mmResUb * scale) · offset = rowsum(mmResUb * scale * offset)
        CopyAntiquantParamsPerToken(valueAntiqOffsetGm, info.antiqValueParamOffsetPerToken, columnCount, actualColumnCount);
        antiqScalePerTokenUb = inputQue1.DeQue<T>();
        VecMulMat(tmpAFloorUb, antiqScalePerTokenUb, tmpAFloorUb, dealRowCount, columnCount, actualColumnCount);
        inputQue1.FreeTensor(antiqScalePerTokenUb);
        pipe_barrier(PIPE_V);
        // RowSum(tmpAMax, tmpAFloorUb, dealRowCount, columnCount, actualColumnCount);
        RowSumForLongColumnCount(tmpAMax, tmpAFloorUb, dealRowCount, columnCount, actualColumnCount);
        pipe_barrier(PIPE_V);
        Brcb(softmaxScaleResRowSumUb[info.loop % (PRE_LOAD_NUM_MLA)][baseOffset], tmpAMax, (dealRowCount + 7) / 8, {1, 8});
        pipe_barrier(PIPE_V);
        Adds(tmpAFloorUb, mmResUb, (T)0, dealRowCount * columnCount); // mmResUb need to be stored
        pipe_barrier(PIPE_V);
    }

    size_t dstOffset = (info.loop % PRE_LOAD_NUM_MLA) * mmResUbSize + gSizeStart * columnCount;
    // if constexpr (SHARED_PREFIX) {
    //     if (calcSysPrefixFlag) {
    //         dstOffset = bIdx * gSize * msdIterNum * columnCount;
    //     }
    // }
    AntiquantMatmulPreProcess(vec1ResGm[dstOffset], aMaxBmm2Ub[info.loop % PRE_LOAD_NUM_MLA], mmResUb, tmpAFloorUb,
        startRow, dealRowCount, columnCount, actualColumnCount);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::PreProcessVec1(uint32_t sInnerLoopIdx)
{
    // if constexpr (ANTIQUANT) {
    //     SysPrefixLoadMsdMax1(bIdx);
    //     if constexpr (ANTIQUANT_PER_TOKEN) {
    //         if (antiqOffsetExistFlag) {
    //             SysPrefixLoadMsdSum1(bIdx);
    //         }
    //     } else if (antiqOffsetExistFlag && softmaxLseFlag) {
    //         SysPrefixLoadMsdSum1(bIdx);
    //     }
    // }

    // if (sInnerLoopIdx != 0) {
    //     SysPrefixLoadSoftmaxMax(bIdx);
    //     SysPrefixLoadSoftmaxSum(bIdx);
    //     SysPrefixLoadSoftmaxExp(bIdx);
    // } else {
    //     Duplicate(softmaxMaxUb, SOFTMAX_MIN_NUM, gSize * BYTE_BLOCK);
    //     Duplicate(softmaxSumUb, FLOAT_ZERO, gSize * BYTE_BLOCK);
    // }
}

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::PostProcessVec1()
{
    if constexpr (ANTIQUANT && ANTIQUANT_PER_TOKEN) {
        SysPrefixSaveMsdMax2(bIdx);
        if (antiqOffsetExistFlag) {
            SysPrefixSaveMsdSum2(bIdx);
        }
    }
    SysPrefixSaveSoftmaxMax(bIdx);
    SysPrefixSaveSoftmaxSum(bIdx);
    SysPrefixSaveSoftmaxExp(bIdx);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::ProcessVec1Inner(const ExtraInfoMla &info)
{
    uint32_t gSplitSize = BASE_BLOCK_MAX_ELEMENT_NUM / (info.actualSingleProcessSInnerSizeAlign * info.s1Size) ;
    if (gSplitSize > gSizeVector) {
        gSplitSize = gSizeVector;
    }
    uint32_t loopCount = (gSizeVector + gSplitSize - 1) / gSplitSize;
    uint32_t tailSplitSize = gSizeVector - (loopCount - 1) * gSplitSize;

    for (uint32_t i = 0, dealSize = gSplitSize * info.s1Size; i < loopCount; i++) {
        if (i == (loopCount - 1)) {
            dealSize = tailSplitSize * info.s1Size;
        }
        if constexpr (ANTIQUANT) {
            if constexpr (ANTIQUANT_PER_CHANNEL) {
                DealAntiqBmm1ResBaseBlock(info, i * gSplitSize, dealSize, info.actualSingleProcessSInnerSizeAlign,
                                          info.actualSingleProcessSInnerSize);
            } else if constexpr (ANTIQUANT_PER_TOKEN) {
                DealAntiqBmm1ResBaseBlockPerToken(info, i * gSplitSize, dealSize,
                                                  info.actualSingleProcessSInnerSizeAlign, info.actualSingleProcessSInnerSize);
            }
        } else {
            DealBmm1ResBaseBlock(info, i * gSplitSize * info.s1Size, dealSize, info.actualSingleProcessSInnerSizeAlign,
                                 info.actualSingleProcessSInnerSize);
        }
    }

    if (info.s2Idx == info.curSInnerLoopTimes - 1) {
        if (flashDecodeFlag) {
            uint32_t outIdx = info.loop % (PRE_LOAD_NUM_MLA);
            auto sumTensor = softmaxSumUb[outIdx * BUFFER_SIZE_BYTE_2K / sizeof(T)];
            auto maxTensor = softmaxMaxUb[outIdx * BUFFER_SIZE_BYTE_2K / sizeof(T)];
            ComputeLogSumExpAndCopyToGm(info, sumTensor, maxTensor);
            return;
        }
    }

    // if (sInnerLoopIdx == sInnerLoopTimes - 1) {
    //     // if constexpr (SHARED_PREFIX) {
    //     //     if (!flashDecodeFlag) {
    //     //         SysPrefixSaveLseFA();
    //     //     } else if constexpr (FLASH_DECODE) {
    //     //         ComputeLogSumExpAndCopyToGm(softmaxSumUb, softmaxMaxUb);
    //     //     }
    //     //     return;
    //     // }


    //     // if (softmaxLseFlag) {
    //     //     // 将lse拷贝至GM
    //     //     SoftmaxLseCopyOut(softmaxSumUb, softmaxMaxUb);
    //     // }
    // }
}

// template <typename IFAT>
// __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::ProcessVec1(const uint32_t sInnerLoopIdx)
// {
//     if constexpr (SHARED_PREFIX) {
//         if (calcSysPrefixFlag) {
//             uint32_t bIdxOld = bIdx;
//             for (bIdx = 0; bIdx < batchSizeQ; bIdx++) {
//                 UpdateOffsetsVec(sInnerLoopIdx);
//                 PreProcessVec1(sInnerLoopIdx);
//                 ProcessVec1Inner(sInnerLoopIdx);
//                 PostProcessVec1();
//             }
//             bIdx = bIdxOld;
//             return;
//         }
//     }
//     ProcessVec1Inner(sInnerLoopIdx);
// }

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::DealBmm2ResBaseBlock(const ExtraInfoMla &info, uint32_t startRow,
                                                                   uint32_t dealRowCount, uint32_t columnCount,
                                                                   uint32_t actualColumnCount)
{
    uint32_t vec2ComputeSize = dealRowCount * columnCount;
    uint32_t baseOffset = startRow * BLOCK_ELEMENT_NUM;
    LocalTensor<T> bmm2ResUb = tmpBuff1.Get<T>();
    bmm2ResUb.SetSize(vec2ComputeSize);

    size_t batchBase = 0;
    if constexpr (SHARED_PREFIX) {
        if (calcSysPrefixFlag) {
            batchBase = bIdx * gSize * columnCount;
        }
    }

    uint64_t inOutBaseOffset = (gSizeStart * info.s1Size + startRow) * columnCount;
    uint64_t srcGmOffset = (info.loop % PRE_LOAD_NUM_MLA) * bmm2ResUbSize + inOutBaseOffset;
    LocalTensor<MM_OUT_T> tmpBmm2ResUb = inputQue1.AllocTensor<MM_OUT_T>();
    DataCopy(tmpBmm2ResUb, mm2ResGm[srcGmOffset + batchBase], vec2ComputeSize);
    inputQue1.EnQue(tmpBmm2ResUb);
    inputQue1.DeQue<MM_OUT_T>();
    DataCopy(bmm2ResUb, tmpBmm2ResUb, vec2ComputeSize);
    inputQue1.FreeTensor(tmpBmm2ResUb);

    // 除第一个循环外，均需要更新中间计算结果
    if (info.s2Idx > 0) {
        event_t eventIdMte2WaitMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(eventIdMte2WaitMte3);
        WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte2WaitMte3);
        LocalTensor<T> bmm2ResPreUb = inputQue2.AllocTensor<T>();
        uint64_t vec2ResGmOffset = ((info.loop - 1) % PRE_LOAD_NUM_MLA) * bmm2ResUbSize + inOutBaseOffset;
        DataCopy(bmm2ResPreUb, vec2ResGm[vec2ResGmOffset + batchBase], vec2ComputeSize);
        inputQue2.EnQue(bmm2ResPreUb);

        inputQue2.DeQue<T>();
        pipe_barrier(PIPE_V);
        uint32_t idx = info.loop % (PRE_LOAD_NUM_MLA);
        RowMuls(bmm2ResPreUb, bmm2ResPreUb, softmaxExpUb[idx * BUFFER_SIZE_BYTE_2K / sizeof(T) + baseOffset], dealRowCount, columnCount, actualColumnCount);
        pipe_barrier(PIPE_V);
        Add(bmm2ResUb, bmm2ResUb, bmm2ResPreUb, vec2ComputeSize);
        inputQue2.FreeTensor(bmm2ResPreUb);
    }

    // 最后一次输出计算结果，否则将中间结果暂存至workspace
    if (info.s2Idx + 1 == info.curSInnerLoopTimes) {
        pipe_barrier(PIPE_V);
        uint32_t idx = info.loop % (PRE_LOAD_NUM_MLA);
        RowDivs(bmm2ResUb, bmm2ResUb, softmaxSumUb[idx * BUFFER_SIZE_BYTE_2K / sizeof(T) + baseOffset], dealRowCount, columnCount, actualColumnCount);

        pipe_barrier(PIPE_V);
        Bmm2CastAndCopyOut(info, bmm2ResUb, startRow, dealRowCount, columnCount, actualColumnCount);
    } else {
        pipe_barrier(PIPE_V);
        LocalTensor<T> tmpBmm2Res = outputQue1.AllocTensor<T>();
        DataCopy(tmpBmm2Res, bmm2ResUb, dealRowCount * columnCount);
        outputQue1.EnQue(tmpBmm2Res);
        outputQue1.DeQue<T>();
        uint64_t vec2ResGmOffset = (info.loop % PRE_LOAD_NUM_MLA) * bmm2ResUbSize + inOutBaseOffset;
        DataCopy(vec2ResGm[vec2ResGmOffset + batchBase], tmpBmm2Res, vec2ComputeSize);

        outputQue1.FreeTensor(tmpBmm2Res);
    }
}

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::PostQuant(uint64_t perChannelQuantOffset, LocalTensor<T> &bmm2ResUb, LocalTensor<int8_t> &bmm2ResUbInt8,
                                                        uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount,
                                                        uint32_t actualColumnCount)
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
                DataCopyPad(quantScale2Ub, quantScale2Gm[perChannelQuantOffset + startRow * actualColumnCount + gSizeStart * actualColumnCount],
                            copyInParams, copyInPadParams);
                inputQue1.EnQue(quantScale2Ub);
                inputQue1.DeQue<float>();

                Mul(bmm2ResUb, quantScale2Ub, bmm2ResUb, copySize);
                inputQue1.FreeTensor(quantScale2Ub);
                pipe_barrier(PIPE_V);
            }
            if (isQuantOffset2Exist) {
                LocalTensor<float> quantOffset2Ub = inputQue1.AllocTensor<float>();
                DataCopyPad(quantOffset2Ub, quantOffset2Gm[perChannelQuantOffset + startRow * actualColumnCount + gSizeStart * actualColumnCount],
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
                DataCopyPad(quantScale2Ub, quantScale2Bf16Gm[perChannelQuantOffset + startRow * actualColumnCount + gSizeStart * actualColumnCount],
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
                DataCopyPad(quantOffset2Ub, quantOffset2Bf16Gm[perChannelQuantOffset + startRow * actualColumnCount + gSizeStart * actualColumnCount],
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
IncreFlashAttentionAttenPreloadMla<IFAT>::DealAntiqBmm2ResBaseBlock(const ExtraInfoMla &info, uint32_t startRow,
    uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    uint32_t baseOffset = startRow * BLOCK_ELEMENT_NUM;
    uint64_t srcGmOffset = (info.loop % PRE_LOAD_NUM_MLA) * bmm2ResUbSize + gSizeStart * columnCount;
    LocalTensor<T> bmm2ResUb = tmpBuff1.Get<T>();
    AntiquantMatmulResCombine(bmm2ResUb, mm2ResGm[srcGmOffset], startRow, dealRowCount, columnCount, actualColumnCount);

    uint32_t vec2ComputeSize = dealRowCount * columnCount;
    

    size_t batchBase = 0;
    if constexpr (SHARED_PREFIX) {
        if (calcSysPrefixFlag) {
            batchBase = bIdx * gSize * columnCount;
        }
    }

    // 除第一个循环外，均需要更新中间计算结果
    if (info.s2Idx > 0) {
        event_t eventIdMte2WaitMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(eventIdMte2WaitMte3);
        WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte2WaitMte3);
        uint64_t vec2ResGmOffset = ((info.loop - 1) % PRE_LOAD_NUM_MLA) * bmm2ResUbSize + (gSizeStart + startRow) * columnCount;
        LocalTensor<T> bmm2ResPreUb = inputQue2.AllocTensor<T>();
        DataCopy(bmm2ResPreUb, vec2ResGm[vec2ResGmOffset + batchBase], vec2ComputeSize);
        inputQue2.EnQue(bmm2ResPreUb);

        inputQue2.DeQue<T>();
        pipe_barrier(PIPE_V);

        uint32_t idx = info.loop % PRE_LOAD_NUM_MLA;
        RowMuls(bmm2ResPreUb, bmm2ResPreUb, softmaxExpUb[idx * BUFFER_SIZE_BYTE_2K / sizeof(T) + baseOffset],
            dealRowCount, columnCount, actualColumnCount);
        pipe_barrier(PIPE_V);
        Add(bmm2ResUb, bmm2ResUb, bmm2ResPreUb, vec2ComputeSize);
        inputQue2.FreeTensor(bmm2ResPreUb);
    }

    // 最后一次输出计算结果，否则将中间结果暂存至workspace
    if (info.s2Idx + 1 == info.curSInnerLoopTimes) {
        pipe_barrier(PIPE_V);
        uint32_t idx = info.loop % PRE_LOAD_NUM_MLA;
        RowDivs(bmm2ResUb, bmm2ResUb, softmaxSumUb[idx * BUFFER_SIZE_BYTE_2K / sizeof(T) + baseOffset],
            dealRowCount, columnCount, actualColumnCount);
        pipe_barrier(PIPE_V);

        if (antiqOffsetExistFlag) {
            // bmm2Res + offsetV
            CopyAntiquantScale(antiqOffsetUb, valueAntiqOffsetGm, info.antiqValueParamOffset);
            pipe_barrier(PIPE_V);
            VecAddMat(bmm2ResUb, antiqOffsetUb, bmm2ResUb, dealRowCount, columnCount, actualColumnCount);
            pipe_barrier(PIPE_V);
        }

        CopyAntiquantScale(antiqScaleUb, valueAntiqScaleGm, info.antiqValueParamOffset);
        pipe_barrier(PIPE_V);
        // ScaleV * bmm2Res
        VecMulMat(bmm2ResUb, antiqScaleUb, bmm2ResUb, dealRowCount, columnCount, actualColumnCount);
        pipe_barrier(PIPE_V);

        Bmm2CastAndCopyOut(info, bmm2ResUb, startRow, dealRowCount, columnCount, actualColumnCount);
    } else {
        pipe_barrier(PIPE_V);
        LocalTensor<T> tmpBmm2Res = outputQue1.AllocTensor<T>();
        DataCopy(tmpBmm2Res, bmm2ResUb, dealRowCount * columnCount);
        outputQue1.EnQue(tmpBmm2Res);
        outputQue1.DeQue<T>();
        uint64_t vec2ResGmOffset = (info.loop % PRE_LOAD_NUM_MLA) * bmm2ResUbSize + (gSizeStart + startRow) * columnCount;
        DataCopy(vec2ResGm[vec2ResGmOffset + batchBase], tmpBmm2Res, vec2ComputeSize);
        outputQue1.FreeTensor(tmpBmm2Res);
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::DealAntiqBmm2ResBaseBlockPerToken(const ExtraInfoMla &info,
    uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    LocalTensor<T> bmm2ResUb = tmpBuff1.Get<T>();
    uint64_t srcGmOffset = (info.loop % PRE_LOAD_NUM_MLA) * bmm2ResUbSize + gSizeStart * columnCount;
    AntiquantMatmulResCombine(bmm2ResUb, mm2ResGm[srcGmOffset], startRow, dealRowCount, columnCount, actualColumnCount);

    uint32_t vec2ComputeSize = dealRowCount * columnCount;
    uint32_t baseOffset = startRow * BLOCK_ELEMENT_NUM;
    LocalTensor<T> aRowMax = aMaxBmm2Ub[info.loop % (PRE_LOAD_NUM_MLA)][baseOffset];
    uint32_t dtypeMask = REPEAT_ELEMENT_NUM;
    int32_t mulLoop = actualColumnCount / dtypeMask;
    int32_t mulRemain = actualColumnCount % dtypeMask;
    BinaryRepeatParams repeatParams;
    if (antiqOffsetExistFlag) {
        LocalTensor<T> aRowSum = softmaxScaleResRowSumUb[info.loop % (PRE_LOAD_NUM_MLA)][baseOffset];

        pipe_barrier(PIPE_V);
        repeatParams.src0RepStride = 1;
        repeatParams.src0BlkStride = 0;
        repeatParams.src1RepStride = 1;
        repeatParams.src1BlkStride = 0;
        repeatParams.dstRepStride = columnCount / BLOCK_ELEMENT_NUM;
        repeatParams.dstBlkStride = 1;
        for (int j = 0; j < mulLoop; j++) {
            FusedMulAdd(bmm2ResUb[j * dtypeMask], aRowMax, aRowSum, dtypeMask, dealRowCount, repeatParams);
        }
        if (mulRemain > 0) {
            FusedMulAdd(bmm2ResUb[mulLoop * dtypeMask], aRowMax, aRowSum, mulRemain, dealRowCount, repeatParams);
        }
    } else {
        pipe_barrier(PIPE_V);
        // repeatParams.src0RepStride = 1;
        // repeatParams.src0BlkStride = 0;
        // repeatParams.src1RepStride = columnCount / BLOCK_ELEMENT_NUM;
        // repeatParams.src1BlkStride = 1;
        // repeatParams.dstRepStride = columnCount / BLOCK_ELEMENT_NUM;
        // repeatParams.dstBlkStride = 1;
        // for (int i = 0; i < mulLoop; i++) {
        //     Mul(bmm2ResUb[i * dtypeMask], aRowMax, bmm2ResUb[i * dtypeMask], dtypeMask, dealRowCount, repeatParams);
        // }
        // if (mulRemain > 0) {
        //     Mul(bmm2ResUb[mulLoop * dtypeMask], aRowMax, bmm2ResUb[mulLoop * dtypeMask], mulRemain, dealRowCount,
        //         repeatParams);
        // }
        RowMuls(bmm2ResUb, bmm2ResUb, aRowMax, dealRowCount, columnCount, actualColumnCount);
    }

    size_t batchBase = 0;
    if constexpr (SHARED_PREFIX) {
        if (calcSysPrefixFlag) {
            batchBase = bIdx * gSize * columnCount;
        }
    }

    // 除第一个循环外，均需要更新中间计算结果
    if (info.s2Idx > 0) {
        event_t eventIdMte2WaitMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(eventIdMte2WaitMte3);
        WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte2WaitMte3);
        LocalTensor<T> bmm2ResPreUb = inputQue2.AllocTensor<T>();
        uint64_t vec2ResGmOffset = ((info.loop - 1) % PRE_LOAD_NUM_MLA) * bmm2ResUbSize + (gSizeStart + startRow) * columnCount;
        DataCopy(bmm2ResPreUb, vec2ResGm[vec2ResGmOffset + batchBase], vec2ComputeSize);
        inputQue2.EnQue(bmm2ResPreUb);

        inputQue2.DeQue<T>();
        pipe_barrier(PIPE_V);
        uint32_t idx = info.loop % (PRE_LOAD_NUM_MLA);
        RowMuls(bmm2ResPreUb, bmm2ResPreUb, softmaxExpUb[idx * BUFFER_SIZE_BYTE_2K / sizeof(T) + baseOffset], dealRowCount, columnCount, actualColumnCount);
        pipe_barrier(PIPE_V);
        Add(bmm2ResUb, bmm2ResUb, bmm2ResPreUb, vec2ComputeSize);
        inputQue2.FreeTensor(bmm2ResPreUb);
    }

    // 最后一次输出计算结果，否则将中间结果暂存至workspace
    if (info.s2Idx + 1 == info.curSInnerLoopTimes) {
        pipe_barrier(PIPE_V);
        uint32_t idx = info.loop % (PRE_LOAD_NUM_MLA);
        RowDivs(bmm2ResUb, bmm2ResUb, softmaxSumUb[idx * BUFFER_SIZE_BYTE_2K / sizeof(T) + baseOffset], dealRowCount, columnCount, actualColumnCount);

        pipe_barrier(PIPE_V);
        Bmm2CastAndCopyOut(info, bmm2ResUb, startRow, dealRowCount, columnCount, actualColumnCount);
    } else {
        pipe_barrier(PIPE_V);
        LocalTensor<T> tmpBmm2Res = outputQue1.AllocTensor<T>();
        DataCopy(tmpBmm2Res, bmm2ResUb, dealRowCount * columnCount);
        outputQue1.EnQue(tmpBmm2Res);
        outputQue1.DeQue<T>();
        uint64_t vec2ResGmOffset = (info.loop % PRE_LOAD_NUM_MLA) * bmm2ResUbSize + (gSizeStart + startRow) * columnCount;
        DataCopy(vec2ResGm[vec2ResGmOffset + batchBase], tmpBmm2Res, vec2ComputeSize);
        outputQue1.FreeTensor(tmpBmm2Res);
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::ProcessVec2Inner(const ExtraInfoMla &info)
{
    uint32_t gSplitSize = BASE_BLOCK_MAX_ELEMENT_NUM / (headDimAlign * info.s1Size);
    if (gSplitSize > gSizeVector) {
        gSplitSize = gSizeVector;
    }
    uint32_t loopCount = (gSizeVector + gSplitSize - 1) / gSplitSize;
    uint32_t tailSplitSize = gSizeVector - (loopCount - 1) * gSplitSize;

    for (uint32_t i = 0, dealSize = gSplitSize * info.s1Size; i < loopCount; i++) {
        if (i == (loopCount - 1)) {
            dealSize = tailSplitSize * info.s1Size;
        }
        if constexpr (ANTIQUANT) {
            if constexpr (ANTIQUANT_PER_CHANNEL) {
                DealAntiqBmm2ResBaseBlock(info, i * gSplitSize, dealSize, headDimAlign, headDim);
            } else if constexpr (ANTIQUANT_PER_TOKEN) {
                DealAntiqBmm2ResBaseBlockPerToken(info, i * gSplitSize, dealSize, headDimAlign, headDim);
            }
        } else {
            DealBmm2ResBaseBlock(info, i * gSplitSize * info.s1Size, dealSize, headDimAlign, headDim);
        }
    }
}

// template <typename IFAT>
// __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::PreProcessVec2(uint32_t sInnerLoopIdx)
// {
//     if constexpr (ANTIQUANT && ANTIQUANT_PER_TOKEN) {
//         SysPrefixLoadMsdMax2(bIdx);
//         if (antiqOffsetExistFlag) {
//             SysPrefixLoadMsdSum2(bIdx);
//         }
//     }
//     SysPrefixLoadSoftmaxExp(bIdx);
//     SysPrefixLoadSoftmaxSum(bIdx);
//     SysPrefixLoadSoftmaxMax(bIdx);
// }

// template <typename IFAT>
// __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::ProcessVec2(const uint32_t sInnerLoopIdx)
// {
//     if constexpr (SHARED_PREFIX) {
//         if (calcSysPrefixFlag) {
//             uint32_t bIdxOld = bIdx;
//             for (bIdx = 0; bIdx < batchSizeQ; bIdx++) {
//                 PreProcessVec2(sInnerLoopIdx);
//                 UpdateOffsetsVec(sInnerLoopIdx);
//                 ProcessVec2Inner(sInnerLoopIdx);
//             }
//             bIdx = bIdxOld;
//             return;
//         }
//     }
//     ProcessVec2Inner(sInnerLoopIdx);
// }

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SetMMOrgShape()
{
    // if (SHARED_PREFIX) {
    //     if (calcSysPrefixFlag) {
    //         SysPrefixSetMMOrgShape();
    //         return;
    //     }
    // }
    // SetMMOrgShapeCommon();
}

// template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SetMM1OrgShape(ExtraInfoMla &info)
// {
//     /**
//      * 为了减少rpc通信开销，尽量减少SetOrgShape的调用次数。
//      * 由于，setOrgShape接口中只有actualSingleProcessSInnerSizeAlign是可变的，
//      * 因此，bn loop共用同一个SetOrgShape，只有当actualSingleProcessSInnerSizeAlign发生变化时，再重新设置。
//      */
//     // if (curSingleProcessSInnerSizeAlign != info.actualSingleProcessSInnerSizeAlign) {
//         // mm1 setOrgShape
//         uint32_t orgKa;
//         if constexpr (ANTIQUANT) {
//             orgKa = headDimAlign;
//         } else {
//             orgKa = headDim;
//         }
//         if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND || PAGE_ATTENTION) {
//             mm.SetOrgShape(msdIterNum * gSize, tilingData->baseParams.seqSize, orgKa, kvHeadNum * headDim,
//                            info.actualSingleProcessSInnerSizeAlign);
//             // bmm2.SetOrgShape(msdIterNum * gSize, kvHeadNum * headDim, info.actualSingleProcessSInnerSizeAlign,
//             //                  tilingData->baseParams.seqSize, headDimAlign);
//         } else {
//             mm.SetOrgShape(msdIterNum * gSize, tilingData->baseParams.seqSize, orgKa, headDim,
//                            info.actualSingleProcessSInnerSizeAlign);
//             // bmm2.SetOrgShape(msdIterNum * gSize, headDim, info.actualSingleProcessSInnerSizeAlign,
//             //                  tilingData->baseParams.seqSize, headDimAlign);
//         }
//         // 更新curSingleProcessSInnerSizeAlign，为了下一次判断是否进行setOrgShape使用
//         // curSingleProcessSInnerSizeAlign = info.actualSingleProcessSInnerSizeAlign;
//     // }
// }

// template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SetMM2OrgShape(ExtraInfoMla &info)
// {
//     /**
//      * 为了减少rpc通信开销，尽量减少SetOrgShape的调用次数。
//      * 由于，setOrgShape接口中只有actualSingleProcessSInnerSizeAlign是可变的，
//      * 因此，bn loop共用同一个SetOrgShape，只有当actualSingleProcessSInnerSizeAlign发生变化时，再重新设置。
//      */
//     // if (curSingleProcessSInnerSizeAlign != info.actualSingleProcessSInnerSizeAlign) {
//         // mm1 setOrgShape
//         uint32_t orgKa;
//         if constexpr (ANTIQUANT) {
//             orgKa = headDimAlign;
//         } else {
//             orgKa = headDim;
//         }
//         if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND || PAGE_ATTENTION) {
//             // mm.SetOrgShape(msdIterNum * gSize, tilingData->baseParams.seqSize, orgKa, kvHeadNum * headDim,
//             //                info.actualSingleProcessSInnerSizeAlign);
//             bmm2.SetOrgShape(msdIterNum * gSize, kvHeadNum * headDim, info.actualSingleProcessSInnerSizeAlign,
//                              tilingData->baseParams.seqSize, headDimAlign);
//         } else {
//             // mm.SetOrgShape(msdIterNum * gSize, tilingData->baseParams.seqSize, orgKa, headDim,
//             //                info.actualSingleProcessSInnerSizeAlign);
//             bmm2.SetOrgShape(msdIterNum * gSize, headDim, info.actualSingleProcessSInnerSizeAlign,
//                              tilingData->baseParams.seqSize, headDimAlign);
//         }
//         // 更新curSingleProcessSInnerSizeAlign，为了下一次判断是否进行setOrgShape使用
//         // curSingleProcessSInnerSizeAlign = info.actualSingleProcessSInnerSizeAlign;
//     // }
// }

// template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixSetMMOrgShape()
// {
//     /**
//      * 为了减少rpc通信开销，尽量减少SetOrgShape的调用次数。
//      * 由于，setOrgShape接口中只有actualSingleProcessSInnerSizeAlign是可变的，
//      * 因此，bn loop共用同一个SetOrgShape，只有当actualSingleProcessSInnerSizeAlign发生变化时，再重新设置。
//      */
//     if (curSingleProcessSInnerSizeAlign != actualSingleProcessSInnerSizeAlign) {
//         // mm1 setOrgShape
//         uint32_t orgKa = headDimAlign;
//         uint32_t M = msdIterNum * gSize * batchSizeQ;
//         if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
//             mm1Sp.SetOrgShape(M, tilingData->baseParams.seqSize, orgKa, kvHeadNum * headDim,
//                               actualSingleProcessSInnerSizeAlign);
//             mm2Sp.SetOrgShape(M, kvHeadNum * headDim, actualSingleProcessSInnerSizeAlign,
//                               tilingData->baseParams.seqSize, headDimAlign);
//         } else {
//             mm1Sp.SetOrgShape(M, tilingData->baseParams.seqSize, orgKa, headDim, actualSingleProcessSInnerSizeAlign);
//             mm2Sp.SetOrgShape(M, headDim, actualSingleProcessSInnerSizeAlign, tilingData->baseParams.seqSize,
//                               headDimAlign);
//         }
//         // 更新curSingleProcessSInnerSizeAlign，为了下一次判断是否进行setOrgShape使用
//         curSingleProcessSInnerSizeAlign = actualSingleProcessSInnerSizeAlign;
//     }
// }

// template <typename IFAT>
// __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SInnerLoopFunc(const uint32_t bn2Idx,
//                                                                                     const uint32_t sInnerLoopIdx)
// {
//     // setOrgShape
//     SetMMOrgShape();
//
//     // mm1
//     Bmm1Compute(bn2Idx, sInnerLoopIdx);
//
//     // v1
//     ProcessVec1(sInnerLoopIdx);
//
//     // mm2
//     Bmm2Compute(bn2Idx, sInnerLoopIdx);
//
//     // v2
//     ProcessVec2(sInnerLoopIdx);
// }
///////////////////////////////////////////////zzzzzzzzzzzzzzzzzzz


template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::QueryPreProcessL(const ExtraInfoMla &info)
{
    if (gSizeVector == 0) {
        return;
    }
    QueryPreProcessInner(info);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CalcParams(uint32_t loop, ExtraInfoMla &info, TaskContext &task) {
    // uint32_t kvIdx = loop / PRE_LOAD_NUM_MLA * PRE_LOAD_NUM_MLA + loop;

    info.loop = loop;
    info.bIdx = task.bidx;
    info.n2Idx = task.nidx;
    info.s2Idx = task.s2idx;
    info.curSInnerLoopTimes = task.s2loops;
    info.s1Size = task.s1Size;
    info.s2Size = task.s2Size;
    info.gIdx = task.gidx;
    info.gSize = (task.gidx == gOuter - 1) ? gSizeTail : gSizeSub;

    if ASCEND_IS_AIV {
        info.gSizeV = (info.gSize + 1) / 2;
        info.gSizeVStart = 0;
        if (tmpBlockIdx % 2 == 1) {
            info.gSizeVStart = info.gSizeV;
            info.gSizeV = info.gSize - info.gSizeV;
        }
    }

    if (batchContinuous) {
       info.isChangeBatch = false;
    } else {
       if (loop == 0) {
           info.isChangeBatch = true;
       } else {
           info.isChangeBatch = (task.nidx == 0 && task.s2idx == 0);
       }
    }

    info.isFirstSInnerLoop = (info.s2Idx == 0);
    if (info.isFirstSInnerLoop) {
        bn2IdxInCurCore++;
    }
    info.bn2IdxInCurCore = bn2IdxInCurCore - 1;
    if (info.isFirstSInnerLoop) {
        if constexpr (LAYOUT_T == LAYOUT::BNSD) {
            // tensorACoreOffset = bIdx * qHeadNum * headDim + n2Idx * gSize * headDim;
            // B,N2,S2,D
            // tensorBCoreOffset =
            //    bIdx * kvHeadNum * kvSeqSize * headDim + n2Idx * kvSeqSize * headDim + kvPaddingBeginOffset * headDim;
            // B,N2,G,1,D
            tensorACoreOffset = info.bIdx * qHeadNum * qSeqSize * headDim + info.n2Idx * gSize * qSeqSize * headDim +
                                info.gIdx * gSizeSub * qSeqSize * headDim;
            tensorARopeCoreOffset = info.bIdx * qHeadNum * qSeqSize * headDimRope +
                                    info.n2Idx * gSize * qSeqSize * headDimRope + info.gIdx * gSizeSub * qSeqSize * headDimRope;
            // B,N2,S2,D
            tensorBCoreOffset = info.bIdx * kvHeadNum * kvSeqSize * headDim + info.n2Idx * kvSeqSize * headDim;
            tensorBRopeCoreOffset = info.bIdx * kvHeadNum * kvSeqSize * headDimRope + info.n2Idx * kvSeqSize * headDimRope;
            if (!batchContinuous) {
                uint64_t seqSize = SeqLenFromTensorList(info.bIdx);
                tensorBCoreOffset = info.n2Idx * seqSize * headDim;
                tensorBRopeCoreOffset = info.n2Idx * seqSize * headDimRope;
            }
            tensorBCoreOffset += kvPaddingBeginOffset * headDim;
            tensorBRopeCoreOffset += kvPaddingBeginOffset * headDimRope;

            if (flashDecodeFlag) {
                tensorBCoreOffset += s2IdxFD * sInnerLoopSize * headDim;
                tensorBRopeCoreOffset += s2IdxFD * sInnerLoopSize * headDimRope;
            }
        } else {
            // B,1,N2,G,D
            tensorACoreOffset = info.bIdx * qSeqSize * qHeadNum * headDim + info.n2Idx * gSize * headDim + info.gIdx * gSizeSub * headDim;
            tensorARopeCoreOffset = info.bIdx * qSeqSize * qHeadNum * headDimRope + info.n2Idx * gSize * headDimRope + info.gIdx * gSizeSub * headDimRope;

            // B,S2,N2,D
            tensorBCoreOffset = info.bIdx * kvSeqSize * kvHeadNum * headDim + info.n2Idx * headDim;
            tensorBRopeCoreOffset = info.bIdx * kvSeqSize * kvHeadNum * headDimRope + info.n2Idx * headDimRope;

            if (!batchContinuous) {
                tensorBCoreOffset = info.n2Idx * headDim;
                tensorBRopeCoreOffset = info.n2Idx * headDimRope;
            }
            tensorBCoreOffset += kvPaddingBeginOffset * kvHeadNum * headDim;
            tensorBRopeCoreOffset += kvPaddingBeginOffset * kvHeadNum * headDimRope;
            if (flashDecodeFlag) {
                tensorBCoreOffset += s2IdxFD * sInnerLoopSize * kvHeadNum * headDim;
                tensorBRopeCoreOffset += s2IdxFD * sInnerLoopSize * kvHeadNum * headDimRope;
            }
        }
    }
    info.tensorAOffset = tensorACoreOffset;
    info.tensorARopeOffset = tensorARopeCoreOffset;
    if constexpr (LAYOUT_T == LAYOUT::BNSD) {
        info.tensorBOffset = tensorBCoreOffset + info.s2Idx * singleProcessSInnerSize * headDim;
        info.tensorBRopeOffset = tensorBRopeCoreOffset + info.s2Idx * singleProcessSInnerSize * headDimRope;
    } else {
        info.tensorBOffset = tensorBCoreOffset + info.s2Idx * singleProcessSInnerSize * kvHeadNum * headDim;
        info.tensorBRopeOffset = tensorBRopeCoreOffset + info.s2Idx * singleProcessSInnerSize * kvHeadNum * headDimRope;
    }
    info.attenOutOffset = tensorACoreOffset;
    info.actualSingleProcessSInnerSize = singleProcessSInnerSize;
    if (info.s2Idx == info.curSInnerLoopTimes - 1) {
        info.actualSingleProcessSInnerSize = task.s2SizeTail;
    }
    if constexpr (KVINT4) {
        info.actualSingleProcessSInnerSizeAlign = Align((uint32_t)info.actualSingleProcessSInnerSize, (uint32_t)64L);
    } else {
        info.actualSingleProcessSInnerSizeAlign = Align((uint32_t)info.actualSingleProcessSInnerSize, (uint32_t)BYTE_BLOCK);
    }

    info.needSetOrgShape = (curSingleProcessSInnerSizeAlign != info.actualSingleProcessSInnerSizeAlign);
    if (info.needSetOrgShape) {
        curSingleProcessSInnerSizeAlign = info.actualSingleProcessSInnerSizeAlign;
    }

    if (antiquantPerTensorFlag == 1) {
        info.antiqKeyParamOffset = 0;
    } else if (antiquantPerHeadFlag) {
        info.antiqKeyParamOffset = info.n2Idx;
    } else {
        info.antiqKeyParamOffset = info.n2Idx * headDim;
    }

    if (antiquantPerTensorFlag == 1) {
        info.antiqValueParamOffset = 0;
    } else if (antiquantPerHeadFlag) {
        info.antiqValueParamOffset = info.n2Idx;
    } else {
        info.antiqValueParamOffset = info.n2Idx * headDim;
    }
    // info.antiqKeyParamOffset = info.n2Idx * headDim;
    // // info.antiqValueParamOffset = kvHeadNum * headDim + info.n2Idx * headDim;
    // info.antiqValueParamOffset = info.n2Idx * headDim;
    //     antiqKeyParamCoreOffsetPerToken = bIdx * antiqSeqSize + kvPaddingBeginOffset;
    // if (antiquantPerHeadFlag) {
    //     antiqKeyParamCoreOffsetPerToken = bIdx * antiqSeqSize * kvHeadNum + kvPaddingBeginOffset +
    //                                       n2Idx * antiqSeqSize;
    // }
    uint64_t sInnerOffsetDataSize = info.s2Idx * singleProcessSInnerSize;
    if (flashDecodeFlag) {
        sInnerOffsetDataSize += s2IdxFD * sInnerLoopSize;
    }

    info.antiqKeyParamOffsetPerToken = info.bIdx * antiqSeqSize + sInnerOffsetDataSize + kvPaddingBeginOffset;// info.n2Idx * headDim;
    // info.antiqValueParamOffset = kvHeadNum * headDim + info.n2Idx * headDim;
    info.antiqValueParamOffsetPerToken = info.bIdx * antiqSeqSize + sInnerOffsetDataSize + kvPaddingBeginOffset;
    if (antiquantPerHeadFlag) {
        info.antiqKeyParamOffsetPerToken = info.bIdx * antiqSeqSize * kvHeadNum + info.n2Idx * antiqSeqSize + sInnerOffsetDataSize + kvPaddingBeginOffset;// info.n2Idx * headDim;
        info.antiqValueParamOffsetPerToken = info.bIdx * antiqSeqSize * kvHeadNum + info.n2Idx * antiqSeqSize + sInnerOffsetDataSize + kvPaddingBeginOffset;
        // antiqKeyParamCoreOffsetPerToken = bIdx * antiqSeqSize * kvHeadNum + kvPaddingBeginOffset +
        //                                   n2Idx * antiqSeqSize;
    }
    // info.keyAntiquantResScmIdx = kvIdx % (PRE_LOAD_NUM_MLA);
    // info.valueAntiquantResScmIdx = (kvIdx + PRE_LOAD_NUM_MLA) % (PRE_LOAD_NUM_MLA);
    // if (antiquantPerTensorFlag == 1) {
    //     antiqParamOffset = 0;
    // } else {
    //     antiqParamOffset = n2Idx * headDim;
    // }
    // out quant
    info.perChannelQuantOffset = info.n2Idx * headDim * gSize;
//   uint32_t singleHeadLoopTimes = (kvSeqSize + singleProcessSInnerSize - 1) / singleProcessSInnerSize;
//   uint32_t bn2Idx = beforeBlockSplitBn2Nums + loop / singleHeadLoopTimes;
//   uint32_t kvIdx = loop / PRE_LOAD_NUM_MLA * PRE_LOAD_NUM_MLA + loop;

    // attenMaskCoreOffset = info.bIdx * attenMaskSize + kvPaddingBeginOffset;
    attenMaskCoreOffset = info.bIdx * attenMaskSize + kvPaddingBeginOffset;
    // if (flashDecodeFlag) {
    //     attenMaskCoreOffset += s2Idx * sInnerLoopSize;
    // }
    info.attenMaskOffset = attenMaskCoreOffset + sInnerOffsetDataSize;

    info.s2BatchOffset = s2BatchBaseOffset + sInnerOffsetDataSize;
    if (pseShiftFlag) {
        info.pseShiftCoreOffset = info.n2Idx * gSize * pseShiftS + sInnerOffsetDataSize + kvPaddingBeginOffset;
        if (pseShiftB != 1) {
            info.pseShiftCoreOffset += info.bIdx * qHeadNum * pseShiftS;
        }
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::ProcessVec2L(const ExtraInfoMla &info) {
    gSizeVector = info.gSizeV;
    gSizeStart = info.gSizeVStart;
    
    if (gSizeVector == 0) {
        return;
    }

    if (!FLASH_DECODE && info.curSInnerLoopTimes == 1) {
        return;
    }

    ProcessVec2Inner(info);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::ProcessVec1L(const ExtraInfoMla &info)
{
    gSizeVector = info.gSizeV;
    gSizeStart = info.gSizeVStart;
    
    if (gSizeVector == 0) {
        return;
    }
    ProcessVec1Inner(info);
}

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::CopyGmToL1(LocalTensor<KV_T>& l1Tensor, GlobalTensor<KV_T> &gmSrcTensor,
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
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyInMm1AToL1(LocalTensor<KV_T> &l1Tensor,
                                                                                const ExtraInfoMla &info)
{
    auto srcGm = queryGm[info.tensorAOffset];
    if (qSeqSize == 1 || LAYOUT_T == LAYOUT::BNSD) {
        CopyGmToL1(l1Tensor, srcGm, info.gSize * info.s1Size, headDim, headDim);
        return;
    }
    
    Nd2NzParams nd2nzPara;
    nd2nzPara.ndNum = info.s1Size;
    nd2nzPara.nValue = info.gSize;
    nd2nzPara.dValue = headDim;
    nd2nzPara.srcDValue = headDim;
    nd2nzPara.dstNzC0Stride = Align((info.s1Size * info.gSize), 16U);
    nd2nzPara.dstNzNStride = 1;
    nd2nzPara.srcNdMatrixStride = gSize * headDim;
    nd2nzPara.dstNzMatrixStride = info.gSize * 32 / sizeof(Q_T);
    DataCopy(l1Tensor, srcGm, nd2nzPara);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyInMm1ARopeToL1(LocalTensor<KV_T> &l1Tensor,
                                                                                    const ExtraInfoMla &info)
{
    auto srcGm = qRopeGm[info.tensorARopeOffset];
    if (qSeqSize == 1 || LAYOUT_T == LAYOUT::BNSD) {
        CopyGmToL1(l1Tensor, srcGm, info.gSize * info.s1Size, headDimRope, headDimRope);
        return;
    }
    
    Nd2NzParams nd2nzPara;
    nd2nzPara.ndNum = info.s1Size;
    nd2nzPara.nValue = info.gSize;
    nd2nzPara.dValue = headDimRope;
    nd2nzPara.srcDValue = headDimRope;
    nd2nzPara.dstNzC0Stride = Align((info.s1Size * info.gSize), 16U);
    nd2nzPara.dstNzNStride = 1;
    nd2nzPara.srcNdMatrixStride = gSize * headDimRope;
    nd2nzPara.dstNzMatrixStride = info.gSize * 32 / sizeof(Q_T);
    DataCopy(l1Tensor, srcGm, nd2nzPara);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyInMm1BToL1(LocalTensor<KV_T>& bL1Tensor,
                                                                                const ExtraInfoMla &info, uint32_t subNid, uint32_t subNSize)
{
    uint64_t dStride = headDim;
    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
        dStride = headDim * kvHeadNum;
    }
    auto srcGm = keyGm[info.tensorBOffset + subNid * 64 * dStride];
    CopyGmToL1(bL1Tensor, srcGm, subNSize, headDim, dStride);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyInMm1BRopeToL1(LocalTensor<KV_T>& bL1Tensor,
                                                                                    const ExtraInfoMla &info, uint32_t subNid, uint32_t subNSize)
{
    uint64_t dStride = headDimRope;
    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
        dStride = headDimRope * kvHeadNum;
    }
    auto srcGm = kRopeGm[info.tensorBRopeOffset + 64 * subNid * dStride];
    CopyGmToL1(bL1Tensor, srcGm, subNSize, headDimRope, dStride);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyInMm1BToL1ForPA(
    LocalTensor<KV_T>& bL1Tensor, const uint64_t keyGmBaseOffset, uint32_t copyTotalRowCntAlign,
    uint32_t copyStartRowCnt, uint32_t nActCopyRowCount)
{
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

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyInMm1BRopeToL1ForPA(
    LocalTensor<KV_T>& bL1Tensor, const uint64_t kRopeGmBaseOffset, uint32_t copyTotalRowCntAlign,
    uint32_t copyStartRowCnt, uint32_t nActCopyRowCount)
{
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

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::LoadDataMm1A(LocalTensor<KV_T>& aL0Tensor,
                                                                              LocalTensor<KV_T>& aL1Tensor,
                                                                              uint32_t idx, uint32_t mSize, uint32_t kSize)
{
    uint32_t kSplitSize = 256;           // 按 256
    uint32_t mLoops = mSize / 16;
    LocalTensor<KV_T> srcTensor = aL1Tensor[mSize * kSplitSize * idx];

    for (uint32_t i = 0; i < mLoops; i++) {
        LoadData2DParams loadData2DParams;
        loadData2DParams.startIndex = 0;

        if constexpr (KVINT4) {
            loadData2DParams.repeatTimes = kSize / 64;
        } else {
            loadData2DParams.repeatTimes = kSize / (32 / sizeof(KV_T));
        }
        loadData2DParams.srcStride = mSize / 16;
        loadData2DParams.dstGap = 0;
        loadData2DParams.ifTranspose = false;

        LocalTensor<KV_T> tmpSrcTensor;
        if constexpr (KVINT4) {
            tmpSrcTensor = srcTensor[i * 16 * 64];
        } else {
            tmpSrcTensor = srcTensor[i * 16 * (32 / sizeof(KV_T))];
        }
        LoadData(aL0Tensor[i * 16 * kSize], tmpSrcTensor, loadData2DParams);
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::LoadDataMm1B(LocalTensor<KV_T> &l0Tensor,
                                                                              LocalTensor<KV_T> &l1Tensor, uint32_t idx,
                                                                              uint32_t kSize, uint32_t nSize)
{
    // N 方向全载
    uint32_t kSplitSize = 256; // 按 256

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
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyInMm2AToL1(LocalTensor<KV_T> &aL1Tensor,
                                                                                const ExtraInfoMla &info)
{
    // 全量拷贝
    auto srcGm = vec1ResGm[(info.loop % PRE_LOAD_NUM_MLA) * mmResUbSize];
    CopyGmToL1(aL1Tensor, srcGm, info.gSize * info.s1Size, info.actualSingleProcessSInnerSize,
               info.actualSingleProcessSInnerSizeAlign);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyInMm2BToL1(LocalTensor<KV_T> &bL1Tensor, const ExtraInfoMla &info,
    uint32_t subKid, uint32_t subNid, uint32_t subKSize, uint32_t subNSize)
{
    uint64_t dStride = headDim;
    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
        dStride = headDim * kvHeadNum;
    }
    // 拷贝 128 * 256
    auto srcGm = keyGm[info.tensorBOffset + subKid * 128 * dStride + subNid * 256];
    CopyGmToL1(bL1Tensor, srcGm, subKSize, subNSize, dStride);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyInMm2BToL1ForPA(LocalTensor<KV_T>& bL1Tensor,
    const uint64_t valueGmBaseOffset, uint32_t copyTotalRowCntAlign, uint32_t copyStartRowCnt, uint32_t nActCopyRowCount,
    uint32_t copyStartColumnCount, uint32_t copyColumnCount)
{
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


template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::LoadDataMm2A(LocalTensor<KV_T> &aL0Tensor,
                                                                              LocalTensor<KV_T> &aL1Tensor, uint32_t mSize, uint32_t subKidx, uint32_t subKSize)
{
    // 加载 64 * 128
    uint32_t mLoops = mSize / 16;

    uint32_t kSplitSize = 128;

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
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::LoadDataMm2B(LocalTensor<KV_T> &bL0Tensor,
                                                                              LocalTensor<KV_T> &bL1Tensor,
                                                                              uint32_t idx, uint32_t nSize, uint32_t kSize)
{
    // L1 128 * 256; L0 64 * 128
    uint32_t nSplitSize = 128;
    uint32_t kloops = kSize / 16;

    LocalTensor<KV_T> srcTensor = bL1Tensor[kSize * nSplitSize * idx];
    for (uint32_t i = 0; i < kloops; i++) {
        LoadData2DParams loadData2DParams;
        loadData2DParams.startIndex = 0;
        if constexpr (KVINT4) {
            loadData2DParams.repeatTimes = nSize / 64;
        } else {
            loadData2DParams.repeatTimes = nSize / (32 / sizeof(KV_T));
        }

        loadData2DParams.srcStride = kSize / 16;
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


// mte2 <> mte1
#define Q_EVENT0  EVENT_ID2
#define Q_EVENT1  EVENT_ID3
#define KV_EVENT0 EVENT_ID4
#define KV_EVENT1 EVENT_ID5
#define P_EVENT0  EVENT_ID6
#define P_EVENT1  EVENT_ID7

// m <> mte1
#define L0A_EVENT0 EVENT_ID3
#define L0A_EVENT1 EVENT_ID4
#define L0B_EVENT0 EVENT_ID5
#define L0B_EVENT1 EVENT_ID6

// fix <> m
#define L0C_EVENT0 EVENT_ID3
#define L0C_EVENT1 EVENT_ID4

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::ComputeMm1(const ExtraInfoMla &info)
{
    uint32_t mSizeAct = info.gSize * info.s1Size;
    
    if (info.isChangeBatch) {
        InitKeyGm(info.bIdx);
    }

    uint32_t mSize = Align(mSizeAct, 16U);
    LocalTensor<Q_T> qTensor = qL1Tensor[(qL1BufIter % 2) * L1_Q_SIZE / sizeof(Q_T)];
    LocalTensor<Q_T> qRopeTensor = qTensor[mSize * BlockAlign<Q_T>(headDim)];

    if (info.s2Idx == 0) { // first loop
        WaitFlag<HardEvent::MTE1_MTE2>(Q_EVENT0 + qL1BufIter % 2);
        CopyInMm1AToL1(qTensor, info);
        CopyInMm1ARopeToL1(qRopeTensor, info);
        SetFlag<HardEvent::MTE2_MTE1>(Q_EVENT0 + qL1BufIter % 2);
        WaitFlag<HardEvent::MTE2_MTE1>(Q_EVENT0 + qL1BufIter % 2);
    }

    const uint32_t nSplitSize = 64; // n方向切分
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
                if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
                    keyOffset += (uint64_t)(info.n2Idx * headDim) + reaminRowCnt * headDim * kvHeadNum;
                    kRopeOffset += (uint64_t)(info.n2Idx * headDimRope) + reaminRowCnt * headDimRope * kvHeadNum;
                } else {
                    keyOffset += (uint64_t)(info.n2Idx * headDim * kvCacheBlockSize) + reaminRowCnt * headDim;
                    kRopeOffset += (uint64_t)(info.n2Idx * headDimRope * kvCacheBlockSize) + reaminRowCnt * headDimRope;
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
        SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + (kvL1BufIter % 2));
        WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + (kvL1BufIter % 2));

        uint32_t kSplitSize = 256;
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

            LoadDataMm1A(aL0Tensor, qTensor, k, mSize, subKSize);

            SetFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);
            WaitFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);

            WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
            LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[(bL0BufIter % 2) * (L0B_PP_SIZE / sizeof(KV_T))];

            LoadDataMm1B(bL0Tensor, kTensor, k, subKSize, subNSize);

            SetFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);
            WaitFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);

            MmadParams mmadParams;
            mmadParams.m = mSizeAct;
            mmadParams.n = subNSize;
            mmadParams.k = subKSize;
            mmadParams.cmatrixInitVal = (k == 0);
            mmadParams.cmatrixSource = false;

            Mmad(cL0Tensor, aL0Tensor, bL0Tensor, mmadParams);
            PipeBarrier<PIPE_M>();

            SetFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
            aL0BufIter++;

            SetFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
            bL0BufIter++;
        }

        SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + (kvL1BufIter % 2));
        kvL1BufIter++;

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
        SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT0 + qL1BufIter % 2);
        qL1BufIter++;
    }
}

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::ComputeMm2(const ExtraInfoMla &info)
{
    uint32_t mSizeAct = info.gSize * info.s1Size;
    if (info.isChangeBatch) {
        InitValueGm(info.bIdx);
    }

    uint32_t mSize = Align(mSizeAct, 16U);
    uint32_t nSize = BlockAlign<KV_T>(headDim);

    WaitFlag<HardEvent::MTE1_MTE2>(P_EVENT0 + (pL1BufIter % 2));
    LocalTensor<KV_T> pTensor = pL1Tensor[(pL1BufIter % 2) * (L1_P_SIZE / sizeof(KV_T))];

    CopyInMm2AToL1(pTensor, info);

    SetFlag<HardEvent::MTE2_MTE1>(P_EVENT0 + (pL1BufIter % 2));
    WaitFlag<HardEvent::MTE2_MTE1>(P_EVENT0 + (pL1BufIter % 2));

    uint32_t nSplitSize = 256;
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

            WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + (kvL1BufIter % 2));
            LocalTensor vTensor = kvL1Tensor[(kvL1BufIter % 2) * (L1_KV_SIZE / sizeof(KV_T))];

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
                    if constexpr (LAYOUT_T == LAYOUT::BSH || LAYOUT_T == LAYOUT::BSND) {
                        valueOffset += (uint64_t)(info.n2Idx * headDim) + reaminRowCnt * headDim * kvHeadNum;
                    } else {
                        valueOffset += (uint64_t)(info.n2Idx * headDim * kvCacheBlockSize) + reaminRowCnt * headDim;
                    }
                    CopyInMm2BToL1ForPA(vTensor, valueOffset, subKSize, copyFinishRowCnt, copyRowCnt, n * nSplitSize, subNSize);

                    // 更新循环变量
                    copyFinishRowCnt += copyRowCnt;
                    curSeqIdx += copyRowCnt;
                }
            } else {
                CopyInMm2BToL1(vTensor, info, k, n, subKSizeAct, subNSize); // 128 * 256
            }

            SetFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + (kvL1BufIter % 2));
            WaitFlag<HardEvent::MTE2_MTE1>(KV_EVENT0 + (kvL1BufIter % 2));

            WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
            LocalTensor<KV_T> aL0Tensor = aL0TensorPingPong[(aL0BufIter % 2) * (L0C_PP_SIZE / sizeof(MM_OUT_T))];

            LoadDataMm2A(aL0Tensor, pTensor, mSize, k, subKSize); // 64 * 128

            SetFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);
            WaitFlag<HardEvent::MTE1_M>(L0A_EVENT0 + aL0BufIter % 2);

            for (uint32_t i = 0; i < 2; i++) { // 256 按照 128 切分两份，这里需要处理尾块
                WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
                LocalTensor<KV_T> bL0Tensor = bL0TensorPingPong[(bL0BufIter % 2) * (L0C_PP_SIZE / sizeof(MM_OUT_T))];

                LoadDataMm2B(bL0Tensor, vTensor, i, 128, subKSize);

                SetFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);
                WaitFlag<HardEvent::MTE1_M>(L0B_EVENT0 + bL0BufIter % 2);

                MmadParams mmadParams;
                mmadParams.m = mSize;  // TODO check this!!!!
                mmadParams.n = 128; // FIXME!!!
                mmadParams.k = subKSizeAct;
                mmadParams.cmatrixInitVal = (k == 0);
                mmadParams.cmatrixSource = false;

                LocalTensor<MM_OUT_T> destL0C = cL0Tensor[mSize * 128 * i]; // 64 * 128

                Mmad(destL0C, aL0Tensor, bL0Tensor, mmadParams);

                SetFlag<HardEvent::M_MTE1>(L0B_EVENT0 + bL0BufIter % 2);
                bL0BufIter++;
            }

            PipeBarrier<PIPE_M>();

            SetFlag<HardEvent::M_MTE1>(L0A_EVENT0 + aL0BufIter % 2);
            aL0BufIter++;

            SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0 + (kvL1BufIter % 2));
            kvL1BufIter++;
        }

        SetFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);
        WaitFlag<HardEvent::M_FIX>(L0C_EVENT0 + cL0BufIter % 2);

        FixpipeParamsV220 fixParams;
        fixParams.nSize = subNSize; // 实现切片大小
        fixParams.mSize = mSizeAct; // msdIterNum * gSize; // 有效数据不足16行，只需要输出部分行即可
        fixParams.srcStride = mSize; // ((fixParams.mSize + 15) / 16) * 16
        fixParams.dstStride = headDim; // headdimAlign mm2ResGm两行之间的间隔
        fixParams.ndNum = 1;

        if (!FLASH_DECODE && info.curSInnerLoopTimes == 1) {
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
            Fixpipe(mm2ResGm[(info.loop % (PRE_LOAD_NUM_MLA)) * bmm2ResUbSize + nSplitSize * n], cL0Tensor, fixParams);
        }

        SetFlag<HardEvent::FIX_M>(L0C_EVENT0 + cL0BufIter % 2);
        cL0BufIter++;
    }

    SetFlag<HardEvent::MTE1_MTE2>(P_EVENT0 + (pL1BufIter % 2));
    pL1BufIter++;
}

template <typename IFAT>
__aicore__ inline bool IncreFlashAttentionAttenPreloadMla<IFAT>::IsFinish(uint32_t loop) {
  return (loop >= bn2s2LoopTimes);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::Process()
{
    if (aiCoreIdx < usedCoreNum) {
        if ASCEND_IS_AIV {
            Duplicate(softmaxMaxDefaultUb, SOFTMAX_MIN_NUM, gSize * 32 / sizeof(T));
            Duplicate(softmaxSumDefaultUb, FLOAT_ZERO, gSize * 32 / sizeof(T));
        } else {

            SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT0);
            SetFlag<HardEvent::MTE1_MTE2>(Q_EVENT1);
            SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT0);
            SetFlag<HardEvent::MTE1_MTE2>(KV_EVENT1);
            SetFlag<HardEvent::MTE1_MTE2>(P_EVENT0);
            SetFlag<HardEvent::MTE1_MTE2>(P_EVENT1);

            SetFlag<HardEvent::M_MTE1>(L0A_EVENT0);
            SetFlag<HardEvent::M_MTE1>(L0A_EVENT1);
            SetFlag<HardEvent::M_MTE1>(L0B_EVENT0);
            SetFlag<HardEvent::M_MTE1>(L0B_EVENT1);

            SetFlag<HardEvent::FIX_M>(L0C_EVENT0);
            SetFlag<HardEvent::FIX_M>(L0C_EVENT1);
        }

        ExtraInfoMla extraInfo[PRE_LOAD_NUM_MLA];
        TaskContext taskContext[PRE_LOAD_NUM_MLA];

        uint32_t gloop = 0;
        uint32_t tasks = 0;

        if (!flashDecodeFlag) {
            for (uint32_t bn2gIdx = bn2LoopTimes; bn2gIdx > 0; bn2gIdx--) {
                GetBN2Gid(bn2gIdx - 1);
                GetActualSeqLen(bIdx);
                if (curActualSeqLen != 0) {
                    break;
                }
                bn2LoopTimes--;
            }
        }

        for (uint32_t bn2gIdx = 0; bn2gIdx < bn2LoopTimes; bn2gIdx++) {
            GetBN2Gid(bn2gIdx);
            GetActualSeqLen(bIdx);
            UpdateInnerLoopCond();
            if (curActSeqLenIsZero) { // TODO last one
                continue;
            }

            for (uint32_t sInnerLoopIdx = 0; sInnerLoopIdx < sInnerLoopTimes; sInnerLoopIdx++) {
                TaskContext &ctx = taskContext[tasks++];
                ctx.bidx = bIdx;
                ctx.nidx = n2Idx;
                ctx.s2idx = sInnerLoopIdx;
                ctx.s2loops = sInnerLoopTimes;
                ctx.gidx = gIdx;
                ctx.s2SizeTail = singleProcessSInnerSizeTail;
                ctx.s1Size = actS1Size;
                ctx.s2Size = curActualSeqLen;

                bool isLast = (bn2gIdx == bn2LoopTimes - 1) && (sInnerLoopIdx == sInnerLoopTimes - 1);
                if (tasks < PRE_LOAD_NUM_MLA && !isLast) {
                    continue;
                }

                for (uint32_t i = 0; i < tasks; i++) {
                    uint32_t loop = gloop + i;
                    if (loop >= PRE_LOAD_NUM_MLA) {
                        if ASCEND_IS_AIV {
                            CrossCoreWaitFlag(SYNC_C2_V2_FLAG);
                            ProcessVec2L(extraInfo[(loop - PRE_LOAD_NUM_MLA) % PRE_LOAD_NUM_MLA]);
                        }
                    }

                    CalcParams(loop, extraInfo[loop % PRE_LOAD_NUM_MLA], taskContext[loop % PRE_LOAD_NUM_MLA]);
                    if ASCEND_IS_AIV {
                        if constexpr (ANTIQUANT) {
                            QueryPreProcessL(extraInfo[loop % PRE_LOAD_NUM_MLA]);
                            CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(SYNC_V0_C1_FLAG);
                        }
                    }
                    if ASCEND_IS_AIC {
                        if constexpr (ANTIQUANT) {
                            CrossCoreWaitFlag(SYNC_V0_C1_FLAG);
                        }

                        ComputeMm1(extraInfo[loop % PRE_LOAD_NUM_MLA]);
                        CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_C1_V1_FLAG);
                    }
                }

                for (uint32_t i = 0; i < tasks; i++) {
                    uint32_t loop = gloop + i;
                    if ASCEND_IS_AIV {
                        CrossCoreWaitFlag(SYNC_C1_V1_FLAG);
                        ProcessVec1L(extraInfo[loop % PRE_LOAD_NUM_MLA]);
                        CrossCoreSetFlag<SYNC_MODE2, PIPE_MTE3>(SYNC_V1_C2_FLAG);
                    }
                    if ASCEND_IS_AIC {
                        CrossCoreWaitFlag(SYNC_V1_C2_FLAG);
                        ComputeMm2(extraInfo[loop % PRE_LOAD_NUM_MLA]);
                        CrossCoreSetFlag<SYNC_MODE2, PIPE_FIX>(SYNC_C2_V2_FLAG);
                    }
                }

                gloop += tasks;
                tasks = 0;
            }
        }

        for (uint32_t j = 0; j < PRE_LOAD_NUM_MLA; j++) {
            uint32_t loop = gloop + j;
            if (loop >= PRE_LOAD_NUM_MLA) {
                if ASCEND_IS_AIV {
                    CrossCoreWaitFlag(SYNC_C2_V2_FLAG);
                    ProcessVec2L(extraInfo[(loop - PRE_LOAD_NUM_MLA) % PRE_LOAD_NUM_MLA]);
                }
            }
        }

        if ASCEND_IS_AIC {

            WaitFlag<HardEvent::MTE1_MTE2>(Q_EVENT0);
            WaitFlag<HardEvent::MTE1_MTE2>(Q_EVENT1);
            WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT0);
            WaitFlag<HardEvent::MTE1_MTE2>(KV_EVENT1);
            WaitFlag<HardEvent::MTE1_MTE2>(P_EVENT0);
            WaitFlag<HardEvent::MTE1_MTE2>(P_EVENT1);

            WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0);
            WaitFlag<HardEvent::M_MTE1>(L0A_EVENT1);
            WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0);
            WaitFlag<HardEvent::M_MTE1>(L0B_EVENT1);

            WaitFlag<HardEvent::FIX_M>(L0C_EVENT0);
            WaitFlag<HardEvent::FIX_M>(L0C_EVENT1);
        }
    }

    if (flashDecodeFlag) {
        if constexpr (FLASH_DECODE) {
            SyncAll();
            if ASCEND_IS_AIV {
                // 多核同步
                // SyncAll();
                FlashDecodeCompute();
            }
        }
    }
}




template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::ProcessSysPrefixCombine()
{
    // 多核同步
    SyncAll();

    if (tmpBlockIdx >= usedCoreNumSp) {
        return;
    }

    bn2LoopTimes = blockSplitBn2RangeSp;
    beforeBlockSplitBn2Nums = tmpBlockIdx * blockSplitBn2RangeSp;
    // tail cores
    if (tmpBlockIdx >= formerCoreNumSp) {
        bn2LoopTimes = tailBlockSplitBn2RangeSp;
        beforeBlockSplitBn2Nums =
            formerCoreNumSp * blockSplitBn2RangeSp + (tmpBlockIdx - formerCoreNumSp) * tailBlockSplitBn2RangeSp;
    }

    for (uint32_t bn2Idx = 0; bn2Idx < bn2LoopTimes; bn2Idx++) {
        bIdx = (beforeBlockSplitBn2Nums + bn2Idx) / kvHeadNum;
        n2Idx = (beforeBlockSplitBn2Nums + bn2Idx) % kvHeadNum;
        SysPrefixAttenResCombine();
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyDataInByQueue1(LocalTensor<T> &dst,
                                                                                        const GlobalTensor<T> &src,
                                                                                        size_t size)
{
    dst = inputQue1.AllocTensor<T>();
    DataCopy(dst, src, size);
    inputQue1.EnQue(dst);
    inputQue1.DeQue<T>();
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyDataInByQueue2(LocalTensor<T> &dst,
                                                                                        const GlobalTensor<T> &src,
                                                                                        size_t size)
{
    dst = inputQue2.AllocTensor<T>();
    DataCopy(dst, src, size);
    inputQue2.EnQue(dst);
    inputQue2.DeQue<T>();
}

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixAttenResCombine()
{
    size_t lseSize = 2 * gSize * FP32_ONE_BLOCK_SIZE;
    size_t bn2 = bIdx * kvHeadNum + n2Idx;

    // InQueue2 is used by bf16 PostQuant, antiqScale ub is not used now, reuse it
    LocalTensor<T> lseSum = antiqScaleBuff.Get<T>(BUFFER_SIZE_BYTE_4K);
    CopyGmToFixedUb(lseSum, lseSumGm[bn2 * lseSize], lseSize);
    LocalTensor<T> lseMax;
    CopyDataInByQueue1(lseMax, lseMaxGm[bn2 * lseSize], lseSize);

    SysPrefixLseToScales(lseSum, lseMax);
    inputQue1.FreeTensor(lseMax);

    uint64_t attenOffset = bn2 * gSize * headDimAlign;
    GlobalTensor<T> atten1 = sysPrefixAttenOutGm[attenOffset];
    GlobalTensor<T> atten2 = usrPromptAttenOutGm[attenOffset];
    LocalTensor<T> attenRes = tmpBuff1.Get<T>(BUFFER_SIZE_BYTE_32K);
    GlobalTensor<OUT_T> attenOutGm = attentionOutGm[bn2 * gSize * headDim];

    uint32_t gSplitSize = BUFFER_SIZE_BYTE_32K / (headDimAlign * sizeof(T));
    uint32_t loops = (gSize + gSplitSize - 1) / gSplitSize;
    uint32_t gTailSize = gSize - (loops - 1) * gSplitSize;

    for (uint32_t i = 0; i < loops; i++) {
        uint32_t rows = (i == loops - 1) ? gTailSize : gSplitSize;
        auto lseScale = lseSum[i * gSplitSize * FP32_ONE_BLOCK_SIZE];
        SysPrefixAttenReduce(attenRes, atten1, atten2, lseScale, i * gSplitSize, rows);
        SysPrefixAttenOutput(attenOutGm, attenRes, i * gSplitSize, rows);
    }
}

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixAttenReduce(LocalTensor<T> &dst, GlobalTensor<T> &atten1Gm,
                                                                   GlobalTensor<T> &atten2Gm, LocalTensor<T> scales,
                                                                   uint32_t startRow, uint32_t rows)
{
    uint64_t attenOffset = startRow * headDimAlign;
    size_t attenSize = rows * headDimAlign;
    LocalTensor<T> atten1;
    CopyDataInByQueue1(atten1, atten1Gm[attenOffset], attenSize);

    BinaryRepeatParams repeatParams;
    repeatParams.src0RepStride = 1;
    repeatParams.src0BlkStride = 0;
    repeatParams.src1RepStride = (headDimAlign * sizeof(T)) / BYTE_BLOCK;
    repeatParams.dstRepStride = (headDimAlign * sizeof(T)) / BYTE_BLOCK;
    uint64_t mask = 256 / sizeof(T);
    uint32_t loops = (headDimAlign + mask - 1) / mask;
    uint32_t tail = headDimAlign - (loops - 1) * mask;

    // 第一次，mul结果直接放到dst里
    for (uint32_t i = 0; i < loops; i++) {
        Mul(dst[i * mask], scales, atten1[i * mask], (i != loops - 1) ? mask : tail, rows, repeatParams);
    }
    pipe_barrier(PIPE_V);
    inputQue1.FreeTensor(atten1);

    LocalTensor<T> atten2;
    CopyDataInByQueue1(atten2, atten2Gm[attenOffset], attenSize);
    LocalTensor<T> scales2 = scales[gSize * FP32_ONE_BLOCK_SIZE];
    for (uint32_t i = 0; i < loops; i++) {
        Mul(atten2[i * mask], scales2, atten2[i * mask], (i != loops - 1) ? mask : tail, rows, repeatParams);
    }

    pipe_barrier(PIPE_V);
    Add(dst, dst, atten2, rows * headDimAlign);
    pipe_barrier(PIPE_V);
    inputQue1.FreeTensor(atten2);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixLseToScales(LocalTensor<T> &lseSum,
                                                                                          LocalTensor<T> &lseMax)
{
    size_t lseBlockSize = gSize * FP32_ONE_BLOCK_SIZE;
    LocalTensor<T> tmpMax = tmpBuff1.Get<T>(2 * lseBlockSize + 2 * lseBlockSize);
    LocalTensor<T> tmpSum = tmpMax[lseBlockSize];
    LocalTensor<T> tmpExp = tmpSum[lseBlockSize];

    LocalTensor<T> lseMax1 = lseMax[0];
    LocalTensor<T> lseMax2 = lseMax[lseBlockSize];

    Max(tmpMax, lseMax1, lseMax2, lseBlockSize);
    pipe_barrier(PIPE_V);

    Sub(tmpExp, lseMax1, tmpMax, lseBlockSize);
    Sub(tmpExp[lseBlockSize], lseMax2, tmpMax, lseBlockSize);
    pipe_barrier(PIPE_V);

    Exp(tmpExp, tmpExp, 2 * lseBlockSize);
    pipe_barrier(PIPE_V);

    Mul(lseSum, lseSum, tmpExp, 2 * lseBlockSize);
    pipe_barrier(PIPE_V);

    Add(tmpSum, lseSum[0], lseSum[lseBlockSize], lseBlockSize);
    pipe_barrier(PIPE_V);

    Div(lseSum[0], lseSum[0], tmpSum, lseBlockSize);
    Div(lseSum[lseBlockSize], lseSum[lseBlockSize], tmpSum, lseBlockSize);
    pipe_barrier(PIPE_V);

    if (softmaxLseFlag) {
        Log(tmpSum, tmpSum, lseBlockSize);
        pipe_barrier(PIPE_V);
        Add(tmpSum, tmpSum, tmpMax, lseBlockSize);
        pipe_barrier(PIPE_V);

        SoftmaxLseOutput(tmpSum);
    }
}

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixAttenOutput(GlobalTensor<OUT_T> &dst, LocalTensor<T> &attenRes,
                                                                   uint32_t startRow, uint32_t rows)
{
    LocalTensor<OUT_T> attenOut = outputQue1.AllocTensor<OUT_T>();
    if constexpr (!POST_QUANT) {
        if constexpr (IsSameType<OUT_T, bfloat16_t>::value) { // bf16 采取四舍六入五成双模式
            Cast(attenOut, attenRes, AscendC::RoundMode::CAST_RINT, rows * headDimAlign);
        } else {
            Cast(attenOut, attenRes, AscendC::RoundMode::CAST_ROUND, rows * headDimAlign);
        }
    } else {
        perChannelQuantOffset = n2Idx * headDim * gSize;
        // PostQuant(attenRes, attenOut, startRow, rows, headDimAlign, headDim);
    }

    outputQue1.EnQue(attenOut);
    outputQue1.DeQue<OUT_T>();
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = rows;
    dataCopyParams.blockLen = headDim * sizeof(OUT_T);
    dataCopyParams.srcStride = ((headDimAlign - headDim) * sizeof(OUT_T)) / BYTE_BLOCK;
    dataCopyParams.dstStride = 0;
    DataCopyPad(dst[startRow * headDim], attenOut, dataCopyParams);
    outputQue1.FreeTensor(attenOut);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixSaveLse(uint32_t bIndex, uint32_t n2Index,
                                                                                      LocalTensor<T> &softmaxSumUb,
                                                                                      LocalTensor<T> &softmaxMaxUb,
                                                                                      uint32_t start, uint32_t count,
                                                                                      bool isPrefix)
{
    // size_t lseSize = gSize * FP32_ONE_BLOCK_SIZE;
    // uint64_t offset = (bIndex * kvHeadNum + n2Index) * lseSize * 2;
    // if (!isPrefix) {
    //     offset += lseSize;
    // }

    // offset += (start * FP32_ONE_BLOCK_SIZE);
    // CopyFixedUbToGm(lseSumGm[offset], softmaxSumUb, count * FP32_ONE_BLOCK_SIZE);
    // CopyFixedUbToGm(lseMaxGm[offset], softmaxMaxUb, count * FP32_ONE_BLOCK_SIZE);
}

template <typename IFAT> __aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixSaveLseFA()
{
    // if constexpr (ANTIQUANT && ANTIQUANT_PER_CHANNEL) {
    //     if (softmaxLseFlag && antiqOffsetExistFlag) {
    //         // per chnnel msd mm1 计算优化舍弃了offset，输出lse需要补回，以保持和公式一致
    //         Muls(qRowSumUb, qRowSumUb, static_cast<T>(tilingData->baseParams.scaleValue), gSize * FP32_ONE_BLOCK_SIZE);
    //         pipe_barrier(PIPE_V);
    //         Add(softmaxMaxUb, softmaxMaxUb, qRowSumUb, gSize * FP32_ONE_BLOCK_SIZE);
    //         pipe_barrier(PIPE_V);
    //     }
    // }
    // SysPrefixSaveLse(bIdx, n2Idx, softmaxSumUb, softmaxMaxUb, 0, gSize, calcSysPrefixFlag);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixSaveLseFd(LocalTensor<T> &lseSum,
                                                                                        LocalTensor<T> &lseMax,
                                                                                        uint32_t start, uint32_t count)
{
    SysPrefixSaveLse(bIdx, n2Idx, lseSum, lseMax, start, count, calcSysPrefixFlag);
}

template <typename IFAT>
__aicore__ inline void
IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixSaveZeroLse(uint32_t bIndex, uint32_t n2Index, bool isPrefix)
{
    // size_t lseSize = gSize * FP32_ONE_BLOCK_SIZE;
    // float minf = -3.40E+38;
    // Duplicate(softmaxMaxUb, minf, lseSize);
    // Duplicate(softmaxSumUb, FLOAT_ZERO, lseSize);
    // pipe_barrier(PIPE_V);
    // SysPrefixSaveLse(bIndex, n2Index, softmaxSumUb, softmaxMaxUb, 0, gSize, calcSysPrefixFlag);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixSaveZeroAttenRes(uint32_t bIndex,
                                                                                               uint32_t n2Index,
                                                                                               bool isPrefix)
{
    uint64_t attenOffset = (bIndex * kvHeadNum + n2Index) * gSize * headDimAlign;
    GlobalTensor<T> dst = isPrefix ? sysPrefixAttenOutGm[attenOffset] : usrPromptAttenOutGm[attenOffset];
    matmul::InitOutput<T>(dst, gSize * headDimAlign, 0);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixInitAllZeroOutput()
{
    if (calcSysPrefixFlag) {
        for (uint32_t i = 0; i < batchSizeQ; i++) {
            SysPrefixSaveZeroAttenRes(i, n2Idx, true);
            SysPrefixSaveZeroLse(i, n2Idx, true);
        }
    } else {
        SysPrefixSaveZeroAttenRes(bIdx, n2Idx, false);
        SysPrefixSaveZeroLse(bIdx, n2Idx, false);
    }
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixSaveAttenRes(
    uint32_t bIndex, uint32_t n2Index, LocalTensor<T> &bmm2ResUb, uint32_t startRow, uint32_t rows, bool isPrefix)
{
    LocalTensor<T> outputUb = outputQue1.template AllocTensor<T>();
    DataCopy(outputUb, bmm2ResUb, rows * headDimAlign);

    uint64_t attenOffset = (bIndex * kvHeadNum + n2Index) * gSize * headDimAlign + startRow * headDimAlign;
    GlobalTensor<T> dst = isPrefix ? sysPrefixAttenOutGm[attenOffset] : usrPromptAttenOutGm[attenOffset];

    outputQue1.EnQue(outputUb);
    outputQue1.DeQue();
    DataCopy(dst, outputUb, rows * headDimAlign);
    outputQue1.FreeTensor(outputUb);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SoftmaxLseOutput(LocalTensor<T> &lse)
{
    LocalTensor<T> softmaxlseOut = outputQue2.template AllocTensor<T>();
    DataCopy(softmaxlseOut, lse, gSize * FP32_ONE_BLOCK_SIZE);
    outputQue2.EnQue(softmaxlseOut);
    outputQue2.DeQue<T>();

    DataCopyExtParams param;
    param.blockLen = sizeof(T);
    param.blockCount = gSize;
    param.srcStride = 0;
    param.dstStride = 0;
    DataCopyPad(softmaxLseGm[(bIdx * kvHeadNum + n2Idx) * gSize], softmaxlseOut, param);
    outputQue2.FreeTensor(softmaxlseOut);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyFixedUbToGm(const GlobalTensor<T> &dst,
                                                                                     const LocalTensor<T> &src,
                                                                                     size_t size)
{
    LocalTensor<T> tmp = outputQue2.template AllocTensor<T>();
    DataCopy(tmp, src, size);

    outputQue2.EnQue(tmp);
    outputQue2.DeQue();
    DataCopy(dst, tmp, size);
    outputQue2.FreeTensor(tmp);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::CopyGmToFixedUb(LocalTensor<T> &dst,
                                                                                     const GlobalTensor<T> &src,
                                                                                     size_t size)
{
    LocalTensor<T> tmp = inputQue2.AllocTensor<T>();
    DataCopy(tmp, src, size);
    inputQue2.EnQue(tmp);
    inputQue2.DeQue<T>();
    DataCopy(dst, tmp, size);
    inputQue2.FreeTensor(tmp);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixSaveMsdMax1(uint32_t bIndex)
{
    auto dst = msdRowMax1Gm[bIndex * msdRowMaxSize];
    // CopyFixedUbToGm(dst, aMaxBmm1Ub, msdRowMaxSize);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixLoadMsdMax1(uint32_t bIndex)
{
    // CopyGmToFixedUb(aMaxBmm1Ub, msdRowMax1Gm[bIndex * msdRowMaxSize], msdRowMaxSize);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixSaveMsdMax2(uint32_t bIndex)
{
    auto dst = msdRowMax2Gm[bIndex * msdRowMaxSize];
    // CopyFixedUbToGm(dst, aMaxBmm2Ub, msdRowMaxSize);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixLoadMsdMax2(uint32_t bIndex)
{
    // CopyGmToFixedUb(aMaxBmm2Ub, msdRowMax2Gm[bIndex * msdRowMaxSize], msdRowMaxSize);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixSaveMsdSum1(uint32_t bIndex)
{
    auto dst = msdRowSum1Gm[bIndex * msdRowSumSize];
    // auto src = qRowSumBuff.Get<T>();
    // CopyFixedUbToGm(dst, src, msdRowSumSize);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixLoadMsdSum1(uint32_t bIndex)
{
    // auto dst = qRowSumBuff.Get<T>();
    // CopyGmToFixedUb(dst, msdRowSum1Gm[bIndex * msdRowMaxSize], msdRowMaxSize);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixSaveMsdSum2(uint32_t bIndex)
{
    auto dst = msdRowSum2Gm[bIndex * msdRowSumSize];
    // auto src = softmaxResRowSumBuff.Get<T>();
    // CopyFixedUbToGm(dst, src, msdRowSumSize);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixLoadMsdSum2(uint32_t bIndex)
{
    // auto dst = softmaxResRowSumBuff.Get<T>();
    // CopyGmToFixedUb(softmaxScaleResRowSumUb, msdRowSum2Gm[bIndex * msdRowMaxSize], msdRowMaxSize);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixSaveSoftmaxMax(uint32_t bIndex)
{
    auto dst = softmaxRowMaxGm[bIndex * softmaxMaxSumExpSize];
    // auto src = softmaxMaxBuff.Get<T>();
    // CopyFixedUbToGm(dst, src, softmaxMaxSumExpSize);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixLoadSoftmaxMax(uint32_t bIndex)
{
    // auto dst = softmaxMaxBuff.Get<T>();
    // CopyGmToFixedUb(dst, softmaxRowMaxGm[bIndex * softmaxMaxSumExpSize], softmaxMaxSumExpSize);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixSaveSoftmaxSum(uint32_t bIndex)
{
    auto dst = softmaxRowSumGm[bIndex * softmaxMaxSumExpSize];
    // auto src = softmaxSumBuff.Get<T>();
    // CopyFixedUbToGm(dst, src, softmaxMaxSumExpSize);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixLoadSoftmaxSum(uint32_t bIndex)
{
    // auto dst = softmaxSumBuff.Get<T>();
    // CopyGmToFixedUb(dst, softmaxRowSumGm[bIndex * softmaxMaxSumExpSize], softmaxMaxSumExpSize);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixSaveSoftmaxExp(uint32_t bIndex)
{
    auto dst = softmaxRowExpGm[bIndex * softmaxMaxSumExpSize];
    // auto src = softmaxExpBuff.Get<T>();
    // CopyFixedUbToGm(dst, src, softmaxMaxSumExpSize);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::SysPrefixLoadSoftmaxExp(uint32_t bIndex)
{
    // auto dst = softmaxExpBuff.Get<T>();
    // CopyGmToFixedUb(dst, softmaxRowExpGm[bIndex * softmaxMaxSumExpSize], softmaxMaxSumExpSize);
}

template <typename IFAT>
__aicore__ inline void IncreFlashAttentionAttenPreloadMla<IFAT>::DealKvInt4ColumnOdd(LocalTensor<T> mmResUb,
    uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    if constexpr (KVINT4) {
        if (actualColumnCount % 2 == 1) {
            uint32_t blockIdx = actualColumnCount / FP32_ONE_BLOCK_SIZE;
            uint32_t offset = blockIdx * FP32_ONE_BLOCK_SIZE;
            uint32_t maskIdx = actualColumnCount % FP32_ONE_BLOCK_SIZE;
            uint64_t mask[2] = {1U << maskIdx, 0};
            for (uint32_t i = 0; i < dealRowCount; i++) {
                Duplicate(mmResUb[i * columnCount + offset], FLOAT_ZERO, mask, 1, 1, 8);
            }
            pipe_barrier(PIPE_V);
        }
    }
}
#endif // INCRE_FLASH_ATTENTION_PRELOAD_MLA