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
 * \file flash_attention_score_grad_s1s2_bn2gs1s2.h
 * \brief
 */
#ifndef _FLASH_ATTENTION_SCORE_GRAD_S1S2_GS1_BN2S2_H_
#define _FLASH_ATTENTION_SCORE_GRAD_S1S2_GS1_BN2S2_H_

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "lib/cube_group/cube_group_intf.h"
#include "pse.h"
#include "dropmask.h"

using namespace matmul;

struct SplitParams {
  int64_t blockId;
  int64_t taskId;
  int64_t bIdx;
  int64_t n2Idx;
  int64_t s2oIdx;
  int64_t gIdx;
  int64_t s1oIdx;
  int64_t s1CvExtend;
  int64_t s2CvExtend;
  int64_t s1CvExtendAlign;
  int64_t s2CvExtendAlign;
  bool isFirstInS2;
  bool isLastInS2;
  bool isFirstInS1;
  bool isLastInS1;
  bool isLastInGroup{false};
  bool fakeMsg;
  bool isQuit;
  int32_t skipCnt;
  int32_t dqWs2;
  int32_t dqWs1;
  int mmQkId;
  int mmDyvId;
  int mmDqId;
  int mmDkId;
  int mmDvId;
  int64_t aTensorOffsetCv{0};
  int64_t bTensorOffsetCv{0};
  int64_t actualS1Len{0};
  int64_t actualS2Len{0};
};

struct CubeMsgBody {      //保证64B对齐
   CubeGroupMsgHead head;       // 2B
   uint8_t funcID;
   uint8_t reservedHead1;
   int32_t skipCnt;    // 8B

   bool isTransA;
   bool isTransB;
   bool isAtomic;
   bool isLast;                 // 12B

   int32_t tailM;               // 16B
   int32_t tailN;
   int32_t tailK;               // 24B
   uint64_t aAddr;
   uint64_t bAddr;
   uint64_t cAddr;
   uint64_t aGap;
   uint64_t bGap;              //64B
   // -------------------------------------------
   uint64_t cGap;               
   int64_t mOrgShape;
   int64_t nOrgShape;
   int64_t kaOrgShape;
   int64_t kbOrgShape;
   int64_t kcOrgShape;
   uint32_t lastTailM;
   bool enPartialSum;

   // 补齐128B的15B
   uint8_t reserved0;
   uint8_t reserved1;
   uint8_t reserved2;
   uint64_t reserved4;
};

enum class FuncId {
    MM_NORMAL = 0,
    MM_L0CADD = 1,
    MM_DQ = 2
};

template<class MatmulApiCfg, class CubeMsgBody>
struct NormalCallbackFuncs {
    template<int32_t funcId>
    __aicore__ inline static typename IsEqual<funcId, static_cast<int32_t>(FuncId::MM_NORMAL)>::Type CubeGroupCallBack(
        MatmulApiCfg &mm, __gm__ CubeMsgBody* rcvMsg, CubeResGroupHandle<CubeMsgBody> &handle) {

      GlobalTensor<int64_t> msgGlobal;
      msgGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rcvMsg) + sizeof(int64_t));
      DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(msgGlobal);

      mm.SetOrgShape(rcvMsg->mOrgShape, rcvMsg->nOrgShape, rcvMsg->kaOrgShape, rcvMsg->kbOrgShape, rcvMsg->kcOrgShape);
      mm.SetTail(rcvMsg->tailM, rcvMsg->tailN, rcvMsg->tailK);
      using aType = typename MatmulApiCfg::AType::T;
      using bType = typename MatmulApiCfg::BType::T;
      using cType = typename MatmulApiCfg::CType::T;
      GlobalTensor<aType> aGlobal;
      GlobalTensor<bType> bGlobal;
      GlobalTensor<cType> cGlobal;
      event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::FIX_S));

      int64_t skipCount = rcvMsg->skipCnt;
      for (int64_t i = 0; i < skipCount + 1; i++) {
        if (i == skipCount) {
          mm.SetTail(rcvMsg->lastTailM, rcvMsg->tailN, rcvMsg->tailK);
        }
        aGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ aType*>(rcvMsg->aAddr + i * rcvMsg->aGap * sizeof(aType)));
        bGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ bType*>(rcvMsg->bAddr + i * rcvMsg->bGap * sizeof(bType)));
        cGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ cType*>(rcvMsg->cAddr + i * rcvMsg->cGap * sizeof(cType)));
        mm.SetTensorA(aGlobal, rcvMsg->isTransA);
        mm.SetTensorB(bGlobal, rcvMsg->isTransB); // 需要检查rcvMsg->bAddr与上次bAddr相同，则不能重复Load (算子保证B全载)
        mm.IterateAll(cGlobal, rcvMsg->isAtomic);
        mm.End();

        SetFlag<HardEvent::FIX_S>(eventId);
        WaitFlag<HardEvent::FIX_S>(eventId);
        CubeMsgState waitState = i > 0 ? CubeMsgState::FAKE : CubeMsgState::VALID;
        handle.FreeMessage(rcvMsg + i, waitState); // 通知框架计算结束
      }
      handle.SetSkipMsg(skipCount);
    };

    __aicore__ inline static void Call(MatmulApiCfg &mm, __gm__ CubeMsgBody *rcvMsg, CubeResGroupHandle<CubeMsgBody> &handle){
      CubeGroupCallBack<static_cast<int32_t>(FuncId::MM_NORMAL)>(mm, rcvMsg, handle);
    };

    __aicore__ inline static void Init(NormalCallbackFuncs<MatmulApiCfg, CubeMsgBody> &foo, MatmulApiCfg &mm, GM_ADDR tilingGM){
        GET_TILING_DATA_WITH_STRUCT(FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2, tiling_data_in, tilingGM);
        foo.tilingData = tiling_data_in;
        mm.SetSubBlockIdx(0);
        mm.Init(&(foo.tilingData.mm1TilingData), GetTPipePtr());
    };
    FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2 tilingData{};
};

template<class MatmulApiCfg, class CubeMsgBody>
struct DqCallbackFuncs {
    template<int32_t funcId>
    __aicore__ inline static typename IsEqual<funcId, static_cast<int32_t>(FuncId::MM_DQ)>::Type CubeGroupCallBack(
        MatmulApiCfg &mm, __gm__ CubeMsgBody* rcvMsg, CubeResGroupHandle<CubeMsgBody> &handle) {
      GlobalTensor<int64_t> msgGlobal;
      msgGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rcvMsg) + sizeof(int64_t));
      DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(msgGlobal);

      mm.SetOrgShape(rcvMsg->mOrgShape, rcvMsg->nOrgShape, rcvMsg->kaOrgShape, rcvMsg->kbOrgShape, rcvMsg->kcOrgShape);
      mm.SetTail(rcvMsg->tailM, rcvMsg->tailN, rcvMsg->tailK);
      using aType = typename MatmulApiCfg::AType::T;
      using bType = typename MatmulApiCfg::BType::T;
      using cType = typename MatmulApiCfg::CType::T;
      GlobalTensor<aType> aGlobal;
      GlobalTensor<bType> bGlobal;
      GlobalTensor<cType> cGlobal;

      aGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ aType*>(rcvMsg->aAddr));
      bGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ bType*>(rcvMsg->bAddr));
      cGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ cType*>(rcvMsg->cAddr));
      mm.SetTensorA(aGlobal, rcvMsg->isTransA);
      mm.SetTensorB(bGlobal, rcvMsg->isTransB);  
      mm.IterateAll(cGlobal, rcvMsg->isAtomic);
      mm.End();
      if (rcvMsg->isLast) {
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::FIX_S));
        SetFlag<HardEvent::FIX_S>(eventId);
        WaitFlag<HardEvent::FIX_S>(eventId);
      }
      handle.FreeMessage(rcvMsg);
    };

    __aicore__ inline static void Call(MatmulApiCfg &mm, __gm__ CubeMsgBody *rcvMsg, CubeResGroupHandle<CubeMsgBody> &handle){
        CubeGroupCallBack<static_cast<int32_t>(FuncId::MM_DQ)>(mm, rcvMsg, handle);
    };

    __aicore__ inline static void Init(DqCallbackFuncs<MatmulApiCfg, CubeMsgBody> &foo, MatmulApiCfg &mm, GM_ADDR tilingGM){
        GET_TILING_DATA_WITH_STRUCT(FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2, tiling_data_in, tilingGM);
        foo.tilingData = tiling_data_in;
        mm.SetSubBlockIdx(0);
        mm.Init(&(foo.tilingData.mm3TilingData), GetTPipePtr());
    };
    FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2 tilingData{};
};

template<class MatmulApiCfg, class CubeMsgBody>
struct DkvCallbackFuncs {
    template<int32_t funcId>
    __aicore__ inline static typename IsEqual<funcId, static_cast<int32_t>(FuncId::MM_L0CADD)>::Type CubeGroupCallBack(
        MatmulApiCfg &mm, __gm__ CubeMsgBody* rcvMsg, CubeResGroupHandle<CubeMsgBody> &handle) {

        GlobalTensor<int64_t> msgGlobal;
        msgGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(rcvMsg) + sizeof(int64_t));
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(msgGlobal);
        
        mm.SetOrgShape(rcvMsg->mOrgShape, rcvMsg->nOrgShape, rcvMsg->kaOrgShape, rcvMsg->kbOrgShape, rcvMsg->kcOrgShape);
        mm.SetTail(rcvMsg->tailM, rcvMsg->tailN, rcvMsg->tailK);
        using aType = typename MatmulApiCfg::AType::T;
        using bType = typename MatmulApiCfg::BType::T;
        using cType = typename MatmulApiCfg::CType::T;
        GlobalTensor<aType> aGlobal;
        GlobalTensor<bType> bGlobal;
        GlobalTensor<cType> cGlobal;
        aGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ aType*>(rcvMsg->aAddr));
        bGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ bType*>(rcvMsg->bAddr));
        cGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ cType*>(rcvMsg->cAddr));
        mm.SetTensorA(aGlobal, rcvMsg->isTransA);
        mm.SetTensorB(bGlobal, rcvMsg->isTransB); // 需要检查rcvMsg->bAddr与上次bAddr相同，则不能重复Load (算子保证B全载)
        mm.Iterate(rcvMsg->enPartialSum);

        if (rcvMsg->isLast) {
          mm.GetTensorC(cGlobal, false, false);
          event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::FIX_S));
          SetFlag<HardEvent::FIX_S>(eventId);
          WaitFlag<HardEvent::FIX_S>(eventId);
        }
        mm.End();

        handle.FreeMessage(rcvMsg);
    };

    __aicore__ inline static void Call(MatmulApiCfg &mm, __gm__ CubeMsgBody *rcvMsg, CubeResGroupHandle<CubeMsgBody> &handle){
      CubeGroupCallBack<static_cast<int32_t>(FuncId::MM_L0CADD)>(mm, rcvMsg, handle);
    };

    __aicore__ inline static void Init(DkvCallbackFuncs<MatmulApiCfg, CubeMsgBody> &foo, MatmulApiCfg &mm, GM_ADDR tilingGM){
        GET_TILING_DATA_WITH_STRUCT(FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2, tiling_data_in, tilingGM);
        foo.tilingData = tiling_data_in;
        mm.SetSubBlockIdx(0);
        mm.Init(&(foo.tilingData.mm2TilingData), GetTPipePtr());
    };
    FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2 tilingData{};
};

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK  = 0, const uint32_t IS_PSE = 1,
          const uint32_t IS_DROP = 1, const CubeFormat MM_OUT_FORMAT = CubeFormat::ND, const uint32_t INPUT_LAYOUT = 0>
class FlashAttentionScoreGradS1s2Gs1Bn2s2 {
 public:
  __aicore__ inline FlashAttentionScoreGradS1s2Gs1Bn2s2(){};

  __aicore__ inline void Init(__gm__ uint8_t* key, __gm__ uint8_t* value, __gm__ uint8_t* dx, __gm__ uint8_t* query,
                              __gm__ uint8_t* pse_shift, __gm__ uint8_t* drop_mask, __gm__ uint8_t* atten_mask,
                              __gm__ uint8_t* forward_res, __gm__ uint8_t* softmax_max, __gm__ uint8_t* softmax_sum,
                              __gm__ uint8_t* prefixN, __gm__ uint8_t* actual_seq_qlen, __gm__ uint8_t* actual_seq_kvlen,
                              __gm__ uint8_t* dq, __gm__ uint8_t* dk, __gm__ uint8_t* dv, __gm__ uint8_t* dpse,
                              __gm__ uint8_t* workspace,
                              const FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2* __restrict ordTilingData,
                              __gm__ uint8_t* tilingDataGM, TPipe* pipe_in);
  __aicore__ inline void CopyInSoftMaxGrad(LocalTensor<T1>& dstTensor, LocalTensor<T1>& dstTensor2,
                                           int64_t softmaxGradOffset, uint32_t s1Extend, uint32_t dExtend,
                                           uint32_t dExtendAlign);
  __aicore__ inline void CalcSoftMaxGrad(LocalTensor<float>& sfmgClc3, int64_t aTensorOffset, uint32_t clcS1Len);
  __aicore__ inline void CopyInSoftMax(LocalTensor<float>& dstTensor, uint32_t s1Extend, uint32_t softMaxOffset);
  __aicore__ inline void CalcSoftMax(LocalTensor<T2>& dstTensor,
                                     LocalTensor<float>& src0Tensor, LocalTensor<float>& src1Tensor, uint32_t s1Extend,
                                     uint32_t s2Extend, uint32_t s2ExtendAlign, const SoftMaxTiling& tiling);
  __aicore__ inline void CopyInAttenMaskBool(LocalTensor<uint8_t>& dstTensor, int64_t attenMaskOffset,
                                             uint32_t s1Extend, uint32_t s2Extend);
  __aicore__ inline void CalcAttenMaskBool(LocalTensor<T2>& dstTensor, LocalTensor<uint8_t> srcTensor,
                                           uint32_t s1Extend, uint32_t s2Extend, uint8_t maskType = 0);
  __aicore__ inline void CalcAttenMaskOffset(int64_t& attenMaskOffset, const int64_t delta, uint32_t s1VSize,
                                             uint32_t s2VSize);
  __aicore__ inline void CalcAttenBandMode(int64_t compressMode, int64_t causal_delta, SplitParams& dbParam);
  __aicore__ inline void CalcAttenMaskOffsetForPrefixCompressMode(int64_t& attenMaskOffset, int64_t& attenMaskOffse2,
                                                                  const int64_t delta, uint32_t s1VSize,
                                                                  uint32_t s2VSize, uint32_t s2VBegin,
                                                                  bool& canSimplify, SplitParams& dbParam);
  __aicore__ inline void CalcAttenMaskOffsetWithSparseMode(int64_t& attenMaskOffset, int64_t& attenMaskOffset2,
                                                           uint32_t s1VSize, uint32_t s2VSize, int64_t curS1Idx,
                                                           uint32_t s2VBegin, bool& canSimplify, SplitParams& dbParam);
  __aicore__ inline void CalcAttenMaskOffsetWithSparseModeForUnpad(int64_t& attenMaskOffset,
                                                                   int64_t& attenMaskOffset2, uint32_t s1VSize,
                                                                   uint32_t s2VSize, int64_t curS1Idx,
                                                                   uint32_t s2VBegin, bool unpadUseBand,
                                                                   bool& canSimplify, SplitParams& dbParam);
  __aicore__ inline void DropOutCopy(LocalTensor<uint8_t>& vecInDropBuffer, int64_t curS1Idx, int64_t s2VBegin);
  __aicore__ inline void GetSeqQlenKvlenByBidx(int64_t bIdx, int64_t &actualSeqQlen, int64_t &actualSeqKvlen);
  __aicore__ inline void CalcIndex(int64_t baseIdx, int64_t& s1IdxUp, int64_t& s1IdxDown, bool& isFirst);
  __aicore__ inline void UpdateIndex();
  __aicore__ inline bool CalcValidBlock(int64_t& baseIdx, int64_t& startVid2, int64_t endIdx, SplitParams& dbParam, bool& isFirst);
  __aicore__ inline void SendMM1(SplitParams& dbParam);
  __aicore__ inline void SendMMDqkv(SplitParams& dbParam);
  __aicore__ inline void VectorDk(SplitParams& dbParam);
  __aicore__ inline void VectorDq(SplitParams& dbParam);
  __aicore__ inline void VectorCompute(SplitParams& dbParam);

  __aicore__ inline void Process();
  __aicore__ inline void UpdateToken(int64_t bIdx);
  __aicore__ inline void SubGrapA(int64_t curIdx, int64_t curS1Idx, int64_t curS2Idx, SplitParams& dbParam);
  __aicore__ inline void SubGrapB(int64_t curIdx, int64_t curS1Idx, int64_t curS2Idx, SplitParams& dbParam);
  __aicore__ inline void SyncALLCores();

  __aicore__ inline void NZCopyIn(int64_t mmAddr, GlobalTensor<T2>& mmWspGm, LocalTensor<T2>& mmTensorCurr,
                                  uint32_t s1VecSize, uint32_t s2VecSize, uint32_t s1CvInner);
  __aicore__ inline void NZ2ND(LocalTensor<T2>& mmTensorCurr, LocalTensor<T2>& tmpTensor,
                               uint32_t s1VecSize, uint32_t s2VecSize);
  __aicore__ inline void ND2NZ(LocalTensor<T1>& mmTensorCurr, LocalTensor<T1>& tmpTensor,
                               uint32_t s1VecSize, uint32_t s2VecSize);

  CubeResGroupHandle<CubeMsgBody> mmQk;
  CubeResGroupHandle<CubeMsgBody> mmDyv;
  CubeResGroupHandle<CubeMsgBody> mmDq;
  CubeResGroupHandle<CubeMsgBody> mmDk;
  CubeResGroupHandle<CubeMsgBody> mmDv;

 protected:
  TPipe* pipe;
  TBuf<> ubBuffer;
  TBuf<> tmpBuffer;
  TBuf<> vecClc3;

  uint32_t coreNum;
  int64_t cBlockIdx;
  const FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2* __restrict TilingData;

  // input
  GlobalTensor<T1> keyGm, valueGm, dxGm, queryGm, forwardResGm, attenMaskGm, pseGm, dqGm, dkGm, dvGm;
  GlobalTensor<uint8_t> maskWorkSpaceGm, attenMaskU8Gm, dropMaskGm;
  GlobalTensor<float> softmaxMaxGm, softmaxSumGm, pseFloatGm;

  // output
  GlobalTensor<float> dqWorkSpaceGm1, dqWorkSpaceGm2, dkWorkSpaceGm, sfmgWorkspaceGm;
  GlobalTensor<T1> dropWorkSpaceGm, mulWorkSpaceGm;

  // workspace
  GlobalTensor<T2> mm1WorkspaceGm;
  GlobalTensor<T2> mm2WorkspaceGm;

  __gm__ uint8_t* prefixNAddr;
  __gm__ uint8_t* actualSeqQlenAddr;
  __gm__ uint8_t* actualSeqKvlenAddr;

  // AscendC
  GlobalTensor<int32_t> descGm;

  GM_ADDR workspaceAddr;

  // matmal1/matmal2 result buffer
  GlobalTensor<float> matmalResultBuffer1;
  GlobalTensor<float> matmalResultBuffer2;

  GlobalTensor<half> pseAlibiGm;
  __gm__ uint8_t *pseSlope;
  PseInfo pseInfo = {0};

  DropMaskInfo dropMaskInfo = {0};

  constexpr static uint32_t BNGSD = 0;
  constexpr static uint32_t SBNGD = 1;
  constexpr static uint32_t BSNGD = 2;
  constexpr static uint32_t TND = 3;
  constexpr static uint32_t ENABLE = 1;

  T2 mulsValue = -10000.0;

  // optional control
  float keepProb;
  int64_t s1Token;
  int64_t s2Token;
  int64_t actualCalcS1Token;
  int64_t actualCalcS2Token;
  uint32_t sparseMode;
  bool isSparse;
  uint8_t positionCode;
  uint32_t calculateRows;

  // org shape info
  int64_t b;
  int64_t n2;
  int64_t g;
  int64_t s1;
  int64_t s2;
  int64_t d;
  int64_t attenMaskDimS2;

  uint32_t baseMN;
  uint32_t cubeBaseMN;

  // group info
  int32_t vg1Size;
  int32_t vg2Size;
  int32_t vg1VecNum;
  int32_t vg2VecNum;
  int32_t vg1Id;
  int32_t vg2Id;
  int32_t vId1;
  int32_t vId2;

  // split info
  uint32_t s1Outer;
  uint32_t s1CvInner;
  uint32_t s1CvTail;
  uint32_t s1CvExtend{0};

  int64_t s2Outer;
  uint32_t s2CvInner;
  uint32_t s2CvTail;
  uint32_t sfmgdOuter;
  uint32_t sfmgdInner;
  uint32_t sfmgdTail;
  uint32_t sfmgdTailAlign;
  bool dropBitMode;

  int64_t maxLoopInVg2{0};

  // sparse block info
  const int64_t* blockStarts;

  int64_t dqFlag[15];

  // buferinfo
  uint64_t matmalWorkspaceSize;
  uint64_t dqWs2Size;
  uint64_t dkWsSize;

  // base info
  int64_t n2gs1os2o;
  int64_t gs1os2o;
  int64_t s1os2o;

  int64_t bDimIdx{0};
  int64_t n2DimIdx{0};
  int64_t gDimIdx{0};
  int64_t s1oDimIdx{0};
  int64_t s2oDimIdx{0};
  int64_t dqOffsetOuter{0};
  int64_t dqOffsetBase{0};

  // db
  int64_t s2CvExtend = 0;
  int64_t s1CvTailTnd = 0;
  int64_t s2CvTailTnd = 0;
  uint32_t s1VecLoop = 0;
  uint32_t s1VecSize = 0;
  uint32_t s1ExtendSubGraph = 0;
  uint32_t s2Extend = 0;
  uint32_t s2ExtendAlign = 0;
  uint32_t s2VecLoop = 0;
  uint32_t s2VecSize = 0;
  uint32_t s2VecSizeAlign = 0;

  // unpack
  int64_t bandIdx = 0;

  LocalTensor<float> sfmgClc3;

  // db buffer
  constexpr static uint32_t T2Begin = 0;
  constexpr static uint32_t T1Begin = 33 * 1024;
  constexpr static uint32_t BoolBegin = 50 * 1024;
  constexpr static uint32_t T2BlockBegin = 58 * 1024;
  constexpr static uint32_t U8Begin = 66 * 1024;
  constexpr static uint32_t DbBegin = 74 * 1024;
  constexpr static uint32_t hufTmpBuffBegin = 16 * 1024;

  // calDtype
  constexpr static uint32_t calDtypeBytes = 4;

  // other const
  constexpr static uint32_t cal_block_num = 32 / sizeof(T2);
  constexpr static uint32_t cal_repeat_num = 256 / sizeof(T2);
  constexpr static uint32_t input_block_num = 32 / sizeof(T1);
  constexpr static uint32_t CUBEGROUPDESC_WORKSPACE_SIZE = 128 * 1024;
  constexpr static uint32_t ADDR_ALIGN_SIZE = 512;
  constexpr static uint32_t INPUT_NUMS = 2;
  constexpr static uint32_t BLOCK_SIZE = 32;
  constexpr static int64_t C0_SIZE = 16;
  constexpr static int64_t VEC_REPEAT = 8;
  constexpr static uint32_t MAX_BASIC_BLOCK_SIZE = 1024;
  constexpr static uint32_t PSE_PERFORMANCE_MODE = 0x12;
  constexpr static uint32_t PREFIX_COMPRESS_CAUSAL_S_SIZE = 2048;
  constexpr static uint32_t PREFIX_COMPRESS_ALL_MASK_S1_SIZE = 1024;
  constexpr static int64_t GM_DOUBLE_BUFFER = 2;

  constexpr static uint32_t VEC_CALC_SIZE = 8192;
  constexpr static uint32_t VEC_S2_LEN = 256;
  constexpr static uint32_t SOFTMAXGRAD_S1_LEN = 256;
  constexpr static uint32_t SOFTMAXGRAD_S1_LEN_I = 128;
  constexpr static uint32_t DQ_VEC_CALC_SIZE = 128 * 1024;
  enum class AttenMaskCompress {
    Empty = 0,
    PreOnly = 1,
    NextOnly = 2,
    All = 3
  };
  AttenMaskCompress AttenBandMode = AttenMaskCompress::All;
  constexpr static MatmulConfig IBSHARE_UF = GetIBShareNormConfig(false, false, false, BatchMode::BATCH_LESS_THAN_L1,
                                         true, true); // qk/dyv dq
  constexpr static MatmulConfig NORM_DISABLE_UF = GetNormalConfig(false, false, false, BatchMode::BATCH_LESS_THAN_L1, false, IterateOrder::UNDEF, ScheduleType::INNER_PRODUCT,
                                         false); // dk/dv
};

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::Init(
    __gm__ uint8_t* key, __gm__ uint8_t* value, __gm__ uint8_t* dx, __gm__ uint8_t* query, __gm__ uint8_t* pse_shift,
    __gm__ uint8_t* drop_mask, __gm__ uint8_t* atten_mask, __gm__ uint8_t* forward_res, __gm__ uint8_t* softmax_max,
    __gm__ uint8_t* softmax_sum, __gm__ uint8_t* prefixN, __gm__ uint8_t* actual_seq_qlen, __gm__ uint8_t* actual_seq_kvlen,
    __gm__ uint8_t* dq, __gm__ uint8_t* dk, __gm__ uint8_t* dv, __gm__ uint8_t* dpse, __gm__ uint8_t* workspace,
    const FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2* __restrict ordTilingData, __gm__ uint8_t* tilingDataGM, TPipe* pipe_in) {

  cBlockIdx = GetBlockIdx();
  TilingData = ordTilingData;
  // 计算当前分支的vec核数
  // vg1Size/vg2Size从tiling侧获取, 考虑尾块情况
  coreNum = TilingData->s1s2BNGS1S2BaseParams.coreNum;
  vg1Size = TilingData->s1s2BNGS1S2BaseParams.vg1Nums;
  vg2Size = TilingData->s1s2BNGS1S2BaseParams.vg2Nums;
  vg1VecNum = coreNum / vg1Size;
  vg1Id = cBlockIdx / vg1VecNum;  // 组id
  vId1 = cBlockIdx % vg1VecNum;  //组内id
  vg2VecNum = coreNum / vg2Size;
  vg2Id = cBlockIdx / vg2VecNum;
  vId2 = cBlockIdx % vg2VecNum;  //组内id

  using aType1 = MatmulType<TPosition::GM, CubeFormat::ND, T1>;
  using bType1 = MatmulType<TPosition::GM, CubeFormat::ND, T1, true, LayoutMode::NONE, true>;
  using cType1 = MatmulType<TPosition::GM, CubeFormat::ND, T2>;
  using biasType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
  using aType2 = MatmulType<TPosition::GM, CubeFormat::ND, T1, true>;
  using bType2 = MatmulType<TPosition::GM, CubeFormat::ND, T1, false, LayoutMode::NONE, true>;
  using cType2 = MatmulType<TPosition::GM, CubeFormat::ND, float>;
  using bType3 = MatmulType<TPosition::GM, CubeFormat::ND, T1>;
  using cType3 = MatmulType<TPosition::GM, CubeFormat::ND, T1>;

  using qkType = MatmulImpl<aType1, bType1, cType1, biasType, IBSHARE_UF>;  //qk dyv  B矩阵转置、缓存，float32输出
  using dyvType =MatmulImpl<aType1, bType1, cType1, biasType, IBSHARE_UF>;  //qk dyv  B矩阵转置、缓存，float32输出
  using dqType = MatmulImpl<aType1, bType2, cType2, biasType, IBSHARE_UF>;  //dq   B矩阵缓存，float32输出
  using dkType = MatmulImpl<aType2, bType3, cType2, biasType, NORM_DISABLE_UF>; //dk  A矩阵转置，L0c累加，float32输出
  using dvType = MatmulImpl<aType2, bType3, cType3, biasType, NORM_DISABLE_UF>; //dv  A矩阵转置，L0c累加，原始dtype输出


  if ASCEND_IS_AIV {
    descGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace)); // 前256k留给cubeGroup和GroupBar使用
    InitOutput<int32_t>(descGm[1280 * cBlockIdx], 1280, 0);   // 清零，每个核清5K
  }
  SyncAll<false>();  //aic侧执行 CreateCubeGroup之前完成清零

  KfcWorkspace desc(workspace);

  if (cBlockIdx < vg1VecNum * vg1Size) {
    mmQk = CreateCubeResGroup<1, qkType, NormalCallbackFuncs, CubeMsgBody>(
        desc, 0, vg1Size * 2, vg1VecNum * vg1Size, tilingDataGM);
    mmDyv = CreateCubeResGroup<2, dyvType, NormalCallbackFuncs, CubeMsgBody>(
        desc, vg1Size * 2, vg1Size * 2, vg1VecNum * vg1Size, tilingDataGM);    
    mmQk.AssignQueue(cBlockIdx);
    mmDyv.AssignQueue(cBlockIdx);
  }

  if (cBlockIdx < vg2VecNum * vg2Size) {
    mmDq = CreateCubeResGroup<3, dqType, DqCallbackFuncs, CubeMsgBody>(
        desc, vg1Size * 2 * 2, vg2Size * 2, vg2VecNum * vg2Size, tilingDataGM);
    mmDk = CreateCubeResGroup<4, dkType, DkvCallbackFuncs, CubeMsgBody>(
        desc, (vg1Size * 2  + vg2Size) * 2, vg2Size * 2, vg2VecNum * vg2Size, tilingDataGM);
    mmDv = CreateCubeResGroup<5, dvType, DkvCallbackFuncs, CubeMsgBody>(
        desc, (vg1Size * 2 + vg2Size * 2) * 2, vg2Size * 2, vg2VecNum * vg2Size, tilingDataGM);

    mmDq.AssignQueue(cBlockIdx);
    mmDk.AssignQueue(cBlockIdx);
    mmDv.AssignQueue(cBlockIdx);
  }

  if ASCEND_IS_AIC {
    return;
  }

  keyGm.SetGlobalBuffer((__gm__ T1*)key);
  valueGm.SetGlobalBuffer((__gm__ T1*)value);
  dxGm.SetGlobalBuffer((__gm__ T1*)dx);
  queryGm.SetGlobalBuffer((__gm__ T1*)query);
  forwardResGm.SetGlobalBuffer((__gm__ T1*)forward_res);
  pseGm.SetGlobalBuffer((__gm__ T1*)pse_shift);
  pseSlope = pse_shift;
  pseFloatGm.SetGlobalBuffer((__gm__ float*)pse_shift);
  dqGm.SetGlobalBuffer((__gm__ T1*)dq);
  dkGm.SetGlobalBuffer((__gm__ T1*)dk);
  dvGm.SetGlobalBuffer((__gm__ T1*)dv);

  dropMaskGm.SetGlobalBuffer((__gm__ uint8_t*)drop_mask);
  attenMaskGm.SetGlobalBuffer((__gm__ T1*)atten_mask);
  attenMaskU8Gm.SetGlobalBuffer((__gm__ uint8_t*)atten_mask);
  softmaxMaxGm.SetGlobalBuffer((__gm__ float*)softmax_max);
  softmaxSumGm.SetGlobalBuffer((__gm__ float*)softmax_sum);

  // init current core tilingInfo
  pipe = pipe_in;
  coreNum = TilingData->s1s2BNGS1S2BaseParams.coreNum;

  // shape info
  b = TilingData->s1s2BNGS1S2BaseParams.b;
  n2 = TilingData->s1s2BNGS1S2BaseParams.n2;
  g = TilingData->s1s2BNGS1S2BaseParams.g;
  s1 = TilingData->s1s2BNGS1S2BaseParams.s1;
  s2 = TilingData->s1s2BNGS1S2BaseParams.s2;
  d = TilingData->s1s2BNGS1S2BaseParams.d;
  attenMaskDimS2 = TilingData->s1s2BNGS1S2BaseParams.attenMaskS2Size;

  s1Token = TilingData->s1s2BNGS1S2BaseParams.s1Token;
  s2Token = TilingData->s1s2BNGS1S2BaseParams.s2Token;
  actualCalcS1Token = s1Token;
  actualCalcS2Token = s2Token;
  sparseMode = TilingData->s1s2BNGS1S2BaseParams.sparseMode;
  isSparse = false;
  if (TilingData->s1s2BNGS1S2BaseParams.isSparse == 1) {
    isSparse = true;
  }
  bandIdx = TilingData->s1s2BNGS1S2SplitCoreParams.bandIdx;

  // split info
  s1Outer = TilingData->s1s2BNGS1S2SplitCoreParams.s1Outer;
  s1CvInner = TilingData->s1s2BNGS1S2SplitCoreParams.s1CvInner;
  s1CvTail = TilingData->s1s2BNGS1S2SplitCoreParams.s1CvTail;
  s2Outer = TilingData->s1s2BNGS1S2SplitCoreParams.s2Outer;
  s2CvInner = TilingData->s1s2BNGS1S2SplitCoreParams.s2CvInner;
  s2CvTail = TilingData->s1s2BNGS1S2SplitCoreParams.s2CvTail;

  sfmgdOuter = TilingData->s1s2BNGS1S2SplitCoreParams.sfmgdOuter;
  sfmgdInner = TilingData->s1s2BNGS1S2SplitCoreParams.sfmgdFactor;
  sfmgdTail = TilingData->s1s2BNGS1S2SplitCoreParams.sfmgdTail;
  sfmgdTailAlign = (sfmgdTail + 15) / 16 * 16;

  maxLoopInVg2 = TilingData->s1s2BNGS1S2SplitCoreParams.maxLoopInVg2;

  cubeBaseMN = s1CvInner * s2CvInner;

  blockStarts = TilingData->s1s2BNGS1S2BlockNumList.blockStarts;
  prefixNAddr = prefixN;
  actualSeqQlenAddr = actual_seq_qlen;
  actualSeqKvlenAddr = actual_seq_kvlen;
  if constexpr (IS_PSE == ENABLE) {
    uint32_t pseShapeType = TilingData->s1s2BNGS1S2BaseParams.pseShapeType;
    pseInfo.s2Size = s2;
    pseInfo.s1Size = s1;
    pseInfo.gSize = g;
    pseInfo.n2G = n2 * g;
    pseInfo.pseType = TilingData->s1s2BNGS1S2BaseParams.pseType;
    pseInfo.pseShapeType = pseShapeType;
    if (pseShapeType == 2 || pseShapeType == 3 || pseShapeType == 4) {
      pseInfo.pseShapeType = 0;
    } else if (pseShapeType == 5) {
      pseInfo.pseShapeType = 2;
    } else if (pseShapeType == 6) {
      pseInfo.pseShapeType = 3;
    }

    pseInfo.pseAlibiBaseS1 = TilingData->s1s2BNGS1S2BaseParams.pseAlibiBaseS1;
    pseInfo.pseAlibiBaseS2 = TilingData->s1s2BNGS1S2BaseParams.pseAlibiBaseS2;
    pseInfo.qStartIdx = TilingData->s1s2BNGS1S2BaseParams.qStartIdx;
    pseInfo.kvStartIdx = TilingData->s1s2BNGS1S2BaseParams.kvStartIdx;
    pseInfo.pseEncodeType = (pseShapeType == 3 || pseShapeType == 4) ? 0x11 : 0;
    pseInfo.pseBSize = (pseShapeType == 2 || pseShapeType == 4) ? 1 : b;
    pseInfo.pseS1Size = 1024;
    pseInfo.pseS2Size = s2;
    pseInfo.needCast = false;  
  }

  dropBitMode = s2 % 8 == 0;
  keepProb = TilingData->s1s2BNGS1S2BaseParams.keepProb;
  int64_t sfmgOutputSize = b * n2 * g * s1 * 8;
  if constexpr (INPUT_LAYOUT == TND) {
        int64_t seqS2Len = 0;
        seqS2Len = ((__gm__ int64_t *)actual_seq_kvlen)[0];
        dropBitMode = (seqS2Len % 8 == 0);
        for (int64_t i = 0; i + 1 < b; i++) {
            seqS2Len = ((__gm__ int64_t *)actual_seq_kvlen)[i + 1] - ((__gm__ int64_t *)actual_seq_kvlen)[i];
            dropBitMode = (dropBitMode && (seqS2Len % 8 == 0));
        }
        sfmgOutputSize = ((__gm__ int64_t*)actual_seq_qlen)[b - 1] * n2 * g * 8;
    }

  if (TilingData->s1s2BNGS1S2SplitCoreParams.needClearDkDv == 1) {
    // clear dkdv for sparse and TND
    int64_t initKvCoreNum = TilingData->s1s2BNGS1S2SplitCoreParams.initKvCoreNum;
    int64_t initKvFactor = TilingData->s1s2BNGS1S2SplitCoreParams.initKvFactor;
    int64_t initKvFactorTail = TilingData->s1s2BNGS1S2SplitCoreParams.initKvFactorTail;

    int64_t initKvSize = (cBlockIdx == initKvCoreNum - 1) ? initKvFactorTail : initKvFactor;
    if (cBlockIdx < initKvCoreNum) {
        InitOutput<T1>(dkGm[initKvFactor * cBlockIdx], initKvSize, 0);
        InitOutput<T1>(dvGm[initKvFactor * cBlockIdx], initKvSize, 0);
    }

    // clear dq for sparse and TND
    int64_t initQCoreNum = TilingData->s1s2BNGS1S2SplitCoreParams.initQCoreNum;
    int64_t initQFactor = TilingData->s1s2BNGS1S2SplitCoreParams.initQFactor;
    int64_t initQFactorTail = TilingData->s1s2BNGS1S2SplitCoreParams.initQFactorTail;
    int64_t initQSize = (cBlockIdx == initQCoreNum - 1) ? initQFactorTail : initQFactor;
    if (cBlockIdx < initQCoreNum) {
        InitOutput<T1>(dqGm[initQFactor * cBlockIdx], initQSize, 0);
    }
  }

  // idx info
  n2gs1os2o = n2 * g * s1Outer * s2Outer;
  gs1os2o = g * s1Outer * s2Outer;
  s1os2o = s1Outer * s2Outer;

  int64_t maskPreBlockTotal = TilingData->preTilingData.maskPreBlockTotal;
  workspaceAddr = workspace;

  // init workspace address

  int64_t workspaceOffsets = TilingData->preTilingData.dropBeginAddr;  // drop从256K后开始使用
  int64_t dqWs1Size = b * n2 * g * s1 * d;
  if constexpr(INPUT_LAYOUT == TND) {
    dqWs1Size = ((__gm__ int64_t*)actual_seq_qlen)[b - 1] * n2 * g * d;
  }

  int64_t initdqSize = (dqWs1Size + coreNum - 1) / coreNum;
  if constexpr(IS_DROP == ENABLE) {
    if (!dropBitMode) {
      maskWorkSpaceGm.SetGlobalBuffer((__gm__ uint8_t*)workspace + TilingData->preTilingData.dropBeginAddr);
    }
  }

  workspaceOffsets = TilingData->preSfmgTilingData.sfmgPreBeginAddr;
  // sfmg
  sfmgWorkspaceGm.SetGlobalBuffer((__gm__ float*)workspace + workspaceOffsets / sizeof(T2));
  workspaceOffsets =
      (workspaceOffsets + sfmgOutputSize * sizeof(float) + ADDR_ALIGN_SIZE) / ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;

  dqWorkSpaceGm1.SetGlobalBuffer((__gm__ float*)workspace + workspaceOffsets / sizeof(T2));
  InitOutput<float>(dqWorkSpaceGm1[initdqSize * cBlockIdx], initdqSize, 0);   // ws1 清零

  workspaceOffsets =
      (workspaceOffsets + dqWs1Size * sizeof(float) + ADDR_ALIGN_SIZE) / ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;

  // dq-ws2
  dqWorkSpaceGm2.SetGlobalBuffer((__gm__ float*)workspace + workspaceOffsets / sizeof(T2));
  dqWs2Size = s1CvInner * d;
  workspaceOffsets =
      (workspaceOffsets + dqWs2Size * sizeof(float) * coreNum * GM_DOUBLE_BUFFER + ADDR_ALIGN_SIZE) / ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;

  // dk
  dkWsSize = s2CvInner * d;
  dkWorkSpaceGm.SetGlobalBuffer(
    (__gm__ float*)workspace + workspaceOffsets / sizeof(T2) + cBlockIdx * dkWsSize * GM_DOUBLE_BUFFER);
  workspaceOffsets =
      (workspaceOffsets + dkWsSize * sizeof(float) * coreNum * GM_DOUBLE_BUFFER + ADDR_ALIGN_SIZE) / 
      ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;

  int64_t pseInnerAlibiSize = TilingData->s1s2BNGS1S2BaseParams.pseAlibiBaseS1 *
                              TilingData->s1s2BNGS1S2BaseParams.pseAlibiBaseS2 * sizeof(half);
  int64_t pseAlibiOffset =  CeilDiv(pseInnerAlibiSize, 512) * 512;

  // matmal1 and matmal2 workspace size
  // dyv-ws
  matmalWorkspaceSize = s1CvInner * s2CvInner * sizeof(float);
  mm1WorkspaceGm.SetGlobalBuffer(
    (__gm__ T2*)(workspace + workspaceOffsets + cBlockIdx * matmalWorkspaceSize * GM_DOUBLE_BUFFER));
  workspaceOffsets = (workspaceOffsets + coreNum * matmalWorkspaceSize * GM_DOUBLE_BUFFER + ADDR_ALIGN_SIZE) / 
      ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;

  // qk-ws
  mm2WorkspaceGm.SetGlobalBuffer(
    (__gm__ T2*)(workspace + workspaceOffsets + cBlockIdx * matmalWorkspaceSize * GM_DOUBLE_BUFFER));

  // drop workspace offset
  workspaceOffsets = (workspaceOffsets + coreNum * matmalWorkspaceSize * GM_DOUBLE_BUFFER + ADDR_ALIGN_SIZE) /
                     ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;

  // drop-ws
  dropWorkSpaceGm.SetGlobalBuffer((__gm__ T1*)workspace + workspaceOffsets / sizeof(T1));

  // mul workspace offset
  workspaceOffsets = (workspaceOffsets + coreNum * cubeBaseMN * sizeof(half) * GM_DOUBLE_BUFFER + ADDR_ALIGN_SIZE) /
                     ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;

  // mul-ws
  mulWorkSpaceGm.SetGlobalBuffer((__gm__ T1*)workspace + workspaceOffsets / sizeof(T1));

  uint64_t pseAlibiAddr = (workspaceOffsets + coreNum * cubeBaseMN * sizeof(half) * 2 + ADDR_ALIGN_SIZE) /
                           ADDR_ALIGN_SIZE * ADDR_ALIGN_SIZE;
  this->pseAlibiGm.SetGlobalBuffer((__gm__ half*)(workspace + pseAlibiAddr + cBlockIdx * pseAlibiOffset));

  pipe->InitBuffer(ubBuffer, 148 * 1024);
  pipe->InitBuffer(tmpBuffer, 33 * 1024);
  pipe->InitBuffer(vecClc3, 8 * 1024);

  if constexpr (IS_PSE == ENABLE) {
      if (cBlockIdx < coreNum &&
          (TilingData->s1s2BNGS1S2BaseParams.pseType == (uint32_t)PseTypeEnum::PSE_INNER_MUL_ADD_TYPE ||
          TilingData->s1s2BNGS1S2BaseParams.pseType == (uint32_t)PseTypeEnum::PSE_INNER_MUL_ADD_SQRT_TYPE)) {
          LocalTensor<half> pseHelpBuffer = ubBuffer.GetWithOffset<half>(16 * 1024 / sizeof(half), T1Begin);
          PseInnerAlibiCreate<true>(this->pseAlibiGm, pseHelpBuffer, pseInfo);
      }
  }

  if constexpr(IS_DROP == ENABLE) {
    if constexpr(INPUT_LAYOUT != TND) {
      // for compute dropout mask offset
      dropMaskInfo.s1Size = s1;
      dropMaskInfo.s2Size = s2;
    }

    // for compute dropout mask offset
    dropMaskInfo.n2G = n2 * g;
    dropMaskInfo.gSize = g;
    dropMaskInfo.s2Idx = 1;
    dropMaskInfo.s1BaseSize = s1CvInner;

    // for copy and compute in dropout mask
    dropMaskInfo.boolMode = dropBitMode ? false : true;
    dropMaskInfo.keepProb = keepProb;
  }

  SyncAll();  //保证前面的清零完成
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT, 
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::CopyInSoftMaxGrad(
    LocalTensor<T1>& dstTensor, LocalTensor<T1>& dstTensor2, int64_t softmaxGradFrontOffset, uint32_t s1Extend,
    uint32_t dExtend, uint32_t dExtendAlign) {
  int64_t transpse_stride = 0;
  if constexpr (INPUT_LAYOUT == BNGSD) {
    transpse_stride = (d - dExtend) * sizeof(T1);
  } else if constexpr (INPUT_LAYOUT == SBNGD) {
    transpse_stride = (static_cast<int64_t>(b) * n2 * g * d - dExtend) * sizeof(T1);
  } else if constexpr (INPUT_LAYOUT == BSNGD) {
    transpse_stride = (n2 * g * d - dExtend) * sizeof(T1);
  } else if constexpr(INPUT_LAYOUT == TND) {
    transpse_stride = (n2 * g * d - dExtend) * sizeof(T1);
  }

  if (transpse_stride == 0) {
    DataCopy(dstTensor, forwardResGm[softmaxGradFrontOffset], s1Extend * dExtend);
    DataCopy(dstTensor2, dxGm[softmaxGradFrontOffset], s1Extend * dExtend);
  } else {
    DataCopyPad(dstTensor, forwardResGm[softmaxGradFrontOffset],
                {static_cast<uint16_t>(s1Extend), static_cast<uint32_t>(dExtend * sizeof(T1)),
                 static_cast<uint32_t>(transpse_stride), 0, 0},
                {true, 0, static_cast<uint8_t>((dExtendAlign - dExtend)), 0});
    DataCopyPad(dstTensor2, dxGm[softmaxGradFrontOffset],
                {static_cast<uint16_t>(s1Extend), static_cast<uint32_t>(dExtend * sizeof(T1)),
                 static_cast<uint32_t>(transpse_stride), 0, 0},
                {true, 0, static_cast<uint8_t>((dExtendAlign - dExtend)), 0});
  }
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::CalcSoftMaxGrad(
    LocalTensor<float>& sfmgClc3, int64_t aTensorOffset, uint32_t clcS1Len) {
  LocalTensor<float> sfmgClc1 = ubBuffer.GetWithOffset<float>(32 * 1024 / sizeof(T2), 0);
  LocalTensor<float> sfmgClc2 = ubBuffer.GetWithOffset<float>(32 * 1024 / sizeof(T2), 32 * 1024);
  Duplicate<float>(sfmgClc3, 0.0, clcS1Len * 32 / sizeof(float));
  uint32_t s1Loop = (clcS1Len + SOFTMAXGRAD_S1_LEN_I - 1) / SOFTMAXGRAD_S1_LEN_I;

  LocalTensor<T1> vecInBuffer = ubBuffer.GetWithOffset<T1>(16 * 1024 / sizeof(T1), 64 * 1024);
  LocalTensor<T1> vecInBuffer2 = ubBuffer.GetWithOffset<T1>(16 * 1024 / sizeof(T1), 80 * 1024);
  LocalTensor<uint8_t> vecOutBuffer = ubBuffer.GetWithOffset<uint8_t>(32 * 1024 / sizeof(uint8_t), 96 * 1024);
  LocalTensor<T2> softmaxGradTmp = ubBuffer.GetWithOffset<T2>(8 * 1024 / sizeof(T2), 128 * 1024);
  event_t curEventId = EVENT_ID7;

  for (uint32_t i = 0; i < s1Loop; i++) {
    uint32_t s1Extend = (i == clcS1Len - 1 ) ? (clcS1Len - SOFTMAXGRAD_S1_LEN_I * (s1Loop - 1)) : SOFTMAXGRAD_S1_LEN_I;
    int64_t sfmgOffset = 0;
    if constexpr (INPUT_LAYOUT == TND) {
        sfmgOffset = aTensorOffset + i * SOFTMAXGRAD_S1_LEN_I * n2 * g * d;
      } else if constexpr (INPUT_LAYOUT == BNGSD) {
        sfmgOffset = aTensorOffset + i * SOFTMAXGRAD_S1_LEN_I * d;
      } else if constexpr (INPUT_LAYOUT == SBNGD) {
        sfmgOffset = aTensorOffset + i * SOFTMAXGRAD_S1_LEN_I * b * n2 * g * d;
      } else if constexpr (INPUT_LAYOUT == BSNGD) {
        sfmgOffset = aTensorOffset + i * SOFTMAXGRAD_S1_LEN_I * n2 * g * d;
      }

    for (uint32_t sfmgdIdx = 0; sfmgdIdx < sfmgdOuter; sfmgdIdx++) {
      int64_t softmaxGradFrontOffset = sfmgOffset + sfmgdIdx * sfmgdInner;
      uint32_t dExtend = (sfmgdIdx == sfmgdOuter - 1) ? sfmgdTail : sfmgdInner;
      uint32_t dExtendAlign = (sfmgdIdx == sfmgdOuter - 1) ? sfmgdTailAlign : sfmgdInner;
      bool isBasicBlock = (s1Extend % 8 == 0) && (dExtend % 64 == 0);
      uint32_t curIdx = i * sfmgdOuter + sfmgdIdx;

      if (curIdx > 0) {
        WaitFlag<HardEvent::V_MTE2>(curEventId);
      }
      CopyInSoftMaxGrad(vecInBuffer, vecInBuffer2, softmaxGradFrontOffset, s1Extend, dExtend, dExtendAlign);
      SetFlag<HardEvent::MTE2_V>(curEventId);
      WaitFlag<HardEvent::MTE2_V>(curEventId);
      Cast(sfmgClc1, vecInBuffer, RoundMode::CAST_NONE, s1Extend * dExtendAlign);
      Cast(sfmgClc2, vecInBuffer2, RoundMode::CAST_NONE, s1Extend * dExtendAlign);

      if (curIdx < (s1Loop * sfmgdOuter - 1)) {
        SetFlag<HardEvent::V_MTE2>(curEventId);
      }
      pipe_barrier(PIPE_V);
      uint32_t shapeArray[2];
      shapeArray[0] = s1Extend;
      shapeArray[1] = dExtendAlign;
      sfmgClc1.SetShapeInfo(ShapeInfo(2, shapeArray, DataFormat::ND));
      sfmgClc2.SetShapeInfo(ShapeInfo(2, shapeArray, DataFormat::ND));
      uint32_t shapeArray1[2];
      shapeArray1[0] = s1Extend;
      shapeArray1[1] = 32 / sizeof(float);
      softmaxGradTmp.SetShapeInfo(ShapeInfo(2, shapeArray1, DataFormat::ND));

      if (isBasicBlock) {
        SoftmaxGradFront<float, true>(softmaxGradTmp, sfmgClc1, sfmgClc2, vecOutBuffer,
                                      TilingData->softmaxGradTilingData);
      } else {
        SoftmaxGradFront<float, false>(softmaxGradTmp, sfmgClc1, sfmgClc2, vecOutBuffer,
                                      TilingData->softmaxGradTilingData);
      }
      pipe_barrier(PIPE_V);
      Add(sfmgClc3[i * SOFTMAXGRAD_S1_LEN_I * 8], softmaxGradTmp, sfmgClc3[i * SOFTMAXGRAD_S1_LEN_I * 8], 
        s1Extend * 32 / sizeof(float));
    }
  }
  pipe_barrier(PIPE_ALL);
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::CopyInSoftMax(
    LocalTensor<float>& dstTensor, uint32_t s1Extend, uint32_t softMaxOffset) {
  DataCopyPad(dstTensor, softmaxSumGm[softMaxOffset], {1, static_cast<uint16_t>(s1Extend * 32), 0, 0},
              {false, 0, 0, 0});
  DataCopyPad(dstTensor[s1Extend * 32 / sizeof(float)], softmaxMaxGm[softMaxOffset],
              {1, static_cast<uint16_t>(s1Extend * 32), 0, 0}, {false, 0, 0, 0});
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::CalcSoftMax(
    LocalTensor<T2>& dstTensor, LocalTensor<float>& src0Tensor, LocalTensor<float>& src1Tensor, uint32_t s1Extend, uint32_t s2Extend,
    uint32_t s2ExtendAlign, const SoftMaxTiling& tiling) {
  bool isBasicBlock = (s1Extend % 8 == 0) && (s2Extend % 64 == 0);

  if (isBasicBlock) {
    LocalTensor<uint8_t> vecOutBuffer = tmpBuffer.Get<uint8_t>();
    uint32_t shapeArray1[2];
    shapeArray1[0] = s1Extend;
    shapeArray1[1] = s2Extend;
    dstTensor.SetShapeInfo(ShapeInfo(2, shapeArray1, DataFormat::ND));
    src0Tensor.SetShapeInfo(ShapeInfo(2, shapeArray1, DataFormat::ND));
    SimpleSoftMax<T2, false, true>(dstTensor, src1Tensor, src1Tensor[s1Extend * 32 / sizeof(float)], src0Tensor,
                                  vecOutBuffer, tiling);
  } else {
    LocalTensor<T2> vecOutBuffer = tmpBuffer.Get<T2>();
    uint32_t sub_block_count = (s2Extend + cal_repeat_num - 1) / cal_repeat_num;

    for(uint32_t subIdx = 0; subIdx < sub_block_count; subIdx++) {
      uint32_t subMaskCount = (subIdx == sub_block_count - 1) ? (s2Extend - subIdx * cal_repeat_num) : cal_repeat_num;
      Sub(dstTensor[subIdx * cal_repeat_num], src0Tensor[subIdx * cal_repeat_num], src1Tensor[s1Extend * 8],
              subMaskCount, s1Extend,
              {static_cast<uint8_t>(1), static_cast<uint8_t>(1), 0,
              static_cast<uint8_t>(s2ExtendAlign / 8), static_cast<uint8_t>(s2ExtendAlign / 8), 1});
      pipe_barrier(PIPE_V);
      Exp(vecOutBuffer[subIdx * cal_repeat_num], dstTensor[subIdx * cal_repeat_num],
          subMaskCount, s1Extend,
              {static_cast<uint8_t>(1), static_cast<uint8_t>(1),
              static_cast<uint8_t>(s2ExtendAlign / 8), static_cast<uint8_t>(s2ExtendAlign / 8)});
      pipe_barrier(PIPE_V);
      Div(dstTensor[subIdx * cal_repeat_num], vecOutBuffer[subIdx * cal_repeat_num], src1Tensor,
              subMaskCount, s1Extend,
              {static_cast<uint8_t>(1), static_cast<uint8_t>(1), 0,
              static_cast<uint8_t>(s2ExtendAlign / 8), static_cast<uint8_t>(s2ExtendAlign / 8), 1});
      pipe_barrier(PIPE_V);
    }
  }
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::CopyInAttenMaskBool(
    LocalTensor<uint8_t>& dstTensor, int64_t attenMaskOffset, uint32_t s1Extend, uint32_t s2Extend) {
  DataCopyExtParams copyParams{static_cast<uint16_t>(s1Extend), static_cast<uint32_t>(s2Extend * sizeof(uint8_t)),
                               static_cast<uint32_t>((attenMaskDimS2 - s2Extend) * sizeof(uint8_t)), 0, 0};
  DataCopyPad(dstTensor, attenMaskU8Gm[attenMaskOffset], copyParams, {false, 0, 0, 0});
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::CalcAttenMaskBool(
    LocalTensor<T2>& dstTensor, LocalTensor<uint8_t> srcTensor, uint32_t s1Extend, uint32_t s2Extend,
    uint8_t maskType) {
  LocalTensor<uint8_t> tmpUbBuffer = tmpBuffer.Get<uint8_t>();

  T2 scalar;
  if constexpr (IsSameType<T2, float>::value) {
    uint32_t tmp = 0xFF7FFFFF;
    scalar = *((float*)&tmp);
  } else {
    uint16_t tmp = 0xFBFF;
    scalar = *((half*)&tmp);
  }

  SelectWithBytesMaskShapeInfo info;
  info.firstAxis = s1Extend;
  info.srcLastAxis = s2Extend;
  info.maskLastAxis = (s2Extend * sizeof(uint8_t) + 31) / 32 * 32 / sizeof(uint8_t);
  dstTensor.SetSize(info.firstAxis * info.srcLastAxis);
  srcTensor.SetSize(info.firstAxis * info.maskLastAxis);
  if (maskType == 0) {
    SelectWithBytesMask(dstTensor, dstTensor, scalar, srcTensor, tmpUbBuffer, info);
  } else {
    SelectWithBytesMask(dstTensor, scalar, dstTensor, srcTensor, tmpUbBuffer, info);
  }
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT,
    INPUT_LAYOUT>::GetSeqQlenKvlenByBidx(int64_t bIdx, int64_t &actualSeqQlen, int64_t &actualSeqKvlen)
{
    if (unlikely(bIdx == 0)) {
        actualSeqQlen = ((__gm__ int64_t *)actualSeqQlenAddr)[0];
        actualSeqKvlen = ((__gm__ int64_t *)actualSeqKvlenAddr)[0];
    } else {
        actualSeqQlen =
            ((__gm__ int64_t *)actualSeqQlenAddr)[bIdx] - ((__gm__ int64_t *)actualSeqQlenAddr)[bIdx - 1];
        actualSeqKvlen =
            ((__gm__ int64_t *)actualSeqKvlenAddr)[bIdx] - ((__gm__ int64_t *)actualSeqKvlenAddr)[bIdx - 1];
    }
    return;
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::UpdateIndex(){
  s1oDimIdx = 0;
  if (gDimIdx < g - 1) {
    gDimIdx++;
  } else if (s2oDimIdx < s2Outer - 1) {
    gDimIdx = 0;
    s2oDimIdx++;
  } else if (n2DimIdx < n2 - 1) {
    gDimIdx = 0;
    s2oDimIdx = 0;
    n2DimIdx++;
  } else if (bDimIdx < b - 1) {
    gDimIdx = 0;
    s2oDimIdx = 0;
    n2DimIdx = 0;
    bDimIdx++;
    dqOffsetBase += n2 * g * s1Outer;
  }
  dqOffsetOuter = dqOffsetBase + n2DimIdx * g * s1Outer + gDimIdx * s1Outer + s1oDimIdx;
}


template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::CalcIndex(
    int64_t baseIdx, int64_t& s1IdxUp, int64_t& s1IdxDown, bool& isFirst) {
  if constexpr(INPUT_LAYOUT == TND) {
    int64_t actualSeqQlen = 0;
    int64_t actualSeqKvlen = 0;
    if (unlikely(isFirst)) {
      int64_t resbaseIdx = baseIdx;
      for (int64_t bIdx = 0; bIdx < b; bIdx++) {
        GetSeqQlenKvlenByBidx(bIdx, actualSeqQlen, actualSeqKvlen);
        s1Outer = (actualSeqQlen + s1CvInner - 1) / s1CvInner;
        s2Outer = (actualSeqKvlen + s2CvInner - 1) / s2CvInner;
        int64_t totalBaseIdx = n2 * g * s1Outer * s2Outer;
        if (resbaseIdx < totalBaseIdx) {
          bDimIdx = bIdx;
          n2DimIdx = resbaseIdx / (s2Outer * g * s1Outer);
          int64_t n2DimTail = resbaseIdx % (s2Outer * g * s1Outer);
          s2oDimIdx = n2DimTail / (g * s1Outer);
          int64_t s2oDimTail = n2DimTail % (g * s1Outer);
          gDimIdx = s2oDimTail / s1Outer;
          s1oDimIdx = n2DimTail % s1Outer;
          dqOffsetOuter = dqOffsetBase + n2DimIdx * g * s1Outer + gDimIdx * s1Outer + s1oDimIdx;

          UpdateToken(bIdx);

          s1IdxUp = Max((s2oDimIdx * s2CvInner - actualCalcS2Token) / s1CvInner, 0);
          s1IdxDown = CeilDiv(Min(((s2oDimIdx + 1) * s2CvInner + actualCalcS1Token), actualSeqQlen), s1CvInner) - 1;
          if (sparseMode == 6) {
            s1IdxUp = s2oDimIdx * s2CvInner < ((__gm__ int64_t*)prefixNAddr)[bIdx] ? 0 : s1IdxUp;
          }
          s1CvTail = actualSeqQlen - (s1Outer - 1) * s1CvInner;
          s2CvTail = actualSeqKvlen - (s2Outer - 1) * s2CvInner;
          break;
        } else {
          dqOffsetBase += n2 * g * s1Outer;
          resbaseIdx -= totalBaseIdx;
        }
      }
      isFirst = false;
    } else {
      GetSeqQlenKvlenByBidx(bDimIdx, actualSeqQlen, actualSeqKvlen);
      s1Outer = (actualSeqQlen + s1CvInner - 1) / s1CvInner;
      s2Outer = (actualSeqKvlen + s2CvInner - 1) / s2CvInner;
      UpdateToken(bDimIdx);
      s1IdxUp = Max((s2oDimIdx * s2CvInner - actualCalcS2Token) / s1CvInner, 0);
      s1IdxDown = CeilDiv(Min(((s2oDimIdx + 1) * s2CvInner + actualCalcS1Token), actualSeqQlen), s1CvInner) - 1;
      if (sparseMode == 6) {
        s1IdxUp = s2oDimIdx * s2CvInner < ((__gm__ int64_t*)prefixNAddr)[bDimIdx] ? 0 : s1IdxUp;
      }
      s1CvTail = actualSeqQlen - (s1Outer - 1) * s1CvInner;
      s2CvTail = actualSeqKvlen - (s2Outer - 1) * s2CvInner;
    }
  } else {
    bDimIdx = baseIdx / (n2 * s2Outer * g * s1Outer);
    int64_t bDimTail = baseIdx % (n2 * s2Outer * g * s1Outer);
    n2DimIdx = bDimTail / (s2Outer * g * s1Outer);
    int64_t n2DimTail = baseIdx % (s2Outer * g * s1Outer);
    s2oDimIdx = n2DimTail / (g * s1Outer);
    int64_t s2oDimTail = n2DimTail % (g * s1Outer);
    gDimIdx = s2oDimTail / s1Outer;
    s1oDimIdx = s2oDimTail % s1Outer;

    s1IdxUp = Max((s2oDimIdx * s2CvInner - actualCalcS2Token) / s1CvInner, 0);
    s1IdxDown = CeilDiv(Min(((s2oDimIdx + 1) * s2CvInner + actualCalcS1Token), s1), s1CvInner) - 1;
    if (sparseMode == 5 || sparseMode == 6) {  // prefix场景
      s1IdxUp = s2oDimIdx * s2CvInner < ((__gm__ int64_t*)prefixNAddr)[bDimIdx] ? 0 : s1IdxUp;
    }
    dqOffsetOuter = ((bDimIdx * n2 + n2DimIdx) * g + gDimIdx) * s1Outer + s1oDimIdx;
  }
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline bool FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::CalcValidBlock(
    int64_t& baseIdx, int64_t& startVid2, int64_t endIdx, SplitParams& dbParam, bool& isFirst) {
  if (baseIdx >= endIdx) {
    if (vId2 >= startVid2) {
      dbParam.blockId = -1;  // 没有数据需要处理
    }
    if (vId2 == (startVid2 - 1)) {
      dbParam.isLastInGroup = true;
    }
    return true;
  }
  int64_t s1IdxUp = 0;
  int64_t s1IdxDown = 0;
  CalcIndex(baseIdx, s1IdxUp, s1IdxDown, isFirst);
  // 当前s1方向没有有效基本块或者起始位置在preToken下方，跳过当前s1
  if (s1IdxDown < s1IdxUp || s1oDimIdx > s1IdxDown) {
    baseIdx += (s1Outer - s1oDimIdx);
    if constexpr(INPUT_LAYOUT == TND) {
      UpdateIndex();
    }

    return false;
  }
  // 起始在nextToken上方，跳到第一个有效块
  if (s1oDimIdx < s1IdxUp) {
    baseIdx += s1IdxUp - s1oDimIdx;
    dqOffsetOuter += s1IdxUp - s1oDimIdx;
    s1oDimIdx = s1IdxUp;
  }

  int64_t validNum = s1IdxDown - s1oDimIdx + 1;
  if (vId2 >= startVid2 && vId2 - startVid2 < validNum) {
    dbParam.blockId = baseIdx + vId2 - startVid2;
    dbParam.bIdx = bDimIdx;
    dbParam.n2Idx = n2DimIdx;
    dbParam.s2oIdx = s2oDimIdx;
    dbParam.gIdx = gDimIdx;
    dbParam.s1oIdx = s1oDimIdx + vId2 - startVid2;
    dbParam.s1CvExtend = (dbParam.s1oIdx == s1Outer - 1) ? s1CvTail : s1CvInner;
    dbParam.s2CvExtend = (dbParam.s2oIdx == s2Outer - 1) ? s2CvTail : s2CvInner;
    dbParam.s1CvExtendAlign = (dbParam.s1CvExtend + 15) / 16 * 16;
    dbParam.s2CvExtendAlign = (dbParam.s2CvExtend + 15) / 16 * 16;
    dbParam.dqWs2 = vId2;  // 标识写第几块workspace，先初始化成当前核的位置
    dbParam.dqWs1 = vId2;
    for (int64_t i = 0; i < startVid2; i++) {
      // dq索引索引和前面核相同时，dq需要累加到别的核ws2上，ws1无数据
      if (dqOffsetOuter + vId2 - startVid2 == dqFlag[i]) {
        dbParam.dqWs2 = i;
        dbParam.dqWs1 = -1;
        break;
      }
    }

    // 计算s2方向的最后一个有效块
    int64_t sparseS2IdxLast = ((dbParam.s1oIdx + 1) * s1CvInner + actualCalcS2Token + s2CvInner - 1) / s2CvInner - 1;
    if (sparseMode == 5 || sparseMode == 6) {
      int64_t curPrefix = ((__gm__ int64_t*)prefixNAddr)[dbParam.bIdx];
      int64_t prefixS2IdxLast = (curPrefix + s2CvInner - 1) / s2CvInner - 1;
      sparseS2IdxLast = sparseS2IdxLast < prefixS2IdxLast ? prefixS2IdxLast : sparseS2IdxLast;
    }
    sparseS2IdxLast = Min(sparseS2IdxLast, s2Outer - 1);
    // 组内的S1上的最后一块，或者是最有一个有效块
    dbParam.isLastInS1 = (dbParam.blockId + g * s1Outer >= endIdx || dbParam.s2oIdx == sparseS2IdxLast) ? true : false;
    dbParam.isFirstInS2 = (dbParam.s1oIdx == s1IdxUp && gDimIdx == 0) ? true : false;
    dbParam.isLastInS2 = (dbParam.s1oIdx == s1IdxDown && gDimIdx == g - 1) ? true : false;
    dbParam.fakeMsg = (vId2 == startVid2 || vId1 == 0) ? false : true;   //qk dyv是否为假消息
    if (dbParam.fakeMsg) {
      dbParam.skipCnt = 0;
    } else {
      dbParam.skipCnt = Min(validNum - (vId2 - startVid2), vg2VecNum - vId2);
      dbParam.skipCnt = Min(dbParam.skipCnt, vg1VecNum - vId1);
      dbParam.skipCnt -= 1;
    }
  }
  // 刷新isLastInS1
  if (vId2 < startVid2 && dbParam.dqWs1 != -1 && dbParam.isLastInS1 == false) {
    for (int64_t i = startVid2; i < startVid2 + validNum; i++) {
      if (i >= vg2VecNum) {
        break;
      }
      if (dqOffsetOuter + i - startVid2 == dqFlag[vId2]) {
        int64_t sparseS2IdxLast =((s1oDimIdx + i - startVid2 + 1) * s1CvInner + actualCalcS2Token + s2CvInner - 1) / s2CvInner - 1;
        if (sparseMode == 5 || sparseMode == 6) {
          int64_t curPrefix = ((__gm__ int64_t*)prefixNAddr)[bDimIdx];
          int64_t prefixS2IdxLast = (curPrefix + s2CvInner - 1) / s2CvInner - 1;
          sparseS2IdxLast = sparseS2IdxLast < prefixS2IdxLast ? prefixS2IdxLast : sparseS2IdxLast;
        }
        sparseS2IdxLast = Min(sparseS2IdxLast, s2Outer - 1);
        if (baseIdx + i - startVid2 + g * s1Outer >= endIdx || s2oDimIdx == sparseS2IdxLast) {
          dbParam.isLastInS1 = true;
        }
      }
    }
  }

  if (vg2VecNum - startVid2 <= validNum) {
    baseIdx = baseIdx + vg2VecNum - startVid2;
    if (vId2 == (vg2VecNum - 1)) {
      dbParam.isLastInGroup = true;
    }

    if constexpr(INPUT_LAYOUT == TND) {
      if ((s1oDimIdx + vg2VecNum - startVid2) < s1Outer) {
        s1oDimIdx = s1oDimIdx + vg2VecNum - startVid2;
        dqOffsetOuter = dqOffsetBase + n2DimIdx * g * s1Outer + gDimIdx * s1Outer + s1oDimIdx;
      } else {
        UpdateIndex();
      }
    }
    startVid2 = 0;

    return true;
  } else {
    for (int64_t i = startVid2; i < startVid2 + validNum; i++) {
      dqFlag[i] = dqOffsetOuter + i - startVid2;
    }
    baseIdx += (s1Outer - s1oDimIdx);
    startVid2 += validNum;

    if constexpr(INPUT_LAYOUT == TND) {
      UpdateIndex();
    }

    return false;
  }
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::SendMM1(
    SplitParams& dbParam) {
  int64_t mmOutOffset = dbParam.taskId % 2 * matmalWorkspaceSize / sizeof(T2);
  int64_t mOrgShape = 0;
  int64_t nOrgShape = s2;
  int64_t Ka = 0;
  int64_t Kb = 0;
  int64_t Kc = dbParam.s2CvExtendAlign;
  int64_t aGap = 0;
  if constexpr (INPUT_LAYOUT == TND) {
        UpdateToken(dbParam.bIdx);
        GetSeqQlenKvlenByBidx(dbParam.bIdx, dbParam.actualS1Len, dbParam.actualS2Len);
        dbParam.aTensorOffsetCv = 0;
        dbParam.bTensorOffsetCv = 0;
        if (dbParam.bIdx > 0) {
          dbParam.aTensorOffsetCv = ((__gm__ int64_t *)actualSeqQlenAddr)[dbParam.bIdx - 1] * n2 * g * d;
          dbParam.bTensorOffsetCv  = ((__gm__ int64_t *)actualSeqKvlenAddr)[dbParam.bIdx - 1] * n2 * d;
        }
        dbParam.aTensorOffsetCv +=
            ((dbParam.s1oIdx * s1CvInner * n2 + dbParam.n2Idx) * g + dbParam.gIdx) * d;
        dbParam.bTensorOffsetCv += (dbParam.s2oIdx * s2CvInner * n2 + dbParam.n2Idx) * d;
        aGap = s1CvInner * n2 * g * d;
        mOrgShape = dbParam.actualS1Len;
        nOrgShape = dbParam.actualS2Len;
        Ka = n2 * g * d;
        Kb = n2 * d;
        s1Outer = (dbParam.actualS1Len + s1CvInner - 1) / s1CvInner;
  } else {
      mOrgShape = s1;
      if constexpr (INPUT_LAYOUT == BNGSD) {
          dbParam.aTensorOffsetCv = 
              (((dbParam.bIdx * n2 + dbParam.n2Idx) * g + dbParam.gIdx) * s1 + dbParam.s1oIdx * s1CvInner) * d;
          dbParam.bTensorOffsetCv = ((dbParam.bIdx * n2 + dbParam.n2Idx) * s2 + dbParam.s2oIdx * s2CvInner) * d;
          Ka = d;
          Kb = d;
          aGap = s1CvInner * d;
      } else if constexpr (INPUT_LAYOUT == SBNGD) {
          dbParam.aTensorOffsetCv =
              ((((dbParam.s1oIdx * s1CvInner) * b + dbParam.bIdx) * n2 + dbParam.n2Idx) * g + dbParam.gIdx) * d;
          dbParam.bTensorOffsetCv = ((dbParam.s2oIdx * s2CvInner * b + dbParam.bIdx) * n2 + dbParam.n2Idx) * d;
          Ka = b * n2 * g * d;
          Kb = b * n2 * d;
          aGap = s1CvInner * b * n2 * g * d;
      } else if constexpr (INPUT_LAYOUT == BSNGD) {
          dbParam.aTensorOffsetCv =
              (((dbParam.bIdx * s1 + dbParam.s1oIdx * s1CvInner) * n2 + dbParam.n2Idx) * g + dbParam.gIdx) * d;
          dbParam.bTensorOffsetCv = ((dbParam.bIdx * s2 + dbParam.s2oIdx * s2CvInner) * n2 + dbParam.n2Idx) * d;
          Ka = n2 * g * d;
          Kb = n2 * d;
          aGap = s1CvInner * n2 * g * d;
      }
  }
  if constexpr (MM_OUT_FORMAT == CubeFormat::NZ) {
      mOrgShape = dbParam.s1CvExtend;
  }

  auto mmQkMsgBody = mmQk.AllocMessage();
  auto mmDyvMsgBody = mmDyv.AllocMessage();
  if (dbParam.fakeMsg) {  // 发假消息
    dbParam.mmQkId = mmQk.PostFakeMsg(mmQkMsgBody);
    dbParam.mmDyvId = mmDyv.PostFakeMsg(mmDyvMsgBody);
  } else {
    // mmQK
    CubeGroupMsgHead msgHead;
    msgHead.msgState = CubeMsgState::VALID;
    msgHead.aivID = cBlockIdx;

    CubeMsgBody mmMsg;
    mmMsg.head = msgHead;
    mmMsg.funcID = static_cast<uint8_t>(FuncId::MM_NORMAL);
    mmMsg.skipCnt= dbParam.skipCnt;
    mmMsg.isTransA = false;
    mmMsg.isTransB = true;
    mmMsg.isAtomic = false;
    mmMsg.isLast = false;
    mmMsg.aAddr = reinterpret_cast<uint64_t>(queryGm[dbParam.aTensorOffsetCv].GetPhyAddr());
    mmMsg.bAddr = reinterpret_cast<uint64_t>(keyGm[dbParam.bTensorOffsetCv].GetPhyAddr());
    mmMsg.cAddr = reinterpret_cast<uint64_t>(mm2WorkspaceGm[mmOutOffset].GetPhyAddr());
    mmMsg.aGap = aGap;  
    mmMsg.bGap = 0;  // B矩阵复用
    mmMsg.cGap = cubeBaseMN * GM_DOUBLE_BUFFER;
    mmMsg.mOrgShape = mOrgShape;
    mmMsg.nOrgShape = nOrgShape;
    mmMsg.kaOrgShape = Ka;
    mmMsg.kbOrgShape = Kb;
    mmMsg.kcOrgShape = Kc;
    mmMsg.tailM = dbParam.s1CvExtend;
    mmMsg.tailN = dbParam.s2CvExtend;
    mmMsg.tailK = d;
    mmMsg.enPartialSum = false;

    mmMsg.lastTailM = dbParam.s1CvExtend;
    if (dbParam.s1oIdx + dbParam.skipCnt + 1 == s1Outer) {
      mmMsg.lastTailM = mOrgShape - (s1Outer - 1) * s1CvInner;
    }

    dbParam.mmQkId = mmQk.PostMessage(mmQkMsgBody, mmMsg);

    // mmDyv
    mmMsg.aAddr = reinterpret_cast<uint64_t>(dxGm[dbParam.aTensorOffsetCv].GetPhyAddr());
    mmMsg.bAddr = reinterpret_cast<uint64_t>(valueGm[dbParam.bTensorOffsetCv].GetPhyAddr());
    mmMsg.cAddr = reinterpret_cast<uint64_t>(mm1WorkspaceGm[mmOutOffset].GetPhyAddr());

    dbParam.mmDyvId = mmDyv.PostMessage(mmDyvMsgBody, mmMsg);
  }
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::SendMMDqkv(
    SplitParams& dbParam) {
  int64_t dqOffset = dbParam.taskId % 2 * dqWs2Size * coreNum + vg2VecNum * vg2Id * dqWs2Size + dbParam.dqWs2 * dqWs2Size;
  int64_t dkOffset = (dbParam.taskId % 2) * dkWsSize;
  int64_t dvOffset = 0;
  if constexpr(INPUT_LAYOUT == TND) {
    UpdateToken(dbParam.bIdx);
    if (dbParam.bIdx > 0) {
    	dvOffset = ((__gm__ int64_t *)actualSeqKvlenAddr)[dbParam.bIdx - 1] * n2 * d;
    }
    dvOffset += (dbParam.s2oIdx * s2CvInner * n2 + dbParam.n2Idx) * d;
  } else {
    if constexpr (INPUT_LAYOUT == BNGSD) {
      dvOffset = ((dbParam.bIdx * n2 + dbParam.n2Idx) * s2 + dbParam.s2oIdx * s2CvInner) * d;
    } else if constexpr (INPUT_LAYOUT == SBNGD) {
      dvOffset = ((dbParam.s2oIdx * s2CvInner * b + dbParam.bIdx) * n2 + dbParam.n2Idx) * d;
    } else if constexpr (INPUT_LAYOUT == BSNGD) {
      dvOffset = ((dbParam.bIdx * s2 + dbParam.s2oIdx * s2CvInner) * n2 + dbParam.n2Idx) * d;
    }
  }

  // mmDqkv orgShape
  int64_t mOrgShape = s1;
  int64_t nOrgShape = 0;
  int64_t ka = dbParam.s2CvExtendAlign;
  int64_t kb = 0;
  int64_t kc = d;
  int64_t mmDkKb = s1;
  int64_t mmDkNOrgShape = 0;
  if constexpr (MM_OUT_FORMAT == CubeFormat::NZ) {
      mOrgShape = dbParam.s1CvExtendAlign;
  }
  if constexpr (INPUT_LAYOUT == BNGSD) {
      nOrgShape = d;
      kb = ka;
      mmDkNOrgShape = d;
  } else if constexpr (INPUT_LAYOUT == SBNGD) {
      nOrgShape = b * n2 * d;
      kb = s2;
      mmDkNOrgShape = b * n2 * g * d;
  } else if constexpr (INPUT_LAYOUT == BSNGD) {
      nOrgShape = n2 * d;
      kb = s2;
      mmDkNOrgShape = n2 * g * d;
  } else if constexpr (INPUT_LAYOUT == TND) {
      mOrgShape = dbParam.actualS1Len;
      nOrgShape = n2 * d;
      kb = dbParam.actualS2Len;
      mmDkKb = dbParam.actualS1Len;
      mmDkNOrgShape = n2 * g * d;
  }
  int64_t mmDqkvATensorOffset = (dbParam.taskId % 2) * coreNum * cubeBaseMN + cBlockIdx * cubeBaseMN;
  event_t eventIdMTE3TOS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
  SetFlag<HardEvent::MTE3_S>(eventIdMTE3TOS);
  WaitFlag<HardEvent::MTE3_S>(eventIdMTE3TOS);
  CubeGroupMsgHead msgHead;
  msgHead.msgState = CubeMsgState::VALID;
  msgHead.aivID = cBlockIdx;

  // mmDq mmMsg
  CubeMsgBody mmMsg;
  mmMsg.head = msgHead;
  mmMsg.funcID = static_cast<uint8_t>(FuncId::MM_DQ);
  mmMsg.skipCnt = 0;
  mmMsg.isTransA = false;
  mmMsg.isTransB = false;
  mmMsg.isAtomic = dbParam.dqWs1 == -1 ? true : false;
  mmMsg.isLast = dbParam.isLastInGroup;
  mmMsg.aAddr = reinterpret_cast<uint64_t>(mulWorkSpaceGm[mmDqkvATensorOffset].GetPhyAddr());
  mmMsg.bAddr = reinterpret_cast<uint64_t>(keyGm[dbParam.bTensorOffsetCv].GetPhyAddr());
  mmMsg.cAddr = reinterpret_cast<uint64_t>(dqWorkSpaceGm2[dqOffset].GetPhyAddr());
  mmMsg.aGap = 0; // no skip, invalid
  mmMsg.bGap = 0; // no skip, invalid
  mmMsg.cGap = 0;  // no skip, invalid
  mmMsg.mOrgShape = mOrgShape;
  mmMsg.nOrgShape = nOrgShape;
  mmMsg.tailM = static_cast<int32_t>(dbParam.s1CvExtend);
  mmMsg.tailN = -1;
  mmMsg.tailK = static_cast<int32_t>(dbParam.s2CvExtend);
  mmMsg.kaOrgShape = ka;
  mmMsg.kbOrgShape = kb;
  mmMsg.kcOrgShape = kc;
  mmMsg.enPartialSum = false;

  auto mmDqMsg= mmDq.AllocMessage();
  dbParam.mmDqId = mmDq.PostMessage(mmDqMsg, mmMsg);

  // mmDk mmMsg update
  mmMsg.funcID = static_cast<uint8_t>(FuncId::MM_L0CADD);

  mmMsg.isTransA = true;
  mmMsg.isTransB = false;
  mmMsg.isAtomic = false;
  mmMsg.isLast = dbParam.isLastInS2; // copy l0c to ws
  mmMsg.aAddr = reinterpret_cast<uint64_t>(mulWorkSpaceGm[mmDqkvATensorOffset].GetPhyAddr());
  mmMsg.bAddr = reinterpret_cast<uint64_t>(queryGm[dbParam.aTensorOffsetCv].GetPhyAddr());
  mmMsg.cAddr = reinterpret_cast<uint64_t>(dkWorkSpaceGm[dkOffset].GetPhyAddr());
  mmMsg.mOrgShape = ka;
  mmMsg.nOrgShape = mmDkNOrgShape;
  mmMsg.kaOrgShape = mmDkKb;
  mmMsg.kbOrgShape = mmDkKb;
  mmMsg.kcOrgShape = kc;
  mmMsg.tailM = dbParam.s2CvExtend;
  mmMsg.tailN = -1;
  mmMsg.tailK = dbParam.s1CvExtend;
  mmMsg.enPartialSum = dbParam.isFirstInS2 ? false : true; // firstInS2 l0c 不累加，直接覆盖

  auto mmDkMsg= mmDk.AllocMessage();
  dbParam.mmDkId = mmDk.PostMessage(mmDkMsg, mmMsg);

  // mmDv mmMsg update
  mmMsg.aAddr = reinterpret_cast<uint64_t>(dropWorkSpaceGm[mmDqkvATensorOffset].GetPhyAddr());
  mmMsg.bAddr = reinterpret_cast<uint64_t>(dxGm[dbParam.aTensorOffsetCv].GetPhyAddr());
  mmMsg.cAddr = reinterpret_cast<uint64_t>(dvGm[dvOffset].GetPhyAddr());
  mmMsg.kcOrgShape = nOrgShape;

  auto mmDvMsg= mmDv.AllocMessage();
  dbParam.mmDvId = mmDv.PostMessage(mmDvMsg, mmMsg);
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::VectorDk(
    SplitParams& dbParam) {
  int64_t dkInOffset = (dbParam.taskId % 2) * dkWsSize;
  int64_t dkOutOffset = 0;
  uint32_t dstStride = 0;
  int64_t dkComputeSize = dbParam.s2CvExtend * d;
  if constexpr(INPUT_LAYOUT == TND) {
    UpdateToken(dbParam.bIdx);
    if (dbParam.bIdx > 0) {
    	dkOutOffset = ((__gm__ int64_t *)actualSeqKvlenAddr)[dbParam.bIdx - 1] * n2 * d;
    }
    dkOutOffset += (dbParam.s2oIdx * s2CvInner * n2 + dbParam.n2Idx) * d;
    dstStride = static_cast<uint32_t>((n2 * d - d) * sizeof(T1));
  } else {
    if constexpr (INPUT_LAYOUT == BNGSD) {
      dkOutOffset = ((dbParam.bIdx * n2 + dbParam.n2Idx) * s2 + dbParam.s2oIdx * s2CvInner) * d;
      dstStride = 0;
    } else if constexpr (INPUT_LAYOUT == SBNGD) {
      dkOutOffset = ((dbParam.s2oIdx * s2CvInner * b + dbParam.bIdx) * n2 + dbParam.n2Idx) * d;
      dstStride = static_cast<uint32_t>((b * n2 * d - d) * sizeof(T1));
    } else if constexpr (INPUT_LAYOUT == BSNGD) {
      dkOutOffset = ((dbParam.bIdx * s2 + dbParam.s2oIdx * s2CvInner) * n2 + dbParam.n2Idx) * d;
      dstStride = static_cast<uint32_t>((n2 * d - d) * sizeof(T1));
    }
  }
  LocalTensor<float> dkRes = ubBuffer.GetWithOffset<float>((dkComputeSize + 15) / 16 * 16, 0);
  LocalTensor<T1> dkResCast = ubBuffer.GetWithOffset<T1>((dkComputeSize + 15) / 16 * 16, 0);
  pipe_barrier(PIPE_ALL);
  DataCopy(dkRes, dkWorkSpaceGm[dkInOffset], dkComputeSize); // dataSize(fp32) align 32B
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
  Muls(dkRes, dkRes, (float)TilingData->s1s2BNGS1S2BaseParams.scaleValue, dkComputeSize);
  pipe_barrier(PIPE_V);
  Cast(dkResCast, dkRes, RoundMode::CAST_ROUND, dkComputeSize);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
  DataCopyExtParams copyParams{static_cast<uint16_t>(dbParam.s2CvExtend), static_cast<uint32_t>(d * sizeof(T1)),
                               0, dstStride, 0};
  DataCopyPad(dkGm[dkOutOffset], dkResCast, copyParams);
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::VectorDq(
    SplitParams& dbParam) {
  if (dbParam.dqWs1 == -1) {
    return;
  }
  // Dq从ws2写到ws1
  int64_t dqOffset = dbParam.taskId % 2 * dqWs2Size * coreNum + vg2VecNum * vg2Id * dqWs2Size + dbParam.dqWs2 * dqWs2Size;
  int64_t dqWs1Offset = 0;
  int64_t dqOutOffset = 0;
  uint32_t dstStride = 0;
  if constexpr(INPUT_LAYOUT == TND) {
    UpdateToken(dbParam.bIdx);
    if (dbParam.bIdx > 0) {
    	dqOutOffset = ((__gm__ int64_t *)actualSeqQlenAddr)[dbParam.bIdx - 1] * n2 * g * d;
    }
    dqWs1Offset = dqOutOffset;
    dqOutOffset += ((dbParam.s1oIdx * s1CvInner * n2 + dbParam.n2Idx) * g + dbParam.gIdx) * d;
    dstStride = static_cast<uint32_t>((n2 * g * d - d) * sizeof(T1));
    dqWs1Offset += ((dbParam.n2Idx * g + dbParam.gIdx) * dbParam.actualS1Len + dbParam.s1oIdx * s1CvInner) * d;
  } else {
    dqWs1Offset = (((dbParam.bIdx * n2 + dbParam.n2Idx) * g + dbParam.gIdx) * s1 + dbParam.s1oIdx * s1CvInner) * d;
    if constexpr (INPUT_LAYOUT == BNGSD) {
      dqOutOffset = (((dbParam.bIdx * n2 + dbParam.n2Idx) * g + dbParam.gIdx) * s1 + dbParam.s1oIdx * s1CvInner) * d;
      dstStride = 0;
    } else if constexpr (INPUT_LAYOUT == SBNGD) {
      dqOutOffset = (((dbParam.s1oIdx * s1CvInner * b + dbParam.bIdx) * n2 + dbParam.n2Idx) * g + dbParam.gIdx) * d;
      dstStride = static_cast<uint32_t>((b * n2 * g * d - d) * sizeof(T1));
    } else if constexpr (INPUT_LAYOUT == BSNGD) {
      dqOutOffset = (((dbParam.bIdx * s1 + dbParam.s1oIdx * s1CvInner) * n2 + dbParam.n2Idx) * g + dbParam.gIdx) * d;
      dstStride = static_cast<uint32_t>((n2 * g * d - d) * sizeof(T1));
    }
  }
  pipe_barrier(PIPE_ALL);
  int64_t s1Size = DQ_VEC_CALC_SIZE / sizeof(float) / d;
  int64_t calcSize = s1Size * d;
  int64_t dqLoop = (dbParam.s1CvExtend + s1Size - 1) / s1Size;
  LocalTensor<float> dqRes = ubBuffer.GetWithOffset<float>((calcSize + 15) / 16 * 16, 0);
  LocalTensor<T1> dqResCast = ubBuffer.GetWithOffset<T1>((calcSize + 15) / 16 * 16, 0);
  int64_t actualS1Size = dbParam.s1CvExtend * d;
  for (int32_t i = 0; i < dqLoop; i++) {
    int64_t realCalcSize = i < (dqLoop - 1)? calcSize : (actualS1Size - calcSize * i);
    if (i > 0) {
      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    }
    DataCopy(dqRes, dqWorkSpaceGm2[dqOffset + i * calcSize], realCalcSize);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
    SetAtomicAdd<float>();
    DataCopy(dqWorkSpaceGm1[dqWs1Offset + i * calcSize], dqRes, realCalcSize);
    SetAtomicNone();
    if (i < dqLoop -1) {
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    }
  }
  if (dbParam.isLastInS1) {
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    for (int32_t i = 0; i < dqLoop; i++) {
      int64_t realCalcSize = i < (dqLoop - 1) ? calcSize : (actualS1Size - calcSize * i);
      if (i > 0) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
      }
      DataCopy(dqRes, dqWorkSpaceGm1[dqWs1Offset + i * calcSize], realCalcSize);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
      Muls(dqRes, dqRes, (float)TilingData->s1s2BNGS1S2BaseParams.scaleValue, realCalcSize);
      pipe_barrier(PIPE_V);
      Cast(dqResCast, dqRes, RoundMode::CAST_ROUND, realCalcSize);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
      DataCopyExtParams copyParams{static_cast<uint16_t>(realCalcSize / d), static_cast<uint32_t>(d * sizeof(T1)),
                                  0, dstStride, 0};
      int64_t outOffset = 0;
      if constexpr(INPUT_LAYOUT == TND) {
        outOffset = dqOutOffset + i * s1Size * n2 * g * d;
      } else if constexpr (INPUT_LAYOUT == BNGSD) {
        outOffset = dqOutOffset + i * s1Size * d;
      } else if constexpr (INPUT_LAYOUT == SBNGD) {
        outOffset = dqOutOffset + i * s1Size * b * n2 * g * d;
      } else if constexpr (INPUT_LAYOUT == BSNGD) {
        outOffset = dqOutOffset + i * s1Size * n2 * g * d;
      }

      DataCopyPad(dqGm[outOffset], dqResCast, copyParams);
      if (i < dqLoop -1) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
      }
    }
  }
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::Process() {
  if ASCEND_IS_AIC {
    return;
  }
  if (vg2Id >= vg2Size) {
    if (vg1Id < vg1Size) {
      auto msg1 = mmQk.AllocMessage();
      auto msg2 = mmDyv.AllocMessage();
      mmQk.SetQuit(msg1);
      mmDyv.SetQuit(msg2);
    }
    return;
  }
  int64_t startOffset = vg2Id * vg2VecNum * 512;
  GM_ADDR startAddr = workspaceAddr + CUBEGROUPDESC_WORKSPACE_SIZE;
  GroupBarrier<PipeMode::MTE3_MODE> dqvBar(startAddr + startOffset, vg2VecNum, vg2VecNum);
  uint32_t PreEvtId = (vg2Id == 0) ? (vg2Size - 1) : (vg2Id - 1);
  startOffset = (vg2Size * vg2VecNum + PreEvtId * vg2VecNum) * 512;
  GroupBarrier<PipeMode::MTE3_MODE> dqvBarPre(startAddr + startOffset, vg2VecNum, vg2VecNum);
  startOffset = (vg2Size * vg2VecNum + vg2Id * vg2VecNum) * 512;
  GroupBarrier<PipeMode::MTE3_MODE> dqvBarNext(startAddr + startOffset, vg2VecNum, vg2VecNum);

  SplitParams dbParams[3];
  int64_t taskId = 0;
  int64_t blockStartIdx = blockStarts[vg2Id];
  bool isQuit = false;
  bool isFirst = true;

  while (taskId < (maxLoopInVg2 + 2)) {
    bool isFinish = false;
    int64_t startVid2 = 0;
    while (!isFinish) {
      isFinish = CalcValidBlock(blockStartIdx, startVid2, blockStarts[vg2Id + 1], dbParams[taskId % 3], isFirst);
    }
    dbParams[taskId % 3].taskId = taskId;
    dbParams[taskId % 3].isQuit = isQuit;

    if (taskId > 0 && dbParams[(taskId - 1) % 3].blockId != -1) {
      mmQk.Wait<true>(dbParams[(taskId - 1) % 3].mmQkId);
      mmDyv.Wait<true>(dbParams[(taskId - 1) % 3].mmDyvId);
    }
    if (dbParams[taskId % 3].blockId != -1) {
      SendMM1(dbParams[taskId % 3]);
    } else if (!dbParams[taskId % 3].isQuit) {
      auto msg1 = mmQk.AllocMessage();
      auto msg2 = mmDyv.AllocMessage();
      mmQk.SetQuit(msg1);
      mmDyv.SetQuit(msg2);
      isQuit = true;
    }

    if (taskId > 0) {
      if (dbParams[(taskId - 1) % 3].blockId != -1) {
        VectorCompute(dbParams[(taskId - 1) % 3]);
        SendMMDqkv(dbParams[(taskId - 1) % 3]);
      } else if (!dbParams[(taskId - 1) % 3].isQuit) {
        auto msg11 = mmDq.AllocMessage();
        auto msg21 = mmDk.AllocMessage();
        auto msg3 = mmDv.AllocMessage();
        mmDq.SetQuit(msg11);
        mmDk.SetQuit(msg21);
        mmDv.SetQuit(msg3);
      }
    }

    if (taskId > 1) {
      if (dbParams[(taskId - 2) % 3].blockId != -1) {
        mmDv.Wait<true>(dbParams[(taskId - 2) % 3].mmDvId);
        mmDk.Wait<true>(dbParams[(taskId - 2) % 3].mmDkId);
        if (dbParams[(taskId - 2) % 3].isLastInS2) {
          VectorDk(dbParams[(taskId - 2) % 3]);
        }
        mmDq.Wait<true>(dbParams[(taskId - 2) % 3].mmDqId);
      }

      // 通知本组的所有vector核：当前核的mm_dp已经完成
      dqvBar.Arrive(vg2Id);
    
      // 等待本组的所有mm_dp完成
      dqvBar.Wait(vg2Id);

      // 等待前一组的所有dq后处理完成, 第一组的第一次不用等待
      if (vg2Id != 0 || taskId - 2 != 0) {
        dqvBarPre.Wait(vg2Id);
      }
      if (dbParams[(taskId - 2) % 3].blockId != -1) {
        VectorDq(dbParams[(taskId - 2) % 3]);
      }
      // 通知下一组dq后处理已完成,最后一组最后一次不发
      if (vg2Id != vg2Size - 1 || taskId != maxLoopInVg2 + 1) {
        dqvBarNext.Arrive(vg2Id);
      }
    }
    taskId++;
  }
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::VectorCompute(
    SplitParams &dbParam) {
  int64_t sfmgOffset = 0;
  if constexpr(INPUT_LAYOUT == TND) {
    UpdateToken(dbParam.bIdx);
    int64_t curS = ((__gm__ int64_t *)actualSeqQlenAddr)[dbParam.bIdx];
    if (dbParam.bIdx > 0) {
      sfmgOffset = n2 * g * ((__gm__ int64_t *)actualSeqQlenAddr)[dbParam.bIdx - 1] * 8;
      curS = ((__gm__ int64_t *)actualSeqQlenAddr)[dbParam.bIdx] - ((__gm__ int64_t *)actualSeqQlenAddr)[dbParam.bIdx - 1];
    }
    sfmgOffset += ((dbParam.n2Idx * g + dbParam.gIdx) * curS + dbParam.s1oIdx * s1CvInner) * 8;
    s1Outer = (dbParam.actualS1Len + s1CvInner - 1) / s1CvInner;
    s2Outer = (dbParam.actualS1Len + s2CvInner - 1) / s2CvInner;
  } else {
     sfmgOffset = (((dbParam.bIdx * n2 + dbParam.n2Idx) * g + dbParam.gIdx) * s1 + dbParam.s1oIdx * s1CvInner) * 8;
  }

  s2VecSize = dbParam.s2CvExtend > VEC_S2_LEN ? VEC_S2_LEN : dbParam.s2CvExtend;
  s2VecLoop = (dbParam.s2CvExtend + s2VecSize - 1) / s2VecSize;

  if constexpr(IS_DROP == ENABLE) {
    // dropout last dim 32B align
    s2VecSizeAlign = (s2VecSize + 31) / 32 * 32;
  } else if constexpr(IS_ATTEN_MASK == ENABLE) {
    // attenmask last dim 32B align
    s2VecSizeAlign = (s2VecSize + 31) / 32 * 32;
  } else {
    s2VecSizeAlign = (s2VecSize + 15) / 16 * 16;
  }

  s1VecSize = VEC_CALC_SIZE / s2VecSizeAlign;
  s1VecSize = s1VecSize < dbParam.s1CvExtend ? s1VecSize : dbParam.s1CvExtend;
  s1VecSize = s1VecSize < SOFTMAXGRAD_S1_LEN_I ? s1VecSize : SOFTMAXGRAD_S1_LEN_I;
  s1VecLoop = (dbParam.s1CvExtend + s1VecSize - 1) / s1VecSize;

  dropMaskInfo.splitS1BaseSize = s1VecSize;
  if constexpr(INPUT_LAYOUT == TND) {
    int64_t actualSeqQlen = 0;
    int64_t actualSeqKvlen = 0;
    int64_t bSSOffset = 0;
    int64_t s2Accu = 0;
    dropMaskInfo.s2TotalSize = dbParam.actualS2Len;
    for (int64_t bidx = 0; bidx < dbParam.bIdx; bidx++) {
      GetSeqQlenKvlenByBidx(bidx, actualSeqQlen, actualSeqKvlen);
      bSSOffset += actualSeqQlen * actualSeqKvlen;
      s2Accu += actualSeqKvlen;
    }
    dropMaskInfo.bSSOffset = bSSOffset;
    dropMaskInfo.s1Size = dbParam.actualS1Len;
    dropMaskInfo.s2Size = dbParam.actualS2Len;
    pseInfo.bSSOffset = bSSOffset;
    pseInfo.s2SizeAcc = s2Accu;
    pseInfo.s1Size = dropMaskInfo.s1Size;
    pseInfo.s2Size = dropMaskInfo.s2Size;
  } else {
    dropMaskInfo.s2TotalSize = s2;
    dropMaskInfo.bSSOffset = dbParam.bIdx * s1 * s2;
    pseInfo.s2SizeAcc = dbParam.bIdx * s2;
    pseInfo.bSSOffset = dropMaskInfo.bSSOffset;
  }
  // for compute dropout mask offset
  dropMaskInfo.gOutIdx = dbParam.gIdx;
  dropMaskInfo.n2OutIdx = dbParam.n2Idx;
  dropMaskInfo.s1OutIdx = dbParam.s1oIdx;

  ///////////////////////////////////////////////////////////////
  // SoftmaxGradFront
  ///////////////////////////////////////////////////////////////
  sfmgClc3 = vecClc3.Get<float>();

  uint32_t loopSize = s1VecLoop * s2VecLoop;
  uint32_t preS1Idx = -1;
  for (uint32_t i = 0; i < loopSize; i++) {
    uint32_t curS1Idx = i / s2VecLoop;
    uint32_t curS2Idx = i % s2VecLoop;
    s1ExtendSubGraph = (curS1Idx == s1VecLoop -1) ? (dbParam.s1CvExtend - (s1VecLoop - 1) * s1VecSize) : s1VecSize;
    dropMaskInfo.s1CopySize = s1ExtendSubGraph;

    if (preS1Idx != curS1Idx) { // copyIn sfmg
      preS1Idx = curS1Idx;
      pipe_barrier(PIPE_ALL);
      DataCopy(sfmgClc3, sfmgWorkspaceGm[sfmgOffset + curS1Idx * s1VecSize * 8], s1ExtendSubGraph * 8);
    }

    // for compute dropout mask offset
    dropMaskInfo.s1InnerIdx = curS1Idx;
    // for compute dropout mask
    dropMaskInfo.firstAxis = s1ExtendSubGraph;

    SubGrapA(i, curS1Idx, curS2Idx, dbParam);
    SubGrapB(i, curS1Idx, curS2Idx, dbParam);
  }
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::SyncALLCores() {
  SyncAll();
}


template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::UpdateToken(int64_t bIdx) {
  // sparse_mode =4 (band)时 或者sparse_mode ==3 (RIGHT_DOWN_CAUSAL) 时，token以右下角为基准，需要校正
  // TND场景，parse_mode = 6时，按照右下casual更新token值，后续会用于计算sparseS2LastIdx
  if constexpr(IS_ATTEN_MASK != ENABLE) {
    return;
  }

  int64_t actualS1Len;
  int64_t actualS2Len;
  if (sparseMode == 7 && bIdx != bandIdx) {
    GetSeqQlenKvlenByBidx(bIdx, actualS1Len, actualS2Len);
    actualCalcS1Token = static_cast<int64_t>(INT32_MAX) + actualS1Len - actualS2Len;
    actualCalcS2Token = static_cast<int64_t>(0) - actualS1Len + actualS2Len;
  } else if (sparseMode == 8 && bIdx != bandIdx) {
    actualCalcS1Token = INT32_MAX;
    actualCalcS2Token = 0;
  } else if (sparseMode == 3 || sparseMode == 4 || sparseMode == 6 ||
             (sparseMode == 7 && bIdx == bandIdx) || (sparseMode == 8 && bIdx == bandIdx)) {
    GetSeqQlenKvlenByBidx(bIdx, actualS1Len, actualS2Len);
    actualCalcS1Token = s1Token + actualS1Len - actualS2Len;
    actualCalcS2Token = s2Token - actualS1Len + actualS2Len;
  }
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::CalcAttenMaskOffset(
    int64_t& attenMaskOffset, const int64_t delta, uint32_t s1VSize, uint32_t s2VSize) {
  if (delta == 0) {
    attenMaskOffset = 0;
  } else if (delta < 0) {
    if (-delta > s1VSize) {
      attenMaskOffset = s1VSize;
    } else {
      attenMaskOffset = -delta;
    }
  } else {
    if (delta > s2VSize) {
      attenMaskOffset = s2VSize * attenMaskDimS2;
    } else {
      attenMaskOffset = delta * attenMaskDimS2;
    }
  }
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP,
          const CubeFormat MM_OUT_FORMAT, const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT,
    INPUT_LAYOUT>::CalcAttenMaskOffsetForPrefixCompressMode(int64_t& attenMaskOffset, int64_t& attenMaskOffset2,
                                                            const int64_t delta, uint32_t s1VSize, uint32_t s2VSize,
                                                            uint32_t s2VBegin, bool& canSimplify, SplitParams& dbParam) {
  /*
    prefix压缩attenmask形状:
    ||
    ||||
    ||||||            Causal
    ||||||||
    ||||              All Mask
    ||||

    s1 + N <= S2，等效于RightDownCausal
    S1 + N > S2 场景
    先推出映射在压缩Prefix下三角部分的Mask(Mask1)的偏移
    再推出映射在压缩Prefix矩形部分的Mask(Mask2)的偏移
    如果整个vector基本块在N范围内，则直接使用Mask2
  */

  canSimplify = false;

  int64_t S1 = static_cast<int64_t>(s1);
  int64_t S2 = static_cast<int64_t>(s2);
  int64_t curBatchDimIdx = dbParam.bIdx;
  if constexpr (INPUT_LAYOUT == TND) {
    S1 = dbParam.actualS1Len;
    S2 = dbParam.actualS2Len;
  }

  int64_t N = ((__gm__ int64_t*)prefixNAddr)[curBatchDimIdx];

  // s1 + N <= s2, equivalent to RightDownCausal
  if (S1 + N <= S2) {
    canSimplify = true;
    int64_t causal_delta = delta - S1 + S2;
    CalcAttenMaskOffset(attenMaskOffset, causal_delta, s1VSize, s2VSize);
    return;
  }

  int64_t delta1 = delta - S1 + S2;
  int64_t delta2 = N + 1 - static_cast<int64_t>(s2VBegin);

  // Y + n <= N, return mask2 offset directly
  if (delta2 > static_cast<int64_t>(s2VSize)) {
    canSimplify = true;
    attenMaskOffset = PREFIX_COMPRESS_CAUSAL_S_SIZE * attenMaskDimS2;
    return;
  }

  // other, mask = mask1 & mask2, need calculate two mask offsets
  // mask1 part
  if (delta1 >= 0) {
    attenMaskOffset = (delta1 <= s2VSize) ? delta1 * static_cast<int64_t>(attenMaskDimS2) : s2VSize * static_cast<int64_t>(attenMaskDimS2);
  } else {
    attenMaskOffset = (-delta1 <= s1VSize) ? -delta1 : s1VSize;
  }

  // mask2 part
  int64_t offsetStartPos =
      (int64_t)PREFIX_COMPRESS_CAUSAL_S_SIZE * (int64_t)attenMaskDimS2 + (int64_t)PREFIX_COMPRESS_ALL_MASK_S1_SIZE;
  attenMaskOffset2 = (delta2 > 0) ? (offsetStartPos - delta2 + 1) : offsetStartPos;
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP,
          const CubeFormat MM_OUT_FORMAT, const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT,
    INPUT_LAYOUT>::CalcAttenMaskOffsetWithSparseModeForUnpad(int64_t& attenMaskOffset, int64_t& attenMaskOffset2,
                   uint32_t s1VSize, uint32_t s2VSize, int64_t curS1Idx, uint32_t s2VBegin, bool unpadUseBand, 
                   bool& canSimplify, SplitParams& dbParam) {
  int64_t actualS1Len;
  int64_t actualS2Len;
  uint64_t compressMode = TilingData->s1s2BNGS1S2BaseParams.attenMaskCompressMode;
  int64_t causal_delta = static_cast<int64_t>(dbParam.s1oIdx * s1CvInner + curS1Idx * s1VecSize) - static_cast<int64_t>(s2VBegin);
  CalcAttenBandMode(compressMode, causal_delta, dbParam);
  if (compressMode == 1 || (sparseMode == 8 && dbParam.bIdx != bandIdx)) { // causal s1==s2
    CalcAttenMaskOffset(attenMaskOffset, causal_delta, s1VSize, s2VSize);
    return;
  }

  if (compressMode == 2 || (sparseMode == 7 && dbParam.bIdx != bandIdx)) { // causal s1!=s2
    causal_delta = causal_delta - dbParam.actualS1Len + dbParam.actualS2Len;
    CalcAttenMaskOffset(attenMaskOffset, causal_delta, s1VSize, s2VSize);
    return;
  }

  if (compressMode == 3 || unpadUseBand) { // band
    int64_t next_delta = causal_delta + actualCalcS2Token;
    CalcAttenMaskOffset(attenMaskOffset, next_delta, s1VSize, s2VSize);
    int64_t pre_delta = causal_delta - actualCalcS1Token - 1;
    CalcAttenMaskOffset(attenMaskOffset2, pre_delta, s1VSize, s2VSize);
    return;
  }

  if (compressMode == 4) {  // 4: prefix compress
    CalcAttenMaskOffsetForPrefixCompressMode(attenMaskOffset, attenMaskOffset2, causal_delta, s1VSize, s2VSize,
                                             s2VBegin, canSimplify, dbParam);
    return;
  }

  if (TilingData->s1s2BNGS1S2BaseParams.attenMaskShapeType == 0) {
    attenMaskDimS2 = (uint32_t)s2;
    attenMaskOffset += (dbParam.s1oIdx * s1CvInner + curS1Idx * s1VecSize) * s2 + s2VBegin;
  } else if (TilingData->s1s2BNGS1S2BaseParams.attenMaskShapeType == 1) {
    attenMaskDimS2 = (uint32_t)dbParam.actualS2Len;
    for (uint32_t bidx = 0; bidx < dbParam.bIdx; bidx++) {
      GetSeqQlenKvlenByBidx(bidx, actualS1Len, actualS2Len);
      attenMaskOffset = actualS1Len * actualS2Len;
    }
    attenMaskOffset += (dbParam.s1oIdx * s1CvInner + curS1Idx * s1VecSize) * dbParam.actualS2Len + s2VBegin;
  } else {
    attenMaskDimS2 = (uint32_t)dbParam.actualS2Len;
    for (uint32_t bidx = 0; bidx < dbParam.bIdx; bidx++) {
      GetSeqQlenKvlenByBidx(bidx, actualS1Len, actualS2Len);
      attenMaskOffset += static_cast<int64_t>(n2) * g * actualS1Len * actualS2Len;
    }
    attenMaskOffset += ((static_cast<int64_t>(dbParam.n2Idx) * g + dbParam.gIdx) * dbParam.actualS1Len + dbParam.s1oIdx * s1CvInner +
                        curS1Idx * s1VecSize) * dbParam.actualS2Len + s2VBegin;
  }
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP,
          const CubeFormat MM_OUT_FORMAT, const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT,
    INPUT_LAYOUT>::CalcAttenMaskOffsetWithSparseMode(int64_t& attenMaskOffset, int64_t& attenMaskOffset2,
                                                     uint32_t s1VSize, uint32_t s2VSize, int64_t curS1Idx,
                                                     uint32_t s2VBegin, bool& canSimplify, SplitParams& dbParam) {
  uint64_t compressMode = TilingData->s1s2BNGS1S2BaseParams.attenMaskCompressMode;
  int64_t causal_delta = static_cast<int64_t>(dbParam.s1oIdx * s1CvInner + curS1Idx * s1VecSize) - static_cast<int64_t>(s2VBegin);
  CalcAttenBandMode(compressMode, causal_delta, dbParam);
  if (compressMode == 1) {  // 1: LeftUpCausal
    // causal s1==s2
    CalcAttenMaskOffset(attenMaskOffset, causal_delta, s1VSize, s2VSize);
    return;
  }

  if (compressMode == 2) {  // 2: RightDownCausal
    // causal s1!=s2
    causal_delta = causal_delta - s1 + s2;
    CalcAttenMaskOffset(attenMaskOffset, causal_delta, s1VSize, s2VSize);
    return;
  }

  if (compressMode == 3) {  // 3: band
    int64_t pre_delta = causal_delta - actualCalcS1Token - 1;
    CalcAttenMaskOffset(attenMaskOffset2, pre_delta, s1VSize, s2VSize);
    int64_t next_delta = causal_delta + actualCalcS2Token;
    CalcAttenMaskOffset(attenMaskOffset, next_delta, s1VSize, s2VSize);
    return;
  }

  if (compressMode == 4) {  // 4: prefix compress
    CalcAttenMaskOffsetForPrefixCompressMode(attenMaskOffset, attenMaskOffset2, causal_delta, s1VSize, s2VSize,
                                             s2VBegin, canSimplify, dbParam);
    return;
  }

  if (TilingData->s1s2BNGS1S2BaseParams.attenMaskShapeType == 0) {
    attenMaskOffset = (dbParam.s1oIdx * s1CvInner + curS1Idx * s1VecSize) * s2 + s2VBegin;
  } else if (TilingData->s1s2BNGS1S2BaseParams.attenMaskShapeType == 1) {
    attenMaskOffset = (dbParam.bIdx * s1 + dbParam.s1oIdx * s1CvInner + curS1Idx * s1VecSize) * s2 + s2VBegin;
  } else {
    attenMaskOffset =
        (((dbParam.bIdx * n2 + dbParam.n2Idx) * g + dbParam.gIdx) * s1 + dbParam.s1oIdx * s1CvInner + curS1Idx * s1VecSize) * s2 + s2VBegin;
  }
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::NZCopyIn(
                            int64_t mmAddr, GlobalTensor<T2>& mmWspGm, LocalTensor<T2>& mmTensorCurr,
                            uint32_t s1VecSize, uint32_t s2VecSize, uint32_t s1CvInner) {
  /*
  Func:
  MM输出NZ数据，数据搬运进UB
  */
  DataCopyParams intriParams;
  intriParams.blockCount = s2VecSize / C0_SIZE;
  intriParams.blockLen = s1VecSize * C0_SIZE / cal_block_num;
  intriParams.srcStride = s1CvInner * C0_SIZE / cal_block_num - intriParams.blockLen;
  intriParams.dstStride = 1;
  DataCopy(mmTensorCurr, mmWspGm[mmAddr], intriParams);
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::NZ2ND(
                                    LocalTensor<T2>& mmTensorCurr, LocalTensor<T2>& tmpTensor,
                                    uint32_t s1VecSize, uint32_t s2VecSize) {
  /*
  Func:
  将NZ转为ND
  */
  CopyRepeatParams nz2ndParams;
  nz2ndParams.srcStride = s1VecSize * C0_SIZE / cal_block_num + 1;
  nz2ndParams.dstStride = C0_SIZE / cal_block_num;
  nz2ndParams.srcRepeatSize = C0_SIZE / cal_block_num;
  nz2ndParams.dstRepeatSize = s2VecSize / cal_block_num;

  uint16_t c0_repeat = C0_SIZE / cal_block_num;
  uint16_t c1_repeat = s2VecSize / C0_SIZE / VEC_REPEAT;
  uint16_t c1_remain = s2VecSize / C0_SIZE % VEC_REPEAT;
  uint16_t n_repeat = s1VecSize;
  for (uint16_t i = 0; i < c0_repeat; ++i) {
    for (uint16_t j = 0; j < c1_repeat; ++j) {
      Copy(mmTensorCurr[i * cal_block_num + j * VEC_REPEAT * C0_SIZE],
           tmpTensor[i * cal_block_num + j * VEC_REPEAT * (s1VecSize * C0_SIZE + cal_block_num)],
           VEC_REPEAT * cal_block_num, n_repeat, nz2ndParams);
    }
    if (c1_remain > 0) {
      Copy(mmTensorCurr[i * cal_block_num + c1_repeat * VEC_REPEAT * C0_SIZE],
           tmpTensor[i * cal_block_num + c1_repeat * VEC_REPEAT * (s1VecSize * C0_SIZE + cal_block_num)],
           VEC_REPEAT * c1_remain, n_repeat, nz2ndParams);
    }
  }
  pipe_barrier(PIPE_V);
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::ND2NZ(
                  LocalTensor<T1>& mmTensorCurr, LocalTensor<T1>& tmpTensor, uint32_t s1VecSize, uint32_t s2VecSize) {
  /*
  Func:
  将ND转为NZ
  */

  CopyRepeatParams nd2nzParams;
  nd2nzParams.dstStride = s1VecSize * C0_SIZE / input_block_num + 1;
  nd2nzParams.srcStride = C0_SIZE / input_block_num;
  nd2nzParams.dstRepeatSize = C0_SIZE / input_block_num;
  nd2nzParams.srcRepeatSize = s2VecSize / input_block_num;

  uint16_t c1_repeat = s2VecSize / C0_SIZE / VEC_REPEAT;
  uint16_t c1_remain = s2VecSize / C0_SIZE % VEC_REPEAT;

  auto mmTensorCurrTmp = mmTensorCurr.template ReinterpretCast<half>();
  auto tmpTensorTmp = tmpTensor.template ReinterpretCast<half>();

  for(uint16_t j = 0; j < c1_repeat; ++j){
    Copy(mmTensorCurrTmp[j * 8 * (s1VecSize + 1) * C0_SIZE], tmpTensorTmp[j * 128],
        VEC_REPEAT * input_block_num, s1VecSize, nd2nzParams);
  }

  if (c1_remain > 0) {
    Copy(mmTensorCurrTmp[c1_repeat * 8 * (s1VecSize + 1) * C0_SIZE], tmpTensorTmp[c1_repeat * 128],
        input_block_num * c1_remain, s1VecSize, nd2nzParams);
  }
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::CalcAttenBandMode(
    int64_t compressMode, int64_t causal_delta, SplitParams& dbParam) {
  if (compressMode == 1 || compressMode == 2 || compressMode == 3 || sparseMode == 7 || sparseMode == 8) { // compress
    int64_t next_delta = causal_delta;
    int64_t pre_delta = causal_delta - INT32_MAX - 1;
    if (compressMode == 1 || (sparseMode == 8 && dbParam.bIdx != bandIdx)) {
    } else if (compressMode == 2) {
      if constexpr (INPUT_LAYOUT == TND) {
        next_delta = causal_delta - dbParam.actualS1Len + dbParam.actualS2Len;
      } else {
        next_delta = causal_delta - s1 + s2;
      }
    } else if (sparseMode == 7 && dbParam.bIdx != bandIdx) {
      next_delta = causal_delta - dbParam.actualS1Len + dbParam.actualS2Len;
    } else {
      next_delta = causal_delta + actualCalcS2Token;
      pre_delta = causal_delta - actualCalcS1Token - 1;
    }

    bool NoNext = (next_delta - s2Extend >= 0);
    bool NoPre = (pre_delta + 1 + s1ExtendSubGraph <= 0);

    if (NoNext && NoPre) {
      AttenBandMode = AttenMaskCompress::Empty;
    } else if (NoNext && !NoPre) {
      AttenBandMode = AttenMaskCompress::PreOnly;
    } else if (!NoNext && NoPre) {
      AttenBandMode = AttenMaskCompress::NextOnly;
    } else {
      AttenBandMode = AttenMaskCompress::All;
    }
  }
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::DropOutCopy(
    LocalTensor<uint8_t>& vecInDropBuffer, int64_t curS1Idx, int64_t s2VBegin) {
  // for compute dropout mask offset
  dropMaskInfo.s2StartIdx = s2VBegin;
  // for copy in dropout mask
  dropMaskInfo.s2CopySize = s2Extend;

  CopyInDropMask<true>(vecInDropBuffer, maskWorkSpaceGm, dropMaskGm, this->dropMaskInfo);
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::SubGrapA(
    int64_t curIdx, int64_t curS1Idx, int64_t curS2Idx, SplitParams &dbParam) {
  uint32_t pingpongIdx = dbParam.taskId % 2;
  s2Extend = (curS2Idx == s2VecLoop -1) ? (dbParam.s2CvExtend - (s2VecLoop - 1) * s2VecSize) : s2VecSize;
  s2ExtendAlign = (s2Extend + 15) / 16 * 16;
  uint32_t s2VBegin = dbParam.s2oIdx * s2CvInner + curS2Idx * s2VecSize;

  event_t curEventId = EVENT_ID6;
  uint32_t ubBufferOffset = 0;
  uint32_t ubTmpBufferOffset = 0;

  if (curIdx > 0) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, curEventId);
  }

  LocalTensor<float> vecInBuffer3 = ubBuffer.GetWithOffset<float>(8 * 1024 / sizeof(float), ubBufferOffset + T2BlockBegin);
  int64_t softMaxOffset = 0;
  if constexpr(INPUT_LAYOUT == TND) {
    if (dbParam.bIdx > 0) {
      softMaxOffset = ((__gm__ int64_t *)actualSeqQlenAddr)[dbParam.bIdx - 1] * n2 * g * 32 / sizeof(float);
    }
    softMaxOffset += ((dbParam.n2Idx * g + dbParam.gIdx) * dbParam.actualS1Len + dbParam.s1oIdx * s1CvInner + curS1Idx * s1VecSize) * 32 /
        sizeof(float);
  } else {
    softMaxOffset = (((dbParam.bIdx * n2 + dbParam.n2Idx) * g + dbParam.gIdx) * s1 + dbParam.s1oIdx * s1CvInner + curS1Idx * s1VecSize) * 32 / sizeof(float);
  }
  CopyInSoftMax(vecInBuffer3, s1ExtendSubGraph, softMaxOffset);

  LocalTensor<T1> pseUbT1 = ubBuffer.GetWithOffset<T1>(16 * 1024 / sizeof(T1), ubBufferOffset + T1Begin);
  LocalTensor<half> pseUb = pseUbT1.template ReinterpretCast<half>();
  if constexpr (IS_PSE == ENABLE) {
    pseInfo.bSSOffset = dbParam.bIdx * s1 * s2;
    pseInfo.s2SizeAcc = dbParam.bIdx * s2;
    pseInfo.boIdx = dbParam.bIdx;
    pseInfo.n2oIdx = dbParam.n2Idx;
    pseInfo.goIdx = dbParam.gIdx;
    pseInfo.s1oIdx = dbParam.s1oIdx;
    pseInfo.loopIdx = curS1Idx;
    pseInfo.vec1S1BaseSize = s1VecSize;
    pseInfo.vec1S1RealSize = s1ExtendSubGraph;
    pseInfo.s1BaseSize = s1CvInner;
    pseInfo.s2RealSize = s2Extend;
    pseInfo.s2AlignedSize = s2ExtendAlign;
    pseInfo.s2StartIdx = s2VBegin;

    LocalTensor<T2> noCastedPseUb = ubBuffer.GetWithOffset<T2>(0 / sizeof(T2), 0);
    if (pseInfo.pseType == (uint32_t)PseTypeEnum::PSE_INNER_MUL_ADD_TYPE ||
        pseInfo.pseType == (uint32_t)PseTypeEnum::PSE_INNER_MUL_ADD_SQRT_TYPE) {
        PseSlopeCopyIn<T2, true>(noCastedPseUb, pseUb, pseSlope, this->pseAlibiGm, pseInfo);
    } else {
      if constexpr(INPUT_LAYOUT == TND) {
          PseCopyIn<T1, T2, LayOutTypeEnum::LAYOUT_TND, true>(noCastedPseUb, pseUbT1, this->pseGm, pseInfo);
      } else {
          PseCopyIn<T1, T2, LayOutTypeEnum::LAYOUT_BNSD, true>(noCastedPseUb, pseUbT1, this->pseGm, pseInfo);
      }
    }
  }

  LocalTensor<uint8_t> attenMaskUbuint8 = ubBuffer.GetWithOffset<uint8_t>(8 * 1024 / sizeof(uint8_t), ubBufferOffset + BoolBegin);
  bool unpadUseBand = (sparseMode == 7 && dbParam.bIdx == bandIdx) || (sparseMode == 8 && dbParam.bIdx == bandIdx);
  int64_t attenMaskOffsetPre = 0;
  bool prefixCompressCanSimplify = false;
  if constexpr(IS_ATTEN_MASK == ENABLE) {
    int64_t attenMaskOffset = 0;
    if constexpr(INPUT_LAYOUT == TND) {
      CalcAttenMaskOffsetWithSparseModeForUnpad(attenMaskOffset, attenMaskOffsetPre, s1ExtendSubGraph, s2Extend,
                                                curS1Idx, s2VBegin, unpadUseBand, prefixCompressCanSimplify, dbParam);
    } else {
      CalcAttenMaskOffsetWithSparseMode(attenMaskOffset, attenMaskOffsetPre, s1ExtendSubGraph, s2Extend, curS1Idx,
                                        s2VBegin, prefixCompressCanSimplify, dbParam);
    }
    // uint8_t
    if (AttenBandMode == AttenMaskCompress::All || AttenBandMode == AttenMaskCompress::NextOnly) {
      CopyInAttenMaskBool(attenMaskUbuint8, attenMaskOffset, s1ExtendSubGraph, s2Extend);
    } else if (AttenBandMode == AttenMaskCompress::PreOnly) {
      CopyInAttenMaskBool(attenMaskUbuint8, attenMaskOffsetPre, s1ExtendSubGraph, s2Extend);
    }
  }

  LocalTensor<uint8_t> vecInDropBuffer = ubBuffer.GetWithOffset<uint8_t>(8 * 1024 / sizeof(uint8_t), ubBufferOffset + U8Begin);
  if constexpr(IS_DROP == ENABLE) {
    DropOutCopy(vecInDropBuffer, curS1Idx, s2VBegin);
  }

  LocalTensor<float> vecClc2Buffer = ubBuffer.GetWithOffset<float>(32 * 1024 / sizeof(float), ubBufferOffset + T2Begin);
  if constexpr(MM_OUT_FORMAT == CubeFormat::ND) {
    if (s2VecLoop == 1) {
      DataCopy(vecClc2Buffer, mm2WorkspaceGm[pingpongIdx * cubeBaseMN + curS1Idx * s1VecSize * s2ExtendAlign], 
              s1ExtendSubGraph * s2ExtendAlign);
    } else {
      DataCopyExtParams copyParams{static_cast<uint16_t>(s1ExtendSubGraph),
                                   static_cast<uint32_t>(s2ExtendAlign * sizeof(float)),
                                   static_cast<uint32_t>((dbParam.s2CvExtendAlign - s2ExtendAlign) * sizeof(float)),
                                   0, 0};
      DataCopyPad(vecClc2Buffer, mm2WorkspaceGm[pingpongIdx * cubeBaseMN + curS1Idx * s1VecSize * dbParam.s2CvExtendAlign + curS2Idx * s2VecSize],
                  copyParams, {false, 0, 0, 0});
    }
    set_flag(PIPE_MTE2, PIPE_V, curEventId);
    wait_flag(PIPE_MTE2, PIPE_V, curEventId);
  } else {
    int64_t mmAddr = curS1Idx * s1VecSize * C0_SIZE + curS2Idx * dbParam.s1CvExtend * s2VecSizeAlign;
    NZCopyIn(mmAddr, mm2WorkspaceGm, vecClc2Buffer, s1VecSize, s2ExtendAlign, dbParam.s1CvExtend);
    set_flag(PIPE_MTE2, PIPE_V, curEventId);
    wait_flag(PIPE_MTE2, PIPE_V, curEventId);
    auto tmpTensor = tmpBuffer.Get<T2>();
    DataCopy(tmpTensor, vecClc2Buffer, s1VecSize * s2ExtendAlign + s2ExtendAlign / C0_SIZE * VEC_REPEAT);
    pipe_barrier(PIPE_V);
    NZ2ND(vecClc2Buffer, tmpTensor, s1VecSize, s2ExtendAlign);
  }

  ///////////////////////////////////////////////////////////////
  // pse + muls
  ///////////////////////////////////////////////////////////////
  // pse shape  0--BN2G1S2    1--BN2GS1S2
  if constexpr (IS_PSE == ENABLE) {
    if (TilingData->s1s2BNGS1S2BaseParams.pseType != (uint32_t)PseTypeEnum::PSE_OUTER_ADD_MUL_TYPE) {
        pipe_barrier(PIPE_V);
        Muls(vecClc2Buffer, vecClc2Buffer, (T2)(TilingData->s1s2BNGS1S2BaseParams.scaleValue),
             s1ExtendSubGraph * s2ExtendAlign);
    }
    uint16_t repeatTimes = static_cast<uint16_t>(s1ExtendSubGraph);
    if (TilingData->s1s2BNGS1S2BaseParams.pseShapeType == 1) {
        repeatTimes = 1;
    }
    LocalTensor<T2> castTensor = tmpBuffer.Get<T2>();
    if (!(pseInfo.pseType == (uint32_t)PseTypeEnum::PSE_INNER_MUL_ADD_TYPE ||
          pseInfo.pseType == (uint32_t)PseTypeEnum::PSE_INNER_MUL_ADD_SQRT_TYPE)) {
        uint32_t calculateRowsAlign = (s2Extend + input_block_num - 1) / input_block_num * input_block_num;
        Cast(castTensor, pseUbT1, RoundMode::CAST_NONE, repeatTimes * calculateRowsAlign);
    } else {
        PseSlopeCast<T2, true>(castTensor, pseUb, pseSlope, pseInfo);
    }
    pipe_barrier(PIPE_V);
    PseCompute<T2, true>(vecClc2Buffer, castTensor, this->pseInfo);
    pipe_barrier(PIPE_V);
  }

  if (TilingData->s1s2BNGS1S2BaseParams.pseType == (uint32_t)PseTypeEnum::PSE_OUTER_ADD_MUL_TYPE) {
      pipe_barrier(PIPE_V);
      Muls(vecClc2Buffer, vecClc2Buffer, (T2)(TilingData->s1s2BNGS1S2BaseParams.scaleValue),
           s1ExtendSubGraph * s2ExtendAlign);
  }

  ///////////////////////////////////////////////////////////////
  // attenMask
  ///////////////////////////////////////////////////////////////
  // attenMaskOffset     attenMaskShapeType  0--111S1S2        1--B11S1S2         2--BN2GS1S2
  if constexpr(IS_ATTEN_MASK == ENABLE) {
    int64_t compressMode = TilingData->s1s2BNGS1S2BaseParams.attenMaskCompressMode;
    pipe_barrier(PIPE_V);

    if (compressMode == 4) { // 4: prefix compress
      if (prefixCompressCanSimplify == false) {
        LocalTensor<uint8_t> attenMaskUbPreuint8 =
            tmpBuffer.GetWithOffset<uint8_t>(8 * 1024 / sizeof(uint8_t), ubTmpBufferOffset);
        uint32_t s2ExtendPadAlign = (s2Extend + 31) / 32 * 32;  // attenmask做pad时会32对齐，故加31/32做ceil
        int32_t maskNum = s1ExtendSubGraph * s2ExtendPadAlign / 2;  // 除2数据量按照uint16类型折半

        set_flag(PIPE_V, PIPE_MTE2, curEventId);
        wait_flag(PIPE_V, PIPE_MTE2, curEventId);
        CopyInAttenMaskBool(attenMaskUbPreuint8, attenMaskOffsetPre, s1ExtendSubGraph, s2Extend);

        set_flag(PIPE_MTE2, PIPE_V, curEventId);
        wait_flag(PIPE_MTE2, PIPE_V, curEventId);
        auto attenMaskUbuint8Tmp = attenMaskUbuint8.ReinterpretCast<uint16_t>();
        auto attenMaskUbPreuint8Tmp = attenMaskUbPreuint8.ReinterpretCast<uint16_t>();
        And(attenMaskUbuint8Tmp, attenMaskUbPreuint8Tmp, attenMaskUbuint8Tmp, maskNum);
        pipe_barrier(PIPE_V);
        attenMaskUbuint8 = attenMaskUbuint8Tmp.ReinterpretCast<uint8_t>();
      }
    }

    // uint8_t
    if (AttenBandMode == AttenMaskCompress::All || AttenBandMode == AttenMaskCompress::NextOnly) {
      CalcAttenMaskBool(vecClc2Buffer, attenMaskUbuint8, s1ExtendSubGraph, s2ExtendAlign);
    } else if (AttenBandMode == AttenMaskCompress::PreOnly) {
      CalcAttenMaskBool(vecClc2Buffer, attenMaskUbuint8, s1ExtendSubGraph, s2ExtendAlign, 1);
    }

    if ((compressMode == 3 || unpadUseBand) && AttenBandMode == AttenMaskCompress::All) {  // 3: band
      set_flag(PIPE_V, PIPE_MTE2, curEventId);
      wait_flag(PIPE_V, PIPE_MTE2, curEventId);
      CopyInAttenMaskBool(attenMaskUbuint8, attenMaskOffsetPre, s1ExtendSubGraph, s2Extend);
      set_flag(PIPE_MTE2, PIPE_V, curEventId);
      wait_flag(PIPE_MTE2, PIPE_V, curEventId);
      CalcAttenMaskBool(vecClc2Buffer, attenMaskUbuint8, s1ExtendSubGraph, s2ExtendAlign, 1);
    }
  }

  ///////////////////////////////////////////////////////////////
  // simpleSoftMax
  ///////////////////////////////////////////////////////////////
  pipe_barrier(PIPE_V);
  LocalTensor<float> simpleSoftmaxResBuf = ubBuffer.GetWithOffset<float>(32 * 1024 / sizeof(T2), DbBegin);
  CalcSoftMax(simpleSoftmaxResBuf, vecClc2Buffer, vecInBuffer3, s1ExtendSubGraph, s2Extend, s2ExtendAlign, TilingData->softmaxTilingData);
  ///////////////////////////////////////////////////////////////
  // dropout
  ///////////////////////////////////////////////////////////////
  LocalTensor<T2> vecDropBuffer = simpleSoftmaxResBuf;
  if constexpr(IS_DROP == ENABLE) {
    vecDropBuffer = tmpBuffer.GetWithOffset<T2>(32 * 1024 / sizeof(T2), 0);
    pipe_barrier(PIPE_V);
    LocalTensor<uint8_t> tmpDropBuffer = ubBuffer.GetWithOffset<uint8_t>(32 * 1024 / sizeof(uint8_t), ubBufferOffset + T1Begin);

    // for compute dropout mask
    dropMaskInfo.lstAxis = s2ExtendAlign;
    dropMaskInfo.maskLstAxis = s2ExtendAlign;
    ComputeDropMask<T2, true>(vecDropBuffer, simpleSoftmaxResBuf, vecInDropBuffer, tmpDropBuffer, this->dropMaskInfo);
  }

  ///////////////////////////////////////////////////////////////
  // cast fp322bf16
  ///////////////////////////////////////////////////////////////
  LocalTensor<T1> vecOut1Buffer1 = ubBuffer.GetWithOffset<T1>(16 * 1024 / sizeof(T1), ubBufferOffset + T1Begin);
  pipe_barrier(PIPE_V);
  Cast(vecOut1Buffer1, vecDropBuffer, RoundMode::CAST_ROUND, s1ExtendSubGraph * s2ExtendAlign);
  if constexpr(MM_OUT_FORMAT == CubeFormat::NZ) {
    pipe_barrier(PIPE_V);
    LocalTensor<T1> tmpTensor = tmpBuffer.Get<T1>();
    DataCopy(tmpTensor, vecOut1Buffer1, s1ExtendSubGraph * s2ExtendAlign);
    pipe_barrier(PIPE_V);
    ND2NZ(vecOut1Buffer1, tmpTensor, s1ExtendSubGraph, s2ExtendAlign);

    set_flag(PIPE_V, PIPE_MTE3, curEventId);
    wait_flag(PIPE_V, PIPE_MTE3, curEventId);
    DataCopyPad(dropWorkSpaceGm[pingpongIdx * coreNum * cubeBaseMN + cBlockIdx * cubeBaseMN +
                                curS1Idx * s1VecSize * C0_SIZE + curS2Idx * dbParam.s1CvExtendAlign * s2VecSize], vecOut1Buffer1,
                {static_cast<uint16_t>(s2ExtendAlign / C0_SIZE), static_cast<uint16_t>(s1ExtendSubGraph  * C0_SIZE * sizeof(T1)), 1,
                static_cast<uint16_t>((dbParam.s1CvExtendAlign - s1ExtendSubGraph) * C0_SIZE * sizeof(T1))});
  }else{
    set_flag(PIPE_V, PIPE_MTE3, curEventId);
    wait_flag(PIPE_V, PIPE_MTE3, curEventId);
    DataCopyPad(dropWorkSpaceGm[pingpongIdx * coreNum * cubeBaseMN + cBlockIdx * cubeBaseMN +
                                curS1Idx * s1VecSize * dbParam.s2CvExtendAlign + curS2Idx * s2VecSize], vecOut1Buffer1,
                {static_cast<uint16_t>(s1ExtendSubGraph), static_cast<uint16_t>(s2ExtendAlign * sizeof(T1)), 0,
                static_cast<uint16_t>((dbParam.s2CvExtendAlign - s2ExtendAlign) * sizeof(T1))});
  }
  if (curIdx < s1VecLoop * s2VecLoop - 1) {
    set_flag(PIPE_MTE3, PIPE_MTE2, curEventId);
  }
}

template <typename T1, typename T2, const uint32_t IS_ATTEN_MASK, const uint32_t IS_PSE, const uint32_t IS_DROP, const CubeFormat MM_OUT_FORMAT,
          const uint32_t INPUT_LAYOUT>
__aicore__ inline void FlashAttentionScoreGradS1s2Gs1Bn2s2<T1, T2, IS_ATTEN_MASK, IS_PSE, IS_DROP, MM_OUT_FORMAT, INPUT_LAYOUT>::SubGrapB(
    int64_t curIdx, int64_t curS1Idx, int64_t curS2Idx, SplitParams &dbParam) {
  uint32_t pingpongIdx = dbParam.taskId % 2;
  event_t curEventId = EVENT_ID7;
  uint32_t ubBufferOffset = DbBegin;

  s2Extend = (curS2Idx == s2VecLoop -1) ? (dbParam.s2CvExtend - (s2VecLoop - 1) * s2VecSize) : s2VecSize;
  s2ExtendAlign = (s2Extend + 15) / 16 * 16;

  if (curIdx > 0) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, curEventId);
  }
  LocalTensor<uint8_t> vecInDropBuffer = ubBuffer.GetWithOffset<uint8_t>(8 * 1024 / sizeof(uint8_t), ubBufferOffset + U8Begin);
  if constexpr(IS_DROP == ENABLE) {
    int64_t s2VBegin = dbParam.s2oIdx * s2CvInner + curS2Idx * s2VecSize;
    DropOutCopy(vecInDropBuffer, curS1Idx, s2VBegin);
  }

  LocalTensor<T2> vecClc1Buffer = ubBuffer.GetWithOffset<T2>(32 * 1024 / sizeof(T2), ubBufferOffset + T1Begin);
  if constexpr(MM_OUT_FORMAT == CubeFormat::ND) {
    if (s2VecLoop == 1) {
      DataCopy(vecClc1Buffer, mm1WorkspaceGm[pingpongIdx * cubeBaseMN + curS1Idx * s1VecSize * s2ExtendAlign], s1ExtendSubGraph * s2ExtendAlign);
    } else {
      DataCopyPad(vecClc1Buffer, mm1WorkspaceGm[pingpongIdx * cubeBaseMN + curS1Idx * s1VecSize * dbParam.s2CvExtendAlign + curS2Idx * s2VecSize],
                  {static_cast<uint16_t>(s1ExtendSubGraph), static_cast<uint16_t>(s2ExtendAlign * sizeof(float)),
                   static_cast<uint16_t>((dbParam.s2CvExtendAlign - s2ExtendAlign) * sizeof(float)), 0},
                  {false, 0, 0, 0});
    }
    set_flag(PIPE_MTE2, PIPE_V, curEventId);
    wait_flag(PIPE_MTE2, PIPE_V, curEventId);
  } else {
    int64_t mmAddr = curS1Idx * s1VecSize * C0_SIZE + curS2Idx * dbParam.s1CvExtend * s2VecSizeAlign;
    NZCopyIn(mmAddr, mm1WorkspaceGm, vecClc1Buffer, s1VecSize, s2ExtendAlign, dbParam.s1CvExtend);
    set_flag(PIPE_MTE2, PIPE_V, curEventId);
    wait_flag(PIPE_MTE2, PIPE_V, curEventId);
    auto tmpTensor = tmpBuffer.Get<T2>();;
    DataCopy(tmpTensor, vecClc1Buffer, s1VecSize * s2ExtendAlign + s2ExtendAlign / C0_SIZE * VEC_REPEAT);
    pipe_barrier(PIPE_V);
    NZ2ND(vecClc1Buffer, tmpTensor, s1VecSize, s2ExtendAlign);
  }

  ///////////////////////////////////////////////////////////////
  // ss
  ///////////////////////////////////////////////////////////////
  if constexpr(IS_DROP == ENABLE) {
    LocalTensor<uint8_t> tmpDropBuffer = tmpBuffer.GetWithOffset<uint8_t>(32 * 1024 / sizeof(uint8_t), 0);

    // for compute dropout mask
    dropMaskInfo.lstAxis = s2ExtendAlign;
    dropMaskInfo.maskLstAxis = s2ExtendAlign;
    ComputeDropMask<T2, true>(vecClc1Buffer, vecClc1Buffer, vecInDropBuffer, tmpDropBuffer, this->dropMaskInfo);
  }
  pipe_barrier(PIPE_V);

  ///////////////////////////////////////////////////////////////
  // sub to improve
  ///////////////////////////////////////////////////////////////

  uint32_t sub_block_cout = (s2ExtendAlign + cal_repeat_num - 1) / cal_repeat_num;
  for (uint32_t subIdx = 0; subIdx < sub_block_cout; subIdx++) {
    uint32_t subMaskCout = (subIdx == sub_block_cout - 1) ? (s2ExtendAlign - subIdx * cal_repeat_num) : cal_repeat_num;
    Sub(vecClc1Buffer[subIdx * cal_repeat_num], vecClc1Buffer[subIdx * cal_repeat_num], sfmgClc3,
        subMaskCout, s1ExtendSubGraph,
        {static_cast<uint8_t>(1), static_cast<uint8_t>(1), 0,
         static_cast<uint8_t>(s2ExtendAlign / 8), static_cast<uint8_t>(s2ExtendAlign / 8), 1});
  }

  ///////////////////////////////////////////////////////////////
  // mul
  ///////////////////////////////////////////////////////////////
  pipe_barrier(PIPE_V);
  // LocalTensor<float> vecClc2Buffer = ubBuffer.GetWithOffset<float>(32 * 1024 / sizeof(float), ubBufferOffset + T2Begin);
  LocalTensor<float> simpleSoftmaxResBuf = ubBuffer.GetWithOffset<float>(32 * 1024 / sizeof(float), DbBegin);
  Mul(vecClc1Buffer, vecClc1Buffer, simpleSoftmaxResBuf, s1ExtendSubGraph * s2ExtendAlign);
  LocalTensor<T1> vecOutBuffer = ubBuffer.GetWithOffset<T1>(16 * 1024 / sizeof(T1), ubBufferOffset + T1Begin);
  pipe_barrier(PIPE_V);
  Cast(vecOutBuffer, vecClc1Buffer, RoundMode::CAST_ROUND, s1ExtendSubGraph * s2ExtendAlign);

  if constexpr(MM_OUT_FORMAT == CubeFormat::NZ) {
    pipe_barrier(PIPE_V);
    auto tmpTensor1 = tmpBuffer.Get<T1>();
    DataCopy(tmpTensor1, vecOutBuffer, s1ExtendSubGraph * s2ExtendAlign);
    pipe_barrier(PIPE_V);
    ND2NZ(vecOutBuffer, tmpTensor1, s1ExtendSubGraph, s2ExtendAlign);

    set_flag(PIPE_V, PIPE_MTE3, curEventId);
    wait_flag(PIPE_V, PIPE_MTE3, curEventId);

    DataCopyPad(mulWorkSpaceGm[pingpongIdx * coreNum * cubeBaseMN + cBlockIdx * cubeBaseMN +
                                curS1Idx * s1VecSize * C0_SIZE + curS2Idx * dbParam.s1CvExtendAlign * s2VecSize], vecOutBuffer,
                {static_cast<uint16_t>(s2ExtendAlign / C0_SIZE), static_cast<uint16_t>(s1ExtendSubGraph * C0_SIZE * sizeof(T1)), 1,
                static_cast<uint16_t>((dbParam.s1CvExtendAlign - s1ExtendSubGraph) * C0_SIZE * sizeof(T1))});
  } else {
    set_flag(PIPE_V, PIPE_MTE3, curEventId);
    wait_flag(PIPE_V, PIPE_MTE3, curEventId);

    DataCopyPad(mulWorkSpaceGm[pingpongIdx * coreNum * cubeBaseMN + cBlockIdx * cubeBaseMN +
                curS1Idx * s1VecSize * dbParam.s2CvExtendAlign + curS2Idx * s2VecSize], vecOutBuffer,
            {static_cast<uint16_t>(s1ExtendSubGraph), static_cast<uint16_t>(s2ExtendAlign * sizeof(T1)), 0,
            static_cast<uint16_t>((dbParam.s2CvExtendAlign - s2ExtendAlign) * sizeof(T1))});
  }

  if (curIdx < s1VecLoop * s2VecLoop - 1) {
    set_flag(PIPE_MTE3, PIPE_MTE2, curEventId);
  }
}

#endif  // _FLASH_ATTENTION_SCORE_GRAD_S1S2_GS1_BN2S2_H_
