/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flash_attention_score_infer.h
 * \brief
 */

#ifndef FLASH_ATTENTION_SCORE_INFER_H_
#define FLASH_ATTENTION_SCORE_INFER_H_
#include "flash_attention_score_s1s2_const.h"
#include "vf/vf_flash_decode.h"
#include "infer_flash_attention_comm.h"
#include "infer_flash_attention_kvcache.h"
#include "infer_flash_attention_sparse.h"

template <typename INPUT_T, typename T = INPUT_T, ImplModeEnum implMode = ImplModeEnum::AA_HIGH_PRECISION,
          LayOutTypeEnum layout = LayOutTypeEnum::None, S1TemplateType s1TemplateType = S1TemplateType::Aligned128,
          S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
          DTemplateType dTemplateType = DTemplateType::Aligned128,
          DTemplateType dVTemplateType = DTemplateType::Aligned128, PseTypeEnum pseMode = PseTypeEnum::PSE_NONE_TYPE,
          bool hasAtten = false, bool hasDrop = false, bool hasRope = false, bool s2NonSplit = false,
          typename OUTPUT_T = INPUT_T, bool isInfer = false, bool isPa = false, bool isFd = false>
class FlashAttentionScoreInfer : public FlashAttentionScoreS1s2Const<FlashAttentionScoreInfer<INFER_SPEC>, INFER_SPEC> {
public:
    /* =====================常量==================== */
    static constexpr uint32_t bufferSizeByte32K = 32768;
    static constexpr uint32_t gSplitMax = 16;
    static constexpr bool POST_QUANT = IsSameType<OUTPUT_T, int8_t>::value;
    using BaseClass = FlashAttentionScoreS1s2Const<FlashAttentionScoreInfer<INFER_SPEC>, INFER_SPEC>;
    /* =====================GM变量==================== */
    __gm__ uint8_t *currentKey;    // pageattention需要
    __gm__ uint8_t *currentValue;  // pageattention需要
    __gm__ uint8_t *blocktablePtr; // pageattention需要
    GlobalTensor<int64_t> queryPaddingSizeGm;
    GlobalTensor<int64_t> kvPaddingSizeGm;
    GlobalTensor<float> softmaxLseGm;
    GlobalTensor<T> accumOutGm;
    GlobalTensor<T> softmaxFDMaxGm;
    GlobalTensor<T> softmaxFDSumGm;

    /* =====================UB变量==================== */
    TBuf<> lseTmpBuff;
    TQue<QuePosition::VECOUT, 1> softmaxLseQueue;
    TQue<QuePosition::VECOUT, 1> FDResOutputQue;
    TQue<QuePosition::VECIN, 1> accumOutInputQue;
    TQue<QuePosition::VECIN, 1> softmaxMaxInputQue; // FD
    TQue<QuePosition::VECIN, 1> softmaxSumInputQue; // FD

    __aicore__ inline void InitUniqueInput(__gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *dropMask,
                                           __gm__ uint8_t *softmaxMax, __gm__ uint8_t *softmaxSum,
                                           __gm__ uint8_t *actualSeqLengths, __gm__ uint8_t *actualSeqLengthsKv,
                                           __gm__ uint8_t *blockTable, __gm__ uint8_t *queryPaddingSize,
                                           __gm__ uint8_t *kvPaddingSize, __gm__ uint8_t *softmaxLse,
                                           __gm__ uint8_t *&workspace);
    __aicore__ inline void InitUniqueConstInfo(const InputParamsRegbase &inputParamsRegbase);
    __aicore__ inline void InitUniqueLocalBuffer();
    __aicore__ inline void InitUniqueRunInfo(RunInfo<isInfer> &runInfo, RunParamStr<isInfer> &runParam);
    __aicore__ inline void Process();
    __aicore__ inline void ProcessMainLoop();
    __aicore__ inline GlobalTensor<INPUT_T> GetKeyGm(RunInfo<isInfer> &runInfo);
    __aicore__ inline GlobalTensor<INPUT_T> GetValueGm(RunInfo<isInfer> &runInfo);
    __aicore__ inline void GenerateDropoutMask(RunInfo<isInfer> &runInfo, LocalTensor<uint8_t> &dropMaskUb)
    {
    }
    __aicore__ inline void SoftmaxDataCopyOut(RunInfo<isInfer> &runInfo, LocalTensor<float> &sumUb,
                                              LocalTensor<float> &maxUb);
    template <typename VEC2_RES_T>
    __aicore__ inline void CopyOutAttentionOut(RunInfo<isInfer> &runInfo, LocalTensor<VEC2_RES_T> &vec2ResUb,
                                               int64_t vec2S1Idx, int64_t vec2CalcSize);

private:
    __aicore__ inline void InitOutputSingleCore();
    __aicore__ inline void InitLseOutputSingleCore();
    __aicore__ inline void InitFDBuffers();
    __aicore__ inline void ComputeAxisIdxByBnAndGs1(int64_t bnIndex, int64_t gS1Index, int64_t &multiCoreInnerIdx,
                                                    RunParamStr<isInfer> &runParam);
    __aicore__ inline void FlashDecodeCompute();
    __aicore__ inline void GetActualSeqLenKV(int64_t boIdx, int64_t &actualSeqKvLen);
    __aicore__ inline void SoftmaxLseCopyOut(LocalTensor<float> &softmaxSumTmp, LocalTensor<float> &softmaxMaxTmp,
                                             RunInfo<isInfer> &runInfo);
    __aicore__ inline void CombineSplitKVRes(uint64_t attenOutOffset, uint32_t bIdx, uint32_t n2Idx);

    __aicore__ inline void ComputeScaleValue(LocalTensor<T> lseMaxUb, LocalTensor<T> lseSumUb, uint32_t splitSize,
                                             uint64_t lseOffset);

    __aicore__ inline void Bmm2FDOut(RunInfo<isInfer> &runInfo, LocalTensor<T> &vec2ResUb, int64_t vec2CalcSize);

    __aicore__ inline void CopyLseIn(uint32_t bIdx, uint32_t n2Idx, uint32_t startRow, uint32_t dealRowCount);

    __aicore__ inline void CopyFinalResOut(uint64_t attenOutOffset, LocalTensor<T> &accumOutLocal, uint32_t startRow,
                                           uint32_t dealRowCount);

    __aicore__ inline void CopyAccumOutIn(uint32_t bIdx, uint32_t n2Idx, uint32_t splitKVIndex, uint32_t startRow,
                                          uint32_t dealRowCount);

    __aicore__ inline void ComputeLogSumExpAndCopyToGm(RunInfo<isInfer> &runInfo);

    __aicore__ inline void ReduceFinalRes(uint32_t bIdx, uint32_t n2Idx, LocalTensor<T> &dst, LocalTensor<T> &lseLocal,
                                          uint32_t startRow, uint32_t dealRowCount);

    __aicore__ inline void ReduceFDDataCopyOut(uint64_t attenOutOffset, LocalTensor<OUTPUT_T> &attenOutUb,
                                               uint32_t startRow, uint32_t dealRowCount, uint32_t columnCount,
                                               uint32_t actualColumnCount);
};

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::InitUniqueInput(
    __gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *dropMask, __gm__ uint8_t *softmaxMax,
    __gm__ uint8_t *softmaxSum, __gm__ uint8_t *actualSeqLengths, __gm__ uint8_t *actualSeqLengthsKv,
    __gm__ uint8_t *blockTable, __gm__ uint8_t *queryPaddingSize, __gm__ uint8_t *kvPaddingSize,
    __gm__ uint8_t *softmaxLse, __gm__ uint8_t *&workspace)
{
    if (this->tilingData->inputParamsRegbase.fromFused) {
        ListTensorDesc keyListTensorDescInit((__gm__ void *)key);
        ListTensorDesc valueListTensorDescInit((__gm__ void *)value);
        currentKey = (__gm__ uint8_t *)keyListTensorDescInit.GetDataPtr<__gm__ uint8_t>(0);
        currentValue = (__gm__ uint8_t *)valueListTensorDescInit.GetDataPtr<__gm__ uint8_t>(0);
        if (this->tilingData->inputParamsRegbase.isKvContinuous == 1) {
            this->keyGm.SetGlobalBuffer((__gm__ INPUT_T *)currentKey);
            this->valueGm.SetGlobalBuffer((__gm__ INPUT_T *)currentValue);
        } else {
            this->keyGm.SetGlobalBuffer((__gm__ INPUT_T *)key);
            this->valueGm.SetGlobalBuffer((__gm__ INPUT_T *)value);
        }
    } else {
        this->keyGm.SetGlobalBuffer((__gm__ INPUT_T *)key);
        this->valueGm.SetGlobalBuffer((__gm__ INPUT_T *)value);
    }
    if constexpr (isPa) {
        blocktablePtr = blockTable;
    }

    if constexpr (isFd) {
        auto &inputParamsRegbase = this->tilingData->inputParamsRegbase;
        uint64_t accumOutSize = this->tilingData->inputParamsRegbase.accumOutSize;
        uint64_t logSumExpSize = this->tilingData->inputParamsRegbase.logSumExpSize;
        accumOutGm.SetGlobalBuffer((__gm__ T *)(workspace));
        workspace += accumOutSize * sizeof(float);
        softmaxFDMaxGm.SetGlobalBuffer((__gm__ float *)(workspace));
        workspace += logSumExpSize * sizeof(float);
        softmaxFDSumGm.SetGlobalBuffer((__gm__ float *)(workspace));
        workspace += logSumExpSize * sizeof(float);
    }

    if (this->constInfo.isQHasLeftPadding) {
        queryPaddingSizeGm.SetGlobalBuffer((__gm__ int64_t *)queryPaddingSize);
        this->constInfo.queryRightPaddingSize =
            (queryPaddingSizeGm.GetValue(0) > 0) ? queryPaddingSizeGm.GetValue(0) : 0;
    }
    if (this->constInfo.isKVHasLeftPadding) {
        kvPaddingSizeGm.SetGlobalBuffer((__gm__ int64_t *)kvPaddingSize);
        this->constInfo.kvRightPaddingSize = (kvPaddingSizeGm.GetValue(0) > 0) ? kvPaddingSizeGm.GetValue(0) : 0;
    }
    if (this->constInfo.isSoftmaxLseEnable) {
        softmaxLseGm.SetGlobalBuffer((__gm__ float *)softmaxLse);
    }
    if (!this->constInfo.isActualLenDimsNull) {
        this->qListGm.SetGlobalBuffer((__gm__ int64_t *)actualSeqLengths, this->tilingData->inputParamsRegbase.bSize);
        this->actualSeqQlenAddr = actualSeqLengths;
    }
    if (!this->constInfo.isActualLenDimsKVNull) {
        this->kvListGm.SetGlobalBuffer((__gm__ int64_t *)actualSeqLengthsKv,
                                       this->tilingData->inputParamsRegbase.bSize);
        this->actualSeqKvlenAddr = actualSeqLengthsKv;
    }
    if (this->tilingData->initOutputParams.needInit == 1) {
        InitOutputSingleCore();
        if (this->constInfo.isSoftmaxLseEnable) {
            InitLseOutputSingleCore();
        }
    }
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void
FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::InitUniqueConstInfo(const InputParamsRegbase &inputParamsRegbase)
{
    if constexpr (isFd) {
        this->constInfo.splitKVNum = inputParamsRegbase.kvSplitPart;
        this->constInfo.sInnerLoopSize = CeilDivision(this->constInfo.s2Size, this->constInfo.splitKVNum);
        this->constInfo.actualCombineLoopSize = CeilDivision(this->constInfo.s2Size, this->constInfo.sInnerLoopSize);
    }
    this->constInfo.aicIdx = this->blockIdx >> 1U;
    this->constInfo.preTokens = inputParamsRegbase.preTokens;
    this->constInfo.nextTokens = inputParamsRegbase.nextTokens;
    this->constInfo.isRowInvalid = inputParamsRegbase.isRowInvalid;
    this->constInfo.headNumRatio = inputParamsRegbase.headNumRatio;
    this->constInfo.ropeDSize = inputParamsRegbase.ropeHeadSize;
    this->constInfo.isGqa = inputParamsRegbase.isGqa;
    this->constInfo.n1RopeD = this->constInfo.gSize * this->constInfo.n2Size * this->constInfo.ropeDSize;
    this->constInfo.n2RopeD = this->constInfo.n2Size * this->constInfo.ropeDSize;
    this->constInfo.isKvContinuous = inputParamsRegbase.isKvContinuous;
    this->constInfo.actualSeqLenSize = inputParamsRegbase.actualSeqLengthsSize;
    this->constInfo.actualSeqLenKVSize = inputParamsRegbase.actualSeqLengthsKVSize;
    this->constInfo.isActualLenDimsNull = (inputParamsRegbase.isActualSeqLengthsNull == 1) ? true : false;
    this->constInfo.isActualLenDimsKVNull = (inputParamsRegbase.isActualSeqLengthsKVNull == 1) ? true : false;
    this->constInfo.isMaskMultiBatch = ((inputParamsRegbase.attenMaskShapeType == attenMaskBN2GS1S2) ||
                                        (inputParamsRegbase.attenMaskShapeType == attenMaskBN2GS1S2)) ?
                                           1 :
                                           0;
    this->constInfo.maskQsSize = inputParamsRegbase.attenMaskS1Size;
    this->constInfo.maskKVsSize = inputParamsRegbase.attenMaskS2Size;
    this->constInfo.isQHasLeftPadding = (inputParamsRegbase.isQHasLeftPadding == 1) ? true : false;
    this->constInfo.isKVHasLeftPadding = (inputParamsRegbase.isKVHasLeftPadding == 1) ? true : false;
    // pageAttention
    this->constInfo.blockTableDim2 = inputParamsRegbase.blockTableDim2;
    this->constInfo.blockSize = inputParamsRegbase.blockSize;
    this->constInfo.paLayoutType = inputParamsRegbase.paLayoutType;
    this->constInfo.paBlockNumSum = inputParamsRegbase.paBlockNumSum;

    this->constInfo.pseShiftTypeByteNum = 16U; // 16 for pse type byte num
    this->constInfo.typeByteNum = FA_BYTE_BLOCK / sizeof(INPUT_T);

    // service vector2
    this->constInfo.outputTypeByteNum = FA_BYTE_BLOCK / sizeof(OUTPUT_T);
    this->constInfo.isBSNDOut = inputParamsRegbase.isBSNDOut;
    if (this->constInfo.isBSNDOut == 1) {
        this->constInfo.attentionOutStride =
            (this->constInfo.n2Size * this->constInfo.gSize - 1) * this->constInfo.dSizeV * sizeof(OUTPUT_T);
    }

    // lse output
    this->constInfo.isSoftmaxLseEnable = inputParamsRegbase.isSoftMaxLseEnable;
    this->constInfo.totalSoftmaxLseOutputSize = this->tilingData->initOutputParams.totalSoftMaxLseOutputSize;
    this->constInfo.compressMode = inputParamsRegbase.attenMaskCompressMode;
    if ((!this->constInfo.isActualLenDimsNull) || (!this->constInfo.isActualLenDimsKVNull) ||
        this->constInfo.isQHasLeftPadding || this->constInfo.isKVHasLeftPadding ||
        (this->constInfo.isKvContinuous == 0)) {
        this->enableKVPrefetch = false;
    }
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::InitUniqueLocalBuffer()
{
    if (this->constInfo.isSoftmaxLseEnable) {
        // 8: 适配TND，每行的结果存为8个重复lse元素（32B对齐）
        this->pipe->InitBuffer(softmaxLseQueue, 1, (this->s1BaseSize >> 1U) * sizeof(float) * 8);
    }
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void
FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::InitUniqueRunInfo(RunInfo<isInfer> &runInfo,
                                                                      RunParamStr<isInfer> &runParam)
{
    InitTaskParamByRun<CHILD_SPEC_TEMPLATE_ARGS, BaseClass::useDn>(runInfo, runParam);
    ComputeOffset<CHILD_SPEC_TEMPLATE_ARGS, BaseClass::useDn>(runInfo, runParam, this->constInfo, runInfo.s2LoopCount);
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::ProcessMainLoop()
{
    int32_t actualCoreNums = this->tilingData->multiCoreParamsRegbase.coreNum;
    if constexpr (isFd) {
        actualCoreNums = this->tilingData->inputParamsRegbase.bSize * this->constInfo.n2Size *
                         this->constInfo.splitKVNum; // b * n2 * splitkv
    }
    int32_t aicIdx = this->blockIdx >> 1;
    if (aicIdx >= actualCoreNums) {
        return;
    }
    // 确定核内切分起点
    int64_t gS1StartIdx = 0;
    int64_t gS1EndIdx = 1;
    uint32_t bnStartIdx = 0;
    uint32_t bnEndIdx = 1;
    int64_t s2LoopStart = 0;
    int64_t s2LoopLimit = 0;

    if constexpr (!isFd) {
        bnStartIdx = this->tilingData->multiCoreParamsRegbase.bnStartIdx[aicIdx];
        gS1StartIdx = this->tilingData->multiCoreParamsRegbase.sparseStartIdx[aicIdx];
        if (likely((this->tilingData->multiCoreParamsRegbase.coreNum - 1) > aicIdx)) {
            bnEndIdx = this->tilingData->multiCoreParamsRegbase.bnStartIdx[aicIdx + 1];
            if (this->tilingData->multiCoreParamsRegbase.sparseStartIdx[aicIdx + 1] != 0) {
                bnEndIdx++;
            }
        } else {
            bnEndIdx = this->tilingData->inputParamsRegbase.bSize * this->constInfo.n2Size;
        }
    }
    int64_t taskId = 0;
    bool notThirdLast = true;
    bool notSecondLast = true;
    bool notLast = true;
    bool isLastBmm1 = false;
    LocalTensor<INPUT_T> scmTensor[2];
    RunInfo<isInfer> runInfo[4];
    RunParamStr<isInfer> runParam;

    if constexpr (isFd) {
        runParam.boIdx = (this->blockIdx >> 1) / (this->constInfo.n2Size * this->constInfo.splitKVNum);
        runParam.n2oIdx = ((this->blockIdx >> 1) / this->constInfo.splitKVNum) % this->constInfo.n2Size;
        bnStartIdx = runParam.boIdx * this->constInfo.n2Size + runParam.n2oIdx;
        bnEndIdx = bnStartIdx + 1;
    }
    int64_t multiCoreInnerIdx = 0;
    for (uint32_t bnIdx = bnStartIdx; bnIdx < bnEndIdx; bnIdx++) {
        bool lastBN = (bnIdx == bnEndIdx - 1);
        if constexpr (!isFd) {
            runParam.boIdx = bnIdx / this->constInfo.n2Size;
            runParam.n2oIdx = bnIdx % this->constInfo.n2Size;
        }
        ComputeParamBatch<CHILD_SPEC_TEMPLATE_ARGS, BaseClass::useDn>(runParam, this->constInfo, this->keyGm,
                                                                      this->qListGm, this->kvListGm);
        ComputeS1LoopInfo<CHILD_SPEC_TEMPLATE_ARGS, BaseClass::useDn>(runParam, this->constInfo, lastBN,
                                                                      this->tilingData);
        if constexpr (isFd) {
            if (this->constInfo.sInnerLoopSize * ((this->blockIdx >> 1) % this->constInfo.splitKVNum) >
                runParam.actualSeqLengthKVPerBatch) {
                runParam.actualSInnerLoopSize = 0;
            } else {
                int64_t tailSInnerLoopSize =
                    runParam.actualSeqLengthKVPerBatch -
                    this->constInfo.sInnerLoopSize * ((this->blockIdx >> 1) % this->constInfo.splitKVNum);
                runParam.actualSInnerLoopSize = tailSInnerLoopSize > this->constInfo.sInnerLoopSize ?
                                                    this->constInfo.sInnerLoopSize :
                                                    tailSInnerLoopSize;
            }
            runParam.s1LoopEnd = 1;
        }
        gS1EndIdx = runParam.s1LoopEnd;
        int64_t tempGS1End = lastBN ? (gS1EndIdx + 3) : gS1EndIdx;

        for (int64_t gS1Index = gS1StartIdx; gS1Index < tempGS1End; gS1Index++) {
            if (lastBN) {
                if (gS1Index == gS1EndIdx + 1) {
                    notSecondLast = false;
                } else if (gS1Index == gS1EndIdx + 2) {
                    notLast = false;
                } else if (gS1Index == gS1EndIdx) {
                    notThirdLast = false;
                }
            }
            s2LoopLimit = 0;
            runParam.s2LoopStartIdx = 0;
            bool notLastThreeLoop = notThirdLast && notSecondLast && notLast;
            bool notLastTwoLoop = notSecondLast && notLast;
            if (notLastThreeLoop) {
                bool s1NeedCalc = ComputeParamS1<CHILD_SPEC_TEMPLATE_ARGS, BaseClass::useDn>(
                    runParam, this->constInfo, gS1Index, this->qListGm, this->pseInfo);
                bool s2NeedCalc =
                    ComputeS2LoopInfo<CHILD_SPEC_TEMPLATE_ARGS, BaseClass::useDn>(runParam, this->constInfo);
                bool lastLoopThisCore = lastBN && (gS1Index == tempGS1End - 1);
                // s1和s2有任意一个不需要算, 则continue, 如果是当前核最后一次循环，则补充计算taskIdx+2的部分
                if ((!s1NeedCalc || !s2NeedCalc) && !lastLoopThisCore) {
                    continue;
                }
                this->ComputeAxisIdxByBnAndGs1(bnIdx, gS1Index, multiCoreInnerIdx, runParam);
                s2LoopLimit = runParam.s2LoopEndIdx - 1;
                if (lastBN && gS1Index == (gS1EndIdx - 1)) {
                    isLastBmm1 = true;
                }
            }
            FAFlagDataWhole<hasRope> flag = {0};
            for (int64_t s2LoopCount = runParam.s2LoopStartIdx; s2LoopCount <= s2LoopLimit; s2LoopCount++) {
                if (taskId >= 1 && notLastTwoLoop) {
                    this->WaitBmm1Result();
                }

                if (notLastThreeLoop) {
                    this->SetRunInfo(runInfo[taskId & 3], runParam, taskId, s2LoopCount, s2LoopLimit,
                                     multiCoreInnerIdx);

                    this->IterateBmm1(runInfo[taskId & 3], runParam, flag, isLastBmm1 && (s2LoopCount == s2LoopLimit));
                }
                if (taskId >= 1 && notLastTwoLoop) {
                    this->ProcessVec1(runInfo[(taskId + 3) & 3], scmTensor[taskId & 1]);
                }

                if (taskId > 1 && notLast) {
                    this->IterateBmm2(runInfo[(taskId + 2) & 3], scmTensor[!(taskId & 1)]);
                }

                if (taskId > 2) {
                    this->WaitBmm2Result();
                    this->ProcessVec2(runInfo[(taskId + 1) & 3]);
                }
                taskId++;
            }
        }
        gS1StartIdx = 0;
    }
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::Process()
{
    ProcessMainLoop();
    if constexpr (isFd) {
        SyncAll();
        InitFDBuffers();
        FlashDecodeCompute();
    }
}

CHILD_SPEC_TEMPLATE
__aicore__ inline GlobalTensor<INPUT_T>
FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::GetKeyGm(RunInfo<isInfer> &runInfo)
{
    GlobalTensor<INPUT_T> tempKeyGm = this->keyGm;
    IterateAllPreProcess<CHILD_SPEC_TEMPLATE_ARGS, BaseClass::useDn>(runInfo, this->constInfo, this->keyGm, tempKeyGm);
    return tempKeyGm;
}

CHILD_SPEC_TEMPLATE
__aicore__ inline GlobalTensor<INPUT_T>
FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::GetValueGm(RunInfo<isInfer> &runInfo)
{
    GlobalTensor<INPUT_T> tempValueGm = this->valueGm;
    IterateAllPreProcess<CHILD_SPEC_TEMPLATE_ARGS, BaseClass::useDn>(runInfo, this->constInfo, this->valueGm,
                                                                     tempValueGm);
    return tempValueGm;
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::SoftmaxDataCopyOut(RunInfo<isInfer> &runInfo,
                                                                                              LocalTensor<float> &sumUb,
                                                                                              LocalTensor<float> &maxUb)
{
    if constexpr (isFd) {
        ComputeLogSumExpAndCopyToGm(runInfo);
        return;
    }
    SoftmaxLseCopyOut(sumUb, maxUb, runInfo);
}

CHILD_SPEC_TEMPLATE
template <typename VEC2_RES_T>
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::CopyOutAttentionOut(
    RunInfo<isInfer> &runInfo, LocalTensor<VEC2_RES_T> &vec2ResUb, int64_t vec2S1Idx, int64_t vec2CalcSize)
{
    if constexpr (isFd) {
        Bmm2FDOut(runInfo, vec2ResUb, vec2CalcSize);
    } else {
        this->Bmm2DataCopyOut(runInfo, vec2ResUb, vec2S1Idx, vec2CalcSize);
    }
}

// =========================================== private functions ===========================================
CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::InitOutputSingleCore()
{
    auto &initParams = this->tilingData->initOutputParams;
    uint32_t tailSize = initParams.totalOutputSize - this->blockIdx * initParams.singleCoreSize;
    uint32_t singleInitOutputSize = tailSize < initParams.singleCoreSize ? tailSize : initParams.singleCoreSize;
    InitOutput<OUTPUT_T>(this->attentionOutGm[this->blockIdx * initParams.singleCoreSize], singleInitOutputSize, 0.0);
    SyncAll();
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::InitLseOutputSingleCore()
{
    int64_t tmpBlockIdx = this->blockIdx;
    int64_t coreNum = GetBlockNum() * GetTaskRation();
    auto &initParams = this->tilingData->initOutputParams;
    if (coreNum != 0 && tmpBlockIdx < coreNum) {
        int64_t singleCoreLseSize = initParams.totalSoftMaxLseOutputSize / coreNum;
        uint32_t tailSize = initParams.totalSoftMaxLseOutputSize - this->blockIdx * singleCoreLseSize;
        uint32_t singleInitLseSize = tailSize < singleCoreLseSize ? tailSize : singleCoreLseSize;
        InitOutput<float>(softmaxLseGm[tmpBlockIdx * singleCoreLseSize], singleInitLseSize,
                          3e+99); // 3e+99:set the value of invalid batch to inf
        SyncAll();
    }
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::InitFDBuffers()
{
    this->pipe->Reset();
    this->pipe->InitBuffer(lseTmpBuff, bufferSizeByte32K);
    this->pipe->InitBuffer(softmaxMaxInputQue, 1, bufferSizeByte32K);
    this->pipe->InitBuffer(softmaxSumInputQue, 1, bufferSizeByte32K);
    this->pipe->InitBuffer(FDResOutputQue, 1, bufferSizeByte32K);
    this->pipe->InitBuffer(accumOutInputQue, 1, bufferSizeByte32K);
    if (this->constInfo.isSoftmaxLseEnable) {
        // 8: 适配TND, 每行结果存为8个重复lse元素(32B对齐)
        this->pipe->InitBuffer(softmaxLseQueue, 1, (this->s1BaseSize >> 1U) * sizeof(float) * 8);
    }
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::ComputeAxisIdxByBnAndGs1(
    int64_t bnIndex, int64_t gS1Index, int64_t &multiCoreInnerIdx, RunParamStr<isInfer> &runParam)
{
    // 计算轴的idx
    runParam.goIdx = gS1Index / this->constInfo.s1OuterSize;
    runParam.s1oIdx = gS1Index % this->constInfo.s1OuterSize;
    multiCoreInnerIdx++;
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::FlashDecodeCompute()
{
    int64_t bIdx = this->blockIdx / this->constInfo.n2Size;
    int64_t n2Idx = this->blockIdx % this->constInfo.n2Size;
    int64_t batchSize = this->tilingData->inputParamsRegbase.bSize;
    if (this->blockIdx >= batchSize * this->constInfo.n2Size) {
        return;
    }
    int64_t actualSeqLen;
    GetActualSeqLenKV(bIdx, actualSeqLen);
    if (actualSeqLen == 0) {
        return;
    }
    uint64_t attenOutOffset = (uint64_t)bIdx * this->constInfo.n2GDv + n2Idx * this->constInfo.gDv;
    CombineSplitKVRes(attenOutOffset, bIdx, n2Idx);
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::GetActualSeqLenKV(int64_t boIdx,
                                                                                             int64_t &actualSeqLen)
{
    int64_t actualSeqKVMin = 1;
    int64_t s2InCurrentBatch;
    if (this->constInfo.isKvContinuous == 0) {
        ListTensorDesc keyListTensorDesc((__gm__ void *)this->keyGm.GetPhyAddr());
        AscendC::TensorDesc<__gm__ uint8_t> kvTensorDesc;
        uint64_t dimInfo[4];
        kvTensorDesc.SetShapeAddr(&dimInfo[0]);
        keyListTensorDesc.GetDesc(kvTensorDesc, boIdx);
        if constexpr (layout == LayOutTypeEnum::LAYOUT_BNSD) {
            s2InCurrentBatch = kvTensorDesc.GetShape(2);
        } else {
            s2InCurrentBatch = kvTensorDesc.GetShape(1);
        }
    }
    if (this->constInfo.isActualLenDimsKVNull) {
        actualSeqLen = (this->constInfo.isKvContinuous == 1) ? this->constInfo.s2Size : s2InCurrentBatch;
    } else {
        actualSeqLen = (this->constInfo.actualSeqLenKVSize == actualSeqKVMin) ? this->kvListGm.GetValue(0) :
                                                                                this->kvListGm.GetValue(boIdx);
    }
    if (this->constInfo.isKVHasLeftPadding) {
        int64_t kvLeftPaddingSize = this->constInfo.s2Size - actualSeqLen - this->constInfo.kvRightPaddingSize;
        if (kvLeftPaddingSize < 0) {
            actualSeqLen = 0;
        }
    }
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::SoftmaxLseCopyOut(
    LocalTensor<float> &softmaxSumTmp, LocalTensor<float> &softmaxMaxTmp, RunInfo<isInfer> &runInfo)
{
    if (unlikely(runInfo.halfS1RealSize == 0)) {
        return;
    }

    if (!this->constInfo.isSoftmaxLseEnable) {
        return;
    }
    LocalTensor<float> lseUb = this->softmaxLseQueue.template AllocTensor<float>();
    ComputeLseOutputVF(lseUb, softmaxSumTmp, softmaxMaxTmp, runInfo.halfS1RealSize);
    softmaxLseQueue.template EnQue(lseUb);
    softmaxLseQueue.DeQue<float>();
    DataCopyExtParams intriParams1;
    intriParams1.blockLen = sizeof(float);
    intriParams1.blockCount = runInfo.halfS1RealSize;
    intriParams1.srcStride = 0;
    if (layout == LayOutTypeEnum::LAYOUT_TND) {
        intriParams1.dstStride = sizeof(float) * (this->constInfo.n2G - 1);
    } else {
        intriParams1.dstStride = 0;
    }
    DataCopyPad(this->softmaxLseGm[runInfo.softmaxLseOffset], lseUb, intriParams1);
    softmaxLseQueue.FreeTensor(lseUb);
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::CombineSplitKVRes(uint64_t attenOutOffset,
                                                                                             uint32_t bIdx,
                                                                                             uint32_t n2Idx)
{
    uint32_t gSplitSizeLse =
        bufferSizeByte32K / (FA_BYTE_BLOCK * this->constInfo.splitKVNum); // 32K / (splitKVNum * 32B)
    uint32_t gSplitSizeAccumOut = bufferSizeByte32K / sizeof(float) / (uint32_t)dVTemplateType;
    // 取两者较小的，用来切g，保证ub够用
    uint32_t gSplitSize = (gSplitSizeLse < gSplitSizeAccumOut) ? gSplitSizeLse : gSplitSizeAccumOut;
    if (this->constInfo.gSize > gSplitMax) {
        gSplitSize = (gSplitSize > gSplitMax) ? gSplitMax : gSplitSize;
    } else {
        gSplitSize = (gSplitSize > this->constInfo.gSize) ? this->constInfo.gSize : gSplitSize;
    }
    uint32_t loopCount = CeilDivision(this->constInfo.gSize, gSplitSize);
    uint32_t tailSplitSize = this->constInfo.gSize - (loopCount - 1) * gSplitSize;
    uint64_t lseOffset = 0;

    // 尾块与非尾块都使用这些ub，减少处理次数
    LocalTensor<T> lseMaxUb = lseTmpBuff.Get<T>(); // 复用内存
    uint32_t shapeArray[] = {(uint32_t)gSplitSize, fp32BaseSize};
    lseMaxUb.SetShapeInfo(ShapeInfo(2, shapeArray, DataFormat::ND)); // 2 for shape

    // 非尾块处理
    for (uint32_t i = 0; i < loopCount - 1; i++) {
        uint32_t startRow = i * gSplitSize;
        CopyLseIn(bIdx, n2Idx, startRow, gSplitSize);
        LocalTensor<T> softmaxMaxLocal = softmaxMaxInputQue.DeQue<T>();
        // 内存复用，同时作为输出 scale 值
        LocalTensor<T> softmaxSumLocal = softmaxSumInputQue.DeQue<T>();

        lseOffset = (bIdx * this->constInfo.n2Size + n2Idx) * this->constInfo.gSize + i * gSplitSize;
        ComputeScaleValue(softmaxMaxLocal, softmaxSumLocal, gSplitSize, lseOffset);

        LocalTensor<T> tmp1 = lseMaxUb;
        ReduceFinalRes(bIdx, n2Idx, tmp1, softmaxSumLocal, startRow, gSplitSize);

        softmaxMaxInputQue.FreeTensor(softmaxMaxLocal);
        softmaxSumInputQue.FreeTensor(softmaxSumLocal);
        CopyFinalResOut(attenOutOffset, tmp1, startRow, gSplitSize);
    }
    // 尾块处理
    if (tailSplitSize > 0) {
        uint32_t startRow = (loopCount - 1) * gSplitSize;
        CopyLseIn(bIdx, n2Idx, startRow, tailSplitSize);
        LocalTensor<T> softmaxMaxLocal = softmaxMaxInputQue.DeQue<T>();
        // 内存复用，同时作为输出 scale 值
        LocalTensor<T> softmaxSumLocal = softmaxSumInputQue.DeQue<T>();

        lseOffset = (bIdx * this->constInfo.n2Size + n2Idx) * this->constInfo.gSize + (loopCount - 1) * gSplitSize;
        ComputeScaleValue(softmaxMaxLocal, softmaxSumLocal, tailSplitSize, lseOffset);

        LocalTensor<T> tmp1 = lseMaxUb;
        ReduceFinalRes(bIdx, n2Idx, tmp1, softmaxSumLocal, startRow, tailSplitSize);

        softmaxMaxInputQue.FreeTensor(softmaxMaxLocal);
        softmaxSumInputQue.FreeTensor(softmaxSumLocal);
        CopyFinalResOut(attenOutOffset, tmp1, startRow, tailSplitSize);
    }
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::ComputeScaleValue(LocalTensor<T> lseMaxUb,
                                                                                             LocalTensor<T> lseSumUb,
                                                                                             uint32_t splitSize,
                                                                                             uint64_t lseOffset)
{
    LocalTensor<T> lseOutputUb;
    if (this->constInfo.isSoftmaxLseEnable) {
        lseOutputUb = softmaxLseQueue.template AllocTensor<T>();
    }
    ComputeScaleValue_VF(lseMaxUb, lseSumUb, lseOutputUb, splitSize, this->constInfo.actualCombineLoopSize,
                         this->constInfo.isSoftmaxLseEnable);
    if (this->constInfo.isSoftmaxLseEnable) {
        softmaxLseQueue.template EnQue<T>(lseOutputUb);
        softmaxLseQueue.DeQue<T>();
        DataCopyExtParams intriParams1;
        intriParams1.blockLen = sizeof(float);
        intriParams1.blockCount = splitSize;
        intriParams1.srcStride = 0;
        intriParams1.dstStride = 0;
        DataCopyPad(softmaxLseGm[lseOffset], lseOutputUb, intriParams1);
        softmaxLseQueue.FreeTensor(lseOutputUb);
    }
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::Bmm2FDOut(RunInfo<isInfer> &runInfo,
                                                                                     LocalTensor<T> &vec2ResUb,
                                                                                     int64_t vec2CalcSize)
{
    LocalTensor<T> attenOut;
    int64_t dSizeAligned64 = (int64_t)dVTemplateType;

    this->stage2OutQue[runInfo.taskIdMod2].template EnQue(vec2ResUb);
    this->stage2OutQue[runInfo.taskIdMod2].template DeQue<OUTPUT_T>();
    attenOut = vec2ResUb;

    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = runInfo.halfS1RealSize;
    dataCopyParams.blockLen = this->constInfo.dSizeV * sizeof(T);
    dataCopyParams.srcStride = (dSizeAligned64 - this->constInfo.dSizeV) / (FA_BYTE_BLOCK / sizeof(T));
    dataCopyParams.dstStride = 0;

    uint32_t mStart = this->constInfo.subBlockIdx * runInfo.firstHalfS1RealSize;
    size_t base = (runInfo.boIdx * this->constInfo.n2Size * this->constInfo.gSize * this->constInfo.dSizeV +
                   runInfo.n2oIdx * this->constInfo.gSize * this->constInfo.dSizeV) *
                      this->constInfo.splitKVNum +
                  mStart * this->constInfo.dSizeV;

    DataCopyPad(this->accumOutGm[base + runInfo.flashDecodeS2Idx * this->constInfo.gSize * this->constInfo.dSizeV],
                attenOut, dataCopyParams);
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::CopyLseIn(uint32_t bIdx, uint32_t n2Idx,
                                                                                     uint32_t startRow,
                                                                                     uint32_t dealRowCount)
{
    LocalTensor<T> softmaxMaxLocal = softmaxMaxInputQue.AllocTensor<T>();
    LocalTensor<T> softmaxSumLocal = softmaxSumInputQue.AllocTensor<T>();

    DataCopyExtParams copyInParams;
    DataCopyPadExtParams<T> copyInPadParams;
    copyInParams.blockCount = this->constInfo.splitKVNum;
    copyInParams.blockLen = dealRowCount * fp32BaseSize * sizeof(T);
    copyInParams.srcStride = (this->constInfo.gSize - dealRowCount) * fp32BaseSize * sizeof(T);
    copyInParams.dstStride = 0;

    copyInPadParams.isPad = false;
    copyInPadParams.leftPadding = 0;
    copyInPadParams.rightPadding = 0;
    copyInPadParams.paddingValue = 0;

    uint64_t combineLseOffset =
        ((uint64_t)bIdx * this->constInfo.n2Size * this->constInfo.splitKVNum + n2Idx * this->constInfo.splitKVNum) *
            this->constInfo.gSize * fp32BaseSize +
        startRow * fp32BaseSize;

    DataCopyPad(softmaxMaxLocal, softmaxFDMaxGm[combineLseOffset], copyInParams, copyInPadParams);
    DataCopyPad(softmaxSumLocal, softmaxFDSumGm[combineLseOffset], copyInParams, copyInPadParams);
    softmaxMaxInputQue.EnQue(softmaxMaxLocal);
    softmaxSumInputQue.EnQue(softmaxSumLocal);
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::CopyFinalResOut(
    uint64_t attenOutOffset, LocalTensor<T> &accumOutLocal, uint32_t startRow, uint32_t dealRowCount)
{
    if constexpr (!POST_QUANT) {
        LocalTensor<OUTPUT_T> tmpBmm2ResCastTensor = FDResOutputQue.AllocTensor<OUTPUT_T>(); // 复用内存
        uint32_t dSizeAligned64 = (uint32_t)dVTemplateType;
        uint32_t shapeArray[] = {(uint32_t)dealRowCount, dSizeAligned64};
        tmpBmm2ResCastTensor.SetShapeInfo(ShapeInfo(2, shapeArray, DataFormat::ND)); // 2 for shape
        Cast(tmpBmm2ResCastTensor, accumOutLocal, AscendC::RoundMode::CAST_ROUND, dealRowCount * dSizeAligned64);

        FDResOutputQue.EnQue(tmpBmm2ResCastTensor);
        FDResOutputQue.DeQue<OUTPUT_T>();
        ReduceFDDataCopyOut(attenOutOffset, tmpBmm2ResCastTensor, startRow, dealRowCount, dSizeAligned64,
                            this->constInfo.dSizeV);
        FDResOutputQue.FreeTensor(tmpBmm2ResCastTensor);
    } else {
    }
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::ReduceFinalRes(uint32_t bIdx, uint32_t n2Idx,
                                                                                          LocalTensor<T> &dst,
                                                                                          LocalTensor<T> &lseLocal,
                                                                                          uint32_t startRow,
                                                                                          uint32_t dealRowCount)
{
    for (uint32_t j = 0; j < this->constInfo.actualCombineLoopSize; ++j) {
        // 第一次，mul结果直接放到dst里
        CopyAccumOutIn(bIdx, n2Idx, j, startRow, dealRowCount);
        LocalTensor<T> accumOutLocal = accumOutInputQue.DeQue<T>();
        ReduceFinalRes_const_VF<T, (uint32_t)dVTemplateType>(dst, lseLocal, accumOutLocal, dealRowCount, j);
        accumOutInputQue.FreeTensor(accumOutLocal);
    }
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::CopyAccumOutIn(uint32_t bIdx, uint32_t n2Idx,
                                                                                          uint32_t splitKVIndex,
                                                                                          uint32_t startRow,
                                                                                          uint32_t dealRowCount)
{
    LocalTensor<T> accumOutLocal = accumOutInputQue.AllocTensor<T>();

    DataCopyExtParams copyInParams;
    DataCopyPadExtParams<T> copyInPadParams;
    copyInParams.blockCount = dealRowCount;
    copyInParams.blockLen = this->constInfo.dSizeV * sizeof(T);
    copyInParams.srcStride = 0;
    copyInParams.dstStride = ((int64_t)dVTemplateType - this->constInfo.dSizeV) / 8; // 8 for align factor

    copyInPadParams.isPad = true;
    copyInPadParams.leftPadding = 0;
    copyInPadParams.rightPadding = ((int64_t)dVTemplateType - this->constInfo.dSizeV) % 8; // 8 for align factor
    copyInPadParams.paddingValue = 0;

    uint64_t combineAccumOutOffset = ((uint64_t)bIdx * this->constInfo.n2Size * this->constInfo.splitKVNum +
                                      n2Idx * this->constInfo.splitKVNum + splitKVIndex) *
                                         this->constInfo.gSize * this->constInfo.dSizeV +
                                     startRow * this->constInfo.dSizeV;
    DataCopyPad(accumOutLocal, this->accumOutGm[combineAccumOutOffset], copyInParams, copyInPadParams);
    accumOutInputQue.EnQue(accumOutLocal);
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void
FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::ComputeLogSumExpAndCopyToGm(RunInfo<isInfer> &runInfo)
{
    if (unlikely(runInfo.halfS1RealSize == 0)) {
        return;
    }
    int64_t bOffset;
    int64_t n2Offset;
    int64_t gOffset;
    if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        bOffset = this->constInfo.n2G * runInfo.s1SizeAcc;
        n2Offset = runInfo.n2oIdx * this->constInfo.gSize * runInfo.s1SizeThisBatch;
        gOffset = runInfo.goIdx * runInfo.s1SizeThisBatch;
    } else {
        bOffset = runInfo.boIdx * this->constInfo.n2GS1;
        n2Offset = runInfo.n2oIdx * this->constInfo.gS1;
        gOffset = runInfo.goIdx * this->constInfo.s1Size;
    }
    int64_t s1Offset = runInfo.s1oIdx * this->s1BaseSize + this->constInfo.subBlockIdx * runInfo.firstHalfS1RealSize;
    int64_t calculateSize = runInfo.halfS1RealSize * fp32BaseSize;
    uint32_t mStart = this->constInfo.subBlockIdx * runInfo.firstHalfS1RealSize;
    size_t gmOffset =
        runInfo.boIdx * this->constInfo.n2Size * this->constInfo.splitKVNum * this->constInfo.gSize * fp32BaseSize +
        runInfo.n2oIdx * this->constInfo.splitKVNum * this->constInfo.gSize * fp32BaseSize +
        runInfo.flashDecodeS2Idx * this->constInfo.gSize * fp32BaseSize + mStart * fp32BaseSize;
    // Copy sum to gm
    this->BroadCastAndCopyOut(runInfo, softmaxFDSumGm, softmaxFDMaxGm, gmOffset, calculateSize);
}

CHILD_SPEC_TEMPLATE
__aicore__ inline void FlashAttentionScoreInfer<CHILD_SPEC_TEMPLATE_ARGS>::ReduceFDDataCopyOut(
    uint64_t attenOutOffset, LocalTensor<OUTPUT_T> &attenOutUb, uint32_t startRow, uint32_t dealRowCount,
    uint32_t columnCount, uint32_t actualColumnCount)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = dealRowCount;
    dataCopyParams.blockLen = actualColumnCount * sizeof(OUTPUT_T);
    dataCopyParams.srcStride = (columnCount - actualColumnCount) / (FA_BYTE_BLOCK / sizeof(OUTPUT_T));
    dataCopyParams.dstStride = 0;
    DataCopyPad(this->attentionOutGm[attenOutOffset + startRow * actualColumnCount], attenOutUb, dataCopyParams);
}
#endif