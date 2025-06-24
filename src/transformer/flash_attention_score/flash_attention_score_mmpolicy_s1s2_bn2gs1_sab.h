/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flash_attention_score_mmpolicy_s1s2_bn2gs1_sab.h
 * \brief
 */

#ifndef FLASH_ATTENTION_SCORE_MMPOLICY_S1S2_BN2GS1_SAB_H
#define FLASH_ATTENTION_SCORE_MMPOLICY_S1S2_BN2GS1_SAB_H

#include "flash_attention_score_s1s2_bn2gs1_sab.h"

// INPUT_T - means data type for input
// T       - means data type when calc
template <ImplModeEnum implMode, LayOutTypeEnum layOutType, bool hasPse, bool hasAtten, bool hasDrop, typename INPUT_T,
          typename T = INPUT_T, CubeFormat bmm1Format = CubeFormat::ND,
          MmPolicyType mmPolicyType = MmPolicyType::NORMAL, bool hasRope = false>
class FlashAttentionScoreMMPolicyS1s2Bn2gs1SameAB 
    : public FlashAttentionScoreS1s2Bn2gs1SameAB<implMode, layOutType, hasPse, hasAtten, hasDrop, INPUT_T, T,
                                           bmm1Format, mmPolicyType, hasRope> {
public:
    __aicore__ inline FlashAttentionScoreMMPolicyS1s2Bn2gs1SameAB(){};

    __aicore__ inline void Process();

    // define matmul
    using a1Type = MatmulType<TPosition::GM, CubeFormat::ND, INPUT_T, false, LayoutMode::NONE, true>;
    using b1Type = MatmulType<TPosition::GM, CubeFormat::ND, INPUT_T, true,  LayoutMode::NONE, true>;
    using bias1Type = MatmulType<TPosition::GM, CubeFormat::ND, float>;
    using c1Type = MatmulType<TPosition::GM, CubeFormat::ND, T>;
    matmul::Matmul<a1Type, b1Type, c1Type, bias1Type, CFG_EXCEED,
                   matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>,
                   MatmulPolicySelector<mmPolicyType>::template Result> bmm1;

    using c1NzType = MatmulType<TPosition::GM, CubeFormat::NZ, T>;
    matmul::Matmul<a1Type, b1Type, c1NzType, bias1Type, CFG_EXCEED,
                   matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>,
                   MatmulPolicySelector<mmPolicyType>::template Result> bmm1Nz;

    // define batchmatmul
    using a2Type = MatmulType<TPosition::GM, CubeFormat::NZ, INPUT_T, false, LayoutMode::NONE, true>;
    using b2Type = MatmulType<TPosition::GM, CubeFormat::ND, INPUT_T, false, LayoutMode::NONE, true>;
    using bias2Type = MatmulType<TPosition::GM, CubeFormat::ND, float>;
    using c2NzType = MatmulType<TPosition::GM, CubeFormat::NZ, T>;
    matmul::Matmul<a2Type, b2Type, c2NzType, bias2Type, CFG_EXCEED,
                   matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>,
                   MatmulPolicySelector<mmPolicyType>::template Result> bmm2;

protected:
    __aicore__ inline void WaitBmm1Result(SplitSameABExtraInfo &extraInfo);
    __aicore__ inline void WaitBmm2Result(SplitSameABExtraInfo &extraInfo);
    __aicore__ inline void IterateBmm2(SplitSameABExtraInfo &extraInfo,
                                       matmul::Matmul<a2Type, b2Type, c2NzType, bias2Type, CFG_EXCEED,
                                       matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>,
                                       MatmulPolicySelector<mmPolicyType>::template Result> &bmm2);
    template <typename T2>
    __aicore__ inline void IterateBmm1(SplitSameABExtraInfo &extraInfo,
                                       matmul::Matmul<a1Type, b1Type, T2, bias1Type, CFG_EXCEED,
                                       matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>,
                                       MatmulPolicySelector<mmPolicyType>::template Result> &bmm1);
    template <typename T2>
    __aicore__ inline void Bmm1SetTensorA(SplitSameABExtraInfo &extraInfo,
                                          matmul::Matmul<a1Type, b1Type, T2, bias1Type, CFG_EXCEED,
                                          matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>,
                                          MatmulPolicySelector<mmPolicyType>::template Result> &bmm1);
    template <typename T2>
    __aicore__ inline void Bmm1SetTensorARope(SplitSameABExtraInfo &extraInfo,
                                          matmul::Matmul<a1Type, b1Type, T2, bias1Type, CFG_EXCEED,
                                          matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>,
                                          MatmulPolicySelector<mmPolicyType>::template Result> &bmm1);
    template <typename T2>
    __aicore__ inline void SetBmm1TensorB(SplitSameABExtraInfo &extraInfo,
                                          matmul::Matmul<a1Type, b1Type, T2, bias1Type, CFG_EXCEED,
                                          matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>,
                                          MatmulPolicySelector<mmPolicyType>::template Result> &bmm1);
    template <typename T2>
    __aicore__ inline void SetBmm1TensorBRope(SplitSameABExtraInfo &extraInfo,
                                          matmul::Matmul<a1Type, b1Type, T2, bias1Type, CFG_EXCEED,
                                          matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>,
                                          MatmulPolicySelector<mmPolicyType>::template Result> &bmm1);
};

template <ImplModeEnum implMode, LayOutTypeEnum layOutType, bool hasPse, bool hasAtten, bool hasDrop, typename INPUT_T,
          typename T, CubeFormat bmm1Format, MmPolicyType mmPolicyType, bool hasRope>
__aicore__ inline void FlashAttentionScoreMMPolicyS1s2Bn2gs1SameAB<implMode, layOutType, hasPse, hasAtten, hasDrop, INPUT_T, T,
                                                        bmm1Format, mmPolicyType, hasRope>::Process()
{
    // 确定核内切分起点
    int64_t multiCoreInnerOffset = this->cubeBlockIdx * this->tilingData->multiCoreParams.splitFactorSize;
    int64_t multiCoreInnerLimit = multiCoreInnerOffset + this->tilingData->multiCoreParams.splitFactorSize;
    if (this->tilingData->multiCoreParams.totalSize < multiCoreInnerLimit) {
        multiCoreInnerLimit = this->tilingData->multiCoreParams.totalSize;
    }
    // 计算sparse场景下s1的循环范围
    this->GetS1LoopRange(multiCoreInnerOffset, multiCoreInnerLimit);

    SplitSameABExtraInfo extraInfo[3];
    int64_t taskId = 0;
    event_t eventIdMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));

    bool notSecondLast = true;
    bool notLast = true;
    multiCoreInnerLimit += 2;
    for (int64_t multiCoreInnerIdx = multiCoreInnerOffset; multiCoreInnerIdx < multiCoreInnerLimit;
            ++multiCoreInnerIdx) {
        if (multiCoreInnerIdx == multiCoreInnerLimit - 2) {
            notSecondLast = false;
        } else if (multiCoreInnerIdx == multiCoreInnerLimit - 1) {
            notLast = false;
        }

        int64_t s2LoopLimit;
        this->softMaxCheckRes = SOFTMAX_CHECK_RES_DEFAULT_VALUE;
        bool notLastTwoLoop = notSecondLast && notLast;
        if (notLastTwoLoop) {
            this->ComputeAxisIdx(multiCoreInnerIdx);

            // s2轴循环计数, 支持sparse和非sparse场景
            this->GetS2LoopRange();
            s2LoopLimit = CeilDiv(this->s2EndIdx - this->s2StartIdx, this->s2BaseNratioSize) - 1;
        } else {
            s2LoopLimit = 0;
        }
        for (int64_t s2LoopCount = 0; s2LoopCount <= s2LoopLimit; ++s2LoopCount) {
            if (taskId >= 1 && notLast) {
                // 对应extraInfo[(i+2)%3]
                WaitBmm1Result(extraInfo[(taskId + 2) % 3]);
            }

            if (notLastTwoLoop) {
                this->SetExtraInfo(extraInfo[taskId % 3], taskId, s2LoopCount, s2LoopLimit, multiCoreInnerIdx);
                if constexpr (bmm1Format == CubeFormat::NZ) {
                    if (extraInfo[taskId % 3].needNz2Nd == 1) {
                        this->IterateBmm1(extraInfo[taskId % 3], this->bmm1Nz);
                    } else {
                        this->IterateBmm1(extraInfo[taskId % 3], this->bmm1);
                    }
                } else {
                    this->IterateBmm1(extraInfo[taskId % 3], this->bmm1);
                }
            }

            if (taskId > 0 && notLast) {
                this->ProcessVec1(extraInfo[(taskId + 2) % 3]);
                SetFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
            }

            if (taskId > 1) {
                // 对应extraInfo[(i+1)%3]
                WaitBmm2Result(extraInfo[(taskId + 1) % 3]);
            }

            if (taskId > 0 && notLast) {
                WaitFlag<HardEvent::MTE3_MTE2>(eventIdMte3ToMte2);
                this->IterateBmm2(extraInfo[(taskId + 2) % 3], this->bmm2);
            }

            if (taskId > 1) {
                this->ProcessVec2(extraInfo[(taskId + 1) % 3]);
            }
            taskId++;
        }
    }
};

template <ImplModeEnum implMode, LayOutTypeEnum layOutType, bool hasPse, bool hasAtten, bool hasDrop, typename INPUT_T,
          typename T, CubeFormat bmm1Format, MmPolicyType mmPolicyType, bool hasRope>
__aicore__ inline void
FlashAttentionScoreMMPolicyS1s2Bn2gs1SameAB<implMode, layOutType, hasPse, hasAtten, hasDrop, INPUT_T, T,
                                bmm1Format, mmPolicyType, hasRope>::WaitBmm1Result(SplitSameABExtraInfo &extraInfo)
{
    if constexpr (bmm1Format == CubeFormat::NZ) {
        if (extraInfo.needNz2Nd == 1) {
            this->bmm1Nz.WaitIterateAll();
            this->bmm1Nz.End();
            return;
        }
    }
    this->bmm1.WaitIterateAll();
    this->bmm1.End();
}

template <ImplModeEnum implMode, LayOutTypeEnum layOutType, bool hasPse, bool hasAtten, bool hasDrop, typename INPUT_T,
          typename T, CubeFormat bmm1Format, MmPolicyType mmPolicyType, bool hasRope>
template <typename T2>
__aicore__ inline void
FlashAttentionScoreMMPolicyS1s2Bn2gs1SameAB<implMode, layOutType, hasPse, hasAtten, hasDrop, INPUT_T, T,
                                 bmm1Format, mmPolicyType, hasRope>::IterateBmm1(SplitSameABExtraInfo &extraInfo, 
                                                          matmul::Matmul<a1Type, b1Type, T2, bias1Type, CFG_EXCEED,
                                                          matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>,
                                                          MatmulPolicySelector<mmPolicyType>::template Result> &bmm1)
{
    if constexpr (mmPolicyType == MmPolicyType::UNSPLITK) {
        bmm1.SetSelfDefineData(AscendC::MM1_INDEX);
    }

    if constexpr (hasRope)
    {
        bmm1.SetOrgShape(extraInfo.cubeS1RealSize, this->mm1Kb, this->mm1Ka2, this->mm1Kb2, extraInfo.s2RealSize);
        this->Bmm1SetTensorARope(extraInfo, bmm1);
        this->SetBmm1TensorBRope(extraInfo, bmm1);
        bmm1.template IterateAll<false>(this->mm1Res[extraInfo.taskIdMod2], 0, false, false);
        bmm1.End();
    }

    bmm1.SetOrgShape(extraInfo.cubeS1RealSize, this->mm1Kb, this->mm1Ka1, this->mm1Kb1, extraInfo.s2RealSize);
    this->Bmm1SetTensorA(extraInfo, bmm1);
    this->SetBmm1TensorB(extraInfo, bmm1);
    bmm1.template IterateAll<false>(this->mm1Res[extraInfo.taskIdMod2], hasRope, false, true);
}

template <ImplModeEnum implMode, LayOutTypeEnum layOutType, bool hasPse, bool hasAtten, bool hasDrop, typename INPUT_T,
          typename T, CubeFormat bmm1Format, MmPolicyType mmPolicyType, bool hasRope>
template <typename T2>
__aicore__ inline void
FlashAttentionScoreMMPolicyS1s2Bn2gs1SameAB<implMode, layOutType, hasPse, hasAtten, hasDrop, INPUT_T, T,
                                 bmm1Format, mmPolicyType, hasRope>::Bmm1SetTensorA(SplitSameABExtraInfo &extraInfo,
                                                             matmul::Matmul<a1Type, b1Type, T2, bias1Type, CFG_EXCEED,
                                                             matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>,
                                                             MatmulPolicySelector<mmPolicyType>::template Result> &bmm1)
{
    // 计算gm上的offset
    int64_t bOffset = 0;

    // s1需要考虑inner轴的影响
    int64_t s1Offset = 0;
    int64_t n2Offset = 0;
    int64_t gOffset = 0;
    if constexpr (layOutType == LayOutTypeEnum::LAYOUT_BSH) {
        // BSH/BSNGD
        bOffset = extraInfo.boIdx * this->n2GS1D;
        s1Offset = extraInfo.s1oIdx * this->s1BaseN2GD;
        n2Offset = extraInfo.n2oIdx * this->gD;
        gOffset = extraInfo.goIdx * this->dSize;
    } else if constexpr (layOutType == LayOutTypeEnum::LAYOUT_SBH) {
        // SBH/SBNGD
        s1Offset = extraInfo.s1oIdx * this->s1BaseBN2GD;
        bOffset = extraInfo.boIdx * this->n2GD;
        n2Offset = extraInfo.n2oIdx * this->gD;
        gOffset = extraInfo.goIdx * this->dSize;
    } else if constexpr (layOutType == LayOutTypeEnum::LAYOUT_BNSD) {
        // bnsd
        bOffset = extraInfo.boIdx * this->n2GS1D;
        n2Offset = extraInfo.n2oIdx * this->gS1D;
        gOffset = extraInfo.goIdx * this->s1D;
        s1Offset = extraInfo.s1oIdx * this->s1BaseD;
    } else if constexpr (layOutType == LayOutTypeEnum::LAYOUT_TND) {
        bOffset = extraInfo.s1SizeAcc * this->n2GD;
        s1Offset = extraInfo.s1oIdx * this->s1BaseN2GD;
        n2Offset = extraInfo.n2oIdx * this->gD;
        gOffset = extraInfo.goIdx * this->dSize;
    }
    this->qCoreOffset = bOffset + n2Offset + gOffset + s1Offset;
    extraInfo.qCoreOffset = this->qCoreOffset;
    bmm1.SetTensorA(this->queryGm[extraInfo.qCoreOffset]);
}

template <ImplModeEnum implMode, LayOutTypeEnum layOutType, bool hasPse, bool hasAtten, bool hasDrop, typename INPUT_T,
          typename T, CubeFormat bmm1Format, MmPolicyType mmPolicyType, bool hasRope>
template <typename T2>
__aicore__ inline void
FlashAttentionScoreMMPolicyS1s2Bn2gs1SameAB<implMode, layOutType, hasPse, hasAtten, hasDrop, INPUT_T, T,
                                 bmm1Format, mmPolicyType, hasRope>::Bmm1SetTensorARope(SplitSameABExtraInfo &extraInfo,
                                                             matmul::Matmul<a1Type, b1Type, T2, bias1Type, CFG_EXCEED,
                                                             matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>,
                                                             MatmulPolicySelector<mmPolicyType>::template Result> &bmm1)
{
    int64_t bOffset = 0;
    int64_t s1Offset = 0;
    int64_t n2Offset = 0;
    int64_t gOffset = 0;
    if constexpr (layOutType == LayOutTypeEnum::LAYOUT_SBH) {
        // SBH/SBNGD
        s1Offset = extraInfo.s1oIdx * this->s1BaseBN2GDRope;
        bOffset = extraInfo.boIdx * this->n2GDRope;
        n2Offset = extraInfo.n2oIdx * this->gDRope;
        gOffset = extraInfo.goIdx * this->dRopeSize;
    } else if constexpr (layOutType == LayOutTypeEnum::LAYOUT_TND) {
        bOffset = extraInfo.s1SizeAcc * this->n2GDRope;
        s1Offset = extraInfo.s1oIdx * this->s1BaseN2GDRope;
        n2Offset = extraInfo.n2oIdx * this->gDRope;
        gOffset = extraInfo.goIdx * this->dRopeSize;
    }
    this->qRopeCoreOffset = bOffset + n2Offset + gOffset + s1Offset;
    extraInfo.qRopeCoreOffset = this->qRopeCoreOffset;
    bmm1.SetTensorA(this->queryRopeGm[extraInfo.qRopeCoreOffset]);
}

template <ImplModeEnum implMode, LayOutTypeEnum layOutType, bool hasPse, bool hasAtten, bool hasDrop, typename INPUT_T,
          typename T, CubeFormat bmm1Format, MmPolicyType mmPolicyType, bool hasRope>
template <typename T2>
__aicore__ inline void
FlashAttentionScoreMMPolicyS1s2Bn2gs1SameAB<implMode, layOutType, hasPse, hasAtten, hasDrop, INPUT_T, T,
                                 bmm1Format, mmPolicyType, hasRope>::SetBmm1TensorB(SplitSameABExtraInfo &extraInfo,
                                                             matmul::Matmul<a1Type, b1Type, T2, bias1Type, CFG_EXCEED,
                                                             matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>,
                                                             MatmulPolicySelector<mmPolicyType>::template Result> &bmm1)
{
    // 计算gm上的offset
    int64_t bOffset = 0;
    int64_t n2Offset = 0;
    int64_t s2Offset = 0;
    if constexpr (layOutType == LayOutTypeEnum::LAYOUT_BSH) {
        // BSH/BSND
        bOffset = extraInfo.boIdx * this->n2S2D;
        s2Offset = extraInfo.s2StartIdx * this->n2D + extraInfo.s2LoopCount * this->s2BaseNratioN2D;
        n2Offset = extraInfo.n2oIdx * this->dSize;
    } else if constexpr (layOutType == LayOutTypeEnum::LAYOUT_SBH) {
        // SBH/SBND
        s2Offset = extraInfo.s2StartIdx * this->bN2D + extraInfo.s2LoopCount * this->s2BaseNratioBN2D;
        bOffset = extraInfo.boIdx * this->n2D;
        n2Offset = extraInfo.n2oIdx * this->dSize;
    } else if constexpr (layOutType == LayOutTypeEnum::LAYOUT_BNSD) {
        // BNSD
        bOffset = extraInfo.boIdx * this->n2S2D;
        n2Offset = extraInfo.n2oIdx * this->s2D;
        s2Offset = extraInfo.s2StartIdx * this->dSize + extraInfo.s2LoopCount * this->s2BaseNratioD;
    } else
    if constexpr (layOutType == LayOutTypeEnum::LAYOUT_TND) {
        bOffset = extraInfo.s2SizeAcc * this->n2D;
        s2Offset = extraInfo.s2StartIdx * this->n2D + extraInfo.s2LoopCount * this->s2BaseNratioN2D;
        n2Offset = extraInfo.n2oIdx * this->dSize;
    }
    int64_t kCoreOffset = bOffset + n2Offset + s2Offset;
    bmm1.SetTensorB(this->keyGm[kCoreOffset], true);
    bmm1.SetTail(extraInfo.cubeS1RealSize, extraInfo.s2RealSize, this->dSize);
}

template <ImplModeEnum implMode, LayOutTypeEnum layOutType, bool hasPse, bool hasAtten, bool hasDrop, typename INPUT_T,
          typename T, CubeFormat bmm1Format, MmPolicyType mmPolicyType, bool hasRope>
template <typename T2>
__aicore__ inline void
FlashAttentionScoreMMPolicyS1s2Bn2gs1SameAB<implMode, layOutType, hasPse, hasAtten, hasDrop, INPUT_T, T,
                                 bmm1Format, mmPolicyType, hasRope>::SetBmm1TensorBRope(SplitSameABExtraInfo &extraInfo,
                                                             matmul::Matmul<a1Type, b1Type, T2, bias1Type, CFG_EXCEED,
                                                             matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>,
                                                             MatmulPolicySelector<mmPolicyType>::template Result> &bmm1)
{
    int64_t bOffset = 0;
    int64_t n2Offset = 0;
    int64_t s2Offset = 0;
    if constexpr (layOutType == LayOutTypeEnum::LAYOUT_SBH) {
        s2Offset = extraInfo.s2StartIdx * this->bN2DRope + extraInfo.s2LoopCount * this->s2BaseNratioBN2DRope;
        bOffset = extraInfo.boIdx * this->n2DRope;
        n2Offset = extraInfo.n2oIdx * this->dRopeSize;
    } else if constexpr (layOutType == LayOutTypeEnum::LAYOUT_TND) {
        bOffset = extraInfo.s2SizeAcc * this->n2DRope;
        s2Offset = extraInfo.s2StartIdx * this->n2DRope + extraInfo.s2LoopCount * this->s2BaseNratioN2DRope;
        n2Offset = extraInfo.n2oIdx * this->dRopeSize;
    }
    int64_t kRopeCoreOffset = bOffset + n2Offset + s2Offset;
    bmm1.SetTensorB(this->keyRopeGm[kRopeCoreOffset], true);
    bmm1.SetTail(extraInfo.cubeS1RealSize, extraInfo.s2RealSize, this->dRopeSize);
}

template <ImplModeEnum implMode, LayOutTypeEnum layOutType, bool hasPse, bool hasAtten, bool hasDrop, typename INPUT_T,
          typename T, CubeFormat bmm1Format, MmPolicyType mmPolicyType, bool hasRope>
__aicore__ inline void FlashAttentionScoreMMPolicyS1s2Bn2gs1SameAB<implMode, layOutType, hasPse, hasAtten, hasDrop, INPUT_T, T,
                                                    bmm1Format, mmPolicyType, hasRope>::WaitBmm2Result(SplitSameABExtraInfo &extraInfo)
{
    this->bmm2.WaitIterateAll();
    this->bmm2.End();
}

template <ImplModeEnum implMode, LayOutTypeEnum layOutType, bool hasPse, bool hasAtten, bool hasDrop, typename INPUT_T,
          typename T, CubeFormat bmm1Format, MmPolicyType mmPolicyType, bool hasRope>
__aicore__ inline void FlashAttentionScoreMMPolicyS1s2Bn2gs1SameAB<implMode, layOutType, hasPse, hasAtten, hasDrop, INPUT_T, T,
                                        bmm1Format, mmPolicyType, hasRope>::IterateBmm2(SplitSameABExtraInfo &extraInfo,
                                            matmul::Matmul<a2Type, b2Type, c2NzType, bias2Type, CFG_EXCEED,
                                            matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>,
                                            MatmulPolicySelector<mmPolicyType>::template Result> &bmm2)
{
    if constexpr (mmPolicyType == MmPolicyType::UNSPLITK) {
        bmm2.SetSelfDefineData(AscendC::MM2_INDEX);
    }
    int64_t bOffset = 0;
    int64_t n2Offset = 0;
    int64_t s2Offset = 0;

    if constexpr (layOutType == LayOutTypeEnum::LAYOUT_BSH) {
        // BSH/BSND
        bOffset = extraInfo.boIdx * this->n2S2D2;
        s2Offset = extraInfo.s2StartIdx * this->n2D2 + extraInfo.s2LoopCount * this->s2BaseNratioSize * this->n2D2;
        n2Offset = extraInfo.n2oIdx * this->d2Size;
    } else if constexpr (layOutType == LayOutTypeEnum::LAYOUT_SBH) {
        // SBH/SBND
        s2Offset = extraInfo.s2StartIdx * this->bN2D2 + extraInfo.s2LoopCount * this->s2BaseNratioSize * this->bN2D2;
        bOffset = extraInfo.boIdx * this->n2D2;
        n2Offset = extraInfo.n2oIdx * this->d2Size;
    } else if constexpr (layOutType == LayOutTypeEnum::LAYOUT_BNSD) {
        // BNSD
        bOffset = extraInfo.boIdx * this->n2S2D2;
        n2Offset = extraInfo.n2oIdx * this->s2D2;
        s2Offset = extraInfo.s2StartIdx * this->d2Size + extraInfo.s2LoopCount * this->s2BaseNratioSize * this->d2Size;
    } else if constexpr (layOutType == LayOutTypeEnum::LAYOUT_TND) {
        // TND
        bOffset = extraInfo.s2SizeAcc * this->n2D2;
        s2Offset = extraInfo.s2StartIdx * this->n2D2 + extraInfo.s2LoopCount * this->s2BaseNratioSize * this->n2D2;
        n2Offset = extraInfo.n2oIdx * this->d2Size;
    }

    int64_t vCoreOffset = bOffset + n2Offset + s2Offset;
    bmm2.SetOrgShape(extraInfo.cubeS1RealSize, this->mm2Kb, extraInfo.s2AlignedSize, this->mm2Kb, this->d2Size);

    bmm2.SetTensorA(this->stage1Res[extraInfo.taskIdMod2]);

    bmm2.SetTensorB(this->valueGm[vCoreOffset]);
    bmm2.SetTail(extraInfo.cubeS1RealSize, this->d2Size, extraInfo.s2RealSize);

    bmm2.template IterateAll<false>(this->mm2Res[extraInfo.taskIdMod2], false, false, true);
}

#endif // FLASH_ATTENTION_SCORE_MMPILICY_S1S2_BN2GS1_SAB_H
