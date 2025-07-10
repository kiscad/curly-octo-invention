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
 * \file flash_attention_score_s1s2_const.h
 * \brief
 */

#ifndef FLASH_ATTENTION_SCORE_S1S2_CONST_H_
#define FLASH_ATTENTION_SCORE_S1S2_CONST_H_
#include "flash_attention_score_common_regbase.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "vf/vf_mul_sel_softmaxflashv2_cast_nz.h"
#include "vf/vf_mul_sel_softmaxflashv2_cast_nz_dn.h"
#include "vf/vf_flashupdate_new.h"
#include "vf/vf_div_cast.h"
#include "vf/vf_flash_decode.h"
#include "matmul_modules/fa_policy_selector.h"
#include "regbase/attenmask.h"
#include "regbase/dropmask.h"
#include "regbase/pse.h"
#include "infer_flash_attention_comm.h"
#include "infer_flash_attention_kvcache.h"
#include "infer_flash_attention_sparse.h"
#include "kernel_operator_list_tensor_intf.h"

using matmul::MatmulType;
using namespace AscendC;
using namespace optiling;
using namespace AscendC::Impl::Detail;
using namespace regbaseutil;

static constexpr uint32_t FA_BYTE_BLOCK = 32;

__aicore__ constexpr MatmulConfig GetMm1Cfg(
    bool isFp32, S1TemplateType s1TemplateType, S2TemplateType s2TemplateType, DTemplateType dTemplateType,
    PseTypeEnum pseMode, bool hasAtten, bool hasDrop, bool s2NonSplit)
{
    if (isFp32) {
        if ((uint16_t)dTemplateType > (uint16_t)DTemplateType::Aligned256) {
            return GetFACustomCfg(
                true, IterateMode::ITERATE_MODE_ALL, false/*isC1Shared*/, L0C_SHARED_SIZE_128K/*sharedC1BufferSize*/,
                (uint16_t)s1TemplateType, (uint16_t)s2TemplateType, (uint16_t)dTemplateType,
                (uint16_t)s1TemplateType, (uint16_t)s2TemplateType, (uint16_t)dTemplateType >> SHIFT_NUM_2,
                false);
        } else if ((uint16_t)dTemplateType <= (uint16_t)DTemplateType::Aligned128) {
            return GetFACustomCfg(
                true, IterateMode::ITERATE_MODE_ALL, true/*isC1Shared*/, L0C_SHARED_SIZE_128K/*sharedC1BufferSize*/,
                (uint16_t)s1TemplateType, (uint16_t)s2TemplateType, (uint16_t)dTemplateType,
                (uint16_t)s1TemplateType, (uint16_t)s2TemplateType, (uint16_t)dTemplateType,
                true);
        }
        return GetFACustomCfg(
                true, IterateMode::ITERATE_MODE_ALL, false/*isC1Shared*/, L0C_SHARED_SIZE_128K/*sharedC1BufferSize*/,
                (uint16_t)s1TemplateType, (uint16_t)s2TemplateType, (uint16_t)dTemplateType,
                (uint16_t)s1TemplateType, (uint16_t)s2TemplateType, (uint16_t)dTemplateType >> 1,
                true);
    }
    if (dTemplateType == DTemplateType::Aligned64 && s2TemplateType == S2TemplateType::Aligned256 &&
        s1TemplateType == S1TemplateType::Aligned128 && pseMode == PseTypeEnum::PSE_NONE_TYPE &&
        !hasAtten && !hasDrop) {
        // DN高轴reduce场景 SAMEAB场景
        return GetFACustomCfg(
            false, IterateMode::ITERATE_MODE_ALL, true/*isC1Shared*/, L0C_SHARED_SIZE_128K/*sharedC1BufferSize*/,
            (uint16_t)s2TemplateType, (uint16_t)s1TemplateType, (uint16_t)dTemplateType,
            (uint16_t)s2TemplateType, (uint16_t)s1TemplateType, (uint16_t)dTemplateType, true);
    }
    if ((uint16_t)dTemplateType > (uint16_t)DTemplateType::Aligned128) {
        if ((uint16_t)dTemplateType > (uint16_t)DTemplateType::Aligned256) {
            return GetFACustomCfg(true, IterateMode::ITERATE_MODE_ALL, true, L0C_SHARED_SIZE_128K/*sharedC1BufferSize*/,
                (uint16_t)s1TemplateType, (uint16_t)s2TemplateType, (uint16_t)dTemplateType,
                (uint16_t)s1TemplateType, (uint16_t)s2TemplateType, (uint16_t)dTemplateType >> 1,
                false);
        }
        if (pseMode == PseTypeEnum::PSE_NONE_TYPE && !hasAtten && !hasDrop && !s2NonSplit &&
            s1TemplateType != S1TemplateType::Aligned64) {
            return GetFACustomCfg(true, IterateMode::ITERATE_MODE_ALL, true, L0C_SHARED_SIZE_128K/*sharedC1BufferSize*/,
                (uint16_t)s2TemplateType, (uint16_t)s1TemplateType, (uint16_t)dTemplateType,
                (uint16_t)s2TemplateType, (uint16_t)s1TemplateType, (uint16_t)dTemplateType,
                true);
        } else {
            if (s2TemplateType == S2TemplateType::Aligned256) {
                return GetFACustomCfg(true, IterateMode::ITERATE_MODE_ALL, true, L0C_SHARED_SIZE_128K/*sharedC1BufferSize*/,
                    (uint16_t)s1TemplateType, (uint16_t)s2TemplateType, (uint16_t)dTemplateType,
                    (uint16_t)s1TemplateType, (uint16_t)s2TemplateType >> 1, (uint16_t)dTemplateType,
                    true);
            } else {
                return GetFACustomCfg(true, IterateMode::ITERATE_MODE_ALL, true, L0C_SHARED_SIZE_128K/*sharedC1BufferSize*/,
                    (uint16_t)s1TemplateType, (uint16_t)s2TemplateType, (uint16_t)dTemplateType,
                    (uint16_t)s1TemplateType, (uint16_t)s2TemplateType, (uint16_t)dTemplateType,
                    true);
            }
        }
    } else {
        if (pseMode == PseTypeEnum::PSE_NONE_TYPE && !hasAtten && !hasDrop && !s2NonSplit &&
            s1TemplateType != S1TemplateType::Aligned64) {
            return GetFACustomCfg(true, IterateMode::ITERATE_MODE_ALL, true, L0C_SHARED_SIZE_64K/*sharedC1BufferSize*/,
                (uint16_t)s2TemplateType, (uint16_t)s1TemplateType, (uint16_t)dTemplateType,
                (uint16_t)s2TemplateType, (uint16_t)s1TemplateType, (uint16_t)dTemplateType,
                true, true);
        } else {
            if (s2TemplateType == S2TemplateType::Aligned256) {
                return GetFACustomCfg(true, IterateMode::ITERATE_MODE_ALL, true, L0C_SHARED_SIZE_64K/*sharedC1BufferSize*/,
                    (uint16_t)s1TemplateType, (uint16_t)s2TemplateType, (uint16_t)dTemplateType,
                    (uint16_t)s1TemplateType, (uint16_t)s2TemplateType, (uint16_t)dTemplateType,
                    true);
            } else {
                return GetFACustomCfg(true, IterateMode::ITERATE_MODE_ALL, true, L0C_SHARED_SIZE_64K/*sharedC1BufferSize*/,
                    (uint16_t)s1TemplateType, (uint16_t)s2TemplateType, (uint16_t)dTemplateType,
                    (uint16_t)s1TemplateType, (uint16_t)s2TemplateType, (uint16_t)dTemplateType,
                    true, true);
            }
        }
    }
}

__aicore__ constexpr uint16_t Align64Func(uint16_t data) {
    return (data + ADD_NUM_63) >> SHIFT_NUM_6 << SHIFT_NUM_6;
}

__aicore__ constexpr MatmulConfig GetMm2Cfg(
    bool isFp32, S1TemplateType s1TemplateType, S2TemplateType s2TemplateType, DTemplateType dQTemplateType,
    DTemplateType dVTemplateType, PseTypeEnum pseMode, bool hasAtten, bool hasDrop)
{
    if (isFp32) {
        if ((uint16_t)dVTemplateType > (uint16_t)DTemplateType::Aligned256) {
            return GetFACustomCfg(true, IterateMode::ITERATE_MODE_ALL, true, L0C_SHARED_SIZE_128K/*sharedC1BufferSize*/,
                (uint16_t)s1TemplateType, Align64Func((uint16_t)dVTemplateType), (uint16_t)s2TemplateType,
                (uint16_t)s1TemplateType, Align64Func((uint16_t)dVTemplateType) >> SHIFT_NUM_2, (uint16_t)s2TemplateType,
                false);
        } else if ((uint16_t)dVTemplateType <= (uint16_t)DTemplateType::Aligned128) {
            return GetFACustomCfg(
                true, IterateMode::ITERATE_MODE_ALL, true/*isC1Shared*/, L0C_SHARED_SIZE_128K/*sharedC1BufferSize*/,
                (uint16_t)s1TemplateType, Align64Func((uint16_t)dVTemplateType), (uint16_t)s2TemplateType,
                (uint16_t)s1TemplateType, Align64Func((uint16_t)dVTemplateType), (uint16_t)s2TemplateType,
                true);
        }
        return GetFACustomCfg(
                true, IterateMode::ITERATE_MODE_ALL, false/*isC1Shared*/, L0C_SHARED_SIZE_128K/*sharedC1BufferSize*/,
                (uint16_t)s1TemplateType, Align64Func((uint16_t)dVTemplateType), (uint16_t)s2TemplateType,
                (uint16_t)s1TemplateType, Align64Func((uint16_t)dVTemplateType), (uint16_t)s2TemplateType >> 1,
                true);
    }
    if (dVTemplateType == DTemplateType::Aligned64 && s2TemplateType == S2TemplateType::Aligned256 &&
        s1TemplateType == S1TemplateType::Aligned128 && pseMode == PseTypeEnum::PSE_NONE_TYPE &&
        !hasAtten && !hasDrop) {
        // DN高轴reduce场景 SAMEB场景
        return GetFACustomCfg(
            false, IterateMode::ITERATE_MODE_ALL, true/*isC1Shared*/, L0C_SHARED_SIZE_128K/*sharedC1BufferSize*/,
            (uint16_t)s1TemplateType, (uint16_t)dVTemplateType, (uint16_t)s2TemplateType,
            (uint16_t)s1TemplateType, (uint16_t)dVTemplateType, (uint16_t)s2TemplateType >> 1, true);
    }
    if ((uint16_t)dVTemplateType > (uint16_t)DTemplateType::Aligned128) {
        if ((uint16_t)dVTemplateType > (uint16_t)DTemplateType::Aligned256) {
            return GetFACustomCfg(true, IterateMode::ITERATE_MODE_ALL, true, L0C_SHARED_SIZE_128K/*sharedC1BufferSize*/,
                (uint16_t)s1TemplateType, Align64Func((uint16_t)dVTemplateType), (uint16_t)s2TemplateType,
                (uint16_t)s1TemplateType, Align64Func((uint16_t)dVTemplateType) >> 1, (uint16_t)s2TemplateType,
                false);
        }
        if (s2TemplateType == S2TemplateType::Aligned256) {
            return GetFACustomCfg(true, IterateMode::ITERATE_MODE_ALL, true, L0C_SHARED_SIZE_128K/*sharedC1BufferSize*/,
                (uint16_t) s1TemplateType, Align64Func((uint16_t) dVTemplateType), (uint16_t) s2TemplateType,
                (uint16_t) s1TemplateType, Align64Func((uint16_t) dVTemplateType), (uint16_t) s2TemplateType >> 1,
                true);
        } else {
            return GetFACustomCfg(true, IterateMode::ITERATE_MODE_ALL, true, L0C_SHARED_SIZE_128K/*sharedC1BufferSize*/,
                (uint16_t) s1TemplateType, Align64Func((uint16_t) dVTemplateType), (uint16_t) s2TemplateType,
                (uint16_t) s1TemplateType, Align64Func((uint16_t) dVTemplateType), (uint16_t) s2TemplateType,
                true);
        }
    } else {
        if (s2TemplateType == S2TemplateType::Aligned256) {
            return GetFACustomCfg(true, IterateMode::ITERATE_MODE_ALL, true, L0C_SHARED_SIZE_64K/*sharedC1BufferSize*/,
                (uint16_t) s1TemplateType, Align64Func((uint16_t) dVTemplateType), (uint16_t) s2TemplateType,
                (uint16_t) s1TemplateType, Align64Func((uint16_t) dVTemplateType), (uint16_t) s2TemplateType,
                true);
        } else {
            return GetFACustomCfg(true, IterateMode::ITERATE_MODE_ALL, true, L0C_SHARED_SIZE_64K/*sharedC1BufferSize*/,
                (uint16_t) s1TemplateType, Align64Func((uint16_t) dVTemplateType), (uint16_t) s2TemplateType,
                (uint16_t) s1TemplateType, Align64Func((uint16_t) dVTemplateType), (uint16_t) s2TemplateType,
                true, (uint16_t)dQTemplateType <= (uint16_t)DTemplateType::Aligned128);
        }
    }
}

__aicore__ constexpr bool ContainOptionalInput(
    PseTypeEnum pseMode, bool hasAtten, bool hasDrop) {
    if (pseMode == PseTypeEnum::PSE_NONE_TYPE && !hasAtten && !hasDrop) {
        return false;
    } else {
        return true;
    }
}
template <typename INPUT_T>
__aicore__ constexpr bool IsFp8OnlyWithAttenMask(
    PseTypeEnum pseMode, bool hasAtten, bool hasDrop) {
    if constexpr (!IsSameType<INPUT_T, float8_e5m2_t>::value &&
                  !IsSameType<INPUT_T, float8_e4m3_t>::value &&
                  !IsSameType<INPUT_T, hifloat8_t>::value) {
        return false;
    }
    if (pseMode == PseTypeEnum::PSE_NONE_TYPE && hasAtten && !hasDrop) {
        return true;
    }
    return false;
}

__aicore__ constexpr bool IsDn(
    bool isFp32, PseTypeEnum pseMode, bool hasAtten, bool hasDrop, bool s2NonSplit, bool isS1Base64,
    DTemplateType dTemplateType, bool hasRope) {
    if (!isFp32 && !ContainOptionalInput(pseMode, hasAtten, hasDrop) && !s2NonSplit && !isS1Base64 &&
        (uint16_t)dTemplateType <= (uint16_t)DTemplateType::Aligned256 && !hasRope) {
        return true;
    }
    return false;
}

template <typename INPUT_T>
__aicore__ constexpr bool UbOutCondition(
    bool isFp32, PseTypeEnum pseMode, bool hasAtten, bool hasDrop, bool s2NonSplit, bool isS2Base64) {
    if (IsFp8OnlyWithAttenMask<INPUT_T>(pseMode, hasAtten, hasDrop)) {
        return true;
    }
    if (!ContainOptionalInput(pseMode, hasAtten, hasDrop)) {
        if ((!s2NonSplit && !isS2Base64) || isFp32) {
            return true;
        }
    }
    return false;
}

__aicore__ constexpr TPosition GetC2Position(DTemplateType dTemplateType, bool ubOutCondition, bool isNdS2Size256) {
    if ((uint16_t)dTemplateType <= (uint16_t)DTemplateType::Aligned128 ||
        (ubOutCondition && (uint16_t)dTemplateType <= (uint16_t)DTemplateType::Aligned192) ||
        isNdS2Size256) {
        return TPosition::VECCALC;
    } else {
        return TPosition::GM;
    }
}

template <typename INPUT_T, typename T = INPUT_T, ImplModeEnum implMode = ImplModeEnum::AA_HIGH_PRECISION,
    LayOutTypeEnum layout = LayOutTypeEnum::None,
    S1TemplateType s1TemplateType = S1TemplateType::Aligned128,
    S2TemplateType s2TemplateType = S2TemplateType::Aligned128,
    DTemplateType dTemplateType = DTemplateType::Aligned128,
    DTemplateType dVTemplateType = DTemplateType::Aligned128, PseTypeEnum pseMode = PseTypeEnum::PSE_NONE_TYPE,
    bool hasAtten = false, bool hasDrop = false, bool hasRope = false,
    bool s2NonSplit = false, typename OUTPUT_T = INPUT_T, bool isInfer = false, bool isPa = false, bool isFd = false>
class FlashAttentionScoreS1s2Const {
public:
    __aicore__ inline FlashAttentionScoreS1s2Const() {};

    __aicore__ inline void Init(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *pse,
                                __gm__ uint8_t *dropMask, __gm__ uint8_t *paddingMask, __gm__ uint8_t *attenMask,
                                __gm__ uint8_t *prefix, __gm__ uint8_t *actualSeqLengths,
                                __gm__ uint8_t *actualSeqLengthsKv, __gm__ uint8_t *blockTable, __gm__ uint8_t *queryPaddingSize, 
                                __gm__ uint8_t *kvPaddingSize, __gm__ uint8_t *deqScaleQ, __gm__ uint8_t *deqScaleK, 
                                __gm__ uint8_t *deqScaleV, __gm__ uint8_t *queryRope, __gm__ uint8_t *keyRope,
                                __gm__ uint8_t *softmaxMax, __gm__ uint8_t *softmaxSum,
                                __gm__ uint8_t *softmaxOut, __gm__ uint8_t *softmaxLse, __gm__ uint8_t *attentionOut,
                                __gm__ uint8_t *workspace, TSCM<QuePosition::VECIN, 1, 0x4> vec1ScmPing,
                                TSCM<QuePosition::VECIN, 1, 0x4> vec1ScmPong,
                                const FlashAttentionScoreSimplifiedTilingData *__restrict tiling, TPipe *tPipe);
    __aicore__ inline void Process();
    __aicore__ inline void ProcessFa();
    __aicore__ inline void ProcessInfer();

    // define matmul
    using a1Type = MatmulType<TPosition::GM, CubeFormat::ND, INPUT_T, false, LayoutMode::NONE, true>;
    using b1Type = MatmulType<TPosition::GM, CubeFormat::ND, INPUT_T, true, LayoutMode::NONE, true>;
    using bias1Type = MatmulType<TPosition::GM, CubeFormat::ND, float>;
    using c1Type = MatmulType<TPosition::VECCALC, CubeFormat::ND, T>;
    constexpr static MatmulConfig mm1Cfg = GetMm1Cfg(IsSameType<INPUT_T, float>::value, s1TemplateType, s2TemplateType,
        dTemplateType, pseMode, hasAtten, hasDrop, s2NonSplit);
    constexpr static auto stcMm1Cfg = matmul::GetMatmulApiTiling<a1Type, b1Type, c1Type, bias1Type>(mm1Cfg);

    static constexpr bool POST_QUANT = IsSameType<OUTPUT_T, int8_t>::value;
    matmul::Matmul<a1Type, b1Type, c1Type, bias1Type, stcMm1Cfg, matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>,
        Bmm1ConstPolicySelector<IsSameType<INPUT_T, float>::value, dTemplateType, s2TemplateType, s1TemplateType,
            ContainOptionalInput(pseMode, hasAtten, hasDrop) || IsSameType<INPUT_T, float8_e5m2_t>::value ||
            IsSameType<INPUT_T, float8_e4m3_t>::value || IsSameType<INPUT_T, hifloat8_t>::value,
            s2NonSplit, isPa, hasRope>::template Result> bmm1;

    // define matmul2
    // Dn场景的a2是[s2,s1]，需要转置
    using a2Type = MatmulType<TPosition::TSCM, CubeFormat::NZ, INPUT_T,
        IsDn((IsSameType<INPUT_T, float>::value || IsSameType<INPUT_T, float8_e5m2_t>::value ||
            IsSameType<INPUT_T, float8_e4m3_t>::value || IsSameType<INPUT_T, hifloat8_t>::value),
            pseMode, hasAtten, hasDrop, s2NonSplit,
            s1TemplateType == S1TemplateType::Aligned64, dTemplateType, hasRope),
        LayoutMode::NONE, true, TPosition::VECOUT>;
    using b2Type = MatmulType<TPosition::GM, CubeFormat::ND, INPUT_T, false, LayoutMode::NONE, true>;
    using bias2Type = MatmulType<TPosition::GM, CubeFormat::ND, float>;
    using c2Type = MatmulType<GetC2Position(dVTemplateType,
        UbOutCondition<INPUT_T>(IsSameType<INPUT_T, float>::value, pseMode, hasAtten, hasDrop, s2NonSplit,
                                s1TemplateType == S1TemplateType::Aligned64),
        (s2TemplateType == S2TemplateType::Aligned256 && s1TemplateType == S1TemplateType::Aligned64)),
        CubeFormat::ND, T>;
    constexpr static MatmulConfig mm2Cfg = GetMm2Cfg(IsSameType<INPUT_T, float>::value, s1TemplateType, s2TemplateType,
        dTemplateType, dVTemplateType, pseMode, hasAtten, hasDrop);
    constexpr static auto stcMm2Cfg = matmul::GetMatmulApiTiling<a2Type, b2Type, c2Type, bias2Type>(mm2Cfg);
    matmul::Matmul<a2Type, b2Type, c2Type, bias2Type, stcMm2Cfg, matmul::MatmulCallBackFunc<nullptr, nullptr, nullptr>,
        Bmm2ConstPolicySelector<IsSameType<INPUT_T, float>::value, dVTemplateType, s2TemplateType, s1TemplateType,
            s2NonSplit, (IsSameType<INPUT_T, float8_e5m2_t>::value || IsSameType<INPUT_T, float8_e4m3_t>::value ||
            IsSameType<INPUT_T, hifloat8_t>::value), isPa>::template Result> bmm2;

protected:
    __aicore__ inline void GetExtremeValue(T &negativeScalar, T &positiveScalar);
    __aicore__ inline void InitInput(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
                                     __gm__ uint8_t *pse, __gm__ uint8_t *dropMask, __gm__ uint8_t *paddingMask,
                                     __gm__ uint8_t *attenMask, __gm__ uint8_t *prefix, __gm__ uint8_t *deqScaleQ,
                                     __gm__ uint8_t *deqScaleK, __gm__ uint8_t *deqScaleV, __gm__ uint8_t *queryRope,
                                     __gm__ uint8_t *keyRope, __gm__ uint8_t *blockTable,
                                     __gm__ uint8_t *queryPaddingSize, __gm__ uint8_t *kvPaddingSize, __gm__ uint8_t *softmaxMax,
                                     __gm__ uint8_t *softmaxSum, __gm__ uint8_t *softmaxOut, __gm__ uint8_t *softmaxLse,
                                     __gm__ uint8_t *attentionOut, __gm__ uint8_t *workspace,
                                     const FlashAttentionScoreSimplifiedTilingData *__restrict tiling, TPipe *tPipe);
    __aicore__ inline void SoftmaxInitBuffer();
    __aicore__ inline void InitBuffer();
    __aicore__ inline void ComputeConstexpr();
    __aicore__ inline void GetBNId(uint32_t bnIdx);

    __aicore__ inline void GetQueryOffset(RunParamStr<isInfer> &runParam);
    __aicore__ inline int64_t GetQueryRopeOffset(RunInfo<isInfer> &runParam);
    __aicore__ inline int64_t GetKeyOffset(RunInfo<isInfer> &runInfo);
    __aicore__ inline int64_t GetKeyRopeOffset(RunInfo<isInfer> &runInfo);
    __aicore__ inline int64_t GetValueOffset(RunInfo<isInfer> &runInfo);
    __aicore__ inline void Bmm1SetTensorA(RunInfo<isInfer> &runInfo, RunParamStr<isInfer> &runParam);
    __aicore__ inline void Bmm1SetTensorB(RunInfo<isInfer> &runInfo, RunParamStr<isInfer> &runParam);
    /* Bmm1右矩阵预取的参数设置 */
    __aicore__ inline void SetTndPrefetchRightArgs(RunInfo<isInfer> &runInfo, FAFlagData &flag, bool isLast);
    __aicore__ inline uint64_t ComputeNextBatchMorN(RunInfo<isInfer> &runInfo);
    __aicore__ inline void SetS1Base64PrefetchRightArgs(RunInfo<isInfer> &runInfo, FAFlagData &flag);
    __aicore__ inline void SetPrefetchRightArgs(RunInfo<isInfer> &runInfo, FAFlagData &flag, bool isLast);
    /* 左矩阵的预取，存在一定的收益，目前暂时不开启。 1 10 4096 77的case可以提升300cycle, 1 16 7680 16的case可以提升400cycle */
    __aicore__ inline void IterateBmm1(RunInfo<isInfer> &runInfo, RunParamStr<isInfer> &runParam, FAFlagDataWhole<hasRope> &flag, bool isLast);
    __aicore__ inline void IterateBmm1WithRope(RunInfo<isInfer> &runInfo, RunParamStr<isInfer> &runParam, FAFlagDataWhole<hasRope> &flag, bool isLast);
    __aicore__ inline void WaitBmm1Result();
    __aicore__ inline void IterateBmm2(RunInfo<isInfer> &runInfo, LocalTensor<INPUT_T> &scmTensor);
    __aicore__ inline void WaitBmm2Result();
    __aicore__ inline void SoftmaxLseCopyOut(LocalTensor<float> &softmaxSumTmp,
                                             LocalTensor<float> &softmaxMaxTmp, RunInfo<isInfer> &runInfo);
    __aicore__ inline void ComputeLogSumExpAndCopyToGm(LocalTensor<float> &softmaxSumTmp, LocalTensor<float> &softmaxMaxTmp, RunInfo<isInfer> &runInfo);
    __aicore__ inline void SetRunInfo(RunInfo<isInfer> &runInfo, RunParamStr<isInfer> &runParam, int64_t taskId, int64_t s2LoopCount,
                                      int64_t s2LoopLimit, int64_t multiCoreInnerIdx);
    __aicore__ inline void ComputeAxisIdxByBnAndGs1(int64_t bnIndex, int64_t gS1Index, int64_t &multiCoreInnerIdx, RunParamStr<isInfer> &runParam);
    __aicore__ inline void ComputeAxisIdx(int64_t multiCoreInnerIdx, RunParamStr<isInfer> &runParam);
    __aicore__ inline int64_t ComputeNextOffset(RunInfo<isInfer> &runInfo, int64_t nextOffset);
    __aicore__ inline int64_t ComputeNextRopeOffset(RunInfo<isInfer> &runInfo, int64_t nextRopeOffset);
    __aicore__ inline void ComputeBmm1Tail(RunInfo<isInfer> &runInfo, RunParamStr<isInfer> &runParam);
    __aicore__ inline bool SoftmaxInvalidLineCheck(LocalTensor<T> &maxUb, uint32_t negativeIntScalar,
                                                   SoftMaxShapeInfo &softmaxShapeInfo);
    __aicore__ inline void InvalidLineProcess(RunInfo<isInfer> &runInfo, LocalTensor<T> &sumUb, LocalTensor<T> &maxUb);
    __aicore__ inline void ProcessVec1(RunInfo<isInfer> &runInfo, LocalTensor<INPUT_T> &scmTensor);
    __aicore__ inline void ProcessVec1Dn(RunInfo<isInfer> &runInfo, LocalTensor<INPUT_T> &scmTensor);
    __aicore__ inline void ProcessVec1Nd(RunInfo<isInfer> &runInfo, LocalTensor<INPUT_T> &scmTensor);
    __aicore__ inline int64_t ComputeOffsetForSoftmax(RunInfo<isInfer> &runInfo, const int64_t vec2S1Idx);

    __aicore__ inline void ProcessVec2S2Split(RunInfo<isInfer> &runInfo);
    __aicore__ inline void ProcessVec2S2NonSplit(RunInfo<isInfer> &runInfo);
    __aicore__ inline void ProcessVec2DSplit(RunInfo<isInfer> &runInfo);
    __aicore__ inline void ProcessVec2(RunInfo<isInfer> &runInfo);

    /* VEC2_RES_T 表示bmm2ResUb当前的类型，VEC2_RES_T = INPUT_T那么不需要做Cast。另外，无效行场景当前默认需要做Cast */
    template <typename VEC2_RES_T>
    __aicore__ inline void Bmm2DataCopyOut(RunInfo<isInfer> &runInfo, LocalTensor<VEC2_RES_T> &vec2ResUb, int64_t vec2S1Idx,
                                           int64_t vec2CalcSize = 0);
    __aicore__ inline void Bmm2FDOut(RunInfo<isInfer> &runInfo, LocalTensor<T> &vec2ResUb, int64_t vec2CalcSize = 0);
    __aicore__ inline void SoftmaxDataCopyOut(RunInfo<isInfer> &runInfo);
    template <typename VEC2_RES_T>
    __aicore__ inline void RowInvalid(LocalTensor<VEC2_RES_T> &vec2ResUb, int64_t vec2S1Idx, RunInfo<isInfer> &runInfo);

    __aicore__ inline void GetS1LoopRange(int64_t &multiCoreInnerOffset, int64_t &multiCoreInnerLimit);
    __aicore__ inline void GetS2LoopRange(RunParamStr<isInfer> &runParam);
    __aicore__ inline void CalS1OuterSize(const int64_t &multiCoreInnerOffset, RunParamStr<isInfer> &runParam);
    __aicore__ inline void GetSeqQlenKvlenByBoidx(int64_t boIdx, int64_t &actualSeqQlen, int64_t &actualSeqKvLen);
    __aicore__ inline void GetActualSeqLenKV(int64_t boIdx, int64_t &actualSeqKvLen);
    __aicore__ inline void InitLseOutputSingleCore();
    __aicore__ inline void InitOutputSingleCore();
    __aicore__ inline void InitFDBuffers();
    __aicore__ inline void FlashDecodeCompute();
    __aicore__ inline void CombineSplitKVRes(uint64_t attenOutOffset, uint32_t bIdx, uint32_t n2Idx);
    __aicore__ inline void CopyLseIn(uint32_t bIdx, uint32_t n2Idx, uint32_t startRow, uint32_t dealRowCount);
    __aicore__ inline void ComputeScaleValue(LocalTensor<T> lseMaxUb, LocalTensor<T> lseSumUb, uint32_t splitSize,
                                             uint64_t lseOffset);
    __aicore__ inline void CopyFinalResOut(uint64_t attenOutOffset, LocalTensor<T> &accumOutLocal, uint32_t startRow,
                                           uint32_t dealRowCount);
    __aicore__ inline void CopyAccumOutIn(uint32_t bIdx, uint32_t n2Idx, uint32_t splitKVIndex, uint32_t startRow,
                                          uint32_t dealRowCount);
    __aicore__ inline void ReduceFinalRes(uint32_t bIdx, uint32_t n2Idx, LocalTensor<T> &dst, LocalTensor<T> &lseLocal,
                                          uint32_t startRow, uint32_t dealRowCount);
    __aicore__ inline void ReduceFDDataCopyOut(uint64_t attenOutOffset, LocalTensor<OUTPUT_T> &attenOutUb, uint32_t startRow,
                                               uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount);

    TPipe *pipe;

    __gm__ uint8_t* currentKey;    // pageattention需要
    __gm__ uint8_t* currentValue;  // pageattention需要
    __gm__ uint8_t* blocktablePtr; // pageattention需要

    const FlashAttentionScoreSimplifiedTilingData *__restrict tilingData;
    /* =====================GM变量==================== */
    GlobalTensor<INPUT_T> queryGm;
    GlobalTensor<INPUT_T> keyGm;
    GlobalTensor<OUTPUT_T> pseGm;
    __gm__ uint8_t *pseSlope;
    GlobalTensor<INPUT_T> valueGm;
    GlobalTensor<OUTPUT_T> attentionOutGm;
    GlobalTensor<float> softmaxMaxGm;
    GlobalTensor<float> softmaxSumGm;
    GlobalTensor<uint8_t> dropMaskGm;
    GlobalTensor<uint8_t> attenMaskGmInt;
    GlobalTensor<T> bmm2ResGm[3];
    GlobalTensor<T> vec2ResGm[3];
    GlobalTensor<float> deScaleQGm;
    GlobalTensor<float> deScaleKGm;
    GlobalTensor<float> deScaleVGm;
    GlobalTensor<INPUT_T> queryRopeGm;
    GlobalTensor<INPUT_T> keyRopeGm;
    GM_ADDR prefixNAddr;

    GlobalTensor<int64_t> queryPaddingSizeGm;
    GlobalTensor<int64_t> kvPaddingSizeGm;
    GlobalTensor<float> softmaxLseGm;
    GlobalTensor<T> accumOutGm;
    GlobalTensor<T> softmaxFDMaxGm;
    GlobalTensor<T> softmaxFDSumGm;

    /* =====================UB变量==================== */
    TBuf<> dropMaskBuf;
    TBuf<> dropMaskIndexBuf;
    TQue<QuePosition::VECIN, 1> dropMaskInQue;

    TBuf<> commonTBuf; // common的复用空间

    TBuf<> lseTmpBuff;
    TQue<QuePosition::VECIN, 1> softmaxMaxInputQue;
    TQue<QuePosition::VECIN, 1> softmaxSumInputQue;
    TQue<QuePosition::VECIN, 1> accumOutInputQue;
    TQue<QuePosition::VECOUT, 1> FDResOutputQue;

    TQue<QuePosition::VECOUT, 1> stage1OutQue[2];
    TQue<QuePosition::VECIN, 1> attenMaskInQue[2];
    TQue<QuePosition::VECIN, 1> pseInQue;
    TBuf<> bmm1ResBuf[2];
    TBuf<> bmm2ResBuf[2];
    TQue<QuePosition::VECOUT, 1> stage2OutQue[2];
    TBuf<> softmaxMaxBuf[3];
    TBuf<> softmaxSumBuf[3];
    TBuf<> softmaxExpBuf[3];
    TBuf<> vselrIndexesBuf[4];
    TQue<QuePosition::VECOUT, 1> softmaxLseQueue;

    /* 用来做Broadcast[S1,1]->[S2,8]的临时UB区域 */
    TQue<QuePosition::VECOUT, 1> maxBrdcst;
    TQue<QuePosition::VECOUT, 1> sumBrdcst;
    /* Vector1结果存放在L1上，使用Tscm变量来存储 */
    TSCM<QuePosition::VECIN, 1, 0x4> scm[2];
    /* 用于减少在没有对应可选输入时AllocTensor的Scalar开销 */
    LocalTensor<OUTPUT_T> dummyPseTensor;
    LocalTensor<uint8_t> dummyAttenMaskTensor;

    LocalTensor<uint8_t> dummyDropMaskTensor;
    /* =====================核Index信息==================== */
    int32_t blockIdx;
    /* =================编译期常量的基本块信息++=============== */
    static constexpr uint32_t dTemplateAlign64 = Align64Func((uint16_t)dVTemplateType);
    static constexpr uint32_t s1BaseSize = (uint32_t)s1TemplateType;
    static constexpr uint32_t s2BaseSize = (uint32_t)s2TemplateType;
    static constexpr uint32_t vec1S2CopyCountDn = s1BaseSize / 32;
    static constexpr uint32_t vec1S2CopyLenDn = s2BaseSize / 2;
    static constexpr uint32_t vec1HalfS1BaseSize = s1BaseSize  / 2;
    static constexpr uint32_t vec1S2strideDn = s2BaseSize * 8;
    static constexpr uint32_t vec1ScmBlock = s1BaseSize * 8;
    static constexpr uint32_t vec1ScmBlockFp32 = s1BaseSize * 4;
    static constexpr uint32_t vec1ScmBlockFp8 = s1BaseSize * 16;
    static constexpr uint32_t vec1ResOffsetDn = s2BaseSize * 32 + 64;
    static constexpr uint32_t vec1Srcstride = s1BaseSize / 2 + 1;

    static constexpr uint32_t BUFFER_SIZE_BYTE_32K = 32768;
    static constexpr uint32_t FP32_ONE_BLOCK_SIZE = 8;
    static constexpr uint32_t gSplitMax = 16;

    /* ===========常量信息，只和输入shape相关的信息============= */
    ConstInfo<isInfer> constInfo;
    PseInfo pseInfo;
    AttenMaskInfo attenMaskInfo;
    DropMaskInfo dropMaskInfo;

    /* =================其他正向独有的一些信息================= */
    // KeyOffset记录，value总是可以使用上一次Key的Offset
    int64_t keyOffset[3];
    int64_t keyRopeOffset[3];
    FAFlagData keyFlag[3] = {};
    // MlaFAFlagData keyRopeFlag[3] = {};
    // 下一次的key的offset，在预取的场景下可以避免重复计算。
    int64_t nextKeyOffset = 0;
    int64_t nextKeyRopeOffset = 0;
    // 用来判断S2是否可以复用的上一次的B和N2的index
    int64_t lastBIdx = -1;
    int64_t lastN2Idx = -1;
    // Bmm2阶段subblock在Gm上的偏移
    int64_t bmm2SubBlockOffset = 0;
    int64_t vec2SubBlockOffset = 0;
    static constexpr bool hasPse = pseMode != PseTypeEnum::PSE_NONE_TYPE;
    static constexpr bool hasPseOuter = (pseMode == PseTypeEnum::PSE_OUTER_ADD_MUL_TYPE) ||
                                        (pseMode == PseTypeEnum::PSE_OUTER_MUL_ADD_TYPE);
    static constexpr bool containAllOptionalInput = hasPse && hasAtten && hasDrop;
    bool softMaxCheckRes = true;
    T negativeFloatScalar;
    T positiveFloatScalar;
    static constexpr bool isFp8 = IsSameType<INPUT_T, float8_e5m2_t>::value ||
                                  IsSameType<INPUT_T, float8_e4m3_t>::value ||
                                  IsSameType<INPUT_T, hifloat8_t>::value;
    /* 是否使能dn的信息; 没有可选输入并且S2切分的时候使用dn，s2比较小的时候nd效果更好 */
    static constexpr bool useDn = IsDn((IsSameType<INPUT_T, float>::value || isFp8), pseMode, hasAtten, hasDrop,
                                       s2NonSplit, s1BaseSize == 64, dTemplateType, hasRope);
    static constexpr bool bmm2Write2Ub = GetC2Position(dVTemplateType,
        UbOutCondition<INPUT_T>(IsSameType<INPUT_T, float>::value, pseMode, hasAtten, hasDrop, s2NonSplit,
        s1BaseSize == 64), (s2BaseSize == 256 && s1BaseSize == 64)) == TPosition::VECCALC;
    static constexpr bool splitD = (uint16_t)dVTemplateType > (uint16_t)DTemplateType::Aligned256;
    bool enableKVPrefetch = true;

    // Unpack参数
    GM_ADDR actualSeqQlenAddr;
    GM_ADDR actualSeqKvlenAddr;
    GlobalTensor<int64_t> qListGm;
    GlobalTensor<int64_t> kvListGm;
    uint64_t s1OuterSizeAcc;
    uint64_t s1SizeAcc;
    uint64_t s2SizeAcc;
    uint64_t b1SSOffset;
    uint64_t b1SSOffsetAlign16;
    uint64_t dSizeFull;
    int64_t dBasicBlock;
};

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::Init(
    __gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *pse, __gm__ uint8_t *dropMask,
    __gm__ uint8_t *paddingMask, __gm__ uint8_t *attenMask, __gm__ uint8_t *prefix, __gm__ uint8_t *actualSeqLengths,
    __gm__ uint8_t *actualSeqLengthsKv, __gm__ uint8_t *blockTable, __gm__ uint8_t *queryPaddingSize,
    __gm__ uint8_t *kvPaddingSize, __gm__ uint8_t *deqScaleQ, __gm__ uint8_t *deqScaleK, __gm__ uint8_t *deqScaleV,
    __gm__ uint8_t *queryRope, __gm__ uint8_t *keyRope, __gm__ uint8_t *softmaxMax, __gm__ uint8_t *softmaxSum,
    __gm__ uint8_t *softmaxOut, __gm__ uint8_t *softmaxLse, __gm__ uint8_t *attentionOut, __gm__ uint8_t *workspace,
    TSCM<QuePosition::VECIN, 1, 0x4> vec1ScmPing, TSCM<QuePosition::VECIN, 1, 0x4> vec1ScmPong,
    const FlashAttentionScoreSimplifiedTilingData *__restrict tiling, TPipe *tPipe)
{
    scm[0] = vec1ScmPing;
    scm[1] = vec1ScmPong;
    this->InitInput(query, key, value, pse, dropMask, paddingMask, attenMask, prefix, deqScaleQ, deqScaleK, deqScaleV, 
                    queryRope, keyRope, blockTable, queryPaddingSize, kvPaddingSize, softmaxMax, softmaxSum, softmaxOut,
                    softmaxLse, attentionOut, workspace, tiling, tPipe); // gm设置

    this->ComputeConstexpr();

    if constexpr (isInfer) {
        if (constInfo.isQHasLeftPadding) {
            queryPaddingSizeGm.SetGlobalBuffer((__gm__ int64_t*)queryPaddingSize);
            constInfo.queryRightPaddingSize = (queryPaddingSizeGm.GetValue(0) > 0) ? queryPaddingSizeGm.GetValue(0) : 0;
        }
        if (constInfo.isKVHasLeftPadding) {
            kvPaddingSizeGm.SetGlobalBuffer((__gm__ int64_t*)kvPaddingSize);
            constInfo.kvRightPaddingSize = (kvPaddingSizeGm.GetValue(0) > 0) ? kvPaddingSizeGm.GetValue(0) : 0;
        }
        if (constInfo.isSoftmaxLseEnable) {
            softmaxLseGm.SetGlobalBuffer((__gm__ float*)softmaxLse);
        }
        if (!constInfo.isActualLenDimsNull) {
            qListGm.SetGlobalBuffer((__gm__ int64_t*)actualSeqLengths,
                tilingData->inputParamsRegbase.bSize);
            actualSeqQlenAddr = actualSeqLengths;
        }
        if (!constInfo.isActualLenDimsKVNull) {
            kvListGm.SetGlobalBuffer((__gm__ int64_t*)actualSeqLengthsKv,
                tilingData->inputParamsRegbase.bSize);
            actualSeqKvlenAddr = actualSeqLengthsKv;
        }
        if (this->tilingData->initOutputParams.needInit == 1) {
            InitOutputSingleCore();
            if (constInfo.isSoftmaxLseEnable) {
                InitLseOutputSingleCore();
            }
        }
    } else if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        qListGm.SetGlobalBuffer((__gm__ int64_t *)actualSeqLengths);
        kvListGm.SetGlobalBuffer((__gm__ int64_t *)actualSeqLengthsKv);
        // 初始化unpack
        actualSeqQlenAddr = actualSeqLengths;
        actualSeqKvlenAddr = actualSeqLengthsKv;
    }
    this->InitBuffer();
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::InitOutputSingleCore()
{
    auto &initParams = this->tilingData->initOutputParams;
    uint32_t tailSize = initParams.totalOutputSize - this->blockIdx * initParams.singleCoreSize;
    uint32_t singleInitOutputSize = tailSize < initParams.singleCoreSize ? tailSize : initParams.singleCoreSize;
    InitOutput<OUTPUT_T>(attentionOutGm[this->blockIdx * initParams.singleCoreSize], singleInitOutputSize, 0.0);
    SyncAll();
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::InitLseOutputSingleCore()
{
    int64_t tmpBlockIdx = this->blockIdx;
    int64_t coreNum = GetBlockNum() * GetTaskRation();
    auto &initParams = this->tilingData->initOutputParams;
    if (coreNum != 0 && tmpBlockIdx < coreNum) {
        int64_t singleCoreLseSize = initParams.totalSoftMaxLseOutputSize / coreNum;
        uint32_t tailSize = initParams.totalSoftMaxLseOutputSize - this->blockIdx * singleCoreLseSize;
        uint32_t singleInitLseSize = tailSize < singleCoreLseSize ? tailSize : singleCoreLseSize;
        InitOutput<float>(softmaxLseGm[tmpBlockIdx * singleCoreLseSize], singleInitLseSize, 3e+99); // 3e+99:set the value of invalid batch to inf
        SyncAll();
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::GetExtremeValue(
    T &negativeScalar, T &positiveScalar)
{
    if constexpr (IsSameType<T, float>::value) {
        uint32_t tmp1 = NEGATIVE_MIN_VAULE_FP32;
        negativeScalar = *((float *)&tmp1);
        if constexpr (implMode == ImplModeEnum::AA_INVALID_LINE_HIGH_PRECISION || IsSameType<INPUT_T, float>::value) {
            if (this->tilingData->inputParamsRegbase.implMode ==
                static_cast<uint8_t>(ImplModeEnum::AA_INVALID_LINE_HIGH_PRECISION)) {
                uint32_t tmp2 = POSITIVE_MAX_VALUE_FP32;
                positiveScalar = *((float *)&tmp2);
            }
        }
    } else {
        uint16_t tmp1 = NEGATIVE_MIN_VAULE_FP16;
        negativeScalar = *((half *)&tmp1);
        if constexpr (implMode == ImplModeEnum::AA_INVALID_LINE_HIGH_PRECISION || IsSameType<INPUT_T, float>::value) {
            if (this->tilingData->inputParamsRegbase.implMode ==
                static_cast<uint8_t>(ImplModeEnum::AA_INVALID_LINE_HIGH_PRECISION)) {
                uint16_t tmp2 = POSITIVE_MAX_VALUE_FP16;
                positiveScalar = *((half *)&tmp2);
            }
        }
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::InitInput(
    __gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *pse, __gm__ uint8_t *dropMask,
    __gm__ uint8_t *paddingMask, __gm__ uint8_t *attenMask, __gm__ uint8_t *prefix, __gm__ uint8_t *deqScaleQ,
    __gm__ uint8_t *deqScaleK, __gm__ uint8_t *deqScaleV, __gm__ uint8_t *queryRope, __gm__ uint8_t *keyRope,
    __gm__ uint8_t *blockTable, __gm__ uint8_t *queryPaddingSize,
    __gm__ uint8_t *kvPaddingSize, __gm__ uint8_t *softmaxMax, __gm__ uint8_t *softmaxSum, __gm__ uint8_t *softmaxOut, 
    __gm__ uint8_t *softmaxLse, __gm__ uint8_t *attentionOut, __gm__ uint8_t *workspace,
    const FlashAttentionScoreSimplifiedTilingData *__restrict tiling, TPipe *tPipe)
{
    this->blockIdx = GetBlockIdx();
    constInfo.subBlockIdx = get_subblockid();
    this->pipe = tPipe;
    this->tilingData = tiling;
    this->prefixNAddr = prefix;
    // init global buffer
    this->queryGm.SetGlobalBuffer((__gm__ INPUT_T *)query);
    if constexpr (isInfer) {
        if (this->tilingData->inputParamsRegbase.fromFused) {
            ListTensorDesc keyListTensorDescInit((__gm__ void*)key);
            ListTensorDesc valueListTensorDescInit((__gm__ void*)value);
            currentKey = (__gm__ uint8_t*)keyListTensorDescInit.GetDataPtr<__gm__ uint8_t>(0);
            currentValue = (__gm__ uint8_t*)valueListTensorDescInit.GetDataPtr<__gm__ uint8_t>(0);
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
    } else {
        this->keyGm.SetGlobalBuffer((__gm__ INPUT_T *)key);
        this->valueGm.SetGlobalBuffer((__gm__ INPUT_T *)value);
    }

    if constexpr (isPa) {
        blocktablePtr = blockTable;
    }
    this->pseGm.SetGlobalBuffer((__gm__ OUTPUT_T *)pse);
    this->deScaleQGm.SetGlobalBuffer((__gm__ float *)deqScaleQ);
    this->deScaleKGm.SetGlobalBuffer((__gm__ float *)deqScaleK);
    this->deScaleVGm.SetGlobalBuffer((__gm__ float *)deqScaleV);
    this->queryRopeGm.SetGlobalBuffer((__gm__ INPUT_T *)queryRope);
    this->keyRopeGm.SetGlobalBuffer((__gm__ INPUT_T *)keyRope);
    this->pseSlope = pse;

    this->dropMaskInfo.boolMode = this->tilingData->inputParamsRegbase.needDropMaskOp == 1;
    if (this->dropMaskInfo.boolMode) {
        this->dropMaskGm.SetGlobalBuffer(workspace);
        workspace += this->tilingData->dropmaskParamsRegbase.shapeTotalSize;
    } else {
        this->dropMaskGm.SetGlobalBuffer((__gm__ uint8_t *)dropMask);
    }

    this->attenMaskGmInt.SetGlobalBuffer((__gm__ uint8_t *)attenMask);
    if constexpr (!isInfer) {
        this->softmaxMaxGm.SetGlobalBuffer((__gm__ float *)softmaxMax);
        this->softmaxSumGm.SetGlobalBuffer((__gm__ float *)softmaxSum);
    }
    this->attentionOutGm.SetGlobalBuffer((__gm__ OUTPUT_T *)attentionOut);

    this->dBasicBlock = Align64Func((uint16_t)this->tilingData->inputParamsRegbase.dSizeV);
    int64_t bmm2ResBlock = this->tilingData->inputParamsRegbase.dSizeV;
    if constexpr (splitD) {
        bmm2ResBlock = (int64_t)dVTemplateType;
    }
    if constexpr (isInfer && isFd) {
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
    if constexpr (!bmm2Write2Ub) {
        int64_t mm2ResultSize = (s1BaseSize) * bmm2ResBlock; // 使用Cube计算的总大小， Gm上的数据按照实际的dSize存储
        int64_t mm2Offset = CeilDiv(mm2ResultSize, 128) * 128 * sizeof(T);
        int64_t vec2ResultSize = (s1BaseSize) * this->dBasicBlock;
        int64_t vec2Offset = CeilDiv(vec2ResultSize, 128) * 128 * sizeof(T);
        int64_t totalOffset = (this->blockIdx >> 1) * 3 * mm2Offset;
        if constexpr (splitD) {
            totalOffset = (this->blockIdx >> 1) * 3 * (mm2Offset + vec2Offset);
        }
        // SameB模式下V0和V1调用IterateAll的时候填写的地址相同
        this->bmm2ResGm[0].SetGlobalBuffer((__gm__ T *)(workspace + totalOffset));
        this->bmm2ResGm[1].SetGlobalBuffer((__gm__ T *)(workspace + totalOffset + mm2Offset));
        this->bmm2ResGm[2].SetGlobalBuffer((__gm__ T *)(workspace + totalOffset + mm2Offset * 2));
        if constexpr (splitD) {
            this->vec2ResGm[0].SetGlobalBuffer((__gm__ T *)(workspace + totalOffset + mm2Offset * 3));
            this->vec2ResGm[1].SetGlobalBuffer((__gm__ T *)(workspace + totalOffset + mm2Offset * 3 + vec2Offset));
            this->vec2ResGm[2].SetGlobalBuffer((__gm__ T *)(workspace + totalOffset + mm2Offset * 3 + vec2Offset * 2));
            vec2SubBlockOffset = constInfo.subBlockIdx * vec2ResultSize >> 1;
        }
        bmm2SubBlockOffset = constInfo.subBlockIdx * mm2ResultSize >> 1; // s1BaseSize一定可以被2整除
   }
   this->GetExtremeValue(this->negativeFloatScalar, this->positiveFloatScalar);
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::SoftmaxInitBuffer()
{
    this->pipe->InitBuffer(this->softmaxSumBuf[0], 256); // [64, 1]
    this->pipe->InitBuffer(this->softmaxSumBuf[1], 256); // [64, 1]
    this->pipe->InitBuffer(this->softmaxSumBuf[2], 256); // [64, 1]
    if constexpr (!IsSameType<INPUT_T, float>::value || !containAllOptionalInput) {  // fp32且有全部可选输入时，不分配这块UB
        this->pipe->InitBuffer(this->maxBrdcst, 1, 2048); // [64, 8]
    }
    this->pipe->InitBuffer(this->sumBrdcst, 1, 2048); // [64, 8]
    this->pipe->InitBuffer(this->softmaxMaxBuf[0], 256); // [64, 1]
    this->pipe->InitBuffer(this->softmaxMaxBuf[1], 256); // [64, 1]
    this->pipe->InitBuffer(this->softmaxMaxBuf[2], 256); // [64, 1]
    this->pipe->InitBuffer(this->softmaxExpBuf[0], 256); // [64, 1]
    this->pipe->InitBuffer(this->softmaxExpBuf[1], 256); // [64, 1]
    this->pipe->InitBuffer(this->softmaxExpBuf[2], 256); // [64, 1]

    if constexpr (isInfer) {
        if (constInfo.isSoftmaxLseEnable) {
            pipe->InitBuffer(softmaxLseQueue, 1, (s1BaseSize >> 1U) * sizeof(float) * 8); // 8: 适配TND，每行的结果存为8个重复lse元素（32B对齐）
        }
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::InitBuffer()
{
    if constexpr (s2BaseSize == 256) {
        if constexpr (s1BaseSize == 128) {
            this->pipe->InitBuffer(this->bmm2ResBuf[0], 64 * dTemplateAlign64 * sizeof(T));
            this->pipe->InitBuffer(this->bmm2ResBuf[1], 64 * dTemplateAlign64 * sizeof(T));
            this->pipe->InitBuffer(this->stage2OutQue[0], 1, 64 * dTemplateAlign64 * sizeof(T));
            SoftmaxInitBuffer();
            this->pipe->InitBuffer(this->stage1OutQue[0], 1, 33024);
            this->pipe->InitBuffer(this->bmm1ResBuf[0], 65536);
            this->pipe->InitBuffer(this->bmm1ResBuf[1], 65536);
        } else {
            SoftmaxInitBuffer();
            this->pipe->InitBuffer(this->commonTBuf, 512); // 实际上只需要512Bytes
            this->pipe->InitBuffer(this->bmm2ResBuf[0], 32 * dTemplateAlign64 * sizeof(T));
            this->pipe->InitBuffer(this->bmm2ResBuf[1], 32 * dTemplateAlign64 * sizeof(T));
            this->pipe->InitBuffer(this->stage2OutQue[0], 1, 32 * dTemplateAlign64 * sizeof(T));
            this->pipe->InitBuffer(this->stage1OutQue[0], 1, 16896);
            this->pipe->InitBuffer(this->stage1OutQue[1], 1, 16896);
            this->pipe->InitBuffer(this->bmm1ResBuf[0], 32768);
            this->pipe->InitBuffer(this->bmm1ResBuf[1], 32768);
            if constexpr (hasAtten) {
                this->pipe->InitBuffer(this->attenMaskInQue[0], 1, 8192);
                this->pipe->InitBuffer(this->attenMaskInQue[1], 1, 8192);
            }
            if constexpr (hasPseOuter) {
                this->pipe->InitBuffer(this->pseInQue, 1, 16384);
            }
        }
    } else {
        SoftmaxInitBuffer();
        if constexpr (!useDn) {
            if constexpr (hasPseOuter) {
                if constexpr (IsSameType<INPUT_T, float>::value) {
                    this->pipe->InitBuffer(this->pseInQue, 1, 32768);
                } else {
                    this->pipe->InitBuffer(this->pseInQue, 1, 16384);
                }
            }

            if constexpr (hasAtten) {
                this->pipe->InitBuffer(this->attenMaskInQue[0], 1, 8192);
                this->pipe->InitBuffer(this->attenMaskInQue[1], 1, 8192);
            }

            if constexpr (hasDrop) {
                if constexpr (!IsSameType<INPUT_T, float>::value || !containAllOptionalInput) {
                    this->pipe->InitBuffer(this->dropMaskInQue, 1, 8192);
                }
                this->pipe->InitBuffer(this->dropMaskIndexBuf, 2048);
                this->pipe->InitBuffer(this->dropMaskBuf, 1024);
            }

            if constexpr (!IsSameType<INPUT_T, float>::value) {
                this->pipe->InitBuffer(this->commonTBuf, 512); // 实际上只需要512Bytes
            }
        }
        if constexpr (bmm2Write2Ub) {
            // 小于128Bmm2结果和Vec2结果都在UB
            this->pipe->InitBuffer(this->bmm2ResBuf[0], 64 * dTemplateAlign64 * sizeof(T));
            this->pipe->InitBuffer(this->bmm2ResBuf[1], 64 * dTemplateAlign64 * sizeof(T));
            if constexpr (s2NonSplit) {
                this->pipe->InitBuffer(this->stage2OutQue[0], 1, 64 * dTemplateAlign64 * sizeof(OUTPUT_T));
                this->pipe->InitBuffer(this->stage2OutQue[1], 1, 64 * dTemplateAlign64 * sizeof(OUTPUT_T));
            } else {
                this->pipe->InitBuffer(this->stage2OutQue[0], 1, 64 * dTemplateAlign64 * sizeof(T));
            }
        } else if constexpr (dTemplateAlign64 <= 256) {
            // bmm2结果在Gm，Vector2结果在UB，开启多层循环，每次处理32KB
            this->pipe->InitBuffer(this->bmm2ResBuf[0], 32768);
            if constexpr (s2NonSplit) {
                this->pipe->InitBuffer(this->stage2OutQue[0], 1, 64 * dTemplateAlign64 * sizeof(OUTPUT_T));
                this->pipe->InitBuffer(this->stage2OutQue[1], 1, 64 * dTemplateAlign64 * sizeof(OUTPUT_T));
            } else {
                this->pipe->InitBuffer(this->stage2OutQue[0], 1, 64 * dTemplateAlign64 * sizeof(T));
            }
        } else {
            // bmm2结果在Gm，Vector2结果也在Gm，开启多层循环，每次处理32KB
            this->pipe->InitBuffer(this->bmm2ResBuf[0], 32768);
            this->pipe->InitBuffer(this->stage2OutQue[0], 1, 32768);
        }
        if constexpr (IsSameType<INPUT_T, float>::value) {
            this->pipe->InitBuffer(this->stage1OutQue[0], 1, 33280);
        } else if constexpr (isFp8) {
            this->pipe->InitBuffer(this->stage1OutQue[0], 1, 8320);
            this->pipe->InitBuffer(this->stage1OutQue[1], 1, 8320);
        } else {
            this->pipe->InitBuffer(this->stage1OutQue[0], 1, 16640);
            this->pipe->InitBuffer(this->stage1OutQue[1], 1, 16640);
        }
        this->pipe->InitBuffer(this->bmm1ResBuf[0], 32768);
        this->pipe->InitBuffer(this->bmm1ResBuf[1], 32768);
    }
    if constexpr (isFp8) {
        this->pipe->InitBuffer(this->vselrIndexesBuf[static_cast<int>(VselrIndexEnum::GT_64_AND_LTE_128_INDEX)], 128); // s2realsize (64, 128]
        this->pipe->InitBuffer(this->vselrIndexesBuf[static_cast<int>(VselrIndexEnum::GT_0_AND_LTE_64_INDEX)], 64);  // s2realsize (0, 64]

        LocalTensor<uint8_t> vselrIndexesBuf =
            this->vselrIndexesBuf[static_cast<int>(VselrIndexEnum::GT_64_AND_LTE_128_INDEX)].template Get<uint8_t>();
        for (int i = 0; i < 128; i++) {
            vselrIndexesBuf.SetValue(i, i * 2); 
        }
        vselrIndexesBuf =
            this->vselrIndexesBuf[static_cast<int>(VselrIndexEnum::GT_0_AND_LTE_64_INDEX)].template Get<uint8_t>();
        for (int i = 0; i < 64; i++) {
            vselrIndexesBuf.SetValue(i, i * 4); 
        }
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ComputeConstexpr()
{
    constInfo.s1BaseSize = s1BaseSize;
    constInfo.s2BaseSize = s2BaseSize;
    // 计算轴的乘积
    auto &inputParamsRegbase = this->tilingData->inputParamsRegbase;

    constInfo.n2Size = inputParamsRegbase.n2Size;
    constInfo.s1Size = inputParamsRegbase.s1Size;
    constInfo.s2Size = inputParamsRegbase.s2Size;
    if constexpr (isFd) {
        constInfo.splitKVNum = inputParamsRegbase.kvSplitPart;
        constInfo.sInnerLoopSize = CeilDivision(constInfo.s2Size, constInfo.splitKVNum);
        constInfo.actualCombineLoopSize = CeilDivision(constInfo.s2Size, constInfo.sInnerLoopSize);
    }
    constInfo.s1BlockCnt = CeilDivision(constInfo.s1Size, FP8_QUANT_BLOCK_SIZE);
    constInfo.s2BlockCnt = CeilDivision(constInfo.s2Size, FP8_QUANT_BLOCK_SIZE);
    constInfo.dSize = inputParamsRegbase.dSize;
    constInfo.dSizeV = inputParamsRegbase.dSizeV;
    if constexpr (hasRope) {
        constInfo.dSizeRope = inputParamsRegbase.dSizeRope;
    } else {
        constInfo.dSizeRope = 0;
    }
    constInfo.gSize = inputParamsRegbase.gSize;
    constInfo.s1OuterSize = this->tilingData->multiCoreParamsRegbase.s1OuterSize;

    constInfo.s1D = constInfo.s1Size * constInfo.dSize;
    constInfo.s2D = constInfo.s2Size * constInfo.dSize;
    constInfo.gD = constInfo.gSize * constInfo.dSize;
    constInfo.n2D = constInfo.n2Size * constInfo.dSize;
    constInfo.s1Dv = constInfo.s1Size * constInfo.dSizeV;
    constInfo.s2Dv = constInfo.s2Size * constInfo.dSizeV;
    constInfo.gDv = constInfo.gSize * constInfo.dSizeV;
    constInfo.n2Dv = constInfo.n2Size * constInfo.dSizeV;
    constInfo.s1S2 = constInfo.s1Size * constInfo.s2Size;
    constInfo.gS1 = constInfo.gSize * constInfo.s1Size;
    constInfo.n2G = constInfo.n2Size * constInfo.gSize;
    constInfo.gS1o = constInfo.gSize * constInfo.s1OuterSize;

    int64_t bSize = inputParamsRegbase.bSize;
    constInfo.bN2D = bSize * constInfo.n2D;
    constInfo.bN2Dv = bSize * constInfo.n2Dv;
    constInfo.n2GS1o = constInfo.n2Size * constInfo.gS1o;
    constInfo.gS1D = constInfo.gSize * constInfo.s1D;
    constInfo.n2S2D = constInfo.n2Size * constInfo.s2D;
    constInfo.n2GD = constInfo.n2Size * constInfo.gD;
    constInfo.bN2GD = bSize * constInfo.n2GD;
    constInfo.gS1Dv = constInfo.gSize * constInfo.s1Dv;
    constInfo.n2S2Dv = constInfo.n2Size * constInfo.s2Dv;
    constInfo.n2GDv = constInfo.n2Size * constInfo.gDv;
    constInfo.bN2GDv = bSize * constInfo.n2GDv;

    constInfo.gS1S2 = constInfo.gSize * constInfo.s1S2;
    constInfo.n2GS1 = constInfo.n2Size * constInfo.gS1;

    constInfo.n2GS1D = constInfo.n2Size * constInfo.gS1D;
    constInfo.n2GS1Dv = constInfo.n2Size * constInfo.gS1Dv;
    // 计算切分轴的乘积
    constInfo.s2BaseN2D = s2BaseSize * constInfo.n2D;
    constInfo.s2BaseN2Dv = s2BaseSize * constInfo.n2Dv;
    if constexpr (isInfer) {
        constInfo.n2S2D /= inputParamsRegbase.headNumRatio;
        constInfo.n2S2Dv /= inputParamsRegbase.headNumRatio;
        constInfo.s2BaseN2D /= inputParamsRegbase.headNumRatio;
        constInfo.s2BaseN2Dv /= inputParamsRegbase.headNumRatio;
    }
    constInfo.layoutType = inputParamsRegbase.layoutType;
    constInfo.scaleValue = static_cast<float>(inputParamsRegbase.scaleValue);

    if constexpr (hasRope) {
        constInfo.s1DR = constInfo.s1Size * constInfo.dSizeRope;
        constInfo.s2DR = constInfo.s2Size * constInfo.dSizeRope;
        constInfo.gDR = constInfo.gSize * constInfo.dSizeRope;
        constInfo.n2DR = constInfo.n2Size * constInfo.dSizeRope;
        constInfo.bN2DR = bSize * constInfo.n2DR;
        constInfo.gS1DR = constInfo.gSize * constInfo.s1DR;
        constInfo.n2S2DR = constInfo.n2Size * constInfo.s2DR;
        constInfo.n2GDR = constInfo.n2Size * constInfo.gDR;
        constInfo.bN2GDR = bSize * constInfo.n2GDR;
        constInfo.n2GS1DR = constInfo.n2Size * constInfo.gS1DR;
        constInfo.s2BaseN2DR = s2BaseSize * constInfo.n2DR;
    }
    if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        // (BS)ND
        constInfo.s1BaseN2GD = s1BaseSize * constInfo.n2GD;
        constInfo.s1BaseN2GDv = s1BaseSize * constInfo.n2GDv;
        if constexpr (hasRope) {
            constInfo.s1BaseN2GDR = s1BaseSize * constInfo.n2GDR;
        }
        constInfo.mm1Ka = constInfo.n2GD;
        constInfo.mm1Kb = constInfo.n2D;
        constInfo.mm2Kb = constInfo.n2Dv;
        if constexpr (isInfer) {
            constInfo.mm1Kb /= inputParamsRegbase.headNumRatio;
            constInfo.mm2Kb /= inputParamsRegbase.headNumRatio;
        }
        constInfo.attentionOutStride = (constInfo.n2Size * constInfo.gSize - 1) * constInfo.dSizeV * sizeof(OUTPUT_T);
    } else {
        if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BSH) {
            // BSH/BSNGD
            constInfo.s1BaseN2GD = s1BaseSize * constInfo.n2GD;
            constInfo.s1BaseN2GDv = s1BaseSize * constInfo.n2GDv;
            if constexpr (hasRope) {
                constInfo.s1BaseN2GDR = s1BaseSize * constInfo.n2GDR;
            }
            constInfo.mm1Ka = constInfo.n2GD;
            constInfo.mm1Kb = constInfo.n2D;
            constInfo.mm2Kb = constInfo.n2Dv;
            constInfo.attentionOutStride =
                (constInfo.n2Size * constInfo.gSize - 1) * constInfo.dSizeV * sizeof(OUTPUT_T);
            if constexpr (isInfer) {
                constInfo.mm1Ka = constInfo.n2D;
                constInfo.mm1Kb /= inputParamsRegbase.headNumRatio;
                constInfo.mm2Kb /= inputParamsRegbase.headNumRatio;
                if (inputParamsRegbase.isGqa) {
                    constInfo.mm1Ka = constInfo.dSize;
                    constInfo.attentionOutStride = 0;
                }
            }
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_SBH) {
            // SBH/SBNGD
            constInfo.s1BaseBN2GD = s1BaseSize * constInfo.bN2GD;
            constInfo.s2BaseBN2D = bSize * constInfo.s2BaseN2D;
            constInfo.s1BaseBN2GDv = s1BaseSize * constInfo.bN2GDv;
            constInfo.s2BaseBN2Dv = bSize * constInfo.s2BaseN2Dv;
            if constexpr (hasRope) {
                constInfo.s1BaseBN2GDR = s1BaseSize * constInfo.bN2GDR;
                constInfo.s2BaseBN2DR = bSize * constInfo.s2BaseN2DR;
            }
            constInfo.mm1Ka = constInfo.bN2GD;
            constInfo.mm1Kb = constInfo.bN2D;
            constInfo.mm2Kb = constInfo.bN2Dv;
            constInfo.attentionOutStride =
                (bSize * constInfo.n2Size * constInfo.gSize - 1) * constInfo.dSizeV * sizeof(OUTPUT_T);
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BNSD) {
            // bnsd
            constInfo.s1BaseD = s1BaseSize * constInfo.dSize;
            constInfo.s2BaseD = s2BaseSize * constInfo.dSize;
            constInfo.s1BaseDv = s1BaseSize * constInfo.dSizeV;
            constInfo.s2BaseDv = s2BaseSize * constInfo.dSizeV;
            if constexpr (hasRope) {
                constInfo.s1BaseDR = s1BaseSize * constInfo.dSizeRope;
                constInfo.s2BaseDR = s2BaseSize * constInfo.dSizeRope;
            }
            constInfo.mm1Ka = constInfo.dSize;
            constInfo.mm1Kb = constInfo.dSize;
            constInfo.mm2Kb = constInfo.dSizeV;
            constInfo.attentionOutStride = 0;
        }
    }

    if constexpr (s2NonSplit || (s1BaseSize == 64 && s2BaseSize == 256) || splitD || isFp8) {
        enableKVPrefetch = false;
    }

    if constexpr (hasPse == true) {
        this->pseInfo.pseLayoutType = inputParamsRegbase.pseShapeType;
        this->pseInfo.pseType = inputParamsRegbase.pseType;
        this->pseInfo.pseBSize = inputParamsRegbase.pseBSize;
        this->pseInfo.pseS1Size = inputParamsRegbase.pseS1Size;
        this->pseInfo.pseS2Size = inputParamsRegbase.pseS2Size;
        this->pseInfo.pseEncodeType = (uint32_t)inputParamsRegbase.pseEncodeType;
        this->pseInfo.pseStride = pseInfo.pseLayoutType == pse1S2 ? 0 : s2BaseSize;
        this->pseInfo.qStartIdx = inputParamsRegbase.qStartIdx;
        this->pseInfo.kvStartIdx = inputParamsRegbase.kvStartIdx;
        if (inputParamsRegbase.pseShapeType == pse1S2) {
            constInfo.gS2 = constInfo.gSize * constInfo.s2Size;
        }
    }
    if constexpr (hasAtten == true) {
        this->attenMaskInfo.preTokens = inputParamsRegbase.preTokens;
        this->attenMaskInfo.nextTokens = inputParamsRegbase.nextTokens;
        this->attenMaskInfo.compressMode = inputParamsRegbase.attenMaskCompressMode;
        this->attenMaskInfo.attenMaskShapeType = inputParamsRegbase.attenMaskShapeType;
        this->attenMaskInfo.attenMaskS2Size = inputParamsRegbase.attenMaskS2Size;
        this->attenMaskInfo.prefixNAddr = prefixNAddr;
        this->attenMaskInfo.bandIndex = inputParamsRegbase.bandIndex;
        if (attenMaskInfo.preTokens < constInfo.s1Size) {
            enableKVPrefetch = false;
        }
    }

    if constexpr (hasDrop == true) {
        this->dropMaskInfo.seed = inputParamsRegbase.seed;
        this->dropMaskInfo.offset = inputParamsRegbase.offset;
        this->dropMaskInfo.keepProb = inputParamsRegbase.keepProb;
        this->dropMaskInfo.keepProbUint8 = static_cast<uint8_t>(inputParamsRegbase.keepProbUint8);
        this->dropMaskInfo.dropMaskOuter = inputParamsRegbase.dropMaskOuter;
    }

    // if hasRope, kfc-message is larger than 8 bytes, should call mm's func in order
    if constexpr (!hasRope) {
        if constexpr (!useDn) {
            this->bmm1.SetOrgShape(constInfo.s1Size, constInfo.s2Size, constInfo.mm1Ka,
                constInfo.mm1Kb, s2BaseSize);
        } else {
            this->bmm1.SetOrgShape(constInfo.s2Size, constInfo.s1Size, constInfo.mm1Kb,
                constInfo.mm1Ka, s1BaseSize);
        }
    }
    this->bmm2.SetOrgShape(constInfo.s1Size, constInfo.mm2Kb, s2BaseSize, constInfo.mm2Kb, dTemplateAlign64);

    if constexpr (isInfer) {
        constInfo.aicIdx = this->blockIdx >> 1U;
        constInfo.preTokens = inputParamsRegbase.preTokens;
        constInfo.nextTokens = inputParamsRegbase.nextTokens;
        constInfo.isRowInvalid = inputParamsRegbase.isRowInvalid;
        constInfo.headNumRatio = inputParamsRegbase.headNumRatio;
        constInfo.ropeDSize = inputParamsRegbase.ropeHeadSize;
        constInfo.isGqa = inputParamsRegbase.isGqa;
        constInfo.n1RopeD = constInfo.gSize * constInfo.n2Size * constInfo.ropeDSize;
        constInfo.n2RopeD = constInfo.n2Size * constInfo.ropeDSize;
        constInfo.isKvContinuous = inputParamsRegbase.isKvContinuous;
        constInfo.actualSeqLenSize = inputParamsRegbase.actualSeqLengthsSize;
        constInfo.actualSeqLenKVSize = inputParamsRegbase.actualSeqLengthsKVSize;
        constInfo.isActualLenDimsNull = (inputParamsRegbase.isActualSeqLengthsNull == 1) ? true : false;
        constInfo.isActualLenDimsKVNull = (inputParamsRegbase.isActualSeqLengthsKVNull == 1) ? true : false;
        constInfo.isMaskMultiBatch = ((inputParamsRegbase.attenMaskShapeType == attenMaskBN2GS1S2) || \
            (inputParamsRegbase.attenMaskShapeType == attenMaskBN2GS1S2)) ? 1 : 0;
        constInfo.maskQsSize = inputParamsRegbase.attenMaskS1Size;
        constInfo.maskKVsSize = inputParamsRegbase.attenMaskS2Size;
        constInfo.isQHasLeftPadding = (inputParamsRegbase.isQHasLeftPadding == 1) ? true : false;
        constInfo.isKVHasLeftPadding = (inputParamsRegbase.isKVHasLeftPadding == 1) ? true : false;
        // pageAttention
        constInfo.blockTableDim2 = inputParamsRegbase.blockTableDim2;
        constInfo.blockSize = inputParamsRegbase.blockSize;
        constInfo.paLayoutType = inputParamsRegbase.paLayoutType;
        constInfo.paBlockNumSum = inputParamsRegbase.paBlockNumSum;

        constInfo.pseShiftTypeByteNum = 16U; // 16 for pse type byte num
        constInfo.typeByteNum = FA_BYTE_BLOCK / sizeof(INPUT_T);

        // service vector2
        constInfo.outputTypeByteNum = FA_BYTE_BLOCK / sizeof(OUTPUT_T);
        constInfo.isBSNDOut = inputParamsRegbase.isBSNDOut;
        if (constInfo.isBSNDOut == 1) {
            constInfo.attentionOutStride =
                (constInfo.n2Size * constInfo.gSize - 1) * constInfo.dSizeV * sizeof(OUTPUT_T);
        }

        // lse output
        constInfo.isSoftmaxLseEnable = inputParamsRegbase.isSoftMaxLseEnable;
        constInfo.totalSoftmaxLseOutputSize = this->tilingData->initOutputParams.totalSoftMaxLseOutputSize;
        constInfo.compressMode = inputParamsRegbase.attenMaskCompressMode;
        if ((!constInfo.isActualLenDimsNull) || (!constInfo.isActualLenDimsKVNull) || constInfo.isQHasLeftPadding || \
            constInfo.isKVHasLeftPadding || (constInfo.isKvContinuous == 0)) {
            enableKVPrefetch = false;
        }
    }
}

// sparse functions
S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::GetS1LoopRange(
    int64_t &multiCoreInnerOffset, int64_t &multiCoreInnerLimit)
{
    if constexpr (layout != LayOutTypeEnum::LAYOUT_TND) {
        if constexpr (!hasAtten) {
            return;
        }
        if (this->tilingData->inputParamsRegbase.sparseType <= 0) {
            return;
        }
    }

    // TND/Sparse 场景下负载均衡后每个核获取的结果
    int32_t aicIdx = this->blockIdx >> 1;
    multiCoreInnerOffset = this->tilingData->multiCoreParamsRegbase.sparseStartIdx[aicIdx];
    if (likely((this->tilingData->multiCoreParamsRegbase.coreNum - 1) > aicIdx)) {
        multiCoreInnerLimit = this->tilingData->multiCoreParamsRegbase.sparseStartIdx[aicIdx + 1];
    } else {
        multiCoreInnerLimit = this->tilingData->multiCoreParamsRegbase.totalSize;
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::GetS2LoopRange(RunParamStr<isInfer> &runParam)
{
    if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        int64_t actualS1Len;
        int64_t actualS2Len;
        GetSeqQlenKvlenByBoidx(runParam.boIdx, actualS1Len, actualS2Len);
        if constexpr (hasAtten) {
            if (this->tilingData->inputParamsRegbase.sparseType == static_cast<uint8_t>(SparseModeEnum::CAUSAL)) {
                runParam.s2LineStartIdx = 0;
                runParam.s2LineEndIdx = Min((runParam.s1oIdx + 1) * this->s1BaseSize, actualS2Len);
            } else if (this->tilingData->inputParamsRegbase.sparseType == static_cast<uint8_t>(SparseModeEnum::BAND)) {
                runParam.s2LineStartIdx =
                    Max(runParam.s1oIdx * this->s1BaseSize - this->tilingData->inputParamsRegbase.s1SparseValidSize, 0);
                runParam.s2LineEndIdx =
                    Min((runParam.s1oIdx + 1) * this->s1BaseSize + this->tilingData->inputParamsRegbase.s2SparseValidSize,
                        actualS2Len);
                // s1baseSize行都无效时，需要将startIdx设置为0，,endIdx设置为S2realSize
                if (runParam.s2LineEndIdx - runParam.s2LineStartIdx <= 0) {
                    runParam.s2LineStartIdx = 0;
                    runParam.s2LineEndIdx = actualS2Len;
                }
            } else if (this->tilingData->inputParamsRegbase.sparseType == static_cast<uint8_t>(SparseModeEnum::BAND_COMPRESS)) {
                runParam.s2LineStartIdx = Max(runParam.s1oIdx * this->s1BaseSize - actualS1Len +
                                       Max(actualS2Len - this->tilingData->inputParamsRegbase.preTokens, 0), 0);
                runParam.s2LineEndIdx = Min((runParam.s1oIdx + 1) * this->s1BaseSize + actualS2Len -
                                     Max(actualS1Len - this->tilingData->inputParamsRegbase.nextTokens, 0), actualS2Len);
                // s1baseSize行都无效时，需要将startIdx设置为0，,endIdx设置为S2realSize
                if (runParam.s2LineEndIdx - runParam.s2LineStartIdx <= 0) {
                    runParam.s2LineStartIdx = 0;
                    runParam.s2LineEndIdx = actualS2Len;
                }
            } else if (this->tilingData->inputParamsRegbase.sparseType ==
                    static_cast<uint8_t>(SparseModeEnum::RIGHT_DOWN_CAUSAL_BAND)) {
                if (runParam.boIdx == this->tilingData->inputParamsRegbase.bandIndex) {
                    runParam.s2LineStartIdx = 0;
                    runParam.s2LineEndIdx = Min((runParam.s1oIdx + 1) * this->s1BaseSize + actualS2Len +
                                         this->tilingData->inputParamsRegbase.nextTokens - actualS1Len, actualS2Len);
                } else {
                    runParam.s2LineStartIdx = 0;
                    runParam.s2LineEndIdx = Min((runParam.s1oIdx + 1) * this->s1BaseSize + actualS2Len - actualS1Len, actualS2Len);
                }
            } else if (this->tilingData->inputParamsRegbase.sparseType == static_cast<uint8_t>(SparseModeEnum::BAND_LEFT_UP_CAUSAL)) {
                if (runParam.boIdx == this->tilingData->inputParamsRegbase.bandIndex) {
                    runParam.s2LineStartIdx = 0;
                    runParam.s2LineEndIdx = Min((runParam.s1oIdx + 1) * this->s1BaseSize + actualS2Len -
                                         Max(actualS1Len - this->tilingData->inputParamsRegbase.nextTokens, 0), actualS2Len);
                } else {
                    runParam.s2LineStartIdx = 0;
                    runParam.s2LineEndIdx = Min((runParam.s1oIdx + 1) * this->s1BaseSize, actualS2Len);
                }
            } else if (this->tilingData->inputParamsRegbase.sparseType == static_cast<uint8_t>(SparseModeEnum::PREFIX)) {
                runParam.s2LineStartIdx = 0;
                runParam.s2LineEndIdx = Max((runParam.s1oIdx + 1) * this->s1BaseSize - actualS1Len + actualS2Len,
                                     ((__gm__ int64_t *)this->prefixNAddr)[runParam.boIdx]);
                runParam.s2LineEndIdx = Min(runParam.s2LineEndIdx, actualS2Len);
                if (runParam.s2LineEndIdx - runParam.s2LineStartIdx <= 0) {
                    runParam.s2LineEndIdx = actualS2Len;
                }
            } else {
                runParam.s2LineStartIdx = 0;
                runParam.s2LineEndIdx = actualS2Len;
            }
        } else {
            runParam.s2LineStartIdx = 0;
            runParam.s2LineEndIdx = actualS2Len;
        }

        if constexpr (hasDrop) {
            // 外部传入的drop_mask未进行bit转bool, 需要进行对齐
            runParam.s2LineStartIdx = runParam.s2LineStartIdx >> 4 << 4;
            runParam.s2LineEndIdx = Min(CeilDiv(runParam.s2LineEndIdx, 16) << 4, actualS2Len);
        }
    } else {
        if constexpr (hasAtten) {
            // 计算S2的循环范围相关参数: 后续可 使用static_cast<uint32_t>优化scale性能
            if (this->tilingData->inputParamsRegbase.sparseType == static_cast<uint8_t>(SparseModeEnum::CAUSAL)) { // 下三角
                runParam.s2LineStartIdx = 0;
                runParam.s2LineEndIdx = Min((runParam.s1oIdx + 1) * s1BaseSize, constInfo.s2Size);
            } else if (this->tilingData->inputParamsRegbase.sparseType == static_cast<uint8_t>(SparseModeEnum::BAND)) {
                // 对角线往外扩散场景, s1和s2可能不同
                runParam.s2LineStartIdx = Max(runParam.s1oIdx * s1BaseSize - this->tilingData->inputParamsRegbase.s1SparseValidSize, 0);
                runParam.s2LineEndIdx = Min((runParam.s1oIdx + 1) * s1BaseSize + this->tilingData->inputParamsRegbase.s2SparseValidSize,
                                     constInfo.s2Size);
            } else if (this->tilingData->inputParamsRegbase.sparseType == static_cast<uint8_t>(SparseModeEnum::PREFIX)) {
                runParam.s2LineStartIdx = 0;
                runParam.s2LineEndIdx = Max(s1BaseSize * (runParam.s1oIdx + 1) - constInfo.s1Size + constInfo.s2Size,
                                     ((__gm__ int64_t *)this->prefixNAddr)[runParam.boIdx]);
                if (runParam.s2LineEndIdx <= runParam.s2LineStartIdx) {
                    // 无效行场景至少要算一个基本块
                    runParam.s2LineEndIdx = s2BaseSize;
                } else {
                    runParam.s2LineEndIdx = CeilDiv(runParam.s2LineEndIdx, s2BaseSize) * s2BaseSize;
                }
                runParam.s2LineEndIdx = Min(runParam.s2LineEndIdx, constInfo.s2Size);
            } else { // 其它场景, 如无attention mask
                runParam.s2LineStartIdx = 0;
                runParam.s2LineEndIdx = constInfo.s2Size;
            }
        } else {
            runParam.s2LineStartIdx = 0;
            runParam.s2LineEndIdx = constInfo.s2Size;
        }
    }

    if constexpr (implMode == ImplModeEnum::AA_INVALID_LINE_HIGH_PRECISION || IsSameType<INPUT_T, float>::value) {
        if (this->tilingData->inputParamsRegbase.implMode == static_cast<uint8_t>(ImplModeEnum::AA_INVALID_LINE_HIGH_PRECISION)) {
            if (this->tilingData->inputParamsRegbase.sparseType == static_cast<uint8_t>(SparseModeEnum::BAND)) {
                // s1baseSize行都无效时, 将startIdx设置为0, endIdx设置为S2realSize
                if (runParam.s2LineEndIdx - runParam.s2LineStartIdx <= 0) {
                    runParam.s2LineStartIdx = 0;
                    runParam.s2LineEndIdx = Min(constInfo.s2Size, 128L);
                }
            }
        }
    }

    return;
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ProcessFa()
{
    // 确定核内切分起点
    int64_t multiCoreInnerOffset = (this->blockIdx >> 1) * this->tilingData->multiCoreParamsRegbase.splitFactorSize;
    int64_t multiCoreInnerLimit = multiCoreInnerOffset + this->tilingData->multiCoreParamsRegbase.splitFactorSize;
    if (this->tilingData->multiCoreParamsRegbase.totalSize < multiCoreInnerLimit) {
        multiCoreInnerLimit = this->tilingData->multiCoreParamsRegbase.totalSize;
    }
    // 计算sparse场景下s1的循环范围
    this->GetS1LoopRange(multiCoreInnerOffset, multiCoreInnerLimit);
    // 初始化AxisIdx
    RunParamStr<isInfer> runParam;
    if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        this->CalS1OuterSize(multiCoreInnerOffset, runParam);
    }

    RunInfo<isInfer> runInfo[4];
    int64_t taskId = 0;
    bool notThirdLast = true;
    bool notSecondLast = true;
    bool notLast = true;
    int64_t thirdLast = multiCoreInnerLimit;
    int64_t secondLast = multiCoreInnerLimit + 1;
    int64_t last = multiCoreInnerLimit + 2;
    multiCoreInnerLimit += 3;
    LocalTensor<INPUT_T> scmTensor[2];
    for (int64_t multiCoreInnerIdx = multiCoreInnerOffset; multiCoreInnerIdx < multiCoreInnerLimit;
         multiCoreInnerIdx++) {
        if (multiCoreInnerIdx == secondLast) {
            notSecondLast = false;
        } else if (multiCoreInnerIdx == last) {
            notLast = false;
        } else if (multiCoreInnerIdx == thirdLast) {
            notThirdLast = false;
        }

        int64_t s2LoopLimit = 0;
        runParam.s2LoopStartIdx = 0;
        bool notLastThreeLoop = notThirdLast && notSecondLast && notLast;
        bool notLastTwoLoop = notSecondLast && notLast;
        if (notLastThreeLoop) {
            this->ComputeAxisIdx(multiCoreInnerIdx, runParam);
            this->GetQueryOffset(runParam);
            // s2轴循环计数, 支持sparse和非sparse场景
            this->GetS2LoopRange(runParam);
            s2LoopLimit = CeilDiv(runParam.s2LineEndIdx - runParam.s2LineStartIdx, s2BaseSize) - 1;
        }
        FAFlagDataWhole<hasRope> flag = {0};
        if constexpr (hasRope) {
            if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
                flag.ropeKa = constInfo.n2GDR;
                flag.ropeKb = constInfo.n2DR;
            } else {
                if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BSH) {
                    flag.ropeKa = constInfo.n2GDR;
                    flag.ropeKb = constInfo.n2DR;
                } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_SBH) {
                    flag.ropeKa = constInfo.bN2GDR;
                    flag.ropeKb = constInfo.bN2DR;
                } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BNSD) {
                    flag.ropeKa = constInfo.dSizeRope;
                    flag.ropeKb = constInfo.dSizeRope;
                }
            }
            flag.dSize = constInfo.dSize;
            flag.dSizeRope = constInfo.dSizeRope;
        }
        if constexpr (implMode == ImplModeEnum::AA_INVALID_LINE_HIGH_PRECISION || IsSameType<INPUT_T, float>::value) {
            if (this->tilingData->inputParamsRegbase.implMode == static_cast<uint8_t>(ImplModeEnum::AA_INVALID_LINE_HIGH_PRECISION)) {
                this->softMaxCheckRes = true;
            }
        }
        bool isLastBmm1 = (multiCoreInnerIdx == multiCoreInnerLimit - 4);
        for (int64_t s2LoopCount = 0; s2LoopCount <= s2LoopLimit; s2LoopCount++) {
            if (taskId >= 1 && notLastTwoLoop) {
                WaitBmm1Result();
            }

            if (notLastThreeLoop) {
                this->SetRunInfo(runInfo[taskId % 4], runParam, taskId, s2LoopCount, s2LoopLimit, multiCoreInnerIdx);

                if constexpr (hasRope) {
                    this->IterateBmm1WithRope(runInfo[taskId % 4], runParam, flag, isLastBmm1 && (s2LoopCount == s2LoopLimit));
                } else {
                    this->IterateBmm1(runInfo[taskId % 4], runParam, flag, isLastBmm1 && (s2LoopCount == s2LoopLimit));
                }
            }

            if (taskId >= 1 && notLastTwoLoop) {
                this->ProcessVec1(runInfo[(taskId + 3) % 4], scmTensor[taskId & 1]);
            }

            if (taskId > 1 && notLast) {
                this->IterateBmm2(runInfo[(taskId + 2) % 4], scmTensor[!(taskId & 1)]);
            }

            if (taskId > 2) {
                WaitBmm2Result();
                this->ProcessVec2(runInfo[(taskId + 1) % 4]);
            }
            taskId++;
        }
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ProcessInfer()
{
    int32_t actualCoreNums = this->tilingData->multiCoreParamsRegbase.coreNum;
    if constexpr (isFd) {
        actualCoreNums = this->tilingData->inputParamsRegbase.bSize * constInfo.n2Size * constInfo.splitKVNum; // b * n2 * splitkv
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
            bnEndIdx = this->tilingData->inputParamsRegbase.bSize * constInfo.n2Size;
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
        runParam.boIdx = (blockIdx >> 1) / (constInfo.n2Size * constInfo.splitKVNum);
        runParam.n2oIdx = ((blockIdx >> 1) / constInfo.splitKVNum) % constInfo.n2Size;
        bnStartIdx = runParam.boIdx * constInfo.n2Size + runParam.n2oIdx;
        bnEndIdx = bnStartIdx + 1;
    }
    int64_t multiCoreInnerIdx = 0;
    for (uint32_t bnIdx = bnStartIdx; bnIdx < bnEndIdx; bnIdx++) {
        bool lastBN = (bnIdx == bnEndIdx - 1);
        if constexpr (!isFd) {
            runParam.boIdx = bnIdx / constInfo.n2Size;
            runParam.n2oIdx = bnIdx % constInfo.n2Size;
        }
        ComputeParamBatch<S1S2_TEMPLATE_ARGS, useDn>(runParam, constInfo, keyGm, qListGm, kvListGm);
        ComputeS1LoopInfo<S1S2_TEMPLATE_ARGS, useDn>(runParam, constInfo, lastBN, tilingData);
        if constexpr (isFd) {
            if (constInfo.sInnerLoopSize * ((blockIdx >> 1) % constInfo.splitKVNum) > runParam.actualSeqLengthKVPerBatch) {
                runParam.actualSInnerLoopSize = 0;
            } else {
                int64_t tailSInnerLoopSize =
                    runParam.actualSeqLengthKVPerBatch - constInfo.sInnerLoopSize * ((blockIdx >> 1) % constInfo.splitKVNum);
                runParam.actualSInnerLoopSize = tailSInnerLoopSize > constInfo.sInnerLoopSize ? constInfo.sInnerLoopSize : tailSInnerLoopSize;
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
                bool s1NeedCalc = ComputeParamS1<S1S2_TEMPLATE_ARGS, useDn>(runParam, constInfo, gS1Index, qListGm, this->pseInfo);
                bool s2NeedCalc = ComputeS2LoopInfo<S1S2_TEMPLATE_ARGS, useDn>(runParam, constInfo);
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
                    WaitBmm1Result();
                }
                if (notLastThreeLoop) {
                    this->SetRunInfo(runInfo[taskId & 3], runParam, taskId, s2LoopCount, s2LoopLimit, multiCoreInnerIdx);

                    this->IterateBmm1(runInfo[taskId & 3], runParam, flag, isLastBmm1 && (s2LoopCount == s2LoopLimit));
                }
                if (taskId >= 1 && notLastTwoLoop) {
                    this->ProcessVec1(runInfo[(taskId + 3) & 3], scmTensor[taskId & 1]);
                }

                if (taskId > 1 && notLast) {
                    this->IterateBmm2(runInfo[(taskId + 2) & 3], scmTensor[!(taskId & 1)]);
                }

                if (taskId > 2) {
                    WaitBmm2Result();
                    this->ProcessVec2(runInfo[(taskId + 1) & 3]);
                }
                taskId++;
            }
        }
        gS1StartIdx = 0;
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::Process()
{
    if constexpr (!isInfer) {
        ProcessFa();
    } else {
        ProcessInfer();
        if constexpr (isFd) {
            SyncAll();
            InitFDBuffers();
            FlashDecodeCompute();
        }
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::InitFDBuffers()
{
    pipe->Reset();
    pipe->InitBuffer(lseTmpBuff, BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(softmaxMaxInputQue, 1, BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(softmaxSumInputQue, 1, BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(FDResOutputQue, 1, BUFFER_SIZE_BYTE_32K);
    pipe->InitBuffer(accumOutInputQue, 1, BUFFER_SIZE_BYTE_32K);
    if (constInfo.isSoftmaxLseEnable) {
        pipe->InitBuffer(softmaxLseQueue, 1, (s1BaseSize >> 1U) * sizeof(float) * 8); // 8: 适配TND, 每行结果存为8个重复lse元素(32B对齐)
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::FlashDecodeCompute()
{
    int64_t bIdx = blockIdx / constInfo.n2Size;
    int64_t n2Idx = blockIdx % constInfo.n2Size;
    int64_t batchSize = tilingData->inputParamsRegbase.bSize;
    if (blockIdx >= batchSize * constInfo.n2Size) {
        return;
    }
    int64_t actualSeqLen;
    GetActualSeqLenKV(bIdx, actualSeqLen);
    if (actualSeqLen == 0) {
        return;
    }
    uint64_t attenOutOffset = (uint64_t)bIdx * constInfo.n2GDv + n2Idx * constInfo.gDv;

    CombineSplitKVRes(attenOutOffset, bIdx, n2Idx);
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::CombineSplitKVRes(uint64_t attenOutOffset,
                                                                                           uint32_t bIdx, uint32_t n2Idx)
{
    uint32_t gSplitSizeLse = BUFFER_SIZE_BYTE_32K / (FA_BYTE_BLOCK * constInfo.splitKVNum);  // 32K / (splitKVNum * 32B)
    uint32_t gSplitSizeAccumOut = BUFFER_SIZE_BYTE_32K / sizeof(float) / (uint32_t)dVTemplateType;
    // 取两者较小的，用来切g，保证ub够用
    uint32_t gSplitSize = (gSplitSizeLse < gSplitSizeAccumOut) ? gSplitSizeLse : gSplitSizeAccumOut;
    if (constInfo.gSize > gSplitMax) {
        gSplitSize = (gSplitSize > gSplitMax) ? gSplitMax : gSplitSize;
    } else {
        gSplitSize = (gSplitSize > constInfo.gSize) ? constInfo.gSize : gSplitSize;
    }
    uint32_t loopCount = CeilDivision(constInfo.gSize, gSplitSize);
    uint32_t tailSplitSize = constInfo.gSize - (loopCount - 1) * gSplitSize;
    uint64_t lseOffset = 0;

    // 尾块与非尾块都使用这些ub，减少处理次数
    LocalTensor<T> lseMaxUb = lseTmpBuff.Get<T>();  // 复用内存
    uint32_t shapeArray[] = {(uint32_t)gSplitSize, FP32_ONE_BLOCK_SIZE};
    lseMaxUb.SetShapeInfo(ShapeInfo(2, shapeArray, DataFormat::ND)); // 2 for shape

    // 非尾块处理
    for (uint32_t i = 0; i < loopCount - 1; i++) {
        uint32_t startRow = i * gSplitSize;
        CopyLseIn(bIdx, n2Idx, startRow, gSplitSize);
        LocalTensor<T> softmaxMaxLocal = softmaxMaxInputQue.DeQue<T>();
        // 内存复用，同时作为输出 scale 值
        LocalTensor<T> softmaxSumLocal = softmaxSumInputQue.DeQue<T>();

        lseOffset = (bIdx * constInfo.n2Size + n2Idx) * constInfo.gSize + i * gSplitSize;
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

        lseOffset = (bIdx * constInfo.n2Size + n2Idx) * constInfo.gSize + (loopCount - 1) * gSplitSize;
        ComputeScaleValue(softmaxMaxLocal, softmaxSumLocal, tailSplitSize, lseOffset);

        LocalTensor<T> tmp1 = lseMaxUb;
        ReduceFinalRes(bIdx, n2Idx, tmp1, softmaxSumLocal, startRow, tailSplitSize);

        softmaxMaxInputQue.FreeTensor(softmaxMaxLocal);
        softmaxSumInputQue.FreeTensor(softmaxSumLocal);
        CopyFinalResOut(attenOutOffset, tmp1, startRow, tailSplitSize);
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::CopyFinalResOut(uint64_t attenOutOffset,
                                                                                         LocalTensor<T> &accumOutLocal,
                                                                                         uint32_t startRow,
                                                                                         uint32_t dealRowCount)
{
    if constexpr (!POST_QUANT) {
        LocalTensor<OUTPUT_T> tmpBmm2ResCastTensor = FDResOutputQue.AllocTensor<OUTPUT_T>();  // 复用内存
        uint32_t dSizeAligned64 = (uint32_t)dVTemplateType;
        uint32_t shapeArray[] = {(uint32_t)dealRowCount, dSizeAligned64};
        tmpBmm2ResCastTensor.SetShapeInfo(ShapeInfo(2, shapeArray, DataFormat::ND)); // 2 for shape
        Cast(tmpBmm2ResCastTensor, accumOutLocal, AscendC::RoundMode::CAST_ROUND, dealRowCount * dSizeAligned64);

        FDResOutputQue.EnQue(tmpBmm2ResCastTensor);
        FDResOutputQue.DeQue<OUTPUT_T>();
        ReduceFDDataCopyOut(attenOutOffset, tmpBmm2ResCastTensor, startRow, dealRowCount, dSizeAligned64, constInfo.dSizeV);
        FDResOutputQue.FreeTensor(tmpBmm2ResCastTensor);
    } else {
    }
}
S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ReduceFDDataCopyOut(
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

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::CopyLseIn(uint32_t bIdx, uint32_t n2Idx,
                                                                                   uint32_t startRow,
                                                                                   uint32_t dealRowCount)
{
    LocalTensor<T> softmaxMaxLocal = softmaxMaxInputQue.AllocTensor<T>();
    LocalTensor<T> softmaxSumLocal = softmaxSumInputQue.AllocTensor<T>();

    DataCopyExtParams copyInParams;
    DataCopyPadExtParams<T> copyInPadParams;
    copyInParams.blockCount = constInfo.splitKVNum;
    copyInParams.blockLen = dealRowCount * FP32_ONE_BLOCK_SIZE * sizeof(T);
    copyInParams.srcStride = (constInfo.gSize - dealRowCount) * FP32_ONE_BLOCK_SIZE * sizeof(T);
    copyInParams.dstStride = 0;

    copyInPadParams.isPad = false;
    copyInPadParams.leftPadding = 0;
    copyInPadParams.rightPadding = 0;
    copyInPadParams.paddingValue = 0;

    uint64_t combineLseOffset = ((uint64_t)bIdx * constInfo.n2Size * constInfo.splitKVNum + n2Idx * constInfo.splitKVNum) * constInfo.gSize * FP32_ONE_BLOCK_SIZE +
        startRow * FP32_ONE_BLOCK_SIZE;

    DataCopyPad(softmaxMaxLocal, softmaxFDMaxGm[combineLseOffset], copyInParams, copyInPadParams);
    DataCopyPad(softmaxSumLocal, softmaxFDSumGm[combineLseOffset], copyInParams, copyInPadParams);
    softmaxMaxInputQue.EnQue(softmaxMaxLocal);
    softmaxSumInputQue.EnQue(softmaxSumLocal);
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ComputeScaleValue(LocalTensor<T> lseMaxUb,
                                                                                           LocalTensor<T> lseSumUb,
                                                                                           uint32_t splitSize,
                                                                                           uint64_t lseOffset)
{   
    LocalTensor<T> lseOutputUb;
    if (constInfo.isSoftmaxLseEnable) {
        lseOutputUb = softmaxLseQueue.template AllocTensor<T>();
    }
    ComputeScaleValue_VF(lseMaxUb, lseSumUb, lseOutputUb, splitSize, constInfo.actualCombineLoopSize, constInfo.isSoftmaxLseEnable);
    if (constInfo.isSoftmaxLseEnable) {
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

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ReduceFinalRes(uint32_t bIdx, uint32_t n2Idx,
                                                                                        LocalTensor<T> &dst,
                                                                                        LocalTensor<T> &lseLocal,
                                                                                        uint32_t startRow,
                                                                                        uint32_t dealRowCount)
{
    for (uint32_t j = 0; j < constInfo.actualCombineLoopSize; ++j) {
        // 第一次，mul结果直接放到dst里
        CopyAccumOutIn(bIdx, n2Idx, j, startRow, dealRowCount);
        LocalTensor<T> accumOutLocal = accumOutInputQue.DeQue<T>();
        ReduceFinalRes_const_VF<T, (uint32_t)dVTemplateType>(dst, lseLocal, accumOutLocal, dealRowCount, j);
        accumOutInputQue.FreeTensor(accumOutLocal);
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::CopyAccumOutIn(uint32_t bIdx, uint32_t n2Idx,
                                                                                        uint32_t splitKVIndex,
                                                                                        uint32_t startRow,
                                                                                        uint32_t dealRowCount)
{
    LocalTensor<T> accumOutLocal = accumOutInputQue.AllocTensor<T>();

    DataCopyExtParams copyInParams;
    DataCopyPadExtParams<T> copyInPadParams;
    copyInParams.blockCount = dealRowCount;
    copyInParams.blockLen = constInfo.dSizeV * sizeof(T);
    copyInParams.srcStride = 0;
    copyInParams.dstStride = ((int64_t)dVTemplateType - constInfo.dSizeV) / 8; // 8 for align factor

    copyInPadParams.isPad = true;
    copyInPadParams.leftPadding = 0;
    copyInPadParams.rightPadding = ((int64_t)dVTemplateType - constInfo.dSizeV) % 8; // 8 for align factor
    copyInPadParams.paddingValue = 0;

    uint64_t combineAccumOutOffset =
        ((uint64_t)bIdx * constInfo.n2Size * constInfo.splitKVNum + n2Idx * constInfo.splitKVNum + splitKVIndex) * constInfo.gSize * constInfo.dSizeV +
        startRow * constInfo.dSizeV;
    DataCopyPad(accumOutLocal, this->accumOutGm[combineAccumOutOffset], copyInParams, copyInPadParams);
    accumOutInputQue.EnQue(accumOutLocal);
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::GetSeqQlenKvlenByBoidx(int64_t boIdx,
    int64_t &actualSeqQlen, int64_t &actualSeqKvlen)
{
    if (unlikely(boIdx == 0)) {
        actualSeqQlen = qListGm.GetValue(0);
        actualSeqKvlen = kvListGm.GetValue(0);
        return;
    }
    actualSeqQlen = qListGm.GetValue(boIdx) - qListGm.GetValue(boIdx - 1);
    actualSeqKvlen = kvListGm.GetValue(boIdx) - kvListGm.GetValue(boIdx - 1);
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::GetActualSeqLenKV(int64_t boIdx, int64_t &actualSeqLen)
{
    int64_t actualSeqKVMin = 1;
    int64_t s2InCurrentBatch;
    if (constInfo.isKvContinuous == 0) {
        ListTensorDesc keyListTensorDesc((__gm__ void*)keyGm.GetPhyAddr());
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
    if (constInfo.isActualLenDimsKVNull) {
        actualSeqLen = (constInfo.isKvContinuous == 1) ? constInfo.s2Size : s2InCurrentBatch;
    } else {
        actualSeqLen = (constInfo.actualSeqLenKVSize == actualSeqKVMin) ?
            kvListGm.GetValue(0) : kvListGm.GetValue(boIdx);
    }
    if (constInfo.isKVHasLeftPadding) {
        int64_t kvLeftPaddingSize = constInfo.s2Size - actualSeqLen - constInfo.kvRightPaddingSize;
        if (kvLeftPaddingSize < 0) {
            actualSeqLen = 0;
        }
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::CalS1OuterSize(const int64_t &multiCoreInnerOffset, RunParamStr<isInfer> &runParam)
{
    int64_t actualS1Outersize = 0;
    runParam.boIdx = 0;
    this->s1OuterSizeAcc = 0;
    this->b1SSOffset = 0;
    this->b1SSOffsetAlign16 = 0;
    this->s1SizeAcc = 0;
    this->s2SizeAcc = 0;

    int64_t actualS1Len;
    int64_t actualS2Len;
    for (int64_t i = 0; i < this->tilingData->inputParamsRegbase.bSize; ++i) {
        GetSeqQlenKvlenByBoidx(i, actualS1Len, actualS2Len);
        actualS1Outersize += (CeilDiv(actualS1Len, this->s1BaseSize) * constInfo.n2G);
        if (multiCoreInnerOffset >= actualS1Outersize) {
            this->s1OuterSizeAcc = actualS1Outersize;
            this->s1SizeAcc += actualS1Len;
            this->s2SizeAcc += actualS2Len;
            this->b1SSOffset += actualS1Len * actualS2Len;
            this->b1SSOffsetAlign16 += actualS1Len * Align(actualS2Len);
            runParam.boIdx++;
            continue;
        }
        if (actualS2Len == 0 && actualS1Len != 0) {
            int64_t accumSize = (i == 0) ? 0 : ((__gm__ int64_t *)actualSeqQlenAddr)[i - 1];
            AscendC::InitOutput<OUTPUT_T>(this->attentionOutGm[accumSize * constInfo.n2GDv],
                                          actualS1Len * constInfo.n2GDv, static_cast<OUTPUT_T>(0.0));
            if constexpr (!isInfer) {
                AscendC::InitOutput<float>(this->softmaxMaxGm[accumSize * constInfo.n2G * 8],
                                        actualS1Len * constInfo.n2G * 8, static_cast<float>(0.0));
                AscendC::InitOutput<float>(this->softmaxSumGm[accumSize * constInfo.n2G * 8],
                                        actualS1Len * constInfo.n2G * 8, static_cast<float>(0.0));
            }
        }
        break;
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ComputeAxisIdx(
    int64_t multiCoreInnerIdx, RunParamStr<isInfer> &runParam)
{
    // 计算轴的idx
    if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        GetSeqQlenKvlenByBoidx(runParam.boIdx, constInfo.s1Size, constInfo.s2Size);
        int64_t actualS1Outersize = this->s1OuterSizeAcc + (CeilDiv(constInfo.s1Size, this->s1BaseSize) * constInfo.n2G);

        while (multiCoreInnerIdx >= actualS1Outersize) {
            this->s1OuterSizeAcc = actualS1Outersize;
            this->s1SizeAcc += constInfo.s1Size;
            this->s2SizeAcc += constInfo.s2Size;
            this->b1SSOffset += constInfo.s1Size * constInfo.s2Size;
            this->b1SSOffsetAlign16 += constInfo.s1Size * Align(constInfo.s2Size);
            runParam.boIdx++;
            if (runParam.boIdx >= this->tilingData->inputParamsRegbase.bSize) {
                break;
            }
            GetSeqQlenKvlenByBoidx(runParam.boIdx, constInfo.s1Size, constInfo.s2Size);
            actualS1Outersize = this->s1OuterSizeAcc + (CeilDiv(constInfo.s1Size, this->s1BaseSize) * constInfo.n2G);
        }

        int64_t tmpS1Outersize = CeilDiv(constInfo.s1Size, this->s1BaseSize);
        actualS1Outersize = multiCoreInnerIdx - this->s1OuterSizeAcc;
        runParam.n2oIdx = actualS1Outersize / tmpS1Outersize / this->tilingData->inputParamsRegbase.gSize;
        runParam.goIdx = actualS1Outersize / tmpS1Outersize % this->tilingData->inputParamsRegbase.gSize;
        runParam.s1oIdx = actualS1Outersize % tmpS1Outersize;
    } else {
        runParam.boIdx = multiCoreInnerIdx / constInfo.n2GS1o;
        runParam.n2oIdx = multiCoreInnerIdx % constInfo.n2GS1o / constInfo.gS1o;
        runParam.goIdx = multiCoreInnerIdx % constInfo.gS1o / constInfo.s1OuterSize;
        runParam.s1oIdx = multiCoreInnerIdx % constInfo.s1OuterSize;
    }
    runParam.s1RealSize = Min(s1BaseSize, constInfo.s1Size - runParam.s1oIdx * s1BaseSize);
    if constexpr (useDn) {
        runParam.s1RealSizeAlign32 = (runParam.s1RealSize + 31) >> 5 << 5;
        runParam.halfS1RealSize = runParam.s1RealSize <= 16 ? runParam.s1RealSize : runParam.s1RealSizeAlign32 / 2;
    } else {
        runParam.halfS1RealSize = (runParam.s1RealSize + 1) >> 1;
    }
    runParam.firstHalfS1RealSize = runParam.halfS1RealSize;
    if (constInfo.subBlockIdx == 1) {
        runParam.halfS1RealSize = runParam.s1RealSize - runParam.halfS1RealSize;
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ComputeAxisIdxByBnAndGs1(
    int64_t bnIndex, int64_t gS1Index, int64_t &multiCoreInnerIdx, RunParamStr<isInfer> &runParam)
{
    // 计算轴的idx
    runParam.goIdx = gS1Index / constInfo.s1OuterSize;
    runParam.s1oIdx = gS1Index % constInfo.s1OuterSize;
    multiCoreInnerIdx++;
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::WaitBmm1Result()
{
    this->bmm1.WaitIterateAll();
    this->bmm1.End();
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::SetRunInfo(
    RunInfo<isInfer> &runInfo, RunParamStr<isInfer> &runParam, int64_t taskId, int64_t s2LoopCount, int64_t s2LoopLimit, int64_t multiCoreInnerIdx)
{
    runInfo.s2StartIdx = runParam.s2LineStartIdx;
    runInfo.s2LoopStartIdx = runParam.s2LoopStartIdx;
    runInfo.s2EndIdx = runParam.s2LineEndIdx;
    runInfo.s2LoopCount = s2LoopCount;
    if (runInfo.multiCoreInnerIdx != multiCoreInnerIdx) {
        runInfo.s1oIdx = runParam.s1oIdx;
        runInfo.boIdx = runParam.boIdx;
        runInfo.n2oIdx = runParam.n2oIdx;
        runInfo.goIdx = runParam.goIdx;
        runInfo.multiCoreInnerIdx = multiCoreInnerIdx;
        runInfo.multiCoreIdxMod2 = multiCoreInnerIdx & 1;
        runInfo.multiCoreIdxMod3 = multiCoreInnerIdx % 3;
    }
    if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        runInfo.boIdx = runParam.boIdx;
        runInfo.s1SizeAcc = s1SizeAcc;
        runInfo.s2SizeAcc = s2SizeAcc;
    } else {
        runInfo.s2SizeAcc = runInfo.boIdx * constInfo.s2Size;
    }
    runInfo.taskId = taskId;
    runInfo.taskIdMod2 = taskId & 1;
    runInfo.taskIdMod3 = taskId % 3;
    runInfo.s2LoopLimit = s2LoopLimit;

    if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        runInfo.b1SSOffset = this->b1SSOffset;
        runInfo.b1SSOffsetAlign = this->b1SSOffsetAlign16;
    } else {
        runInfo.b1SSOffset = runInfo.boIdx * constInfo.s1S2;
        runInfo.b1SSOffsetAlign = runInfo.boIdx * constInfo.s1Size * Align(constInfo.s2Size);
    }

    if constexpr (isFd) {
        runInfo.flashDecodeS2Idx = (this->blockIdx >> 1) % constInfo.splitKVNum;
    }
    runInfo.s1SizeThisBatch = constInfo.s1Size;
    runInfo.s2SizeThisBatch = constInfo.s2Size;

    if constexpr (isFp8) {
        runInfo.deScaleQOffset = runInfo.boIdx * constInfo.n2G * constInfo.s1BlockCnt +
                                 runInfo.n2oIdx * constInfo.gSize * constInfo.s1BlockCnt +
                                 runInfo.goIdx * constInfo.s1BlockCnt + runInfo.s1oIdx;
        runInfo.deScaleKvOffset = runInfo.boIdx * constInfo.n2Size * constInfo.s2BlockCnt +
                                  runInfo.n2oIdx * constInfo.s2BlockCnt +
                                  runInfo.s2StartIdx + runInfo.s2LoopCount;
        float deSCaleQValue = this->deScaleQGm.GetValue(runInfo.deScaleQOffset);
        float deSCaleKValue = this->deScaleKGm.GetValue(runInfo.deScaleKvOffset);
        float descaleQK = deSCaleQValue * deSCaleKValue;
        runInfo.descaleQK = descaleQK;
    }

    this->ComputeBmm1Tail(runInfo, runParam);
    if constexpr (isInfer) {
        InitTaskParamByRun<S1S2_TEMPLATE_ARGS, useDn>(runInfo, runParam);
        ComputeOffset<S1S2_TEMPLATE_ARGS, useDn>(runInfo, runParam, constInfo, s2LoopCount);
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ComputeBmm1Tail(
    RunInfo<isInfer> &runInfo, RunParamStr<isInfer> &runParam)
{
    // ------------------------S1 Base Related---------------------------
    runInfo.s1RealSize = runParam.s1RealSize;
    runInfo.s1RealSizeAlign32 = runParam.s1RealSizeAlign32;
    runInfo.halfS1RealSize = runParam.halfS1RealSize;
    runInfo.firstHalfS1RealSize = runParam.firstHalfS1RealSize;

    runInfo.vec2S1BaseSize = runInfo.halfS1RealSize;  // D>128 这里需要适配
    runInfo.vecCoreOffset = constInfo.subBlockIdx * runInfo.firstHalfS1RealSize;

    // ------------------------S2 Base Related----------------------------
    runInfo.s2RealSize = s2BaseSize;
    runInfo.s2AlignedSize = runInfo.s2RealSize;
    if constexpr (isInfer) {
        if ((runInfo.s2LoopCount + 1) * runInfo.s2RealSize > runInfo.s2EndIdx) {
            runInfo.s2RealSize = runInfo.s2EndIdx - runInfo.s2LoopCount * runInfo.s2RealSize;
            runInfo.s2AlignedSize = Align(runInfo.s2RealSize);
        }
    } else {
        if (runInfo.s2StartIdx + (runInfo.s2LoopCount + 1) * runInfo.s2RealSize > runInfo.s2EndIdx) {
            runInfo.s2RealSize = runInfo.s2EndIdx - runInfo.s2LoopCount * runInfo.s2RealSize - runInfo.s2StartIdx;
            runInfo.s2AlignedSize = Align(runInfo.s2RealSize);
        }
    }
}

S1S2_TEMPLATE
__aicore__ inline int64_t FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ComputeNextOffset(
    RunInfo<isInfer> &runInfo, int64_t nextOffset)
{
    if (runInfo.s2LoopCount == runInfo.s2LoopLimit) {
        int64_t multiCoreInnerIdxNext = runInfo.multiCoreInnerIdx + 1;
        int64_t boIdxNext = runInfo.boIdx;
        int64_t n2oIdxNext = runInfo.n2oIdx;
        if constexpr (isInfer) {
            uint32_t endloop = (runInfo.actualSeqLengthPerBatch + constInfo.s1BaseSize - 1) / constInfo.s1BaseSize - 1;
            n2oIdxNext = ((runInfo.s1oIdx) == endloop) ? runInfo.n2oIdx + 1 : runInfo.n2oIdx;
            if (n2oIdxNext == constInfo.n2G) {
                boIdxNext++;
                n2oIdxNext = 0;
            }
            n2oIdxNext /= constInfo.headNumRatio;
        } else {
            boIdxNext = multiCoreInnerIdxNext / constInfo.n2GS1o;
            n2oIdxNext = multiCoreInnerIdxNext % constInfo.n2GS1o / constInfo.gS1o;
        }

        if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BSH) {
            // BSH/BSND
            if constexpr (isInfer) {
                nextOffset = boIdxNext * constInfo.n2S2D + n2oIdxNext * constInfo.dSize +
                    runInfo.s2StartIdx * (constInfo.n2D / constInfo.headNumRatio);
            } else {
                nextOffset = boIdxNext * constInfo.n2S2D + n2oIdxNext * constInfo.dSize +
                    runInfo.s2StartIdx * constInfo.n2D;
            }
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_SBH) {
            // SBH/SBND
            nextOffset = boIdxNext * constInfo.n2D + n2oIdxNext * constInfo.dSize +
                runInfo.s2StartIdx * constInfo.bN2D;
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BNSD) {
            // BNSD
            nextOffset = boIdxNext * constInfo.n2S2D + n2oIdxNext * constInfo.s2D +
                runInfo.s2StartIdx * constInfo.dSize;
        } else if (layout == LayOutTypeEnum::LAYOUT_TND) {
            // BNSD
            if constexpr (isInfer) {
                if (boIdxNext == 0) {
                    nextKeyOffset = n2oIdxNext * constInfo.dSize +
                        runInfo.s2StartIdx * constInfo.n2D;
                } else {
                    nextKeyOffset = kvListGm.GetValue(boIdxNext - 1) * constInfo.n2D / constInfo.headNumRatio +
                        n2oIdxNext * constInfo.dSize +
                        runInfo.s2StartIdx * constInfo.n2D / constInfo.headNumRatio;
                }
            }
        }
    } else {
        if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BSH) {
            // BSH/BSND
            nextOffset += constInfo.s2BaseN2D;
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_SBH) {
            // SBH/SBND
            nextOffset += constInfo.s2BaseBN2D;
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BNSD) {
            // BNSD
            nextOffset += constInfo.s2BaseD;
        } else if (layout == LayOutTypeEnum::LAYOUT_TND) {
            nextOffset += constInfo.s2BaseN2D;
        }
    }
    return nextOffset;
}

S1S2_TEMPLATE
__aicore__ inline int64_t FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ComputeNextRopeOffset(
    RunInfo<isInfer> &runInfo, int64_t nextRopeOffset)
{
    if (runInfo.s2LoopCount == runInfo.s2LoopLimit) {
        int64_t multiCoreInnerIdxNext = runInfo.multiCoreInnerIdx + 1;
        int64_t boIdxNext = multiCoreInnerIdxNext / constInfo.n2GS1o;
        int64_t n2oIdxNext = multiCoreInnerIdxNext % constInfo.n2GS1o / constInfo.gS1o;
        if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BSH) {
            // BSH/BSND
            nextRopeOffset = boIdxNext * constInfo.n2S2DR + n2oIdxNext * constInfo.dSizeRope +
                runInfo.s2StartIdx * constInfo.n2DR;
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_SBH) {
            // SBH/SBND
            nextRopeOffset = boIdxNext * constInfo.n2DR + n2oIdxNext * constInfo.dSizeRope +
                runInfo.s2StartIdx * constInfo.bN2DR;
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BNSD) {
            // BNSD
            nextRopeOffset = boIdxNext * constInfo.n2S2DR + n2oIdxNext * constInfo.s2DR +
                runInfo.s2StartIdx * constInfo.dSizeRope;
        }
    } else {
        if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BSH) {
            // BSH/BSND
            nextRopeOffset += constInfo.s2BaseN2DR;
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_SBH) {
            // SBH/SBND
            nextRopeOffset += constInfo.s2BaseBN2DR;
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BNSD) {
            // BNSD
            nextRopeOffset += constInfo.s2BaseDR;
        }
    }
    return nextRopeOffset;
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::SetTndPrefetchRightArgs(
    RunInfo<isInfer> &runInfo, FAFlagData &flag, bool isLast) {
    if (runInfo.s2LoopCount == runInfo.s2LoopLimit) {
        int64_t multiCoreInnerIdxNext = runInfo.multiCoreInnerIdx + 1;
        int64_t actualS1Len;
        int64_t actualS2Len;
        int64_t nexts2SizeAcc = runInfo.s2SizeAcc;
        GetSeqQlenKvlenByBoidx(runInfo.boIdx, actualS1Len, actualS2Len);
        int64_t actualS1Outersize = this->s1OuterSizeAcc + (CeilDiv(actualS1Len, this->s1BaseSize) * constInfo.n2G);
        int64_t s1OuterSizeAccNext = this->s1OuterSizeAcc;
        if (multiCoreInnerIdxNext >= actualS1Outersize) {
            s1OuterSizeAccNext = actualS1Outersize;
            nexts2SizeAcc += actualS2Len;
            int64_t actualS1LenNext;
            int64_t actualS2LenNext;
            for (int64_t i = 1; i < this->tilingData->inputParamsRegbase.bSize - runInfo.boIdx; i++) {
                GetSeqQlenKvlenByBoidx(runInfo.boIdx + i, actualS1LenNext, actualS2LenNext);
                if (actualS1LenNext != 0 && actualS2LenNext != 0) {
                    actualS1Len = actualS1LenNext;
                    actualS2Len = actualS2LenNext;
                    break;
                } else {
                    nexts2SizeAcc += actualS2LenNext;
                }
            }
        }

        int64_t s2StartIdxNext = 0;
        int64_t s2EndIdxNext = actualS2Len;
        int64_t tmpS1Outersize = CeilDiv(actualS1Len, this->s1BaseSize);
        int64_t actualS1NextOutersize = multiCoreInnerIdxNext - s1OuterSizeAccNext;
        int64_t n2oIdxNext = actualS1NextOutersize / tmpS1Outersize / this->tilingData->inputParamsRegbase.gSize;
        if constexpr (hasAtten) {
            int64_t s1oIdxNext = actualS1NextOutersize % tmpS1Outersize;
            if (this->tilingData->inputParamsRegbase.sparseType == static_cast<uint8_t>(SparseModeEnum::PREFIX)) {
                if (unlikely(runInfo.boIdx >= this->tilingData->inputParamsRegbase.bSize - 1)) {
                    s2EndIdxNext = 0;
                } else {
                    if (multiCoreInnerIdxNext >= actualS1Outersize) {
                        s2EndIdxNext = Max((s1oIdxNext + 1) * this->s1BaseSize - actualS1Len + actualS2Len,
                                           ((__gm__ int64_t *)this->prefixNAddr)[runInfo.boIdx + 1]);
                    } else {
                        s2EndIdxNext = Max((s1oIdxNext + 1) * this->s1BaseSize - actualS1Len + actualS2Len,
                                           ((__gm__ int64_t *)this->prefixNAddr)[runInfo.boIdx]);
                    }
                    s2EndIdxNext = Min(s2EndIdxNext, actualS2Len);
                }
            }
        }
        if constexpr (hasDrop) {  // 外部传入的dropmask未进行bit转bool, 需要进行对齐
            s2StartIdxNext = s2StartIdxNext >> 4 << 4;
            s2EndIdxNext = Min(CeilDiv(s2EndIdxNext, 16) << 4, actualS2Len);
        }
        int64_t s2Interval = s2EndIdxNext - s2StartIdxNext;
        if (s2Interval >= s2BaseSize) {
            flag.nextMOrN = s2BaseSize;
        } else {
            flag.nextMOrN = s2Interval % s2BaseSize;
            if (flag.nextMOrN == 0) {
                flag.nextMOrN = s2BaseSize;
            }
        }

        nextKeyOffset = nexts2SizeAcc * constInfo.n2D + n2oIdxNext * constInfo.dSize +
            runInfo.s2StartIdx * constInfo.n2D;
        if constexpr (hasRope) {
            nextKeyRopeOffset = nexts2SizeAcc * constInfo.n2DR + n2oIdxNext * constInfo.dSizeRope +
                runInfo.s2StartIdx * constInfo.n2DR;
        }
    } else {
        if (runInfo.s2LoopCount < runInfo.s2LoopLimit - 1) {
            flag.nextMOrN = s2BaseSize;
        } else {
            flag.nextMOrN = (runInfo.s2EndIdx - runInfo.s2StartIdx) % s2BaseSize;
            if (flag.nextMOrN == 0) {
                flag.nextMOrN = s2BaseSize;
            }
        }
        nextKeyOffset += constInfo.s2BaseN2D;
        if constexpr (hasRope) {
            nextKeyRopeOffset += constInfo.s2BaseN2DR;
        }
    }
}

S1S2_TEMPLATE
__aicore__ inline uint64_t FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ComputeNextBatchMorN(
    RunInfo<isInfer> &runInfo) {
    int64_t s2NextStartIdx = 0;
    int64_t s2NextEndIdx = 0;
    if (this->tilingData->inputParamsRegbase.sparseType == static_cast<uint8_t>(SparseModeEnum::CAUSAL)) {
        s2NextStartIdx = 0;
        s2NextEndIdx = Min(s1BaseSize, s2BaseSize);
    } else if (this->tilingData->inputParamsRegbase.sparseType == static_cast<uint8_t>(SparseModeEnum::BAND)) {
        s2NextStartIdx = Max(0 - this->tilingData->inputParamsRegbase.s1SparseValidSize, 0);
        s2NextEndIdx = Min(s1BaseSize + this->tilingData->inputParamsRegbase.s2SparseValidSize,
                            s2BaseSize);
    } else if (this->tilingData->inputParamsRegbase.sparseType == static_cast<uint8_t>(SparseModeEnum::PREFIX)) {
        s2NextStartIdx = 0;
        if (unlikely(runInfo.boIdx >= this->tilingData->inputParamsRegbase.bSize - 1)) {
            s2NextEndIdx = 0;
        } else {
            s2NextEndIdx = Max(s1BaseSize - constInfo.s1Size + constInfo.s2Size,
                               ((__gm__ int64_t *)this->prefixNAddr)[runInfo.boIdx + 1]);
            s2NextEndIdx = CeilDiv(s2NextEndIdx, s2BaseSize) * s2BaseSize;
            s2NextEndIdx = Min(s2NextEndIdx, s2BaseSize);
        }
    } else {
        s2NextStartIdx = 0;
        s2NextEndIdx = s2BaseSize;
    }
    return s2NextEndIdx - s2NextStartIdx;
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::SetS1Base64PrefetchRightArgs(
    RunInfo<isInfer> &runInfo, FAFlagData &flag) {
    if (runInfo.s2LoopLimit > 0 && (runInfo.s2LoopCount != runInfo.s2LoopLimit - 1)) {
        if constexpr (hasAtten) {
            if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopLimit && runInfo.s1oIdx == constInfo.s1OuterSize - 1)) {
                flag.nextMOrN = ComputeNextBatchMorN(runInfo);
            } else {
                flag.nextMOrN = s2BaseSize;
            }
        } else {
            flag.nextMOrN = s2BaseSize;
        }
    } else if (runInfo.s2LoopLimit == 0) {
        flag.nextMOrN = Min(s2BaseSize, constInfo.s2Size);
    } else {
        flag.nextMOrN = (runInfo.s2EndIdx - runInfo.s2StartIdx) % s2BaseSize;
    }
    if (flag.nextMOrN == 0) {
        flag.nextMOrN = s2BaseSize;
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::SetPrefetchRightArgs(
    RunInfo<isInfer> &runInfo, FAFlagData &flag, bool isLast) {
    if constexpr (!isInfer && layout == LayOutTypeEnum::LAYOUT_TND) {
        SetTndPrefetchRightArgs(runInfo, flag, isLast);
    } else {
        if constexpr (s1BaseSize == 128) {
            if (runInfo.s2LoopLimit > 0 && (runInfo.s2LoopCount != runInfo.s2LoopLimit - 1)) {
                // 这种情况一定不是尾块
                flag.nextMOrN = s2BaseSize;
            } else {
                flag.nextMOrN = (runInfo.s2EndIdx - runInfo.s2StartIdx) % s2BaseSize;
                if (flag.nextMOrN == 0) {
                    flag.nextMOrN = s2BaseSize;
                }
            }
        } else {
            SetS1Base64PrefetchRightArgs(runInfo, flag);
        }

        nextKeyOffset = ComputeNextOffset(runInfo, nextKeyOffset);
        if constexpr (hasRope) {
            nextKeyRopeOffset = ComputeNextRopeOffset(runInfo, nextKeyRopeOffset);
        }
    }
    // 预取
    flag.copyCurrent = (runInfo.taskId == 0);
    flag.copyNext = !isLast;
    flag.offsetSign = nextKeyOffset > keyOffset[runInfo.taskIdMod3] ? 1 : 0;
    flag.curNextAddrOffset = flag.offsetSign ? (uint64_t)(nextKeyOffset - keyOffset[runInfo.taskIdMod3]) :
                    (uint64_t)(keyOffset[runInfo.taskIdMod3] - nextKeyOffset);
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::IterateBmm1(
    RunInfo<isInfer> &runInfo, RunParamStr<isInfer> &runParam, FAFlagDataWhole<hasRope> &flag, bool isLast)
{
    if constexpr (useDn) {
        // 硬件限制，splitN场景需要32对齐
        this->bmm1.SetTail(runInfo.s2RealSize, runInfo.s1RealSizeAlign32, constInfo.dSize);
        flag.baseFlag.mOrNAdditionalSize = runInfo.s1RealSizeAlign32 - runInfo.s1RealSize;
    } else {
        // splitM场景mm内部2对齐
        this->bmm1.SetTail(runInfo.s1RealSize, runInfo.s2RealSize, constInfo.dSize);
    }

    this->Bmm1SetTensorA(runInfo, runParam);
    this->Bmm1SetTensorB(runInfo, runParam);
    if constexpr (!s2NonSplit) {
        if (enableKVPrefetch) {
            SetPrefetchRightArgs(runInfo, flag.baseFlag, isLast);
        } else {
            flag.baseFlag.copyCurrent = 1;
            flag.baseFlag.copyNext = 0;
        }
    }

    if constexpr (useDn) {
        flag.baseFlag.leftBufIdx = runInfo.taskIdMod2; // 0/1
        flag.baseFlag.rightBufIdx = 4 + runInfo.multiCoreIdxMod2; // 4/5
        this->bmm1.SetSelfDefineData(flag);
        flag.baseFlag.reuseRight = 1;
    } else {
        flag.baseFlag.leftBufIdx = runInfo.multiCoreIdxMod2;
        if constexpr (s2NonSplit) {
            flag.baseFlag.copyCurrent = 1;
            flag.baseFlag.copyNext = 0;
            // S2比较小的时候右矩阵可以驻留在L1
            if (lastN2Idx != runInfo.n2oIdx || lastBIdx != runInfo.boIdx) {
                lastN2Idx = runInfo.n2oIdx;
                lastBIdx = runInfo.boIdx;
            } else {
                flag.baseFlag.reuseRight = 1;
            }
            flag.baseFlag.rightBufIdx = 2 + ((lastBIdx * constInfo.n2Size + lastN2Idx) & 1);
            this->bmm1.SetSelfDefineData(flag);
        } else {
            flag.baseFlag.rightBufIdx = 2 + runInfo.taskIdMod2; // 0/1
            this->bmm1.SetSelfDefineData(flag);
            flag.baseFlag.reuseLeft = 1;
        }
    }

    keyFlag[runInfo.taskIdMod3] = flag.baseFlag;
    LocalTensor<T> stage1PongTensor = this->bmm1ResBuf[runInfo.taskIdMod2].template Get<T>();
    this->bmm1.template IterateAll<false>(stage1PongTensor, 0, true, true);
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::IterateBmm1WithRope(
    RunInfo<isInfer> &runInfo, RunParamStr<isInfer> &runParam, FAFlagDataWhole<hasRope> &mlaFlag, bool isLast)
{
    runInfo.qOffset = runParam.tensorQOffset;
    runInfo.attentionOutOffset = runParam.attentionOutOffset;
    keyOffset[runInfo.taskIdMod3] = GetKeyOffset(runInfo);
    int64_t queryRopeOffset = GetQueryRopeOffset(runInfo);
    keyRopeOffset[runInfo.taskIdMod3] = GetKeyRopeOffset(runInfo);
    mlaFlag.qRopeAddr = (uint64_t)this->queryRopeGm[queryRopeOffset].GetPhyAddr();
    mlaFlag.kRopeAddr = (uint64_t)this->keyRopeGm[keyRopeOffset[runInfo.taskIdMod3]].GetPhyAddr();

    if (enableKVPrefetch) {
        SetPrefetchRightArgs(runInfo, mlaFlag.baseFlag, isLast);
        mlaFlag.ropeOffset = mlaFlag.baseFlag.offsetSign ?
            (uint64_t)(nextKeyRopeOffset - keyRopeOffset[runInfo.taskIdMod3]) :
            (uint64_t)(keyRopeOffset[runInfo.taskIdMod3] - nextKeyRopeOffset);
    } else {
        mlaFlag.baseFlag.copyCurrent = 1;
        mlaFlag.baseFlag.copyNext = 0;
    }

    mlaFlag.baseFlag.leftBufIdx = runInfo.multiCoreIdxMod2;
    mlaFlag.baseFlag.rightBufIdx = 2 + runInfo.taskIdMod2; // 0/1
    this->bmm1.SetSelfDefineData(mlaFlag);
    mlaFlag.baseFlag.reuseLeft = 1;
    keyFlag[runInfo.taskIdMod3] = mlaFlag.baseFlag;

    this->bmm1.SetOrgShape(constInfo.s1Size, constInfo.s2Size, constInfo.mm1Ka,
        constInfo.mm1Kb, s2BaseSize);
    this->bmm1.SetTail(runInfo.s1RealSize, runInfo.s2RealSize,
        (constInfo.dSize + constInfo.dSizeRope));
    this->bmm1.SetTensorA(this->queryGm[runInfo.qOffset]);
    this->bmm1.SetTensorB(this->keyGm[keyOffset[runInfo.taskIdMod3]], true);
    LocalTensor<T> stage1PongTensor = this->bmm1ResBuf[runInfo.taskIdMod2].template Get<T>();
    this->bmm1.template IterateAll<false>(stage1PongTensor, 0, true, true);
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::GetQueryOffset(
    RunParamStr<isInfer> &runParam)
{
    // 计算gm上的offset
    int64_t bOffset = 0;
    // s1需要考虑inner轴的影响
    int64_t s1Offset = 0;

    int64_t n2Offset = 0;
    int64_t gOffset = 0;
    int64_t bOffsetOut = 0;
    int64_t s1OffsetOut = 0;
    int64_t n2OffsetOut = 0;
    int64_t gOffsetOut = 0;
    int64_t subBlockS1Offset = 0;
    if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        // (BS)ND
        bOffset = this->s1SizeAcc * constInfo.n2GD;
        s1Offset = runParam.s1oIdx * constInfo.s1BaseN2GD;
        n2Offset = runParam.n2oIdx * constInfo.gD;
        gOffset = runParam.goIdx * constInfo.dSize;
        bOffsetOut = this->s1SizeAcc * constInfo.n2GDv;
        s1OffsetOut = runParam.s1oIdx * constInfo.s1BaseN2GDv;
        n2OffsetOut = runParam.n2oIdx * constInfo.gDv;
        gOffsetOut = runParam.goIdx * constInfo.dSizeV;
        subBlockS1Offset = constInfo.subBlockIdx * runParam.firstHalfS1RealSize * constInfo.n2GDv;
    } else {
        if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BSH) {
            // BSH/BSNGD
            bOffset = runParam.boIdx * constInfo.n2GS1D;
            s1Offset = runParam.s1oIdx * constInfo.s1BaseN2GD;
            n2Offset = runParam.n2oIdx * constInfo.gD;
            gOffset = runParam.goIdx * constInfo.dSize;
            bOffsetOut = runParam.boIdx * constInfo.n2GS1Dv;
            s1OffsetOut = runParam.s1oIdx * constInfo.s1BaseN2GDv;
            n2OffsetOut = runParam.n2oIdx * constInfo.gDv;
            gOffsetOut = runParam.goIdx * constInfo.dSizeV;
            subBlockS1Offset = constInfo.subBlockIdx * runParam.firstHalfS1RealSize * constInfo.n2GDv;
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_SBH) {
            // SBH/SBNGD
            s1Offset = runParam.s1oIdx * constInfo.s1BaseBN2GD;
            bOffset = runParam.boIdx * constInfo.n2GD;
            n2Offset = runParam.n2oIdx * constInfo.gD;
            gOffset = runParam.goIdx * constInfo.dSize;
            s1OffsetOut = runParam.s1oIdx * constInfo.s1BaseBN2GDv;
            bOffsetOut = runParam.boIdx * constInfo.n2GDv;
            n2OffsetOut = runParam.n2oIdx * constInfo.gDv;
            gOffsetOut = runParam.goIdx * constInfo.dSizeV;
            subBlockS1Offset = constInfo.subBlockIdx * runParam.firstHalfS1RealSize * constInfo.bN2GDv;
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BNSD) {
            // bnsd
            bOffset = runParam.boIdx * constInfo.n2GS1D;
            n2Offset = runParam.n2oIdx * constInfo.gS1D;
            gOffset = runParam.goIdx * constInfo.s1D;
            s1Offset = runParam.s1oIdx * constInfo.s1BaseD;
            bOffsetOut = runParam.boIdx * constInfo.n2GS1Dv;
            n2OffsetOut = runParam.n2oIdx * constInfo.gS1Dv;
            gOffsetOut = runParam.goIdx * constInfo.s1Dv;
            s1OffsetOut = runParam.s1oIdx * constInfo.s1BaseDv;
            subBlockS1Offset = constInfo.subBlockIdx * runParam.firstHalfS1RealSize * constInfo.dSizeV;
        }
    }
    runParam.attentionOutOffset = bOffsetOut + n2OffsetOut + gOffsetOut + s1OffsetOut + subBlockS1Offset;
    runParam.tensorQOffset = bOffset + n2Offset + gOffset + s1Offset;
}

S1S2_TEMPLATE
__aicore__ inline int64_t FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::GetQueryRopeOffset(
    RunInfo<isInfer> &runInfo)
{
    // 计算gm上的offset
    int64_t bOffsetRope = 0;
    // s1需要考虑inner轴的影响
    int64_t s1OffsetRope = 0;
    int64_t n2OffsetRope = 0;
    int64_t gOffsetRope = 0;

    if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        // (BS)ND
        bOffsetRope = runInfo.s1SizeAcc * constInfo.n2GDR;
        s1OffsetRope = runInfo.s1oIdx * constInfo.s1BaseN2GDR;
        n2OffsetRope = runInfo.n2oIdx * constInfo.gDR;
        gOffsetRope = runInfo.goIdx * constInfo.dSizeRope;
    } else {
        if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BSH) {
            // BSH/BSNGD
            bOffsetRope = runInfo.boIdx * constInfo.n2GS1DR;
            s1OffsetRope = runInfo.s1oIdx * constInfo.s1BaseN2GDR;
            n2OffsetRope = runInfo.n2oIdx * constInfo.gDR;
            gOffsetRope = runInfo.goIdx * constInfo.dSizeRope;
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_SBH) {
            // SBH/SBNGD
            s1OffsetRope = runInfo.s1oIdx * constInfo.s1BaseBN2GDR;
            bOffsetRope = runInfo.boIdx * constInfo.n2GDR;
            n2OffsetRope = runInfo.n2oIdx * constInfo.gDR;
            gOffsetRope = runInfo.goIdx * constInfo.dSizeRope;
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BNSD) {
            // bnsd
            bOffsetRope = runInfo.boIdx * constInfo.n2GS1DR;
            n2OffsetRope = runInfo.n2oIdx * constInfo.gS1DR;
            gOffsetRope = runInfo.goIdx * constInfo.s1DR;
            s1OffsetRope = runInfo.s1oIdx * constInfo.s1BaseDR;
        }
    }
    return bOffsetRope + n2OffsetRope + gOffsetRope + s1OffsetRope;
}

S1S2_TEMPLATE
__aicore__ inline int64_t FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::GetKeyOffset(
    RunInfo<isInfer> &runInfo)
{
    if constexpr (!s2NonSplit) {
        if (enableKVPrefetch && runInfo.taskId != 0) {
            return nextKeyOffset;
        }
    }
    if constexpr (isInfer) {
        nextKeyOffset = runInfo.tensorBOffset;
    } else {
        // 计算gm上的offset
        int64_t bOffset = 0;
        int64_t n2Offset = 0;
        int64_t s2Offset = 0;

        if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
            // (BS)ND
            bOffset = runInfo.s2SizeAcc * constInfo.n2D;
            s2Offset = runInfo.s2StartIdx * constInfo.n2D + runInfo.s2LoopCount * constInfo.s2BaseN2D;
            n2Offset = runInfo.n2oIdx * constInfo.dSize;
        } else {
            if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BSH) {
                // BSH/BSND
                bOffset = runInfo.boIdx * constInfo.n2S2D;
                s2Offset = runInfo.s2StartIdx * constInfo.n2D + runInfo.s2LoopCount * constInfo.s2BaseN2D;
                n2Offset = runInfo.n2oIdx * constInfo.dSize;
            } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_SBH) {
                // SBH/SBND
                s2Offset = runInfo.s2StartIdx * constInfo.bN2D + runInfo.s2LoopCount * constInfo.s2BaseBN2D;
                bOffset = runInfo.boIdx * constInfo.n2D;
                n2Offset = runInfo.n2oIdx * constInfo.dSize;
            } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BNSD) {
                // BNSD
                bOffset = runInfo.boIdx * constInfo.n2S2D;
                n2Offset = runInfo.n2oIdx * constInfo.s2D;
                s2Offset = runInfo.s2StartIdx * constInfo.dSize + runInfo.s2LoopCount * constInfo.s2BaseD;
            }
        }
        nextKeyOffset = bOffset + n2Offset + s2Offset;
    }
    return nextKeyOffset;
}

S1S2_TEMPLATE
__aicore__ inline int64_t FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::GetKeyRopeOffset(
    RunInfo<isInfer> &runInfo)
{
    if (enableKVPrefetch && runInfo.taskId != 0) {
        return nextKeyRopeOffset;
    }
    // 计算gm上的offset
    int64_t bOffsetRope = 0;
    int64_t n2OffsetRope = 0;
    int64_t s2OffsetRope = 0;

    if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        // (BS)ND
        bOffsetRope = runInfo.s2SizeAcc * constInfo.n2DR;
        s2OffsetRope = runInfo.s2StartIdx * constInfo.n2DR + runInfo.s2LoopCount * constInfo.s2BaseN2DR;
        n2OffsetRope = runInfo.n2oIdx * constInfo.dSizeRope;
    } else {
        if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BSH) {
            // BSH/BSND
            bOffsetRope = runInfo.boIdx * constInfo.n2S2DR;
            s2OffsetRope = runInfo.s2StartIdx * constInfo.n2DR + runInfo.s2LoopCount * constInfo.s2BaseN2DR;
            n2OffsetRope = runInfo.n2oIdx * constInfo.dSizeRope;
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_SBH) {
            // SBH/SBND
            s2OffsetRope = runInfo.s2StartIdx * constInfo.bN2DR + runInfo.s2LoopCount * constInfo.s2BaseBN2DR;
            bOffsetRope = runInfo.boIdx * constInfo.n2DR;
            n2OffsetRope = runInfo.n2oIdx * constInfo.dSizeRope;
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BNSD) {
            // BNSD
            bOffsetRope = runInfo.boIdx * constInfo.n2S2DR;
            n2OffsetRope = runInfo.n2oIdx * constInfo.s2DR;
            s2OffsetRope = runInfo.s2StartIdx * constInfo.dSizeRope +
                runInfo.s2LoopCount * constInfo.s2BaseDR;
        }
    }
    nextKeyRopeOffset = bOffsetRope + n2OffsetRope + s2OffsetRope;
    return nextKeyRopeOffset;
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::Bmm1SetTensorA(
    RunInfo<isInfer> &runInfo, RunParamStr<isInfer> &runParam)
{
    if constexpr (useDn) {
        // dn场景下左矩阵是Key
        keyOffset[runInfo.taskIdMod3] = GetKeyOffset(runInfo);
        if constexpr (isInfer) {
            GlobalTensor<INPUT_T> tempKeyGm = this->keyGm;
            IterateAllPreProcess<S1S2_TEMPLATE_ARGS, useDn>(runInfo, constInfo, this->keyGm, tempKeyGm);
            this->bmm1.SetTensorA(tempKeyGm[keyOffset[runInfo.taskIdMod3]]);
        } else {
            this->bmm1.SetTensorA(this->keyGm[keyOffset[runInfo.taskIdMod3]]);
        }
    } else {
        runInfo.qOffset = runParam.tensorQOffset;
        runInfo.attentionOutOffset = runParam.attentionOutOffset;
        this->bmm1.SetTensorA(this->queryGm[runInfo.qOffset]);
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::Bmm1SetTensorB(
    RunInfo<isInfer> &runInfo, RunParamStr<isInfer> &runParam)
{
    if constexpr (useDn) {
        runInfo.qOffset = runParam.tensorQOffset;
        runInfo.attentionOutOffset = runParam.attentionOutOffset;
        this->bmm1.SetTensorB(this->queryGm[runInfo.qOffset], true);
    } else {
        keyOffset[runInfo.taskIdMod3] = GetKeyOffset(runInfo);
        if constexpr (isInfer) {
            GlobalTensor<INPUT_T> tempKeyGm = this->keyGm;
            IterateAllPreProcess<S1S2_TEMPLATE_ARGS, useDn>(runInfo, constInfo, this->keyGm, tempKeyGm);
            this->bmm1.SetTensorB(tempKeyGm[keyOffset[runInfo.taskIdMod3]], true);
        } else {
            this->bmm1.SetTensorB(this->keyGm[keyOffset[runInfo.taskIdMod3]], true);
        }
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ProcessVec1(
    RunInfo<isInfer> &runInfo, LocalTensor<INPUT_T> &scmTensor)
{
    if (runInfo.s2SizeThisBatch == 0) {
        return;
    }
    if constexpr (useDn) {
        ProcessVec1Dn(runInfo, scmTensor);
    } else {
        ProcessVec1Nd(runInfo, scmTensor);
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ProcessVec1Dn(
    RunInfo<isInfer> &runInfo, LocalTensor<INPUT_T> &scmTensor)
{
    LocalTensor<T> stage1PongTensor = this->bmm1ResBuf[runInfo.taskIdMod2].template Get<T>();

    LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod3].template Get<float>()[0];
    LocalTensor<float> maxUb = this->softmaxMaxBuf[runInfo.multiCoreIdxMod3].template Get<float>()[0];

    auto expUb = this->softmaxExpBuf[runInfo.taskIdMod3].template Get<T>()[0];
    int64_t stage1Offset = 0;
    if constexpr (s2BaseSize == 128) {
        stage1Offset = runInfo.taskIdMod2;
    }
    auto stage1CastTensor = this->stage1OutQue[stage1Offset].template AllocTensor<INPUT_T>();
    if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopStartIdx)) {
        fa::ProcessVec1VfDn<T, INPUT_T, false, s2BaseSize>(
            stage1CastTensor, sumUb, maxUb, stage1PongTensor, expUb,
            runInfo.s1RealSizeAlign32 / 2, runInfo.s2AlignedSize, runInfo.s2RealSize,
            static_cast<T>(constInfo.scaleValue),
            negativeFloatScalar, this->dropMaskInfo.keepProb);
    } else {
        fa::ProcessVec1VfDn<T, INPUT_T, true, s2BaseSize>(
            stage1CastTensor, sumUb, maxUb, stage1PongTensor, expUb,
            runInfo.s1RealSizeAlign32 / 2, runInfo.s2AlignedSize, runInfo.s2RealSize,
            static_cast<T>(constInfo.scaleValue),
            negativeFloatScalar, this->dropMaskInfo.keepProb);
    }

    this->stage1OutQue[stage1Offset].template EnQue(stage1CastTensor);
    this->stage1OutQue[stage1Offset].template DeQue<INPUT_T>();
    //-------------------------Data copy to l1-------------------------
    scmTensor = scm[runInfo.taskIdMod2].template AllocTensor<INPUT_T>();

    if (runInfo.s2RealSize > vec1S2CopyLenDn) {
        DataCopy(scmTensor[constInfo.subBlockIdx * vec1HalfS1BaseSize * runInfo.s2AlignedSize], stage1CastTensor,
            {vec1S2CopyCountDn, vec1S2CopyLenDn, 1, static_cast<uint16_t>(runInfo.s2AlignedSize - vec1S2CopyLenDn)});
        DataCopy(scmTensor[constInfo.subBlockIdx * vec1HalfS1BaseSize * runInfo.s2AlignedSize + vec1S2strideDn],
            stage1CastTensor[vec1ResOffsetDn],
            {vec1S2CopyCountDn, static_cast<uint16_t>(runInfo.s2AlignedSize - vec1S2CopyLenDn),
            static_cast<uint16_t>(s2BaseSize - runInfo.s2AlignedSize + 1), vec1S2CopyLenDn});
    } else {
        DataCopy(scmTensor[constInfo.subBlockIdx * vec1HalfS1BaseSize * runInfo.s2AlignedSize], stage1CastTensor,
            {vec1S2CopyCountDn, static_cast<uint16_t>(runInfo.s2AlignedSize),
            static_cast<uint16_t>(vec1S2CopyLenDn - runInfo.s2AlignedSize + 1), 0});
    }
    scm[runInfo.taskIdMod2].EnQue(scmTensor);
    scm[runInfo.taskIdMod2].template DeQue<INPUT_T>();
    //-----------------------------------------------------------------
    this->stage1OutQue[stage1Offset].template FreeTensor(stage1CastTensor);
    if (runInfo.s2LoopCount == runInfo.s2LoopLimit) {
        SoftmaxDataCopyOut(runInfo);
        if constexpr (isFd) {
            ComputeLogSumExpAndCopyToGm(sumUb, maxUb, runInfo);
            return;
        }
        SoftmaxLseCopyOut(sumUb, maxUb, runInfo);
    }
    return;
}

S1S2_TEMPLATE
__aicore__ inline bool FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::SoftmaxInvalidLineCheck(
    LocalTensor<T> &maxUb, uint32_t negativeIntScalar, SoftMaxShapeInfo &softmaxShapeInfo)
{
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
    bool isUpdateNeedCheck = false;
    SetMaskCount();
    SetVectorMask<float, MaskMode::COUNTER>(0, softmaxShapeInfo.srcK);
    for (uint32_t i = 0; i < softmaxShapeInfo.srcM; i++) {
        T maxValue = maxUb.GetValue(i);
        uint32_t checkValue = *reinterpret_cast<uint32_t*>(&maxValue);
        if (checkValue == negativeIntScalar) {
            isUpdateNeedCheck = true;
            break;
        }
    }
    SetMaskNorm();
    ResetMask();
    return isUpdateNeedCheck;
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::InvalidLineProcess(
    RunInfo<isInfer> &runInfo, LocalTensor<T> &sumUb, LocalTensor<T> &maxUb)
{
    if (this->softMaxCheckRes) {
        SoftMaxShapeInfo softmaxShapeInfo{
            static_cast<uint32_t>(runInfo.halfS1RealSize), static_cast<uint32_t>(1),
            static_cast<uint32_t>(runInfo.halfS1RealSize), static_cast<uint32_t>(1)};
        bool res = SoftmaxInvalidLineCheck(maxUb, NEGATIVE_MIN_VAULE_FP32, softmaxShapeInfo);
        if (!res) {
            this->softMaxCheckRes = false;
        } else {
            if (runInfo.s2LoopCount == runInfo.s2LoopLimit) {
                SoftmaxSumUpdate<T>(sumUb, maxUb, runInfo.halfS1RealSize, this->negativeFloatScalar,
                    this->positiveFloatScalar);
            }
        }
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ProcessVec1Nd(
    RunInfo<isInfer> &runInfo, LocalTensor<INPUT_T> &scmTensor)
{
    PseCopyIn<T, OUTPUT_T, hasPseOuter>(this->pseInQue, this->pseGm, runInfo, constInfo, pseInfo);
    LocalTensor<OUTPUT_T> pseUb;
    if constexpr (hasPseOuter == true) {
        pseUb = this->pseInQue.template DeQue<OUTPUT_T>();
    } else {
        pseUb = dummyPseTensor;
    }
    float slopes = 0.0f;
    float posShift = 0.0f;
    if constexpr (pseMode == PseTypeEnum::PSE_INNER_MUL_ADD_TYPE ||
                  pseMode == PseTypeEnum::PSE_INNER_MUL_ADD_SQRT_TYPE) {
        if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
            if (this->tilingData->inputParamsRegbase.sparseType == static_cast<uint8_t>(SparseModeEnum::BAND_LEFT_UP_CAUSAL) &&
                runInfo.boIdx != 0) {
                this->pseInfo.qStartIdx = 0;
                this->pseInfo.kvStartIdx = 0;
            }
        }
        ComputeInnerPseOffset<T, INPUT_T, hasPse>(slopes, posShift, runInfo, constInfo, pseInfo, this->pseSlope);
    }
    AttenMaskCopyIn<hasAtten>(this->attenMaskInQue[runInfo.taskIdMod2], this->attenMaskInQue[1 - runInfo.taskIdMod2],
                              this->attenMaskGmInt, runInfo, constInfo, attenMaskInfo);
    LocalTensor<uint8_t> attenMaskUb;
    if constexpr (hasAtten == true) {
        attenMaskUb = this->attenMaskInQue[runInfo.taskIdMod2].template DeQue<uint8_t>();
    } else {
        attenMaskUb = dummyAttenMaskTensor;
    }
    if constexpr (hasDrop) {
        if (dropMaskInfo.dropMaskOuter == 1) {
            if constexpr (!IsSameType<INPUT_T, float>::value || !containAllOptionalInput) {
                CopyInDropOuter<hasDrop>(dropMaskBuf, dropMaskInQue, this->dropMaskGm, runInfo,
                                         constInfo, dropMaskInfo);
            } else {
                CopyInDropOuter<hasDrop>(dropMaskBuf, this->attenMaskInQue[1 - runInfo.taskIdMod2],
                                         this->dropMaskGm, runInfo, constInfo, dropMaskInfo);
            }
        } else {
            GenDropMask<hasDrop>(dropMaskBuf, dropMaskIndexBuf, runInfo, constInfo, dropMaskInfo);
        }
    }

    LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod3].template Get<float>();
    LocalTensor<float> maxUb = this->softmaxMaxBuf[runInfo.multiCoreIdxMod3].template Get<float>();
    LocalTensor<float> expUb = this->softmaxExpBuf[runInfo.taskIdMod3].template Get<T>();
    LocalTensor<uint8_t> apiTmpBuffer;
    if constexpr (IsSameType<INPUT_T, float>::value) {
        apiTmpBuffer = this->sumBrdcst.template AllocTensor<uint8_t>();
    } else {
        apiTmpBuffer = this->commonTBuf.template Get<uint8_t>();
    }
    LocalTensor<uint8_t> dropMaskUb = dummyDropMaskTensor;
    if constexpr (hasDrop == true) {
        dropMaskUb = this->dropMaskBuf.template Get<uint8_t>();
    }
    LocalTensor<T> stage1PongTensor = this->bmm1ResBuf[runInfo.taskIdMod2].template Get<T>();
    int64_t stage1Offset = 0;
    if constexpr (!IsSameType<INPUT_T, float>::value) {
        stage1Offset = runInfo.taskIdMod2;
    }
    auto stage1CastTensor = this->stage1OutQue[stage1Offset].template AllocTensor<INPUT_T>();
    if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopStartIdx)) {
        if (runInfo.s2RealSize <= 64) {
            ProcessVec1Vf<T, INPUT_T, OUTPUT_T, false, s1BaseSize, s2BaseSize, GT_0_AND_LTE_64, hasAtten, pseMode, hasDrop>(
                stage1CastTensor, this->vselrIndexesBuf, sumUb, maxUb, stage1PongTensor, expUb, sumUb, maxUb,
                attenMaskUb, pseUb, dropMaskUb, apiTmpBuffer, runInfo.halfS1RealSize, runInfo.s2RealSize,
                pseInfo.pseStride, slopes, posShift, static_cast<T>(constInfo.scaleValue * runInfo.descaleQK), negativeFloatScalar,
                this->dropMaskInfo.keepProb);
        } else if (runInfo.s2RealSize == 128) {
            ProcessVec1Vf<T, INPUT_T, OUTPUT_T, false, s1BaseSize, s2BaseSize, EQ_128, hasAtten, pseMode, hasDrop>(
                stage1CastTensor, this->vselrIndexesBuf, sumUb, maxUb, stage1PongTensor, expUb, sumUb, maxUb,
                attenMaskUb, pseUb, dropMaskUb, apiTmpBuffer, runInfo.halfS1RealSize, runInfo.s2RealSize,
                pseInfo.pseStride, slopes, posShift, static_cast<T>(constInfo.scaleValue * runInfo.descaleQK), negativeFloatScalar,
                this->dropMaskInfo.keepProb);
        } else if (runInfo.s2RealSize > 128 && runInfo.s2RealSize <= 256) {
            ProcessVec1Vf<T, INPUT_T, OUTPUT_T, false, s1BaseSize, s2BaseSize, GT_128_AND_LTE_256, hasAtten, pseMode, hasDrop>(
                stage1CastTensor, this->vselrIndexesBuf, sumUb, maxUb, stage1PongTensor, expUb, sumUb, maxUb,
                attenMaskUb, pseUb, dropMaskUb, apiTmpBuffer, runInfo.halfS1RealSize, runInfo.s2RealSize,
                pseInfo.pseStride, slopes, posShift, static_cast<T>(constInfo.scaleValue), negativeFloatScalar,
                this->dropMaskInfo.keepProb);
        } else {
            ProcessVec1Vf<T, INPUT_T, OUTPUT_T, false, s1BaseSize, s2BaseSize, GT_64_AND_LTE_128, hasAtten, pseMode, hasDrop>(
                stage1CastTensor, this->vselrIndexesBuf, sumUb, maxUb, stage1PongTensor, expUb, sumUb, maxUb,
                attenMaskUb, pseUb, dropMaskUb, apiTmpBuffer, runInfo.halfS1RealSize, runInfo.s2RealSize,
                pseInfo.pseStride, slopes, posShift, static_cast<T>(constInfo.scaleValue * runInfo.descaleQK), negativeFloatScalar,
                this->dropMaskInfo.keepProb);
        }
    } else {
        if (runInfo.s2RealSize <= 64) {
            ProcessVec1Vf<T, INPUT_T, OUTPUT_T, true, s1BaseSize, s2BaseSize, GT_0_AND_LTE_64, hasAtten, pseMode, hasDrop>(
                stage1CastTensor, this->vselrIndexesBuf, sumUb, maxUb, stage1PongTensor, expUb, sumUb, maxUb,
                attenMaskUb, pseUb, dropMaskUb, apiTmpBuffer, runInfo.halfS1RealSize, runInfo.s2RealSize,
                pseInfo.pseStride, slopes, posShift, static_cast<T>(constInfo.scaleValue * runInfo.descaleQK), negativeFloatScalar,
                this->dropMaskInfo.keepProb);
        } else if (runInfo.s2RealSize == 128) {
            ProcessVec1Vf<T, INPUT_T, OUTPUT_T, true, s1BaseSize, s2BaseSize, EQ_128, hasAtten, pseMode, hasDrop>(
                stage1CastTensor, this->vselrIndexesBuf, sumUb, maxUb, stage1PongTensor, expUb, sumUb, maxUb,
                attenMaskUb, pseUb, dropMaskUb, apiTmpBuffer, runInfo.halfS1RealSize, runInfo.s2RealSize,
                pseInfo.pseStride, slopes, posShift, static_cast<T>(constInfo.scaleValue * runInfo.descaleQK), negativeFloatScalar,
                this->dropMaskInfo.keepProb);
        } else if (runInfo.s2RealSize > 128 && runInfo.s2RealSize <= 256) {
            ProcessVec1Vf<T, INPUT_T, OUTPUT_T, true, s1BaseSize, s2BaseSize, GT_128_AND_LTE_256, hasAtten, pseMode, hasDrop>(
                stage1CastTensor, this->vselrIndexesBuf, sumUb, maxUb, stage1PongTensor, expUb, sumUb, maxUb,
                attenMaskUb, pseUb, dropMaskUb, apiTmpBuffer, runInfo.halfS1RealSize, runInfo.s2RealSize,
                pseInfo.pseStride, slopes, posShift, static_cast<T>(constInfo.scaleValue), negativeFloatScalar,
                this->dropMaskInfo.keepProb);
        } else {
            ProcessVec1Vf<T, INPUT_T, OUTPUT_T, true, s1BaseSize, s2BaseSize, GT_64_AND_LTE_128, hasAtten, pseMode, hasDrop>(
                stage1CastTensor, this->vselrIndexesBuf, sumUb, maxUb, stage1PongTensor, expUb, sumUb, maxUb,
                attenMaskUb, pseUb, dropMaskUb, apiTmpBuffer, runInfo.halfS1RealSize, runInfo.s2RealSize,
                pseInfo.pseStride, slopes, posShift, static_cast<T>(constInfo.scaleValue * runInfo.descaleQK), negativeFloatScalar,
                this->dropMaskInfo.keepProb);
        }
    }

    if constexpr (hasAtten) {
        this->attenMaskInQue[runInfo.taskIdMod2].template FreeTensor(attenMaskUb);
    }
    if constexpr (hasPseOuter) {
        this->pseInQue.template FreeTensor(pseUb);
    }

    // ===================DataCopy to L1 ====================
    this->stage1OutQue[stage1Offset].template EnQue(stage1CastTensor);
    this->stage1OutQue[stage1Offset].template DeQue<INPUT_T>();
    scmTensor = scm[runInfo.taskIdMod2].template AllocTensor<INPUT_T>();
    if (likely(runInfo.halfS1RealSize != 0)) {
        if constexpr (IsSameType<INPUT_T, float>::value) {
            DataCopy(scmTensor[constInfo.subBlockIdx * vec1ScmBlockFp32], stage1CastTensor,
                    {16, (uint16_t)runInfo.halfS1RealSize, (uint16_t)(vec1Srcstride - runInfo.halfS1RealSize),
                    (uint16_t)(s1BaseSize - runInfo.halfS1RealSize)});
        } else if constexpr (isFp8) {
            DataCopy(scmTensor[constInfo.subBlockIdx * vec1ScmBlockFp8], stage1CastTensor,
                    {s2BaseSize / 32, (uint16_t)runInfo.halfS1RealSize, (uint16_t)(vec1Srcstride - runInfo.halfS1RealSize),
                    (uint16_t)(s1BaseSize - runInfo.halfS1RealSize)});
        } else {
            DataCopy(scmTensor[constInfo.subBlockIdx * vec1ScmBlock], stage1CastTensor,
                    {s2BaseSize / 16, (uint16_t)runInfo.halfS1RealSize,
                    (uint16_t)(vec1Srcstride - runInfo.halfS1RealSize),
                    (uint16_t)(s1BaseSize - runInfo.halfS1RealSize)});
        }
    }
    scm[runInfo.taskIdMod2].EnQue(scmTensor);
    scm[runInfo.taskIdMod2].template DeQue<INPUT_T>();
    this->stage1OutQue[stage1Offset].template FreeTensor(stage1CastTensor);
    // ======================================================
    if (runInfo.s2LoopCount != runInfo.s2LoopStartIdx) {
        UpdateExpSumAndExpMax<T>(sumUb, maxUb, expUb, sumUb, maxUb, apiTmpBuffer, runInfo.halfS1RealSize);
    }
    if constexpr (IsSameType<INPUT_T, float>::value) {
        this->sumBrdcst.template FreeTensor(apiTmpBuffer);
    }
    if constexpr (implMode == ImplModeEnum::AA_INVALID_LINE_HIGH_PRECISION || IsSameType<INPUT_T, float>::value) {
        if (this->tilingData->inputParamsRegbase.implMode == static_cast<uint8_t>(ImplModeEnum::AA_INVALID_LINE_HIGH_PRECISION)) {
            this->InvalidLineProcess(runInfo, sumUb, maxUb);
        }
    }
    if (runInfo.s2LoopCount == runInfo.s2LoopLimit) {
        SoftmaxDataCopyOut(runInfo);
        if constexpr (isFd) {
            ComputeLogSumExpAndCopyToGm(sumUb, maxUb, runInfo);
            return;
        }
        SoftmaxLseCopyOut(sumUb, maxUb, runInfo);
    }
    return;
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::WaitBmm2Result()
{
    this->bmm2.WaitIterateAll();
    this->bmm2.End();
}

S1S2_TEMPLATE
__aicore__ inline int64_t FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::GetValueOffset(
    RunInfo<isInfer> &runInfo)
{
    if constexpr (isInfer) {
        return runInfo.valueOffset;
    }
    // 计算gm上的offset
    int64_t bOffset = 0;
    int64_t n2Offset = 0;
    int64_t s2Offset = 0;

    if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        // (BS)ND
        bOffset = runInfo.s2SizeAcc * constInfo.n2Dv;
        s2Offset = runInfo.s2StartIdx * constInfo.n2Dv + runInfo.s2LoopCount * constInfo.s2BaseN2Dv;
        n2Offset = runInfo.n2oIdx * constInfo.dSizeV;
    } else {
        if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BSH) {
            // BSH/BSND
            bOffset = runInfo.boIdx * constInfo.n2S2Dv;
            s2Offset = runInfo.s2StartIdx * constInfo.n2Dv + runInfo.s2LoopCount * constInfo.s2BaseN2Dv;
            n2Offset = runInfo.n2oIdx * constInfo.dSizeV;
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_SBH) {
            // SBH/SBND
            s2Offset = runInfo.s2StartIdx * constInfo.bN2Dv + runInfo.s2LoopCount * constInfo.s2BaseBN2Dv;
            bOffset = runInfo.boIdx * constInfo.n2Dv;
            n2Offset = runInfo.n2oIdx * constInfo.dSizeV;
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BNSD) {
            // BNSD
            bOffset = runInfo.boIdx * constInfo.n2S2Dv;
            n2Offset = runInfo.n2oIdx * constInfo.s2Dv;
            s2Offset = runInfo.s2StartIdx * constInfo.dSizeV + runInfo.s2LoopCount * constInfo.s2BaseDv;
        }
    }
    return bOffset + n2Offset + s2Offset;
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::IterateBmm2(
    RunInfo<isInfer> &runInfo, LocalTensor<INPUT_T> &scmTensor)
{
    int64_t currentValueOffset = keyOffset[runInfo.taskIdMod3];
    if (constInfo.dSize != constInfo.dSizeV) {
        currentValueOffset = GetValueOffset(runInfo);
    }
    if constexpr (useDn) {
        this->bmm2.SetTensorA(scmTensor, true);
    } else {
        this->bmm2.SetTensorA(scmTensor);
    }
    scm[runInfo.taskIdMod2].FreeTensor(scmTensor);
    if constexpr (isInfer) {
        GlobalTensor<INPUT_T> tempValueGm = this->valueGm;
        IterateAllPreProcess<S1S2_TEMPLATE_ARGS, useDn>(runInfo, constInfo, this->valueGm, tempValueGm);
        this->bmm2.SetTensorB(tempValueGm[currentValueOffset]);
    } else {
        this->bmm2.SetTensorB(this->valueGm[currentValueOffset]);
    }
    this->bmm2.SetTail(-1, constInfo.dSizeV, runInfo.s2RealSize);

    FAFlagData flag = keyFlag[runInfo.taskIdMod3];
    // value预取的地址和当前循环的keyOffset相同，当前Bmm2的循环落后Bmm1循环一次，所以index是1 - runInfo.taskIdMod2
    if (constInfo.dSize != constInfo.dSizeV) {
        flag.copyCurrent = 1;
        flag.copyNext = 0;
    } else {
        flag.offsetSign = keyOffset[(runInfo.taskId + 1) % 3] > currentValueOffset ? 1 : 0;
        flag.curNextAddrOffset = flag.offsetSign ?
                                 (uint64_t)(keyOffset[(runInfo.taskId + 1) % 3] - currentValueOffset) :
                                 (uint64_t)(currentValueOffset - keyOffset[(runInfo.taskId + 1) % 3]);
    }
    /* value的BufIdx永远是Key的+2, key的index在dn场景下是左矩阵的index */
    if constexpr (useDn) {
        flag.rightBufIdx = flag.leftBufIdx + 2;
    } else {
        flag.rightBufIdx = flag.rightBufIdx + 2;
    }

    this->bmm2.SetSelfDefineData(flag);
    if constexpr (isFp8) {
        float deSCaleVValue = this->deScaleVGm.GetValue(runInfo.deScaleKvOffset);
        runInfo.deSCaleVValue = deSCaleVValue;
    }
    if constexpr (bmm2Write2Ub) {
        LocalTensor<T> bmm2Res = this->bmm2ResBuf[runInfo.taskIdMod2].template Get<T>(); // i.a 32k
        this->bmm2.template IterateAll<false>(bmm2Res, 0, true, true);
    } else {
        if constexpr (splitD) {
            this->bmm2.template IterateAll<false>(bmm2ResGm[runInfo.taskIdMod3], 0, false, true);
        } else {
            this->bmm2.template IterateAll<false>(bmm2ResGm[runInfo.taskIdMod3], 0, true, true);
        }
    }
}

S1S2_TEMPLATE
__aicore__ inline int64_t FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ComputeOffsetForSoftmax(
    RunInfo<isInfer> &runInfo, const int64_t vec2S1Idx)
{
    return vec2S1Idx * runInfo.vec2S1BaseSize;
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ProcessVec2S2Split(RunInfo<isInfer> &runInfo) {
    runInfo.vec2S1RealSize = runInfo.vec2S1BaseSize;
    if (unlikely(runInfo.vec2S1RealSize == 0)) {
        return;
    }
    LocalTensor<T> bmm2Ub = this->bmm2ResBuf[runInfo.taskIdMod2].template Get<T>();
    LocalTensor<T> vec2ResUb = this->stage2OutQue[0].template AllocTensor<T>();
    int64_t vec2CalcSize = runInfo.vec2S1RealSize * dTemplateAlign64;

    if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopStartIdx)) {
        DataCopy(vec2ResUb, bmm2Ub, vec2CalcSize);
    } else {
        LocalTensor<T> expUb = softmaxExpBuf[runInfo.taskIdMod3].template Get<T>();
        float deSCalePreVValue = 1.0f;
        if constexpr (isFp8) {
            deSCalePreVValue = this->deScaleVGm.GetValue(runInfo.deScaleKvOffset - 1);
        }
        if (runInfo.s2LoopCount < runInfo.s2LoopLimit) {
            if (runInfo.s2LoopCount == runInfo.s2LoopStartIdx + 1) {
                FlashUpdateNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64, true>(
                    vec2ResUb, bmm2Ub, vec2ResUb, expUb, runInfo.vec2S1RealSize, dTemplateAlign64,
                    runInfo.deSCaleVValue, deSCalePreVValue);
            } else {
                FlashUpdateNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64, false>(
                    vec2ResUb, bmm2Ub, vec2ResUb, expUb, runInfo.vec2S1RealSize, dTemplateAlign64,
                    runInfo.deSCaleVValue, deSCalePreVValue);                
            }
        } else {
            if (runInfo.s2LoopCount == runInfo.s2LoopStartIdx + 1) {
            LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod3].template Get<float>();
                FlashUpdateLastNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64, true>(
                    vec2ResUb, bmm2Ub, vec2ResUb, expUb, sumUb, runInfo.vec2S1RealSize, dTemplateAlign64,
                    runInfo.deSCaleVValue, deSCalePreVValue);            
            } else {
                LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod3].template Get<float>();
                FlashUpdateLastNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64, false>(
                    vec2ResUb, bmm2Ub, vec2ResUb, expUb, sumUb, runInfo.vec2S1RealSize, dTemplateAlign64,
                    runInfo.deSCaleVValue, deSCalePreVValue);
            }
        }
    }

    if (runInfo.s2LoopCount == runInfo.s2LoopLimit) {
        if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopStartIdx)) {
            LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod3].template Get<float>();
            LastDivNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64>(
                vec2ResUb, vec2ResUb, sumUb, runInfo.vec2S1RealSize, (uint16_t)dTemplateAlign64, runInfo.deSCaleVValue);
        }
        if constexpr (isFd) {
            Bmm2FDOut(runInfo, vec2ResUb, vec2CalcSize);
        } else {
            Bmm2DataCopyOut(runInfo, vec2ResUb, 0, vec2CalcSize);
        }
    }
    this->stage2OutQue[0].template FreeTensor(vec2ResUb);
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ProcessVec2S2NonSplit(RunInfo<isInfer> &runInfo) {
    runInfo.vec2S1RealSize = runInfo.vec2S1BaseSize;
    if (unlikely(runInfo.vec2S1RealSize == 0)) {
        return;
    }
    LocalTensor<T> bmm2Res = this->bmm2ResBuf[runInfo.taskIdMod2].template Get<T>();
    LocalTensor<INPUT_T> vec2ResUb = this->stage2OutQue[runInfo.taskIdMod2].template AllocTensor<INPUT_T>();

    LocalTensor<float> sumUb = this->softmaxSumBuf[runInfo.multiCoreIdxMod3].template Get<float>();
    DivCast<T, INPUT_T, dTemplateAlign64>(vec2ResUb, bmm2Res, sumUb, runInfo.vec2S1RealSize);
    Bmm2DataCopyOut(runInfo, vec2ResUb, 0);
    this->stage2OutQue[runInfo.taskIdMod2].template FreeTensor(vec2ResUb);
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ProcessVec2DSplit(RunInfo<isInfer> &runInfo) {
    // bmm2 result is on GM and global update data on UB
    runInfo.vec2S1BaseSize = 8192 / this->dBasicBlock;
    int64_t vec2LoopLimit = CeilDiv(runInfo.halfS1RealSize, runInfo.vec2S1BaseSize);
    LocalTensor<T> vec2ResUb = this->stage2OutQue[0].template AllocTensor<T>();
    LocalTensor<T> bmm2Ub = this->bmm2ResBuf[0].template Get<T>();

    event_t mte2ToV = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE2_V));
    event_t vToMte2 = static_cast<event_t>(pipe->FetchEventID(HardEvent::V_MTE2));
    event_t mte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    for (int64_t vec2S1Idx = 0; vec2S1Idx < vec2LoopLimit; vec2S1Idx++) {
        runInfo.vec2S1RealSize = runInfo.vec2S1BaseSize;
        if (vec2S1Idx == vec2LoopLimit - 1) {
            runInfo.vec2S1RealSize = runInfo.halfS1RealSize - vec2S1Idx * runInfo.vec2S1BaseSize;
        }

        int64_t vec2CalcSize = runInfo.vec2S1RealSize * this->dBasicBlock;
        // Gm地址偏移是按照实际DSize实现的，虽然我们设置了KC=192
        int64_t mm2ResInnerOffset = vec2S1Idx * runInfo.vec2S1BaseSize * dTemplateAlign64;
        SetFlag<HardEvent::V_MTE2>(vToMte2);
        WaitFlag<HardEvent::V_MTE2>(vToMte2);
        if (constInfo.dSizeV == dTemplateAlign64) {
            DataCopy(bmm2Ub, bmm2ResGm[runInfo.taskIdMod3][bmm2SubBlockOffset + mm2ResInnerOffset], vec2CalcSize);
        } else {
            DataCopyParams dataCopyParams;
            DataCopyPadParams dataCopyPadParams;
            dataCopyParams.blockCount = runInfo.vec2S1RealSize;
            dataCopyParams.dstStride = (this->dBasicBlock - constInfo.dSizeV) * sizeof(T) / blockBytes;
            dataCopyParams.srcStride = (dTemplateAlign64 - constInfo.dSizeV) * sizeof(T);
            dataCopyParams.blockLen = constInfo.dSizeV * sizeof(T);
            DataCopyPad(bmm2Ub, bmm2ResGm[runInfo.taskIdMod3][bmm2SubBlockOffset + mm2ResInnerOffset],
                        dataCopyParams, dataCopyPadParams);
        }

        // 经过了跳读，UB上每行是按照dTemplateAlign64对齐的
        int64_t vec2ResInnerOffset = vec2S1Idx * runInfo.vec2S1BaseSize * this->dBasicBlock;
        if (vec2LoopLimit > 1) {
            SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
            WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
            DataCopy(vec2ResUb, this->vec2ResGm[runInfo.multiCoreIdxMod3][vec2SubBlockOffset + vec2ResInnerOffset], vec2CalcSize);
        }
        SetFlag<HardEvent::MTE2_V>(mte2ToV);
        WaitFlag<HardEvent::MTE2_V>(mte2ToV);
        if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopStartIdx)) {
            DataCopy(vec2ResUb, bmm2Ub, vec2CalcSize);
        } else {
            int64_t vec2ExpBufOffset = ComputeOffsetForSoftmax(runInfo, vec2S1Idx);
            float deSCalePreVValue = 1.0f;
            if constexpr (isFp8) {
                deSCalePreVValue = this->deScaleVGm.GetValue(runInfo.deScaleKvOffset - 1);
            }
            LocalTensor<T> expUb = softmaxExpBuf[runInfo.taskIdMod3].template Get<T>()[vec2ExpBufOffset];
            if (runInfo.s2LoopCount < runInfo.s2LoopLimit) {
                if (runInfo.s2LoopCount == runInfo.s2LoopStartIdx + 1) {
                    FlashUpdateNew<T, INPUT_T, OUTPUT_T, 0xFF, true>(
                        vec2ResUb, bmm2Ub, vec2ResUb, expUb, runInfo.vec2S1RealSize, this->dBasicBlock,
                        runInfo.deSCaleVValue, deSCalePreVValue);
                } else {
                    FlashUpdateNew<T, INPUT_T, OUTPUT_T, 0xFF, false>(
                        vec2ResUb, bmm2Ub, vec2ResUb, expUb, runInfo.vec2S1RealSize, this->dBasicBlock,
                        runInfo.deSCaleVValue, deSCalePreVValue);
                }
            } else {
                int64_t vec2SumBufOffset = ComputeOffsetForSoftmax(runInfo, vec2S1Idx);
                LocalTensor<float> sumUb =
                    this->softmaxSumBuf[runInfo.multiCoreIdxMod3].template Get<float>()[vec2SumBufOffset];
                if (runInfo.s2LoopCount == runInfo.s2LoopStartIdx + 1) {
                    FlashUpdateLastNew<T, INPUT_T, OUTPUT_T, 0xFF, true>(vec2ResUb, bmm2Ub,
                        vec2ResUb, expUb, sumUb, runInfo.vec2S1RealSize, this->dBasicBlock,
                        runInfo.deSCaleVValue, deSCalePreVValue);
                } else {
                    FlashUpdateLastNew<T, INPUT_T, OUTPUT_T, 0xFF, false>(vec2ResUb, bmm2Ub,
                        vec2ResUb, expUb, sumUb, runInfo.vec2S1RealSize, this->dBasicBlock,
                        runInfo.deSCaleVValue, deSCalePreVValue);
                }
            }
        }

        if (runInfo.s2LoopCount == runInfo.s2LoopLimit) {
            if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopStartIdx)) {
                int64_t vec2SumBufOffset = ComputeOffsetForSoftmax(runInfo, vec2S1Idx);
                LocalTensor<float> sumUb =
                    this->softmaxSumBuf[runInfo.multiCoreIdxMod3].template Get<float>()[vec2SumBufOffset];
                LastDivNew<T, INPUT_T, OUTPUT_T, 0xFF>(
                    vec2ResUb, vec2ResUb, sumUb, runInfo.vec2S1RealSize, this->dBasicBlock, runInfo.deSCaleVValue);
            }
            if constexpr (isFd) {
                Bmm2FDOut(runInfo, vec2ResUb, vec2CalcSize);
            } else {
                Bmm2DataCopyOut(runInfo, vec2ResUb, vec2S1Idx, vec2CalcSize);
            }
            event_t mte3ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
            SetFlag<HardEvent::MTE3_V>(mte3ToV);
            WaitFlag<HardEvent::MTE3_V>(mte3ToV);
        } else if (vec2LoopLimit > 1) {
            stage2OutQue[0].EnQue(vec2ResUb);
            stage2OutQue[0].DeQue<T>();
            DataCopy(this->vec2ResGm[runInfo.multiCoreIdxMod3][vec2SubBlockOffset + vec2ResInnerOffset], vec2ResUb, vec2CalcSize);
        }
    }
    this->stage2OutQue[0].template FreeTensor(vec2ResUb);
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ProcessVec2(RunInfo<isInfer> &runInfo)
{
    if (runInfo.s2SizeThisBatch == 0) {
        return;
    }
    if constexpr (bmm2Write2Ub) {
        if constexpr (s2NonSplit && implMode != ImplModeEnum::AA_INVALID_LINE_HIGH_PRECISION) {
            /* 当前无效行场景在NonSplit分支还不支持，后续会支持 */
            ProcessVec2S2NonSplit(runInfo);
        } else {
            ProcessVec2S2Split(runInfo);
        }
    } else if constexpr (splitD) {
        ProcessVec2DSplit(runInfo);
    } else {
        // bmm2 result is on GM and global update data on UB
        runInfo.vec2S1BaseSize = 8192 / dTemplateAlign64;
        int64_t vec2LoopLimit = CeilDiv(runInfo.halfS1RealSize, runInfo.vec2S1BaseSize);
        LocalTensor<T> vec2ResUb = this->stage2OutQue[0].template AllocTensor<T>();
        LocalTensor<T> bmm2Ub = this->bmm2ResBuf[0].template Get<T>();

        event_t mte2ToV = static_cast<event_t>(pipe->FetchEventID(HardEvent::MTE2_V));
        event_t vToMte2 = static_cast<event_t>(pipe->FetchEventID(HardEvent::V_MTE2));
        for (int64_t vec2S1Idx = 0; vec2S1Idx < vec2LoopLimit; vec2S1Idx++) {
            runInfo.vec2S1RealSize = runInfo.vec2S1BaseSize;
            if (vec2S1Idx == vec2LoopLimit - 1) {
                runInfo.vec2S1RealSize = runInfo.halfS1RealSize - vec2S1Idx * runInfo.vec2S1BaseSize;
            }

            int64_t vec2CalcSize = runInfo.vec2S1RealSize * dTemplateAlign64;
            // Gm地址偏移是按照实际DSize实现的，虽然我们设置了KC=192
            int64_t mm2ResInnerOffset = vec2S1Idx * runInfo.vec2S1BaseSize * constInfo.dSizeV;
            SetFlag<HardEvent::V_MTE2>(vToMte2);
            WaitFlag<HardEvent::V_MTE2>(vToMte2);
            if (constInfo.dSizeV == dTemplateAlign64) {
                DataCopy(bmm2Ub, bmm2ResGm[runInfo.taskIdMod3][bmm2SubBlockOffset + mm2ResInnerOffset], vec2CalcSize);
            } else {
                DataCopyParams dataCopyParams;
                DataCopyPadParams dataCopyPadParams;
                dataCopyParams.blockCount = runInfo.vec2S1RealSize;
                dataCopyParams.dstStride = (dTemplateAlign64 - constInfo.dSizeV) * sizeof(T) / blockBytes;
                dataCopyParams.srcStride = 0;
                dataCopyParams.blockLen = constInfo.dSizeV * sizeof(T);
                DataCopyPad(bmm2Ub, bmm2ResGm[runInfo.taskIdMod3][bmm2SubBlockOffset + mm2ResInnerOffset],
                            dataCopyParams, dataCopyPadParams);
            }
            SetFlag<HardEvent::MTE2_V>(mte2ToV);
            WaitFlag<HardEvent::MTE2_V>(mte2ToV);
            // 经过了跳读，UB上每行是按照dTemplateAlign64对齐的
            LocalTensor vec2ResInner = vec2ResUb[vec2S1Idx * runInfo.vec2S1BaseSize * dTemplateAlign64];

            if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopStartIdx)) {
                DataCopy(vec2ResInner, bmm2Ub, vec2CalcSize);
            } else {
                int64_t vec2ExpBufOffset = ComputeOffsetForSoftmax(runInfo, vec2S1Idx);
                float deSCalePreVValue = 1.0f;
                if constexpr (isFp8) {
                    deSCalePreVValue = this->deScaleVGm.GetValue(runInfo.deScaleKvOffset - 1);
                }
                LocalTensor<T> expUb = softmaxExpBuf[runInfo.taskIdMod3].template Get<T>()[vec2ExpBufOffset];
                if (runInfo.s2LoopCount < runInfo.s2LoopLimit) {
                    if (runInfo.s2LoopCount == runInfo.s2LoopStartIdx + 1) {
                        FlashUpdateNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64, true>(
                            vec2ResInner, bmm2Ub, vec2ResInner, expUb, runInfo.vec2S1RealSize, dTemplateAlign64,
                            runInfo.deSCaleVValue, deSCalePreVValue);
                    } else {
                        FlashUpdateNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64, false>(
                            vec2ResInner, bmm2Ub, vec2ResInner, expUb, runInfo.vec2S1RealSize, dTemplateAlign64,
                            runInfo.deSCaleVValue, deSCalePreVValue);
                    }
                } else {
                    int64_t vec2SumBufOffset = ComputeOffsetForSoftmax(runInfo, vec2S1Idx);
                    LocalTensor<float> sumUb =
                        this->softmaxSumBuf[runInfo.multiCoreIdxMod3].template Get<float>()[vec2SumBufOffset];
                    if (runInfo.s2LoopCount == runInfo.s2LoopStartIdx + 1) {
                        FlashUpdateLastNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64, true>(vec2ResInner, bmm2Ub,
                            vec2ResInner, expUb, sumUb, runInfo.vec2S1RealSize, dTemplateAlign64, runInfo.deSCaleVValue,
                            deSCalePreVValue);
                    } else {
                        FlashUpdateLastNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64, false>(vec2ResInner, bmm2Ub,
                            vec2ResInner, expUb, sumUb, runInfo.vec2S1RealSize, dTemplateAlign64, runInfo.deSCaleVValue,
                            deSCalePreVValue);
                    }   
                }
            }

            if (runInfo.s2LoopCount == runInfo.s2LoopLimit) {
                if (unlikely(runInfo.s2LoopCount == runInfo.s2LoopStartIdx)) {
                    int64_t vec2SumBufOffset = ComputeOffsetForSoftmax(runInfo, vec2S1Idx);
                    LocalTensor<float> sumUb =
                        this->softmaxSumBuf[runInfo.multiCoreIdxMod3].template Get<float>()[vec2SumBufOffset];
                    LastDivNew<T, INPUT_T, OUTPUT_T, dTemplateAlign64>(
                        vec2ResInner, vec2ResInner, sumUb, runInfo.vec2S1RealSize, dTemplateAlign64, runInfo.deSCaleVValue);
                }
                if constexpr (isFd) {
                    Bmm2FDOut(runInfo, vec2ResInner, vec2CalcSize);
                } else {
                    Bmm2DataCopyOut(runInfo, vec2ResInner, vec2S1Idx, vec2CalcSize);
                }
            }
        }
        this->stage2OutQue[0].template FreeTensor(vec2ResUb);
    }
    return;
}

S1S2_TEMPLATE
template <typename VEC2_RES_T>
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::RowInvalid(LocalTensor<VEC2_RES_T> &vec2ResUb,
    int64_t vec2S1Idx, RunInfo<isInfer> &runInfo)
{
    if constexpr (isInfer && hasAtten) {
        if (!constInfo.isRowInvalid || \
            this->attenMaskInfo.compressMode != static_cast<uint8_t>(AttenMaskCompressMode::NO_COMPRESS_MODE)) {
            return;
        }
        int64_t vec2MaxBufOffset = ComputeOffsetForSoftmax(runInfo, vec2S1Idx);
        LocalTensor<float> maxTensor = softmaxMaxBuf[runInfo.multiCoreIdxMod3].template Get<float>()[vec2MaxBufOffset];
        event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventIdVToS);
        WaitFlag<HardEvent::V_S>(eventIdVToS);
        bool isRowInvalidNeedUpdate = false;
        for (uint32_t i = 0; i < runInfo.vec2S1RealSize; i++) {
            float maxValue = maxTensor.GetValue(i);
            uint32_t checkValue = *(uint32_t*)&maxValue;
            if (checkValue == NEGATIVE_MIN_VAULE_FP32) {
                isRowInvalidNeedUpdate = true;
                break;
            }
        }
        if (isRowInvalidNeedUpdate) {
            RowInvalidUpdateVF<float, static_cast<uint32_t>(dVTemplateType)>(vec2ResUb, maxTensor, runInfo.vec2S1RealSize, constInfo.dSizeV);
        }
    }
}

S1S2_TEMPLATE
template <typename VEC2_RES_T>
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::Bmm2DataCopyOut(
    RunInfo<isInfer> &runInfo, LocalTensor<VEC2_RES_T> &vec2ResUb, int64_t vec2S1Idx, int64_t vec2CalcSize)
{
    LocalTensor<OUTPUT_T> attenOut;
    int64_t dSizeAligned64 = (int64_t)dVTemplateType;
    if constexpr (splitD) {
        dSizeAligned64 = this->dBasicBlock;
    }
    if constexpr (!IsSameType<INPUT_T, VEC2_RES_T>::value) {
        attenOut.SetAddr(vec2ResUb.address_);
        if constexpr (implMode == ImplModeEnum::AA_INVALID_LINE_HIGH_PRECISION || IsSameType<INPUT_T, float>::value) {
            if (this->tilingData->inputParamsRegbase.implMode == static_cast<uint8_t>(ImplModeEnum::AA_INVALID_LINE_HIGH_PRECISION)) {
                int64_t vec2MaxBufOffset = ComputeOffsetForSoftmax(runInfo, vec2S1Idx);
                LocalTensor<float> maxTensor = softmaxMaxBuf[runInfo.multiCoreIdxMod3].template Get<float>()[vec2MaxBufOffset];
                InvalidLineUpdate<T, dTemplateAlign64>(vec2ResUb, vec2ResUb, maxTensor, runInfo.vec2S1RealSize,
                    dSizeAligned64, this->negativeFloatScalar, 0.0);
            }
        }
        RowInvalid(vec2ResUb, vec2S1Idx, runInfo);
        Cast(attenOut, vec2ResUb, RoundMode::CAST_ROUND, vec2CalcSize);
        stage2OutQue[0].EnQue(attenOut);
        stage2OutQue[0].DeQue<OUTPUT_T>();
    } else {
        stage2OutQue[runInfo.taskIdMod2].EnQue(vec2ResUb);
        stage2OutQue[runInfo.taskIdMod2].template DeQue<OUTPUT_T>();
        attenOut = vec2ResUb;
    }

    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockLen = constInfo.dSizeV * sizeof(OUTPUT_T);
    if constexpr (IsSameType<INPUT_T, float>::value) {
        dataCopyParams.srcStride = (dSizeAligned64 - constInfo.dSizeV) >> 3;
    } else {
        dataCopyParams.srcStride = (dSizeAligned64 - constInfo.dSizeV) >> 4;
    }
    dataCopyParams.dstStride = constInfo.attentionOutStride;
    int64_t attenOutOffset = constInfo.dSizeV;
    if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        attenOutOffset = constInfo.n2GDv;
    } else {
        if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_BSH) {
            attenOutOffset = constInfo.n2GDv;
        } else if (constInfo.layoutType == (uint8_t)LayOutTypeEnum::LAYOUT_SBH) {
            attenOutOffset = constInfo.bN2GDv;
        }
        if constexpr (isInfer) {
            if (constInfo.isBSNDOut == 1) {
                attenOutOffset = constInfo.n2Dv;
            }
        }
    }

    dataCopyParams.blockCount = runInfo.vec2S1RealSize;
    DataCopyPad(this->attentionOutGm[runInfo.attentionOutOffset + vec2S1Idx * runInfo.vec2S1BaseSize * attenOutOffset],
                attenOut, dataCopyParams);
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::Bmm2FDOut(
    RunInfo<isInfer> &runInfo, LocalTensor<T> &vec2ResUb, int64_t vec2CalcSize)
{
    LocalTensor<T> attenOut;
    int64_t dSizeAligned64 = (int64_t)dVTemplateType;

    stage2OutQue[runInfo.taskIdMod2].EnQue(vec2ResUb);
    stage2OutQue[runInfo.taskIdMod2].template DeQue<OUTPUT_T>();
    attenOut = vec2ResUb;

    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = runInfo.halfS1RealSize;
    dataCopyParams.blockLen = constInfo.dSizeV * sizeof(T);
    dataCopyParams.srcStride = (dSizeAligned64 - constInfo.dSizeV) / (FA_BYTE_BLOCK / sizeof(T));
    dataCopyParams.dstStride = 0;

    uint32_t mStart = constInfo.subBlockIdx * runInfo.firstHalfS1RealSize;
    size_t base = (runInfo.boIdx * constInfo.n2Size * constInfo.gSize * constInfo.dSizeV +
        runInfo.n2oIdx * constInfo.gSize * constInfo.dSizeV) * constInfo.splitKVNum + mStart * constInfo.dSizeV;

    DataCopyPad(this->accumOutGm[base + runInfo.flashDecodeS2Idx * constInfo.gSize * constInfo.dSizeV], attenOut, dataCopyParams);
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::SoftmaxDataCopyOut(
    RunInfo<isInfer> &runInfo)
{
    if constexpr (isInfer) {
        return;
    }
    if (unlikely(runInfo.halfS1RealSize == 0)) {
        return;
    }
    int64_t bOffset;
    int64_t n2Offset;
    int64_t gOffset;
    if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        bOffset = constInfo.n2G * runInfo.s1SizeAcc;
        n2Offset = runInfo.n2oIdx * constInfo.gSize * runInfo.s1SizeThisBatch;
        gOffset = runInfo.goIdx * runInfo.s1SizeThisBatch;
    } else {
        bOffset = runInfo.boIdx * constInfo.n2GS1;
        n2Offset = runInfo.n2oIdx * constInfo.gS1;
        gOffset = runInfo.goIdx * constInfo.s1Size;
    }
    int64_t s1Offset = (runInfo.s1oIdx * s1BaseSize +
        constInfo.subBlockIdx * runInfo.firstHalfS1RealSize);
    int64_t gmOffset = (bOffset + n2Offset + gOffset + s1Offset) * fp32BaseSize;
    int64_t calculateSize = runInfo.halfS1RealSize * fp32BaseSize;

    // Copy sum to gm
    LocalTensor<float> sumTensor = softmaxSumBuf[runInfo.multiCoreIdxMod3].template Get<float>();
    LocalTensor<float> sumOutTensor = sumBrdcst.AllocTensor<float>();
    fa::BroadcastMaxSum(sumOutTensor, sumTensor, runInfo.halfS1RealSize);
    sumBrdcst.EnQue(sumOutTensor);
    sumBrdcst.DeQue<float>();
    DataCopy(this->softmaxSumGm[gmOffset], sumOutTensor, calculateSize);
    this->sumBrdcst.template FreeTensor(sumOutTensor);

    // Copy max to gm
    LocalTensor<float> maxTensor = softmaxMaxBuf[runInfo.multiCoreIdxMod3].template Get<float>();
    if constexpr (!IsSameType<INPUT_T, float>::value || !containAllOptionalInput) {
        LocalTensor<float> maxOutTensor = maxBrdcst.AllocTensor<float>();
        fa::BroadcastMaxSum(maxOutTensor, maxTensor, runInfo.halfS1RealSize);
        maxBrdcst.EnQue(maxOutTensor);
        maxBrdcst.DeQue<float>();
        DataCopy(this->softmaxMaxGm[gmOffset], maxOutTensor, calculateSize);
        this->maxBrdcst.template FreeTensor(maxOutTensor);
    } else {
        LocalTensor<float> maxOutTensor = sumBrdcst.AllocTensor<float>();
        fa::BroadcastMaxSum(maxOutTensor, maxTensor, runInfo.halfS1RealSize);
        sumBrdcst.EnQue(maxOutTensor);
        sumBrdcst.DeQue<float>();
        DataCopy(this->softmaxMaxGm[gmOffset], maxOutTensor, calculateSize);
        this->sumBrdcst.template FreeTensor(maxOutTensor);
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::SoftmaxLseCopyOut(
    LocalTensor<float> &softmaxSumTmp, LocalTensor<float> &softmaxMaxTmp, RunInfo<isInfer> &runInfo)
{
    if (unlikely(runInfo.halfS1RealSize == 0)) {
        return;
    }
    if constexpr (isInfer) {
        if (!constInfo.isSoftmaxLseEnable) {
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
            intriParams1.dstStride = sizeof(float) * (constInfo.n2G - 1);
        } else {
            intriParams1.dstStride = 0;
        }
        DataCopyPad(this->softmaxLseGm[runInfo.softmaxLseOffset], lseUb, intriParams1);
        softmaxLseQueue.FreeTensor(lseUb);
    } else {
        return;
    }
}

S1S2_TEMPLATE
__aicore__ inline void FlashAttentionScoreS1s2Const<S1S2_TEMPLATE_ARGS>::ComputeLogSumExpAndCopyToGm(
    LocalTensor<float> &softmaxSumTmp, LocalTensor<float> &softmaxMaxTmp, RunInfo<isInfer> &runInfo)
{
    if (unlikely(runInfo.halfS1RealSize == 0)) {
        return;
    }
    int64_t bOffset;
    int64_t n2Offset;
    int64_t gOffset;
    if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        bOffset = constInfo.n2G * runInfo.s1SizeAcc;
        n2Offset = runInfo.n2oIdx * constInfo.gSize * runInfo.s1SizeThisBatch;
        gOffset = runInfo.goIdx * runInfo.s1SizeThisBatch;
    } else {
        bOffset = runInfo.boIdx * constInfo.n2GS1;
        n2Offset = runInfo.n2oIdx * constInfo.gS1;
        gOffset = runInfo.goIdx * constInfo.s1Size;
    }
    int64_t s1Offset = runInfo.s1oIdx * s1BaseSize + constInfo.subBlockIdx * runInfo.firstHalfS1RealSize;
    int64_t calculateSize = runInfo.halfS1RealSize * fp32BaseSize;
    uint32_t mStart = constInfo.subBlockIdx * runInfo.firstHalfS1RealSize;
    size_t gmOffset = runInfo.boIdx * constInfo.n2Size * constInfo.splitKVNum * constInfo.gSize * FP32_ONE_BLOCK_SIZE +
        runInfo.n2oIdx * constInfo.splitKVNum * constInfo.gSize * FP32_ONE_BLOCK_SIZE + runInfo.flashDecodeS2Idx * constInfo.gSize *
        FP32_ONE_BLOCK_SIZE + mStart * FP32_ONE_BLOCK_SIZE;
    // Copy sum to gm
    LocalTensor<float> sumTensor = softmaxSumBuf[runInfo.multiCoreIdxMod3].template Get<float>();
    LocalTensor<float> sumOutTensor = sumBrdcst.AllocTensor<float>();
    fa::BroadcastMaxSum(sumOutTensor, sumTensor, runInfo.halfS1RealSize);
    sumBrdcst.EnQue(sumOutTensor);
    sumBrdcst.DeQue<float>();
    DataCopy(this->softmaxFDSumGm[gmOffset], sumOutTensor, calculateSize);
    this->sumBrdcst.template FreeTensor(sumOutTensor);

    // copy max to gm
    LocalTensor<float> maxTensor = softmaxMaxBuf[runInfo.multiCoreIdxMod3].template Get<float>();
    if constexpr (!IsSameType<INPUT_T, float>::value || !containAllOptionalInput) {
        LocalTensor<float> maxOutTensor = maxBrdcst.AllocTensor<float>();
        fa::BroadcastMaxSum(maxOutTensor, maxTensor, runInfo.halfS1RealSize);
        maxBrdcst.EnQue(maxOutTensor);
        maxBrdcst.DeQue<float>();
        DataCopy(this->softmaxFDMaxGm[gmOffset], maxOutTensor, calculateSize);
        this->maxBrdcst.template FreeTensor(maxOutTensor);
    } else {
        LocalTensor<float> maxOutTensor = sumBrdcst.AllocTensor<float>();
        fa::BroadcastMaxSum(maxOutTensor, maxTensor, runInfo.halfS1RealSize);
        sumBrdcst.EnQue(maxOutTensor);
        sumBrdcst.DeQue<float>();
        DataCopy(this->softmaxFDMaxGm[gmOffset], maxOutTensor, calculateSize);
        this->sumBrdcst.template FreeTensor(maxOutTensor);
    }
}

#endif // FLASH_ATTENTION_SCORE_S1S2_CONST_H_
