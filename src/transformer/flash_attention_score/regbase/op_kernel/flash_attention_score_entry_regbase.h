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
 * \file flash_attention_score_entry.h
 * \brief
 */

#ifndef FLASH_ATTENTION_SCORE_ENTRY_310_H_
#define FLASH_ATTENTION_SCORE_ENTRY_310_H_
#include "flash_attention_score_s1s2_const.h"
#include "flash_attention_score_drop_mask_adapter_regbase.h"
#include "matmul_modules/fa_flag_data.h"

#define MAX(a, b) ((a) > (b) ? (a) : (b))

#ifdef __DAV_C310_CUBE__ // CUBE 实现

#define REGBASE_COPY_TILING_DATA(tiling)                                                                               \

#define INVOKE_FA_OP_IMPL(templateClass, vec1ResultSize, qkvSize, ...)                                         \
    do {                                                                                                       \
        TPipe tPipe;                                                                                           \
        templateClass<__VA_ARGS__> op;                                                                         \
        AscendC::Impl::Detail::GlobalTscmArray tscmArray;                                                      \
        AscendC::Impl::Detail::tscmGlobal = &tscmArray;                                                        \
        TSCM<QuePosition::VECIN, 1, 0x4> vec1ScmPing;                                                          \
        TSCM<QuePosition::VECIN, 1, 0x4> vec1ScmPong;                                                          \
        tPipe.InitBuffer(vec1ScmPing, 1, vec1ResultSize);                                                      \
        tPipe.InitBuffer(vec1ScmPong, 1, vec1ResultSize);                                                      \
        tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobal->localQue[0], 1, qkvSize);                                         \
        tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobal->localQue[1], 1, qkvSize);                                         \
        tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobal->localQue[2], 1, qkvSize);                                         \
        tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobal->localQue[3], 1, qkvSize);                                         \
        tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobal->localQue[4], 1, qkvSize);                                         \
        tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobal->localQue[5], 1, qkvSize);                                         \
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.bmm1, (TCubeTiling *)nullptr, op.bmm2, (TCubeTiling *)nullptr);    \
    } while (0)
#else // VECTOR 实现

#define REGBASE_COPY_TILING_DATA(tiling)                                                                       \
    GET_TILING_DATA_WITH_STRUCT(FlashAttentionScoreSimplifiedTilingData, tilingDataIn, tiling);                \
    const FlashAttentionScoreSimplifiedTilingData *__restrict tilingData = &tilingDataIn;                      \

#define INVOKE_FA_OP_IMPL(templateClass, vec1ResultSize, qkvSize, ...)                                         \
    do {                                                                                                       \
        __gm__ uint8_t *user = GetUserWorkspace(workspace);                                                    \
        REGBASE_COPY_TILING_DATA(tiling);                                                                      \
        TPipe tPipe;                                                                                           \
        if (tilingData->inputParamsRegbase.needDropMaskOp) {                                                   \
            FlashAttentionScoreDropMaskAdapterRegbase dropMaskAdapter;                                         \
            dropMaskAdapter.Init(dropMask, user, tilingData, &tPipe);                                          \
            dropMaskAdapter.Process();                                                                         \
            tPipe.Reset();                                                                                     \
        }                                                                                                      \
        templateClass<__VA_ARGS__> op;                                                                         \
        TSCM<QuePosition::VECIN, 1, 0x4> vec1ScmPing;                                                          \
        TSCM<QuePosition::VECIN, 1, 0x4> vec1ScmPong;                                                          \
        tPipe.InitBuffer(vec1ScmPing, 1, vec1ResultSize);                                                      \
        tPipe.InitBuffer(vec1ScmPong, 1, vec1ResultSize);                                                      \
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.bmm1, (TCubeTiling *)nullptr, op.bmm2, (TCubeTiling *)nullptr);             \
        op.Init(query, key, value, pse, dropMask, paddingMask, attenMask, prefix, actualSeqLengths,            \
                actualSeqLengthsKv, deqScaleQ, deqScaleK, deqScaleV, softmaxMax, softmaxSum, softmaxOut, attentionOut, user, vec1ScmPing,       \
                vec1ScmPong, tilingData, &tPipe);                                                              \
        op.Process();                                                                                          \
    } while (0)
#endif

#define INVOKE_FA_OP_IMPL_FP16(...) \
    if (ORIG_DTYPE_QUERY == DT_FLOAT16) \
        INVOKE_FA_OP_IMPL(__VA_ARGS__)

#define INVOKE_FA_OP_IMPL_BF16(...) \
    if (ORIG_DTYPE_QUERY == DT_BF16) \
        INVOKE_FA_OP_IMPL(__VA_ARGS__)

#define INVOKE_FA_OP_IMPL_FP32(...) \
    if (ORIG_DTYPE_QUERY == DT_FLOAT) \
        INVOKE_FA_OP_IMPL(__VA_ARGS__)

#define INVOKE_FA_OP_IMPL_FP8(...) \
    if (ORIG_DTYPE_KEY == DT_HIFLOAT8 || ORIG_DTYPE_KEY == DT_FLOAT8_E5M2 || ORIG_DTYPE_KEY == DT_FLOAT8_E4M3FN) \
        INVOKE_FA_OP_IMPL(__VA_ARGS__)

template<uint8_t inputDtype, uint8_t implMode, uint8_t layout, uint16_t s1TemplateType, uint16_t s2TemplateType,
    uint16_t dTemplateType, uint16_t dvTemplateType, uint8_t pseMode, bool hasAtten, bool hasDrop, bool s2NonSplit,
    uint8_t outDtype, uint8_t regbase>
inline __aicore__ void flash_attention_score_regbase(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
    __gm__ uint8_t *pse, __gm__ uint8_t *dropMask, __gm__ uint8_t *paddingMask, __gm__ uint8_t *attenMask,
    __gm__ uint8_t *prefix, __gm__ uint8_t *actualSeqLengths, __gm__ uint8_t *actualSeqLengthsKv,
    __gm__ uint8_t *qStartIdx, __gm__ uint8_t *kvStartIdx, __gm__ uint8_t *deqScaleQ,
    __gm__ uint8_t *deqScaleK, __gm__ uint8_t *deqScaleV, __gm__ uint8_t *softmaxMax,
    __gm__ uint8_t *softmaxSum, __gm__ uint8_t *softmaxOut, __gm__ uint8_t *attentionOut,
    __gm__ uint8_t *workspace, __gm__ uint8_t *tiling)
{
#if __CCE_AICORE__ == 310
    constexpr LayOutTypeEnum layoutTypeEnum = (layout == 0) ? LayOutTypeEnum::None : LayOutTypeEnum::LAYOUT_TND;
    #if (ORIG_DTYPE_QUERY == DT_FLOAT)
        if constexpr (inputDtype == 1) {
            constexpr uint64_t vec1ResultSize = s1TemplateType * s2TemplateType * 4;
            if constexpr (dTemplateType > 256) {
                if constexpr (dvTemplateType > 256) {
                    constexpr uint64_t qkvSize = MAX(MAX(s1TemplateType, s2TemplateType) * (dTemplateType >> 2), s2TemplateType * (dvTemplateType >> 2)) * 4;
                    INVOKE_FA_OP_IMPL_FP32(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSize, float, float, ImplModeEnum(implMode),
                        layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                        DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
                    return;
                }
                if constexpr (dvTemplateType <= 128) {
                    constexpr uint64_t qkvSize = MAX(MAX(s1TemplateType, s2TemplateType) * (dTemplateType >> 2), s2TemplateType * dvTemplateType) * 4;
                    INVOKE_FA_OP_IMPL_FP32(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSize, float, float, ImplModeEnum(implMode),
                        layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                        DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
                    return;
                }
                constexpr uint64_t qkvSizeRsv = MAX(MAX(s1TemplateType, s2TemplateType) * (dTemplateType >> 2), (s2TemplateType >> 1) * dvTemplateType) * 4;
                INVOKE_FA_OP_IMPL_FP32(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSizeRsv, float, float, ImplModeEnum(implMode),
                    layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                    DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
                return;
            }
            if constexpr (dTemplateType <= 128)  {
                if constexpr (dvTemplateType > 256) {
                    constexpr uint64_t qkvSize = MAX(MAX(s1TemplateType, s2TemplateType) * dTemplateType, s2TemplateType * (dvTemplateType >> 2)) * 4;
                    INVOKE_FA_OP_IMPL_FP32(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSize, float, float, ImplModeEnum(implMode),
                        layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                        DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
                    return;
                }
                if constexpr (dvTemplateType <= 128) {
                    constexpr uint64_t qkvSize = MAX(MAX(s1TemplateType, s2TemplateType) * dTemplateType, s2TemplateType * dvTemplateType) * 4;
                    INVOKE_FA_OP_IMPL_FP32(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSize, float, float, ImplModeEnum(implMode),
                        layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                        DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
                    return;
                }
                constexpr uint64_t qkvSizeRsv = MAX(MAX(s1TemplateType, s2TemplateType) * dTemplateType, (s2TemplateType >> 1) * dvTemplateType) * 4;
                INVOKE_FA_OP_IMPL_FP32(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSizeRsv, float, float, ImplModeEnum(implMode),
                    layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                    DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
                return;
            }
            if constexpr (dvTemplateType > 256) {
                constexpr uint64_t qkvSize = MAX(MAX(s1TemplateType, s2TemplateType) * (dTemplateType >> 1), s2TemplateType * (dvTemplateType >> 2)) * 4;
                INVOKE_FA_OP_IMPL_FP32(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSize, float, float, ImplModeEnum(implMode),
                    layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                    DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
                return;
            }
            if constexpr (dvTemplateType <= 128) {
                constexpr uint64_t qkvSize = MAX(MAX(s1TemplateType, s2TemplateType) * (dTemplateType >> 1), s2TemplateType * dvTemplateType) * 4;
                INVOKE_FA_OP_IMPL_FP32(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSize, float, float, ImplModeEnum(implMode),
                    layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                    DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
                return;
            }
            constexpr uint64_t qkvSizeRsv = MAX(MAX(s1TemplateType, s2TemplateType) * (dTemplateType >> 1), (s2TemplateType >> 1) * dvTemplateType) * 4;
            INVOKE_FA_OP_IMPL_FP32(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSizeRsv, float, float, ImplModeEnum(implMode),
                layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
            return;
        }
    #endif
    #if (ORIG_DTYPE_QUERY == DT_BF16)
        if constexpr (inputDtype == 2) {
            constexpr uint64_t vec1ResultSize = s1TemplateType * s2TemplateType * 2;
            if constexpr (dTemplateType > 256) {
                if constexpr (dvTemplateType > 256) {
                    constexpr uint64_t qkvSize = MAX(MAX(s1TemplateType, s2TemplateType) * (dTemplateType >> 1), s2TemplateType * (dvTemplateType >> 1)) * 2;
                    INVOKE_FA_OP_IMPL_BF16(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSize,
                        bfloat16_t, float, ImplModeEnum(implMode), layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                        DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
                    return;
                }
                if constexpr (dvTemplateType > 128 && s2TemplateType == 256) {
                    constexpr uint64_t qkvSize = MAX(MAX(s1TemplateType, s2TemplateType) * (dTemplateType >> 1), (s2TemplateType >> 1) * dvTemplateType) * 2;
                    INVOKE_FA_OP_IMPL_BF16(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSize,
                        bfloat16_t, float, ImplModeEnum(implMode), layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                        DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
                    return;
                }
                constexpr uint64_t qkvSizeRsv = MAX(MAX(s1TemplateType, s2TemplateType) * (dTemplateType >> 1), s2TemplateType * dvTemplateType) * 2;
                INVOKE_FA_OP_IMPL_BF16(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSizeRsv,
                    bfloat16_t, float, ImplModeEnum(implMode), layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                    DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
                return;
            }
            if constexpr (dTemplateType > 128 && s2TemplateType == 256) {
                if constexpr (dvTemplateType > 128) {
                    constexpr uint64_t qkvSize = MAX(MAX(s1TemplateType, static_cast<uint16_t>(s2TemplateType >> 1)) * dTemplateType, s2TemplateType * (dvTemplateType >> 1)) * 2;
                    INVOKE_FA_OP_IMPL_BF16(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSize,
                        bfloat16_t, float, ImplModeEnum(implMode), layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                        DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
                    return;
                }
                constexpr uint64_t qkvSizeRsv = MAX(MAX(s1TemplateType, static_cast<uint16_t>(s2TemplateType >> 1)) * dTemplateType, s2TemplateType * dvTemplateType) * 2;
                INVOKE_FA_OP_IMPL_BF16(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSizeRsv,
                    bfloat16_t, float, ImplModeEnum(implMode), layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                    DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
                return;
            }
            constexpr uint64_t qkvSizeRsv2 = MAX(MAX(s1TemplateType, s2TemplateType) * dTemplateType, s2TemplateType * dvTemplateType) * 2;
            INVOKE_FA_OP_IMPL_BF16(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSizeRsv2, bfloat16_t, float, ImplModeEnum(implMode),
                layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
            return;
        }
    #endif
    #if (ORIG_DTYPE_QUERY == DT_FLOAT16)
        if constexpr (inputDtype == 3) {
            constexpr uint64_t vec1ResultSize = s1TemplateType * s2TemplateType * 2;
            if constexpr (dTemplateType > 256) {
                if constexpr (dvTemplateType > 256) {
                    constexpr uint64_t qkvSize = MAX(MAX(s1TemplateType, s2TemplateType) * (dTemplateType >> 1), s2TemplateType * (dvTemplateType >> 1)) * 2;
                    INVOKE_FA_OP_IMPL_FP16(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSize, half, float, ImplModeEnum(implMode),
                        layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                        DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
                    return;
                }
                if constexpr (dvTemplateType > 128 && s2TemplateType == 256) {
                    constexpr uint64_t qkvSize = MAX(MAX(s1TemplateType, s2TemplateType) * (dTemplateType >> 1), (s2TemplateType >> 1) * dvTemplateType) * 2;
                    INVOKE_FA_OP_IMPL_FP16(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSize, half, float, ImplModeEnum(implMode),
                        layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                        DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
                    return;
                }
                constexpr uint64_t qkvSizeRsv = MAX(MAX(s1TemplateType, s2TemplateType) * (dTemplateType >> 1), s2TemplateType * dvTemplateType) * 2;
                INVOKE_FA_OP_IMPL_FP16(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSizeRsv, half, float, ImplModeEnum(implMode),
                    layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                    DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
                return;
            }
            if constexpr (dTemplateType > 128 && s2TemplateType == 256) {
                if constexpr (dvTemplateType > 128) {
                    constexpr uint64_t qkvSize = MAX(MAX(s1TemplateType, static_cast<uint16_t>(s2TemplateType >> 1)) * dTemplateType, s2TemplateType * (dvTemplateType >> 1)) * 2;
                    INVOKE_FA_OP_IMPL_FP16(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSize, half, float, ImplModeEnum(implMode),
                        layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                        DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
                    return;
                }
                constexpr uint64_t qkvSizeRsv = MAX(MAX(s1TemplateType, static_cast<uint16_t>(s2TemplateType >> 1)) * dTemplateType, s2TemplateType * dvTemplateType) * 2;
                INVOKE_FA_OP_IMPL_FP16(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSizeRsv, half, float, ImplModeEnum(implMode),
                    layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                    DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
                return;
            }
            constexpr uint64_t qkvSizeRsv2 = MAX(MAX(s1TemplateType, s2TemplateType) * dTemplateType, s2TemplateType * dvTemplateType) * 2;
            INVOKE_FA_OP_IMPL_FP16(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSizeRsv2, half, float, ImplModeEnum(implMode),
                layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit);
            return;
        }
    #endif

    // fp8
    #if (ORIG_DTYPE_KEY == DT_FLOAT8_E5M2)
        if constexpr (inputDtype == 4) {
            constexpr uint64_t vec1ResultSize = s1TemplateType * s2TemplateType;
            if constexpr (outDtype == 1) {
                constexpr uint64_t qkvSize = MAX(MAX(s1TemplateType, s2TemplateType) * dTemplateType, s2TemplateType * dvTemplateType);
                INVOKE_FA_OP_IMPL_FP8(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSize, float8_e5m2_t, float, ImplModeEnum(implMode),
                    layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                    DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit, half);
                return;
            }
            constexpr uint64_t qkvSizeRsv = MAX(MAX(s1TemplateType, s2TemplateType) * dTemplateType, s2TemplateType * dvTemplateType);
            INVOKE_FA_OP_IMPL_FP8(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSizeRsv, float8_e5m2_t, float, ImplModeEnum(implMode),
                layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit, bfloat16_t);
            return;
        }
    #endif
    #if (ORIG_DTYPE_KEY == DT_FLOAT8_E4M3FN)
        if constexpr (inputDtype == 5) {
            constexpr uint64_t vec1ResultSize = s1TemplateType * s2TemplateType;
            if constexpr (outDtype == 1) {
                constexpr uint64_t qkvSize = MAX(MAX(s1TemplateType, s2TemplateType) * dTemplateType, s2TemplateType * dvTemplateType);
                INVOKE_FA_OP_IMPL_FP8(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSize, float8_e4m3_t, float, ImplModeEnum(implMode),
                    layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                    DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit, half);
                return;
            }
            constexpr uint64_t qkvSizeRsv = MAX(MAX(s1TemplateType, s2TemplateType) * dTemplateType, s2TemplateType * dvTemplateType);
            INVOKE_FA_OP_IMPL_FP8(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSizeRsv, float8_e4m3_t, float, ImplModeEnum(implMode),
                layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit, bfloat16_t);
            return;
        }
    #endif
    #if (ORIG_DTYPE_KEY == DT_HIFLOAT8)
        if constexpr (inputDtype == 6) {
            constexpr uint64_t vec1ResultSize = s1TemplateType * s2TemplateType;
            if constexpr (outDtype == 1) {
                constexpr uint64_t qkvSize = MAX(MAX(s1TemplateType, s2TemplateType) * dTemplateType, s2TemplateType * dvTemplateType);
                INVOKE_FA_OP_IMPL_FP8(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSize, hifloat8_t, float, ImplModeEnum(implMode),
                    layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                    DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit, half);
                return;
            }
            constexpr uint64_t qkvSizeRsv = MAX(MAX(s1TemplateType, s2TemplateType) * dTemplateType, s2TemplateType * dvTemplateType);
            INVOKE_FA_OP_IMPL_FP8(FlashAttentionScoreS1s2Const, vec1ResultSize, qkvSizeRsv, hifloat8_t, float, ImplModeEnum(implMode),
                layoutTypeEnum, S1TemplateType(s1TemplateType), S2TemplateType(s2TemplateType),
                DTemplateType(dTemplateType), DTemplateType(dvTemplateType), PseTypeEnum(pseMode), hasAtten, hasDrop, s2NonSplit, bfloat16_t);
            return;
        }
    #endif
#endif
}
#endif // end of FLASH_ATTENTION_SCORE_ENTRY_310_H_
