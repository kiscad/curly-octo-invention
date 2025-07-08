/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file prompt_flash_attention_entry_regbase.h
 * \brief
 */

#ifndef PROMPT_FLASH_ATTENTION_ENTRY_310_H_
#define PROMPT_FLASH_ATTENTION_ENTRY_310_H_
#include "kernel/prompt_flash_attention_normal_bns1_preload.h"
#include "matmul_modules/pfa_policy_data.h"
#include "prompt_flash_attention_zero_output.h"

#if defined(__DAV_C310_CUBE__) || (defined __DAV_310R6_CUBE__)
#define INVOKE_PFA_TILING_DATA_95(tiling)                                                                               \
    GET_TILING_DATA_MEMBER(PromptFlashAttentionTilingData, bmm1TilingDataRect, bmm1TilingData, tiling);                 \
    GET_TILING_DATA_MEMBER(PromptFlashAttentionTilingData, bmm2TilingDataRect, bmm2TilingData, tiling);                 \
    const TCubeTiling* __restrict bmm1tiling = &bmm1TilingData;                                                         \
    const TCubeTiling* __restrict bmm2tiling = &bmm2TilingData;                                                         \
    GET_TILING_DATA_MEMBER(PromptFlashAttentionTilingData, promptAttentionBaseParams, baseParams, tiling);              \
    auto maskByteNum = baseParams.maskTypeByteNum;                                                                      \
    auto outputTypeByteNum = baseParams.outputTypeByteNum;                                                              \
    const PromptFlashAttentionTilingData* __restrict tiling_data = nullptr;                                             \
    AscendC::Impl::Detail::PFAGlobalTscmArray tscmArray;                                                                   \
    AscendC::Impl::Detail::tscmGlobalPFA = &tscmArray;                                                                     \
    TSCM<QuePosition::VECIN, 1, 0x4> bmm2Scm[2];                                                                        \
    tPipe.InitBuffer(bmm2Scm[0], 1, 65536);                                                                             \
    tPipe.InitBuffer(bmm2Scm[1], 1, 65536);                                                                             \
    tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobalPFA->localScm[0], 1, L1BUFSIZE);                                     \
    tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobalPFA->localScm[1], 1, L1BUFSIZE);                                     \
    tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobalPFA->localScm[2], 1, L1BUFSIZE);                                     \
    tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobalPFA->localScm[3], 1, L1BUFSIZE);                                     \
    tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobalPFA->localScm[4], 1, L1BUFSIZE);                                     \
    tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobalPFA->localScm[5], 1, L1BUFSIZE)

#define INVOKE_PFA_TILING_DATA_55(tiling)                                                                               \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);                                                                  \
    GET_TILING_DATA_MEMBER(PromptFlashAttentionTilingData, bmm1TilingDataRect, bmm1TilingData, tiling);                 \
    GET_TILING_DATA_MEMBER(PromptFlashAttentionTilingData, bmm2TilingDataRect, bmm2TilingData, tiling);                 \
    const TCubeTiling* __restrict bmm1tiling = &bmm1TilingData;                                                         \
    const TCubeTiling* __restrict bmm2tiling = &bmm2TilingData;                                                         \
    GET_TILING_DATA_MEMBER(PromptFlashAttentionTilingData, promptAttentionBaseParams, baseParams, tiling);              \
    auto maskByteNum = baseParams.maskTypeByteNum;                                                                      \
    auto outputTypeByteNum = baseParams.outputTypeByteNum;                                                              \
    const PromptFlashAttentionTilingData* __restrict tiling_data = nullptr;                                             \
    AscendC::Impl::Detail::PFAGlobalTscmArray tscmArray;                                                                   \
    AscendC::Impl::Detail::tscmGlobalPFA = &tscmArray;                                                                     \
    TSCM<QuePosition::VECIN, 1, 0x4> bmm2Scm[2];                                                                        \
    tPipe.InitBuffer(bmm2Scm[0], 1, 32768);                                                                             \
    tPipe.InitBuffer(bmm2Scm[1], 1, 32768);                                                                             \
    tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobalPFA->localScm[0], 1, L1BUFSIZE);                                     \
    tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobalPFA->localScm[1], 1, L1BUFSIZE);                                     \
    tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobalPFA->localScm[2], 1, L1BUFSIZE);                                     \
    tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobalPFA->localScm[3], 1, L1BUFSIZE);                                     \
    tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobalPFA->localScm[4], 1, L1BUFSIZE);                                     \
    tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobalPFA->localScm[5], 1, L1BUFSIZE)

#else
#define INVOKE_PFA_TILING_DATA_V2(tiling)                                                                             \
    GET_TILING_DATA_WITH_STRUCT(PromptFlashAttentionTilingData, tiling_data_in, tiling);                              \
    const PromptFlashAttentionTilingData* __restrict tiling_data = &tiling_data_in;                                   \
    const TCubeTiling* __restrict bmm1tiling = &(tiling_data->bmm1TilingDataRect);                                    \
    const TCubeTiling* __restrict bmm2tiling = &(tiling_data->bmm2TilingDataRect);                                    \
    auto maskByteNum = tiling_data->promptAttentionBaseParams.maskTypeByteNum;                                        \
    auto outputTypeByteNum = tiling_data->promptAttentionBaseParams.outputTypeByteNum

#define INVOKE_PFA_TILING_DATA_95(tiling)           \
    INVOKE_PFA_TILING_DATA_V2(tiling)

#define INVOKE_PFA_TILING_DATA_55(tiling)           \
    INVOKE_PFA_TILING_DATA_V2(tiling)
#endif

#define INVOKE_PFA_GENERAL_OP_IMPL_V2(templateClass, ...)                                                                  \
    do {                                                                                                                \
        if (query == nullptr) {return;}                                                                                 \
        INVOKE_PFA_TILING_DATA_95(tiling);                                                                              \
        templateClass<__VA_ARGS__> op;                                                                                  \
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.mm1.mm, (TCubeTiling*)nullptr, op.mm2.mm, (TCubeTiling*)nullptr);                        \
        op.Init(query, key, value, pseShift, attenMask, actualSeqLengths, actualSeqLengthsKV, blocktable, queryPaddingSize,         \
                kvPaddingSize, queryRope, keyRope, attentionOut, softmaxLse, user, tiling_data, &tPipe);                                    \
        op.Process();                                                                                                   \
    } while (0)
#define INVOKE_PFA_INT8_OP_IMPL_V2(templateClass, ...)                                                                  \
    do {                                                                                                                \
        if (query == nullptr) {return;}                                                                                 \
        INVOKE_PFA_TILING_DATA_95(tiling);                                                                              \
        templateClass<__VA_ARGS__> op;                                                                                  \
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.mm1.mm, (TCubeTiling*)nullptr, op.mm2.mm, (TCubeTiling*)nullptr);                        \
        op.Init(query, key, value, pseShift, attenMask, actualSeqLengths, actualSeqLengthsKV, blocktable, queryPaddingSize,         \
                kvPaddingSize, queryRope, keyRope, attentionOut, softmaxLse, user, tiling_data, &tPipe);                                    \
        op.InitQuant(deq_scale1, quant_scale1, deq_scale2, quant_scale2, quant_offset2);                                \
        op.Process();                                                                                                   \
    } while (0)
#define INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(templateClass, ...)                                                                  \
    do {                                                                                                                \
        if (query == nullptr) {return;}                                                                                 \
        INVOKE_PFA_TILING_DATA_55(tiling);                                                                              \
        templateClass<__VA_ARGS__> op;                                                                                  \
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.mm1.mm, bmm1tiling, op.mm2.mm, bmm2tiling);                        \
        op.Init(query, key, value, pseShift, attenMask, actualSeqLengths, actualSeqLengthsKV, blocktable, queryPaddingSize,         \
                kvPaddingSize, queryRope, keyRope, attentionOut, softmaxLse, user, tiling_data, &tPipe);                                    \
        op.Process();                                                                                                   \
    } while (0)
// kv is empty tensor, return zero output
#define INVOKE_PFA_ZERO_OP_IMPL_V2(templateClass, ...)                                                  \
    INVOKE_PFA_TILING_DATA_95(tiling);                                                                  \
    PromptFlashAttentionZeroOutPut<half> op;                                                            \
    op.Init(attentionOut, tiling_data);                                                                 \
    op.Process();                                                                                       \
    return

#ifdef __DAV_C310_CUBE__ // CUBE 实现

#define REGBASE_COPY_TILING_DATA(tiling)                                                                                            \

#define INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_95_FA(templateClass, vec1ResultSize, qkvSize, ...)                                     \
    do {                                                                                                     \
        templateClass<__VA_ARGS__> op;                                                                       \
        AscendC::Impl::Detail::GlobalTscmArray tscmArray;                                                    \
        AscendC::Impl::Detail::tscmGlobal = &tscmArray;                                                      \
        TSCM<QuePosition::VECIN, 1, 0x4> vec1ScmPing;                                                        \
        TSCM<QuePosition::VECIN, 1, 0x4> vec1ScmPong;                                                        \
        tPipe.InitBuffer(vec1ScmPing, 1, vec1ResultSize);                                                    \
        tPipe.InitBuffer(vec1ScmPong, 1, vec1ResultSize);                                                    \
        tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobal->localQue[0], 1, qkvSize);                        \
        tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobal->localQue[1], 1, qkvSize);                        \
        tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobal->localQue[2], 1, qkvSize);                        \
        tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobal->localQue[3], 1, qkvSize);                        \
        tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobal->localQue[4], 1, qkvSize);                        \
        tPipe.InitBuffer(AscendC::Impl::Detail::tscmGlobal->localQue[5], 1, qkvSize);                        \
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.bmm1, (TCubeTiling *)nullptr, op.bmm2, (TCubeTiling *)nullptr);           \
  } while (0)
#else // VECTOR 实现

#define REGBASE_COPY_TILING_DATA(tiling)                                                                                                \
    GET_TILING_DATA_WITH_STRUCT(FlashAttentionScoreSimplifiedTilingData, tilingDataIn, tiling);                                           \
    const FlashAttentionScoreSimplifiedTilingData *__restrict tilingData = &tilingDataIn;                                                 \

#define INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_95_FA(templateClass, vec1ResultSize, qkvSize, ...)\
    do {                                                                                                 \
        if (query == nullptr) {return;}                                                                  \
        REGBASE_COPY_TILING_DATA(tiling);                                                                \
        templateClass<__VA_ARGS__> op;                                                                   \
        TSCM<QuePosition::VECIN, 1, 0x4> vec1ScmPing;                                                    \
        TSCM<QuePosition::VECIN, 1, 0x4> vec1ScmPong;                                                    \
        tPipe.InitBuffer(vec1ScmPing, 1, vec1ResultSize);                                                \
        tPipe.InitBuffer(vec1ScmPong, 1, vec1ResultSize);                                                \
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.bmm1, (TCubeTiling *)nullptr, op.bmm2, (TCubeTiling *)nullptr);              \
        op.Init(query, key, value, pseShift, nullptr, nullptr, attenMask, nullptr, actualSeqLengths,                                    \
            actualSeqLengthsKV, blockTable, queryPaddingSize, kvPaddingSize, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,      \
            softmaxLse, attentionOut, user, vec1ScmPing, vec1ScmPong, tilingData, &tPipe);                                              \
        op.Process();                                                                                                                   \
    } while (0)
#endif

constexpr uint32_t L1BUFSIZE = 65536; // D最大支持256, 65536: 128 * 256 * 2

inline __aicore__ void prompt_flash_attention_FIAS_regbase(__gm__ uint8_t* query, __gm__ uint8_t* key, __gm__ uint8_t* value,
    __gm__ uint8_t* pseShift, __gm__ uint8_t* attenMask, __gm__ uint8_t* actualSeqLengths,
    __gm__ uint8_t* actualSeqLengthsKV, __gm__ uint8_t* deq_scale1, __gm__ uint8_t* quant_scale1,
    __gm__ uint8_t* deq_scale2, __gm__ uint8_t* quant_scale2, __gm__ uint8_t* quant_offset2,
    __gm__ uint8_t* antiquant_scale, __gm__ uint8_t* antiquant_offset, __gm__ uint8_t* blocktable,
    __gm__ uint8_t* queryPaddingSize, __gm__ uint8_t* kvPaddingSize, __gm__ uint8_t* key_antiquant_scale,
    __gm__ uint8_t* key_antiquant_offset, __gm__ uint8_t* value_antiquant_scale, __gm__ uint8_t* value_antiquant_offset,
    __gm__ uint8_t* keySharedPrefix, __gm__ uint8_t* valueSharedPrefix, __gm__ uint8_t* actualSharedPrefixLen,
    __gm__ uint8_t * queryRope, __gm__ uint8_t * keyRope, __gm__ uint8_t *attentionOut,
    __gm__ uint8_t *softmaxLse, __gm__ uint8_t* workspace, __gm__ uint8_t* tiling)
{
    TPipe tPipe;
    __gm__ uint8_t* user = GetUserWorkspace(workspace);
#if (__CCE_AICORE__ == 310) && (!defined (__DAV_310R6__))
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);

#if (ORIG_DTYPE_QUERY == DT_FLOAT16 && ORIG_DTYPE_KEY == DT_FLOAT16 && ORIG_DTYPE_ATTENTION_OUT == DT_FLOAT16)
    TILING_KEY_IS(1000000000000001612);
    TILING_KEY_IS(1001311000001001612);
    TILING_KEY_IS(1001121000001001612);
    TILING_KEY_IS(1001311000041001612);
    TILING_KEY_IS(1001321000041001612);
    TILING_KEY_IS(1001311001001001612);
    TILING_KEY_IS(1001121001001001612);
    TILING_KEY_IS(1002312000001001612);
    TILING_KEY_IS(1002122000001001612);
    TILING_KEY_IS(1003103000001001612);
    TILING_KEY_IS(1003103000041001612);
    TILING_KEY_IS(1002312000041001612);
    TILING_KEY_IS(1004104000001001612);
    TILING_KEY_IS(1002312001001001612);
    TILING_KEY_IS(1002122001001001612);
    TILING_KEY_IS(1003103001001001612);
    TILING_KEY_IS(1004104001001001612);
    TILING_KEY_IS(1001311000101001612);
    TILING_KEY_IS(1001121000101001612);
    TILING_KEY_IS(1001311001101001612);
    TILING_KEY_IS(1001121001101001612);
    TILING_KEY_IS(1002312000101001612);
    TILING_KEY_IS(1002122000101001612);
    TILING_KEY_IS(1003103000101001612);
    TILING_KEY_IS(1004104000101001612);
    TILING_KEY_IS(1002312001101001612);
    TILING_KEY_IS(1002122001101001612);
    TILING_KEY_IS(1003103001101001612);
    TILING_KEY_IS(1004104001101001612);
    TILING_KEY_IS(1001311000001101612);
    TILING_KEY_IS(1001121000001101612);
    TILING_KEY_IS(1001311000041101612);
    TILING_KEY_IS(1001321000041101612);
    TILING_KEY_IS(1001311001001101612);
    TILING_KEY_IS(1001121001001101612);
    TILING_KEY_IS(1002312000001101612);
    TILING_KEY_IS(1002122000001101612);
    TILING_KEY_IS(1003103000001101612);
    TILING_KEY_IS(1003103000041101612);
    TILING_KEY_IS(1002312000041101612);
    TILING_KEY_IS(1004104000001101612);
    TILING_KEY_IS(1002312001001101612);
    TILING_KEY_IS(1002122001001101612);
    TILING_KEY_IS(1003103001001101612);
    TILING_KEY_IS(1004104001001101612);
    TILING_KEY_IS(1001311000101101612);
    TILING_KEY_IS(1001121000101101612);
    TILING_KEY_IS(1001311001101101612);
    TILING_KEY_IS(1001121001101101612);
    TILING_KEY_IS(1002312000101101612);
    TILING_KEY_IS(1002122000101101612);
    TILING_KEY_IS(1003103000101101612);
    TILING_KEY_IS(1004104000101101612);
    TILING_KEY_IS(1002312001101101612);
    TILING_KEY_IS(1002122001101101612);
    TILING_KEY_IS(1003103001101101612);
    TILING_KEY_IS(1004104001101101612);
    TILING_KEY_IS(1001311000021001612);
    TILING_KEY_IS(1001121000021001612);
    TILING_KEY_IS(1001311001021001612);
    TILING_KEY_IS(1001121001021001612);
    TILING_KEY_IS(1002312000021001612);
    TILING_KEY_IS(1002122000021001612);
    TILING_KEY_IS(1003103000021001612);
    TILING_KEY_IS(1004104000021001612);
    TILING_KEY_IS(1002312001021001612);
    TILING_KEY_IS(1002122001021001612);
    TILING_KEY_IS(1003103001021001612);
    TILING_KEY_IS(1004104001021001612);
    TILING_KEY_IS(1001311000121001612);
    TILING_KEY_IS(1001121000121001612);
    TILING_KEY_IS(1001311001121001612);
    TILING_KEY_IS(1001121001121001612);
    TILING_KEY_IS(1002312000121001612);
    TILING_KEY_IS(1002122000121001612);
    TILING_KEY_IS(1003103000121001612);
    TILING_KEY_IS(1004104000121001612);
    TILING_KEY_IS(1002312001121001612);
    TILING_KEY_IS(1002122001121001612);
    TILING_KEY_IS(1003103001121001612);
    TILING_KEY_IS(1004104001121001612);
    TILING_KEY_IS(1001311000021101612);
    TILING_KEY_IS(1001121000021101612);
    TILING_KEY_IS(1001311001021101612);
    TILING_KEY_IS(1001121001021101612);
    TILING_KEY_IS(1002312000021101612);
    TILING_KEY_IS(1002122000021101612);
    TILING_KEY_IS(1003103000021101612);
    TILING_KEY_IS(1004104000021101612);
    TILING_KEY_IS(1002312001021101612);
    TILING_KEY_IS(1002122001021101612);
    TILING_KEY_IS(1003103001021101612);
    TILING_KEY_IS(1004104001021101612);
    TILING_KEY_IS(1001311000121101612);
    TILING_KEY_IS(1001121000121101612);
    TILING_KEY_IS(1001311001121101612);
    TILING_KEY_IS(1001121001121101612);
    TILING_KEY_IS(1002312000121101612);
    TILING_KEY_IS(1002122000121101612);
    TILING_KEY_IS(1003103000121101612);
    TILING_KEY_IS(1004104000121101612);
    TILING_KEY_IS(1002312001121101612);
    TILING_KEY_IS(1002122001121101612);
    TILING_KEY_IS(1003103001121101612);
    TILING_KEY_IS(1004104001121101612);
    TILING_KEY_IS(1001311000201001612);
    TILING_KEY_IS(1001121000201001612);
    TILING_KEY_IS(1001311001201001612);
    TILING_KEY_IS(1001121001201001612);
    TILING_KEY_IS(1002312000201001612);
    TILING_KEY_IS(1002122000201001612);
    TILING_KEY_IS(1003103000201001612);
    TILING_KEY_IS(1004104000201001612);
    TILING_KEY_IS(1002312001201001612);
    TILING_KEY_IS(1002122001201001612);
    TILING_KEY_IS(1003103001201001612);
    TILING_KEY_IS(1004104001201001612);
    TILING_KEY_IS(1001311000201101612);
    TILING_KEY_IS(1001121000201101612);
    TILING_KEY_IS(1001311001201101612);
    TILING_KEY_IS(1001121001201101612);
    TILING_KEY_IS(1002312000201101612);
    TILING_KEY_IS(1002122000201101612);
    TILING_KEY_IS(1003103000201101612);
    TILING_KEY_IS(1004104000201101612);
    TILING_KEY_IS(1002312001201101612);
    TILING_KEY_IS(1002122001201101612);
    TILING_KEY_IS(1003103001201101612);
    TILING_KEY_IS(1004104001201101612);
    TILING_KEY_IS(1001311000221001612);
    TILING_KEY_IS(1001121000221001612);
    TILING_KEY_IS(1001311001221001612);
    TILING_KEY_IS(1001121001221001612);
    TILING_KEY_IS(1002312000221001612);
    TILING_KEY_IS(1002122000221001612);
    TILING_KEY_IS(1003103000221001612);
    TILING_KEY_IS(1004104000221001612);
    TILING_KEY_IS(1002312001221001612);
    TILING_KEY_IS(1002122001221001612);
    TILING_KEY_IS(1003103001221001612);
    TILING_KEY_IS(1004104001221001612);
    TILING_KEY_IS(1001311000221101612);
    TILING_KEY_IS(1001121000221101612);
    TILING_KEY_IS(1001311001221101612);
    TILING_KEY_IS(1001121001221101612);
    TILING_KEY_IS(1002312000221101612);
    TILING_KEY_IS(1002122000221101612);
    TILING_KEY_IS(1003103000221101612);
    TILING_KEY_IS(1004104000221101612);
    TILING_KEY_IS(1002312001221101612);
    TILING_KEY_IS(1002122001221101612);
    TILING_KEY_IS(1003103001221101612);
    TILING_KEY_IS(1004104001221101612);
    TILING_KEY_IS(1004115000031001612);
    TILING_KEY_IS(1004115000031101612);
    TILING_KEY_IS(1004115000131001612);
    TILING_KEY_IS(1004115000131101612);
    TILING_KEY_IS(1002313000001001612);
    TILING_KEY_IS(1002313001001001612);
    TILING_KEY_IS(1002313000101001612);
    TILING_KEY_IS(1002313001101001612);
    TILING_KEY_IS(1002313000001101612);
    TILING_KEY_IS(1002313001001101612);
    TILING_KEY_IS(1002313000101101612);
    TILING_KEY_IS(1002313001101101612);
    TILING_KEY_IS(1002313000201001612);
    TILING_KEY_IS(1002313001201001612);
    TILING_KEY_IS(1002313000201101612);
    TILING_KEY_IS(1002313001201101612);
    TILING_KEY_IS(1002313000021001612);
    TILING_KEY_IS(1002313001021001612);
    TILING_KEY_IS(1002313000121001612);
    TILING_KEY_IS(1002313001121001612);
    TILING_KEY_IS(1002313000021101612);
    TILING_KEY_IS(1002313001021101612);
    TILING_KEY_IS(1002313000121101612);
    TILING_KEY_IS(1002313001121101612);
    TILING_KEY_IS(1002313000221001612);
    TILING_KEY_IS(1002313001221001612);
    TILING_KEY_IS(1002313000221101612);
    TILING_KEY_IS(1002313001221101612);
    TILING_KEY_IS(1001311000001201612);
    TILING_KEY_IS(1001121000001201612);
    TILING_KEY_IS(1001311000041201612);
    TILING_KEY_IS(1001321000041201612);
    TILING_KEY_IS(1001311001001201612);
    TILING_KEY_IS(1001121001001201612);
    TILING_KEY_IS(1002312000001201612);
    TILING_KEY_IS(1002122000001201612);
    TILING_KEY_IS(1003103000001201612);
    TILING_KEY_IS(1003103000041201612);
    TILING_KEY_IS(1002312000041201612);
    TILING_KEY_IS(1004104000001201612);
    TILING_KEY_IS(1002312001001201612);
    TILING_KEY_IS(1002122001001201612);
    TILING_KEY_IS(1003103001001201612);
    TILING_KEY_IS(1004104001001201612);
    TILING_KEY_IS(1001311000101201612);
    TILING_KEY_IS(1001121000101201612);
    TILING_KEY_IS(1001311001101201612);
    TILING_KEY_IS(1001121001101201612);
    TILING_KEY_IS(1002312000101201612);
    TILING_KEY_IS(1002122000101201612);
    TILING_KEY_IS(1003103000101201612);
    TILING_KEY_IS(1004104000101201612);
    TILING_KEY_IS(1002312001101201612);
    TILING_KEY_IS(1002122001101201612);
    TILING_KEY_IS(1003103001101201612);
    TILING_KEY_IS(1004104001101201612);
    TILING_KEY_IS(1001311000021201612);
    TILING_KEY_IS(1001121000021201612);
    TILING_KEY_IS(1001311001021201612);
    TILING_KEY_IS(1001121001021201612);
    TILING_KEY_IS(1002312000021201612);
    TILING_KEY_IS(1002122000021201612);
    TILING_KEY_IS(1003103000021201612);
    TILING_KEY_IS(1004104000021201612);
    TILING_KEY_IS(1002312001021201612);
    TILING_KEY_IS(1002122001021201612);
    TILING_KEY_IS(1003103001021201612);
    TILING_KEY_IS(1004104001021201612);
    TILING_KEY_IS(1001311000121201612);
    TILING_KEY_IS(1001121000121201612);
    TILING_KEY_IS(1001311001121201612);
    TILING_KEY_IS(1001121001121201612);
    TILING_KEY_IS(1002312000121201612);
    TILING_KEY_IS(1002122000121201612);
    TILING_KEY_IS(1003103000121201612);
    TILING_KEY_IS(1004104000121201612);
    TILING_KEY_IS(1002312001121201612);
    TILING_KEY_IS(1002122001121201612);
    TILING_KEY_IS(1003103001121201612);
    TILING_KEY_IS(1004104001121201612);
    TILING_KEY_IS(1001311000201201612);
    TILING_KEY_IS(1001121000201201612);
    TILING_KEY_IS(1001311001201201612);
    TILING_KEY_IS(1001121001201201612);
    TILING_KEY_IS(1002312000201201612);
    TILING_KEY_IS(1002122000201201612);
    TILING_KEY_IS(1003103000201201612);
    TILING_KEY_IS(1004104000201201612);
    TILING_KEY_IS(1002312001201201612);
    TILING_KEY_IS(1002122001201201612);
    TILING_KEY_IS(1003103001201201612);
    TILING_KEY_IS(1004104001201201612);
    TILING_KEY_IS(1001311000221201612);
    TILING_KEY_IS(1001121000221201612);
    TILING_KEY_IS(1001311001221201612);
    TILING_KEY_IS(1001121001221201612);
    TILING_KEY_IS(1002312000221201612);
    TILING_KEY_IS(1002122000221201612);
    TILING_KEY_IS(1003103000221201612);
    TILING_KEY_IS(1004104000221201612);
    TILING_KEY_IS(1002312001221201612);
    TILING_KEY_IS(1002122001221201612);
    TILING_KEY_IS(1003103001221201612);
    TILING_KEY_IS(1004104001221201612);
    TILING_KEY_IS(1004115000031201612);
    TILING_KEY_IS(1004115000131201612);
    TILING_KEY_IS(1002313000001201612);
    TILING_KEY_IS(1002313000101201612);
    TILING_KEY_IS(1004115000051001612);
    TILING_KEY_IS(1004115000051101612);
    TILING_KEY_IS(1004115000051201612);
    TILING_KEY_IS(1004115000151001612);
    TILING_KEY_IS(1004115000151101612);
    TILING_KEY_IS(1004115000151201612);
    TILING_KEY_IS(1002313001001201612);
    TILING_KEY_IS(1002313001101201612);
    TILING_KEY_IS(1002313000201201612);
    TILING_KEY_IS(1002313001201201612);
    TILING_KEY_IS(1002313000021201612);
    TILING_KEY_IS(1002313001021201612);
    TILING_KEY_IS(1002313000121201612);
    TILING_KEY_IS(1002313001121201612);
    TILING_KEY_IS(1002313000221201612);
    TILING_KEY_IS(1002313001221201612);
    TILING_KEY_IS(1003113000021001612);
    TILING_KEY_IS(1004114000021001612);
    TILING_KEY_IS(1003113001021001612);
    TILING_KEY_IS(1004114001021001612);
    TILING_KEY_IS(1003113000121001612);
    TILING_KEY_IS(1004114000121001612);
    TILING_KEY_IS(1003113001121001612);
    TILING_KEY_IS(1004114001121001612);
    TILING_KEY_IS(1003113000021101612);
    TILING_KEY_IS(1004114000021101612);
    TILING_KEY_IS(1003113001021101612);
    TILING_KEY_IS(1004114001021101612);
    TILING_KEY_IS(1003113000121101612);
    TILING_KEY_IS(1004114000121101612);
    TILING_KEY_IS(1003113001121101612);
    TILING_KEY_IS(1004114001121101612);
    #if TILING_KEY_VAR == 1000000000000001612
        // BNSD layout HighPrecision, No mask, No pse, vector split
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   NO_CONSTANT, NO_CONSTANT, NO_CONSTANT>);
    #elif TILING_KEY_VAR == 1001311000001001612
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121000001001612
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311000041001612
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1001321000041001612
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1001311001001001612
        // BNSD layout HighPrecision, No mask, pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121001001001612
        // BNSD layout HighPrecision, No mask, pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000001001612
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122000001001612
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000001001612
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D256
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1003103000041001612
    // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, useDN
    INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1002312000041001612
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1004104000001001612
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001001001612
        // BNSD layout HighPrecision, No mask, pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122001001001612
        // BNSD layout HighPrecision, No mask, pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001001001612
        // BNSD layout HighPrecision, No mask, pse, Cube split, 常量化, D256
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001001001612
        // BNSD layout HighPrecision, No mask, pse, Cube split, 常量化, D512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000101001612
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121000101001612
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001101001612
        // BNSD layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121001101001612
        // BNSD layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000101001612
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122000101001612
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000101001612
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000101001612
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001101001612
        // BNSD layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122001101001612
        // BNSD layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001101001612
        // BNSD layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, D256
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001101001612
        // BNSD layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, D512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000001101612
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121000001101612
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311000041101612
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1001321000041101612
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1001311001001101612
        // BSH layout HighPrecision, No mask, pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121001001101612
        // BSH layout HighPrecision, No mask, pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000001101612
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122000001101612
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000001101612
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D256
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1003103000041101612
    // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1002312000041101612
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1004104000001101612
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001001101612
        // BSH layout HighPrecision, No mask, pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122001001101612
        // BSH layout HighPrecision, No mask, pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001001101612
        // BSH layout HighPrecision, No mask, pse, Cube split, 常量化, D256
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001001101612
        // BSH layout HighPrecision, No mask, pse, Cube split, 常量化, D512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000101101612
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121000101101612
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001101101612
        // BSH layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121001101101612
        // BSH layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000101101612
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122000101101612
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000101101612
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000101101612
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001101101612
        // BSH layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122001101101612
        // BSH layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001101101612
        // BSH layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, D256
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001101101612
        // BSH layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, D512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000021001612
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121000021001612
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001021001612
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121001021001612
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000021001612
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128,PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122000021001612
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128,PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000021001612
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003113000021001612
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000021001612
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004114000021001612
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312001021001612
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122001021001612
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001021001612
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003113001021001612
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001021001612
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004114001021001612
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311000121001612
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121000121001612
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001121001612
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121001121001612
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000121001612
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122000121001612
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000121001612
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
     #elif TILING_KEY_VAR == 1003113000121001612
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000121001612
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004114000121001612
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312001121001612
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122001121001612
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001121001612
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003113001121001612
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001121001612
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004114001121001612
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311000021101612
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121000021101612
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001021101612
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121001021101612
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000021101612
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122000021101612
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000021101612
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003113000021101612
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000021101612
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004114000021101612
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312001021101612
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122001021101612
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001021101612
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
     #elif TILING_KEY_VAR == 1003113001021101612
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001021101612
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004114001021101612
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311000121101612
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121000121101612
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001121101612
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121001121101612
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000121101612
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122000121101612
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000121101612
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003113000121101612
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000121101612
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004114000121101612
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312001121101612
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122001121101612
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001121101612
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003113001121101612
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001121101612
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004114001121101612
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311000201001612
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121000201001612
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001201001612
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121001201001612
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000201001612
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122000201001612
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000201001612
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000201001612
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001201001612
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122001201001612
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001201001612
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001201001612
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000201101612
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121000201101612
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001201101612
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121001201101612
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000201101612
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122000201101612
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000201101612
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000201101612
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001201101612
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122001201101612
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001201101612
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001201101612
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000221001612
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121000221001612
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001221001612
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121001221001612
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000221001612
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122000221001612
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000221001612
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000221001612
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001221001612
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122001221001612
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001221001612
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001221001612
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000221101612
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121000221101612
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001221101612
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121001221101612
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000221101612
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122000221101612
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000221101612
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000221101612
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001221101612
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122001221101612
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001221101612
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001221101612
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004115000031001612 // IFA_MLA
        // BNSD layout HighPrecision, No mask, No pse, Cube split, fp16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1004115000031101612 // IFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, fp16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1004115000131001612 // IFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, fp16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1004115000131101612 // IFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, fp16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002313000001001612 // PFA_MLA
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001001001612 // PFA_MLA
        // BNSD layout HighPrecision, No mask, pse, Cube split, 常量化, qkD 256 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000101001612 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001101001612 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, qkD 256 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000001101612 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001001101612 // PFA_MLA
        // BSH layout HighPrecision, No mask, pse, Cube split, 常量化, qkD 256 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000101101612 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001101101612 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, qkD 256 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000201001612 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001201001612 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000201101612 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001201101612 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000021001612 // PFA_MLA
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128,PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001021001612 // PFA_MLA
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000121001612 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001121001612 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000021101612 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001021101612 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000121101612 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001121101612 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000221001612 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001221001612 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000221101612 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001221101612 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311000001201612
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121000001201612
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311000041201612
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1001321000041201612
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1001311001001201612
        // TND layout HighPrecision, No mask, pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121001001201612
        // TND layout HighPrecision, No mask, pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000001201612
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122000001201612
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000001201612
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D256
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1003103000041201612
    // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1002312000041201612
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1004104000001201612
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001001201612
        // TND layout HighPrecision, No mask, pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122001001201612
        // TND layout HighPrecision, No mask, pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001001201612
        // TND layout HighPrecision, No mask, pse, Cube split, 常量化, D256
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001001201612
        // TND layout HighPrecision, No mask, pse, Cube split, 常量化, D512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000101201612
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121000101201612
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001101201612
        // TND layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121001101201612
        // TND layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000101201612
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122000101201612
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000101201612
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000101201612
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001101201612
        // TND layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122001101201612
        // TND layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001101201612
        // TND layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, D256
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001101201612
        // TND layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, D512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000021201612
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121000021201612
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001021201612
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121001021201612
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000021201612
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122000021201612
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000021201612
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000021201612
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001021201612
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122001021201612
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001021201612
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001021201612
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000121201612
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121000121201612
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001121201612
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121001121201612
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000121201612
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122000121201612
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);                                   
    #elif TILING_KEY_VAR == 1003103000121201612
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000121201612
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001121201612
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122001121201612
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001121201612
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001121201612
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000201201612
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121000201201612
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001201201612
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121001201201612
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000201201612
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122000201201612
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000201201612
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000201201612
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001201201612
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122001201201612
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001201201612
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001201201612
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000221201612
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121000221201612
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001221201612
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121001221201612
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000221201612
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122000221201612
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000221201612
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000221201612
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001221201612
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122001221201612
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001221201612
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001221201612
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004115000031201612 // IFA_MLA
        // TND layout HighPrecision, No mask, No pse, Cube split, fp16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1004115000131201612 // IFA_MLA
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, fp16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002313000001201612 // PFA_MLA
        // TND layout HighPrecision, No mask, No pse, Cube split, qkD 256 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000101201612 // PFA_MLA
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, qkD 256 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1004115000051001612 // IFA_MLA_PA
        // BNSD layout HighPrecision, No mask, No pse, Cube split, fp16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA_PA>);
    #elif TILING_KEY_VAR == 1004115000051101612 // IFA_MLA_PA
        // BSH layout HighPrecision, No mask, No pse, Cube split, fp16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA_PA>);
    #elif TILING_KEY_VAR == 1004115000051201612 // IFA_MLA_PA
        // TND layout HighPrecision, No mask, No pse, Cube split, fp16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA_PA>);
    #elif TILING_KEY_VAR == 1004115000151001612 // IFA_MLA_PA
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, fp16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA_PA>);
    #elif TILING_KEY_VAR == 1004115000151101612 // IFA_MLA_PA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, fp16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA_PA>);
    #elif TILING_KEY_VAR == 1004115000151201612 // IFA_MLA_PA
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, fp16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA_PA>);
    #elif TILING_KEY_VAR == 1002313001001201612 // PFA_MLA
        // BSH layout HighPrecision, No mask, pse, Cube split, 常量化, qkD 256 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001101201612 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, pse, Cube split, 常量化, qkD 256 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000201201612 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001201201612 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000021201612 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001021201612 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000121201612 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001121201612 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000221201612 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001221201612 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #endif
#endif
#if (ORIG_DTYPE_QUERY == DT_BF16 && ORIG_DTYPE_KEY == DT_BF16 && ORIG_DTYPE_ATTENTION_OUT == DT_BF16)
    TILING_KEY_IS(1001311000001011112);
    TILING_KEY_IS(1001121000001011112);
    TILING_KEY_IS(1001311000041011112);
    TILING_KEY_IS(1001321000041011112);
    TILING_KEY_IS(1001311001001011112);
    TILING_KEY_IS(1001121001001011112);
    TILING_KEY_IS(1002312000001011112);
    TILING_KEY_IS(1002122000001011112);
    TILING_KEY_IS(1003103000001011112);
    TILING_KEY_IS(1003103000041011112);
    TILING_KEY_IS(1002312000041011112);
    TILING_KEY_IS(1004104000001011112);
    TILING_KEY_IS(1002312001001011112);
    TILING_KEY_IS(1002122001001011112);
    TILING_KEY_IS(1003103001001011112);
    TILING_KEY_IS(1004104001001011112);
    TILING_KEY_IS(1001311000101011112);
    TILING_KEY_IS(1001121000101011112);
    TILING_KEY_IS(1001311001101011112);
    TILING_KEY_IS(1001121001101011112);
    TILING_KEY_IS(1002312000101011112);
    TILING_KEY_IS(1002122000101011112);
    TILING_KEY_IS(1003103000101011112);
    TILING_KEY_IS(1004104000101011112);
    TILING_KEY_IS(1002312001101011112);
    TILING_KEY_IS(1002122001101011112);
    TILING_KEY_IS(1003103001101011112);
    TILING_KEY_IS(1004104001101011112);
    TILING_KEY_IS(1001311000001111112);
    TILING_KEY_IS(1001121000001111112);
    TILING_KEY_IS(1001311000041111112);
    TILING_KEY_IS(1001321000041111112);
    TILING_KEY_IS(1001311001001111112);
    TILING_KEY_IS(1001121001001111112);
    TILING_KEY_IS(1002312000001111112);
    TILING_KEY_IS(1002122000001111112);
    TILING_KEY_IS(1003103000001111112);
    TILING_KEY_IS(1003103000041111112);
    TILING_KEY_IS(1002312000041111112);
    TILING_KEY_IS(1004104000001111112);
    TILING_KEY_IS(1002312001001111112);
    TILING_KEY_IS(1002122001001111112);
    TILING_KEY_IS(1003103001001111112);
    TILING_KEY_IS(1004104001001111112);
    TILING_KEY_IS(1001311000101111112);
    TILING_KEY_IS(1001121000101111112);
    TILING_KEY_IS(1001311001101111112);
    TILING_KEY_IS(1001121001101111112);
    TILING_KEY_IS(1002312000101111112);
    TILING_KEY_IS(1002122000101111112);
    TILING_KEY_IS(1003103000101111112);
    TILING_KEY_IS(1004104000101111112);
    TILING_KEY_IS(1002312001101111112);
    TILING_KEY_IS(1002122001101111112);
    TILING_KEY_IS(1003103001101111112);
    TILING_KEY_IS(1004104001101111112);
    TILING_KEY_IS(1001311000021011112);
    TILING_KEY_IS(1001121000021011112);
    TILING_KEY_IS(1001311001021011112);
    TILING_KEY_IS(1001121001021011112);
    TILING_KEY_IS(1002312000021011112);
    TILING_KEY_IS(1002122000021011112);
    TILING_KEY_IS(1003103000021011112);
    TILING_KEY_IS(1004104000021011112);
    TILING_KEY_IS(1002312001021011112);
    TILING_KEY_IS(1002122001021011112);
    TILING_KEY_IS(1003103001021011112);
    TILING_KEY_IS(1004104001021011112);
    TILING_KEY_IS(1001311000121011112);
    TILING_KEY_IS(1001121000121011112);
    TILING_KEY_IS(1001311001121011112);
    TILING_KEY_IS(1001121001121011112);
    TILING_KEY_IS(1002312000121011112);
    TILING_KEY_IS(1002122000121011112);
    TILING_KEY_IS(1003103000121011112);
    TILING_KEY_IS(1004104000121011112);
    TILING_KEY_IS(1002312001121011112);
    TILING_KEY_IS(1002122001121011112);
    TILING_KEY_IS(1003103001121011112);
    TILING_KEY_IS(1004104001121011112);
    TILING_KEY_IS(1001311000021111112);
    TILING_KEY_IS(1001121000021111112);
    TILING_KEY_IS(1001311001021111112);
    TILING_KEY_IS(1001121001021111112);
    TILING_KEY_IS(1002312000021111112);
    TILING_KEY_IS(1002122000021111112);
    TILING_KEY_IS(1003103000021111112);
    TILING_KEY_IS(1004104000021111112);
    TILING_KEY_IS(1002312001021111112);
    TILING_KEY_IS(1002122001021111112);
    TILING_KEY_IS(1003103001021111112);
    TILING_KEY_IS(1004104001021111112);
    TILING_KEY_IS(1001311000121111112);
    TILING_KEY_IS(1001121000121111112);
    TILING_KEY_IS(1001311001121111112);
    TILING_KEY_IS(1001121001121111112);
    TILING_KEY_IS(1002312000121111112);
    TILING_KEY_IS(1002122000121111112);
    TILING_KEY_IS(1003103000121111112);
    TILING_KEY_IS(1004104000121111112);
    TILING_KEY_IS(1002312001121111112);
    TILING_KEY_IS(1002122001121111112);
    TILING_KEY_IS(1003103001121111112);
    TILING_KEY_IS(1004104001121111112);
    TILING_KEY_IS(1001311000201011112);
    TILING_KEY_IS(1001121000201011112);
    TILING_KEY_IS(1001311001201011112);
    TILING_KEY_IS(1001121001201011112);
    TILING_KEY_IS(1002312000201011112);
    TILING_KEY_IS(1002122000201011112);
    TILING_KEY_IS(1003103000201011112);
    TILING_KEY_IS(1004104000201011112);
    TILING_KEY_IS(1002312001201011112);
    TILING_KEY_IS(1002122001201011112);
    TILING_KEY_IS(1003103001201011112);
    TILING_KEY_IS(1004104001201011112);
    TILING_KEY_IS(1001311000201111112);
    TILING_KEY_IS(1001121000201111112);
    TILING_KEY_IS(1001311001201111112);
    TILING_KEY_IS(1001121001201111112);
    TILING_KEY_IS(1002312000201111112);
    TILING_KEY_IS(1002122000201111112);
    TILING_KEY_IS(1003103000201111112);
    TILING_KEY_IS(1004104000201111112);
    TILING_KEY_IS(1002312001201111112);
    TILING_KEY_IS(1002122001201111112);
    TILING_KEY_IS(1003103001201111112);
    TILING_KEY_IS(1004104001201111112);
    TILING_KEY_IS(1001311000221011112);
    TILING_KEY_IS(1001121000221011112);
    TILING_KEY_IS(1001311001221011112);
    TILING_KEY_IS(1001121001221011112);
    TILING_KEY_IS(1002312000221011112);
    TILING_KEY_IS(1002122000221011112);
    TILING_KEY_IS(1003103000221011112);
    TILING_KEY_IS(1004104000221011112);
    TILING_KEY_IS(1002312001221011112);
    TILING_KEY_IS(1002122001221011112);
    TILING_KEY_IS(1003103001221011112);
    TILING_KEY_IS(1004104001221011112);
    TILING_KEY_IS(1001311000221111112);
    TILING_KEY_IS(1001121000221111112);
    TILING_KEY_IS(1001311001221111112);
    TILING_KEY_IS(1001121001221111112);
    TILING_KEY_IS(1002312000221111112);
    TILING_KEY_IS(1002122000221111112);
    TILING_KEY_IS(1003103000221111112);
    TILING_KEY_IS(1004104000221111112);
    TILING_KEY_IS(1002312001221111112);
    TILING_KEY_IS(1002122001221111112);
    TILING_KEY_IS(1003103001221111112);
    TILING_KEY_IS(1004104001221111112);
    TILING_KEY_IS(1004115000031011112);
    TILING_KEY_IS(1004115000031111112);
    TILING_KEY_IS(1004115000131011112);
    TILING_KEY_IS(1004115000131111112);
    TILING_KEY_IS(1002313000001011112);
    TILING_KEY_IS(1002313001001011112);
    TILING_KEY_IS(1002313000101011112);
    TILING_KEY_IS(1002313001101011112);
    TILING_KEY_IS(1002313000001111112);
    TILING_KEY_IS(1002313001001111112);
    TILING_KEY_IS(1002313000101111112);
    TILING_KEY_IS(1002313001101111112);
    TILING_KEY_IS(1002313000201011112);
    TILING_KEY_IS(1002313001201011112);
    TILING_KEY_IS(1002313000201111112);
    TILING_KEY_IS(1002313001201111112);
    TILING_KEY_IS(1002313000021011112);
    TILING_KEY_IS(1002313001021011112);
    TILING_KEY_IS(1002313000121011112);
    TILING_KEY_IS(1002313001121011112);
    TILING_KEY_IS(1002313000021111112);
    TILING_KEY_IS(1002313001021111112);
    TILING_KEY_IS(1002313000121111112);
    TILING_KEY_IS(1002313001121111112);
    TILING_KEY_IS(1002313000221011112);
    TILING_KEY_IS(1002313001221011112);
    TILING_KEY_IS(1002313000221111112);
    TILING_KEY_IS(1002313001221111112);
    TILING_KEY_IS(1001311000001211112);
    TILING_KEY_IS(1001121000001211112);
    TILING_KEY_IS(1001311000041211112);
    TILING_KEY_IS(1001321000041211112);
    TILING_KEY_IS(1001311001001211112);
    TILING_KEY_IS(1001121001001211112);
    TILING_KEY_IS(1002312000001211112);
    TILING_KEY_IS(1003103000001211112);
    TILING_KEY_IS(1003103000041211112);
    TILING_KEY_IS(1002312000041211112);
    TILING_KEY_IS(1004104000001211112);
    TILING_KEY_IS(1002312001001211112);
    TILING_KEY_IS(1002122001001211112);
    TILING_KEY_IS(1003103001001211112);
    TILING_KEY_IS(1004104001001211112);
    TILING_KEY_IS(1001311000101211112);
    TILING_KEY_IS(1001121000101211112);
    TILING_KEY_IS(1001311001101211112);
    TILING_KEY_IS(1001121001101211112);
    TILING_KEY_IS(1002312000101211112);
    TILING_KEY_IS(1002122000101211112);
    TILING_KEY_IS(1003103000101211112);
    TILING_KEY_IS(1004104000101211112);
    TILING_KEY_IS(1002312001101211112);
    TILING_KEY_IS(1002122001101211112);
    TILING_KEY_IS(1003103001101211112);
    TILING_KEY_IS(1004104001101211112);
    TILING_KEY_IS(1001311000021211112);
    TILING_KEY_IS(1001121000021211112);
    TILING_KEY_IS(1001311001021211112);
    TILING_KEY_IS(1001121001021211112);
    TILING_KEY_IS(1002312000021211112);
    TILING_KEY_IS(1002122000021211112);
    TILING_KEY_IS(1003103000021211112);
    TILING_KEY_IS(1004104000021211112);
    TILING_KEY_IS(1002312001021211112);
    TILING_KEY_IS(1002122001021211112);
    TILING_KEY_IS(1003103001021211112);
    TILING_KEY_IS(1004104001021211112);
    TILING_KEY_IS(1001311000121211112);
    TILING_KEY_IS(1001121000121211112);
    TILING_KEY_IS(1001311001121211112);
    TILING_KEY_IS(1001121001121211112);
    TILING_KEY_IS(1002312000121211112);
    TILING_KEY_IS(1002122000121211112);
    TILING_KEY_IS(1003103000121211112);
    TILING_KEY_IS(1004104000121211112);
    TILING_KEY_IS(1002312001121211112);
    TILING_KEY_IS(1002122001121211112);
    TILING_KEY_IS(1003103001121211112);
    TILING_KEY_IS(1004104001121211112);
    TILING_KEY_IS(1001311000201211112);
    TILING_KEY_IS(1001121000201211112);
    TILING_KEY_IS(1001311001201211112);
    TILING_KEY_IS(1001121001201211112);
    TILING_KEY_IS(1002312000201211112);
    TILING_KEY_IS(1002122000201211112);
    TILING_KEY_IS(1003103000201211112);
    TILING_KEY_IS(1004104000201211112);
    TILING_KEY_IS(1002312001201211112);
    TILING_KEY_IS(1002122001201211112);
    TILING_KEY_IS(1003103001201211112);
    TILING_KEY_IS(1004104001201211112);
    TILING_KEY_IS(1001311000221211112);
    TILING_KEY_IS(1001121000221211112);
    TILING_KEY_IS(1001311001221211112);
    TILING_KEY_IS(1001121001221211112);
    TILING_KEY_IS(1002312000221211112);
    TILING_KEY_IS(1002122000221211112);
    TILING_KEY_IS(1003103000221211112);
    TILING_KEY_IS(1004104000221211112);
    TILING_KEY_IS(1002312001221211112);
    TILING_KEY_IS(1002122001221211112);
    TILING_KEY_IS(1003103001221211112);
    TILING_KEY_IS(1004104001221211112);
    TILING_KEY_IS(1004115000031211112);
    TILING_KEY_IS(1004115000131211112);
    TILING_KEY_IS(1004115000051011112);
    TILING_KEY_IS(1004115000051111112);
    TILING_KEY_IS(1004115000051211112);
    TILING_KEY_IS(1004115000151011112);
    TILING_KEY_IS(1004115000151111112);
    TILING_KEY_IS(1004115000151211112);
    TILING_KEY_IS(1002313000001211112);
    TILING_KEY_IS(1002313001001211112);
    TILING_KEY_IS(1002313000101211112);
    TILING_KEY_IS(1002313001101211112);
    TILING_KEY_IS(1002313000201211112);
    TILING_KEY_IS(1002313001201211112);
    TILING_KEY_IS(1002313000021211112);
    TILING_KEY_IS(1002313001021211112);
    TILING_KEY_IS(1002313000121211112);
    TILING_KEY_IS(1002313001121211112);
    TILING_KEY_IS(1002313000221211112);
    TILING_KEY_IS(1002313001221211112);
    TILING_KEY_IS(1003113000021011112);
    TILING_KEY_IS(1004114000021011112);
    TILING_KEY_IS(1003113001021011112);
    TILING_KEY_IS(1004114001021011112);
    TILING_KEY_IS(1003113000121011112);
    TILING_KEY_IS(1004114000121011112);
    TILING_KEY_IS(1003113001121011112);
    TILING_KEY_IS(1004114001121011112);
    TILING_KEY_IS(1003113000021111112);
    TILING_KEY_IS(1004114000021111112);
    TILING_KEY_IS(1003113001021111112);
    TILING_KEY_IS(1004114001021111112);
    TILING_KEY_IS(1003113000121111112);
    TILING_KEY_IS(1004114000121111112);
    TILING_KEY_IS(1003113001121111112);
    TILING_KEY_IS(1004114001121111112);
    #if TILING_KEY_VAR == 1001311000001011112
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121000001011112
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311000041011112
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, bf16, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1001321000041011112
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, bf16, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1001311001001011112
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121001001011112
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000001011112
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122000001011112
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000001011112
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1003103000041011112
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, bf16, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1002312000041011112
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, bf16, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1004104000001011112
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001001011112
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122001001011112
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001001011112
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001001011112
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000101011112
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121000101011112
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001101011112
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121001101011112
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000101011112
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122000101011112
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000101011112
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000101011112
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001101011112
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122001101011112
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001101011112
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001101011112
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000001111112
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121000001111112
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311000041111112
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, bf16, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1001321000041111112
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, bf16, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1001311001001111112
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121001001111112
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000001111112
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122000001111112
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000001111112
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1003103000041111112
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, bf16, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1002312000041111112
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, bf16, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1004104000001111112
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001001111112
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122001001111112
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001001111112
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001001111112
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000101111112
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121000101111112
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001101111112
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121001101111112
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000101111112
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122000101111112
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000101111112
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000101111112
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001101111112
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122001101111112
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001101111112
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001101111112
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000021011112
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121000021011112
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001021011112
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121001021011112
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000021011112
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122000021011112
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000021011112
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003113000021011112
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention, bf16 IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000021011112
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004114000021011112
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention, bf16 IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312001021011112
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122001021011112
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001021011112
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003113001021011112
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention, bf16 IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001021011112
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004114001021011112
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention, bf16 IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311000121011112
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121000121011112
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001121011112
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121001121011112
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000121011112
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122000121011112
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000121011112
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003113000121011112
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention, bf16 IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000121011112
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004114000121011112
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention, bf16 IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312001121011112
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122001121011112
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001121011112
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003113001121011112
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention, bf16 IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001121011112
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004114001121011112
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention, bf16 IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311000021111112
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64,PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121000021111112
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64,PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001021111112
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121001021111112
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000021111112
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122000021111112
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000021111112
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003113000021111112
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention, bf16 IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000021111112
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004114000021111112
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention, bf16 IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312001021111112
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122001021111112
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001021111112
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003113001021111112
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention, bf16 IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001021111112
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004114001021111112
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention, bf16 IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311000121111112
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121000121111112
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001121111112
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121001121111112
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000121111112
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122000121111112
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000121111112
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003113000121111112
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention, bf16 IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000121111112
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004114000121111112
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention, bf16 IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312001121111112
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122001121111112
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001121111112
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003113001121111112
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention, bf16 IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001121111112
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004114001121111112
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention, bf16 IFA PA
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311000201011112
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121000201011112
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001201011112
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121001201011112
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000201011112
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122000201011112
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000201011112
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000201011112
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001201011112
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122001201011112
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001201011112
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001201011112
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000201111112
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121000201111112
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001201111112
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121001201111112
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000201111112
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122000201111112
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000201111112
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000201111112
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001201111112
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122001201111112
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001201111112
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001201111112
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000221011112
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121000221011112
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001221011112
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121001221011112
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000221011112
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122000221011112
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000221011112
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000221011112
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001221011112
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122001221011112
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001221011112
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001221011112
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000221111112
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121000221111112
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001221111112
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121001221111112
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000221111112
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122000221111112
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000221111112
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000221111112
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001221111112
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122001221111112
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001221111112
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001221111112
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004115000031011112 // IFA_MLA
        // BNSD layout HighPrecision, No mask, No pse, Cube split, bf16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1004115000031111112 // IFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, bf16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1004115000131011112 // IFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, bf16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1004115000131111112 // IFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, bf16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002313000001011112 // PFA_MLA
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001001011112 // PFA_MLA
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000101011112 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001101011112 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000001111112 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001001111112 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000101111112 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001101111112 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000201011112 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001201011112 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000201111112 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001201111112 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000021011112 // PFA_MLA
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001021011112 // PFA_MLA
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000121011112 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001121011112 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000021111112 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001021111112 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000121111112 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001121111112 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000221011112 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001221011112 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000221111112 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001221111112 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311000001211112
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121000001211112
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311000041211112
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, bf16, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1001321000041211112
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, bf16, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1001311001001211112
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121001001211112
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000001211112
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122000001211112
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000001211112
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1003103000041211112
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, bf16, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1002312000041211112
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, bf16, useDN
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_DN>);
    #elif TILING_KEY_VAR == 1004104000001211112
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001001211112
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122001001211112
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001001211112
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001001211112
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000101211112
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121000101211112
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001101211112
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121001101211112
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000101211112
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122000101211112
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000101211112
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000101211112
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001101211112
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122001101211112
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001101211112
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001101211112
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000021211112
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64,PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121000021211112
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64,PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001021211112
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121001021211112
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000021211112
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122000021211112
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000021211112
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000021211112
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001021211112
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122001021211112
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001021211112
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001021211112
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000121211112
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121000121211112
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001121211112
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121001121211112
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000121211112
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122000121211112
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000121211112
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000121211112
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001121211112
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122001121211112
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001121211112
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001121211112
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000201211112
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121000201211112
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001201211112
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001121001201211112
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000201211112
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122000201211112
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000201211112
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000201211112
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001201211112
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002122001201211112
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001201211112
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001201211112
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000221211112
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121000221211112
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001221211112
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001121001221211112
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000221211112
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122000221211112
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000221211112
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000221211112
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001221211112
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002122001221211112
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_256, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001221211112
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001221211112
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1004115000031211112 // IFA_MLA
        // TND layout HighPrecision, No mask, No pse, Cube split, bf16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1004115000131211112 // IFA_MLA
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, bf16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1004115000051011112 // IFA_MLA_PA
        // BNSD layout HighPrecision, No mask, No pse, Cube split, bf16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA_PA>);
    #elif TILING_KEY_VAR == 1004115000051111112 // IFA_MLA_PA
        // BSH layout HighPrecision, No mask, No pse, Cube split, bf16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA_PA>);
    #elif TILING_KEY_VAR == 1004115000051211112 // IFA_MLA_PA
        // TND layout HighPrecision, No mask, No pse, Cube split, bf16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA_PA>);
    #elif TILING_KEY_VAR == 1004115000151011112 // IFA_MLA_PA
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, bf16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA_PA>);
    #elif TILING_KEY_VAR == 1004115000151111112 // IFA_MLA_PA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, bf16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA_PA>);
    #elif TILING_KEY_VAR == 1004115000151211112 // IFA_MLA_PA
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, bf16, qkD 572 vD 512
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_576, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA_PA>);
    #elif TILING_KEY_VAR == 1002313000001211112 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001001211112 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000101211112 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001101211112 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000201211112 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001201211112 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000021211112 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001021211112 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000121211112 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001121211112 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000221211112 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001221211112 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, bf16
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #endif
#endif
#if (ORIG_DTYPE_QUERY == DT_INT8 && ORIG_DTYPE_KEY == DT_INT8 && ORIG_DTYPE_ATTENTION_OUT == DT_FLOAT16)
    TILING_KEY_IS(1001311000001201212);
    TILING_KEY_IS(1001311001001201212);
    TILING_KEY_IS(1002312000001201212);
    TILING_KEY_IS(1003103000001201212);
    TILING_KEY_IS(1004104000001201212);
    TILING_KEY_IS(1002312001001201212);
    TILING_KEY_IS(1003103001001201212);
    TILING_KEY_IS(1004104001001201212);
    TILING_KEY_IS(1001311000101201212);
    TILING_KEY_IS(1001311001101201212);
    TILING_KEY_IS(1002312000101201212);
    TILING_KEY_IS(1003103000101201212);
    TILING_KEY_IS(1004104000101201212);
    TILING_KEY_IS(1002312001101201212);
    TILING_KEY_IS(1003103001101201212);
    TILING_KEY_IS(1004104001101201212);
    TILING_KEY_IS(1001311000021201212);
    TILING_KEY_IS(1001311001021201212);
    TILING_KEY_IS(1002312000021201212);
    TILING_KEY_IS(1003103000021201212);
    TILING_KEY_IS(1004104000021201212);
    TILING_KEY_IS(1002312001021201212);
    TILING_KEY_IS(1003103001021201212);
    TILING_KEY_IS(1004104001021201212);
    TILING_KEY_IS(1001311000121201212);
    TILING_KEY_IS(1001311001121201212);
    TILING_KEY_IS(1002312000121201212);
    TILING_KEY_IS(1003103000121201212);
    TILING_KEY_IS(1004104000121201212);
    TILING_KEY_IS(1002312001121201212);
    TILING_KEY_IS(1003103001121201212);
    TILING_KEY_IS(1004104001121201212);
    TILING_KEY_IS(1001311000201201212);
    TILING_KEY_IS(1001311001201201212);
    TILING_KEY_IS(1002312000201201212);
    TILING_KEY_IS(1003103000201201212);
    TILING_KEY_IS(1004104000201201212);
    TILING_KEY_IS(1002312001201201212);
    TILING_KEY_IS(1003103001201201212);
    TILING_KEY_IS(1004104001201201212);
    TILING_KEY_IS(1001311000221201212);
    TILING_KEY_IS(1001311001221201212);
    TILING_KEY_IS(1002312000221201212);
    TILING_KEY_IS(1003103000221201212);
    TILING_KEY_IS(1004104000221201212);
    TILING_KEY_IS(1002312001221201212);
    TILING_KEY_IS(1003103001221201212);
    TILING_KEY_IS(1004104001221201212);
    TILING_KEY_IS(1001311000001001212);
    TILING_KEY_IS(1001311001001001212);
    TILING_KEY_IS(1002312000001001212);
    TILING_KEY_IS(1003103000001001212);
    TILING_KEY_IS(1004104000001001212);
    TILING_KEY_IS(1002312001001001212);
    TILING_KEY_IS(1003103001001001212);
    TILING_KEY_IS(1004104001001001212);
    TILING_KEY_IS(1001311000101001212);
    TILING_KEY_IS(1001311001101001212);
    TILING_KEY_IS(1002312000101001212);
    TILING_KEY_IS(1003103000101001212);
    TILING_KEY_IS(1004104000101001212);
    TILING_KEY_IS(1002312001101001212);
    TILING_KEY_IS(1003103001101001212);
    TILING_KEY_IS(1004104001101001212);
    TILING_KEY_IS(1001311000001101212);
    TILING_KEY_IS(1001311001001101212);
    TILING_KEY_IS(1002312000001101212);
    TILING_KEY_IS(1003103000001101212);
    TILING_KEY_IS(1004104000001101212);
    TILING_KEY_IS(1002312001001101212);
    TILING_KEY_IS(1003103001001101212);
    TILING_KEY_IS(1004104001001101212);
    TILING_KEY_IS(1001311000101101212);
    TILING_KEY_IS(1001311001101101212);
    TILING_KEY_IS(1002312000101101212);
    TILING_KEY_IS(1003103000101101212);
    TILING_KEY_IS(1004104000101101212);
    TILING_KEY_IS(1002312001101101212);
    TILING_KEY_IS(1003103001101101212);
    TILING_KEY_IS(1004104001101101212);
    TILING_KEY_IS(1001311000021001212);
    TILING_KEY_IS(1001311001021001212);
    TILING_KEY_IS(1002312000021001212);
    TILING_KEY_IS(1003103000021001212);
    TILING_KEY_IS(1004104000021001212);
    TILING_KEY_IS(1002312001021001212);
    TILING_KEY_IS(1003103001021001212);
    TILING_KEY_IS(1004104001021001212);
    TILING_KEY_IS(1001311000121001212);
    TILING_KEY_IS(1001311001121001212);
    TILING_KEY_IS(1002312000121001212);
    TILING_KEY_IS(1003103000121001212);
    TILING_KEY_IS(1004104000121001212);
    TILING_KEY_IS(1002312001121001212);
    TILING_KEY_IS(1003103001121001212);
    TILING_KEY_IS(1004104001121001212);
    TILING_KEY_IS(1001311000021101212);
    TILING_KEY_IS(1001311001021101212);
    TILING_KEY_IS(1002312000021101212);
    TILING_KEY_IS(1003103000021101212);
    TILING_KEY_IS(1004104000021101212);
    TILING_KEY_IS(1002312001021101212);
    TILING_KEY_IS(1003103001021101212);
    TILING_KEY_IS(1004104001021101212);
    TILING_KEY_IS(1001311000121101212);
    TILING_KEY_IS(1001311001121101212);
    TILING_KEY_IS(1002312000121101212);
    TILING_KEY_IS(1003103000121101212);
    TILING_KEY_IS(1004104000121101212);
    TILING_KEY_IS(1002312001121101212);
    TILING_KEY_IS(1003103001121101212);
    TILING_KEY_IS(1004104001121101212);
    TILING_KEY_IS(1001311000201001212);
    TILING_KEY_IS(1001311001201001212);
    TILING_KEY_IS(1002312000201001212);
    TILING_KEY_IS(1003103000201001212);
    TILING_KEY_IS(1004104000201001212);
    TILING_KEY_IS(1002312001201001212);
    TILING_KEY_IS(1003103001201001212);
    TILING_KEY_IS(1004104001201001212);
    TILING_KEY_IS(1001311000201101212);
    TILING_KEY_IS(1001311001201101212);
    TILING_KEY_IS(1002312000201101212);
    TILING_KEY_IS(1003103000201101212);
    TILING_KEY_IS(1004104000201101212);
    TILING_KEY_IS(1002312001201101212);
    TILING_KEY_IS(1003103001201101212);
    TILING_KEY_IS(1004104001201101212);
    TILING_KEY_IS(1001311000221001212);
    TILING_KEY_IS(1001311001221001212);
    TILING_KEY_IS(1002312000221001212);
    TILING_KEY_IS(1003103000221001212);
    TILING_KEY_IS(1004104000221001212);
    TILING_KEY_IS(1002312001221001212);
    TILING_KEY_IS(1003103001221001212);
    TILING_KEY_IS(1004104001221001212);
    TILING_KEY_IS(1001311000221101212);
    TILING_KEY_IS(1001311001221101212);
    TILING_KEY_IS(1002312000221101212);
    TILING_KEY_IS(1003103000221101212);
    TILING_KEY_IS(1004104000221101212);
    TILING_KEY_IS(1002312001221101212);
    TILING_KEY_IS(1003103001221101212);
    TILING_KEY_IS(1004104001221101212);
    TILING_KEY_IS(1002313000001001212);
    TILING_KEY_IS(1002313001001001212);
    TILING_KEY_IS(1002313000101001212);
    TILING_KEY_IS(1002313001101001212);
    TILING_KEY_IS(1002313000001101212);
    TILING_KEY_IS(1002313001001101212);
    TILING_KEY_IS(1002313000101101212);
    TILING_KEY_IS(1002313001101101212);
    TILING_KEY_IS(1002313000201001212);
    TILING_KEY_IS(1002313001201001212);
    TILING_KEY_IS(1002313000201101212);
    TILING_KEY_IS(1002313001201101212);
    TILING_KEY_IS(1002313000021001212);
    TILING_KEY_IS(1002313001021001212);
    TILING_KEY_IS(1002313000121001212);
    TILING_KEY_IS(1002313001121001212);
    TILING_KEY_IS(1002313000021101212);
    TILING_KEY_IS(1002313001021101212);
    TILING_KEY_IS(1002313000121101212);
    TILING_KEY_IS(1002313001121101212);
    TILING_KEY_IS(1002313000221001212);
    TILING_KEY_IS(1002313001221001212);
    TILING_KEY_IS(1002313000221101212);
    TILING_KEY_IS(1002313001221101212);
    TILING_KEY_IS(1002313000001201212);
    TILING_KEY_IS(1002313001001201212);
    TILING_KEY_IS(1002313000101201212);
    TILING_KEY_IS(1002313001101201212);
    TILING_KEY_IS(1002313000201201212);
    TILING_KEY_IS(1002313001201201212);
    TILING_KEY_IS(1002313000021201212);
    TILING_KEY_IS(1002313001021201212);
    TILING_KEY_IS(1002313000121201212);
    TILING_KEY_IS(1002313001121201212);
    TILING_KEY_IS(1002313000221201212);
    TILING_KEY_IS(1002313001221201212);
    #if TILING_KEY_VAR == 1001311000001201212
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001001201212
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000001201212
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000001201212
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000001201212
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001001201212
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001001201212
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001001201212
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000101201212
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001101201212
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000101201212
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000101201212
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000101201212
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001101201212
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001101201212
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001101201212
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000021201212
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64,PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001021201212
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000021201212
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000021201212
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000021201212
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001021201212
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001021201212
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001021201212
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000121201212
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001121201212
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000121201212
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000121201212
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000121201212
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001121201212
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001121201212
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001121201212
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000201201212
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001201201212
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000201201212
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000201201212
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000201201212
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001201201212
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001201201212
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001201201212
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000221201212
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001221201212
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000221201212
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000221201212
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000221201212
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001221201212
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001221201212
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001221201212
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000001001212
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001001001212
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000001001212
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000001001212
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000001001212
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001001001212
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001001001212
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001001001212
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000101001212
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001101001212
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000101001212
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000101001212
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000101001212
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001101001212
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001101001212
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001101001212
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000001101212
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001001101212
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000001101212
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000001101212
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000001101212
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001001101212
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001001101212
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001001101212
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000101101212
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001101101212
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000101101212
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000101101212
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000101101212
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001101101212
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001101101212
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001101101212
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000021001212
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001021001212
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000021001212
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000021001212
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000021001212
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001021001212
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001021001212
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001021001212
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000121001212
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001121001212
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000121001212
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000121001212
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000121001212
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001121001212
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001121001212
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001121001212
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000021101212
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64,PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001021101212
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000021101212
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000021101212
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000021101212
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001021101212
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001021101212
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001021101212
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000121101212
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001121101212
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000121101212
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000121101212
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000121101212
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001121101212
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001121101212
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001121101212
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000201001212
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001201001212
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000201001212
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000201001212
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000201001212
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001201001212
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001201001212
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001201001212
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000201101212
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001201101212
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000201101212
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000201101212
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000201101212
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001201101212
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001201101212
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001201101212
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000221001212
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001221001212
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000221001212
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000221001212
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000221001212
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001221001212
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001221001212
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001221001212
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000221101212
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001221101212
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000221101212
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000221101212
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000221101212
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001221101212
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001221101212
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001221101212
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002313000001001212 // PFA_MLA
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001001001212 // PFA_MLA
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000101001212 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001101001212 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000001101212 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001001101212 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000101101212 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001101101212 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000201001212 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001201001212 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000201101212 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001201101212 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000021001212 // PFA_MLA
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001021001212 // PFA_MLA
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000121001212 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001121001212 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000021101212 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001021101212 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000121101212 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001121101212 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000221001212 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001221001212 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000221101212 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001221101212 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000001201212 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001001201212 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000101201212 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001101201212 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000201201212 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001201201212 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000021201212 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001021201212 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000121201212 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001121201212 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000221201212 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001221201212 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, int8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, int8_t, uint8_t, half, int8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #endif
#endif
#if (ORIG_DTYPE_QUERY == DT_FLOAT8_E5M2 && ORIG_DTYPE_KEY == DT_FLOAT8_E5M2 && ORIG_DTYPE_ATTENTION_OUT == DT_FLOAT16)
    TILING_KEY_IS(1001311000001001512);
    TILING_KEY_IS(1001311001001001512);
    TILING_KEY_IS(1002312000001001512);
    TILING_KEY_IS(1003103000001001512);
    TILING_KEY_IS(1004104000001001512);
    TILING_KEY_IS(1002312001001001512);
    TILING_KEY_IS(1003103001001001512);
    TILING_KEY_IS(1004104001001001512);
    TILING_KEY_IS(1001311000101001512);
    TILING_KEY_IS(1001311001101001512);
    TILING_KEY_IS(1002312000101001512);
    TILING_KEY_IS(1003103000101001512);
    TILING_KEY_IS(1004104000101001512);
    TILING_KEY_IS(1002312001101001512);
    TILING_KEY_IS(1003103001101001512);
    TILING_KEY_IS(1004104001101001512);
    TILING_KEY_IS(1001311000001101512);
    TILING_KEY_IS(1001311001001101512);
    TILING_KEY_IS(1002312000001101512);
    TILING_KEY_IS(1003103000001101512);
    TILING_KEY_IS(1004104000001101512);
    TILING_KEY_IS(1002312001001101512);
    TILING_KEY_IS(1003103001001101512);
    TILING_KEY_IS(1004104001001101512);
    TILING_KEY_IS(1001311000101101512);
    TILING_KEY_IS(1001311001101101512);
    TILING_KEY_IS(1002312000101101512);
    TILING_KEY_IS(1003103000101101512);
    TILING_KEY_IS(1004104000101101512);
    TILING_KEY_IS(1002312001101101512);
    TILING_KEY_IS(1003103001101101512);
    TILING_KEY_IS(1004104001101101512);
    TILING_KEY_IS(1001311000021001512);
    TILING_KEY_IS(1001311001021001512);
    TILING_KEY_IS(1002312000021001512);
    TILING_KEY_IS(1003103000021001512);
    TILING_KEY_IS(1004104000021001512);
    TILING_KEY_IS(1002312001021001512);
    TILING_KEY_IS(1003103001021001512);
    TILING_KEY_IS(1004104001021001512);
    TILING_KEY_IS(1001311000121001512);
    TILING_KEY_IS(1001311001121001512);
    TILING_KEY_IS(1002312000121001512);
    TILING_KEY_IS(1003103000121001512);
    TILING_KEY_IS(1004104000121001512);
    TILING_KEY_IS(1002312001121001512);
    TILING_KEY_IS(1003103001121001512);
    TILING_KEY_IS(1004104001121001512);
    TILING_KEY_IS(1001311000021101512);
    TILING_KEY_IS(1001311001021101512);
    TILING_KEY_IS(1002312000021101512);
    TILING_KEY_IS(1003103000021101512);
    TILING_KEY_IS(1004104000021101512);
    TILING_KEY_IS(1002312001021101512);
    TILING_KEY_IS(1003103001021101512);
    TILING_KEY_IS(1004104001021101512);
    TILING_KEY_IS(1001311000121101512);
    TILING_KEY_IS(1001311001121101512);
    TILING_KEY_IS(1002312000121101512);
    TILING_KEY_IS(1003103000121101512);
    TILING_KEY_IS(1004104000121101512);
    TILING_KEY_IS(1002312001121101512);
    TILING_KEY_IS(1003103001121101512);
    TILING_KEY_IS(1004104001121101512);
    TILING_KEY_IS(1001311000201001512);
    TILING_KEY_IS(1001311001201001512);
    TILING_KEY_IS(1002312000201001512);
    TILING_KEY_IS(1003103000201001512);
    TILING_KEY_IS(1004104000201001512);
    TILING_KEY_IS(1002312001201001512);
    TILING_KEY_IS(1003103001201001512);
    TILING_KEY_IS(1004104001201001512);
    TILING_KEY_IS(1001311000201101512);
    TILING_KEY_IS(1001311001201101512);
    TILING_KEY_IS(1002312000201101512);
    TILING_KEY_IS(1003103000201101512);
    TILING_KEY_IS(1004104000201101512);
    TILING_KEY_IS(1002312001201101512);
    TILING_KEY_IS(1003103001201101512);
    TILING_KEY_IS(1004104001201101512);
    TILING_KEY_IS(1001311000221001512);
    TILING_KEY_IS(1001311001221001512);
    TILING_KEY_IS(1002312000221001512);
    TILING_KEY_IS(1003103000221001512);
    TILING_KEY_IS(1004104000221001512);
    TILING_KEY_IS(1002312001221001512);
    TILING_KEY_IS(1003103001221001512);
    TILING_KEY_IS(1004104001221001512);
    TILING_KEY_IS(1001311000221101512);
    TILING_KEY_IS(1001311001221101512);
    TILING_KEY_IS(1002312000221101512);
    TILING_KEY_IS(1003103000221101512);
    TILING_KEY_IS(1004104000221101512);
    TILING_KEY_IS(1002312001221101512);
    TILING_KEY_IS(1003103001221101512);
    TILING_KEY_IS(1004104001221101512);
    TILING_KEY_IS(1002313000001001512);
    TILING_KEY_IS(1002313001001001512);
    TILING_KEY_IS(1002313000101001512);
    TILING_KEY_IS(1002313001101001512);
    TILING_KEY_IS(1002313000001101512);
    TILING_KEY_IS(1002313001001101512);
    TILING_KEY_IS(1002313000101101512);
    TILING_KEY_IS(1002313001101101512);
    TILING_KEY_IS(1002313000201001512);
    TILING_KEY_IS(1002313001201001512);
    TILING_KEY_IS(1002313000201101512);
    TILING_KEY_IS(1002313001201101512);
    TILING_KEY_IS(1002313000021001512);
    TILING_KEY_IS(1002313001021001512);
    TILING_KEY_IS(1002313000121001512);
    TILING_KEY_IS(1002313001121001512);
    TILING_KEY_IS(1002313000021101512);
    TILING_KEY_IS(1002313001021101512);
    TILING_KEY_IS(1002313000121101512);
    TILING_KEY_IS(1002313001121101512);
    TILING_KEY_IS(1002313000221001512);
    TILING_KEY_IS(1002313001221001512);
    TILING_KEY_IS(1002313000221101512);
    TILING_KEY_IS(1002313001221101512);
    TILING_KEY_IS(1001311000001201512);
    TILING_KEY_IS(1001311001001201512);
    TILING_KEY_IS(1002312000001201512);
    TILING_KEY_IS(1003103000001201512);
    TILING_KEY_IS(1004104000001201512);
    TILING_KEY_IS(1002312001001201512);
    TILING_KEY_IS(1003103001001201512);
    TILING_KEY_IS(1004104001001201512);
    TILING_KEY_IS(1001311000101201512);
    TILING_KEY_IS(1001311001101201512);
    TILING_KEY_IS(1002312000101201512);
    TILING_KEY_IS(1003103000101201512);
    TILING_KEY_IS(1004104000101201512);
    TILING_KEY_IS(1002312001101201512);
    TILING_KEY_IS(1003103001101201512);
    TILING_KEY_IS(1004104001101201512);
    TILING_KEY_IS(1001311000021201512);
    TILING_KEY_IS(1001311001021201512);
    TILING_KEY_IS(1002312000021201512);
    TILING_KEY_IS(1003103000021201512);
    TILING_KEY_IS(1004104000021201512);
    TILING_KEY_IS(1002312001021201512);
    TILING_KEY_IS(1003103001021201512);
    TILING_KEY_IS(1004104001021201512);
    TILING_KEY_IS(1001311000121201512);
    TILING_KEY_IS(1001311001121201512);
    TILING_KEY_IS(1002312000121201512);
    TILING_KEY_IS(1003103000121201512);
    TILING_KEY_IS(1004104000121201512);
    TILING_KEY_IS(1002312001121201512);
    TILING_KEY_IS(1003103001121201512);
    TILING_KEY_IS(1004104001121201512);
    TILING_KEY_IS(1001311000201201512);
    TILING_KEY_IS(1001311001201201512);
    TILING_KEY_IS(1002312000201201512);
    TILING_KEY_IS(1003103000201201512);
    TILING_KEY_IS(1004104000201201512);
    TILING_KEY_IS(1002312001201201512);
    TILING_KEY_IS(1003103001201201512);
    TILING_KEY_IS(1004104001201201512);
    TILING_KEY_IS(1001311000221201512);
    TILING_KEY_IS(1001311001221201512);
    TILING_KEY_IS(1002312000221201512);
    TILING_KEY_IS(1003103000221201512);
    TILING_KEY_IS(1004104000221201512);
    TILING_KEY_IS(1002312001221201512);
    TILING_KEY_IS(1003103001221201512);
    TILING_KEY_IS(1004104001221201512);
    TILING_KEY_IS(1002313000001201512);
    TILING_KEY_IS(1002313001001201512);
    TILING_KEY_IS(1002313000101201512);
    TILING_KEY_IS(1002313001101201512);
    TILING_KEY_IS(1002313000201201512);
    TILING_KEY_IS(1002313001201201512);
    TILING_KEY_IS(1002313000021201512);
    TILING_KEY_IS(1002313001021201512);
    TILING_KEY_IS(1002313000121201512);
    TILING_KEY_IS(1002313001121201512);
    TILING_KEY_IS(1002313000221201512);
    TILING_KEY_IS(1002313001221201512);
    #if TILING_KEY_VAR == 1001311000001001512
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001001001512
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000001001512
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000001001512
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000001001512
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001001001512
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001001001512
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001001001512
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000101001512
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001101001512
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000101001512
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000101001512
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000101001512
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001101001512
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001101001512
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001101001512
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000001101512
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001001101512
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000001101512
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000001101512
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000001101512
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001001101512
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001001101512
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001001101512
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000101101512
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001101101512
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000101101512
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000101101512
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000101101512
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001101101512
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001101101512
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001101101512
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000021001512
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001021001512
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000021001512
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000021001512
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000021001512
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001021001512
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001021001512
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001021001512
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000121001512
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001121001512
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000121001512
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000121001512
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000121001512
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001121001512
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001121001512
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001121001512
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000021101512
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64,PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001021101512
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000021101512
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000021101512
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000021101512
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001021101512
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001021101512
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001021101512
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000121101512
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001121101512
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000121101512
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000121101512
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000121101512
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001121101512
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001121101512
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001121101512
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000201001512
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001201001512
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000201001512
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000201001512
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000201001512
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001201001512
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001201001512
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001201001512
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000201101512
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001201101512
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000201101512
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000201101512
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000201101512
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001201101512
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001201101512
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001201101512
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000221001512
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001221001512
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000221001512
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000221001512
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000221001512
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001221001512
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001221001512
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001221001512
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000221101512
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001221101512
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000221101512
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000221101512
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000221101512
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001221101512
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001221101512
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001221101512
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002313000001001512 // PFA_MLA
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001001001512 // PFA_MLA
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000101001512 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001101001512 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000001101512 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001001101512 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000101101512 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001101101512 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000201001512 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001201001512 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000201101512 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001201101512 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000021001512 // PFA_MLA
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001021001512 // PFA_MLA
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000121001512 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001121001512 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000021101512 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001021101512 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000121101512 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001121101512 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000221001512 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001221001512 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000221101512 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001221101512 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311000001201512
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001001201512
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000001201512
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000001201512
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000001201512
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001001201512
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001001201512
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001001201512
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000101201512
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001101201512
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000101201512
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000101201512
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000101201512
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001101201512
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001101201512
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001101201512
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000021201512
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64,PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001021201512
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000021201512
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000021201512
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000021201512
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001021201512
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001021201512
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001021201512
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000121201512
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001121201512
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000121201512
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000121201512
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000121201512
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001121201512
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001121201512
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001121201512
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000201201512
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001201201512
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000201201512
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000201201512
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000201201512
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001201201512
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001201201512
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001201201512
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000221201512
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001221201512
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000221201512
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000221201512
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000221201512
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001221201512
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001221201512
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001221201512
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002313000001201512 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001001201512 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000101201512 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001101201512 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000201201512 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001201201512 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000021201512 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001021201512 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000121201512 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001121201512 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000221201512 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001221201512 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e5m2
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e5m2_t, uint8_t, half, float8_e5m2_t,
                                    PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                    RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                    SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #endif
#endif
#if (ORIG_DTYPE_QUERY == DT_FLOAT8_E4M3FN && ORIG_DTYPE_KEY == DT_FLOAT8_E4M3FN && ORIG_DTYPE_ATTENTION_OUT == DT_FLOAT16)
    TILING_KEY_IS(1001311000001001912);
    TILING_KEY_IS(1001311001001001912);
    TILING_KEY_IS(1002312000001001912);
    TILING_KEY_IS(1003103000001001912);
    TILING_KEY_IS(1004104000001001912);
    TILING_KEY_IS(1002312001001001912);
    TILING_KEY_IS(1003103001001001912);
    TILING_KEY_IS(1004104001001001912);
    TILING_KEY_IS(1001311000101001912);
    TILING_KEY_IS(1001311001101001912);
    TILING_KEY_IS(1002312000101001912);
    TILING_KEY_IS(1003103000101001912);
    TILING_KEY_IS(1004104000101001912);
    TILING_KEY_IS(1002312001101001912);
    TILING_KEY_IS(1003103001101001912);
    TILING_KEY_IS(1004104001101001912);
    TILING_KEY_IS(1001311000001101912);
    TILING_KEY_IS(1001311001001101912);
    TILING_KEY_IS(1002312000001101912);
    TILING_KEY_IS(1003103000001101912);
    TILING_KEY_IS(1004104000001101912);
    TILING_KEY_IS(1002312001001101912);
    TILING_KEY_IS(1003103001001101912);
    TILING_KEY_IS(1004104001001101912);
    TILING_KEY_IS(1001311000101101912);
    TILING_KEY_IS(1001311001101101912);
    TILING_KEY_IS(1002312000101101912);
    TILING_KEY_IS(1003103000101101912);
    TILING_KEY_IS(1004104000101101912);
    TILING_KEY_IS(1002312001101101912);
    TILING_KEY_IS(1003103001101101912);
    TILING_KEY_IS(1004104001101101912);
    TILING_KEY_IS(1001311000021001912);
    TILING_KEY_IS(1001311001021001912);
    TILING_KEY_IS(1002312000021001912);
    TILING_KEY_IS(1003103000021001912);
    TILING_KEY_IS(1004104000021001912);
    TILING_KEY_IS(1002312001021001912);
    TILING_KEY_IS(1003103001021001912);
    TILING_KEY_IS(1004104001021001912);
    TILING_KEY_IS(1001311000121001912);
    TILING_KEY_IS(1001311001121001912);
    TILING_KEY_IS(1002312000121001912);
    TILING_KEY_IS(1003103000121001912);
    TILING_KEY_IS(1004104000121001912);
    TILING_KEY_IS(1002312001121001912);
    TILING_KEY_IS(1003103001121001912);
    TILING_KEY_IS(1004104001121001912);
    TILING_KEY_IS(1001311000021101912);
    TILING_KEY_IS(1001311001021101912);
    TILING_KEY_IS(1002312000021101912);
    TILING_KEY_IS(1003103000021101912);
    TILING_KEY_IS(1004104000021101912);
    TILING_KEY_IS(1002312001021101912);
    TILING_KEY_IS(1003103001021101912);
    TILING_KEY_IS(1004104001021101912);
    TILING_KEY_IS(1001311000121101912);
    TILING_KEY_IS(1001311001121101912);
    TILING_KEY_IS(1002312000121101912);
    TILING_KEY_IS(1003103000121101912);
    TILING_KEY_IS(1004104000121101912);
    TILING_KEY_IS(1002312001121101912);
    TILING_KEY_IS(1003103001121101912);
    TILING_KEY_IS(1004104001121101912);
    TILING_KEY_IS(1001311000201001912);
    TILING_KEY_IS(1001311001201001912);
    TILING_KEY_IS(1002312000201001912);
    TILING_KEY_IS(1003103000201001912);
    TILING_KEY_IS(1004104000201001912);
    TILING_KEY_IS(1002312001201001912);
    TILING_KEY_IS(1003103001201001912);
    TILING_KEY_IS(1004104001201001912);
    TILING_KEY_IS(1001311000201101912);
    TILING_KEY_IS(1001311001201101912);
    TILING_KEY_IS(1002312000201101912);
    TILING_KEY_IS(1003103000201101912);
    TILING_KEY_IS(1004104000201101912);
    TILING_KEY_IS(1002312001201101912);
    TILING_KEY_IS(1003103001201101912);
    TILING_KEY_IS(1004104001201101912);
    TILING_KEY_IS(1001311000221001912);
    TILING_KEY_IS(1001311001221001912);
    TILING_KEY_IS(1002312000221001912);
    TILING_KEY_IS(1003103000221001912);
    TILING_KEY_IS(1004104000221001912);
    TILING_KEY_IS(1002312001221001912);
    TILING_KEY_IS(1003103001221001912);
    TILING_KEY_IS(1004104001221001912);
    TILING_KEY_IS(1001311000221101912);
    TILING_KEY_IS(1001311001221101912);
    TILING_KEY_IS(1002312000221101912);
    TILING_KEY_IS(1003103000221101912);
    TILING_KEY_IS(1004104000221101912);
    TILING_KEY_IS(1002312001221101912);
    TILING_KEY_IS(1003103001221101912);
    TILING_KEY_IS(1004104001221101912);
    TILING_KEY_IS(1002313000001001912);
    TILING_KEY_IS(1002313001001001912);
    TILING_KEY_IS(1002313000101001912);
    TILING_KEY_IS(1002313001101001912);
    TILING_KEY_IS(1002313000001101912);
    TILING_KEY_IS(1002313001001101912);
    TILING_KEY_IS(1002313000101101912);
    TILING_KEY_IS(1002313001101101912);
    TILING_KEY_IS(1002313000201001912);
    TILING_KEY_IS(1002313001201001912);
    TILING_KEY_IS(1002313000201101912);
    TILING_KEY_IS(1002313001201101912);
    TILING_KEY_IS(1002313000021001912);
    TILING_KEY_IS(1002313001021001912);
    TILING_KEY_IS(1002313000121001912);
    TILING_KEY_IS(1002313001121001912);
    TILING_KEY_IS(1002313000021101912);
    TILING_KEY_IS(1002313001021101912);
    TILING_KEY_IS(1002313000121101912);
    TILING_KEY_IS(1002313001121101912);
    TILING_KEY_IS(1002313000221001912);
    TILING_KEY_IS(1002313001221001912);
    TILING_KEY_IS(1002313000221101912);
    TILING_KEY_IS(1002313001221101912);
    TILING_KEY_IS(1001311000001201912);
    TILING_KEY_IS(1001311001001201912);
    TILING_KEY_IS(1002312000001201912);
    TILING_KEY_IS(1003103000001201912);
    TILING_KEY_IS(1004104000001201912);
    TILING_KEY_IS(1002312001001201912);
    TILING_KEY_IS(1003103001001201912);
    TILING_KEY_IS(1004104001001201912);
    TILING_KEY_IS(1001311000101201912);
    TILING_KEY_IS(1001311001101201912);
    TILING_KEY_IS(1002312000101201912);
    TILING_KEY_IS(1003103000101201912);
    TILING_KEY_IS(1004104000101201912);
    TILING_KEY_IS(1002312001101201912);
    TILING_KEY_IS(1003103001101201912);
    TILING_KEY_IS(1004104001101201912);
    TILING_KEY_IS(1001311000021201912);
    TILING_KEY_IS(1001311001021201912);
    TILING_KEY_IS(1002312000021201912);
    TILING_KEY_IS(1003103000021201912);
    TILING_KEY_IS(1004104000021201912);
    TILING_KEY_IS(1002312001021201912);
    TILING_KEY_IS(1003103001021201912);
    TILING_KEY_IS(1004104001021201912);
    TILING_KEY_IS(1001311000121201912);
    TILING_KEY_IS(1001311001121201912);
    TILING_KEY_IS(1002312000121201912);
    TILING_KEY_IS(1003103000121201912);
    TILING_KEY_IS(1004104000121201912);
    TILING_KEY_IS(1002312001121201912);
    TILING_KEY_IS(1003103001121201912);
    TILING_KEY_IS(1004104001121201912);
    TILING_KEY_IS(1001311000201201912);
    TILING_KEY_IS(1001311001201201912);
    TILING_KEY_IS(1002312000201201912);
    TILING_KEY_IS(1003103000201201912);
    TILING_KEY_IS(1004104000201201912);
    TILING_KEY_IS(1002312001201201912);
    TILING_KEY_IS(1003103001201201912);
    TILING_KEY_IS(1004104001201201912);
    TILING_KEY_IS(1001311000221201912);
    TILING_KEY_IS(1001311001221201912);
    TILING_KEY_IS(1002312000221201912);
    TILING_KEY_IS(1003103000221201912);
    TILING_KEY_IS(1004104000221201912);
    TILING_KEY_IS(1002312001221201912);
    TILING_KEY_IS(1003103001221201912);
    TILING_KEY_IS(1004104001221201912);
    TILING_KEY_IS(1002313000001201912);
    TILING_KEY_IS(1002313001001201912);
    TILING_KEY_IS(1002313000101201912);
    TILING_KEY_IS(1002313001101201912);
    TILING_KEY_IS(1002313000201201912);
    TILING_KEY_IS(1002313001201201912);
    TILING_KEY_IS(1002313000021201912);
    TILING_KEY_IS(1002313001021201912);
    TILING_KEY_IS(1002313000121201912);
    TILING_KEY_IS(1002313001121201912);
    TILING_KEY_IS(1002313000221201912);
    TILING_KEY_IS(1002313001221201912);
    #if TILING_KEY_VAR == 1001311000001001912
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001001001912
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000001001912
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000001001912
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000001001912
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001001001912
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001001001912
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001001001912
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000101001912
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001101001912
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000101001912
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000101001912
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000101001912
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001101001912
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001101001912
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001101001912
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000001101912
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001001101912
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000001101912
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000001101912
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000001101912
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001001101912
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001001101912
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001001101912
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000101101912
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001101101912
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000101101912
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000101101912
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000101101912
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001101101912
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001101101912
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001101101912
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000021001912
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001021001912
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000021001912
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000021001912
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000021001912
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001021001912
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001021001912
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001021001912
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000121001912
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001121001912
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000121001912
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000121001912
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000121001912
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001121001912
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001121001912
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001121001912
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000021101912
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64,PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001021101912
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000021101912
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000021101912
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000021101912
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001021101912
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001021101912
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001021101912
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000121101912
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001121101912
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000121101912
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000121101912
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000121101912
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001121101912
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001121101912
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001121101912
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000201001912
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001201001912
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000201001912
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000201001912
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000201001912
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001201001912
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001201001912
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001201001912
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000201101912
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001201101912
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000201101912
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000201101912
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000201101912
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001201101912
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001201101912
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001201101912
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000221001912
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001221001912
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000221001912
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000221001912
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000221001912
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001221001912
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001221001912
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001221001912
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000221101912
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001221101912
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000221101912
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000221101912
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000221101912
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001221101912
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001221101912
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001221101912
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002313000001001912 // PFA_MLA
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001001001912 // PFA_MLA
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000101001912 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001101001912 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000001101912 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001001101912 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000101101912 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001101101912 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000201001912 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001201001912 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000201101912 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001201101912 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000021001912 // PFA_MLA
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001021001912 // PFA_MLA
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000121001912 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001121001912 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000021101912 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001021101912 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000121101912 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001121101912 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000221001912 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001221001912 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000221101912 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001221101912 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311000001201912
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001001201912
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000001201912
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000001201912
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000001201912
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001001201912
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001001201912
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001001201912
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000101201912
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001101201912
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000101201912
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000101201912
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000101201912
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001101201912
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001101201912
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001101201912
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000021201912
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64,PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001021201912
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000021201912
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000021201912
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000021201912
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001021201912
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001021201912
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001021201912
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000121201912
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001121201912
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000121201912
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000121201912
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000121201912
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001121201912
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001121201912
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001121201912
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000201201912
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001201201912
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000201201912
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000201201912
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000201201912
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001201201912
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001201201912
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001201201912
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000221201912
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001221201912
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000221201912
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000221201912
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000221201912
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001221201912
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001221201912
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001221201912
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002313000001201912 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001001201912 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000101201912 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001101201912 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000201201912 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001201201912 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000021201912 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001021201912 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000121201912 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001121201912 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000221201912 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001221201912 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, float8_e4m3
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, float8_e4m3_t, uint8_t, half, float8_e4m3_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #endif
#endif
#if (ORIG_DTYPE_QUERY == DT_HIFLOAT8 && ORIG_DTYPE_KEY == DT_HIFLOAT8 && ORIG_DTYPE_ATTENTION_OUT == DT_FLOAT16)
    TILING_KEY_IS(1001311000001001412);
    TILING_KEY_IS(1001311001001001412);
    TILING_KEY_IS(1002312000001001412);
    TILING_KEY_IS(1003103000001001412);
    TILING_KEY_IS(1004104000001001412);
    TILING_KEY_IS(1002312001001001412);
    TILING_KEY_IS(1003103001001001412);
    TILING_KEY_IS(1004104001001001412);
    TILING_KEY_IS(1001311000101001412);
    TILING_KEY_IS(1001311001101001412);
    TILING_KEY_IS(1002312000101001412);
    TILING_KEY_IS(1003103000101001412);
    TILING_KEY_IS(1004104000101001412);
    TILING_KEY_IS(1002312001101001412);
    TILING_KEY_IS(1003103001101001412);
    TILING_KEY_IS(1004104001101001412);
    TILING_KEY_IS(1001311000001101412);
    TILING_KEY_IS(1001311001001101412);
    TILING_KEY_IS(1002312000001101412);
    TILING_KEY_IS(1003103000001101412);
    TILING_KEY_IS(1004104000001101412);
    TILING_KEY_IS(1002312001001101412);
    TILING_KEY_IS(1003103001001101412);
    TILING_KEY_IS(1004104001001101412);
    TILING_KEY_IS(1001311000101101412);
    TILING_KEY_IS(1001311001101101412);
    TILING_KEY_IS(1002312000101101412);
    TILING_KEY_IS(1003103000101101412);
    TILING_KEY_IS(1004104000101101412);
    TILING_KEY_IS(1002312001101101412);
    TILING_KEY_IS(1003103001101101412);
    TILING_KEY_IS(1004104001101101412);
    TILING_KEY_IS(1001311000021001412);
    TILING_KEY_IS(1001311001021001412);
    TILING_KEY_IS(1002312000021001412);
    TILING_KEY_IS(1003103000021001412);
    TILING_KEY_IS(1004104000021001412);
    TILING_KEY_IS(1002312001021001412);
    TILING_KEY_IS(1003103001021001412);
    TILING_KEY_IS(1004104001021001412);
    TILING_KEY_IS(1001311000121001412);
    TILING_KEY_IS(1001311001121001412);
    TILING_KEY_IS(1002312000121001412);
    TILING_KEY_IS(1003103000121001412);
    TILING_KEY_IS(1004104000121001412);
    TILING_KEY_IS(1002312001121001412);
    TILING_KEY_IS(1003103001121001412);
    TILING_KEY_IS(1004104001121001412);
    TILING_KEY_IS(1001311000021101412);
    TILING_KEY_IS(1001311001021101412);
    TILING_KEY_IS(1002312000021101412);
    TILING_KEY_IS(1003103000021101412);
    TILING_KEY_IS(1004104000021101412);
    TILING_KEY_IS(1002312001021101412);
    TILING_KEY_IS(1003103001021101412);
    TILING_KEY_IS(1004104001021101412);
    TILING_KEY_IS(1001311000121101412);
    TILING_KEY_IS(1001311001121101412);
    TILING_KEY_IS(1002312000121101412);
    TILING_KEY_IS(1003103000121101412);
    TILING_KEY_IS(1004104000121101412);
    TILING_KEY_IS(1002312001121101412);
    TILING_KEY_IS(1003103001121101412);
    TILING_KEY_IS(1004104001121101412);
    TILING_KEY_IS(1001311000201001412);
    TILING_KEY_IS(1001311001201001412);
    TILING_KEY_IS(1002312000201001412);
    TILING_KEY_IS(1003103000201001412);
    TILING_KEY_IS(1004104000201001412);
    TILING_KEY_IS(1002312001201001412);
    TILING_KEY_IS(1003103001201001412);
    TILING_KEY_IS(1004104001201001412);
    TILING_KEY_IS(1001311000201101412);
    TILING_KEY_IS(1001311001201101412);
    TILING_KEY_IS(1002312000201101412);
    TILING_KEY_IS(1003103000201101412);
    TILING_KEY_IS(1004104000201101412);
    TILING_KEY_IS(1002312001201101412);
    TILING_KEY_IS(1003103001201101412);
    TILING_KEY_IS(1004104001201101412);
    TILING_KEY_IS(1001311000221001412);
    TILING_KEY_IS(1001311001221001412);
    TILING_KEY_IS(1002312000221001412);
    TILING_KEY_IS(1003103000221001412);
    TILING_KEY_IS(1004104000221001412);
    TILING_KEY_IS(1002312001221001412);
    TILING_KEY_IS(1003103001221001412);
    TILING_KEY_IS(1004104001221001412);
    TILING_KEY_IS(1001311000221101412);
    TILING_KEY_IS(1001311001221101412);
    TILING_KEY_IS(1002312000221101412);
    TILING_KEY_IS(1003103000221101412);
    TILING_KEY_IS(1004104000221101412);
    TILING_KEY_IS(1002312001221101412);
    TILING_KEY_IS(1003103001221101412);
    TILING_KEY_IS(1004104001221101412);
    TILING_KEY_IS(1002313000001001412);
    TILING_KEY_IS(1002313001001001412);
    TILING_KEY_IS(1002313000101001412);
    TILING_KEY_IS(1002313001101001412);
    TILING_KEY_IS(1002313000001101412);
    TILING_KEY_IS(1002313001001101412);
    TILING_KEY_IS(1002313000101101412);
    TILING_KEY_IS(1002313001101101412);
    TILING_KEY_IS(1002313000201001412);
    TILING_KEY_IS(1002313001201001412);
    TILING_KEY_IS(1002313000201101412);
    TILING_KEY_IS(1002313001201101412);
    TILING_KEY_IS(1002313000021001412);
    TILING_KEY_IS(1002313001021001412);
    TILING_KEY_IS(1002313000121001412);
    TILING_KEY_IS(1002313001121001412);
    TILING_KEY_IS(1002313000021101412);
    TILING_KEY_IS(1002313001021101412);
    TILING_KEY_IS(1002313000121101412);
    TILING_KEY_IS(1002313001121101412);
    TILING_KEY_IS(1002313000221001412);
    TILING_KEY_IS(1002313001221001412);
    TILING_KEY_IS(1002313000221101412);
    TILING_KEY_IS(1002313001221101412);
    TILING_KEY_IS(1001311000001201412);
    TILING_KEY_IS(1001311001001201412);
    TILING_KEY_IS(1002312000001201412);
    TILING_KEY_IS(1003103000001201412);
    TILING_KEY_IS(1004104000001201412);
    TILING_KEY_IS(1002312001001201412);
    TILING_KEY_IS(1003103001001201412);
    TILING_KEY_IS(1004104001001201412);
    TILING_KEY_IS(1001311000101201412);
    TILING_KEY_IS(1001311001101201412);
    TILING_KEY_IS(1002312000101201412);
    TILING_KEY_IS(1003103000101201412);
    TILING_KEY_IS(1004104000101201412);
    TILING_KEY_IS(1002312001101201412);
    TILING_KEY_IS(1003103001101201412);
    TILING_KEY_IS(1004104001101201412);
    TILING_KEY_IS(1001311000021201412);
    TILING_KEY_IS(1001311001021201412);
    TILING_KEY_IS(1002312000021201412);
    TILING_KEY_IS(1003103000021201412);
    TILING_KEY_IS(1004104000021201412);
    TILING_KEY_IS(1002312001021201412);
    TILING_KEY_IS(1003103001021201412);
    TILING_KEY_IS(1004104001021201412);
    TILING_KEY_IS(1001311000121201412);
    TILING_KEY_IS(1001311001121201412);
    TILING_KEY_IS(1002312000121201412);
    TILING_KEY_IS(1003103000121201412);
    TILING_KEY_IS(1004104000121201412);
    TILING_KEY_IS(1002312001121201412);
    TILING_KEY_IS(1003103001121201412);
    TILING_KEY_IS(1004104001121201412);
    TILING_KEY_IS(1001311000201201412);
    TILING_KEY_IS(1001311001201201412);
    TILING_KEY_IS(1002312000201201412);
    TILING_KEY_IS(1003103000201201412);
    TILING_KEY_IS(1004104000201201412);
    TILING_KEY_IS(1002312001201201412);
    TILING_KEY_IS(1003103001201201412);
    TILING_KEY_IS(1004104001201201412);
    TILING_KEY_IS(1001311000221201412);
    TILING_KEY_IS(1001311001221201412);
    TILING_KEY_IS(1002312000221201412);
    TILING_KEY_IS(1003103000221201412);
    TILING_KEY_IS(1004104000221201412);
    TILING_KEY_IS(1002312001221201412);
    TILING_KEY_IS(1003103001221201412);
    TILING_KEY_IS(1004104001221201412);
    TILING_KEY_IS(1002313000001201412);
    TILING_KEY_IS(1002313001001201412);
    TILING_KEY_IS(1002313000101201412);
    TILING_KEY_IS(1002313001101201412);
    TILING_KEY_IS(1002313000201201412);
    TILING_KEY_IS(1002313001201201412);
    TILING_KEY_IS(1002313000021201412);
    TILING_KEY_IS(1002313001021201412);
    TILING_KEY_IS(1002313000121201412);
    TILING_KEY_IS(1002313001121201412);
    TILING_KEY_IS(1002313000221201412);
    TILING_KEY_IS(1002313001221201412);
    #if TILING_KEY_VAR == 1001311000001001412
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001001001412
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000001001412
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000001001412
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000001001412
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001001001412
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001001001412
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001001001412
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000101001412
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001101001412
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000101001412
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000101001412
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000101001412
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001101001412
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001101001412
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001101001412
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000001101412
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001001101412
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000001101412
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000001101412
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000001101412
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001001101412
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001001101412
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001001101412
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000101101412
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001101101412
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000101101412
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000101101412
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000101101412
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001101101412
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001101101412
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001101101412
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000021001412
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001021001412
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000021001412
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000021001412
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000021001412
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001021001412
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001021001412
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001021001412
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000121001412
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001121001412
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000121001412
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000121001412
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000121001412
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001121001412
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001121001412
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001121001412
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000021101412
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64,PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001021101412
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000021101412
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000021101412
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000021101412
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001021101412
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001021101412
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001021101412
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000121101412
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001121101412
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000121101412
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000121101412
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000121101412
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001121101412
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001121101412
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001121101412
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000201001412
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001201001412
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000201001412
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000201001412
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000201001412
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001201001412
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001201001412
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001201001412
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000201101412
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001201101412
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000201101412
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000201101412
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000201101412
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001201101412
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001201101412
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001201101412
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000221001412
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001221001412
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000221001412
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000221001412
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000221001412
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001221001412
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001221001412
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001221001412
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000221101412
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001221101412
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000221101412
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000221101412
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000221101412
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001221101412
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001221101412
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001221101412
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002313000001001412 // PFA_MLA
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001001001412 // PFA_MLA
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000101001412 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001101001412 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000001101412 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001001101412 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000101101412 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001101101412 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000201001412 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001201001412 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000201101412 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001201101412 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000021001412 // PFA_MLA
        // BNSD layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001021001412 // PFA_MLA
        // BNSD layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000121001412 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001121001412 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000021101412 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001021101412 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000121101412 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001121101412 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000221001412 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001221001412 // PFA_MLA
        // BNSD layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000221101412 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001221101412 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311000001201412
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001001201412
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000001201412
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000001201412
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000001201412
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001001201412
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001001201412
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001001201412
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000101201412
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001101201412
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000101201412
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000101201412
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000101201412
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001101201412
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001101201412
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001101201412
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000021201412
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D64, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64,PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001021201412
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D64, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000021201412
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000021201412
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D256, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000021201412
        // TND layout HighPrecision, No mask, No pse, Cube split, 常量化, D512, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001021201412
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001021201412
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D256, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001021201412
        // TND layout HighPrecision, No mask, Enable pse, Cube split, 常量化, D512, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000121201412
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D64, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001121201412
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D64, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000121201412
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000121201412
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D256, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000121201412
        // TND layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, D512, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001121201412
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001121201412
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D256, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001121201412
        // TND layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, D512, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1001311000201201412
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1001311001201201412
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002312000201201412
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103000201201412
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104000201201412
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1002312001201201412
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1003103001201201412
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256>);
    #elif TILING_KEY_VAR == 1004104001201201412
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_IFA_MLA>);
    #elif TILING_KEY_VAR == 1001311000221201412
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D64, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1001311001221201412
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D64, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002312000221201412
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103000221201412
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D256, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104000221201412
        // TND layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, D512, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002312001221201412
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1003103001221201412
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D256, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_256, DSIZE_CONST_256, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1004104001221201412
        // TND layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, D512, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_64, SINNER_CONST_64, DSIZE_CONST_512, DSIZE_CONST_512, PFAMatMulType::MM_PA_D512>);
    #elif TILING_KEY_VAR == 1002313000001201412 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001001201412 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000101201412 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001101201412 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000201201412 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313001201201412 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002313000021201412 // PFA_MLA
        // BSH layout HighPrecision, No mask, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001021201412 // PFA_MLA
        // BSH layout HighPrecision, No mask, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::DISABLE_MASK, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000121201412 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001121201412 // PFA_MLA
        // BSH layout HighPrecision, mask int8 no band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313000221201412 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, No pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002313001221201412 // PFA_MLA
        // BSH layout HighPrecision, mask int8 band, Enable pse, Cube split, 常量化, qkD 256 vD 128, Page Attention, hifloat8
        INVOKE_PFA_INT8_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::TND, hifloat8_t, uint8_t, half, hifloat8_t,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::ENABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_CUBE,
                                   SOUTER_CONST_128, SINNER_CONST_128, DSIZE_CONST_256, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #endif
#endif
    TILING_KEY_IS(1000000000000000020);
    #if TILING_KEY_VAR == 1000000000000000020
        INVOKE_PFA_ZERO_OP_IMPL_V2();
    #endif
#elif defined (__DAV_310R6__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    TILING_KEY_IS(1000000000000001612);
    TILING_KEY_IS(1002112000000101612);
    TILING_KEY_IS(1001111000000101612);
    TILING_KEY_IS(1002112000000001612);
    TILING_KEY_IS(1001111000000001612);
    TILING_KEY_IS(1002112000000111112);
    TILING_KEY_IS(1001111000000111112);
    TILING_KEY_IS(1002112000000011112);
    TILING_KEY_IS(1001111000000011112);
    TILING_KEY_IS(1002112000100001612);
    TILING_KEY_IS(1002112000100101612);
    TILING_KEY_IS(1002112000020001612);
    TILING_KEY_IS(1002112000120001612);
    TILING_KEY_IS(1002112000020101612);
    TILING_KEY_IS(1002112000120101612);
    TILING_KEY_IS(1002112000200001612);
    TILING_KEY_IS(1002112000200101612);
    TILING_KEY_IS(1002112000220001612);
    TILING_KEY_IS(1002112000220101612);
    TILING_KEY_IS(1000000000000000020);
    #if TILING_KEY_VAR == 1000000000000001612
        // BNSD layout HighPrecision, No mask, No pse, vector split
        INVOKE_PFA_GENERAL_OP_IMPL_V2(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   NO_CONSTANT, NO_CONSTANT, NO_CONSTANT>);
    #elif TILING_KEY_VAR == 1002112000000101612 // tilingkey of ASCEND910_55
        // BSH layout HighPrecision, no mask, No pse, vector split, qkD 128 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1001111000000101612 // tilingkey of ASCEND910_55
        // BSH layout HighPrecision, no mask, No pse, vector split, qkD 128 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002112000000001612 // tilingkey of ASCEND910_55
        // BNSD layout HighPrecision, no mask, No pse, vector split, qkD 128 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1001111000000001612 // tilingkey of ASCEND910_55
        // BNSD layout HighPrecision, no mask, No pse, vector split, qkD 128 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002112000000111112 // tilingkey of ASCEND910_55
        // BSH layout HighPrecision, no mask, No pse, vector split, qkD 128 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1001111000000111112 // tilingkey of ASCEND910_55
        // BSH layout HighPrecision, no mask, No pse, vector split, qkD 128 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002112000000011112 // tilingkey of ASCEND910_55
        // BNSD layout HighPrecision, no mask, No pse, vector split, qkD 128 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1001111000000011112 // tilingkey of ASCEND910_55
        // BNSD layout HighPrecision, no mask, No pse, vector split, qkD 128 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, bfloat16_t, uint8_t, bfloat16_t, bfloat16_t,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_64, DSIZE_CONST_64>);
    #elif TILING_KEY_VAR == 1002112000100001612 // tilingkey of ASCEND910_55
        // BNSD layout HighPrecision, mask int8 no band, No pse, vector split, qkD 128 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002112000100101612 // tilingkey of ASCEND910_55
        // BSH layout HighPrecision, mask int8 no band, No pse, vector split, qkD 128 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002112000020001612 // tilingkey of ASCEND910_55
        // BSH layout HighPrecision, no mask, No pse, vector split, qkD 128 vD 128 ,Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002112000120001612 // tilingkey of ASCEND910_55
        // BNSD layout HighPrecision, mask int8 no band, No pse, vector split, qkD 128 vD 128 ,Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002112000020101612 // tilingkey of ASCEND910_55
        // BSH layout HighPrecision, no mask, No pse, vector split, qkD 128 vD 128 ,Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::DISABLE_MASK, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002112000120101612 // tilingkey of ASCEND910_55
        // BSH layout HighPrecision, mask int8 no band, No pse, vector split, qkD 128 vD 128 ,Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_NO_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002112000200001612 // tilingkey of ASCEND910_55
        // BNSD layout HighPrecision, mask band, No pse, vector split, qkD 128 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002112000200101612 // tilingkey of ASCEND910_55
        // BSH layout HighPrecision, mask band, No pse, vector split, qkD 128 vD 128
        INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128>);
    #elif TILING_KEY_VAR == 1002112000220001612 // tilingkey of ASCEND910_55
        // BNSD layout HighPrecision, mask band, No pse, vector split, qkD 128 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BNSD, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1002112000220101612 // tilingkey of ASCEND910_55
        // BSH layout HighPrecision, mask band, No pse, vector split, qkD 128 vD 128, Page Attention
        INVOKE_PFA_GENERAL_OP_IMPL_ASCEND910_55(PromptFlashAttentionNormalBNS1Preload, PFAType<PFALayout::BSH, half, uint8_t, half, half,
                                   PFAMask::ENABLE_MASK_BAND, PFAPse::DISABLE_PSE,
                                   RunMode::HighPrecision, SplitCoreMode::SPLIT_NBS_VECTOR,
                                   SOUTER_CONST_64, SINNER_CONST_128, DSIZE_CONST_128, DSIZE_CONST_128, PFAMatMulType::MM_PA>);
    #elif TILING_KEY_VAR == 1000000000000000020
        INVOKE_PFA_ZERO_OP_IMPL_V2(*);
    #endif
#endif
}
#endif // end of PROMPT_FLASH_ATTENTION_ENTRY_310_H_