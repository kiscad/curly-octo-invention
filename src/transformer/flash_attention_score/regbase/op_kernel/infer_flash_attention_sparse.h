/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file infer_flash_attention_sparse.h
 * \brief
 */
#ifndef INFER_FLASH_ATTENTION_SPARSE_H
#define INFER_FLASH_ATTENTION_SPARSE_H

#include "infer_flash_attention_comm.h"

TEMPLATE_INTF
__aicore__ inline void GetSparseParam(RunParamStr<isInfer> &runParam, const ConstInfo<isInfer> &constInfo)
{
    runParam.preTokensPerBatch = constInfo.preTokens;
    runParam.nextTokensPerBatch = constInfo.nextTokens;
    if (constInfo.compressMode == static_cast<uint8_t>(AttenMaskCompressMode::RIGHT_DOWN_CAUSAL_MODE)) {
        runParam.preTokensPerBatch = SPARSE_MODE_INT_DEFAULT;
        if constexpr (!IFA_MLA) {
            runParam.nextTokensPerBatch = runParam.actualSeqLengthKVPerBatch - runParam.actualSeqLengthPerBatch;
        } else {
            if constexpr (layout == LayOutTypeEnum::LAYOUT_BNSD) {
                runParam.nextTokensPerBatch = SPARSE_MODE_INT_DEFAULT;
                runParam.nextTokensOfMlaPerBatch = runParam.actualSeqLengthKVPerBatch - runParam.actualSeqLengthOfMlaPerBatch;
            } else {
                runParam.nextTokensOfMlaPerBatch = runParam.actualSeqLengthKVPerBatch - runParam.actualSeqLengthOfMlaPerBatch;
                runParam.nextTokensPerBatch = runParam.nextTokensOfMlaPerBatch * constInfo.gSize;
            }
        }
    }
    if (constInfo.compressMode == static_cast<uint8_t>(AttenMaskCompressMode::BAND_MODE)) {
        runParam.preTokensPerBatch = constInfo.preTokens - runParam.actualSeqLengthKVPerBatch +
            runParam.actualSeqLengthPerBatch;
        runParam.nextTokensPerBatch = constInfo.nextTokens + runParam.actualSeqLengthKVPerBatch -
            runParam.actualSeqLengthPerBatch;
    }
}

TEMPLATE_INTF 
__aicore__ inline void CalAttenMasktCoreOffset(RunParamStr<isInfer> &runParam, const ConstInfo<isInfer> &constInfo,
int32_t sIdx, int64_t sOuterOffset)
{
    uint64_t attenMaskBatchOffset = 0;
    // 是否为多batch
    if (constInfo.isGqa) {
        attenMaskBatchOffset = (uint64_t)sIdx * (uint64_t)constInfo.maskKVsSize * (uint64_t)constInfo.maskQsSize;
        runParam.attenMaskCoreOffset = (uint64_t)runParam.kvLeftPaddingSize + attenMaskBatchOffset;
    } else {
        if (constInfo.isMaskMultiBatch == 1) {
            attenMaskBatchOffset = (uint64_t)sIdx * (uint64_t)constInfo.maskKVsSize * (uint64_t)constInfo.maskQsSize;
        }
        runParam.attenMaskCoreOffset = (uint64_t)(sOuterOffset + runParam.queryLeftPaddingSize) * \
            (uint64_t)constInfo.maskKVsSize + (uint64_t)runParam.kvLeftPaddingSize + attenMaskBatchOffset;
    }
}

TEMPLATE_INTF
__aicore__ inline uint64_t ComputeAttenMaskOffset(RunParamStr<isInfer> &runParam, const ConstInfo<isInfer> &constInfo,
    int64_t sInnerOffsetDataSize)
{
    uint64_t attenMaskOffset = 0;
    if (constInfo.compressMode == static_cast<uint8_t>(AttenMaskCompressMode::NO_COMPRESS_MODE)) {
        attenMaskOffset = runParam.attenMaskCoreOffset + (uint64_t)sInnerOffsetDataSize;
        return attenMaskOffset;
    }

    int64_t delta = 0;
    if (constInfo.compressMode == static_cast<uint8_t>(AttenMaskCompressMode::LEFT_UP_CAUSAL_MODE)) {
        delta = runParam.sOuterOffset - sInnerOffsetDataSize + constInfo.nextTokens;
    } else { // RIGHT_DOWN_CAUSAL_MODE and BAND_MODE
        if constexpr (!IFA_MLA) {
            delta = runParam.sOuterOffset - sInnerOffsetDataSize + runParam.nextTokensPerBatch;
        } else {
            if constexpr (layout == LayOutTypeEnum::LAYOUT_BNSD) { // mla BNSD场景下要用到souter方向全部行的mask，souter方向不做偏移
                delta = runParam.nextTokensOfMlaPerBatch - sInnerOffsetDataSize;
            } else {
                delta = runParam.sOuterOffset / constInfo.gSize - sInnerOffsetDataSize +
                    runParam.nextTokensOfMlaPerBatch;
            }
        }
    }

    if (delta < 0) {
        attenMaskOffset = (static_cast<int64_t>(static_cast<uint32_t>(s1TemplateType) >> 1U)) + delta > 0 ?
            (-delta) : (static_cast<uint64_t>(static_cast<uint32_t>(s1TemplateType) >> 1U));
    } else {
        attenMaskOffset = ((static_cast<int64_t>(s2TemplateType) - delta) > 0 ?
            delta : static_cast<uint64_t>(s2TemplateType)) * constInfo.maskKVsSize;
    }
    return attenMaskOffset;
}

TEMPLATE_INTF
__aicore__ inline uint64_t ComputeAttenMaskOffsetPre(RunParamStr<isInfer> &runParam, const ConstInfo<isInfer> &constInfo,
    int64_t sInnerOffsetDataSize)
{
    if (constInfo.compressMode != static_cast<uint8_t>(AttenMaskCompressMode::BAND_MODE)) {
        return 0;
    }
    uint64_t attenMaskOffsetPre = 0;
    int64_t delta = runParam.sOuterOffset - sInnerOffsetDataSize - runParam.preTokensPerBatch - 1;
    if (delta < 0) {
        attenMaskOffsetPre = ((static_cast<int64_t>(static_cast<uint32_t>(s1TemplateType) >> 1U)) + delta) > 0 ?
            (-delta) : (static_cast<uint64_t>(static_cast<uint32_t>(s1TemplateType) >> 1U));
    } else {
        attenMaskOffsetPre = ((static_cast<int64_t>(s2TemplateType) - delta) > 0 ?
            delta : (static_cast<uint32_t>(s2TemplateType))) * constInfo.maskKVsSize;
    }
    return attenMaskOffsetPre;
}

TEMPLATE_INTF
__aicore__ inline void CalPseShiftCoreOffset(RunParamStr<isInfer> &runParam, const ConstInfo<isInfer> &constInfo,
    int32_t sIdx, int64_t sOuterOffset, PseInfo& pseInfo)
{
    uint64_t pseShiftBatchOffset = 0;
    if (constInfo.isGqa) {
        // 是否为多batch
        if (pseInfo.pseBSize != 1) {
            pseShiftBatchOffset = (uint64_t)sIdx * (uint64_t)constInfo.n2Size * (uint64_t)constInfo.gSize *
                (uint64_t)pseInfo.pseS1Size * (uint64_t)pseInfo.pseS2Size;
        }
        // 多个N
        runParam.pseShiftCoreOffset = pseShiftBatchOffset + (uint64_t)runParam.n2oIdx * (uint64_t)constInfo.gSize *
            (uint64_t)pseInfo.pseS1Size * (uint64_t)pseInfo.pseS2Size +
            (uint64_t)(sOuterOffset + runParam.queryLeftPaddingSize) * (uint64_t)pseInfo.pseS2Size +
            (uint64_t)runParam.kvLeftPaddingSize;
    } else {
        // 是否为多batch
        if (pseInfo.pseBSize != 1) {
            pseShiftBatchOffset = (uint64_t)sIdx * (uint64_t)constInfo.n2Size *
                (uint64_t)pseInfo.pseS1Size * (uint64_t)pseInfo.pseS2Size;
        }
        // 多个N
        runParam.pseShiftCoreOffset = pseShiftBatchOffset + (uint64_t)runParam.n2oIdx *
            (uint64_t)pseInfo.pseS1Size * (uint64_t)pseInfo.pseS2Size +
            (uint64_t)(sOuterOffset + runParam.queryLeftPaddingSize) * (uint64_t)pseInfo.pseS2Size +
            (uint64_t)runParam.kvLeftPaddingSize;
    }
}

TEMPLATE_INTF
__aicore__ inline uint64_t ComputePseShiftOffset(RunParamStr<isInfer> &runParam, int64_t sInnerOffsetDataSize)
{
    return (runParam.pseShiftCoreOffset + (uint64_t)sInnerOffsetDataSize);
}

#endif  // INFER_FLASH_ATTENTION_SPARSE_H