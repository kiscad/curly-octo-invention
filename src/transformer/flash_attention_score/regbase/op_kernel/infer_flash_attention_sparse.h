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
#ifndef FA_PROMPT_FLASH_ATTENTION_SPARSE_H
#define FA_PROMPT_FLASH_ATTENTION_SPARSE_H

#include "infer_flash_attention_comm.h"

TEMPLATE_INTF
__aicore__ inline void GetSparseParam(RunParam<isInfer> &runParam, const ConstInfo<isInfer> &constInfo)
{
    runParam.preTokensPerBatch = constInfo.preTokens;
    runParam.nextTokensPerBatch = constInfo.nextTokens;
    if (constInfo.attentionMaskType == AttenMaskCompressMode::RIGHT_DOWN_CAUSAL_BAND_MODE) {
        runParam.preTokensPerBatch = SPARSE_MODE_INT_MAX;
        if constexpr (!IFA_MLA) {
            runParam.nextTokensPerBatch = runParam.actualSeqLengthKVPerBatch - runParam.actualSeqLengthPerBatch;
        } else if constexpr (layout == LayOutTypeEnum::LAYOUT_BNSD) {
            runParam.nextTokensPerBatch = SPARSE_MODE_INT_MAX;
            runParam.nextTokensOfMlaPerBatch = runParam.actualSeqLengthKVPerBatch - runParam.actualSeqLengthOfMlaPerBatch;
        } else {
            runParam.nextTokensOfMlaPerBatch = runParam.actualSeqLengthKVPerBatch - runParam.actualSeqLengthOfMlaPerBatch;
            runParam.nextTokensPerBatch = runParam.nextTokensOfMlaPerBatch * constInfo.gOfMla;
        }
    }
    if (constInfo.attentionMaskType == AttenMaskCompressMode::BAND_MODE) { // 4 for band mode
        runParam.preTokensPerBatch = constInfo.preTokens - runParam.actualSeqLengthKVPerBatch +
            runParam.actualSeqLengthPerBatch;
        runParam.nextTokensPerBatch = constInfo.nextTokens + runParam.actualSeqLengthKVPerBatch -
            runParam.actualSeqLengthPerBatch;
    }
}

TEMPLATE_INTF 
__aicore__ inline void CalAttenMasktCoreOffset(RunParam<isInfer> &runParam, const ConstInfo<isInfer> &constInfo,
int32_t sIdx, int64_t sOuterOffset)
{
    uint64_t attenMaskBatchOffset = 0;
    // 是否为多batch
    if (constInfo.isGqa) {
        attenMaskBatchOffset = (uint64_t)sIdx * (uint64_t)constInfo.maskKVsSize * (uint64_t)constInfo.maskQsSize;
        runParam.attenMaskCoreOffset = (uint64_t)runParam.kvLeftPaddingSize + attenMaskBatchOffset;
    } else {
        if (constInfo.isMaskMultiBatch != 1) {
            attenMaskBatchOffset = (uint64_t)sIdx * (uint64_t)constInfo.maskKVsSize * (uint64_t)constInfo.maskQsSize;
        }
        runParam.attenMaskCoreOffset = (uint64_t)(sOuterOffset + runParam.queryLeftPaddingSize) * \
            (uint64_t)constInfo.maskKVsSize + (uint64_t)runParam.kvLeftPaddingSize + attenMaskBatchOffset;
    }
}

TEMPLATE_INTF
__aicore__ inline void CalPseShiftCoreOffset(RunParam<isInfer> &runParam, const ConstInfo<isInfer> &constInfo,
int32_t sIdx, int64_t sOuterOffset)
{
    uint64_t pseShiftBatchOffset = 0;
    if (constInfo.isGqa) {
        // 是否为多batch
        if (constInfo.pseBSize != 1) {
            pseShiftBatchOffset = (uint64_t)sIdx * (uint64_t)constInfo.n2Size * (uint64_t)constInfo.gOfMla *
                (uint64_t)constInfo.pseS1Size * (uint64_t)constInfo.pseS2Size;
        }
        // 多个N
        runParam.pseShiftCoreOffset = pseShiftBatchOffset + (uint64_t)runParam.n2oIdx * (uint64_t)constInfo.gOfMla *
            (uint64_t)constInfo.pseS1Size * (uint64_t)constInfo.pseS2Size +
            (uint64_t)(sOuterOffset + runParam.queryLeftPaddingSize) * (uint64_t)constInfo.pseS2Size +
            (uint64_t)runParam.kvLeftPaddingSize;
    } else {
        // 是否为多batch
        if (constInfo.pseBSize != 1) {
            pseShiftBatchOffset = (uint64_t)sIdx * (uint64_t)constInfo.n2Size *
                (uint64_t)constInfo.pseS1Size * (uint64_t)constInfo.pseS2Size;
        }
        // 多个N
        runParam.pseShiftCoreOffset = pseShiftBatchOffset + (uint64_t)runParam.n2oIdx *
            (uint64_t)constInfo.pseS1Size * (uint64_t)constInfo.pseS2Size +
            (uint64_t)(sOuterOffset + runParam.queryLeftPaddingSize) * (uint64_t)constInfo.pseS2Size +
            (uint64_t)runParam.kvLeftPaddingSize;
    }
}

TEMPLATE_INTF
__aicore__ inline uint64_t ComputePseShiftOffset(RunParam<isInfer> &runParam, int64_t sInnerOffsetDataSize)
{
    return (runParam.pseShiftCoreOffset + (uint64_t)sInnerOffsetDataSize);
}

#endif  // PROMPT_FLASH_ATTENTION_SPARSE_H