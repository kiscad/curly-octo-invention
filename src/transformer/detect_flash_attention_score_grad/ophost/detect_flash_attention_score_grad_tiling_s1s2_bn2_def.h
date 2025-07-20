/**
 * Copyright (c) 2023-2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file detect_flash_attention_score_grad_tiling_s1s2_bn2_def.h
 * \brief
 */

#pragma once

#include <cstdint>
#include <register/tilingdata_base.h>
#include <tiling/tiling_api.h>

namespace optiling {

BEGIN_TILING_DATA_DEF(DetectFlashAttentionScoreGradBaseParamsS1s2Bn2)
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, formerCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, formerCoreProcessNNum);
TILING_DATA_FIELD_DEF(uint32_t, remainCoreProcessNNum);
TILING_DATA_FIELD_DEF(int64_t, B);
TILING_DATA_FIELD_DEF(int64_t, N2);
TILING_DATA_FIELD_DEF(int64_t, S1);
TILING_DATA_FIELD_DEF(int64_t, S2);
TILING_DATA_FIELD_DEF(int64_t, G);
TILING_DATA_FIELD_DEF(int64_t, D);
TILING_DATA_FIELD_DEF(float, scaleValue);
TILING_DATA_FIELD_DEF(float, keepProb);
TILING_DATA_FIELD_DEF(uint32_t, layout);
TILING_DATA_FIELD_DEF(int64_t, preTokens);
TILING_DATA_FIELD_DEF(int64_t, nextTokens);
TILING_DATA_FIELD_DEF(uint32_t, isSparse);
TILING_DATA_FIELD_DEF(uint32_t, maskDataType);
TILING_DATA_FIELD_DEF(uint32_t, maskShapeType);
TILING_DATA_FIELD_DEF(uint32_t, pseShapeType);
TILING_DATA_FIELD_DEF(uint32_t, pseType);
TILING_DATA_FIELD_DEF(uint32_t, resv1);
TILING_DATA_FIELD_DEF(int64_t, qStartIdx);
TILING_DATA_FIELD_DEF(int64_t, kvStartIdx);
TILING_DATA_FIELD_DEF(int64_t, pseAlibiBaseS1);
TILING_DATA_FIELD_DEF(int64_t, pseAlibiBaseS2);
TILING_DATA_FIELD_DEF(uint32_t, bandIdx);
TILING_DATA_FIELD_DEF(uint32_t, existAttenMask);
TILING_DATA_FIELD_DEF(uint32_t, attenMaskCompressMode);
TILING_DATA_FIELD_DEF(uint32_t, attenMaskS2Size);
TILING_DATA_FIELD_DEF(uint32_t, inputBufferLen);
TILING_DATA_FIELD_DEF(uint32_t, helpBufferLen);
// singleM * singleN * typeSize
TILING_DATA_FIELD_DEF(uint32_t, mm1WorkspaceLen);
TILING_DATA_FIELD_DEF(uint32_t, mm2WorkspaceLen);
// singleM * singleN * typeSize * 2
TILING_DATA_FIELD_DEF(uint32_t, mm4InputWorkspaceLen);
TILING_DATA_FIELD_DEF(uint32_t, mm3InputWorkspaceLen);
TILING_DATA_FIELD_DEF(uint32_t, sparseMode);
TILING_DATA_FIELD_DEF(uint32_t, castUsedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, dqWorkspaceLen);
TILING_DATA_FIELD_DEF(int64_t, dkWorkspaceLen);
TILING_DATA_FIELD_DEF(int64_t, dvWorkspaceLen);
TILING_DATA_FIELD_DEF(int64_t, dropoutWorkspaceLen);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(DetectFlashAttentionScoreGradBaseParamsS1s2Bn2Op, DetectFlashAttentionScoreGradBaseParamsS1s2Bn2)

BEGIN_TILING_DATA_DEF(DetectFlashAttentionScoreGradSplitCoreParamsS1s2Bn2)
TILING_DATA_FIELD_DEF(uint32_t, baseM);
TILING_DATA_FIELD_DEF(uint32_t, baseN);
TILING_DATA_FIELD_DEF(uint32_t, singleN);
TILING_DATA_FIELD_DEF(uint32_t, singleM);
TILING_DATA_FIELD_DEF(uint32_t, s1OuterOuter);
TILING_DATA_FIELD_DEF(uint32_t, s2OuterOuter);
TILING_DATA_FIELD_DEF(uint32_t, dInner);
TILING_DATA_FIELD_DEF(uint32_t, SFTBaseM);
TILING_DATA_FIELD_DEF(uint32_t, SFTSingleM);
TILING_DATA_FIELD_DEF(uint32_t, placeholderX2);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(DetectFlashAttentionScoreGradSplitCoreParamsS1s2Bn2Op, DetectFlashAttentionScoreGradSplitCoreParamsS1s2Bn2)

BEGIN_TILING_DATA_DEF(DetectFlashAttentionScoreGradCastParams)
TILING_DATA_FIELD_DEF(int64_t, dqWorkspaceLen);
TILING_DATA_FIELD_DEF(int64_t, dkWorkspaceLen);
TILING_DATA_FIELD_DEF(int64_t, dvWorkspaceLen);
TILING_DATA_FIELD_DEF(uint32_t, inputBufferLen);
TILING_DATA_FIELD_DEF(uint32_t, outputBufferLen);
TILING_DATA_FIELD_DEF(uint32_t, singleUBProcessNum);
TILING_DATA_FIELD_DEF(uint32_t, dqSingleCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, dkvSingleCoreNum);
TILING_DATA_FIELD_DEF(uint32_t, dqTailCoreLoop);
TILING_DATA_FIELD_DEF(uint32_t, kvTailCoreLoop);
TILING_DATA_FIELD_DEF(uint32_t, dqSingleCoreLoop);
TILING_DATA_FIELD_DEF(uint32_t, kvSingleCoreLoop);
TILING_DATA_FIELD_DEF(uint32_t, dqTailCoreLastLoopNum);
TILING_DATA_FIELD_DEF(uint32_t, kvTailCoreLastLoopNum);
TILING_DATA_FIELD_DEF(uint32_t, dqLastLoopNum);
TILING_DATA_FIELD_DEF(uint32_t, kvLastLoopNum);
TILING_DATA_FIELD_DEF(uint32_t, placeholder);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(DetectFlashAttentionScoreGradCastParamsOp, DetectFlashAttentionScoreGradCastParams)

BEGIN_TILING_DATA_DEF(DetectFlashAttentionScoreGradDeterministicTndSplitCoreS1s2Bn2)
TILING_DATA_FIELD_DEF_ARR(int64_t, 50, bN2idxStarts);
TILING_DATA_FIELD_DEF_ARR(int64_t, 50, bN2idxEnds);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(DetectFlashAttentionScoreGradDeterministicTndSplitCoreS1s2Bn2Op, DetectFlashAttentionScoreGradDeterministicTndSplitCoreS1s2Bn2)

BEGIN_TILING_DATA_DEF(DetectFlashAttentionScoreGradTilingDataS1s2Bn2)
TILING_DATA_FIELD_DEF_STRUCT(DetectFlashAttentionScoreGradBaseParamsS1s2Bn2, opInfo);
TILING_DATA_FIELD_DEF_STRUCT(DetectFlashAttentionScoreGradSplitCoreParamsS1s2Bn2, splitCoreParams);
TILING_DATA_FIELD_DEF_STRUCT(DetectFlashAttentionScoreGradPreParams, preTilingData);
TILING_DATA_FIELD_DEF_STRUCT(DetectFlashAttentionScoreGradPostParams, postTilingData);
TILING_DATA_FIELD_DEF_STRUCT(DetectFlashAttentionScoreGradDeterministicTndSplitCoreS1s2Bn2, tndSplitCoreParams);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mm1TilingData);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mm31TilingData);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mm4TilingData);
TILING_DATA_FIELD_DEF_STRUCT(SoftMaxTiling, softmaxTilingData);
TILING_DATA_FIELD_DEF_STRUCT(SoftMaxTiling, softmaxGradTilingData);
END_TILING_DATA_DEF;
// Total Tiling Key: 256
// FLOAT16
// BSND
// drop_out_cfg(0, 1), atten_mask_cfg(0, 1), pse_cfg(0, 1)

// mmOutFormat(ND: 0, NZ: 1), mm_config(NULL: 0, NORMAL: 1, MDL: 2)

REGISTER_TILING_DATA_CLASS(DetectFlashAttentionScoreGrad_10000000000010000134, DetectFlashAttentionScoreGradTilingDataS1s2Bn2)

// End BSND

// BFLOAT16
// BSND
// drop_out_cfg(0, 1), atten_mask_cfg(0, 1), pse_cfg(0, 1)

// mmOutFormat(ND: 0, NZ: 1), mm_config(NULL: 0, NORMAL: 1, MDL: 2)
REGISTER_TILING_DATA_CLASS(DetectFlashAttentionScoreGrad_10000000000010002134, DetectFlashAttentionScoreGradTilingDataS1s2Bn2)
// End BSND
// End BFLOAT16

// FP32
// BSND
// drop_out_cfg(0, 1), atten_mask_cfg(0, 1), pse_cfg(0, 1)

// mmOutFormat(ND: 0, NZ: 1), mm_config(NULL: 0, NORMAL: 1, MDL: 2)
REGISTER_TILING_DATA_CLASS(DetectFlashAttentionScoreGrad_10000000000000001134, DetectFlashAttentionScoreGradTilingDataS1s2Bn2)
// End BSND
// End FP32
} // namespace optiling