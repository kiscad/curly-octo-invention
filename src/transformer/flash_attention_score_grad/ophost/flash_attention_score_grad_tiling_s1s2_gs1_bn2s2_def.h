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
 * \file flash_attention_score_grad_tiling_s1s2_gs1_bn2s2_def.h
 * \brief
 */

#pragma once

#include <cstdint>
#include <register/tilingdata_base.h>
#include <tiling/tiling_api.h>

namespace optiling {

/////////////////////////////////////////////////////////////////////////
// S1S2_BNGS1S2
/////////////////////////////////////////////////////////////////////////
BEGIN_TILING_DATA_DEF(FlashAttentionScoreGradS1S2GS1BN2S2BaseParams)
TILING_DATA_FIELD_DEF(int64_t, b);
TILING_DATA_FIELD_DEF(int64_t, n2);
TILING_DATA_FIELD_DEF(int64_t, g);
TILING_DATA_FIELD_DEF(int64_t, s1);
TILING_DATA_FIELD_DEF(int64_t, s2);
TILING_DATA_FIELD_DEF(int64_t, d);
TILING_DATA_FIELD_DEF(float, scaleValue);
TILING_DATA_FIELD_DEF(float, keepProb);
TILING_DATA_FIELD_DEF(int64_t, s1Token);  // pre_tokens
TILING_DATA_FIELD_DEF(int64_t, s2Token);  // next_tokens
TILING_DATA_FIELD_DEF(uint32_t, sparseMode);
TILING_DATA_FIELD_DEF(uint32_t, isSparse);
TILING_DATA_FIELD_DEF(int64_t, attenMaskS2Size);
TILING_DATA_FIELD_DEF(uint32_t, coreNum);
TILING_DATA_FIELD_DEF(uint32_t, attenMaskCompressMode);
TILING_DATA_FIELD_DEF(int64_t, qStartIdx);
TILING_DATA_FIELD_DEF(int64_t, kvStartIdx);
TILING_DATA_FIELD_DEF(int64_t, pseAlibiBaseS1);
TILING_DATA_FIELD_DEF(int64_t, pseAlibiBaseS2);
TILING_DATA_FIELD_DEF(uint32_t, pseType);
TILING_DATA_FIELD_DEF(uint32_t, pseOptional);
TILING_DATA_FIELD_DEF(uint32_t, pseShapeType);
TILING_DATA_FIELD_DEF(uint32_t, pseDtype);
TILING_DATA_FIELD_DEF(uint32_t, attenMaskOptional);
TILING_DATA_FIELD_DEF(uint32_t, attenMaskDtype);
TILING_DATA_FIELD_DEF(uint32_t, attenMaskShapeType);
TILING_DATA_FIELD_DEF(uint32_t, pad);
TILING_DATA_FIELD_DEF(uint32_t, vg1Nums);
TILING_DATA_FIELD_DEF(uint32_t, vg2Nums);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGradS1S2GS1BN2S2BaseParamsOp, FlashAttentionScoreGradS1S2GS1BN2S2BaseParams)

BEGIN_TILING_DATA_DEF(FlashAttentionScoreGradS1S2GS1BN2S2SplitCoreParams)
TILING_DATA_FIELD_DEF(int64_t, s1Outer);
TILING_DATA_FIELD_DEF(uint32_t, s1CvInner);
TILING_DATA_FIELD_DEF(uint32_t, s1CvTail);
TILING_DATA_FIELD_DEF(int64_t, s2Outer);
TILING_DATA_FIELD_DEF(uint32_t, s2CvInner);
TILING_DATA_FIELD_DEF(uint32_t, s2CvTail);
TILING_DATA_FIELD_DEF(uint32_t, sfmgdOuter);
TILING_DATA_FIELD_DEF(uint32_t, sfmgdFactor);
TILING_DATA_FIELD_DEF(uint32_t, sfmgdTail);
TILING_DATA_FIELD_DEF(int64_t, bandIdx);
TILING_DATA_FIELD_DEF(int64_t, maxLoopInVg2);
TILING_DATA_FIELD_DEF(uint32_t, needClearDkDv);
TILING_DATA_FIELD_DEF(int64_t, initKvCoreNum);
TILING_DATA_FIELD_DEF(int64_t, initKvFactor);
TILING_DATA_FIELD_DEF(int64_t, initKvFactorTail);
TILING_DATA_FIELD_DEF(int64_t, initQCoreNum);
TILING_DATA_FIELD_DEF(int64_t, initQFactor);
TILING_DATA_FIELD_DEF(int64_t, initQFactorTail);
END_TILING_DATA_DEF;
// 固定写法不能换行，会失败
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGradS1S2GS1BN2S2SplitCoreParamsOp, FlashAttentionScoreGradS1S2GS1BN2S2SplitCoreParams)

BEGIN_TILING_DATA_DEF(FAGS1S2GS1BN2S2BlockNumListParams)
TILING_DATA_FIELD_DEF_ARR(int64_t, 8, blockStarts);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(FAGS1S2GS1BN2S2BlockNumListParamsOp, FAGS1S2GS1BN2S2BlockNumListParams)

BEGIN_TILING_DATA_DEF(FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2)
TILING_DATA_FIELD_DEF_STRUCT(FlashAttentionScoreGradS1S2GS1BN2S2BaseParams, s1s2BNGS1S2BaseParams);
TILING_DATA_FIELD_DEF_STRUCT(FlashAttentionScoreGradS1S2GS1BN2S2SplitCoreParams, s1s2BNGS1S2SplitCoreParams);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mm1TilingData);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mm2TilingData);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mm3TilingData);
TILING_DATA_FIELD_DEF_STRUCT(SoftMaxTiling, softmaxTilingData);
TILING_DATA_FIELD_DEF_STRUCT(SoftMaxTiling, softmaxGradTilingData);
TILING_DATA_FIELD_DEF_STRUCT(FAGS1S2GS1BN2S2BlockNumListParams, s1s2BNGS1S2BlockNumList);
TILING_DATA_FIELD_DEF_STRUCT(PreParams, preTilingData);
TILING_DATA_FIELD_DEF_STRUCT(PreSfmgParams, preSfmgTilingData);
END_TILING_DATA_DEF;
// 固定写法不能换行，会失败
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGrad_10000000100000032434, FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2)
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGrad_10000000100000033434, FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2)
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGrad_10000000100111033434, FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2)
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGrad_10000000100111032434, FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2)
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGrad_10000000100011033434, FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2)
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGrad_10000000100011032434, FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2)
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGrad_10000000100101033434, FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2)
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGrad_10000000100101032434, FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2)
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGrad_10000000100001033434, FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2)
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGrad_10000000100001032434, FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2)
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGrad_10000000100110033434, FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2)
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGrad_10000000100110032434, FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2)
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGrad_10000000100010033434, FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2)
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGrad_10000000100010032434, FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2)
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGrad_10000000100100033434, FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2)
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGrad_10000000100100032434, FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2)
REGISTER_TILING_DATA_CLASS(FlashAttentionScoreGrad_10000000100111001434, FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2)
}  // namespace optiling
