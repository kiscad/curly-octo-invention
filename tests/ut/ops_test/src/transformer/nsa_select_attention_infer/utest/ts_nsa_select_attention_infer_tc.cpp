/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file ts_nsa_select_attention_infer_tc.cpp
 * \brief NsaSelectAttentionInfer用例.
 */

#include "ts_nsa_select_attention_infer.h"

NsaSelectAttentionInferCase InitNormalCase(int64_t batchSize, int64_t qSeqSize, int64_t headSize, int64_t headDim,
                                int64_t maxBlockNumPerBatch, int64_t blockSize, int64_t seqSize, int64_t headDimV,
                                int64_t headSizeV, int64_t selectedBlockSize, int64_t selectedBlockCount, int64_t sparseMode, float scaleValue,
                                std::string inputLayout, ge::DataType optionalDataType, std::vector<int64_t> actKvSeqLens,
                                ge::graphStatus result, int64_t tilingKey)
{
NsaSelectAttentionInferCase cs;
    cs.mParam = {batchSize, qSeqSize, headSize, headDim, maxBlockNumPerBatch, blockSize, seqSize, headDimV, headSizeV,
                selectedBlockSize, selectedBlockCount, sparseMode, scaleValue, inputLayout, optionalDataType, actKvSeqLens};
    if (result == ge::GRAPH_SUCCESS) {
        cs.mOpInfo.mExp.mTilingKey = tilingKey;
        cs.mOpInfo.mCtr.mRunTiling = true;
        cs.mOpInfo.mCtr.mRunKernel = true;
    } else {
        cs.mOpInfo.mExp.mSuccess = false;
        cs.mOpInfo.mCtr.mRunTiling = true;
        cs.mOpInfo.mCtr.mRunKernel = false;
    }
    cs.Init();
    return cs;
}
void InitAndRunNormalCase(int64_t batchSize, int64_t qSeqSize, int64_t headSize, int64_t headDim,
                        int64_t maxBlockNumPerBatch, int64_t blockSize, int64_t seqSize, int64_t headDimV,
                        int64_t headSizeV, int64_t selectedBlockSize, int64_t selectedBlockCount, int64_t sparseMode, float scaleValue,
                        std::string inputLayout, ge::DataType optionalDataType, std::vector<int64_t> actKvSeqLens,
                        ge::graphStatus result, int64_t tilingKey)
{  
    NsaSelectAttentionInferCase cs = InitNormalCase(batchSize, qSeqSize, headSize, headDim,
        maxBlockNumPerBatch, blockSize, seqSize, headDimV, headSizeV, selectedBlockSize, selectedBlockCount, sparseMode, scaleValue,
        inputLayout, optionalDataType, actKvSeqLens, result, tilingKey);
    if (result == ge::GRAPH_SUCCESS) {
        ASSERT_TRUE(cs.Run());
    } else {
        ASSERT_FALSE(cs.Run());
    }
}

TEST_F(Ts_NsaSelectAttentionInfer, nsa_select_attention_infer_base_bsnd_single_batch_fp16)
{   
std::vector<int64_t> kvSeqlenData(1, 256);
InitAndRunNormalCase(1, 1, 1, 192, 2, 128, 256, 128, 1, 272, 1, 0, 1.0f, "BSND",  ge::DT_FLOAT16, {256},
                        ge::GRAPH_SUCCESS, 0);
}

TEST_F(Ts_NsaSelectAttentionInfer, nsa_select_attention_infer_base_basnd_multi_batch_fp16)
{   
std::vector<int64_t> kvSeqlenData(30, 256);
InitAndRunNormalCase(30, 1, 1, 192, 2, 128, 256, 128, 1, 128, 2, 0, 1.0f, "BSND",  ge::DT_FLOAT16, kvSeqlenData,
                        ge::GRAPH_SUCCESS, 0);
}

TEST_F(Ts_NsaSelectAttentionInfer, nsa_select_attention_infer_base_basnd_multi_batch_bf16)
{   
std::vector<int64_t> kvSeqlenData(30, 256);
InitAndRunNormalCase(30, 1, 1, 192, 2, 128, 256, 128, 1, 128, 2, 0, 1.0f, "BSND",  ge::DT_BF16, kvSeqlenData,
                        ge::GRAPH_SUCCESS, 0);
}

TEST_F(Ts_NsaSelectAttentionInfer, nsa_select_attention_infer_base_bsh_single_batch_fp16)
{   
std::vector<int64_t> kvSeqlenData(1, 256);
InitAndRunNormalCase(1, 1, 1, 192, 2, 128, 256, 128, 1, 272, 1, 0, 1.0f, "BSH",  ge::DT_FLOAT16, {256},
                        ge::GRAPH_SUCCESS, 0);
}

TEST_F(Ts_NsaSelectAttentionInfer, nsa_select_attention_infer_base_bsh_multi_batch_bf16)
{   
std::vector<int64_t> kvSeqlenData(30, 256);
InitAndRunNormalCase(30, 1, 1, 192, 2, 128, 256, 128, 1, 128, 2, 0, 1.0f, "BSH",  ge::DT_BF16, kvSeqlenData,
                        ge::GRAPH_SUCCESS, 0);
}