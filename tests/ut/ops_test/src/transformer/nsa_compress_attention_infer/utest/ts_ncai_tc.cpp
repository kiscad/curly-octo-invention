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
 * \file ts_nsag_param_tc.cpp
 * \brief nsa compress attention infer 用例.
 */

#include "ts_ncai.h"

using Tensor = ops::adv::tests::utils::Tensor;

TEST_F(Ts_ncaInfer, case_nsa_compress_attention_infer_0)
{
    constexpr uint32_t CASE1_B = 20;
    constexpr uint32_t CASE1_S2 = 4096;
    constexpr uint32_t CASE1_NUMHEADS = 64;
    constexpr uint32_t CASE1_NUMKVHEADS = 4;
    constexpr uint32_t CASE1_SELECTBLOCKSIZE = 64;
    constexpr uint32_t CASE1_SELECTBLOCKCOUNT = 16;
    constexpr uint32_t CASE1_COMPRESSBLOCKSIZE = 32;
    constexpr uint32_t CASE1_COMPRESSSTRIDE = 16;
    constexpr uint32_t CASE1_PAGEBLOCKSIZE = 128;
    constexpr uint32_t CASE1_MTILINGBLOCKDIM = 24;

    ncaInferCase cs;
    /* 设置参数 */
    cs.mParam.B = CASE1_B;
    cs.mParam.S1 = 0;
    cs.mParam.S2 = CASE1_S2;
    cs.mParam.N1 = 0;
    cs.mParam.G = 0;
    cs.mParam.D = 0;
    cs.mParam.N2 = 0;
    
    // attr
    cs.mParam.numHeads = CASE1_NUMHEADS;
    cs.mParam.numKeyValueHeads = CASE1_NUMKVHEADS;
    cs.mParam.selectBlockSize = CASE1_SELECTBLOCKSIZE;
    cs.mParam.selectBlockCount = CASE1_SELECTBLOCKCOUNT;
    cs.mParam.compressBlockSize = CASE1_COMPRESSBLOCKSIZE;
    cs.mParam.compressStride = CASE1_COMPRESSSTRIDE;
    cs.mParam.scaleValue = 1.0;
    cs.mParam.layoutOptional = "TND";
    cs.mParam.pageBlockSize = CASE1_PAGEBLOCKSIZE;
    cs.mParam.sparseMode = 0;

    cs.mOpInfo.mExp.mTilingBlockDim = CASE1_MTILINGBLOCKDIM; // expected block dim
    cs.mOpInfo.mCtr.mRunTiling = true;
    cs.mOpInfo.mCtr.mRunKernel = true;
    ASSERT_TRUE(cs.Init());
    ASSERT_TRUE(cs.Run());
}