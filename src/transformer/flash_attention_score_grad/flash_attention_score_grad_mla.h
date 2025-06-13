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
 * \file flash_attention_score_grad_mla.h
 * \brief
 */

#ifndef _FLASH_ATTENTION_SCORE_GRAD_MLA_H_
#define _FLASH_ATTENTION_SCORE_GRAD_MLA_H_

#include "kernel_operator.h"
#include "common_header.h"
#include "cubeAddrNew.h"
#include "vectorAddrNew.h"
#include "cube_op.h"
#include "vec_pre.h"
#include "vec_sfmg.h"
#include "vec_op.h"
#include "vec_post.h"

template <typename IN_TYPE, class TILING_TYPE> class FlashAttentionScoreGradMla {
public:
    __aicore__ inline FlashAttentionScoreGradMla(){};
    __aicore__ inline void Init(GM_ADDR actual_seq_qlen, GM_ADDR actual_seq_kvlen, const TILING_TYPE *tilingData);
    __aicore__ inline void Process(GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR dy, GM_ADDR atten_mask,
                                   GM_ADDR softmax_max, GM_ADDR softmax_sum, GM_ADDR attention_in, GM_ADDR dq,
                                   GM_ADDR dk, GM_ADDR dv, GM_ADDR user, const TILING_TYPE *tilingData);

protected:
    int64_t batch;
    int64_t headNum;
    int64_t headDim;
    int64_t coreNum;
    int64_t mixCoreNum;
    struct CubeAddrInfo cubeAddrInfo[2];
    struct VecAddrInfo vecAddrInfo;
    GM_ADDR actual_seq_qlen_addr;
    GM_ADDR actual_seq_kvlen_addr;
};

template <typename IN_TYPE, class TILING_TYPE>
__aicore__ inline void FlashAttentionScoreGradMla<IN_TYPE, TILING_TYPE>::Init(GM_ADDR actual_seq_qlen,
                                                                              GM_ADDR actual_seq_kvlen,
                                                                              const TILING_TYPE *tilingData)
{
    batch = tilingData->mlaTensorTilingData.b;
    headNum = tilingData->mlaTensorTilingData.n2 * tilingData->mlaTensorTilingData.g;
    headDim = tilingData->mlaTensorTilingData.d;
    coreNum = tilingData->mlaTensorTilingData.coreNum;
    mixCoreNum = (coreNum + 1) / 2;
    actual_seq_qlen_addr = actual_seq_qlen;
    actual_seq_kvlen_addr = actual_seq_kvlen;
    if (*(__gm__ int64_t *)actual_seq_qlen == 0) {
        actual_seq_qlen_addr = (__gm__ uint8_t *)((__gm__ int64_t *)actual_seq_qlen_addr + 1);
        actual_seq_kvlen_addr = (__gm__ uint8_t *)((__gm__ int64_t *)actual_seq_kvlen_addr + 1);
        batch--;
    }
}

template <typename IN_TYPE, class TILING_TYPE>
__aicore__ inline void FlashAttentionScoreGradMla<IN_TYPE, TILING_TYPE>::Process(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR dy, GM_ADDR atten_mask, GM_ADDR softmax_max, GM_ADDR softmax_sum,
    GM_ADDR attention_in, GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, GM_ADDR user, const TILING_TYPE *tilingData)
{
    if ASCEND_IS_AIC {
        AscendC::TPipe pipeCube;
        CUBE_OP::CubeOp<IN_TYPE> cubeOp;
        cubeOp.Init(&pipeCube, headNum, tilingData->mlaTensorTilingData.n2, headDim);
        CubeAddrNew cubeaddr;
        cubeaddr.init(batch, headNum, tilingData->mlaTensorTilingData.g, headDim, GetBlockIdx(), actual_seq_qlen_addr,
                      actual_seq_kvlen_addr, mixCoreNum);
        int32_t taskId = 0;
        bool running = true;
        while (running) {
            cubeAddrInfo[taskId % 2].taskId = taskId;
            cubeaddr.addr_mapping(&cubeAddrInfo[taskId % 2]);
            if (cubeAddrInfo[taskId % 2].blockLength > 0) {
                cubeOp.preset_flag();
                cubeOp.cube1_matmul_op(cubeAddrInfo[taskId % 2], (__gm__ IN_TYPE *)query, (__gm__ IN_TYPE *)key,
                                       (__gm__ float *)(user + tilingData->mlaTensorTilingData.mm2WorkspaceOffset));
                cubeOp.cube1_matmul_op(cubeAddrInfo[taskId % 2], (__gm__ IN_TYPE *)dy, (__gm__ IN_TYPE *)value,
                                       (__gm__ float *)(user + tilingData->mlaTensorTilingData.mm1WorkspaceOffset));
                cubeOp.clear_flag();
                AscendC::CrossCoreSetFlag<2, PIPE_FIX>(CUBE2VEC);
            }
            if (taskId > 0 && cubeAddrInfo[(taskId - 1) % 2].blockLength > 0) {
                AscendC::WaitEvent(VEC2CUBE);
                cubeOp.preset_flag();
                cubeOp.cube2_matmul_op(cubeAddrInfo[(taskId - 1) % 2],
                                       (__gm__ IN_TYPE *)(user + tilingData->mlaTensorTilingData.dsWorkspaceOffset),
                                       (__gm__ IN_TYPE *)key,
                                       (__gm__ float *)(user + tilingData->mlaTensorTilingData.dqWorkSpaceOffset));
                cubeOp.clear_flag();
                cubeOp.preset_flag();
                cubeOp.cube3_matmul_op(cubeAddrInfo[(taskId - 1) % 2],
                                       (__gm__ IN_TYPE *)(user + tilingData->mlaTensorTilingData.dsWorkspaceOffset),
                                       (__gm__ IN_TYPE *)query,
                                       (__gm__ float *)(user + tilingData->mlaTensorTilingData.dkWorkSpaceOffset));
                cubeOp.cube3_matmul_op(cubeAddrInfo[(taskId - 1) % 2],
                                       (__gm__ IN_TYPE *)(user + tilingData->mlaTensorTilingData.pWorkspaceOffset),
                                       (__gm__ IN_TYPE *)dy,
                                       (__gm__ float *)(user + tilingData->mlaTensorTilingData.dvWorkSpaceOffset));
                cubeOp.clear_flag();
            }
            if (cubeAddrInfo[taskId % 2].blockLength == 0) {
                running = false;
            }
            taskId++;
        }
        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(CUBE2POST);
    } // end ASCEND_IS_AIC
    if ASCEND_IS_AIV {
        // vec clearOutPutGM
        AscendC::TPipe pipePre;
        VectorInitOuput<TILING_TYPE> op;
        op.Init(&pipePre, dq, dk, dv, user, tilingData);
        op.Process();
        pipePre.Destroy();
        // vec ssoftmaxGrad
        AscendC::TPipe pipeSoftmaxGrad;
        VectorSoftmaxGrad<IN_TYPE, TILING_TYPE> opSoftmaxGrad;
        opSoftmaxGrad.Init(&pipeSoftmaxGrad, dy, attention_in, actual_seq_qlen_addr, user, batch, tilingData);
        opSoftmaxGrad.Process();
        pipeSoftmaxGrad.Destroy();
        AscendC::SyncAll();

        // vector process
        AscendC::TPipe pipeVec;
        VectorOp<IN_TYPE, TILING_TYPE> vecOp;
        vecOp.Init(&pipeVec, softmax_max, softmax_sum, atten_mask, actual_seq_qlen_addr, actual_seq_kvlen_addr, user,
                   batch, tilingData);
        VectorAddrNew address_vector;
        address_vector.init(batch, headNum, tilingData->mlaTensorTilingData.g, headDim, GetBlockIdx() / 2,
                            actual_seq_qlen_addr, actual_seq_kvlen_addr, mixCoreNum);
        int32_t taskId = 0;
        bool running = true;
        while (running) {
            address_vector.addr_mapping(&vecAddrInfo);
            if (vecAddrInfo.blockLength > 0) {
                AscendC::WaitEvent(CUBE2VEC);
                vecAddrInfo.taskId = taskId;
                vecOp.vec_op(vecAddrInfo);
                AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(VEC2CUBE);
            }
            if (vecAddrInfo.blockLength == 0) {
                running = false;
            }
            taskId++;
        }
        pipeVec.Destroy();
        AscendC::WaitEvent(CUBE2POST);
        AscendC::SyncAll();
        // vector post process
        AscendC::TPipe pipePost;
        VectorPost<IN_TYPE, TILING_TYPE> vecPost;
        vecPost.Init(&pipePost, dq, dk, dv, user, tilingData);
        vecPost.Process();
        pipePost.Destroy();
    } // end ASCEND_IS_AIV
}

#endif