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
 * \file cube_op.h
 * \brief
 */

#ifndef __CUBEBACKWARD_BAND_OP_H__
#define __CUBEBACKWARD_BAND_OP_H__

#include "kernel_operator.h"
#include "common_header.h"

using namespace AscendC;

namespace CUBE_OP {

constexpr int32_t C0_SIZE = 16;
constexpr int32_t SIZE_16 = 16;
constexpr int32_t SIZE_32 = 32;
constexpr int32_t SIZE_64 = 64;
constexpr int32_t SIZE_128 = 128;
constexpr int32_t SIZE_256 = 256;
constexpr int32_t SIZE_384 = 384;
constexpr int32_t SIZE_ONE_K = 1024;
constexpr int32_t SIZE_LONG_BLOCK = 16384;
constexpr int32_t NUM_2 = 2;
constexpr uint32_t NUM_0 = 0;

using WORKSPACE_DTYPE = float;
using WORKSPACE_DTYPE_DP = float;

template <typename TYPE>
class CubeOp {
public:
    __aicore__ inline CubeOp() {}

    __aicore__ inline void Init(TPipe* pipeIn, uint64_t qHeadNumIn, uint64_t kvHeadNumIn, uint64_t headDimIn,
            uint32_t sparseModeIn);
    
    __aicore__ __inline__ void clear_flag();

    __aicore__ __inline__ void preset_flag();

    __aicore__ inline __attribute__((always_inline)) void cube2_matmul_op_back(const CubeAddrInfo &addrs , __gm__ TYPE* left, __gm__ TYPE* right, __gm__ float* out);

    __aicore__ inline __attribute__((always_inline)) void cube2_matmul_op(const CubeAddrInfo &addrs , __gm__ TYPE* left, __gm__ TYPE* right, __gm__ float* out);

    __aicore__ inline __attribute__((always_inline)) void cube3_matmul_op(const CubeAddrInfo &addrs, __gm__ TYPE* left, __gm__ TYPE* right, __gm__ float* out);

    __aicore__ inline __attribute__((always_inline)) void cube1_matmul_op(const CubeAddrInfo &addrs, __gm__ TYPE* left, __gm__ TYPE* right, __gm__ float* out);

private:
    __aicore__ __inline__ void cube1_base_matmul(LocalTensor<TYPE> *l1_a_tensor, LocalTensor<TYPE>* l1_b_tensor,
        uint64_t gm_out_offset, int32_t ky, int32_t out_put_matrix_line_strid, bool upper_right_flag);

public:
    AsdopsBuffer<ArchType::ASCEND_V220> asdopsBuf;
 
    AscendC::Nd2NzParams commonNd2NzParamsFp32_ {
        1,
        128,
        BASE_BLOCK_LENGTH,
        0,
        BASE_BLOCK_LENGTH,
        BASE_BLOCK_LENGTH,
        1,
        0
    };

    AscendC::MmadParams cube3MadParams {
        BASE_BLOCK_LENGTH,
        BASE_BLOCK_LENGTH,
        BASE_BLOCK_LENGTH,
        3,
        false,
        true
    };

    AscendC::FixpipeParamsV220 cube3FixpipeParamsV220 {
        BASE_BLOCK_LENGTH,
        BASE_BLOCK_LENGTH,
        BASE_BLOCK_LENGTH,
        BASE_BLOCK_LENGTH,
        false
    };

    AscendC::Nd2NzParams commonNd2NzParams {
        1,
        BASE_BLOCK_LENGTH,
        BASE_BLOCK_LENGTH,
        0,
        BASE_BLOCK_LENGTH,
        BASE_BLOCK_LENGTH,
        1,
        0
    };

    AscendC::LoadData2dParams commonLoadData2dParamsTranspose {
        0,
        BASE_BLOCK_LENGTH,
        BASE_BLOCK_LENGTH,
        0,
        0,
        true,
        0
    };

    AscendC::LoadData2dParams commonLoadData2dParamsNoTranspose {
        0,
        BASE_BLOCK_LENGTH,
        BASE_BLOCK_LENGTH,
        0,
        0,
        false,
        0
    };

    AscendC::MmadParams commonMadParams {
        BASE_BLOCK_LENGTH,
        BASE_BLOCK_LENGTH,
        BASE_BLOCK_LENGTH,
        3,
        false,
        true
    };

    AscendC::FixpipeParamsV220 commonFixpipeParamsV220 {
        BASE_BLOCK_LENGTH,
        BASE_BLOCK_LENGTH,
        BASE_BLOCK_LENGTH,
        BASE_BLOCK_LENGTH,
        false
    };

    uint32_t cube1Cnt = 0;
    LocalTensor<TYPE> l1_a_ping_tensor;
    LocalTensor<TYPE> l1_a_pong_tensor;
    LocalTensor<TYPE> l1_b_ping_tensor;
    LocalTensor<TYPE> l1_b_pong_tensor;

    LocalTensor<TYPE> l1_a_ping_tensor_dump;
    LocalTensor<TYPE> l1_a_pong_tensor_dump;
    LocalTensor<TYPE> l1_b_ping_tensor_dump;
    LocalTensor<TYPE> l1_b_pong_tensor_dump;

    GlobalTensor<TYPE> temp_tensor_bf16;
    GlobalTensor<float> temp_tensor_fp32;

    uint32_t ping_pong_flag_l1_a_ = 0;
    uint32_t ping_pong_flag_l1_b_ = 0;

    // L0A L0B
    LocalTensor<TYPE> l0_a_ping_tensor;
    LocalTensor<TYPE> l0_a_pong_tensor;
    LocalTensor<TYPE> l0_b_ping_tensor;
    LocalTensor<TYPE> l0_b_pong_tensor;

    // L0C
    LocalTensor<float> l0_c_ping_tensor;
    LocalTensor<float> l0_c_pong_tensor;

    LocalTensor<float> l0_c_ping_tensor_dump;
    LocalTensor<float> l0_c_pong_tensor_dump;

    uint32_t ping_pong_flag_l0_a_ = 0;
    uint32_t ping_pong_flag_l0_b_ = 0;
    uint32_t ping_pong_flag_l0_c_ = 0;
    uint32_t ping_pong_flag_l0_b_last = 0;
    uint32_t FLAG_SHIFT = 3;

    uint64_t qHeadNum;
    uint64_t kvHeadNum;
    uint64_t headDim;
    uint32_t sparseMode;

    TPipe* pipe;
    TBuf<AscendC::TPosition::A1> L1Buffer;
    TBuf<AscendC::TPosition::CO1> L0CBuffer;

    constexpr static uint32_t BLOCK_WORKSPACE = 16 * 128 * 128;
    uint32_t pingPongIdx = 0;
    uint64_t globalBlockOffset = 0;
};

template <typename TYPE>
__aicore__ __inline__ void CubeOp<TYPE>::preset_flag()
{
    SET_FLAG(MTE1, MTE2, EVENT_ID0);
    SET_FLAG(MTE1, MTE2, EVENT_ID1);
    SET_FLAG(MTE1, MTE2, EVENT_ID2);
    SET_FLAG(MTE1, MTE2, EVENT_ID3);
    SET_FLAG(MTE1, MTE2, EVENT_ID4);
    SET_FLAG(MTE1, MTE2, EVENT_ID5);

    SET_FLAG(M, MTE1, EVENT_ID3);
    SET_FLAG(M, MTE1, EVENT_ID4);
    SET_FLAG(M, MTE1, EVENT_ID5);
    SET_FLAG(M, MTE1, EVENT_ID6);
}

template <typename TYPE>
__aicore__ __inline__ void CubeOp<TYPE>::clear_flag()
{
    WAIT_FLAG(MTE1, MTE2, EVENT_ID0);
    WAIT_FLAG(MTE1, MTE2, EVENT_ID1);
    WAIT_FLAG(MTE1, MTE2, EVENT_ID2);
    WAIT_FLAG(MTE1, MTE2, EVENT_ID3);
    WAIT_FLAG(MTE1, MTE2, EVENT_ID4);
    WAIT_FLAG(MTE1, MTE2, EVENT_ID5);

    WAIT_FLAG(M, MTE1, EVENT_ID3);
    WAIT_FLAG(M, MTE1, EVENT_ID4);
    WAIT_FLAG(M, MTE1, EVENT_ID5);
    WAIT_FLAG(M, MTE1, EVENT_ID6);
}

template <typename TYPE>
__aicore__ inline __attribute__((always_inline)) void CubeOp<TYPE>::cube3_matmul_op(const CubeAddrInfo &addrs, __gm__ TYPE* left, __gm__ TYPE* right, __gm__ float* out)
{
    pingPongIdx = addrs.taskId % 2;
    globalBlockOffset =  GetBlockIdx() * BLOCK_WORKSPACE * 2 + pingPongIdx * BLOCK_WORKSPACE;

    for (uint32_t i = 0; i < addrs.blockLength; ++i) {
        ping_pong_flag_l0_b_ = 0;
        ping_pong_flag_l0_b_last = 0;
        int32_t skip_num = 0;
        auto &shapeInfo = addrs.addrInfo[i];

        // left matrix is (kx, ky)
        // right matrix is (ky, headDim)
        int32_t kn = shapeInfo.kx;
        int32_t km = shapeInfo.ky;
        int32_t lineStride = shapeInfo.lineStride;

        int32_t l1_m_size = km;
        int32_t l1_n_size = kn;
        int32_t l1_k_size = headDim;

        int32_t l1_m_size_align = RoundUp(l1_m_size, C0_SIZE);
        int32_t l1_n_size_align = RoundUp(l1_n_size, C0_SIZE);
        int32_t l1_m_block_size_tail = (l1_m_size % 128) == 0 ? 128 : (l1_m_size % 128);
        int32_t l1_n_block_size_tail = (l1_n_size % 128) == 0 ? 128 : (l1_n_size % 128);
        int32_t l1_m_block_size_align_tail = (l1_m_size_align % 128) == 0 ? 128 : (l1_m_size_align % 128);
        int32_t l1_n_block_size_align_tail = (l1_n_size_align % 128) == 0 ? 128 : (l1_n_size_align % 128);

        int32_t m_loop = CeilDiv(km, SIZE_128);
        int32_t n_loop = CeilDiv(kn, SIZE_128);

        __gm__ TYPE* gm_a = left + (shapeInfo.out + globalBlockOffset);
        __gm__ TYPE* gm_b = right + shapeInfo.left;
        __gm__ float* gm_out = out + shapeInfo.right;

        uint64_t left_offset = gm_a - (__gm__ TYPE*)0;
        uint64_t right_offset = gm_b - (__gm__ TYPE*)0;
        uint64_t out_offset = gm_out - (__gm__ float*)0;

        bool lowerLeft = !shapeInfo.lowerLeft;
        bool upperRight = !shapeInfo.upperRight;

        LocalTensor<TYPE> *l1_b_buf_tensor = ping_pong_flag_l1_b_ ? &l1_b_pong_tensor : &l1_b_ping_tensor;
        LocalTensor<TYPE> *l1_b_buf_tensor_dump = ping_pong_flag_l1_b_ ? &l1_b_pong_tensor_dump : &l1_b_ping_tensor_dump;

        // move right matrix Q(ky, headDim) from GM to L1B
        WAIT_FLAG(MTE1, MTE2, ping_pong_flag_l1_b_);
        commonNd2NzParams.nValue = l1_m_size;
        commonNd2NzParams.dValue = l1_k_size;
        commonNd2NzParams.dstNzC0Stride = l1_m_size_align;
        commonNd2NzParams.srcDValue = qHeadNum * l1_k_size;
        AscendC::DataCopy((*l1_b_buf_tensor)[0], temp_tensor_bf16[right_offset], commonNd2NzParams);

        SET_FLAG(MTE2, MTE1, ping_pong_flag_l1_b_);
        WAIT_FLAG(MTE2, MTE1, ping_pong_flag_l1_b_);
        
        for (uint32_t n_loop_index = 0; n_loop_index < n_loop; n_loop_index++) {
            if (n_loop_index == 0) {
                // only load once when n_loop_index == 0
                // load right matrix Q(ky, headDim)[m_loop_index] from L1B to L0B
                // TODO flag M -> MTE1 should add event shift
                // ping_pong_flag_l0_b_ will not match both PingPong tensor and PingPong flag
                WAIT_FLAG(M, MTE1, ping_pong_flag_l0_b_last + 2 + FLAG_SHIFT);
                commonLoadData2dParamsTranspose.repeatTimes = 128 / 16;
                commonLoadData2dParamsTranspose.srcStride = l1_m_size_align / 16;
                for (uint32_t m_loop_index = 0; m_loop_index < m_loop; m_loop_index++) {
                    int32_t m_remain = (m_loop_index == m_loop - 1) ? l1_m_block_size_align_tail : 128;
                    int32_t l1_b_buf_offset = (m_loop_index == 0) ? 0 : 128 * 16;
                    int32_t l0_b_buf_offset = (m_loop_index == 0) ? 0 : 128 * 128;
 
                    //         128 / 16, l1_m_size_align / 16, m_remain, l0_b_buf_offset, l1_b_buf_offset);
                    for (int32_t i = 0; i < m_remain / 16; i++) {
                        AscendC::LoadData((l0_b_ping_tensor)[l0_b_buf_offset + i * 128 * 16],
                                        (*l1_b_buf_tensor)[l1_b_buf_offset + i * 16 * 16],
                                        commonLoadData2dParamsTranspose);
                    }
                    SET_FLAG(MTE1, M, ping_pong_flag_l0_b_ + 2);
                    WAIT_FLAG(MTE1, M, ping_pong_flag_l0_b_ + 2);
                    ping_pong_flag_l0_b_ = 1 - ping_pong_flag_l0_b_;
                }
            }

            for (uint32_t m_loop_index = 0; m_loop_index < m_loop; m_loop_index++) {
                LocalTensor<TYPE>* l1_a_buf_tensor = ping_pong_flag_l1_a_ ? &l1_a_pong_tensor : &l1_a_ping_tensor;
                LocalTensor<TYPE>* l0_a_buf_tensor = ping_pong_flag_l0_a_ ? &l0_a_pong_tensor : &l0_a_ping_tensor;
                LocalTensor<TYPE>* l0_b_buf_tensor = m_loop_index ? &l0_b_pong_tensor : &l0_b_ping_tensor;
                LocalTensor<float>* l0_c_buf_tensor = ping_pong_flag_l0_c_ ? &l0_c_pong_tensor : &l0_c_ping_tensor;   

                uint32_t real_m = (m_loop_index == m_loop - 1) ? l1_m_block_size_tail : 128;
                uint32_t real_n = (n_loop_index == n_loop - 1) ? l1_n_block_size_tail : 128;
                uint32_t real_m_align = (m_loop_index == m_loop - 1) ? l1_m_block_size_align_tail : 128;
                uint32_t real_n_align = (n_loop_index == n_loop - 1) ? l1_n_block_size_align_tail : 128;

                bool init_c = (m_loop_index == 0);
                bool out_c = (m_loop_index == (m_loop - 1));
                if (m_loop_index != 0 && n_loop_index == n_loop - 1 && upperRight) {
                    init_c = true;
                }

                bool is_skip = false;
                if (n_loop_index == (n_loop - 1) && m_loop_index == 0 && upperRight)
                {
                    is_skip = true;
                }

                if (n_loop_index == 0 && m_loop_index == (m_loop - 1) && lowerLeft)
                {
                    is_skip = true;
                }

                if (is_skip) {
                    skip_num++;
                }

                WAIT_FLAG(MTE1, MTE2, ping_pong_flag_l1_a_ + 2);
                if (!is_skip) {
                    // load left matrix dS(kx, ky)[n_loop_index, m_loop_index] from GM to L1A
                    commonNd2NzParams.nValue = real_m;
                    commonNd2NzParams.dValue = real_n;
                    commonNd2NzParams.srcDValue = 128;
                    commonNd2NzParams.dstNzC0Stride = (m_loop_index == m_loop - 1) ? l1_m_block_size_align_tail : 128;
                    AscendC::DataCopy(*l1_a_buf_tensor, temp_tensor_bf16[left_offset + (n_loop_index * m_loop + m_loop_index - skip_num) * SIZE_128 * SIZE_128], commonNd2NzParams);
                }

                LocalTensor<TYPE>* l1_a_buf_tensor_dump = ping_pong_flag_l1_a_ ? &l1_a_pong_tensor_dump : &l1_a_ping_tensor_dump;

                SET_FLAG(MTE2, MTE1, ping_pong_flag_l1_a_ + 2);
                WAIT_FLAG(MTE2, MTE1, ping_pong_flag_l1_a_ + 2);

                WAIT_FLAG(M, MTE1, ping_pong_flag_l0_a_ + FLAG_SHIFT);
                if (!is_skip) {
                    // load left matrix dS(kx, ky) from L1A to L0A
                    uint32_t m_c0_loop = (real_m + 15) / 16;
                    uint32_t n_c0_loop = (real_n + 15) / 16;
                    //         m_c0_loop * n_c0_loop, 1, real_m, real_n);
                    commonLoadData2dParamsTranspose.repeatTimes = m_c0_loop * n_c0_loop;
                    commonLoadData2dParamsTranspose.srcStride = 1;
                    AscendC::LoadData((*l0_a_buf_tensor), (*l1_a_buf_tensor), commonLoadData2dParamsTranspose);
                }
                SET_FLAG(MTE1, MTE2, ping_pong_flag_l1_a_ + 2);
                
                SET_FLAG(MTE1, M, ping_pong_flag_l0_a_);
                WAIT_FLAG(MTE1, M, ping_pong_flag_l0_a_);

                if (!is_skip) {
                    // cube3 mad(init/unit_flag depends on m_loop_index and RightFlag)
                    int unit_flag = 0b10;
                    if (out_c) {
                        unit_flag = 0b11;
                    }
                    uint16_t m_modify = (real_n == 1) ? 2 : real_n;
                    commonMadParams.m = m_modify;
                    commonMadParams.n = headDim;
                    commonMadParams.k = real_m;
                    commonMadParams.unitFlag = unit_flag;
                    commonMadParams.cmatrixInitVal = init_c;
                    pipe_barrier(PIPE_M);
                    AscendC::Mmad(
                        *l0_c_buf_tensor,
                        *l0_a_buf_tensor,
                        *l0_b_buf_tensor,
                        commonMadParams
                    );
                }

                LocalTensor<float>* l0_c_buf_tensor_dump = ping_pong_flag_l0_c_ ? &l0_c_pong_tensor_dump : &l0_c_ping_tensor_dump;

                if (out_c && n_loop_index == n_loop - 1) {
                    SET_FLAG(M, MTE1, ping_pong_flag_l0_b_last + 2 + FLAG_SHIFT);
                    ping_pong_flag_l0_b_last = 1 - ping_pong_flag_l0_b_last;
                }
                
                SET_FLAG(M, MTE1, ping_pong_flag_l0_a_ + FLAG_SHIFT);

                if (!is_skip && out_c) {
                    commonFixpipeParamsV220.mSize = real_n;
                    commonFixpipeParamsV220.nSize = headDim;
                    commonFixpipeParamsV220.srcStride = real_n_align;
                    commonFixpipeParamsV220.dstStride = 128 * kvHeadNum;
                    AscendC::SetAtomicType<float>();
                    AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(
                        temp_tensor_fp32[out_offset + n_loop_index * 128 * kvHeadNum * headDim],
                        *l0_c_buf_tensor,
                        commonFixpipeParamsV220
                    );

                    AscendC::SetAtomicNone();
                }
                ping_pong_flag_l1_a_ = 1 - ping_pong_flag_l1_a_;
                ping_pong_flag_l0_a_ = 1 - ping_pong_flag_l0_a_;
            }
            ping_pong_flag_l0_c_ = 1 - ping_pong_flag_l0_c_;
        }
        SET_FLAG(MTE1, MTE2, ping_pong_flag_l1_b_);
        ping_pong_flag_l1_b_ = 1 - ping_pong_flag_l1_b_;
    }
}

// pingpongl1a/pingpongl0a 在1 * n情况下，恒为0，在2 * n情况下，0-1跳动
// pingpongl1b/pingpongl0b 在1 * n情况和2 * n下，随n进行n % 2
template <typename TYPE>
__aicore__ inline __attribute__((always_inline)) void CubeOp<TYPE>::cube2_matmul_op(const CubeAddrInfo &addrs, __gm__ TYPE* left, __gm__ TYPE* right, __gm__ float* out)
{
    pingPongIdx = addrs.taskId % 2;
    globalBlockOffset =  GetBlockIdx() * BLOCK_WORKSPACE * 2 + pingPongIdx * BLOCK_WORKSPACE;

    for (uint32_t i = 0; i < addrs.blockLength; ++i) {
        auto &shapeInfo = addrs.addrInfo[i];

        __gm__ TYPE* left_start_addr = left + (shapeInfo.out + globalBlockOffset);
        __gm__ TYPE* right_start_addr = right + shapeInfo.right;
        __gm__ float* result_gm = out + shapeInfo.left;

        uint64_t left_offset = left_start_addr - (__gm__ TYPE*)0;
        uint64_t right_offset = right_start_addr - (__gm__ TYPE*)0;
        uint64_t out_offset = result_gm - (__gm__ float*)0;

        // left matrix is (ky, kx)
        // right matrix is (kx, headDim)
        int32_t kn = shapeInfo.kx;
        int32_t km = shapeInfo.ky;
        int32_t lineStride = shapeInfo.lineStride;

        int32_t l1_m_size = km;
        int32_t l1_n_size = kn;
        int32_t l1_k_size = headDim;

        int32_t l1_m_size_align = RoundUp(l1_m_size, C0_SIZE);
        int32_t l1_n_size_align = RoundUp(l1_n_size, C0_SIZE);
        int32_t l1_m_block_size_tail = (l1_m_size % 128) == 0 ? 128 : (l1_m_size % 128);
        int32_t l1_n_block_size_tail = (l1_n_size % 128) == 0 ? 128 : (l1_n_size % 128);
        int32_t l1_m_block_size_align_tail = (l1_m_size_align % 128) == 0 ? 128 : (l1_m_size_align % 128);
        int32_t l1_n_block_size_align_tail = (l1_n_size_align % 128) == 0 ? 128 : (l1_n_size_align % 128);

        int32_t m_loop = CeilDiv(km, SIZE_128);
        int32_t n_loop = CeilDiv(kn, SIZE_128);
        bool upperRight = !shapeInfo.upperRight;

        int32_t skip_num = 0;
        for (uint32_t n_loop_index = 0; n_loop_index < n_loop; n_loop_index++) {
            int32_t n_remain = (n_loop_index == n_loop - 1) ? l1_n_block_size_tail : 128;
            int32_t n_remain_align = (n_loop_index == n_loop - 1) ? l1_n_block_size_align_tail : 128;
            bool l0_c_init_flag = (n_loop_index == 0);

            // load right matrix gm (kx, headDim)-> L1B
            AscendC::LocalTensor<TYPE>* l1_b_buf_tensor = ping_pong_flag_l1_b_ ? &l1_b_pong_tensor : &l1_b_ping_tensor;
            wait_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_b_);
            commonNd2NzParams.nValue = n_remain;
            commonNd2NzParams.dValue = headDim;
            commonNd2NzParams.srcDValue = kvHeadNum * headDim;
            commonNd2NzParams.dstNzC0Stride = n_remain_align;
            AscendC::DataCopy(
                *l1_b_buf_tensor,
                temp_tensor_bf16[right_offset + n_loop_index * kvHeadNum * 128 * headDim],
                commonNd2NzParams
            );
            set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_b_);

            // Load Left_GM matrix A -> L1A
            ping_pong_flag_l1_a_ = 0;
            for (uint32_t m_loop_index = 0; m_loop_index < m_loop; m_loop_index++) {
                AscendC::LocalTensor<TYPE>* l1_a_buf_tensor = ping_pong_flag_l1_a_ ? &l1_a_pong_tensor : &l1_a_ping_tensor;
                int32_t m_remain = (m_loop_index == m_loop - 1) ? l1_m_block_size_tail : 128;
                int32_t m_remain_align = (m_loop_index == m_loop - 1) ? l1_m_block_size_align_tail : 128;
                bool is_skip = false;

                if (n_loop_index == n_loop - 1 && m_loop_index == 0 && upperRight) {
                    skip_num++;
                    is_skip = true;
                } 
                
                wait_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_a_ + 2);
                if (!is_skip) {
                    commonNd2NzParams.nValue = m_remain;
                    commonNd2NzParams.dValue = n_remain;
                    commonNd2NzParams.srcDValue = 128;
                    commonNd2NzParams.dstNzC0Stride = m_remain_align; 
                    AscendC::DataCopy(
                        *l1_a_buf_tensor,
                        temp_tensor_bf16[left_offset + (m_loop * n_loop_index + m_loop_index - skip_num) * 128 * 128],
                        commonNd2NzParams
                    );
                }
                set_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);
                ping_pong_flag_l1_a_ = 1 - ping_pong_flag_l1_a_;
            }

            // load L1B (n, headDim) -> L0B
            AscendC::LocalTensor<TYPE>* l0_b_buf_tensor = ping_pong_flag_l0_b_ ? &l0_b_pong_tensor : &l0_b_ping_tensor;
            commonLoadData2dParamsTranspose.repeatTimes = headDim / 16;
            commonLoadData2dParamsTranspose.srcStride = n_remain_align / 16;
            wait_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_b_);
            wait_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_b_ + 2 + FLAG_SHIFT);
            for (int32_t i = 0; i < n_remain_align / 16; i++) {
                AscendC::LoadData(
                    (*l0_b_buf_tensor)[i * 128 * 16],
                    (*l1_b_buf_tensor)[i * 16 * 16],
                    commonLoadData2dParamsTranspose
                );
            }
            set_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_b_ + 2);
            set_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_b_);

            ping_pong_flag_l1_a_ = 0;
            ping_pong_flag_l0_a_ = 0;
            wait_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_b_ + 2);
            // do m_loop times mad with l0B常驻
            for (uint32_t m_loop_index = 0; m_loop_index < m_loop; m_loop_index++) {
                AscendC::LocalTensor<TYPE>* l1_a_buf_tensor = ping_pong_flag_l1_a_ ? &l1_a_pong_tensor : &l1_a_ping_tensor;
                AscendC::LocalTensor<TYPE>* l0_a_buf_tensor = ping_pong_flag_l0_a_ ? &l0_a_pong_tensor : &l0_a_ping_tensor;
                AscendC::LocalTensor<float>* l0_c_buf_tensor = m_loop_index ? &l0_c_pong_tensor : &l0_c_ping_tensor;

                int32_t m_remain = (m_loop_index == m_loop - 1) ? l1_m_block_size_tail : 128;
                int32_t m_remain_align = (m_loop_index == m_loop - 1) ? l1_m_block_size_align_tail : 128;
                bool is_skip = false;

                if (n_loop_index == n_loop - 1 && m_loop_index == 0 && upperRight) {
                    is_skip = true;
                }
                // load L1A[m_loop_index] -> L0A[m_loop_index]
                wait_flag(PIPE_MTE2, PIPE_MTE1, ping_pong_flag_l1_a_ + 2);
                wait_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_a_ + FLAG_SHIFT);
                if (!is_skip) {
                    commonLoadData2dParamsNoTranspose.repeatTimes = n_remain_align / SIZE_16;
                    commonLoadData2dParamsNoTranspose.srcStride = m_remain_align / SIZE_16;
                    for (int32_t i = 0; i < m_remain_align / SIZE_16; i++) {
                        AscendC::LoadData(
                            (*l0_a_buf_tensor)[i * n_remain_align * 16],
                            (*l1_a_buf_tensor)[i * 16 * 16],
                            commonLoadData2dParamsNoTranspose
                        );
                    }
                }
                set_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_a_);
                set_flag(PIPE_MTE1, PIPE_MTE2, ping_pong_flag_l1_a_ + 2);

                // mad (m_remain, n_remain) x (n_remain, headDim)
                bool last_k = false;
                last_k = (m_loop_index == 0 && upperRight) ? n_loop_index == n_loop - 2 : n_loop_index == n_loop - 1;

                wait_flag(PIPE_MTE1, PIPE_M, ping_pong_flag_l0_a_);
                if (!is_skip) {
                    uint16_t m_modify = (m_remain == 1) ? 2 : m_remain;
                    AscendC::Mmad(
                        *l0_c_buf_tensor, 
                        *l0_a_buf_tensor, 
                        *l0_b_buf_tensor, 
                        AscendC::MmadParams(
                            m_modify,
                            headDim,
                            n_remain,
                            last_k ? 3 : 2,
                            false,
                            l0_c_init_flag
                        )
                    );
                }
                set_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_a_ + FLAG_SHIFT);

                // fixp in n_loop tail block
                if (!is_skip && last_k) {
                    commonFixpipeParamsV220.mSize = m_remain;
                    commonFixpipeParamsV220.nSize = headDim;
                    commonFixpipeParamsV220.srcStride = m_remain_align;
                    commonFixpipeParamsV220.dstStride = qHeadNum * headDim;
                    AscendC::SetAtomicType<float>();
                    AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(
                        temp_tensor_fp32[out_offset + m_loop_index * qHeadNum * 128 * headDim], 
                        *l0_c_buf_tensor,
                        commonFixpipeParamsV220
                    );

                    AscendC::SetAtomicNone();
                }
                ping_pong_flag_l1_a_ = 1 - ping_pong_flag_l1_a_;
                ping_pong_flag_l0_a_ = 1 - ping_pong_flag_l0_a_;
            }
            set_flag(PIPE_M, PIPE_MTE1, ping_pong_flag_l0_b_ + 2 + FLAG_SHIFT);

            ping_pong_flag_l0_b_ = 1 - ping_pong_flag_l0_b_;
            ping_pong_flag_l1_b_ = 1 - ping_pong_flag_l1_b_;
        }
    }
}

template <typename TYPE>
__aicore__ __inline__ void CubeOp<TYPE>::cube1_base_matmul(
    LocalTensor<TYPE> *l1_a_tensor, LocalTensor<TYPE> *l1_b_tensor,
    uint64_t gm_out_offset, int32_t l1_m_size, int32_t l1_n_size, bool upper_right_flag)
{
    int32_t l1_m_size_ = l1_m_size;
    int32_t l1_n_size_ = l1_n_size;

    int32_t l1_m_size_align_ = RoundUp(l1_m_size_, C0_SIZE);
    int32_t l1_n_size_align_ = RoundUp(l1_n_size_, C0_SIZE);

    int32_t m0_ = BASE_BLOCK_LENGTH;
    int32_t n0_ = BASE_BLOCK_LENGTH;
    int32_t k0_ = BASE_BLOCK_LENGTH;

    int32_t m_mad_ = BASE_BLOCK_LENGTH;
    int32_t n_mad_ = BASE_BLOCK_LENGTH;
    int32_t k_mad_ = BASE_BLOCK_LENGTH;
    
    int32_t dst_n_size_ = BASE_BLOCK_LENGTH;

    for (int n_offset = 0; n_offset < l1_n_size_; n_offset += BASE_BLOCK_LENGTH) {
        n_mad_ = Min((l1_n_size_ - n_offset), BASE_BLOCK_LENGTH);
        n0_ = RoundUp(n_mad_, C0_SIZE);
        
        LocalTensor<TYPE>* l0_b_tensor = ping_pong_flag_l0_b_ ? &l0_b_pong_tensor : &l0_b_ping_tensor;

        WAIT_FLAG(M, MTE1, 3 + ping_pong_flag_l0_b_ + 2);
        if (l1_n_size_ == BASE_BLOCK_LENGTH) {
            commonLoadData2dParamsNoTranspose.repeatTimes = k0_ * n0_ / SIZE_256;
            commonLoadData2dParamsNoTranspose.srcStride = 1;
            AscendC::LoadData(
                *l0_b_tensor,
                *l1_b_tensor,
                commonLoadData2dParamsNoTranspose
            );
        } else {
            commonLoadData2dParamsNoTranspose.repeatTimes = n0_ / SIZE_16;
            commonLoadData2dParamsNoTranspose.srcStride = 1;
            for (int i = 0; i < k0_ / SIZE_16; i++) {
                AscendC::LoadData(
                    (*l0_b_tensor)[i * n0_ * SIZE_16],
                    (*l1_b_tensor)[i * l1_n_size_align_ * SIZE_16 + n_offset * SIZE_16],
                    commonLoadData2dParamsNoTranspose
                );
            }
        }

        SET_FLAG(MTE1, M, ping_pong_flag_l0_b_ + 2);
        WAIT_FLAG(MTE1, M, ping_pong_flag_l0_b_ + 2);

        for (int m_offset = 0; m_offset < l1_m_size_; m_offset += SIZE_128) {
            m_mad_ = Min((l1_m_size_ - m_offset), BASE_BLOCK_LENGTH);
            m0_ = RoundUp(m_mad_, C0_SIZE);

            bool l0_skip_flag = (upper_right_flag && m_offset == 0);
            LocalTensor<TYPE>* l0_a_tensor = ping_pong_flag_l0_a_ ? &l0_a_pong_tensor : &l0_a_ping_tensor;
            LocalTensor<float>* l0_c_tensor = ping_pong_flag_l0_c_ ? &l0_c_pong_tensor : &l0_c_ping_tensor;
            LocalTensor<float> &l0_c_tensor_dump = ping_pong_flag_l0_c_ ? l0_c_pong_tensor_dump : l0_c_ping_tensor_dump;

            WAIT_FLAG(M, MTE1, 3 + ping_pong_flag_l0_a_);
            if (!l0_skip_flag) {
                commonLoadData2dParamsNoTranspose.repeatTimes = k0_ / SIZE_16;
                commonLoadData2dParamsNoTranspose.srcStride = l1_m_size_align_ / SIZE_16;
                for (int32_t i = 0; i < m0_ / SIZE_16; i++) {
                    AscendC::LoadData(
                        (*l0_a_tensor)[i * k0_ * SIZE_16],
                        (*l1_a_tensor)[m_offset * SIZE_16 + i * SIZE_256],
                        commonLoadData2dParamsNoTranspose
                    );
                }
            }
            SET_FLAG(MTE1, M, ping_pong_flag_l0_a_);

            WAIT_FLAG(MTE1, M, ping_pong_flag_l0_a_);
            if (!l0_skip_flag) {
                uint16_t m_modify = (m_mad_ == 1) ? 2 : m_mad_;
                commonMadParams.m = m_modify;
                commonMadParams.n = n_mad_;
                commonMadParams.k = k_mad_;
                commonMadParams.unitFlag = 3;
                commonMadParams.cmatrixInitVal = true;
                AscendC::Mmad(
                    *l0_c_tensor,
                    *l0_a_tensor,
                    *l0_b_tensor,
                    commonMadParams
                );
            }
            SET_FLAG(M, MTE1, 3 +  ping_pong_flag_l0_a_);
            auto out_offset = cube1Cnt * SIZE_LONG_BLOCK;

            if (!l0_skip_flag) {
                // cce
                commonFixpipeParamsV220.mSize = m_mad_;
                commonFixpipeParamsV220.nSize = n_mad_;
                commonFixpipeParamsV220.srcStride = m0_;
                commonFixpipeParamsV220.dstStride = dst_n_size_;
                AscendC::Fixpipe<float, float, AscendC::CFG_ROW_MAJOR>(
                    temp_tensor_fp32[gm_out_offset + out_offset], 
                    *l0_c_tensor,
                    commonFixpipeParamsV220
                );
                cube1Cnt++;
            }

            ping_pong_flag_l0_c_ = 1 - ping_pong_flag_l0_c_;
            ping_pong_flag_l0_a_ = 1 - ping_pong_flag_l0_a_;
        }

        SET_FLAG(M, MTE1, 3 +  ping_pong_flag_l0_b_ + 2);
        ping_pong_flag_l0_b_ = 1 - ping_pong_flag_l0_b_;
    }
}

template <typename TYPE>
__aicore__ inline __attribute__((always_inline)) 
void CubeOp<TYPE>::cube1_matmul_op(const CubeAddrInfo &addrs, __gm__ TYPE* left, __gm__ TYPE* right, __gm__ float* out)
{
    pingPongIdx = addrs.taskId % 2;
    globalBlockOffset =  GetBlockIdx() * BLOCK_WORKSPACE * 2 + pingPongIdx * BLOCK_WORKSPACE;

    for (uint32_t i = 0; i < addrs.blockLength; ++i) {
        cube1Cnt = 0;
        auto &shapeInfo = addrs.addrInfo[i];
        int32_t km = shapeInfo.ky;
        int32_t kn = shapeInfo.kx;
        int32_t lineStride = shapeInfo.lineStride;

        int32_t src_k_size_ = headDim;

        int32_t l1_m_size_ = km;
        int32_t l1_n_size_ = kn;
        int32_t l1_k_size_ = src_k_size_;
        int32_t l1_m_size_align_ = RoundUp(l1_m_size_, C0_SIZE);
        int32_t l1_n_size_align_ = RoundUp(l1_n_size_, C0_SIZE);

        int32_t m_loop = CeilDiv(km, SIZE_256);
        int32_t n_loop = CeilDiv(kn, SIZE_128);

        auto gm_a = left + shapeInfo.left;
        auto gm_b = right + shapeInfo.right;
        auto gm_c = out + shapeInfo.out + globalBlockOffset;

        uint64_t left_offset = gm_a - (__gm__ TYPE*)0;
        uint64_t right_offset = gm_b - (__gm__ TYPE*)0;
        uint64_t out_offset = gm_c - (__gm__ float*)0;

        bool upperRight = !shapeInfo.upperRight;
        bool lowerLeft = !shapeInfo.lowerLeft;

        commonNd2NzParams.nValue = l1_m_size_;
        commonNd2NzParams.dValue = l1_k_size_;
        commonNd2NzParams.srcDValue = l1_k_size_ * qHeadNum;
        commonNd2NzParams.dstNzC0Stride = l1_m_size_align_;
        for (int m_index = 0; m_index < m_loop; m_index++) {
            LocalTensor<TYPE>* l1_a_tensor = ping_pong_flag_l1_a_ ? &l1_a_pong_tensor : &l1_a_ping_tensor;
            LocalTensor<TYPE> &l1_a_tensor_dump = ping_pong_flag_l1_a_ ? l1_a_pong_tensor_dump : l1_a_ping_tensor_dump;

            WAIT_FLAG(MTE1, MTE2, ping_pong_flag_l1_a_ + 2);

            AscendC::DataCopy(
                *l1_a_tensor,
                temp_tensor_bf16[left_offset],
                commonNd2NzParams
            );

            SET_FLAG(MTE2, MTE1, ping_pong_flag_l1_a_ + 2);
            WAIT_FLAG(MTE2, MTE1, ping_pong_flag_l1_a_ + 2);
            
            for (int n_index = 0; n_index < n_loop; n_index++) {
                l1_n_size_ = (n_index == n_loop - 1) ? (kn - n_index * BASE_BLOCK_LENGTH) : BASE_BLOCK_LENGTH;
                l1_n_size_align_ = RoundUp(l1_n_size_, C0_SIZE);
                commonNd2NzParams.nValue = l1_n_size_;
                commonNd2NzParams.dValue = l1_k_size_;
                commonNd2NzParams.srcDValue = l1_k_size_ * kvHeadNum;
                commonNd2NzParams.dstNzC0Stride = l1_n_size_align_;

                bool upper_right_flag = (upperRight && n_index == n_loop - 1);
                LocalTensor<TYPE>* l1_b_tensor = ping_pong_flag_l1_b_ ? &l1_b_pong_tensor : &l1_b_ping_tensor;
                LocalTensor<TYPE> &l1_b_tensor_dump = ping_pong_flag_l1_b_ ? l1_b_pong_tensor_dump : l1_b_ping_tensor_dump;
                WAIT_FLAG(MTE1, MTE2, ping_pong_flag_l1_b_);

                AscendC::DataCopy(
                    *l1_b_tensor,
                    temp_tensor_bf16[right_offset + n_index * BASE_BLOCK_LENGTH * src_k_size_ * kvHeadNum],
                    commonNd2NzParams
                );

                SET_FLAG(MTE2, MTE1, ping_pong_flag_l1_b_);
                WAIT_FLAG(MTE2, MTE1, ping_pong_flag_l1_b_);

                cube1_base_matmul(l1_a_tensor, l1_b_tensor, out_offset, l1_m_size_, l1_n_size_, upper_right_flag);

                SET_FLAG(MTE1, MTE2, ping_pong_flag_l1_b_);
                ping_pong_flag_l1_b_ = 1 - ping_pong_flag_l1_b_;
            }

            SET_FLAG(MTE1, MTE2, ping_pong_flag_l1_a_ + 2);
            ping_pong_flag_l1_a_ = 1 - ping_pong_flag_l1_a_;
        }
    }
}

template <typename TYPE>
__aicore__ inline void CubeOp<TYPE>::Init(TPipe* pipeIn, uint64_t qHeadNumIn, uint64_t kvHeadNumIn, uint64_t headDimIn,
        uint32_t sparseModeIn)
{
    pipe = pipeIn;
    pipe->InitBuffer(L1Buffer, HardwareInfo<ArchType::ASCEND_V220>::l1Size);
    pipe->InitBuffer(L0CBuffer, HardwareInfo<ArchType::ASCEND_V220>::l0CSize);

    qHeadNum = qHeadNumIn;
    kvHeadNum = kvHeadNumIn;
    headDim = headDimIn;
    sparseMode = sparseModeIn;
    globalBlockOffset = GetBlockIdx() * 16 * 128 * 128;

    temp_tensor_bf16.SetGlobalBuffer(reinterpret_cast<__gm__ TYPE *>(0));
    temp_tensor_fp32.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(0));

    AscendC::SetLoadDataPaddingValue<uint64_t>(0);
    uint64_t config = 0x1;
    AscendC::SetNdParaImpl(config);

    // init L1 tensor
    l1_a_ping_tensor = asdopsBuf.GetBuffer<BufferType::ASCEND_CB, TYPE>(0);
    l1_a_pong_tensor = asdopsBuf.GetBuffer<BufferType::ASCEND_CB, TYPE>(SIZE_128 * SIZE_ONE_K);
    l1_b_ping_tensor = asdopsBuf.GetBuffer<BufferType::ASCEND_CB, TYPE>(SIZE_256 * SIZE_ONE_K);
    l1_b_pong_tensor = asdopsBuf.GetBuffer<BufferType::ASCEND_CB, TYPE>(SIZE_384 * SIZE_ONE_K);

    l1_a_ping_tensor_dump = L1Buffer.GetWithOffset<TYPE>(SIZE_LONG_BLOCK, 0);
    l1_a_pong_tensor_dump = L1Buffer.GetWithOffset<TYPE>(SIZE_LONG_BLOCK, SIZE_128 * SIZE_ONE_K);
    l1_b_ping_tensor_dump = L1Buffer.GetWithOffset<TYPE>(SIZE_LONG_BLOCK, SIZE_256 * SIZE_ONE_K);
    l1_b_pong_tensor_dump = L1Buffer.GetWithOffset<TYPE>(SIZE_LONG_BLOCK, SIZE_384 * SIZE_ONE_K);

    // init L0A/L0B/L0C tensor
    l0_a_ping_tensor = asdopsBuf.GetBuffer<BufferType::ASCEND_L0A, TYPE>(0);
    l0_a_pong_tensor = asdopsBuf.GetBuffer<BufferType::ASCEND_L0A, TYPE>(SIZE_32 * SIZE_ONE_K);
    l0_b_ping_tensor = asdopsBuf.GetBuffer<BufferType::ASCEND_L0B, TYPE>(0);
    l0_b_pong_tensor = asdopsBuf.GetBuffer<BufferType::ASCEND_L0B, TYPE>(SIZE_32 * SIZE_ONE_K);

    l0_c_ping_tensor = asdopsBuf.GetBuffer<BufferType::ASCEND_L0C, float>(0);
    l0_c_pong_tensor = asdopsBuf.GetBuffer<BufferType::ASCEND_L0C, float>(SIZE_64 * SIZE_ONE_K);

    l0_c_ping_tensor_dump = L0CBuffer.GetWithOffset<float>(SIZE_LONG_BLOCK, 0);
    l0_c_pong_tensor_dump = L0CBuffer.GetWithOffset<float>(SIZE_LONG_BLOCK, SIZE_64 * SIZE_ONE_K);

    commonFixpipeParamsV220.quantPre = QuantMode_t::NoQuant;
    commonFixpipeParamsV220.unitFlag = 3;
}

}  // namespace CUBE_OP
// #endif  // __DAV_C220_CUBE__

#endif  // __CUBEFORWARD_H__