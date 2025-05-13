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
 * \file nsa_compress.h
 * \brief
 */

#ifndef ASCENDC_NSA_COMPRESS_H
#define ASCENDC_NSA_COMPRESS_H

#include "kernel_operator.h"
#include "nsa_compress_seq_manager.h"
#include "nsa_compress_tiling.h"
#include "nsa_compress_common.h"


namespace NASCompress {

template <class T> class KernelNASCompress {
public:
    __aicore__ inline KernelNASCompress(){};
    __aicore__ inline void Init(__gm__ uint8_t *kv, __gm__ uint8_t *weight_kv, __gm__ uint8_t *act_seq_lens,
                                __gm__ uint8_t *compress_kv, NsaCompressTilingData tiling_data, AscendC::TPipe *tPipe);

    __aicore__ inline void CopyIn();
    __aicore__ inline void Compute();
    __aicore__ inline void CopyOut();

    __aicore__ inline void InitWeight();

    __aicore__ inline void Process()
    {
        // 循环直到输出的token个数符合
        while (coreInfo.coreCompressIdx < coreInfo.coreCompressNum) {
            // 当前sample还能出copyin多少seq_lenth
            if (overlap_mgt.seq_context[0].sample_context.GetSampleRemainCopyLenth() != 0) {
                CopyIn();
                Compute();
                CopyOut();
                coreInfo.coreSeqIdx += subTiling.subSeqLen;
                if (coreInfo.coreCompressIdx == coreInfo.coreCompressNum) {
                    break;
                }
            } else {
                coreInfo.coreSeqIdx = actseqlensGm.GetValue(coreInfo.coreBatchIdx);
                coreInfo.coreBatchIdx++;
                ResetOverlapContext();
            }
        }
    }

    __aicore__ inline void setTiling(NsaCompressTilingData tiling_data)
    {
        { // 全局信息
            tiling.batchSize = tiling_data.BatchSize;
            tiling.totalKvSize = tiling_data.TotalKvSize;
            tiling.totalCompressSize = tiling_data.TotalCompressSize;
            tiling.headNum = tiling_data.HeadNum;
            tiling.headDim = tiling_data.HeadDim;
            tiling.weightSize = tiling_data.WeightSize;
            tiling.compressBlockSize = tiling_data.CompressBlockSize;
            tiling.compressStride = tiling_data.CompressStride;
            tiling.compressKvSize = tiling_data.HeadNum * tiling_data.HeadDim;
            tiling.maxOverlapNum = tiling_data.MaxOverlap;
        }

        int32_t blockId = AscendC::GetBlockIdx();
        { // core间的相对偏移量
            coreInfo.coreBatchIdx = tiling_data.kvStartBatchIdx[blockId];
            coreInfo.coreSeqIdx = tiling_data.kvStartTokenIdx[blockId];
            coreInfo.coreHeadNums = tiling_data.PerCoreHeadNum[blockId];
            coreInfo.coreHeadIdx = tiling_data.PerCoreHeadIdx[blockId];
            coreInfo.coreCompressNum = tiling_data.PerCoreOutputNum[blockId];
            coreInfo.coreCompressOffset = tiling_data.PerCoreStartOutputOffset[blockId];
            coreInfo.coreCompressSize = coreInfo.coreHeadNums * tiling.headDim;
            coreInfo.coreCompressIdx = 0;
        }

        { // core内的相对偏移量
            subTiling.subSeqLen = tiling_data.BlocksNums;
            subTiling.subHeadDim = tiling.headDim;
            subTiling.subHeadNum = coreInfo.coreHeadNums;
            subTiling.subKvSize = subTiling.subSeqLen * coreInfo.coreHeadNums * tiling.headDim;
            subTiling.subCompressKvSize = coreInfo.coreHeadNums * tiling.headDim;
        }
    }

    __aicore__ inline int32_t GetSampleLenById(int32_t sampleIdx)
    {
        // sample lenth 前缀和模式
        int32_t sample_lenth = actseqlensGm.GetValue(sampleIdx);
        if (sampleIdx > 0) {
            sample_lenth -= actseqlensGm.GetValue(sampleIdx - 1);
        }
        return sample_lenth;
    }

    __aicore__ inline int32_t GetCoreSampleOffsetById(int32_t sampleIdx)
    {
        // sample lenth 前缀和模式
        int32_t core_in_sample_offset = this->coreInfo.coreSeqIdx;
        if (sampleIdx > 0) {
            core_in_sample_offset -= actseqlensGm.GetValue(sampleIdx - 1);
        }

        return core_in_sample_offset;
    }

    __aicore__ inline void ResetOverlapContext()
    {
        // sample lenth 前缀和模式
        int32_t sample_lenth = actseqlensGm.GetValue(this->coreInfo.coreBatchIdx);
        int32_t core_in_sample_offset = this->coreInfo.coreSeqIdx;
        if (this->coreInfo.coreBatchIdx > 0) {
            sample_lenth -= actseqlensGm.GetValue(this->coreInfo.coreBatchIdx - 1);
            core_in_sample_offset -= actseqlensGm.GetValue(this->coreInfo.coreBatchIdx - 1);
        }
        sub_kv_sample_offset = core_in_sample_offset;
        // 每个context指向当前core压缩的前overlap个compress_token sample offset
        for (int idx = 0; idx < overlap_mgt.overlap_num; idx++) {
            // 设置每个overlap 的sample offset
            overlap_mgt.seq_context[idx].sample_context.InitSampleHead(
                this->coreInfo.coreBatchIdx, core_in_sample_offset + idx * this->tiling.compressStride, sample_lenth,
                &(this->tiling));
            overlap_mgt.seq_context[idx].compress_meta.InitCompressTokenMetaData(&(this->tiling));

            // overlap处理完整compress_token指向的 sample offset
            overlap_mgt.seq_context[idx].compress_meta._SetPreserveSamplePosDuringOverlap(
                this->tiling.compressStride * idx + core_in_sample_offset);
        }
    }

    __aicore__ inline void InitSubResult()
    {
        pipe->InitBuffer(inBufOutputTmp, subTiling.subKvSize * sizeof(float));
        this->subResultLocal = inBufOutputTmp.Get<float>();
    }

    __aicore__ inline uint32_t getCeilPower2(uint32_t num)
    {
        num--;
        num |= num >> One;
        num |= num >> Two;
        num |= num >> Four;
        num |= num >> Eight;
        num |= num >> SixTeen;
        return ++num;
    }

    __aicore__ inline void ReduceBlock(AscendC::LocalTensor<float> tensor, uint32_t reduceSize)
    {
        // align step: align reduce size to power of two, such as 15->8, 16->8
        uint32_t alignReduceSize = getCeilPower2(reduceSize) / 2;
        uint32_t addVectorNum = reduceSize - alignReduceSize;
        uint32_t dim = this->subTiling.subHeadNum * this->subTiling.subHeadDim;

        AscendC::Add(tensor, tensor, tensor[alignReduceSize * dim], addVectorNum * dim);
        pipe_barrier(PIPE_V);

        // reduce step: reduce compressBlockSize to 1
        while (alignReduceSize > 1) {
            alignReduceSize = alignReduceSize >> 1;
            AscendC::Add(tensor[0], tensor[0], tensor[alignReduceSize * dim], alignReduceSize * dim);
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b)
    {
        return a < b ? a : b;
    }

    __aicore__ inline void UpdateResult(uint32_t dst_overlap_idx, uint32_t remaining_sub_kv_len)
    {
        CompressState before_state = overlap_mgt.seq_context[dst_overlap_idx].GetCompressState();
        CompressState cur_state = overlap_mgt.seq_context[dst_overlap_idx].CheckSeqCompressTokenFinished();
        if (CompressState::COMPRESS_TOKEN_COMPLETED != cur_state) {
            // compress metadata对应的首个 sub_kv
            if (before_state != CompressState::COMPRESS_TOKEN_INITIATED) {
                AscendC::Add(overlap_mgt.overlapLocal[dst_overlap_idx * subTiling.GetSubTilingKvDim()],
                             overlap_mgt.overlapLocal[dst_overlap_idx * subTiling.GetSubTilingKvDim()], subResultLocal,
                             subTiling.GetSubTilingKvDim());
                pipe_barrier(PIPE_V);
            } else {
                AscendC::DataCopy(overlap_mgt.overlapLocal[dst_overlap_idx * subTiling.GetSubTilingKvDim()],
                                  subResultLocal, subTiling.GetSubTilingKvDim());
                pipe_barrier(PIPE_V);
            }
        } else {
            if (before_state == CompressState::COMPRESS_TOKEN_INITIATED &&
                cur_state == CompressState::COMPRESS_TOKEN_COMPLETED) {
                AscendC::DataCopy(overlap_mgt.overlapLocal[dst_overlap_idx * subTiling.GetSubTilingKvDim()],
                                  this->subResultLocal, this->subTiling.GetSubTilingKvDim());
                pipe_barrier(PIPE_V);
            } else {
                // 压缩成功，需要把当前sub_kv & overlap 交集部分(mul & reduce规约)累加到前一次数据上
                AscendC::Add(overlap_mgt.overlapLocal[dst_overlap_idx * subTiling.GetSubTilingKvDim()],
                             overlap_mgt.overlapLocal[dst_overlap_idx * subTiling.GetSubTilingKvDim()],
                             this->subResultLocal, this->subTiling.GetSubTilingKvDim());
                pipe_barrier(PIPE_V);
            }

            if (outQueCompressKv.HasTensorInQue()) {
                CopyOut();
            }
            AscendC::LocalTensor<T> compressKvCacheLocal = outQueCompressKv.AllocTensor<T>();
            AscendC::Cast(compressKvCacheLocal,
                          overlap_mgt.overlapLocal[dst_overlap_idx * subTiling.GetSubTilingKvDim()],
                          AscendC::RoundMode::CAST_RINT, this->subTiling.subHeadNum * this->subTiling.subHeadDim);
            pipe_barrier(PIPE_V);

            outQueCompressKv.EnQue<T>(compressKvCacheLocal);

            // 压缩完整Token时，更新状态
            // sub_kv & overlap 相交无尾块情况。算子仅会走这种情况
            SingleTokenMetadata cur_compress_meta = overlap_mgt.seq_context[dst_overlap_idx].GetCompressMeta();
            // sample 状态在 Mul &&
            // Reduce后已更新，此处不需要再更新；需要更新（token_processing_lenth|compress_token_in_sample_pos|token_state)
            overlap_mgt.seq_context[dst_overlap_idx].UpdateCompletedCompressTokenMetadata(
                &cur_compress_meta, remaining_sub_kv_len - overlap_mgt.seq_context[dst_overlap_idx].GetRemainingLenth(),
                overlap_mgt.overlap_num, &(this->tiling));
        }
    }

    __aicore__ inline void VecMulBlkMats(uint32_t i, uint32_t sub_kv_offset, uint32_t reduce_token)
    {
        // 当前overlap(压缩compress_token)对应UB常驻weight_offset
        uint32_t overlap_weight_offset =
            overlap_mgt.seq_context[i].GetWeightOffset(WeightOffsetType::BUFFSET_OFFSET, &(this->subTiling));

        int row_start = sub_kv_offset / this->subTiling.GetSubTilingKvDim();
        for (int rowIdx = row_start; rowIdx < row_start + reduce_token; rowIdx++) {
            AscendC::LocalTensor<float> dstUb =
                this->subResultLocal[(rowIdx - row_start) * this->subTiling.GetSubTilingKvDim()];
            AscendC::LocalTensor<float> src0Ub =
                castKvCacheLocal[sub_kv_offset + (rowIdx - row_start) * this->subTiling.GetSubTilingKvDim()];
            AscendC::LocalTensor<float> src1Ub =
                this->broadcastWeightLocal[overlap_weight_offset +
                                           (rowIdx - row_start) * 8 * this->subTiling.subHeadNum];

            VecMulBlkMat(dstUb, src0Ub, src1Ub);
        }
    }
    __aicore__ inline void VecMulBlkMat(AscendC::LocalTensor<float> dstUb, AscendC::LocalTensor<float> src0Ub,
                                        AscendC::LocalTensor<float> src1Ub)
    {
        // vec mul
        // src0Ub:[1, headNum*headDim] src1Ub:[1, 8*head_num] dstUb:[1, headNum*headDim]
        constexpr uint32_t REPEAT_BLOCK_BYTE = 256;
        constexpr uint32_t FP32_REPEAT_ELEMENT_NUM = REPEAT_BLOCK_BYTE / sizeof(float);

        AscendC::BinaryRepeatParams repeatParams;
        uint32_t mask = FP32_REPEAT_ELEMENT_NUM; // 一次处理元素个数
        uint32_t loopCount = subTiling.subHeadDim / mask;
        uint32_t remainCount = subTiling.subHeadDim % mask;
        uint32_t head_num = subTiling.subHeadNum;
        uint32_t head_dim = subTiling.subHeadDim;

        // src0 [1, headNum*headDim]
        repeatParams.src0BlkStride = 1;
        repeatParams.src0RepStride = Eight;

        // src1 [1, 8]
        repeatParams.src1BlkStride = 0;
        repeatParams.src1RepStride = 0;

        repeatParams.dstBlkStride = 1;
        repeatParams.dstRepStride = Eight;
        for (uint32_t headIdx = 0; headIdx < head_num; headIdx++) {
            uint32_t src0Ub_offset = head_dim * headIdx;
            uint32_t src1Ub_offset = Eight * headIdx;
            uint32_t dstUb_offset = head_dim * headIdx;
            Mul(dstUb[dstUb_offset], src0Ub[src0Ub_offset], src1Ub[src1Ub_offset], mask, loopCount, repeatParams);
            pipe_barrier(PIPE_V);

            if (remainCount > 0) {
                Mul(dstUb[dstUb_offset + loopCount * mask], src0Ub[src0Ub_offset + loopCount * mask],
                    src1Ub[src1Ub_offset], remainCount, 1, repeatParams);
                pipe_barrier(PIPE_V);
            }
        }
    }

private:
    AscendC::TPipe *pipe;
    const int32_t QUE_DEPTH = 1;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueKvFp16;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueKvFp32;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueWeightFp32;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inBufOutputTmp;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQueCompressKv;

    AscendC::GlobalTensor<T> kvGm;
    AscendC::GlobalTensor<T> weightGm;
    AscendC::GlobalTensor<T> compressKvGm;
    AscendC::GlobalTensor<int64_t> actseqlensGm;

    AscendC::LocalTensor<float> broadcastWeightLocal;
    AscendC::LocalTensor<float> subResultLocal;
    AscendC::LocalTensor<float> castKvCacheLocal;

    uint32_t ub_block_size;
    uint32_t ub_block_float_num;
    uint32_t first_broad_size;

    NSACompressTiling tiling;
    struct CompSingleCoreInfo coreInfo;
    SubTilingInfo subTiling;

    using OverlapMgt = struct OverlapBufferManager_st;
    OverlapMgt overlap_mgt;
    int32_t sub_kv_sample_offset = 0;
};


template <typename T>
__aicore__ inline void KernelNASCompress<T>::Init(__gm__ uint8_t *kv, __gm__ uint8_t *weight_kv,
                                                  __gm__ uint8_t *act_seq_lens, __gm__ uint8_t *compress_kv,
                                                  NsaCompressTilingData tiling_data, AscendC::TPipe *tPipe)
{
    pipe = tPipe;

    setTiling(tiling_data);

    kvGm.SetGlobalBuffer((__gm__ T *)kv, this->tiling.totalKvSize * sizeof(T));
    weightGm.SetGlobalBuffer((__gm__ T *)weight_kv, this->tiling.weightSize * sizeof(T));
    actseqlensGm.SetGlobalBuffer((__gm__ int64_t *)act_seq_lens, this->tiling.batchSize * sizeof(int64_t));
    compressKvGm.SetGlobalBuffer((__gm__ T *)compress_kv, this->tiling.totalCompressSize * sizeof(T));

    pipe->InitBuffer(inQueueKvFp16, 1, this->subTiling.subKvSize * sizeof(T));
    pipe->InitBuffer(inQueueKvFp32, 1, this->subTiling.subKvSize * sizeof(float));
    pipe->InitBuffer(outQueCompressKv, 1, this->subTiling.subCompressKvSize * sizeof(T));

    InitWeight();
    InitSubResult();

    castKvCacheLocal = inQueueKvFp32.AllocTensor<float>();

    overlap_mgt.InitOverlapMgt(pipe, &(this->tiling), &(this->subTiling));
    overlap_mgt.overlapLocal = overlap_mgt.OverlapBuffer.Get<float>();
    // sample lenth 前缀和模式
    ResetOverlapContext();
}


template <typename T> __aicore__ inline void KernelNASCompress<T>::CopyIn()
{
    uint32_t block_start =
        coreInfo.coreSeqIdx * tiling.headNum * tiling.headDim + coreInfo.coreHeadIdx * tiling.headDim;

    AscendC::LocalTensor<T> kvCacheLocal = inQueueKvFp16.AllocTensor<T>();

    int32_t copy_seq_lenth;
    int32_t sample_remain_seq_lenth = overlap_mgt.seq_context[0].sample_context.GetSampleRemainCopyLenth();
    if (sample_remain_seq_lenth < subTiling.subSeqLen) {
        copy_seq_lenth = sample_remain_seq_lenth;
        overlap_mgt.seq_context[0].sample_context.UpdateSampleRemainCopyLenth(0);
    } else {
        copy_seq_lenth = subTiling.subSeqLen;
        overlap_mgt.seq_context[0].sample_context.UpdateSampleRemainCopyLenth(sample_remain_seq_lenth -
                                                                              subTiling.subSeqLen);
    }

    AscendC::DataCopy(
        kvCacheLocal, kvGm[block_start],
        AscendC::DataCopyParams(copy_seq_lenth, coreInfo.coreHeadNums * tiling.headDim * sizeof(T) / 32,
                                (tiling.headNum - coreInfo.coreHeadNums) * tiling.headDim * sizeof(T) / 32, 0));

    inQueueKvFp16.EnQue(kvCacheLocal);
}


template <typename T> __aicore__ inline void KernelNASCompress<T>::InitWeight()
{
    // core_head_num对齐32B倍数所需的大小
    // core_head_nums可能大于32B
    int32_t ub_block_T_num = 32 / sizeof(T);
    int32_t ub_block_float_num = 32 / sizeof(float);
    uint8_t dummy_size = ub_block_T_num - (coreInfo.coreHeadNums % ub_block_T_num);

    // (coreInfo.coreHeadNums + dummy_size)肯定是32B的倍数
    AscendC::TQue<AscendC::TPosition::VECIN, 1> inQueueWeightFp16;
    pipe->InitBuffer(inQueueWeightFp16, 1, tiling.compressBlockSize * (coreInfo.coreHeadNums + dummy_size) * sizeof(T));

    AscendC::LocalTensor<T> weightLocal = inQueueWeightFp16.AllocTensor<T>();
    AscendC::DataCopyPadParams padParams = {true, 0, static_cast<uint8_t>(dummy_size), 0};
    AscendC::DataCopyPad(weightLocal, weightGm[coreInfo.coreHeadIdx],
                         AscendC::DataCopyParams(tiling.compressBlockSize, coreInfo.coreHeadNums * sizeof(T),
                                                 (tiling.headNum - coreInfo.coreHeadNums) * sizeof(T), 0),
                         padParams);
    inQueueWeightFp16.EnQue<T>(weightLocal);
    weightLocal = inQueueWeightFp16.DeQue<T>();

    AscendC::TBuf<AscendC::TPosition::VECIN> inQueueCastWeightFp32;
    pipe->InitBuffer(inQueueCastWeightFp32,
                     tiling.compressBlockSize * (coreInfo.coreHeadNums + dummy_size) * sizeof(float));

    AscendC::LocalTensor<float> WeightLocalFP32 = inQueueCastWeightFp32.Get<float>();
    AscendC::Cast(WeightLocalFP32, weightLocal, AscendC::RoundMode::CAST_NONE,
                  tiling.compressBlockSize * (coreInfo.coreHeadNums + dummy_size));
    pipe_barrier(PIPE_V);

    uint32_t dstShape[2];
    uint32_t srcShape[2];
    srcShape[0] = tiling.compressBlockSize * (coreInfo.coreHeadNums + dummy_size);
    srcShape[1] = 1;
    dstShape[0] = tiling.compressBlockSize * (coreInfo.coreHeadNums + dummy_size);
    dstShape[1] = ub_block_float_num;
    AscendC::TBuf<AscendC::TPosition::VECIN> inBroadCastWeightFp32;
    pipe->InitBuffer(inBroadCastWeightFp32, tiling.compressBlockSize * (coreInfo.coreHeadNums + dummy_size) *
                                                ub_block_float_num * sizeof(float));

    AscendC::LocalTensor<float> BroadCastWeightLocal = inBroadCastWeightFp32.Get<float>();
    AscendC::BroadCast<float, 2, 1>(BroadCastWeightLocal, WeightLocalFP32, dstShape, srcShape);
    pipe_barrier(PIPE_V);


    pipe->InitBuffer(inQueueWeightFp32, 1,
                     tiling.compressBlockSize * coreInfo.coreHeadNums * ub_block_float_num * sizeof(float));

    broadcastWeightLocal = inQueueWeightFp32.AllocTensor<float>();
    AscendC::DataCopy(broadcastWeightLocal, BroadCastWeightLocal,
                      AscendC::DataCopyParams(tiling.compressBlockSize, coreInfo.coreHeadNums, dummy_size, 0));
    pipe_barrier(PIPE_V);
}


template <typename T> __aicore__ inline void KernelNASCompress<T>::Compute()
{
    // acquire sub_compress_kv
    AscendC::LocalTensor<T> kvCacheLocal = inQueueKvFp16.DeQue<T>();

    // sub_compress_kv cast fp16 to fp32
    AscendC::Cast(castKvCacheLocal, kvCacheLocal, AscendC::RoundMode::CAST_NONE, this->subTiling.subKvSize);
    pipe_barrier(PIPE_V);
    inQueueKvFp16.FreeTensor(kvCacheLocal);

    // 获取本次压缩compress_token的对应的overlap_idx
    // 1. 依次遍历每个overlap区域
    for (uint32_t i = overlap_mgt.overlap_idx; i < overlap_mgt.overlap_num; i++) {
        int32_t result =
            overlap_mgt.CheckSubTilingOverlap(i, this->coreInfo.coreBatchIdx, sub_kv_sample_offset,
                                              this->subTiling.subSeqLen, &(this->subTiling), &(this->coreInfo));
        if (HAS_OVERLAP == result) {
            uint32_t sub_kv_offset = 0;
            // 确定overlap 和 sub_kv 交集, sub_kv_offset
            uint32_t remaining_sub_kv_len = this->subTiling.subSeqLen;
            uint32_t compress_token_remaining_offset = overlap_mgt.seq_context[i].GetPreserveSamplePosDuringOverlap() +
                                                       overlap_mgt.seq_context[i].GetProcessingLenth();
            if (sub_kv_sample_offset >= compress_token_remaining_offset) {
                sub_kv_offset = 0;
            } else {
                sub_kv_offset =
                    (compress_token_remaining_offset - sub_kv_sample_offset) * this->subTiling.GetSubTilingKvDim();
                remaining_sub_kv_len =
                    this->subTiling.subSeqLen - (compress_token_remaining_offset - sub_kv_sample_offset);
            }

            // 确定overlap 和 sub_kv 交集, 用于mul && reduce.
            uint32_t reduce_token = Min(remaining_sub_kv_len, overlap_mgt.seq_context[i].GetRemainingLenth());

            // 依次处理每一行
            VecMulBlkMats(i, sub_kv_offset, reduce_token);

            if (reduce_token > 1) {
                ReduceBlock(this->subResultLocal, reduce_token);
                pipe_barrier(PIPE_V);
            }

            // 确定overlap最新compress token metadata
            int32_t ret = overlap_mgt.seq_context[i].UpdateCompressTokenMetadata(&(this->tiling), &(this->subTiling),
                                                                                 reduce_token);
            if (ret == NSAFAILED) {
                return;
            }
            overlap_mgt.seq_context[i].UpdateSampleContext(&(this->subTiling), &(this->tiling), reduce_token);

            // 根据状态决定是缓存中间结果还是更新最终结果
            UpdateResult(i, remaining_sub_kv_len);
        }
    }
    sub_kv_sample_offset += this->subTiling.subSeqLen;
    return;
}

template <typename T> __aicore__ inline void KernelNASCompress<T>::CopyOut()
{
    if (!outQueCompressKv.HasTensorInQue()) {
        // 未压缩成功，直接返回
        return;
    }

    // 成功压缩一个compress token. 数据UB->GM
    AscendC::LocalTensor<T> compressKvCacheLocal = outQueCompressKv.DeQue<T>();
    uint32_t compress_offset = coreInfo.coreCompressOffset + coreInfo.coreCompressIdx * tiling.headNum * tiling.headDim;

    AscendC::DataCopy(compressKvGm[compress_offset], compressKvCacheLocal, coreInfo.coreCompressSize);

    outQueCompressKv.FreeTensor(compressKvCacheLocal);
    coreInfo.coreCompressIdx += 1;
}

} // namespace NASCompress

#endif // ASCENDC_NSA_COMPRESS_H
