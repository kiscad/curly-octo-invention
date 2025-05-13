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
 * \file nsa_compress_seq_manager.h
 * \brief
 */

#ifndef NSA_COMPRESS_SEQ_MANAGER_H
#define NSA_COMPRESS_SEQ_MANAGER_H

#include "kernel_operator.h"
#include "nsa_compress_common.h"
#include "nsa_compress_tiling.h"


namespace NASCompress {

struct SampleManager_st {
    // 当前compress_token 对应的sample_id. 范围[0, actual_seqs_len-1]
    int32_t sample_idx = static_cast<int32_t>(SampleHead::SAMPLE_HEAD_INVALID);
    // 当前compress_token 对应的整个sample长度。sample 中间分核时，值不变; value = actual_seqs_len[sample_idx] -
    // actual_seqs_len[sample_idx-1]
    int32_t sample_len = 0;
    // 当前compress_token正在处理的 sub_kv 对应的sample偏移。相对sample起始相对偏移; 范围[0, sample].
    // 每个overlap区域之间间隔stride倍数
    int32_t sample_offset = 0;

    // 当前compress_token 对应的sample偏移。相对sample起始相对偏移; 范围[0, sample].
    // 一个Sample压缩期间固定不变。跨Sample时更新
    int32_t sample_origin_offset = 0;

    // 当前正在处理的sample head指向的sample信息
    SampleHeadState sample_state = SampleHeadState::SAMPLE_UNDEF_COMPRESS_TOKEN;

    // 当前core指向sample 已经压缩出多少compress_token
    int32_t finished_compress_num = 0;
    // 当前core指向sample 需要处理compress_token数量
    int32_t remaining_compress_count = 0;
    // 当前core指向sample还可以copyin的seq_len长度
    int32_t remaining_copy_seq = 0;

    // 当前core需要处理的sample区间对应的压缩tokens数量
    int32_t core_compress_tokens = 0;

    __aicore__ inline int32_t _GetSampleId()
    {
        return sample_idx;
    }

    __aicore__ inline int32_t _GetSampleLen()
    {
        return sample_len;
    }

    __aicore__ inline int32_t _GetSampleOffset()
    {
        return sample_offset;
    }

    /// @brief 更新当前core正在处理的Sample head信息
    /// @param id
    /// @param lenth
    /// @return
    __aicore__ inline void UpdateSampleHead(int32_t lenth, NSACompressTiling *tiling)
    {
        sample_offset += lenth;
    }

    /// @brief 初始化当前core正在处理的Sample head信息
    /// @param sid 当前compress_token 对应的sample_id
    /// @param offset 当前compress_token正在处理的 sub_kv 对应的sample偏移。相对sample起始相对偏移; 范围[0, sample].
    /// 每个overlap区域之间间隔stride倍数
    /// @param lenth 当前compress_token 对应的整个sample长度。sample 中间分核时，值不变;
    /// @param tiling tiling参数
    /// @return
    __aicore__ inline void InitSampleHead(int32_t sid, int32_t offset, int32_t lenth, NSACompressTiling *tiling)
    {
        sample_idx = sid;
        sample_len = lenth;
        sample_offset = offset;
        sample_origin_offset = offset;
        sample_state = SampleHeadState::SAMPLE_FIRST_COMPRESS_TOKEN;
        int32_t rear = 0;
        if (sample_len - sample_origin_offset >= tiling->compressBlockSize) {
            remaining_compress_count =
                (sample_len - sample_origin_offset - tiling->compressBlockSize) / tiling->compressStride + 1;
            remaining_copy_seq = tiling->compressBlockSize + (remaining_compress_count - 1) * tiling->compressStride;
        } else {
            remaining_compress_count = 0;
            remaining_copy_seq = 0;
        }
        finished_compress_num = 0;
    }

    __aicore__ inline int32_t GetSampleRemainCopyLenth()
    {
        return remaining_copy_seq;
    }

    __aicore__ inline void UpdateSampleRemainCopyLenth(int32_t value)
    {
        remaining_copy_seq = value;
    }

    __aicore__ inline int32_t GetSampleHeadOffset()
    {
        return sample_offset;
    }
};

struct SingleCompressionTokenMetadata_st {
    uint32_t weight_offset = 0;
    enum WeightOffsetType offset_type = WeightOffsetType::TOKEN_OFFSET;
    const uint32_t WEIGHT_OFFSET_INVALID = 0xFFFF;

    // sub_kv对应的compress token 已处理长度. 当token_processing_lenth = compressBlockSize，已完整压缩一个token
    uint32_t token_processing_lenth = 0;
    uint32_t compressBlockSize = 0;

    // sub_kv所属CompressToken对应的Sample Offset; 相对sample的偏移，非core见分核的起始点偏移
    uint32_t compress_token_in_sample_offset = 0;
    enum CompressState token_state = CompressState::COMPRESS_TOKEN_UNDEF;

    __aicore__ inline uint32_t _GetProcessingLenth()
    {
        return token_processing_lenth;
    }

    __aicore__ inline void _SetPreserveSamplePosDuringOverlap(uint32_t offset)
    {
        compress_token_in_sample_offset = offset;
    }

    __aicore__ inline uint32_t _GetPreserveSamplePosDuringOverlap()
    {
        return compress_token_in_sample_offset;
    }

    __aicore__ inline int32_t _GetRemainingLenth()
    {
        return compressBlockSize - token_processing_lenth;
    }

    __aicore__ inline void RefreshSingleCompressionTokenMetadata(struct SingleCompressionTokenMetadata_st *meta,
                                                                 uint32_t processing_lenth, uint32_t new_sample_offset,
                                                                 CompressState state)
    {
        weight_offset = meta->weight_offset;
        offset_type = meta->offset_type;
        token_processing_lenth = meta->token_processing_lenth;
        compressBlockSize = meta->compressBlockSize;

        token_processing_lenth = processing_lenth;
        compress_token_in_sample_offset = new_sample_offset;
        token_state = state;
    }

    __aicore__ inline void InitCompressTokenMetaData(NSACompressTiling *tiling)
    {
        uint32_t init_weight_offset = 0;
        uint32_t cur_compressing_lenth = 0;
        SetCompressBlockSize(tiling->compressBlockSize);
        UpdateWeightOffset(init_weight_offset);
        token_processing_lenth = 0;
        SetCompressState(CompressState::COMPRESS_TOKEN_INITIATED);
    }

    __aicore__ inline uint32_t GetCompressBlockSize()
    {
        return compressBlockSize;
    }

    __aicore__ inline uint32_t GetCurTokenProccessing()
    {
        return token_processing_lenth;
    }

    __aicore__ inline void UpdateCurTokenProccessing(uint32_t lenth)
    {
        token_processing_lenth += lenth;
        if (CompressState::COMPRESS_TOKEN_COMPLETED == _CheckCompressTokenFinished()) {
            SetCompressState(CompressState::COMPRESS_TOKEN_COMPLETED);
        } else {
            SetCompressState(CompressState::COMPRESS_TOKEN_PROCESSING);
        }
        return;
    }

    __aicore__ inline uint32_t _GetWeightOffset(WeightOffsetType type, SubTilingInfo *subtiling = nullptr)
    {
        if (type == WeightOffsetType::BUFFSET_OFFSET && subtiling == nullptr) {
            return WEIGHT_OFFSET_INVALID;
        }
        if (type == WeightOffsetType::BUFFSET_OFFSET && subtiling) {
            uint32_t weight_dim = 8;
            return weight_offset * subtiling->subHeadNum * weight_dim;
        }
        if (type == WeightOffsetType::TOKEN_OFFSET) {
            return weight_offset;
        }
        return WEIGHT_OFFSET_INVALID;
    }

    __aicore__ inline void UpdateWeightOffset(uint32_t offset)
    {
        weight_offset = offset;
    }

    /// @brief 检查当前sub_kv 对应的compress token状态。不修改状态
    /// @return
    __aicore__ inline CompressState _CheckCompressTokenFinished()
    {
        if (compressBlockSize == 0) {
            return CompressState::COMPRESS_TOKEN_UNDEF;
        }
        if (token_processing_lenth == 0)
            return CompressState::COMPRESS_TOKEN_INITIATED;
        return token_processing_lenth == compressBlockSize ? CompressState::COMPRESS_TOKEN_COMPLETED :
                                                             CompressState::COMPRESS_TOKEN_PROCESSING;
    }

    __aicore__ inline void SetCompressBlockSize(uint32_t size)
    {
        compressBlockSize = size;
    }

    /// @brief 获取本次compute时对应的Compress Token状态。
    /// @return
    __aicore__ inline CompressState _GetCompressState()
    {
        return token_state;
    }

    __aicore__ inline void SetCompressState(CompressState state)
    {
        token_state = state;
    }
};
using SingleTokenMetadata = struct SingleCompressionTokenMetadata_st;

struct SequenceManager {
    using SampleMgt = struct SampleManager_st;

    SampleMgt sample_context;
    SingleTokenMetadata compress_meta;

    __aicore__ inline SingleTokenMetadata GetCompressMeta()
    {
        return compress_meta;
    }

    /// @brief overlap(压缩compress_token) 对应Sample offset起始位置
    /// @return
    __aicore__ inline uint32_t GetPreserveSamplePosDuringOverlap()
    {
        return compress_meta._GetPreserveSamplePosDuringOverlap();
    }

    __aicore__ inline uint32_t CalculateCompressTokenOffsetInSample()
    {
        return sample_context.GetSampleHeadOffset();
    }

    /// @brief NSACompress Op调用Wrapper. 判断本次UB 上数据Compute计算完能否压缩出一个完整Compress Token
    /// @return
    __aicore__ inline CompressState CheckSeqCompressTokenFinished()
    {
        return compress_meta._CheckCompressTokenFinished();
    }

    /// @brief UB上执行一次subTiling Token压缩，更新输出CompressToken元数据信息
    ///        具体包括 token_processing_lenth & weight_offset & CompressState; 不更新compress_token_in_sample_offset
    /// @param subtiling UB Tiling
    /// @param tiling NSACompress Tiling相关信息
    /// @return
    __aicore__ inline int32_t UpdateCompressTokenMetadata(NSACompressTiling *tiling, SubTilingInfo *subtiling,
                                                          uint32_t cur_compress_len)
    {
        uint32_t token_len = cur_compress_len;
        if (compress_meta.GetCurTokenProccessing() + token_len <= compress_meta.GetCompressBlockSize()) {
            compress_meta.UpdateCurTokenProccessing(token_len);

            uint32_t next_offset = (compress_meta._GetWeightOffset(WeightOffsetType::TOKEN_OFFSET) + token_len) %
                                   tiling->compressBlockSize;
            compress_meta.UpdateWeightOffset(next_offset);

            if (compress_meta.GetCurTokenProccessing() < compress_meta.GetCompressBlockSize()) {
                compress_meta.SetCompressState(CompressState::COMPRESS_TOKEN_PROCESSING);
            }
            return NSASuccess;
        } else {
            return NSAFAILED;
        }
    }

    __aicore__ inline void UpdateCompletedCompressTokenMetadata(SingleTokenMetadata *meta, uint32_t tail_lenth,
                                                                uint32_t overlap_num, NSACompressTiling *tiling)
    {
        // （token_processing_lenth|compress_token_in_sample_offset|token_state)
        uint32_t new_sample_offset =
            compress_meta._GetPreserveSamplePosDuringOverlap() + overlap_num * tiling->compressStride;
        CompressState state =
            tail_lenth == 0 ? CompressState::COMPRESS_TOKEN_INITIATED : CompressState::COMPRESS_TOKEN_PROCESSING;
        if (tail_lenth > 0 && tail_lenth <= overlap_num * tiling->compressStride) {
            tail_lenth = 0;
            state = CompressState::COMPRESS_TOKEN_INITIATED;
        }
        compress_meta.RefreshSingleCompressionTokenMetadata(meta, tail_lenth, new_sample_offset, state);
    }

    /// @brief UB上执行一次subTiling Token压缩，更新当前Core处理的Sample offset相关信息
    /// @param subtiling
    /// @param tiling
    /// @return
    __aicore__ inline void UpdateSampleContext(SubTilingInfo *subtiling, NSACompressTiling *tiling,
                                               uint32_t cur_compress_len)
    {
        uint32_t len = cur_compress_len;
        sample_context.UpdateSampleHead(len, tiling);
    }

    /// @brief NSACompress Op调用Wrapper. 获取本次compute时对应的Compress Token状态
    /// @return
    __aicore__ inline CompressState GetCompressState()
    {
        return compress_meta._GetCompressState();
    }

    /// @brief
    /// @return
    __aicore__ inline uint32_t GetWeightOffset(WeightOffsetType offset_type, SubTilingInfo *subtiling = nullptr)
    {
        return compress_meta._GetWeightOffset(offset_type, subtiling);
    }

    __aicore__ inline uint32_t GetProcessingLenth()
    {
        return compress_meta._GetProcessingLenth();
    }

    __aicore__ inline int32_t GetRemainingLenth()
    {
        return compress_meta._GetRemainingLenth();
    }

    __aicore__ inline int32_t GetSampleLen()
    {
        return sample_context._GetSampleLen();
    }

    __aicore__ inline int32_t GetSampleId()
    {
        return sample_context._GetSampleId();
    }

    __aicore__ inline int32_t GetSampleOffset()
    {
        return sample_context._GetSampleOffset();
    }

    __aicore__ inline int32_t ContextCheckSubTilingOverlap(uint32_t offset, uint32_t len)
    {
        // overlap_mata start: overlap_meta[i].compress_token_in_sample_offset. len = compressBlockSize
        // cur_sub_kv: start: offset, len = sub_kv_len
        if (offset + len <= compress_meta.compress_token_in_sample_offset ||
            compress_meta.compress_token_in_sample_offset + compress_meta.compressBlockSize <= offset) {
            return NO_OVERLAP;
        }
        return HAS_OVERLAP;
    }
};

struct OverlapBufferManager_st {
    uint32_t overlap_num = 0;
    uint32_t overlap_buffer_size = 0;
    uint32_t overlap_idx = 0;
    int32_t overlapbuffer_size = 0;
    AscendC::TBuf<AscendC::TPosition::VECCALC> OverlapBuffer;
    AscendC::LocalTensor<float> overlapLocal;
    SingleTokenMetadata overlap_meta[MAX_OVERLAP_NUM];
    struct SequenceManager seq_context[MAX_OVERLAP_NUM];

    __aicore__ inline int32_t CheckSubTilingOverlap(int overlap_idx, int32_t sample_id, int32_t offset, uint32_t len,
                                                    SubTilingInfo *subptr, struct CompSingleCoreInfo *pcore)
    {
        int result = HAS_OVERLAP;
        if (sample_id != seq_context[overlap_idx].GetSampleId()) {
            result = NO_OVERLAP;
        }

        // sub_kv offset + len < 当前overlap 起始位置 + token_processing_lenth || sub_kv offset >= 当前overlap 起始位置
        // + compressBlockSize sub_kv offset + len < 当前overlap 起始位置 + token_processing_lenth
        uint32_t overlap_preserve_offset = seq_context[overlap_idx].GetPreserveSamplePosDuringOverlap();
        uint32_t compressBlockSize = seq_context[overlap_idx].GetCompressMeta().compressBlockSize;
        uint32_t compress_block_processing_lenth = seq_context[overlap_idx].GetProcessingLenth();
        if (overlap_preserve_offset + compressBlockSize <= offset ||
            offset + len <= overlap_preserve_offset + compress_block_processing_lenth) {
            result = NO_OVERLAP;
        }
        return result;
    }

    __aicore__ inline void UpdateOverlapIdx(uint32_t delta)
    {
        overlap_idx = (overlap_idx + delta) % overlap_num;
    }

    __aicore__ inline int32_t InitOverlapMgt(AscendC::TPipe *pipe, NSACompressTiling *tiling, SubTilingInfo *subtiling)
    {
        {
            overlap_idx = 0;
            overlap_num = tiling->maxOverlapNum;
            overlap_buffer_size = overlap_num * subtiling->GetSubTilingKvDim() * sizeof(float);
            pipe->InitBuffer(OverlapBuffer, overlap_buffer_size);
        }
        return NSASuccess;
    }
};

} // namespace NASCompress

#endif // NSA_COMPRESS_SEQ_MANAGER_H