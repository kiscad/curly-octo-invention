/* *
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/* !
 * \file moe_v2_expert_token_out_simt.h
 * \brief
 */
#ifndef MOE_V2_EXPERT_TOKEN_OUT_SIMT_H
#define MOE_V2_EXPERT_TOKEN_OUT_SIMT_H

#include "moe_v2_common.h"

namespace MoeInitRoutingV2 {
using namespace AscendC;

class MoeV2ExpertTokenOutSimt {
public:
    __aicore__ inline MoeV2ExpertTokenOutSimt(){};
    template <typename TilingData>
    __aicore__ inline void Init(GM_ADDR expertTokensCountOrCumsum, GM_ADDR expertTokensBeforeCapacity,
        GM_ADDR expandedRowIdx, GM_ADDR workspace, const TilingData *tilingData, TPipe *tPipe);
    template <bool CALCHIST = true> __aicore__ inline void Process();

private:
    __aicore__ inline void SyncAll();
    __aicore__ inline void InitLocal();
    __aicore__ inline void TokensComputeSimt() const;
    __aicore__ inline void CumsumComputeSimt() const;
    __aicore__ inline void ExpertFirstIndexComputeSimt() const;

private:
    TPipe *pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> expertIdCunsumTBuf_;

    GlobalTensor<int32_t> expandedRowIdxGmGT_;
    __gm__ int32_t *expandedRowIdxGm_;
    __gm__ int32_t *expandedExpertIdxGm_;
    __gm__ int32_t *expertTokensBeforeCapacityGm_;
    __gm__ int32_t *expertTokensCountOrCumsumGm_;
    GlobalTensor<int32_t> expertTokensCountOrCumsumGmOut;
    __gm__ int32_t *expertFirstIndexGm_;

    LocalTensor<int32_t> lastExpertIdCunsum_;
    __ubuf__ int32_t *lastExpertIdCunsumAddr_;

    const MoeV2GatherOutComputeTilingData *srcToDstTilingData;

    int64_t coreNum_;
    int64_t blockIdx_;
    int64_t totalLength_;
    int64_t coreRows_;
    int64_t perLoopRows_;
    int64_t lastLoopRows_;
    int64_t expertNum_;
    int64_t dropPadMode_ = 0;
    int64_t expertTokensCountOrCumsumFlag_ = 0;
    int64_t expertTokensBeforeCapacityFlag_ = 0;
    int32_t startIndex_;
    int64_t needCoreNum_ = 0;
    int32_t threadNum_;
    bool expertCount_ = false;
    bool expertCumsum_ = false;
};

__aicore__ inline void MoeV2ExpertTokenOutSimt::InitLocal()
{
    // expandedRowIdx initialized to -1, which is used in the src_to_dst_with_capacity step.
    // use this step SyncAll to synchronize every core data
    if (this->dropPadMode_ == 0) {
        return;
    }
    InitOutput(expandedRowIdxGmGT_[this->startIndex_], this->coreRows_, static_cast<int32_t>(-1));
}

__aicore__ inline void MoeV2ExpertTokenOutSimt::SyncAll()
{
    if (this->coreNum_ == 1) {
        return;
    }
#ifndef __CCE_KT_TEST__
    AscendC::SyncAll();
#endif
}

template <typename TilingData>
__aicore__ inline void MoeV2ExpertTokenOutSimt::Init(GM_ADDR expertTokensCountOrCumsum,
    GM_ADDR expertTokensBeforeCapacity, GM_ADDR expandedRowIdx, GM_ADDR workspace, const TilingData *tilingData,
    TPipe *tPipe)
{
    this->pipe = tPipe;
    this->blockIdx_ = GetBlockIdx();

    this->coreNum_ = tilingData->coreNum;
    this->totalLength_ = tilingData->n * tilingData->k;
    this->srcToDstTilingData = &(tilingData->srcToDstComputeParamsOp);
    this->expertNum_ = tilingData->expertNum;
    this->dropPadMode_ = tilingData->dropPadMode;
    this->expertTokensCountOrCumsumFlag_ = tilingData->expertTokensCountOrCumsumFlag;
    this->expertTokensBeforeCapacityFlag_ = tilingData->expertTokensBeforeCapacityFlag;
    this->needCoreNum_ = this->srcToDstTilingData->needCoreNum;

    this->startIndex_ = this->blockIdx_ * this->srcToDstTilingData->perCoreRows;

    if (this->blockIdx_ == this->needCoreNum_ - 1) {
        this->coreRows_ = this->srcToDstTilingData->lastCoreRows;
        this->perLoopRows_ = this->srcToDstTilingData->lastCorePerLoopRows;
        this->lastLoopRows_ = this->srcToDstTilingData->lastCoreLastLoopRows;
    } else {
        this->coreRows_ = this->srcToDstTilingData->perCoreRows;
        this->perLoopRows_ = this->srcToDstTilingData->perCorePerLoopRows;
        this->lastLoopRows_ = this->srcToDstTilingData->perCoreLastLoopRows;
    }
    this->threadNum_ = this->coreRows_ > THREAD_NUM ? THREAD_NUM : this->coreRows_;

    expandedRowIdxGmGT_.SetGlobalBuffer((__gm__ int32_t *)expandedRowIdx, Align(this->totalLength_, sizeof(int32_t)));
    expandedRowIdxGm_ = (__gm__ int32_t *)expandedRowIdx;

    if (this->dropPadMode_ == DROPLESS_MODE && this->expertTokensCountOrCumsumFlag_ > EXERPT_TOKENS_NONE) {
        if (this->expertTokensCountOrCumsumFlag_ == EXERPT_TOKENS_COUNT) {
            expertTokensBeforeCapacityGm_ = (__gm__ int32_t *)expertTokensCountOrCumsum;
            this->expertCount_ = true;
        } else {
            expertTokensCountOrCumsumGm_ = (__gm__ int32_t *)expertTokensCountOrCumsum;
            expertTokensCountOrCumsumGmOut.SetGlobalBuffer((__gm__ int32_t *)expertTokensCountOrCumsum,
                this->expertNum_);
            this->expertCumsum_ = true;
        }
    }

    if (this->dropPadMode_ == DROP_PAD_MODE && this->expertTokensBeforeCapacityFlag_ == EXERPT_TOKENS_BEFORE_CAPACITY) {
        expertTokensBeforeCapacityGm_ = (__gm__ int32_t *)expertTokensBeforeCapacity;
        this->expertCount_ = true;
    }

    expertFirstIndexGm_ = (__gm__ int32_t *)workspace + Align(this->totalLength_, sizeof(int32_t)) * 2;
    expandedExpertIdxGm_ = (__gm__ int32_t *)workspace;
    pipe->InitBuffer(expertIdCunsumTBuf_, BLOCK_BYTES);
    lastExpertIdCunsum_ = expertIdCunsumTBuf_.Get<int32_t>();
    lastExpertIdCunsumAddr_ = (__ubuf__ int32_t *)lastExpertIdCunsum_.GetPhyAddr();
}


__aicore__ inline void MoeV2ExpertTokenOutSimt::ExpertFirstIndexComputeSimt() const
{
    for (int32_t index = static_cast<int32_t>(Simt::GetThreadIdx()); index < static_cast<int32_t>(this->coreRows_);
        index += static_cast<int32_t>(Simt::GetThreadNum())) {
        int64_t curIndex = index + this->startIndex_;
        int32_t curExpertId = expandedExpertIdxGm_[curIndex];
        if (curIndex == 0) {
            expertFirstIndexGm_[curExpertId] = 0;
        }
        if (curIndex == this->totalLength_ - 1) {
            return;
        }
        int64_t nextIndex = curIndex + 1;
        int32_t nextExpertId = expandedExpertIdxGm_[nextIndex];
        if (curExpertId != nextExpertId) {
            expertFirstIndexGm_[nextExpertId] = nextIndex;
        }
    }
}

__aicore__ inline void MoeV2ExpertTokenOutSimt::TokensComputeSimt() const
{
    for (int32_t index = static_cast<int32_t>(Simt::GetThreadIdx()); index < static_cast<int32_t>(this->coreRows_);
        index += static_cast<int32_t>(Simt::GetThreadNum())) {
        int64_t curIndex = index + this->startIndex_;
        int64_t nextIndex = curIndex + 1;
        int32_t curExpertId = expandedExpertIdxGm_[curIndex];
        if (curIndex == this->totalLength_ - 1) { // 最后一个数
            expertTokensBeforeCapacityGm_[curExpertId] = nextIndex - expertFirstIndexGm_[curExpertId];
            return;
        }
        int32_t nextExpertId = expandedExpertIdxGm_[nextIndex];
        if (curExpertId != nextExpertId) {
            expertTokensBeforeCapacityGm_[curExpertId] = nextIndex - expertFirstIndexGm_[curExpertId];
        }
    }
}

__aicore__ inline void MoeV2ExpertTokenOutSimt::CumsumComputeSimt() const
{
    for (int32_t index = static_cast<int32_t>(Simt::GetThreadIdx<0>()); index < static_cast<int32_t>(this->coreRows_);
        index += static_cast<int32_t>(Simt::GetThreadNum<0>())) {
        int64_t curIndex = this->startIndex_ + index;
        int32_t curExpertId = expandedExpertIdxGm_[curIndex];
        if (curIndex == this->totalLength_ - 1) { // 最后一个数
            if (Simt::GetThreadIdx<1>() == 0) {
                lastExpertIdCunsumAddr_[0] = curExpertId;
                lastExpertIdCunsumAddr_[1] = curIndex + 1;
            }
            return;
        }
        int32_t nextExpertId = expandedExpertIdxGm_[curIndex + 1];
        if (curExpertId != nextExpertId) {
            int32_t count = nextExpertId - curExpertId;
            int32_t num = Simt::GetThreadIdx<1>();
            for (; num < count; num += Simt::GetThreadNum<1>()) {
                expertTokensCountOrCumsumGm_[curExpertId + num] = curIndex + 1;
            }
        }
    }
}

template <bool CALCHIST> __aicore__ inline void MoeV2ExpertTokenOutSimt::Process()
{
    if (this->blockIdx_ < this->needCoreNum_) {
        InitLocal();
    }

    if (this->blockIdx_ < this->needCoreNum_) {
        ParallelEXE(this->threadNum_, ExpertFirstIndexComputeSimt);
    }

    this->SyncAll();

    if constexpr (!CALCHIST) {
        return;
    }

    if (this->expertCount_ && this->blockIdx_ < this->needCoreNum_) {
        ParallelEXE(this->threadNum_, TokensComputeSimt);
    }

    if (this->expertCumsum_ && this->blockIdx_ < this->needCoreNum_) {
        int32_t threadDimY = THREAD_NUM / this->threadNum_ > MAX_THREAD_DIM_Y_NUM ? MAX_THREAD_DIM_Y_NUM : THREAD_NUM / this->threadNum_;
        ParallelDim2EXE(this->threadNum_, threadDimY, CumsumComputeSimt);
    }

    if (this->expertCumsum_ && this->blockIdx_ == this->needCoreNum_ - 1) {
        int32_t expertId = lastExpertIdCunsumAddr_[0];
        int32_t cunsumNum = lastExpertIdCunsumAddr_[1];
        int32_t count = expertNum_ - expertId;
        if (count > 0) {
            InitOutput(expertTokensCountOrCumsumGmOut[expertId], static_cast<uint32_t>(count), cunsumNum);
        }
    }
}
} // namespace MoeInitRoutingV2
#endif // MOE_V2_EXPERT_TOKEN_OUT_SIMT_H