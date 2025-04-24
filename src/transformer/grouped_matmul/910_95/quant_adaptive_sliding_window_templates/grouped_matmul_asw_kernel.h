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
 * \file grouped_matmul_asw_kernel.h
 * \brief
 */
#ifndef GROUPED_MATMUL_ASW_KERNEL_H
#define GROUPED_MATMUL_ASW_KERNEL_H

#include "quant_asw_block_sch.h"
#include "../../grouped_matmul_utils.h"
#include "quant_utils.h"

constexpr uint64_t CUBE_BLOCK = 16;
constexpr uint64_t INNER_AXIS_MIN_SPLIT_VAL = 64;

#define LOCAL_TEMPLATE_CLASS_PARAMS                                                                              \
    template <class xType, class wType, class biasType, class scaleType, class yType, CubeFormat wFormat,        \
              bool aTrans, bool bTrans>
#define LOCAL_TEMPLATE_FUNC_PARAMS xType, wType, biasType, scaleType, yType, wFormat, aTrans, bTrans
namespace AscendC {

LOCAL_TEMPLATE_CLASS_PARAMS
class GmmASWKernel {
public:
    __aicore__ inline GmmASWKernel() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR scale,
                                GM_ADDR groupList, GM_ADDR perTokenScale, GM_ADDR y,
                                GM_ADDR workspace, const GMMBaseParams* __restrict gmmBaseParamsIn,
                                const TCubeTiling* __restrict mmTilingDataIn, TILING_TYPE* gmmArrayAddrIn, TPipe *que);
    __aicore__ inline void Process();

protected:
    __aicore__ inline void UpdateMMGlobalAddr();
    __aicore__ inline void SetMNK(int32_t splitValue, uint32_t groupIdx, int32_t &mSize, int32_t &nSize,
                                  int32_t &kSize);
    __aicore__ inline void CalcTailTile(uint64_t mTail, uint64_t nTail);
    __aicore__ inline void SetMMParaAndCompute();
    __aicore__ inline bool IsLastGroupAndNeedSplit(uint32_t groupIdx);
    __aicore__ inline bool IsLastGroupAndRound(uint32_t groupIdx, uint64_t roundIdx);

    uint32_t blockIdx_;
    uint32_t groupNum_;
    int32_t preOffset_;
    const TCubeTiling* __restrict mmTilingData_;
    const GMMBaseParams* __restrict gmmBaseParams_;

    TILING_TYPE* mListGm_;
    TILING_TYPE* kListGm_;
    TILING_TYPE* nListGm_;

    GlobalTensor<xType> xGlobal_;
    GlobalTensor<wType> wGlobal_;
    GlobalTensor<yType> yGlobal_;
    GlobalTensor<int64_t> biasGlobal_;
    GlobalTensor<int64_t> groupListGlobal_;
    GlobalTensor<float8_e8m0_t> scaleAGlobal_;
    GlobalTensor<scaleType> scaleBGlobal_;

    // dynamic输入输出需要地址，再按照group依次读取二级指针
    GM_ADDR xTensorPtr_;
    GM_ADDR weightTensorPtr_;
    GM_ADDR biasTensorPtr_;
    GM_ADDR scaleTensorPtr_;
    GM_ADDR groupListPtr_;
    GM_ADDR yTensorPtr_;
    GroupedMatmul::QuantASWBlockSch block_;

    // mxType定义
    using aType =
        matmul::MatmulTypeWithScale<AscendC::TPosition::GM, AscendC::TPosition::GM, CubeFormat::ND, xType, aTrans>;
    using bType = matmul::MatmulTypeWithScale<AscendC::TPosition::GM, AscendC::TPosition::GM, wFormat, wType, bTrans>;
    using cType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, yType>;
    using biasMatmulType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, biasType>;
    matmul::MatmulImpl<aType, bType, cType, biasMatmulType, QuantUtils::MM_CFG_NO_PRELOAD_OPEN_UNIT_FLAG,
                       MatmulCallBackFunc<nullptr, nullptr, nullptr>, AscendC::Impl::Detail::MatmulWithScalePolicy>
        mm_;
};

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::Init(GM_ADDR x, GM_ADDR weight, GM_ADDR bias,
                                                                      GM_ADDR scale, GM_ADDR groupList,
                                                                      GM_ADDR perTokenScale, GM_ADDR y,
                                                                      GM_ADDR workspace,
                                                                      const GMMBaseParams* __restrict gmmBaseParamsIn,
                                                                      const TCubeTiling* __restrict mmTilingDataIn,
                                                                      TILING_TYPE* gmmArrayAddrIn, TPipe *que)
{
    if ASCEND_IS_AIV {
        return;
    }
    mmTilingData_ = mmTilingDataIn;
    gmmBaseParams_ = gmmBaseParamsIn;
    blockIdx_ = GetBlockIdx();
    groupNum_ = gmmBaseParams_->groupNum;
    mm_.SetSubBlockIdx(0);
    mm_.Init(mmTilingData_, que);
    block_.template Init<true>(mmTilingData_, blockIdx_);
    xTensorPtr_ = x;
    weightTensorPtr_ = weight;
    biasTensorPtr_ = bias;
    scaleTensorPtr_ = scale;
    groupListPtr_ = groupList;
    yTensorPtr_ = y;
    if constexpr (QuantUtils::IsMxType<scaleType>()) {
        scaleAGlobal_.SetGlobalBuffer((__gm__ float8_e8m0_t*)perTokenScale);
    }
    if (groupList != nullptr) {
        groupListGlobal_.SetGlobalBuffer((__gm__ int64_t*)groupList);
    }
    mListGm_ = gmmArrayAddrIn;
    kListGm_ = gmmArrayAddrIn + GROUPED_MATMUL::MKN_LIST_LEN;
    nListGm_ = gmmArrayAddrIn + GROUPED_MATMUL::MKN_LIST_LEN * 2; // 2: mListGm_ + kListGm_
}

// 更新每个group的global地址
LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::UpdateMMGlobalAddr()
{
    if constexpr (QuantUtils::IsMxType<scaleType>()) {
        scaleBGlobal_.SetGlobalBuffer(GROUPED_MATMUL::GetTensorAddr<float8_e8m0_t>(0, scaleTensorPtr_) +
                                          block_.params_.wScaleGroupAddrOffset);
    }

    xGlobal_.SetGlobalBuffer(GROUPED_MATMUL::GetTensorAddr<xType>(0, xTensorPtr_) + block_.params_.aGroupAddrOffset);
    wGlobal_.SetGlobalBuffer(GROUPED_MATMUL::GetTensorAddr<wType>(0, weightTensorPtr_) +
                                block_.params_.bGroupAddrOffset);
    yGlobal_.SetGlobalBuffer(GROUPED_MATMUL::GetTensorAddr<yType>(0, yTensorPtr_) + block_.params_.cGroupAddrOffset);
}

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::SetMNK(int32_t splitValue, uint32_t groupIdx,
                                                                        int32_t &mSize, int32_t &nSize,
                                                                        int32_t &kSize) {
    uint32_t singleWeight = gmmBaseParams_->singleWeight;
    uint32_t singleX = gmmBaseParams_->singleX;
    uint32_t singleY = gmmBaseParams_->singleY;
    bool isAllSingleTensor = singleWeight == 1 && singleX == 1 && singleY == 1;
    uint32_t valueIdx = isAllSingleTensor ? 0 : groupIdx;
    if (gmmBaseParams_->groupType == 0) {
        mSize = splitValue;
        kSize = kListGm_[valueIdx];
        nSize = nListGm_[valueIdx];
        return;
    }

    if (gmmBaseParams_->groupType == 2) {
        mSize = mListGm_[valueIdx];
        kSize = splitValue;
        nSize = nListGm_[valueIdx];
        return;
    }

    mSize = mListGm_[groupIdx];
    kSize = kListGm_[groupIdx];
    nSize = nListGm_[groupIdx];
    return;
}

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::CalcTailTile(uint64_t mTail, uint64_t nTail)
{
    // 计算实际 base 块数
    uint64_t tailCnt = block_.GetEndBlockIdx() + 1;
    // 计算可切分数
    uint64_t remainTile = mmTilingData_->usedCoreNum / tailCnt;
    if (remainTile <= 1) {
        return;
    }

    // 初始化最小 tile 大小
    uint64_t mMin = CUBE_BLOCK;
    uint64_t nMin = CUBE_BLOCK;

    // 根据矩阵是否转置调整最小 tile 大小
    if constexpr (aTrans) {
        mMin = INNER_AXIS_MIN_SPLIT_VAL;
    }
    if constexpr (!bTrans) {
        nMin = INNER_AXIS_MIN_SPLIT_VAL;
    }

    // 计算 mTile 和 nTile，尽可能让m,n方向切分数一致
    uint64_t mTile = GROUPED_MATMUL::Min(QuantUtils::CeilDiv(mTail, mMin), remainTile);
    uint64_t nTile = GROUPED_MATMUL::Min(QuantUtils::CeilDiv(nTail, nMin), remainTile);
    while (mTile * nTile > remainTile) {
        if (mTile >= nTile) {
            mTile -= 1;
        } else {
            nTile -= 1;
        }
    }
    block_.params_.mTailTile = mTile;
    block_.params_.nTailTile = nTile;
}

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline bool GmmASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::IsLastGroupAndNeedSplit(uint32_t groupIdx)
{
    // 2: 剩一半及以上核数时才考虑尾块切分
    return groupIdx == groupNum_ - 1 && (block_.GetEndBlockIdx() + 1) <= mmTilingData_->usedCoreNum / 2;
}

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline bool GmmASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::IsLastGroupAndRound(uint32_t groupIdx,
                                                                                     uint64_t roundIdx)
{
    return groupIdx == groupNum_ - 1 && roundIdx == block_.params_.round - 1 && blockIdx_ <= block_.GetEndBlockIdx();
}

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::Process()
{
    if ASCEND_IS_AIV {
        return;
    }
    if (gmmBaseParams_->groupType != -1) {  // -1: no split
        if (unlikely(groupListPtr_ == nullptr)) {
            return;
        }
        preOffset_ = 0;
    }

    for (uint32_t groupIdx = 0; groupIdx < groupNum_; ++groupIdx) {
        int32_t mSize = 0;
        int32_t nSize = 0;
        int32_t kSize = 0;
        // 更新group内的输入参数M,N,K
        int32_t splitValue = GROUPED_MATMUL::GetSplitValueFromGroupList(groupIdx, preOffset_, gmmBaseParams_,
                                                                        groupListGlobal_);
        SetMNK(splitValue, groupIdx, mSize, nSize, kSize);
        block_.template UpdateGroupOffset<QuantUtils::IsMxType<scaleType>()>(mSize, nSize, kSize);
        if (mSize <= 0 || kSize <= 0 || nSize <= 0) {
            continue;
        }
        block_.template UpdateGroupParams<true>();
        // 最后一个group最后一轮是否进一步切分以使用更多的核数
        if (IsLastGroupAndNeedSplit(groupIdx)) {
            CalcTailTile(block_.params_.mBaseTail, block_.params_.nBaseTail);
            block_.UpdateTailTile();
        }

        UpdateMMGlobalAddr();
        for (uint64_t roundIdx = 0; roundIdx < block_.params_.round; ++roundIdx) {
            bool isLastGroupRound = IsLastGroupAndRound(groupIdx, roundIdx);
            block_.template UpdateBasicIndex<true>(roundIdx, isLastGroupRound);
            // 1. Set single core param
            block_.UpdateBlockParams(roundIdx, isLastGroupRound);
            if (block_.params_.singleCoreM <= 0 || block_.params_.singleCoreN <= 0) {
                continue;
            }
            // 2. compute offset
            block_.template CalcGMOffset<aTrans, bTrans>();
            // 3. set offset and compute
            SetMMParaAndCompute();
        }
    }
}

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::SetMMParaAndCompute()
{
    if ASCEND_IS_AIV {
        return;
    }
    mm_.SetSingleShape(block_.params_.singleCoreM, block_.params_.singleCoreN, mmTilingData_->Ka);
    if constexpr (QuantUtils::IsMxType<scaleType>()) {
        mm_.SetTensorScaleA(scaleAGlobal_[block_.offset_.offsetPerTokenScale]);
        mm_.SetTensorScaleB(scaleBGlobal_[block_.offset_.offsetScale]);
    }
    mm_.SetTensorA(xGlobal_[block_.offset_.offsetA], aTrans);
    mm_.SetTensorB(wGlobal_[block_.offset_.offsetB], bTrans);
    mm_.Iterate();
    mm_.GetTensorC(yGlobal_[block_.offset_.offsetC]);
}
}
#endif // GROUPED_MATMUL_ASW_KERNEL_H