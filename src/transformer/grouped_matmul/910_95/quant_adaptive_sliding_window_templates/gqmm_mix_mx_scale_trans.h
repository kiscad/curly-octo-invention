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
 * \file gqmm_mix_mx_scale_trans.h
 * \brief
 */
#ifndef GQMM_MIX_MX_SCALE_TRANS_H
#define GQMM_MIX_MX_SCALE_TRANS_H

#include "quant_block_sch.h"
#include "quant_utils.h"
#include "../../grouped_matmul_utils.h"

namespace AscendC {

LOCAL_TEMPLATE_CLASS_PARAMS
class GmmMixMxScaleTransASWKernel {
public:
    __aicore__ inline GmmMixMxScaleTransASWKernel()
    {
    }
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR scale, GM_ADDR groupList,
                                GM_ADDR perTokenScale, GM_ADDR y, GM_ADDR workspace,
                                const GMMQuantParams *__restrict gmmBaseParamsIn,
                                const TCubeTiling *__restrict mmTilingDataIn, TILING_TYPE *gmmArrayAddrIn, TPipe *que);
    __aicore__ inline void Process();

protected:
    __aicore__ inline void UpdateMMGlobalAddr();
    __aicore__ inline void SetMNK(uint32_t groupIdx, int32_t &mSize, int32_t &nSize, int32_t &kSize);
    __aicore__ inline void CalcTailTile(uint64_t mTail, uint64_t nTail);
    __aicore__ inline bool IsLastGroupAndNeedSplit(uint32_t groupIdx);
    __aicore__ inline bool IsLastGroupAndRound(uint32_t groupIdx, uint64_t roundIdx);
    __aicore__ inline void SetMMParaAndCompute(bool scaleL1DBSwitch, bool enPartialSum, LocalTensor<uint8_t> &aL1Local,
                                               LocalTensor<uint8_t> &bL1Local);
    __aicore__ inline void InitLocalBuffer(TPipe *que);
    __aicore__ inline void InitOutputWithZero(int32_t mSize, int32_t nSize, bool &isKZeroInit);
    __aicore__ inline void ComputeFullK(bool &scaleL1DBSwitch, uint64_t kSize, uint64_t kLoops, uint64_t eachK,
                                        uint64_t mainSingleK);
    __aicore__ inline void TransScale(bool scaleL1DBSwitch, uint32_t singleK, LocalTensor<uint8_t> &aL1Local,
                                      LocalTensor<uint8_t> &bL1Local);
    __aicore__ inline void CopyScaleAFromGm2Ub(uint32_t kSize);
    __aicore__ inline void CopyScaleBFromGm2Ub(uint32_t kSize);
    __aicore__ inline void CopyScaleFromUb2L1(const ConfusionTransposeTiling &transTiling,
                                              LocalTensor<uint8_t> &aL1Local, LocalTensor<uint8_t> &bL1Local);
    __aicore__ inline void End();
    __aicore__ inline void NotifyCube(uint16_t flagId)
    {
        AscendC::CrossCoreSetFlag<QuantUtils::SYNC_AIC_AIV_MODE, PIPE_MTE3>(flagId);
    }
    __aicore__ inline void WaitForVector(uint16_t flagId)
    {
        AscendC::CrossCoreWaitFlag<QuantUtils::SYNC_AIC_AIV_MODE, PIPE_MTE1>(flagId);
        AscendC::CrossCoreWaitFlag<QuantUtils::SYNC_AIC_AIV_MODE, PIPE_MTE1>(flagId + QuantUtils::FLAG_ID_MAX);
    }
    __aicore__ inline void NotifyVector(uint16_t flagId)
    {
        AscendC::CrossCoreSetFlag<QuantUtils::SYNC_AIC_AIV_MODE, PIPE_MTE1>(flagId);
        AscendC::CrossCoreSetFlag<QuantUtils::SYNC_AIC_AIV_MODE, PIPE_MTE1>(flagId + QuantUtils::FLAG_ID_MAX);
    }
    __aicore__ inline void WaitForCube(uint16_t flagId)
    {
        AscendC::CrossCoreWaitFlag<QuantUtils::SYNC_AIC_AIV_MODE, PIPE_MTE3>(flagId);
    }

    uint32_t blockIdx_;
    uint32_t subBlockIdx_;
    uint32_t groupNum_;
    int8_t groupType_;
    uint8_t groupListType_;
    int32_t preOffset_;
    uint32_t scaleFactor_;
    uint32_t scaleTransLoops_;
    const TCubeTiling *__restrict mmTilingData_;
    const GMMQuantParams *__restrict gmmQuantParams_;

    TILING_TYPE *mListGm_;
    TILING_TYPE *kListGm_;
    TILING_TYPE *nListGm_;

    GlobalTensor<xType> xGlobal_;
    GlobalTensor<wType> wGlobal_;
    GlobalTensor<yType> yGlobal_;
    GlobalTensor<biasType> biasGlobal_;
    GlobalTensor<int64_t> groupListGlobal_;
    GlobalTensor<float8_e8m0_t> scaleAGlobal_;
    GlobalTensor<scaleType> scaleBGlobal_;

    // 两个scale需要用到ub输入输出和L1
    TQue<QuePosition::A1, 1> aL1Que_;
    TQue<QuePosition::A1, 1> bL1Que_;
    // aiv0: scaleA; aiv1: scaleB
    TQue<QuePosition::VECIN, 1> inQue_;
    TQue<QuePosition::VECOUT, 1> outQue_;
    TBuf<TPosition::VECCALC> initBuff_;

    // L1
    LocalTensor<uint8_t> aL1LocalPing_;
    LocalTensor<uint8_t> aL1LocalPong_;
    LocalTensor<uint8_t> bL1LocalPing_;
    LocalTensor<uint8_t> bL1LocalPong_;
    // ub
    LocalTensor<yType> initLocal_;

    // dynamic输入输出需要地址，再按照group依次读取二级指针
    GM_ADDR xTensorPtr_;
    GM_ADDR weightTensorPtr_;
    GM_ADDR biasTensorPtr_;
    GM_ADDR scaleTensorPtr_;
    GM_ADDR groupListPtr_;
    GM_ADDR yTensorPtr_;
    GroupedMatmul::QuantASWBlockSch block_;

    // mxType定义
    using aType = matmul::MatmulTypeWithScale<AscendC::TPosition::GM, AscendC::TPosition::TSCM, CubeFormat::ND, xType,
                                              aTrans, AscendC::TPosition::GM, CubeFormat::NZ, false,
                                              AscendC::TPosition::VECOUT>; // scaleA经过ub转换成NZ->L1
    using bType = matmul::MatmulTypeWithScale<AscendC::TPosition::GM, AscendC::TPosition::TSCM, wFormat, wType, bTrans,
                                              AscendC::TPosition::GM, CubeFormat::NZ, true,
                                              AscendC::TPosition::VECOUT>; // scaleA经过ub转换成NZ->L1
    using cType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, yType>;
    using biasMatmulType = matmul::MatmulType<AscendC::TPosition::GM, CubeFormat::ND, biasType>;
    matmul::MatmulImpl<aType, bType, cType, biasMatmulType, CFG_MDL, MatmulCallBackFunc<nullptr, nullptr, nullptr>,
                       AscendC::Impl::Detail::MatmulWithScalePolicy>
        mm_; // for k + iterate 不能开unit flag
};

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmMixMxScaleTransASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::Init(
    GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR scale, GM_ADDR groupList, GM_ADDR perTokenScale, GM_ADDR y,
    GM_ADDR workspace, const GMMQuantParams *__restrict gmmBaseParamsIn, const TCubeTiling *__restrict mmTilingDataIn,
    TILING_TYPE *gmmArrayAddrIn, TPipe *que)
{
    mmTilingData_ = mmTilingDataIn;
    gmmQuantParams_ = gmmBaseParamsIn;
    blockIdx_ = GetBlockIdx();
    if ASCEND_IS_AIV {
        blockIdx_ = blockIdx_ / AscendC::GetTaskRation();
    }
    subBlockIdx_ = AscendC::GetSubBlockIdx();
    groupNum_ = gmmQuantParams_->groupNum;
    groupType_ = gmmQuantParams_->groupType;
    groupListType_ = gmmQuantParams_->groupListType;
    // mx K轴分组需要让scaleFactorA与scaleFactorB相等，减少硬同步次数
    scaleFactor_ = mmTilingData_->mxTypePara & QuantUtils::MASK_SCALE_A_FACTOR;
    scaleTransLoops_ = 0; // 所有group的scaleA/B搬运次数
    // init local buffer, 需在mm Init(share mode)前，否则scaleL1和dataL1的L1地址都从0开始，精度异常
    InitLocalBuffer(que);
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
        scaleAGlobal_.SetGlobalBuffer((__gm__ float8_e8m0_t *)perTokenScale);
    }
    if (groupList != nullptr) {
        groupListGlobal_.SetGlobalBuffer((__gm__ int64_t *)groupList);
    }
    mListGm_ = gmmArrayAddrIn;
    kListGm_ = gmmArrayAddrIn + GROUPED_MATMUL::MKN_LIST_LEN;
    nListGm_ = gmmArrayAddrIn + GROUPED_MATMUL::MKN_LIST_LEN * 2; // 2: mListGm_ + kListGm_
}

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmMixMxScaleTransASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::InitLocalBuffer(TPipe *que)
{
    uint32_t kScaleL1 = mmTilingData_->baseK * mmTilingData_->stepKa / QuantUtils::MXFP_GROUP_SIZE * scaleFactor_;
    // scale fp8_e8m0, 1byte
    uint32_t scaleASize = mmTilingData_->baseM * kScaleL1;
    uint32_t scaleBSize = mmTilingData_->baseN * kScaleL1;
    // L1
    que->InitBuffer(aL1Que_, QuantUtils::BUFFER_SWITCH, scaleASize);
    que->InitBuffer(bL1Que_, QuantUtils::BUFFER_SWITCH, scaleBSize);
    aL1LocalPing_ = aL1Que_.AllocTensor<uint8_t>();
    aL1LocalPong_ = aL1Que_.AllocTensor<uint8_t>();
    bL1LocalPing_ = bL1Que_.AllocTensor<uint8_t>();
    bL1LocalPong_ = bL1Que_.AllocTensor<uint8_t>();
    if ASCEND_IS_AIV {
        if (subBlockIdx_ == 0) {
            que->InitBuffer(inQue_, QuantUtils::BUFFER_SWITCH, scaleASize);
            que->InitBuffer(outQue_, QuantUtils::BUFFER_SWITCH, scaleASize);
            que->InitBuffer(initBuff_, QuantUtils::MAX_REPEAT_TIMES * QuantUtils::UB_ALIGN_SIZE);
            initLocal_ = initBuff_.Get<yType>();
        } else {
            que->InitBuffer(inQue_, QuantUtils::BUFFER_SWITCH, scaleBSize);
            que->InitBuffer(outQue_, QuantUtils::BUFFER_SWITCH, scaleBSize);
        }
    }
}

// 更新每个group的global地址
LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmMixMxScaleTransASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::UpdateMMGlobalAddr()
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
__aicore__ inline void GmmMixMxScaleTransASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::SetMNK(uint32_t groupIdx,
                                                                                       int32_t &mSize, int32_t &nSize,
                                                                                       int32_t &kSize)
{
    int32_t splitValue =
        QuantUtils::GetSplitValueFromGroupList(groupIdx, preOffset_, groupType_, groupListType_, groupListGlobal_);
    switch (groupType_) {
        case (QuantUtils::SPLIT_M): {
            mSize = splitValue;
            uint32_t valueIdx = gmmQuantParams_->singleW == 1 ? 0 : groupIdx;
            kSize = kListGm_[valueIdx];
            nSize = nListGm_[valueIdx];
            break;
        }
        case (QuantUtils::SPLIT_K): {
            mSize = gmmQuantParams_->singleX == 1 ? mListGm_[0] : mListGm_[groupIdx];
            kSize = splitValue;
            nSize = gmmQuantParams_->singleW == 1 ? nListGm_[0] : nListGm_[groupIdx];
            break;
        }
        default: {
            mSize = mListGm_[groupIdx];
            kSize = kListGm_[groupIdx];
            nSize = nListGm_[groupIdx];
        }
    }
    return;
}

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmMixMxScaleTransASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::CalcTailTile(uint64_t mTail,
                                                                                             uint64_t nTail)
{
    // 计算实际 base 块数
    uint64_t tailCnt = block_.GetEndBlockIdx() + 1;
    // 计算可切分数
    uint64_t remainTile = mmTilingData_->usedCoreNum / tailCnt;
    if (remainTile <= 1) {
        return;
    }

    // 初始化最小 tile 大小
    uint64_t mMin = QuantUtils::CUBE_BLOCK;
    uint64_t nMin = QuantUtils::CUBE_BLOCK;

    // 根据矩阵是否转置调整最小 tile 大小
    if constexpr (aTrans) {
        mMin = QuantUtils::INNER_AXIS_MIN_SPLIT_VAL;
    }
    if constexpr (!bTrans) {
        nMin = QuantUtils::INNER_AXIS_MIN_SPLIT_VAL;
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
__aicore__ inline bool
GmmMixMxScaleTransASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::IsLastGroupAndNeedSplit(uint32_t groupIdx)
{
    // 2: 剩一半及以上核数时才考虑尾块切分
    return groupIdx == groupNum_ - 1 && (block_.GetEndBlockIdx() + 1) <= mmTilingData_->usedCoreNum / 2;
}

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline bool GmmMixMxScaleTransASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::IsLastGroupAndRound(uint32_t groupIdx,
                                                                                                    uint64_t roundIdx)
{
    return groupIdx == groupNum_ - 1 && roundIdx == block_.params_.round - 1 && blockIdx_ <= block_.GetEndBlockIdx();
}

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmMixMxScaleTransASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::Process()
{
    if (groupType_ != -1) { // -1: no split
        if (unlikely(groupListPtr_ == nullptr)) {
            return;
        }
        preOffset_ = 0;
    }
    uint32_t eachK = mmTilingData_->stepKa * mmTilingData_->baseK; // tiling决定，不变
    uint32_t mainSingleK = scaleFactor_ * eachK;  // 单轴不超过int32, tiling决定，不变
    bool scaleL1DBSwitch = false;
    bool isKZeroInit = false;
    // K轴分组，单-单-单场景，m,n相同
    for (uint32_t groupIdx = 0; groupIdx < groupNum_; ++groupIdx) {
        int32_t mSize;
        int32_t nSize;
        int32_t kSize;
        // 更新group内的输入参数M,N,K
        SetMNK(groupIdx, mSize, nSize, kSize);
        block_.template UpdateGroupOffset<scaleType>(mSize, nSize, kSize);
        if (mSize <= 0 || nSize <= 0) {
            continue;
        }
        if (kSize <= 0) {
            InitOutputWithZero(mSize, nSize, isKZeroInit);
            continue;
        }
        uint64_t kLoops = QuantUtils::CeilDiv(kSize, eachK);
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
            block_.template UpdateBlockParams<aTrans, bTrans>(roundIdx, isLastGroupRound);
            if (block_.params_.singleCoreM <= 0 || block_.params_.singleCoreN <= 0) {
                continue;
            }
            block_.template CalcGMOffset<aTrans, bTrans, scaleType>();
            ComputeFullK(scaleL1DBSwitch, kSize, kLoops, eachK, mainSingleK);
        }
    }
    End();
}

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmMixMxScaleTransASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::InitOutputWithZero(int32_t mSize,
                                                                                                   int32_t nSize,
                                                                                                   bool &isKZeroInit)
{
    if ASCEND_IS_AIC {
        return;
    }
    if (subBlockIdx_ == 1) { // 搬运共享带宽，只需要把aiv0的0搬到GM即可，也兼容aic:aiv=1:1的场景
        return;
    }
    // 仿照InitOutput接口取值
    uint64_t initSize = (QuantUtils::MAX_REPEAT_TIMES * ONE_BLK_SIZE) / sizeof(yType); // 能存放输出dtype的多少个元素
    uint64_t ySize = static_cast<uint64_t>(mSize) * nSize;
    uint64_t perCoreSize = QuantUtils::CeilDiv(ySize, mmTilingData_->usedCoreNum);
    perCoreSize = GROUPED_MATMUL::AlignUp<QuantUtils::UB_ALIGN_SIZE>(perCoreSize * sizeof(yType)) / sizeof(yType);
    initSize = QuantUtils::Min(initSize, perCoreSize);
    uint64_t realCoreNum =
        QuantUtils::Min(QuantUtils::CeilDiv(ySize, initSize), static_cast<uint64_t>(mmTilingData_->usedCoreNum));
    if (blockIdx_ >= realCoreNum) { // 多余核数返回，每个核上最少32B
        return;
    }
    if (!isKZeroInit) { // 第一次k==0时，需要初始化ub中buffer全0
        Duplicate<yType>(initLocal_, 0, initSize);
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        isKZeroInit = true;
    }
    uint64_t yOffset = perCoreSize * blockIdx_;
    uint64_t outCurSize = (blockIdx_ == realCoreNum - 1) ? (ySize - yOffset) : perCoreSize;
    uint64_t movRound = outCurSize / initSize;
    uint64_t movTail = outCurSize - movRound * initSize;
    GlobalTensor<yType> yInitGlobal;
    yInitGlobal.SetGlobalBuffer(GROUPED_MATMUL::GetTensorAddr<yType>(0, yTensorPtr_) + block_.params_.cGroupAddrOffset);
    DataCopyExtParams ub2GmParams{1, static_cast<uint32_t>(initSize * sizeof(yType)), 0, 0, 0};
    for (uint64_t i = 0; i < movRound; ++i) {
        DataCopyPad(yInitGlobal[yOffset], initLocal_, ub2GmParams);
        yOffset += initSize;
    }
    if (movTail != 0) { // mov tail zero data
        ub2GmParams.blockLen = static_cast<uint32_t>(movTail * sizeof(yType));
        DataCopyPad(yInitGlobal[yOffset], initLocal_, ub2GmParams);
    }
}

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmMixMxScaleTransASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::ComputeFullK(bool &scaleL1DBSwitch,
                                                                                             uint64_t kSize,
                                                                                             uint64_t kLoops,
                                                                                             uint64_t eachK,
                                                                                             uint64_t mainSingleK)
{
    for (uint64_t kIdx = 0; kIdx < kLoops; kIdx += scaleFactor_) {
        // compute offset for k loop
        if (kIdx > 0) {
            block_.template CalcGMOffsetForK<aTrans, bTrans>(mainSingleK);
        }

        auto aL1Local = scaleL1DBSwitch ? aL1LocalPong_ : aL1LocalPing_;
        auto bL1Local = scaleL1DBSwitch ? bL1LocalPong_ : bL1LocalPing_;
        uint64_t singleK = (kLoops - kIdx <= scaleFactor_) ? (kSize - eachK * kIdx) : mainSingleK;
        mm_.SetSingleShape(block_.params_.singleCoreM, block_.params_.singleCoreN, singleK);
        TransScale(scaleL1DBSwitch, singleK, aL1Local, bL1Local);
        // set offset and compute
        SetMMParaAndCompute(scaleL1DBSwitch, kIdx != 0, aL1Local, bL1Local);
        scaleL1DBSwitch = !scaleL1DBSwitch;
        scaleTransLoops_ += 1;
    }
    if ASCEND_IS_AIC {
        mm_.GetTensorC(yGlobal_[block_.offset_.offsetC]); // after all k reduce sum
    }
}

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmMixMxScaleTransASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::TransScale(
    bool scaleL1DBSwitch, uint32_t singleK, LocalTensor<uint8_t> &aL1Local, LocalTensor<uint8_t> &bL1Local)
{
    if ASCEND_IS_AIC {
        return;
    }
    if (scaleTransLoops_ > 1) { // pingpong ub dstLocal都用完了，需要等MTE1
        WaitForCube(QuantUtils::AIC_SYNC_AIV_FLAG + scaleL1DBSwitch);
    }
    uint64_t kUb = QuantUtils::CeilDiv(singleK, QuantUtils::MXFP_GROUP_SIZE);
    ConfusionTransposeTiling transTiling;
    transTiling.param1 = kUb; // height
    // DataCopyPad in
    if (subBlockIdx_ == 0) {
        CopyScaleAFromGm2Ub(kUb); // aiv0: scaleA
        transTiling.param2 = GROUPED_MATMUL::AlignUp<QuantUtils::UB_ALIGN_SIZE>(block_.params_.singleCoreM);
    } else {
        CopyScaleBFromGm2Ub(kUb); // aiv1: scaleB
        transTiling.param2 = GROUPED_MATMUL::AlignUp<QuantUtils::UB_ALIGN_SIZE>(block_.params_.singleCoreN);
    }

    LocalTensor<uint8_t> srcLocal = inQue_.DeQue<uint8_t>();
    LocalTensor<uint8_t> dstLocal = outQue_.AllocTensor<uint8_t>(); // fp8_e8m0没有对应搬运指令，使用uint8代替
    ConfusionTranspose(dstLocal, srcLocal, TransposeType::TRANSPOSE_ND2NZ_WITH_INTLV, transTiling);
    outQue_.EnQue(dstLocal);
    inQue_.FreeTensor(srcLocal);
    CopyScaleFromUb2L1(transTiling, aL1Local, bL1Local);
    // MTE3->MTE1
    NotifyCube(QuantUtils::AIV_SYNC_AIC_FLAG + scaleL1DBSwitch);
}

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmMixMxScaleTransASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::CopyScaleAFromGm2Ub(uint32_t kSize)
{
    LocalTensor<uint8_t> srcLocal = inQue_.AllocTensor<uint8_t>(); // fp8_e8m0没有对应搬运指令，使用uint8代替
    DataCopyPadParams padParams;
    DataCopyParams gm2UbParams{1, 0, 0, 0};
    gm2UbParams.blockCount = kSize;
    gm2UbParams.blockLen = block_.params_.singleCoreM;                       // 自动补齐到32B
    gm2UbParams.srcStride = (block_.params_.m - block_.params_.singleCoreM); // 1 byte
    DataCopyPad(srcLocal, scaleAGlobal_[block_.offset_.offsetPerTokenScale], gm2UbParams, padParams);
    inQue_.EnQue(srcLocal);
}

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmMixMxScaleTransASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::CopyScaleBFromGm2Ub(uint32_t kSize)
{
    LocalTensor<uint8_t> srcLocal = inQue_.AllocTensor<uint8_t>(); // fp8_e8m0没有对应搬运指令，使用uint8代替
    DataCopyPadParams padParams;
    DataCopyParams gm2UbParams{1, 0, 0, 0};
    gm2UbParams.blockCount = kSize;
    gm2UbParams.blockLen = block_.params_.singleCoreN;
    gm2UbParams.srcStride = (block_.params_.n - block_.params_.singleCoreN); // 1 byte
    DataCopyPad(srcLocal, scaleBGlobal_[block_.offset_.offsetScale], gm2UbParams, padParams);
    inQue_.EnQue(srcLocal);
}

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmMixMxScaleTransASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::CopyScaleFromUb2L1(
    const ConfusionTransposeTiling &transTiling, LocalTensor<uint8_t> &aL1Local, LocalTensor<uint8_t> &bL1Local)
{
    LocalTensor<uint8_t> dstLocal = outQue_.DeQue<uint8_t>();
    // UB中已经是L0的NZ格式(m1, k/32/2, 16, 2)或(n1, k/32/2, 16, 2)，直接连续搬运到L1
    uint32_t nzSize = transTiling.param1 * transTiling.param2; // 16: m0/n0, 32B/2
    if (subBlockIdx_ == 0) {
        DataCopy(aL1Local, dstLocal, nzSize);
    } else {
        DataCopy(bL1Local, dstLocal, nzSize);
    }
    outQue_.FreeTensor(dstLocal);
}

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmMixMxScaleTransASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::SetMMParaAndCompute(
    bool scaleL1DBSwitch, bool enPartialSum, LocalTensor<uint8_t> &aL1Local, LocalTensor<uint8_t> &bL1Local)
{
    if ASCEND_IS_AIV {
        return;
    }
    // MTE3->MTE1
    WaitForVector(QuantUtils::AIV_SYNC_AIC_FLAG + scaleL1DBSwitch);
    if constexpr (QuantUtils::IsMxType<scaleType>()) {
        mm_.SetTensorScaleA(aL1Local);
        mm_.SetTensorScaleB(bL1Local);
    }
    mm_.SetTensorA(xGlobal_[block_.offset_.offsetA], aTrans);
    mm_.SetTensorB(wGlobal_[block_.offset_.offsetB], bTrans);
    mm_.Iterate(enPartialSum);
    NotifyVector(QuantUtils::AIC_SYNC_AIV_FLAG + scaleL1DBSwitch);
}

LOCAL_TEMPLATE_CLASS_PARAMS
__aicore__ inline void GmmMixMxScaleTransASWKernel<LOCAL_TEMPLATE_FUNC_PARAMS>::End()
{
    aL1Que_.FreeTensor(aL1LocalPing_);
    aL1Que_.FreeTensor(aL1LocalPong_);
    bL1Que_.FreeTensor(bL1LocalPing_);
    bL1Que_.FreeTensor(bL1LocalPong_);
    if ASCEND_IS_AIV {
        if (scaleTransLoops_ >= 1) { // 匹配跳过的第一次同步
            WaitForCube(QuantUtils::AIC_SYNC_AIV_FLAG);
        }
        if (scaleTransLoops_ >= 2) { // 2: pingpong ub 头两次不需要等MTE1，最后要把跳过的Notify匹配
            WaitForCube(QuantUtils::AIC_SYNC_AIV_FLAG + 1);
        }
    }
}
} // namespace AscendC
#endif // GQMM_MIX_MX_SCALE_TRANS_H