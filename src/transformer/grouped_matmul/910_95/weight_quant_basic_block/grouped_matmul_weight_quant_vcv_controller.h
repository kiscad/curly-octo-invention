/**
 * Copyright (c) 2025-2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_matmul_weight_quant_vcv_controller.h
 * \brief
 */
#ifndef GROUPED_MATMUL_WEIGHT_QUANT_VCV_CONTROLLER_H
#define GROUPED_MATMUL_WEIGHT_QUANT_VCV_CONTROLLER_H

#include "../../grouped_matmul.h"
#include "weight_quant_vcv_basic_block.h"

using WeightQuantBatchMatmulV2::Arch35::BasicBlockControlParam;
using WeightQuantBatchMatmulV2::Arch35::BasicBlockOffsetParam;
using WeightQuantBatchMatmulV2::Arch35::CeilDiv;
using WeightQuantBatchMatmulV2::Arch35::DOUBLE_BUFFER_NUM;
using WeightQuantBatchMatmulV2::Arch35::QUADRUPLE_BUFFER_NUM;
using WeightQuantBatchMatmulV2::Arch35::VecAntiQuantConfig;
using WeightQuantBatchMatmulV2::Arch35::WeightQuantVcvMatmulBasicBlock;
using WeightQuantBatchMatmulV2::Arch35::WqmmConfig;

namespace GROUPED_MATMUL {

template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
class GMMWeightQuantVcvController {
public:
    __aicore__ inline GMMWeightQuantVcvController(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR scale, GM_ADDR antiquantScale,
                                GM_ADDR antiquantOffset, GM_ADDR bias, GM_ADDR groupList, GM_ADDR perTokenScale,
                                GM_ADDR y, const GMMWeightQuantParam *__restrict baseTiling,
                                const TCubeTiling *__restrict mmTiling, GM_ADDR tiling, TPipe *tPipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitOffsetParam(BasicBlockOffsetParam offsetParam[2]);
    __aicore__ inline void SplitNByMultiCore(BasicBlockOffsetParam offsetParam[2], BasicBlockControlParam &ctrlParam,
                                             uint64_t basicBlockCount, uint64_t basicBlockSize);
    __aicore__ inline uint64_t GetSplitValueFromGroupList(uint64_t groupIdx);
    __aicore__ inline void UpdateGmAddr(uint64_t groupIdx, uint64_t mSize, uint64_t kSize, uint64_t nSize);

    const GMMWeightQuantParam *gmmBaseTiling_;
    const TCubeTiling *mmTiling_;

    __gm__ xType *xGm_;
    __gm__ wType *weightS4Gm_;
    __gm__ half *antiquantScaleGm_;
    __gm__ xType *antiquantOffsetGm_;
    __gm__ biasType *biasGm_;
    __gm__ yType *yGm_;
    __gm__ float *perTokenScaleGm_;
    __gm__ float *scaleGm_;
    GlobalTensor<int64_t> groupListGm_;
    WeightQuantVcvMatmulBasicBlock<xType, wType, biasType, yType, wqmmConfig, vecConfig> vcvBasicBlock_;

    uint64_t preOffset_ = 0;
};

template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
__aicore__ inline void GMMWeightQuantVcvController<xType, wType, biasType, yType, wqmmConfig, vecConfig>::Init(
    GM_ADDR x, GM_ADDR weight, GM_ADDR scale, GM_ADDR antiquantScale, GM_ADDR antiquantOffset, GM_ADDR bias,
    GM_ADDR groupList, GM_ADDR perTokenScale, GM_ADDR y, const GMMWeightQuantParam *__restrict baseTiling,
    const TCubeTiling *__restrict mmTiling, GM_ADDR tiling, TPipe *tPipe)
{
    gmmBaseTiling_ = baseTiling;

    mmTiling_ = mmTiling;

    xGm_ = GetTensorAddr<xType>(0, x);
    weightS4Gm_ = GetTensorAddr<wType>(0, weight);
    antiquantScaleGm_ = GetTensorAddr<half>(0, antiquantScale);
    antiquantOffsetGm_ = GetTensorAddr<xType>(0, antiquantOffset);
    biasGm_ = GetTensorAddr<biasType>(0, bias);
    scaleGm_ = GetTensorAddr<float>(0, scale);
    perTokenScaleGm_ = reinterpret_cast<__gm__ float *>(perTokenScale);
    yGm_ = GetTensorAddr<yType>(0, y);
    if (groupList != nullptr) {
        groupListGm_.SetGlobalBuffer((__gm__ int64_t *)groupList);
    }
    vcvBasicBlock_.Init(gmmBaseTiling_->hasBias, gmmBaseTiling_->groupSize, 0, mmTiling_,
                        tPipe);  // gmm场景不确定group是否激活，preload size设定为0
}

template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
__aicore__ inline void GMMWeightQuantVcvController<xType, wType, biasType, yType, wqmmConfig, vecConfig>::Process()
{
    uint32_t cubeBlockIdx = GetBlockIdx();
    if ASCEND_IS_AIV {
        cubeBlockIdx = cubeBlockIdx >> 1;
    }

    BasicBlockOffsetParam offsetParam[2];
    InitOffsetParam(offsetParam);

    BasicBlockControlParam ctrlParam;
    ctrlParam.processId = 0;
    for (uint32_t groupIdx = 0, startBasicBlockId = 0; groupIdx < gmmBaseTiling_->groupNum; ++groupIdx) {
        ctrlParam.mSize = GetSplitValueFromGroupList(groupIdx);
        if (ctrlParam.mSize > 0) {
            /*
             * 1.在mSize小于mmTiling_.baseM或者mSize大于mmTiling_.baseM * 4时，mL1Size设置为mmTiling_.baseM
             * 2.在mSize大于mmTiling_.baseM且小于等于mmTiling_.baseM * 2时，mL1Size使用mSize / 2向上取整
             * 3.在mSize大于mmTiling_.baseM * 2且小于等于mmTiling_.baseM * 4时，mL1Size使用mSize / 4向上取整
             */
            ctrlParam.mL1Size =
                ctrlParam.mSize <= mmTiling_->baseM || ctrlParam.mSize >= mmTiling_->baseM * QUADRUPLE_BUFFER_NUM
                    ? mmTiling_->baseM
                    : (ctrlParam.mSize <= DOUBLE_BUFFER_NUM * mmTiling_->baseM
                           ? CeilDiv(ctrlParam.mSize, (uint64_t)DOUBLE_BUFFER_NUM)
                           : CeilDiv(ctrlParam.mSize, (uint64_t)QUADRUPLE_BUFFER_NUM));
            vcvBasicBlock_.UpdateGlobalAddr(xGm_, weightS4Gm_, antiquantScaleGm_, scaleGm_, perTokenScaleGm_, biasGm_,
                                            mmTiling_->isBias, ctrlParam.mL1Size < ctrlParam.mSize);
            ctrlParam.curBasicBlockId =
                cubeBlockIdx >= startBasicBlockId ? cubeBlockIdx : cubeBlockIdx + gmmBaseTiling_->coreNum;
            ctrlParam.basicBlockLimit = startBasicBlockId;
            for (ctrlParam.mOffset = 0; ctrlParam.mOffset < ctrlParam.mSize; ctrlParam.mOffset += ctrlParam.mL1Size) {
                ctrlParam.nOffset = 0;

                // 主块
                SplitNByMultiCore(offsetParam, ctrlParam, gmmBaseTiling_->mainBlockCount,
                                  gmmBaseTiling_->mainBlockSize);
                ctrlParam.basicBlockLimit += gmmBaseTiling_->mainBlockCount;

                // 第一段尾块
                SplitNByMultiCore(offsetParam, ctrlParam, gmmBaseTiling_->firstTailBlockCount,
                                  gmmBaseTiling_->firstTailBlockSize);
                ctrlParam.basicBlockLimit += gmmBaseTiling_->firstTailBlockCount;

                // 第二段尾块
                SplitNByMultiCore(offsetParam, ctrlParam, gmmBaseTiling_->secondTailBlockCount,
                                  gmmBaseTiling_->secondTailBlockSize);
                ctrlParam.basicBlockLimit += gmmBaseTiling_->secondTailBlockCount;
            }
            startBasicBlockId = ctrlParam.basicBlockLimit % gmmBaseTiling_->coreNum;
        }
        UpdateGmAddr(groupIdx, ctrlParam.mSize, offsetParam[0].kSize, offsetParam[0].nSize);
    }

    vcvBasicBlock_.End(offsetParam[1 - ctrlParam.processId]);
}

template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
__aicore__ inline void GMMWeightQuantVcvController<xType, wType, biasType, yType, wqmmConfig,
                                                   vecConfig>::InitOffsetParam(BasicBlockOffsetParam offsetParam[2])
{
    offsetParam[0].kbL1Size = mmTiling_->baseK * mmTiling_->stepKb;
    offsetParam[0].kaL1Size = offsetParam[0].kbL1Size;  // 当前实现a矩阵切分保持b矩阵一致
    offsetParam[0].kSize = gmmBaseTiling_->kSize;
    offsetParam[0].nSize = gmmBaseTiling_->nSize;
    offsetParam[0].kAlign = CeilAlign(gmmBaseTiling_->kSize, static_cast<uint64_t>(BLOCK_CUBE));
    offsetParam[1].kbL1Size = mmTiling_->baseK * mmTiling_->stepKb;
    offsetParam[1].kaL1Size = offsetParam[0].kbL1Size;  // 当前实现a矩阵切分保持b矩阵一致
    offsetParam[1].kSize = offsetParam[0].kSize;
    offsetParam[1].nSize = offsetParam[0].nSize;
    offsetParam[1].kAlign = offsetParam[0].kAlign;
}

template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
__aicore__ inline void GMMWeightQuantVcvController<xType, wType, biasType, yType, wqmmConfig,
                                                   vecConfig>::SplitNByMultiCore(BasicBlockOffsetParam offsetParam[2],
                                                                                 BasicBlockControlParam &ctrlParam,
                                                                                 uint64_t basicBlockCount,
                                                                                 uint64_t basicBlockSize)
{
    for (; ctrlParam.curBasicBlockId < ctrlParam.basicBlockLimit + basicBlockCount;
         ctrlParam.curBasicBlockId += gmmBaseTiling_->coreNum) {
        offsetParam[ctrlParam.processId].mSize = ctrlParam.mSize;
        offsetParam[ctrlParam.processId].mOffset = ctrlParam.mOffset;
        offsetParam[ctrlParam.processId].mL1Size = ctrlParam.mOffset + ctrlParam.mL1Size > ctrlParam.mSize
                                                       ? ctrlParam.mSize - ctrlParam.mOffset
                                                       : ctrlParam.mL1Size;
        offsetParam[ctrlParam.processId].nOffset =
            ctrlParam.nOffset +
            ((ctrlParam.curBasicBlockId - ctrlParam.basicBlockLimit) % basicBlockCount) * basicBlockSize;
        offsetParam[ctrlParam.processId].nL1Size =
            offsetParam[ctrlParam.processId].nOffset + basicBlockSize > gmmBaseTiling_->nSize
                ? gmmBaseTiling_->nSize - offsetParam[ctrlParam.processId].nOffset
                : basicBlockSize;
        offsetParam[ctrlParam.processId].yGmAddr = reinterpret_cast<GM_ADDR>(yGm_);
        vcvBasicBlock_.ComputeBasicBlockNzKn(offsetParam[ctrlParam.processId], offsetParam[1 - ctrlParam.processId]);
        ctrlParam.processId = 1 - ctrlParam.processId;
    }
    ctrlParam.nOffset += basicBlockSize * basicBlockCount;
}

template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
__aicore__ inline void GMMWeightQuantVcvController<xType, wType, biasType, yType, wqmmConfig, vecConfig>::UpdateGmAddr(
    uint64_t groupIdx, uint64_t mSize, uint64_t kSize, uint64_t nSize)
{
    xGm_ += mSize * kSize;
    weightS4Gm_ += (nSize * kSize >> 1);
    antiquantScaleGm_ += nSize * kSize / gmmBaseTiling_->groupSize;
    scaleGm_ += nSize;
    perTokenScaleGm_ += mSize;
    biasGm_ += nSize;
    yGm_ += mSize * nSize;
}

template <typename xType, typename wType, typename biasType, typename yType, const WqmmConfig &wqmmConfig,
          const VecAntiQuantConfig &vecConfig>
__aicore__ inline uint64_t GMMWeightQuantVcvController<xType, wType, biasType, yType, wqmmConfig,
                                                       vecConfig>::GetSplitValueFromGroupList(uint64_t groupIdx)
{
    uint64_t splitValue = 0;
    if (likely(gmmBaseTiling_->groupType != -1)) {
        if (gmmBaseTiling_->groupListType == 0) {
            uint64_t offset = static_cast<uint64_t>(groupListGm_.GetValue(groupIdx));
            splitValue = offset - preOffset_;
            preOffset_ = offset;
        } else {
            splitValue = static_cast<uint64_t>(groupListGm_.GetValue(groupIdx));
        }
    }
    return splitValue;
}

}  // namespace GROUPED_MATMUL

#endif  // GROUPED_MATMUL_WEIGHT_QUANT_VCV_CONTROLLER_H
