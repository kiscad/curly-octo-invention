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
 * \file incre_flash_attention_tiling.cc
 * \brief
 */

#include "incre_flash_attention_tiling.h"
#include "incre_flash_attention_tiling_base.h"
#include "../regbase/ophost/incre_flash_attention_tiling_v2.h"
#include <numeric>
#include <algorithm>
#include <vector>
#include <graph/utils/type_utils.h>
#include "error/ops_error.h"
#include "register/op_def_registry.h"
#include "../../prompt_flash_attention/regbase/ophost/prompt_flash_attention_tiling_v2.h"

using namespace ge;
using namespace AscendC;
namespace optiling {

const int64_t tokenDefault = 2147483647; // 2147483647 for token default value
const int32_t sparseDefault = 0;

uint64_t PFA_BENCHMARK_TILING_KEY = 1000000000000000000;

template <typename T> inline T Align(T num, T rnd)
{
    return (((rnd) == 0) ? 0 : (((num) + (rnd)-1) / (rnd) * (rnd)));
}

static int64_t CeilDivision(int64_t num1, int64_t num2)
{
    if (num2 == 0) {
        return 0;
    }
    return (num1 + num2 - 1) / num2;
}

// 获取公约数
static uint32_t increGcd(uint32_t a, uint32_t b)
{
    if (a % b == 0) {
        return b;
    }
    return increGcd(b, a % b);
}

constexpr uint64_t RecursiveSum()
{
    return 0;
}

template <typename T, typename... Args> constexpr uint64_t RecursiveSum(T templateId, Args... templateIds)
{
    return static_cast<uint64_t>(templateId) + 10U * RecursiveSum(templateIds...);
}
constexpr uint64_t IFA_TILINGKEYOFFSET = uint64_t(10000000000000000UL);          // 10^16
constexpr uint64_t IFA_PERF_MODE_TILINGKEYOFFSET = uint64_t(1000000000000000UL); // 10^15
template <typename... Args> constexpr uint64_t IFA_GET_TILINGKEY(Args... templateIds)
{
    return RecursiveSum(templateIds...);
}

constexpr uint32_t PRE_LOAD_NUM = 4;
constexpr uint32_t BUF_NUM = 6;
constexpr uint32_t PRE_LOAD_NUM_MLA = 2;
constexpr uint32_t ATB_MODE_VAL = 3;
constexpr uint32_t ATB_INNER_PRECISE = 2;
constexpr uint32_t DIM_NUM_TWO = 2;
constexpr uint32_t DIM_NUM_THREE = 3;
constexpr uint32_t DIM_NUM_FOUR = 4;

void IFATiling::SetCoreNum()
{
    if (socVersion_ == IfaSocVersion::SOC_ASCEND_310P) {
        coreNum_ = aicNum_; // use aic num in 310p
    } else {
        if (balanceModeFlag_) {
            coreNum_ = aicNum_;
            return;
        }
        if (perfMode_ == IfaPerfMode::CUBE_VIEW_MM || perfMode_ == IfaPerfMode::CUBE_VIEW_MM_FULL_LOAD
            || perfMode_ == IfaPerfMode::CUBE_VIEW_MM_DD) {
            coreNum_ = aicNum_; // use aiv num when compute mm by vec
        } else if (perfMode_ == IfaPerfMode::CUBE_VIEW_MM_MLA) {
            coreNum_ = aicNum_;
        } else {
            coreNum_ = aivNum_; // split core by vec core
        }
    }
}

ge::graphStatus IFATiling::GetNpuInfo()
{
    OPS_ERR_IF(context_->platformInfo == nullptr,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "GetPlatformInfo is nullptr."), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
    libapiSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bSize_);

    aivNum_ = ascendcPlatform.GetCoreNumAiv();
    aicNum_ = ascendcPlatform.GetCoreNumAic();
    if (ascendcPlatform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P) {
        socVersion_ = IfaSocVersion::SOC_ASCEND_310P;
    } else {
        socVersion_ = IfaSocVersion::SOC_ASCEND_910B;
    }

    OPS_ERR_IF(aicNum_ == 0 || aivNum_ == 0,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "num of core obtained is 0."), return GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::PreProcess()
{
    if (ProcessBaseInputs()) {
        return ge::GRAPH_FAILED;
    }
    bool ret = CheckIfRollBack();
    if (ret) {
        passToOldTiling_ = true;
        return ge::GRAPH_FAILED;
    }

    if (ProcessOptionalTensors()) {
        return ge::GRAPH_FAILED;
    }

    SetupPerfMode();
    balanceModeFlag_ = IsBalanceSplitCore();
    SetCoreNum();
    UpdateL2CacheOffFlag();

    return ge::GRAPH_SUCCESS;
}

bool IFATiling::IsBalanceSplitCore() {
    if (perfMode_ != IfaPerfMode::CUBE_VIEW_MM_MLA) {
        return false;
    }

    if (inputLayout_ == IfaLayout::TND) {
        return true;
    }

    if (antiQuantFlag_) {
        return false;
    }

    if (inputLayout_ == IfaLayout::BNSD) {
        return false;
    }

    if (isWorkspace_) {  // tiling下沉不走balance
        return false;
    }

    return !DealSameSeqEachBatch();
}

uint32_t IFATiling::GetTypeSize(ge::DataType dtype)
{
    uint32_t typeSize = NUM_BYTES_FLOAT16;
    switch (dtype) {
        case ge::DT_FLOAT:
            typeSize = NUM_BYTES_FLOAT;
            break;
        case ge::DT_FLOAT16:
            typeSize = NUM_BYTES_FLOAT16;
            break;
        case ge::DT_BF16:
            typeSize = NUM_BYTES_BF16;
            break;
        case ge::DT_BOOL:
            typeSize = NUM_BYTES_BOOL;
            break;
        case ge::DT_INT8:
        case ge::DT_UINT8:
        case ge::DT_INT4:
            typeSize = NUM_BYTES_INT8;
            break;
        default:
            typeSize = NUM_BYTES_FLOAT16;
    }
    return typeSize;
}

ge::graphStatus IFATiling::SetL2CacheFlag()
{
    uint32_t kvTypeSize = NUM_BYTES_FLOAT16;
    auto kDType = context_->key.desc->GetDataType();
    switch (kDType) {
        case ge::DT_FLOAT:
            kvTypeSize = NUM_BYTES_FLOAT;
            break;
        case ge::DT_FLOAT16:
            kvTypeSize = NUM_BYTES_FLOAT16;
            break;
        case ge::DT_BF16:
            kvTypeSize = NUM_BYTES_BF16;
            break;
        case ge::DT_BOOL:
            kvTypeSize = NUM_BYTES_BOOL;
            break;
        case ge::DT_INT8:
        case ge::DT_UINT8:
        case ge::DT_INT4:
            kvTypeSize = NUM_BYTES_INT8;
            break;
        default:
            OPS_LOG_E(context_->opName, "Data type %s is not currently supported.",
                DataTypeToSerialString(kDType).c_str());
            return ge::GRAPH_FAILED;
    }

    if (ropeFlag_) {
        return ge::GRAPH_SUCCESS;
    }

    uint64_t kvSize = 0;
    auto batchOfQuery = context_->query.shape->GetStorageShape().GetDim(0);
    auto batchOfKey = context_->key.shape->GetStorageShape().GetDim(0);
    if (context_->blockTable.tensor != nullptr) {
        kvSize = context_->key.shape->GetStorageShape().GetShapeSize();
    } else if (batchOfQuery != batchOfKey) { /* kv noncontinuous */
        for (int64_t size = 0; size < batchOfQuery; ++size) {
            auto keyTensorInList = context_->kCache[size];
            kvSize += keyTensorInList->GetStorageShape().GetShapeSize();
        }
    } else {
        kvSize = context_->key.shape->GetStorageShape().GetShapeSize();
    }

    uint64_t l2CacheSize = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, l2CacheSize);
    // ×2考虑K、V，1.2为关闭L2Cache的系数
    if (kvSize * kvTypeSize * 2 >= l2CacheSize * 1.2) {
        OPS_LOG_D(context_->opName, "L2 cache off");
        l2CacheOffFlag_ = 1;
    }

    OPS_LOG_D(context_->opName, "l2CacheOffFlag_: %u, kvSize: %lu, kvTypeSize: %u, l2CacheSize: %lu", l2CacheOffFlag_,
              kvSize, kvTypeSize, l2CacheSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::QKVPreProcess()
{
    OPS_ERR_IF(context_->key.desc->GetDataType() != context_->value.desc->GetDataType(),
        OPS_LOG_E(context_->opName, "datatype of k tensor and value tensor is different"), return ge::GRAPH_FAILED);
    batchSizeQ_ = batchSize_ = context_->query.shape->GetStorageShape().GetDim(0);
    inputQType_ = context_->query.desc->GetDataType();
    inputKvType_ = context_->key.desc->GetDataType();
    outputType_ = context_->attenOut.desc->GetDataType();

    numHeads_ = *context_->numHeads;
    numKvHeads_ = *context_->kvHeadNums;
    scaleValue_ = *context_->scaleValue;
    blockSize_ = *context_->blockSize;

    OPS_LOG_I(context_->opName, "scaleValue_ is %f.", scaleValue_);
    OPS_ERR_IF(numHeads_ == 0, OPS_LOG_E(context_->opName, "numHeads is zero"), return ge::GRAPH_FAILED);
    if (numKvHeads_ == 0) {
        numKvHeads_ = numHeads_;
    }
    OPS_ERR_IF(((numKvHeads_ > numHeads_) || (numHeads_ % numKvHeads_ != 0)),
        OPS_LOG_E(context_->opName, "Attr num_key_value_heads is invalid, n: %u, kvHeadNum: %u", numHeads_,
            numKvHeads_),
        return ge::GRAPH_FAILED);
    nNumOfQInOneGroup_ = numHeads_ / numKvHeads_;
    groupSplitSize_ = nNumOfQInOneGroup_;
    gOuter_ = 1;
    s1Outer_ = 1;

    std::string layout(context_->layOut);
    uint32_t sOfQuery = 0;
    uint32_t sOfHeadnum = 0;
    bool prefixFlag = true;
    uint32_t kDimNum = context_->key.shape->GetStorageShape().GetDimNum();
    if (context_->keySharedPrefix.tensor == nullptr && context_->valueSharedPrefix.tensor == nullptr) {
        prefixFlag = false;
    }
    if (layout == "BSH" || layout == "BSH_NBSD") {
        inputLayout_ = IfaLayout::BSH_BSND;
        outputLayout_ = (layout == "BSH") ?  inputLayout_ : IfaLayout::NBSD;
        OPS_ERR_IF(context_->query.shape->GetStorageShape().GetDim(2) % numHeads_ != 0,
            OPS_LOG_E(context_->opName, "H should be an interger multiple of numHeads"),
            return ge::GRAPH_FAILED);
        sOfQuery = context_->query.shape->GetStorageShape().GetDim(1);
        headDim_ = context_->query.shape->GetStorageShape().GetDim(2) / numHeads_; // 2, QK dim of H
        sOfHeadnum = numHeads_;
        if ((*context_->kvHeadNums) && (kDimNum == 3U)) { // 3, dim of kv when the layout of kv is BSH
            sOfHeadnum = headDim_ * numHeads_ * numKvHeads_ / context_->key.shape->GetStorageShape().GetDim(2); // 2, dim of H
        }
    } else if (layout == "BSND" || layout == "BSND_NBSD") {
        inputLayout_ = IfaLayout::BSH_BSND;
        outputLayout_ = (layout == "BSND") ? inputLayout_ : IfaLayout::NBSD;
        sOfQuery = context_->query.shape->GetStorageShape().GetDim(1); // 1, dim of S
        headDim_ = context_->query.shape->GetStorageShape().GetDim(3); // 3, dim of D
        sOfHeadnum = context_->query.shape->GetStorageShape().GetDim(2); // 2, dim of N
    } else if (layout == "BNSD" || layout == "BNSD_NBSD") {
        inputLayout_ = IfaLayout::BNSD;
        outputLayout_ = (layout == "BNSD") ? inputLayout_ : IfaLayout::NBSD;
        sOfQuery = context_->query.shape->GetStorageShape().GetDim(2); // 2, dim of S
        headDim_ = context_->query.shape->GetStorageShape().GetDim(3); // 3, dim of D
        sOfHeadnum = context_->query.shape->GetStorageShape().GetDim(1); // 1, dim of N
    } else if (layout == "TND" || layout == "TND_NTD") {
        inputLayout_ = IfaLayout::TND;
        outputLayout_ = (layout == "TND") ? inputLayout_ : IfaLayout::NTD;
        sOfHeadnum = context_->query.shape->GetStorageShape().GetDim(1); // 2, dim of N
        headDim_ = context_->query.shape->GetStorageShape().GetDim(2); // 3, dim of D
        sOfQuery = context_->query.shape->GetStorageShape().GetDim(0); // 1, dim of T, S == 1, D = T / S = T
    } else {
        OPS_LOG_E(context_->opName, "Only support input_layout(BSH, BNSD, BSND, TND), actually is %s", layout.c_str());
        return ge::GRAPH_FAILED;
    }
    if (numHeads_ != sOfHeadnum && !prefixFlag) {
        OPS_LOG_E(context_->opName, "numHeads should be equal to qOfHeadnum");
        return ge::GRAPH_FAILED;
    }
    if (inputKvType_ == ge::DT_INT4 && headDim_ % KVINT4_BYTE_BLOCK != 0) {
        OPS_LOG_E(context_->opName, "Number of heads must be a multiple of %u, current dim of D is %u.", KVINT4_BYTE_BLOCK,
                  headDim_);
        return ge::GRAPH_FAILED;
    }
    if (inputKvType_ == ge::DT_INT4) {
        headDimAlign_ = Align(headDim_, KVINT4_BYTE_BLOCK); // 元素个数按照基本块大小对齐
    } else {
        headDimAlign_ = Align(headDim_, BYTE_BLOCK); // 元素个数按照基本块大小对齐
    }

    OPS_ERR_IF((context_->queryRope.tensor != nullptr && context_->keyRope.tensor == nullptr),
        OPS_LOG_E(context_->opName, "KeyRope is null, but queryRope exists, they should be both null or exist. "),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->queryRope.tensor == nullptr && context_->keyRope.tensor != nullptr),
        OPS_LOG_E(context_->opName, "QueryRope is null, but keyRope exists, they should be both null or exist. "),
        return ge::GRAPH_FAILED);
    if (context_->keyRope.tensor != nullptr && context_->queryRope.tensor != nullptr) {
        ropeFlag_ = true;
    }

    if (sOfQuery > 1U && sOfQuery <= 16U && !ropeFlag_) {  // 投机推理场景，QS在1到16之间
        gqaMtpFlag_ = true;
    }
    if (kDimNum == 5U && !ropeFlag_) {
        gqaKvNZFlag_ = true;
    }
    if (!ropeFlag_ && !gqaMtpFlag_) {
        OPS_ERR_IF(sOfQuery != 1, 
            OPS_LOG_E(context_->opName, "In case where MLA is not applied, S of Query:%u is invalid. It should be in range [1, 16]", sOfQuery),
                   return ge::GRAPH_FAILED);
    } else if (layout != "TND" && layout != "TND_NTD") {
        OPS_ERR_IF(sOfQuery > 16, OPS_LOG_E(context_->opName, "QueryS(%u) should not be bigger than 16 in MLA.", sOfQuery),
                   return ge::GRAPH_FAILED);
    }

    qSeqSize_ = sOfQuery;

    if (layout == "TND" || layout == "TND_NTD") {
        // rope校验
        OPS_ERR_IF(!ropeFlag_,
                   OPS_LOG_E(context_->opName, "%s only support q_rope and k_rope input!", layout.c_str()),
                   return ge::GRAPH_FAILED);
        uint32_t qTypeSize = NUM_BYTES_FLOAT16;
        auto qType = context_->query.desc->GetDataType();
        switch (qType) {
            case ge::DT_FLOAT:
                qTypeSize = NUM_BYTES_FLOAT;
                break;
            case ge::DT_FLOAT16:
                qTypeSize = NUM_BYTES_FLOAT16;
                break;
            case ge::DT_BF16:
                qTypeSize = NUM_BYTES_BF16;
                break;
            case ge::DT_BOOL:
                qTypeSize = NUM_BYTES_BOOL;
                break;
            case ge::DT_INT8:
            case ge::DT_UINT8:
            case ge::DT_INT4:
                qTypeSize = NUM_BYTES_INT8;
                break;
            default:
                OPS_LOG_E(context_->opName, "Data type %s is not currently supported.",
                    DataTypeToSerialString(qType).c_str());
                return ge::GRAPH_FAILED;
        }

        if (isWorkspace_) {     // TND+tiling下沉场景，不做校验
            tSeqSize_ = context_->query.shape->GetStorageShape().GetDim(0);
            OPS_ERR_IF((tSeqSize_ > 1024 * 1024 / qTypeSize),  // T不大于1M
                       OPS_LOG_E(context_->opName, "%s query T should <= 1M", layout.c_str()),
                       return ge::GRAPH_FAILED);
            qSeqSize_ = context_->query.shape->GetStorageShape().GetDim(0);
        } else {
            // actualSeqLengths非空校验
            OPS_ERR_IF((context_->actualSeqLengthsQ.tensor == nullptr) || (context_->actualSeqLengthsQ.tensor->GetData<int64_t>() == nullptr),
                       OPS_LOG_E(context_->opName, "%s actual_seq_lengths_q should not be null!", layout.c_str()),
                       return ge::GRAPH_FAILED);
            OPS_ERR_IF((context_->actualSeqLengths.tensor == nullptr) || (context_->actualSeqLengths.tensor->GetData<int64_t>() == nullptr),
                       OPS_LOG_E(context_->opName, "%s actual_seq_lengths_kv should not be null!", layout.c_str()),
                       return ge::GRAPH_FAILED);

            actualLenQDims_ = context_->actualSeqLengthsQ.tensor->GetShapeSize();
            actualLenDims_ = context_->actualSeqLengths.tensor->GetShapeSize();
            OPS_ERR_IF((actualLenQDims_ <= 0),
                       OPS_LOG_E(context_->opName, "%s actual_seq_lengths_q shape size(%u) should > 0", layout.c_str(), actualLenQDims_),
                       return ge::GRAPH_FAILED);
            OPS_ERR_IF((actualLenQDims_ != actualLenDims_),
                       OPS_LOG_E(context_->opName, "%s actual_seq_lengths_q shape size(%u) should equal actual_seq_lengths_kv shape size(%u)", layout.c_str(), actualLenQDims_, actualLenDims_),
                       return ge::GRAPH_FAILED);
            batchSizeQ_ = batchSize_ = context_->actualSeqLengthsQ.tensor->GetShapeSize();
            tSeqSize_ = context_->query.shape->GetStorageShape().GetDim(0);
            OPS_ERR_IF((tSeqSize_ > 1024 * 1024 / qTypeSize),  // T不大于1M
                       OPS_LOG_E(context_->opName, "%s query T should <= 1M", layout.c_str()),
                       return ge::GRAPH_FAILED);

            const int64_t *actualSeqQTnd = context_->actualSeqLengthsQ.tensor->GetData<int64_t>();
            std::vector<int64_t> actualSeqQ(actualLenQDims_);
            int64_t tmpQSeqSize = 0;

            for (int b = 0; b < static_cast<int>(actualLenQDims_); b++) {
                actualSeqQ[b] = (b <= 0) ? actualSeqQTnd[0] : (actualSeqQTnd[b] - actualSeqQTnd[b - 1]);
                OPS_ERR_IF((actualSeqQ[b] < 0) || (actualSeqQ[b] > 16),     // 16 MTP最大QS
                           OPS_LOG_E(context_->opName, "%s QS(%ld) of batch(%d) computed by actual_seq_lengths should be in range [0, 16].", layout.c_str(), actualSeqQ[b], b),
                           return ge::GRAPH_FAILED);
                tmpQSeqSize = std::max(tmpQSeqSize, actualSeqQ[b]);
            }

            OPS_ERR_IF((tSeqSize_ != actualSeqQTnd[actualLenQDims_ - 1]),
                        OPS_LOG_E(context_->opName, "%s T(%u) should be equal to the last element of actual_seq_lengths_q(%ld).", layout.c_str(), tSeqSize_, actualSeqQTnd[actualLenQDims_ - 1]),
                        return ge::GRAPH_FAILED);

            qSeqSize_ = tmpQSeqSize;
            OPS_LOG_I(context_->opName, "TND MAX actualSeqQ:%u", qSeqSize_);
        }
    } else {
        qSeqSize_ = sOfQuery;
    }
    s1SplitSize_ = qSeqSize_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::InputAttrsPreProcess()
{
    const uint32_t *innerPrecisePtr = context_->innerPrecise;
    innerPrecise_ = innerPrecisePtr ? *innerPrecisePtr : IFA_HIGH_PERFORMANCE; // 910B默认高性能
    OPS_ERR_IF(((innerPrecise_ != IFA_HIGH_PERFORMANCE) && (innerPrecise_ != IFA_HIGH_PRECISION)),
        OPS_LOG_E(context_->opName, "precision mode[%u] should be 0 or 1", innerPrecise_),
        return ge::GRAPH_FAILED); // 当前只支持高精度0和高性能1
    OPS_LOG_D(context_->opName, "innerPrecise is %u", innerPrecise_);

    blockTypeSize_ = sizeof(float); // 默认按照float计算
    pageAttentionFlag_ = context_->blockTable.tensor != nullptr;

    if (!pageAttentionFlag_) {
        uint32_t kvBatch = context_->key.shape->GetStorageShape().GetDim(0);
        batchContinuousFlag_ = (batchSize_ == kvBatch);
    } else {
        uint32_t blockTableDim0 = context_->blockTable.tensor->GetStorageShape().GetDim(0);
        uint32_t blockTableDim1 = context_->blockTable.tensor->GetStorageShape().GetDim(1);
        OPS_LOG_I(context_->opName, "pageAttentionFlag_ is true. The shape of blockTable is [%u, %u].", blockTableDim0, blockTableDim1);
        OPS_ERR_IF(
            inputKvType_ == ge::DT_INT4 && inputLayout_ != IfaLayout::BSH_BSND,
            OPS_LOG_E(context_->opName,
                "IFA don't support PageAttenion if the KV Inputtype is INT4 or INT32 and inputlayout isn't BSH_BSND currently."),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            context_->blockTable.tensor->GetStorageShape().GetShapeSize() == 0,
            OPS_LOG_E(context_->opName, "check blockTable shape failed, blockTable shapeSize is zero."),
            return ge::GRAPH_FAILED);
        if (inputLayout_ == IfaLayout::TND && !isWorkspace_) {
            OPS_ERR_IF(blockTableDim0 != actualLenQDims_, 
                OPS_LOG_E(context_->opName, "The actual sequence length dimension for Q[%u] in TND must match the B-axis of block table[%u].", actualLenQDims_, blockTableDim0),
                return ge::GRAPH_FAILED);
        }
    }

    if (context_->softmaxLseFlag != nullptr) {
        softmaxLseFlag_ = *context_->softmaxLseFlag;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::SetQuantFlag()
{
    antiQuantFlag_ = (inputQType_ != inputKvType_) && (inputKvType_ == ge::DT_INT8 || inputKvType_ == ge::DT_INT4);
    if (antiQuantFlag_) {
        if (innerPrecise_ == IFA_HIGH_PRECISION) {
            msdIterNum_ = inputKvType_ == ge::DT_INT4 ? KVINT4_ITER_NUM : HIGH_PRECISION_ITER_NUM;
        } else {
            msdIterNum_ = inputKvType_ == ge::DT_INT4 ? KVINT4_ITER_NUM : ITER_NUM;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ProcessBaseInputs()
{
    if ((CheckBaseInputsNull() != ge::GRAPH_SUCCESS) ||
        (QKVPreProcess() != ge::GRAPH_SUCCESS) ||
        (InputAttrsPreProcess() != ge::GRAPH_SUCCESS) ||
        (KvShapePostProcess() != ge::GRAPH_SUCCESS) ||
        (CheckQKOutShape() != ge::GRAPH_SUCCESS) ||
        (CheckInputFormatAndLimits() != ge::GRAPH_SUCCESS) ||
        (SetL2CacheFlag() != ge::GRAPH_SUCCESS) ||
        (SetQuantFlag() != ge::GRAPH_SUCCESS) ||
        (InitInOutMode() != ge::GRAPH_SUCCESS)) {
            return ge::GRAPH_FAILED;
        }
    return ge::GRAPH_SUCCESS;
}

void IFATiling::SetupPerfMode()
{
    // 310P
    if (socVersion_ == IfaSocVersion::SOC_ASCEND_310P) {
        perfMode_ = IfaPerfMode::BMM_ALL_BY_VEC;
    } else {
        if (gqaKvNZFlag_) {
            perfMode_ = IfaPerfMode::CUBE_VIEW_MM_DD;
            return;
        }
        if (ropeFlag_) {
            perfMode_ = IfaPerfMode::CUBE_VIEW_MM_MLA;
        } else if (EnableCubeViewMMDD()) {
            perfMode_ = IfaPerfMode::CUBE_VIEW_MM_DD;
        } else {
            if (EnableAllVec()) {
                perfMode_ = IfaPerfMode::BMM_ALL_BY_VEC;
            } else if (EnableCubeViewMMFullLoad()) {
                perfMode_ = IfaPerfMode::CUBE_VIEW_MM_FULL_LOAD;
            } else if (EnableCubeViewMM()) {
                perfMode_ = IfaPerfMode::CUBE_VIEW_MM;
            }
        }
    }
}

void IFATiling::UpdatePerfMode()
{
    if (EnableC1V1()) {
        perfMode_ = IfaPerfMode::C1_V1;
    }
}

void IFATiling::UpdateL2CacheOffFlag()
{
    if (perfMode_ != IfaPerfMode::CUBE_VIEW_MM_DD) {
        return;
    }
    if (inputKvLayout_ == IfaLayout::NZ || inputKvLayout_ == IfaLayout::BNSD) {
        l2CacheOffFlag_ = 1;
        OPS_LOG_D(context_->opName, "KV layout is NZ or BNSD, set l2CacheOffFlag_ = 1.");
    } else if (inputKvLayout_ == IfaLayout::BSH_BSND) {
        if (numKvHeads_ == 1) {
            l2CacheOffFlag_ = 1;
            OPS_LOG_D(context_->opName, "KV layout is BSH and numKvHeads is 1, set l2CacheOffFlag_ = 1.");
        }
    }
}

ge::graphStatus IFATiling::ProcessPageAttentionFlag()
{
    maxBlockNumPerBatch_ = context_->blockTable.tensor->GetStorageShape().GetDim(1);
    sMax_ = maxBlockNumPerBatch_ * blockSize_;
    seqSize_ = sMax_;
    uint32_t kDimNum = context_->key.shape->GetStorageShape().GetDimNum();
    if (inputLayout_ == IfaLayout::TND) {
        if (kDimNum == 3U) { // BSH
            inputKvLayout_ = IfaLayout::BSH_BSND;
        } else if (kDimNum == 4U) { // BNSD
            inputKvLayout_ = IfaLayout::BNSD;
        } else if (kDimNum == 5U) { // NZ: block_num, N, D/12, block_size, 16
            inputKvLayout_ = IfaLayout::NZ;
        }
    } else {
        if (ropeFlag_ || gqaKvNZFlag_) {
            if (kDimNum == 3U) { // BSH
                inputKvLayout_ = IfaLayout::BSH_BSND;
            } else if (kDimNum == 4U) { // BNSD
                inputKvLayout_ = IfaLayout::BNSD;
            } else if (kDimNum == 5U) { // NZ: block_num, N, D/(32/sizeof(KV_T)), block_size, (32/sizeof(KV_T))
                inputKvLayout_ = IfaLayout::NZ;
            } else {
                OPS_LOG_E(context_->opName, "The dim of keyShape[%u] should be one of 3,4,5.", kDimNum);
                    return ge::GRAPH_FAILED;
            }
        } else {
            if (kDimNum == 3U) { // BSH
                inputLayout_ = IfaLayout::BSH_BSND;
            } else { //BNSD
                inputLayout_ = IfaLayout::BNSD;
            }
        }
    }

    const std::string inputLayoutStr = context_->layOut;
    bool isPAinputLayoutStr = inputLayoutStr != "BNSD" && inputLayoutStr != "TND" && inputLayoutStr != "TND_NTD" &&
        inputLayoutStr != "BNSD_NBSD" && *context_->innerPrecise != ATB_INNER_PRECISE;
    OPS_ERR_IF((kDimNum == DIM_BNSD && isPAinputLayoutStr),
        OPS_LOG_E(context_->opName, "when Page Attention scene, kvcache is BNBD, query layout must be BNSD, BNSD_NBSD, TND or TND_NTD"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::KvShapePostProcess()
{
    if (pageAttentionFlag_) {
        return ProcessPageAttentionFlag();
    }

    auto batchOfQuery = context_->query.shape->GetStorageShape().GetDim(0);
    auto batchOfKey = context_->key.shape->GetStorageShape().GetDim(0);

    uint32_t tmpSeqSize = 0;
    for (size_t i = 0; i < context_->kCache.size(); i++) {
        auto keyShape = context_->kCache[i];
        auto valueShape = context_->vCache[i];

        if ((keyShape == nullptr) || (valueShape == nullptr)) {
            OPS_LOG_E("context_->opName",
                "kv tensor list length should be greater than or equal to q batch, "
                "kv tensor list index[%lu] is null, q batch: %ld",
                i, batchOfQuery);
            return ge::GRAPH_FAILED;
        }

        if (!ShapeEqual(keyShape->GetStorageShape(), valueShape->GetStorageShape())) {
            OPS_LOG_E(context_->opName, "k v shape shoud be same ");
            return ge::GRAPH_FAILED;
        }

        if ((!(pageAttentionFlag_ || batchOfQuery == batchOfKey) && CheckKVShape(i, keyShape, valueShape) != ge::GRAPH_SUCCESS) ||
            CheckKeyShapeTensor(keyShape->GetStorageShape()) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }

        uint32_t seqSize;
        if (inputLayout_ == IfaLayout::BSH_BSND) {
            seqSize = keyShape->GetStorageShape().GetDim(1);
        } else {
            seqSize = keyShape->GetStorageShape().GetDim(2); // 2, dim of S
        }

        /* 原则上空tensor为S=0，兼容ShapeSize=0场景 */
        if (seqSize != 0 && keyShape->GetStorageShape().GetShapeSize() == 0) {
            seqSize = 0;
        }

        if (seqSize == 0) {
            hasZeroSeqKVTensor_ = true;
        }
        if (i == 0) {
            tmpSeqSize = seqSize;
        } else {
            if (seqSize != tmpSeqSize) {
                isSameSeqAllKVTensor_ = false;
            }
        }

        sMax_ = std::max(seqSize, sMax_);
        kvListSeqLens_.push_back(seqSize);
    }
    seqSize_ = sMax_;
    inputKvLayout_ = inputLayout_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ZeroTensorProcess()
{
    if (sMax_ == 0) {
        /*
         * 1024，空tensor场景下，作为默认值完成后续计算
         * 避免matmal tiling  softmax tiling异常
         * kernel计算使用真实的seqSize=0, 与actuseq_len流程归一
         */
        seqSize_ = 1024;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::InitInOutMode()
{
    if (inputQType_ == ge::DT_INT8 && outputType_ == ge::DT_INT8) {
        inOutMode_ = TilingInOutMode::INT8_INT8;
    } else if (inputQType_ == ge::DT_INT8 && outputType_ == ge::DT_FLOAT16) {
        inOutMode_ = TilingInOutMode::INT8_FP16;
    } else if (inputQType_ == ge::DT_FLOAT16 && outputType_ == ge::DT_INT8) {
        inOutMode_ = TilingInOutMode::FP16_INT8;
    } else if (inputQType_ == ge::DT_FLOAT16 && outputType_ == ge::DT_FLOAT16) {
        inOutMode_ = TilingInOutMode::FP16_FP16;
    } else if (inputQType_ == ge::DT_BF16 && outputType_ == ge::DT_BF16) {
        inOutMode_ = TilingInOutMode::BF16_BF16;
    } else if (inputQType_ == ge::DT_BF16 && outputType_ == ge::DT_INT8) {
        inOutMode_ = TilingInOutMode::BF16_INT8;
    } else if (inputQType_ == ge::DT_FLOAT && outputType_ == ge::DT_FLOAT) {
        inOutMode_ = TilingInOutMode::FP32_FP32;
    } else if (inputQType_ == ge::DT_INT8 && outputType_ == ge::DT_BF16) {
        inOutMode_ = TilingInOutMode::INT8_BF16;
    } else {
        OPS_LOG_E(context_->opName, "input dtype %d with output dtype %d is not currently supported.", inputQType_,
                  outputType_);
        return ge::GRAPH_FAILED;
    }
    if ((socVersion_ == IfaSocVersion::SOC_ASCEND_310P) && (inOutMode_ != TilingInOutMode::FP16_FP16)) {
        OPS_LOG_E(context_->opName,
            "input dtype float16 with output dtype float16 is currently supported when 310P, but "
            "current input dtype is %d and output dtype is %d",
            inputQType_, outputType_);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ProcessOptionalTensors()
{
    if ((ProcessActualSeqLen() != ge::GRAPH_SUCCESS) ||
        (ProcessPseShift() != ge::GRAPH_SUCCESS) ||
        (ProcessAttenMask() != ge::GRAPH_SUCCESS) ||
        (ProcessQuant1() != ge::GRAPH_SUCCESS) ||
        (ProcessQuant2() != ge::GRAPH_SUCCESS) ||
        (ProcessDequant1() != ge::GRAPH_SUCCESS) ||
        (ProcessDequant2() != ge::GRAPH_SUCCESS) ||
        (ProcessQuant() != ge::GRAPH_SUCCESS) ||
        (ProcessAntiQuant() != ge::GRAPH_SUCCESS) ||
        (ProcessBlockTable() != ge::GRAPH_SUCCESS) ||
        (ProcessKVPaddingSize() != ge::GRAPH_SUCCESS) ||
        (ProcessMlaRope() != ge::GRAPH_SUCCESS) || 
        (ProcessGqaKvNz() != ge::GRAPH_SUCCESS)) {
        return ge::GRAPH_FAILED;
    }

    // for kv shared prefix
    if ((ProcessSharedPrefix() != ge::GRAPH_SUCCESS) || (ProcessSharedPrefixLen() != ge::GRAPH_SUCCESS)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ProcessActualSeqLen()
{
    if (inputLayout_ == IfaLayout::TND) {
        if (isWorkspace_) {
            actualSeqLenFlag_ = true;
            maxActualseq_ = sMax_;
            return ge::GRAPH_SUCCESS;
        }

        // Q的actual_seq要求非空
        if (context_->actualSeqLengthsQ.tensor == nullptr) {
            OPS_LOG_E(context_->opName, "TND actual_seq_lengths_q should not be null!");
            return ge::GRAPH_FAILED;
        }
        actualLenQDims_ = context_->actualSeqLengthsQ.tensor->GetShapeSize();
        if (actualLenQDims_ == 0) {
            OPS_LOG_E(context_->opName, "TND actualLenQDims_ is 0!");
            return ge::GRAPH_FAILED;
        }

        // KV的actual_seq要求非空
        if (context_->actualSeqLengths.tensor == nullptr) {
            OPS_LOG_E(context_->opName, "TND actual_seq_lengths_kv should not be null!");
            return ge::GRAPH_FAILED;
        }
        actualLenDims_ = context_->actualSeqLengths.tensor->GetShapeSize();
        if (actualLenDims_ == 0) {
            OPS_LOG_E(context_->opName, "TND actualLenDims_ is 0!");
            return ge::GRAPH_FAILED;
        }

        actualSeqLenFlag_ = true;
        maxActualseq_ = sMax_;
    } else {
        if (context_->actualSeqLengths.tensor == nullptr) {
            OPS_LOG_D(context_->opName, "actual_seq_lengths is nullptr");
            maxActualseq_ = sMax_;

            // pa场景必须带actual_seq_lens；第1次tiling调用时(isWorkspace为true)
            // actualSeqLengths会被强制置None，需要跳过校验
            OPS_LOG_D(context_->opName, "isWorkspace: %d", isWorkspace_);
            if (pageAttentionFlag_ && (!isWorkspace_)) {
                OPS_LOG_E(context_->opName,
                    "actual_seq_lengths is null, but actual_seq_lengths must exist in pageAttention scene");
                return ge::GRAPH_FAILED;
            }
        return ge::GRAPH_SUCCESS;
        }
        OPS_LOG_D(context_->opName, "actual_seq_lengths is not nullptr");

        actualSeqLenFlag_ = true;
        actualLenDims_ = context_->actualSeqLengths.tensor->GetShapeSize();
        OPS_LOG_D(context_->opName, "number of elements in actual_seq_lengths is %u", actualLenDims_);
        if (actualLenDims_ == 0) {
            // pa场景必须带actual_seq_lens
            if (pageAttentionFlag_) {
                OPS_LOG_W(context_->opName, "actual_seq_lengths size[%u] can not be zero in pageAttention scene",
                        actualLenDims_);
            }
            maxActualseq_ = sMax_;
            return ge::GRAPH_SUCCESS;
        }

        OPS_ERR_IF(actualLenDims_ != 1 && actualLenDims_ < batchSize_,
            OPS_LOG_E(context_->opName,
                "actual_seq_lengths size[%u] should be greater than q batch[%u] or equal to 1.",
                actualLenDims_, batchSize_),
            return ge::GRAPH_FAILED);

        actualLenDims_ = std::min(actualLenDims_, batchSize_);
    }

    const int64_t *actualLenData = context_->actualSeqLengths.tensor->GetData<int64_t>();
    if (actualLenData != nullptr) {
        OPS_LOG_D(context_->opName, "data of actual_seq_lengths is not nullptr");
        uint32_t loop = ((actualLenDims_ == 1) && (kvListSeqLens_.size() == 1)) ? 1 : batchSize_;
        for (uint32_t i = 0; i < loop; i++) {
            int64_t actLen = (actualLenDims_ == 1) ? actualLenData[0] : actualLenData[i];
            OPS_ERR_IF(
                actLen < 0, // actualSeqLengths必须大于0
                OPS_LOG_E(context_->opName,
                          "the value of actual_seq_lengths[%u] must be greater than or equal to 0, but it is %ld", i,
                          actLen),
                return ge::GRAPH_FAILED);
            OPS_LOG_I(context_->opName, "The vlaue of KV's actual_seq_lengths[%u] is %ld.", i, actLen);
            if (!pageAttentionFlag_) {
                uint32_t seqSize = (kvListSeqLens_.size() == 1) ? kvListSeqLens_[0] : kvListSeqLens_[i];
                OPS_ERR_IF(static_cast<uint32_t>(actLen) > seqSize,
                    OPS_LOG_E(context_->opName,
                        "actual_seq_lengths[%u](%ld) cannot be greater than seq_length(%u) in input key.",
                        i, actLen, seqSize),
                    return ge::GRAPH_FAILED);
            }
            maxActualseq_ =
                maxActualseq_ < static_cast<uint32_t>(actLen) ? static_cast<uint32_t>(actLen) : maxActualseq_;
            if (actLen == 0) {
                hasZeroActualseq_ = true;
            }
            if (actualLenData[i] != actualLenData[0]) {
                isSameActualseq_ = false;
            }
        }
    } else {
        OPS_LOG_D(context_->opName, "data of actual_seq_lengths is nullptr");
        // pa场景必须带actual_seq_lens
        if (pageAttentionFlag_ && (!isWorkspace_)) {
            OPS_LOG_W(context_->opName, "data of actual_seq_lengths can not be nullptr in pageAttention scene");
        }
        maxActualseq_ = sMax_;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ProcessQuant1()
{
    auto dqtScale1 = context_->deqScale1.tensor;
    auto qtScale1 = context_->quantScale1.tensor;
    auto dqtScale2 = context_->deqScale2.tensor;

    if (inputQType_ != ge::DT_INT8) {
        OPS_ERR_IF(dqtScale1 != nullptr,
                   OPS_LOG_E(context_->opName, "when input type is not int8, dqtScale1 should be null"),
                   return ge::GRAPH_FAILED);
        OPS_ERR_IF(qtScale1 != nullptr,
                   OPS_LOG_E(context_->opName, "when input type is not int8, qtScale1 should be null"),
                   return ge::GRAPH_FAILED);
        OPS_ERR_IF(dqtScale2 != nullptr,
                   OPS_LOG_E(context_->opName, "when input type is not int8, dqtScale2 should be null"),
                   return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckQueryQuantParam4FullQuant(const gert::Shape dequantScaleQueryShape) const
{
    auto queryShape = context_->query.shape->GetStorageShape();
    std::string layout(context_->layOut);
    if (layout == "BSH" || layout == "BSH_NBSD") {
        OPS_ERR_IF(queryShape.GetDimNum() != (dequantScaleQueryShape.GetDimNum()),
            OPS_LOG_E(context_->opName,
                "when the dtype of query is int8, the dim of dequantScaleQuery should be %d, but it is %d",
                (int32_t)(queryShape.GetDimNum()), (int32_t)dequantScaleQueryShape.GetDimNum()),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(queryShape.GetDim(0) != dequantScaleQueryShape.GetDim(0),
                OPS_LOG_E(context_->opName,
                    "the %urd dim of dequantScaleQuery is %d, the %urd dim of query is %d, "
                    "they should be same when the dtype of query is int8.",
                    0, (int32_t)dequantScaleQueryShape.GetDim(0), 0, (int32_t)queryShape.GetDim(0)),
                return ge::GRAPH_FAILED);
        OPS_ERR_IF(queryShape.GetDim(1) != dequantScaleQueryShape.GetDim(1),
                OPS_LOG_E(context_->opName,
                    "the %urd dim of dequantScaleQuery is %d, the %urd dim of query is %d, "
                    "they should be same when the dtype of query is int8.",
                    1, (int32_t)dequantScaleQueryShape.GetDim(1), 1, (int32_t)queryShape.GetDim(1)),
                return ge::GRAPH_FAILED);
        OPS_ERR_IF(numHeads_ != dequantScaleQueryShape.GetDim(2), // 2: dim index
                OPS_LOG_E(context_->opName,
                    "the %urd dim of dequantScaleQuery is %d, the numHeads of query is %d, "
                    "they should be same when the dtype of query is int8.",
                    2, (int32_t)dequantScaleQueryShape.GetDim(2), (int32_t)numHeads_), // 2: dim index
                return ge::GRAPH_FAILED);
    } else {
        OPS_ERR_IF(queryShape.GetDimNum() != (dequantScaleQueryShape.GetDimNum() + 1),
            OPS_LOG_E(context_->opName,
                "when the dtype of query is int8, the dim of dequantScaleQuery should be %d, but it is %d",
                (int32_t)(queryShape.GetDimNum() - 1), (int32_t)dequantScaleQueryShape.GetDimNum()),
            return ge::GRAPH_FAILED);
        for (uint32_t i = 0; i < dequantScaleQueryShape.GetDimNum(); i++) {
            OPS_ERR_IF(queryShape.GetDim(i) != dequantScaleQueryShape.GetDim(i),
                OPS_LOG_E(context_->opName,
                    "the %urd dim of dequantScaleQuery is %d, the %urd dim of query is %d, "
                    "they should be same when the dtype of query is int8.",
                    i, (int32_t)dequantScaleQueryShape.GetDim(i), i, (int32_t)queryShape.GetDim(i)),
                return ge::GRAPH_FAILED);
        }
    }

    return ge::GRAPH_SUCCESS;
}
ge::graphStatus IFATiling::CheckKVQuantParam4FullQuant(const gert::Shape dequantScaleKVShape) const
{
    OPS_ERR_IF(dequantScaleKVShape.GetDimNum() != 1,
        OPS_LOG_E(context_->opName,
            "when the dtype of query is int8, the dim of dequantScaleKV should be 1, but it is %d",
            (int32_t)dequantScaleKVShape.GetDimNum()),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(dequantScaleKVShape.GetDim(0) != 1,
        OPS_LOG_E(context_->opName,
            "when the dtype of query is int8, the %drd dim of dequantScaleKV should be 1, but it is %d",
            0, (int32_t)dequantScaleKVShape.GetDim(0)),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ProcessQuant()
{
    if (inputQType_ != ge::DT_INT8) {
        return ge::GRAPH_SUCCESS;
    }

    OPS_ERR_IF(!ropeFlag_,
        OPS_LOG_E(context_->opName, "when input type is int8, query_rope and key rope should not be null"),
        return ge::GRAPH_FAILED);

    // 全量化暂不支持quantScale1/deqScale1/deqScale2
    OPS_ERR_IF((context_->quantScale1.tensor != nullptr ||
        context_->deqScale1.tensor != nullptr || context_->deqScale2.tensor != nullptr),
        OPS_LOG_E(context_->opName, "when input type is int8, quantScale1/deqScale1/deqScale2 should be null"), return ge::GRAPH_FAILED);

    auto dequantScaleQuery = context_->dequantScaleQuery.tensor;
    auto dequantScaleKey = context_->keyAntiquantScale.tensor;
    auto dequantScaleValue = context_->valueAntiquantScale.tensor;
    if (dequantScaleQuery != nullptr && dequantScaleKey != nullptr && dequantScaleValue != nullptr) {
        OPS_ERR_IF(CheckQueryQuantParam4FullQuant(dequantScaleQuery->GetStorageShape()) != ge::GRAPH_SUCCESS,
            OPS_LOG_E(context_->opName, "dequant_scale_query shape is illegal"), return ge::GRAPH_FAILED);
        OPS_ERR_IF(CheckKVQuantParam4FullQuant(dequantScaleKey->GetStorageShape()) != ge::GRAPH_SUCCESS,
            OPS_LOG_E(context_->opName, "dequant_scale_key shape is illegal"), return ge::GRAPH_FAILED);
        OPS_ERR_IF(CheckKVQuantParam4FullQuant(dequantScaleValue->GetStorageShape()) != ge::GRAPH_SUCCESS,
            OPS_LOG_E(context_->opName, "dequant_scale_value shape is illegal"), return ge::GRAPH_FAILED);
    } else {
        OPS_LOG_E(context_->opName,
            "when input type is int8, [dequantScaleQuery, keyAntiquantScale, valueAntiquantScale] should not be null");
        return ge::GRAPH_FAILED;
    }

    int64_t queryQuantMode = context_->queryQuantMode != nullptr ? *context_->queryQuantMode : 0;
    OPS_ERR_IF((queryQuantMode != DEQUANT_PER_TOKEN_HEAD_MODE),
        OPS_LOG_E(context_->opName, "when input type is int8, queryQuantMode should be 3"), return ge::GRAPH_FAILED);

    int64_t keyQuantMode = context_->keyAntiquantMode != nullptr ? *context_->keyAntiquantMode : 0;
    int64_t valueQuantMode = context_->valueAntiquantMode != nullptr ? *context_->valueAntiquantMode : 0;
    OPS_ERR_IF((keyQuantMode != DEQUANT_PER_CHANNEL_MODE || valueQuantMode != DEQUANT_PER_CHANNEL_MODE),
        OPS_LOG_E(context_->opName, "when input type is int8, keyAntiquantMode and valueAntiquantMode should be 0"),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((context_->dequantScaleQuery.desc == nullptr || context_->keyAntiquantScale.desc == nullptr ||
        context_->valueAntiquantScale.desc == nullptr),
        OPS_LOG_E(context_->opName, "when input type is int8, dequantScaleQuery/keyAntiquantScale/valueAntiquantScale desc should not be null"),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->dequantScaleQuery.desc->GetDataType() != ge::DT_FLOAT ||
        context_->keyAntiquantScale.desc->GetDataType() != ge::DT_FLOAT ||
        context_->valueAntiquantScale.desc->GetDataType() != ge::DT_FLOAT),
        OPS_LOG_E(context_->opName, "when input type is int8, dequantScaleQuery/keyAntiquantScale/valueAntiquantScale dtype should be fp32"),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((context_->queryRope.desc == nullptr || context_->keyRope.desc == nullptr),
        OPS_LOG_E(context_->opName, "when input type is int8, query_rope and key rope desc should not be null"), return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->queryRope.desc->GetDataType() != ge::DT_BF16 ||
        context_->keyRope.desc->GetDataType() != ge::DT_BF16),
        OPS_LOG_E(context_->opName, "when input type is int8, query_rope and key rope dtype should be bf16"), return ge::GRAPH_FAILED);

    quantFlag_ = true;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ProcessQuant2Dtype()
{
    if (outputType_ == ge::DT_INT8) {
        OPS_ERR_IF(context_->quantScale2.tensor == nullptr,
            OPS_LOG_E(context_->opName, "output data type is int8, but input tensor quantScale2 is null"),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(context_->quantScale2.desc == nullptr,
            OPS_LOG_E(context_->opName, "Desc of quantScale2 input tensor is null."), return ge::GRAPH_FAILED);
        OPS_ERR_IF(context_->quantScale2.desc->GetDataType() != ge::DT_BF16 &&
            context_->quantScale2.desc->GetDataType() != ge::DT_FLOAT,
            OPS_LOG_E(context_->opName, "quantScale2 type(%d) should be bf16 or fp32",
                context_->quantScale2.desc->GetDataType()),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(context_->quantOffset2.desc != nullptr &&
            context_->quantScale2.desc->GetDataType() != context_->quantOffset2.desc->GetDataType(),
            OPS_LOG_E(context_->opName, "quantScale2 dtype(%d) and quantOffset2 dtype(%d) are not the same",
                context_->quantScale2.desc->GetDataType(), context_->quantOffset2.desc->GetDataType()),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(inputQType_ != ge::DT_BF16 && context_->quantScale2.desc->GetDataType() == ge::DT_BF16,
            OPS_LOG_E(context_->opName, "quantScale2 and quantOffset2 support bf16 when inputQ type is bf16"),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            inputKvType_ == ge::DT_INT4 && context_->quantScale2.tensor != nullptr,
            OPS_LOG_E(context_->opName, "PostQuant is not supported if Input Kv Dtype is INT4 or INT32 currently."),
            return ge::GRAPH_FAILED);
        if (context_->quantScale2.desc->GetDataType() == ge::DT_BF16) {
            isOutQuantTypeBf16_ = true;
        }
    } else {
        OPS_ERR_IF(context_->quantScale2.tensor != nullptr,
                   OPS_LOG_E(context_->opName, "output data type is not int8, but quantScale2 exist"),
                   return ge::GRAPH_FAILED);
        OPS_ERR_IF(context_->quantOffset2.tensor != nullptr,
                   OPS_LOG_E(context_->opName, "output data type is not int8, but quantOffset2 exist"),
                   return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ProcessQuant2()
{
    auto qtScale2 = context_->quantScale2.tensor;
    auto qtOffset2 = context_->quantOffset2.tensor;
    auto qtScale2Desc = context_->quantScale2.desc;
    auto qtOffset2Desc = context_->quantOffset2.desc;

    if (ProcessQuant2Dtype() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (outputType_ == ge::DT_INT8) {
        if (qtScale2->GetShapeSize() == 1) {
            OPS_LOG_D(context_->opName, "quant scale2 is a const value.");
        } else {
            OPS_LOG_D(context_->opName, "quant scale2 is a tensor.");
            if (CheckQuant2Shape(qtScale2->GetStorageShape()) != ge::GRAPH_SUCCESS) {
                return ge::GRAPH_FAILED;
            }
            isOutQuantPerChnOut_ = true;
        }

        // for offset optional
        if (qtOffset2 != nullptr && qtOffset2Desc != nullptr && qtScale2Desc != nullptr) {
            if (qtScale2Desc->GetDataType() != qtOffset2Desc->GetDataType()) {
                OPS_LOG_E(context_->opName, "quant_scale2 and quant_offset2 should have the same data type.");
                return ge::GRAPH_FAILED;
            }
            if (qtOffset2->GetShapeSize() == 1) {
                OPS_LOG_D(context_->opName, "quant offset2 is a const value.");
            } else {
                OPS_LOG_D(context_->opName, "quant offset2 is a tensor.");
                if (CheckQuant2Shape(qtOffset2->GetStorageShape()) != ge::GRAPH_SUCCESS) {
                    OPS_LOG_E(context_->opName, "check quant Offset2 shape failed");
                    return ge::GRAPH_FAILED;
                }
                isOutQuantPerChnOut_ = true;
            }
        }
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ProcessDequant1()
{
    if (context_->deqScale1.tensor == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ProcessDequant2()
{
    if (context_->deqScale2.tensor == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckKVAntiQuantParamsShapeInPagedAttention(const gert::Shape &inputParaShape) {
    if (antiquantPerHeadFlag_) { // per-token-head, [block_num, kv_head_num, block_size]
        OPS_ERR_IF((inputParaShape.GetDim(0) != totalBlockNum_),
            OPS_LOG_E(context_->opName,
                "The 1st dim of antiquant parameter should be %u instead of the current %ld",
                totalBlockNum_, inputParaShape.GetDim(0)),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            (inputParaShape.GetDim(1) != numKvHeads_),
            OPS_LOG_E(context_->opName,
                "The 2nd dim of antiquant parameter should be %u instead of the current %ld",
                numKvHeads_, inputParaShape.GetDim(1)),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            (inputParaShape.GetDim(2) != blockSize_),
            OPS_LOG_E(context_->opName,
                "The 3rd dim of antiquant parameter should be %u instead of the current %ld",
                blockSize_, inputParaShape.GetDim(2)),
            return ge::GRAPH_FAILED);
    } else { // per-token, [block_num, block_size]
        OPS_ERR_IF((inputParaShape.GetDim(0) != totalBlockNum_),
            OPS_LOG_E(context_->opName,
                "The 1st dim of antiquant parameter should be %u instead of the current %ld",
                totalBlockNum_, inputParaShape.GetDim(0)),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            (inputParaShape.GetDim(1) != blockSize_),
            OPS_LOG_E(context_->opName,
                "The 2nd dim of antiquant parameter should be %u instead of the current %ld",
                blockSize_, inputParaShape.GetDim(1)),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckKVAntiQuantParamsInPagedAttention() {
    auto keyAntiquantScaleTensor = context_->keyAntiquantScale.tensor;
    auto KeyAntiquantScaleShape = keyAntiquantScaleTensor->GetStorageShape();
    if (CheckKVAntiQuantParamsShapeInPagedAttention(KeyAntiquantScaleShape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto keyAntiquantOffsetTensor = context_->keyAntiquantOffset.tensor;
    if (keyAntiquantOffsetTensor != nullptr) {
        auto KeyAntiquantOffsetShape = keyAntiquantOffsetTensor->GetStorageShape();
        if (CheckKVAntiQuantParamsShapeInPagedAttention(KeyAntiquantOffsetShape) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckKVAntiQuantMode() {
    if ((antiquantMode_ != DEQUANT_PER_CHANNEL_MODE) &&
            (antiquantMode_ != DEQUANT_PER_TOKEN_MODE) &&
            (antiquantMode_ != DEQUANT_PER_TENSOR_HEAD_MODE) &&
            (antiquantMode_ != DEQUANT_PER_TOKEN_HEAD_MODE) &&
            (antiquantMode_ != DEQUANT_PER_TOKEN_PA_MODE) &&
            (antiquantMode_ != DEQUANT_PER_TOKEN_HEAD_PA_MODE)) {
        OPS_LOG_E(context_->opName,
            "antiquantMode value:%u is invalid, it should be 0、1、2、3、4 or 5", antiquantMode_);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckKVAntiQuantPerToken(const gert::Shape &inputParaShape)
{
    if (inputParaShape.GetDimNum() == DIM_PER_TOKEN) {
        OPS_ERR_IF((inputParaShape.GetDim(PER_TOKEN_N) != antiquantNum_),
            OPS_LOG_E(context_->opName, "The 1st dim of antiquant should be %u instead of the current %ld",
                antiquantNum_, inputParaShape.GetDim(PER_TOKEN_N)),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF((inputParaShape.GetDim(PER_TOKEN_B) != batchSize_),
            OPS_LOG_E(context_->opName, "The 2nd dim of antiquant should be %u instead of the current %ld",
                batchSize_, inputParaShape.GetDim(PER_TOKEN_B)),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            (inputParaShape.GetDim(PER_TOKEN_S) < seqSize_),
            OPS_LOG_E(context_->opName,
                "The 3rd dim of antiquant should be greater than or equal to %u instead of the current %ld",
                seqSize_, inputParaShape.GetDim(PER_TOKEN_S)),
            return ge::GRAPH_FAILED);
    } else if (inputParaShape.GetDimNum() == DIM_PER_TOKEN_KvSplit && kvAntiParamSplitFlag_) {
        OPS_ERR_IF((inputParaShape.GetDim(PER_TOKEN_Split_B) != batchSize_),
            OPS_LOG_E(context_->opName,
                "The 1st dim of antiquant should be %u instead of the current %ld",
                batchSize_, inputParaShape.GetDim(PER_TOKEN_B)),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            (inputParaShape.GetDim(PER_TOKEN_Split_S) < seqSize_),
            OPS_LOG_E(context_->opName,
                "The 2nd dim of antiquant should be greater than or equal to %u instead of the current %ld",
                seqSize_, inputParaShape.GetDim(PER_TOKEN_S)),
            return ge::GRAPH_FAILED);
    } else {
        OPS_LOG_E(context_->opName, "The dim of antiquant is illegal, When per_token mode.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckKVAntiQuantParaShapeLegal(const gert::Shape &inputParaShape)
{
    if (kvAntiParamSplitFlag_) {
        antiquantNum_ = 1;
    }
    if ((antiquantMode_ == PER_CHANNEL_MODE) && gqaKvNZFlag_) {
        if (inputParaShape.GetDimNum() == DIM_PER_CHANNEL_KVNZ_BNSD ||
            inputParaShape.GetDimNum() == DIM_PER_CHANNEL_KVNZ_BSND ||
            inputParaShape.GetDimNum() == DIM_PER_CHANNEL_KVNZ_BSH)
            return CheckKVAntiQuantPerChannel(inputParaShape);
    }
    gert::Shape expectParamShapePerTensor = gert::Shape({antiquantNum_});
    if (antiquantPerHeadFlag_ && !antiquantParamsInPagedAttentionFlag_) {
        // 使用pa管理scale offset后，屏蔽原有形状校验
        return CheckKVAntiQuantPerHead(inputParaShape);
    }
    if (antiquantMode_ == PER_TOKEN_MODE) { // per-token
        // 使用pa管理scale offset后，屏蔽原有形状校验
        if (antiquantParamsInPagedAttentionFlag_) {
            return ge::GRAPH_SUCCESS;
        }
        return CheckKVAntiQuantPerToken(inputParaShape);
    } else if (inputParaShape.GetDimNum() == DIM_PER_TENSOR) { // per-tensor
        antiquantMode_ = PER_CHANNEL_MODE;
        antiquantPerTensorFlag_ = 1;
        OPS_ERR_IF((inputParaShape != expectParamShapePerTensor),
            OPS_LOG_E(context_->opName,
                "The shape of antiquant parameter[%ld] is not expected. Expect[%u] When per_tensor mode.",
                inputParaShape.GetDim(BH_B_IDX), antiquantNum_),
            return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    } else if (inputParaShape.GetDimNum() == DIM_PER_CHANNEL_BNSD ||
               inputParaShape.GetDimNum() == DIM_PER_CHANNEL_BSND ||
               inputParaShape.GetDimNum() == DIM_BH) { // per-channel
        return CheckKVAntiQuantPerChannel(inputParaShape);
    } else {
        OPS_LOG_E(context_->opName, "The layout[%lu] does not match the dim of antiquant, When per_channel mode.",
                  inputParaShape.GetDimNum());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckAntiQuantParamKeyType(const gert::Tensor *antiquantOffsetTensor,
                                                      const gert::CompileTimeTensorDesc *antiquantScaleDesc,
                                                      const gert::CompileTimeTensorDesc *antiquantOffsetDesc)
{
    ge::DataType antiquantScaleType = antiquantScaleDesc->GetDataType();
    if (antiquantScaleType != inputQType_) {
        OPS_LOG_E(context_->opName, "illegal datatype of antiquant scale, it should be same with input qtype");
        return ge::GRAPH_FAILED;
    }

    if (antiquantOffsetTensor != nullptr && antiquantOffsetDesc != nullptr) {
        ge::DataType antiquantOffsetType = antiquantOffsetDesc->GetDataType();
        if (antiquantScaleType != antiquantOffsetType) {
            OPS_LOG_E(context_->opName, "datatype of antiquant scale and antiquant offset should be the same");
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckAntiQuantParamValueType(const gert::Tensor *antiquantOffsetTensor,
                                                        const gert::CompileTimeTensorDesc *antiquantScaleDesc,
                                                        const gert::CompileTimeTensorDesc *antiquantOffsetDesc)
{
    ge::DataType antiquantScaleType = antiquantScaleDesc->GetDataType();
    if (antiquantScaleType != ge::DT_FLOAT) {
        OPS_LOG_E(context_->opName, "per-token mode is enabled, datatype of antiquant scale should be float32 ");
        return ge::GRAPH_FAILED;
    }

    if (antiquantOffsetTensor != nullptr && antiquantOffsetDesc != nullptr) {
        ge::DataType antiquantOffsetType = antiquantOffsetDesc->GetDataType();
        if (antiquantScaleType != antiquantOffsetType) {
            OPS_LOG_E(context_->opName, "datatype of antiquant scale and antiquant offset should be the same");
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ProcessAntiQuant()
{
    auto antiquantScaleTensor = context_->antiquantScale.tensor;
    auto antiquantScaleDesc = context_->antiquantScale.desc;
    auto antiquantOffsetTensor = context_->antiquantOffset.tensor;
    auto antiquantOffsetDesc = context_->antiquantOffset.desc;
    auto keyAntiquantScaleTensor = context_->keyAntiquantScale.tensor;
    auto keyAntiquantScaleDesc = context_->keyAntiquantScale.desc;
    auto keyAntiquantOffsetTensor = context_->keyAntiquantOffset.tensor;
    auto keyAntiquantOffsetDesc = context_->keyAntiquantOffset.desc;
    auto valueAntiquantScaleTensor = context_->valueAntiquantScale.tensor;
    auto valueAntiquantOffsetTensor = context_->valueAntiquantOffset.tensor;
    auto valueAntiquantOffsetDesc = context_->valueAntiquantOffset.desc;
    auto valueAntiquantScaleDesc = context_->valueAntiquantScale.desc;
    auto keyRopeAntiquantScaleTensor = context_->keyRopeAntiquantScale.tensor;

    if ((!antiQuantFlag_ && (antiquantScaleTensor != nullptr || antiquantOffsetTensor != nullptr ||
                            keyAntiquantScaleTensor != nullptr || keyAntiquantOffsetTensor != nullptr ||
                            valueAntiquantScaleTensor != nullptr || valueAntiquantOffsetTensor != nullptr ||
                            keyRopeAntiquantScaleTensor != nullptr)) && !quantFlag_) {
        OPS_LOG_E(context_->opName, "KV antiquant is unenabled, but antiquant antiquantScale/antiquantOffset exist");
        return ge::GRAPH_FAILED;
    }

    if (!antiQuantFlag_) {
        return ge::GRAPH_SUCCESS;
    }
    kvAntiParamSplitFlag_ = false;
    if (keyAntiquantScaleTensor != nullptr && valueAntiquantScaleTensor == nullptr) {
        OPS_LOG_E(context_->opName, "valueAntiquantScaleTensor is null, but keyAntiquantScaleTensor exist");
        return ge::GRAPH_FAILED;
    }
    if (valueAntiquantScaleTensor != nullptr && keyAntiquantScaleTensor == nullptr) {
        OPS_LOG_E(context_->opName, "keyAntiquantScaleTensor is null, but valueAntiquantScaleTensor exist");
        return ge::GRAPH_FAILED;
    }
    if (keyAntiquantOffsetTensor != nullptr && valueAntiquantOffsetTensor == nullptr) {
        OPS_LOG_E(context_->opName, "valueAntiquantOffsetTensor is null, but keyAntiquantOffsetTensor exist");
        return ge::GRAPH_FAILED;
    }
    if (valueAntiquantOffsetTensor != nullptr && keyAntiquantOffsetTensor == nullptr) {
        OPS_LOG_E(context_->opName, "keyAntiquantOffsetTensor is null, but valueAntiquantOffsetTensor exist");
        return ge::GRAPH_FAILED;
    }
    if (keyAntiquantScaleTensor == nullptr && keyAntiquantOffsetTensor != nullptr) {
        OPS_LOG_E(context_->opName, "keyAntiquantScaleTensor is null, but keyAntiquantOffsetTensor exist");
        return ge::GRAPH_FAILED;
    }

    if (ropeFlag_) {
        if (keyAntiquantScaleTensor != nullptr && keyRopeAntiquantScaleTensor == nullptr) {
            OPS_LOG_E(context_->opName, "Mla mode: keyRopeAntiquantScaleTensor is null, but keyAntiquantScaleTensor exist");
            return ge::GRAPH_FAILED;
        }
    }

    uint32_t keyAntiquantMode_kvSep = context_->keyAntiquantMode != nullptr ? *context_->keyAntiquantMode : 0;
    uint32_t valueAntiquantMode_kvSep = context_->valueAntiquantMode != nullptr ? *context_->valueAntiquantMode : 0;
    if (keyAntiquantOffsetTensor != nullptr && valueAntiquantOffsetTensor != nullptr) {
        OPS_ERR_IF(
            (keyAntiquantOffsetDesc == nullptr),
            OPS_LOG_E(context_->opName, "keyAntiquantOffsetTensor isn't nullptr, keyAntiquantOffsetDesc is null"),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            (valueAntiquantOffsetDesc == nullptr),
            OPS_LOG_E(context_->opName, "valueAntiquantOffsetDesc isn't nullptr, valueAntiquantOffsetDesc is null"),
            return ge::GRAPH_FAILED);
        if (keyAntiquantMode_kvSep != 0 || valueAntiquantMode_kvSep != 1) {
            OPS_ERR_IF(
                (keyAntiquantOffsetDesc->GetDataType() != valueAntiquantOffsetDesc->GetDataType()),
                OPS_LOG_E(context_->opName,
                    "keyAntiquantOffsetDesc and valueAntiquantOffsetDesc should have the same data type"),
                return ge::GRAPH_FAILED);
            if (!ShapeEqual(keyAntiquantOffsetTensor->GetStorageShape(), valueAntiquantOffsetTensor->GetStorageShape())) {
                OPS_LOG_E(context_->opName,
                    "keyAntiquantOffsetTensor and valueAntiquantOffsetTensor should have the same shape");
                return ge::GRAPH_FAILED;
            }
        }
    }
    if (keyAntiquantScaleTensor != nullptr && valueAntiquantScaleTensor != nullptr) {
        if (keyAntiquantMode_kvSep != 0 || valueAntiquantMode_kvSep != 1) {
            if (!ShapeEqual(keyAntiquantScaleTensor->GetStorageShape(), valueAntiquantScaleTensor->GetStorageShape())) {
                OPS_LOG_E(context_->opName,
                    "keyAntiquantScaleTensor and valueAntiquantScaleTensor should have the same shape");
                return ge::GRAPH_FAILED;
            }
        }
        kvAntiParamSplitFlag_ = true;
    }
    if (kvAntiParamSplitFlag_) {
        OPS_LOG_D(context_->opName, "kv antiquant is split mode");
        uint32_t keyAntiquantMode = context_->keyAntiquantMode != nullptr ? *context_->keyAntiquantMode : 0;
        uint32_t valueAntiquantMode = context_->valueAntiquantMode != nullptr ? *context_->valueAntiquantMode : 0;
        if (keyAntiquantMode != valueAntiquantMode) {
            if (keyAntiquantMode != 0 || valueAntiquantMode != 1){
                OPS_LOG_E(context_->opName, "keyAntiquantMode and valueAntiquantMode should be the same");
                return ge::GRAPH_FAILED;
            }
        }
        if (keyAntiquantMode == 0 && valueAntiquantMode == 1) {
            antiquantMode_ = PER_CHANNEL_TOKEN_MODE;
            if (CheckAntiQuantParamKeyType(keyAntiquantOffsetTensor, keyAntiquantScaleDesc,
                                           keyAntiquantOffsetDesc) == ge::GRAPH_FAILED) {
                return ge::GRAPH_FAILED;
            }
            if (CheckAntiQuantParamValueType(valueAntiquantOffsetTensor, valueAntiquantScaleDesc,
                                             valueAntiquantOffsetDesc) == ge::GRAPH_FAILED) {
                return ge::GRAPH_FAILED;
            }
        } else {
            antiquantMode_ = keyAntiquantMode;
            OPS_LOG_D(context_->opName, "org antiquantMode value:%u", antiquantMode_);
            if(CheckKVAntiQuantMode() != ge::GRAPH_SUCCESS) {
                return ge::GRAPH_FAILED;
            }

            if (antiquantMode_ == DEQUANT_PER_TENSOR_HEAD_MODE) { // 2:per tensor head
                antiquantMode_ = PER_CHANNEL_MODE;
                antiquantPerHeadFlag_ = 1;
            }
            if (antiquantMode_ == DEQUANT_PER_TOKEN_HEAD_MODE) { // 3:per token head
                antiquantMode_ = PER_TOKEN_MODE;
                antiquantPerHeadFlag_ = 1;
            }
            if (antiquantMode_ == DEQUANT_PER_TOKEN_PA_MODE) { // 4:per token + pageAttention scale/offset
                antiquantMode_ = PER_TOKEN_MODE;
                antiquantParamsInPagedAttentionFlag_ = 1;
            }
            if (antiquantMode_ == DEQUANT_PER_TOKEN_HEAD_PA_MODE) { // 5:per token head + pageAttention scale/offset
                antiquantMode_ = PER_TOKEN_MODE;
                antiquantPerHeadFlag_ = 1;
                antiquantParamsInPagedAttentionFlag_ = 1;
            }
            OPS_ERR_IF(antiquantParamsInPagedAttentionFlag_ && !pageAttentionFlag_,
                OPS_LOG_E(context_->opName,
                    "keyAntiquantMode/valueAntiquantMode 4 and 5 use page attention to manage scale/offset, must be used in page attention scene"),
                return ge::GRAPH_FAILED);
        }
        if (CheckAntiQuantParam(keyAntiquantScaleTensor, keyAntiquantOffsetTensor, keyAntiquantScaleDesc,
                                keyAntiquantOffsetDesc) == ge::GRAPH_FAILED) {
            return ge::GRAPH_FAILED;
        }
    } else {
        OPS_LOG_D(context_->opName, "kv antiquant is not split mode");
        if (context_->antiquantMode != nullptr) {
            antiquantMode_ = *context_->antiquantMode;
        }
        if (CheckAntiQuantParam(antiquantScaleTensor, antiquantOffsetTensor, antiquantScaleDesc, antiquantOffsetDesc) ==
            ge::GRAPH_FAILED) {
            return ge::GRAPH_FAILED;
        }
    }
    antiqSeqSize_ = GetAntiquantSeqLength();
    OPS_LOG_D(context_->opName, "antiquant info, iter num:%u, antiquant mode:%u", msdIterNum_, antiquantMode_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ProcessBlockTable()
{
    if (!pageAttentionFlag_) {
        return ge::GRAPH_SUCCESS;
    }

    // gm到l1，copynd2nz的srcDValue最大支持65535
    if ((inputLayout_ == IfaLayout::BSH_BSND) && (numKvHeads_ * headDim_ > COPYND2NZ_SRC_STRIDE_LIMITATION)) { // 0: BSH
        OPS_LOG_E(context_->opName,
            "When input kvcache layout is BSH, the N * D of kvcache is %u, "
            "exceeds the maximum limit (%u) of the datacopy instruction.",
            numKvHeads_ * headDim_, COPYND2NZ_SRC_STRIDE_LIMITATION);
        return ge::GRAPH_FAILED;
    }

    if (CheckPABlockSize() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    totalBlockNum_ = context_->kCache[0]->GetStorageShape().GetDim(0);
    OPS_ERR_IF(
        maxActualseq_ > blockSize_ * maxBlockNumPerBatch_,
        OPS_LOG_E(context_->opName,
            "Invalid actual seq length for PA, max actual seq length(%u) "
            "is larger than blocksize(%u) * max block num per batch(%u)",
            maxActualseq_, blockSize_, maxBlockNumPerBatch_),
        return ge::GRAPH_FAILED);

    if (antiquantParamsInPagedAttentionFlag_) {
        // 在处理pa相关信息时，才能获取到totalBlockNum_用于scale/offset校验
        if (CheckKVAntiQuantParamsInPagedAttention() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ProcessKVPaddingSize()
{
    auto kvPaddingSize = context_->kvPaddingSize.tensor;
    if (kvPaddingSize == nullptr) {
        OPS_LOG_D(context_->opName, "KVLeftPadding illegal condition: kvPaddingSize.tensor is nullptr: %d",
                  context_->kvPaddingSize.tensor == nullptr);
        return ge::GRAPH_SUCCESS;
    }

    if (kvPaddingSize->GetStorageShape().GetShapeSize() == 0) {
        OPS_LOG_D(context_->opName, "KVLeftPadding illegal condition: kvPaddingSize.tensor shape is empty: %d",
                  kvPaddingSize->GetStorageShape().GetShapeSize() == 0);
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus ret = CheckSupportKVLeftPadding();

    return ret;
}

ge::graphStatus IFATiling::ProcessSharedPrefix()
{
    if (context_->keySharedPrefix.tensor == nullptr && context_->valueSharedPrefix.tensor == nullptr) {
        sysPrefixFlag_ = false;
        return ge::GRAPH_SUCCESS;
    }

    if (SharedPrefixCheckBasic() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto keyShape = context_->keySharedPrefix.tensor->GetStorageShape();
    auto valueShape = context_->valueSharedPrefix.tensor->GetStorageShape();
    if (SharedPrefixCheckShapes(keyShape, valueShape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (inputLayout_ == IfaLayout::BSH_BSND) {
        sMaxPrefix_ = keyShape.GetDim(1); // 1:BSH的S维
    } else {
        sMaxPrefix_ = keyShape.GetDim(2); // 2:BNSD的S维
    }

    if (keyShape.GetShapeSize() == 0) { // 兼容空tensor场景
        sMaxPrefix_ = 0;
    }

    sysPrefixFlag_ = true;

    return ge::GRAPH_SUCCESS;
}

uint32_t IFATiling::GetAntiquantSeqLength()
{
    if (antiquantParamsInPagedAttentionFlag_) {
        return seqSize_;
    }
    const size_t antiquantSIdx = 2;
    return kvAntiParamSplitFlag_ ? context_->valueAntiquantScale.tensor->GetStorageShape().GetDim(antiquantSIdx) :
                                   context_->antiquantScale.tensor->GetStorageShape().GetDim(antiquantSIdx);
}

ge::graphStatus IFATiling::ProcessSharedPrefixLen()
{
    auto tensor = context_->actualSharedPrefixLen.tensor;
    if (tensor == nullptr || tensor->GetStorageShape().GetShapeSize() == 0 || !sysPrefixFlag_) {
        maxActualPrefixLen_ = sMaxPrefix_;
        return ge::GRAPH_SUCCESS;
    }

    maxActualPrefixLen_ = sMaxPrefix_;
    auto actulLenShape = context_->actualSharedPrefixLen.tensor->GetStorageShape();

    OPS_ERR_IF(
        (actulLenShape.GetDimNum() != 1 || actulLenShape.GetDim(0) != 1),
        OPS_LOG_E(context_->opName, "actual shared prefix shape[%lu] must be 1", actulLenShape.GetDimNum()),
        return ge::GRAPH_FAILED);

    actualLenDimsPrefix_ = 1;
    const int64_t *actualLenData = context_->actualSharedPrefixLen.tensor->GetData<int64_t>();
    if (actualLenData != nullptr) {
        OPS_ERR_IF(actualLenData[0] < 0,
                   OPS_LOG_E(context_->opName, "actual prefix len[%ld] should be >= 0.", actualLenData[0]),
                   return ge::GRAPH_FAILED);
        maxActualPrefixLen_ = actualLenData[0];
        OPS_ERR_IF(maxActualPrefixLen_ > sMaxPrefix_,
                   OPS_LOG_E(context_->opName, "actual prefix len[%u] should not be larger than S[%u] of prefix tensor",
                             maxActualPrefixLen_, sMaxPrefix_),
                   return ge::GRAPH_FAILED);
    }

    uint32_t totalS = maxActualPrefixLen_ + maxActualseq_;
    if (pseShiftFlag_) { // 存在pse时才校验
        OPS_ERR_IF((totalS > pseShiftS1_),
                   OPS_LOG_E(context_->opName, "total kv S Size (with shared prefix)[%u] bigger than pseShift size[%u]",
                             totalS, pseShiftS1_),
                   return ge::GRAPH_FAILED);
    }

    if (attenMaskFlag_) { // 存在attenMask时才校验
        OPS_ERR_IF((totalS > attenMaskSize_),
                   OPS_LOG_E(context_->opName,
                             "total kv S Size (with shared prefix)[%u] bigger than attenMask size[%u]", totalS,
                             attenMaskSize_),
                   return ge::GRAPH_FAILED);
    }

    if (antiquantMode_ == PER_TOKEN_MODE) {
        uint32_t perTokenSize = GetAntiquantSeqLength();
        OPS_ERR_IF(
            (totalS > perTokenSize),
            OPS_LOG_E(context_->opName,
                "total kv S Size (with shared prefix)[%u] bigger than antiquant perToken size[%u]", totalS,
                perTokenSize),
            return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ProcessMlaRope()
{
    if (!ropeFlag_) {
        return ge::GRAPH_SUCCESS;
    }
    if (CheckMlaQueryRope() != ge::GRAPH_SUCCESS || CheckMlaAttrs() != ge::GRAPH_SUCCESS ||
        CheckMlaKeyRope() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return CheckMlaMisc();
}

ge::graphStatus IFATiling::Split()
{
    amlaMode_ = GetAmlaMode();
    if (balanceModeFlag_) {
        if (isWorkspace_) {
            CalcInnerSize(seqSize_);
            OPS_LOG_I(context_->opName, "aicNum_(use for usedCoreNum_ and kvSplitPart_):%u\n", aicNum_);
            usedCoreNum_ = aicNum_;
            splitKVFlag_ = true;
            kvSplit_++;
            kvSplitPart_ = aicNum_;
            return ge::GRAPH_SUCCESS;
        } else {
            return SplitBalanced();
        }
    } else {
        return SplitUnbalanced();
    }
}

ge::graphStatus IFATiling::ProcessGqaKvNz()
{
    if (!gqaKvNZFlag_) {
        return ge::GRAPH_SUCCESS;
    }

    if (CheckGqaTensor() != ge::GRAPH_SUCCESS || CheckGqaAttribute() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::SplitBalanced() {
    CalcInnerSize(seqSize_);

    uint32_t s1gBasicSize = FIA_BALANCE_SG_BASIC_SIZE;
    uint32_t s2BasicSize = sInnerSize_;
    // coreNum_ = 24;      // 这里确认下核数，是不是按照cube分核的

    uint32_t bSize = batchSize_;
    uint32_t gSize = nNumOfQInOneGroup_;
    uint32_t n2Size = numKvHeads_;
    s1SplitSize_ = s1gBasicSize / gSize;               // QS的切分
    uint32_t souter = s1SplitSize_;

    // 负载均衡场景G轴不切
    groupSplitSize_ = nNumOfQInOneGroup_;
    gOuter_ = (nNumOfQInOneGroup_ + groupSplitSize_ - 1) / groupSplitSize_;

    std::vector<uint32_t> s1OuterNum(bSize);                           // S1方向，切了多少个基本块
    std::vector<uint32_t> s2OuterNum(bSize);                           // S2方向，切了多少个基本块
    std::vector<uint64_t> coreLoad(coreNum_);
    uint64_t totalS2Length = 0;

    const int64_t *actual_seq_kv = context_->actualSeqLengths.tensor->GetData<int64_t>();
    std::vector<int64_t> actual_seq_q(bSize);
    int64_t maxActualseqkv = actual_seq_kv[0];
    if (inputLayout_ == IfaLayout::TND) {
        // TND格式，actual_seq_q定义为累积长度，这里做转化再分核
        const int64_t *actual_seq_q_tnd = context_->actualSeqLengthsQ.tensor->GetData<int64_t>();
        actual_seq_q[0] = actual_seq_q_tnd[0];
        for (int b = 1; b < static_cast<int>(bSize); b++) {
            actual_seq_q[b] = actual_seq_q_tnd[b] - actual_seq_q_tnd[b - 1];
            maxActualseqkv = std::max(maxActualseqkv, actual_seq_kv[b]);
        }
    } else {
        for (int b = 0; b < static_cast<int>(bSize); b++) {
            actual_seq_q[b] = qSeqSize_; // 需要检查
            maxActualseqkv = std::max(maxActualseqkv, actual_seq_kv[b]);
        }
    }

        OPS_LOG_I(context_->opName, "bSize:%u, gSize:%u, n2Size:%u, souter:%u\n", bSize, gSize, n2Size, souter);

        // 分核主流程
        // 计算线段总长度和平均长度
        uint32_t lastValidBIdx = 0;
        for (uint32_t bIdx=0; bIdx<bSize; bIdx++) {
            uint32_t s1 = actual_seq_q[bIdx];
            if (maxActualseqkv <= 0) {    //kv actseq全为0
                s1OuterNum[bIdx] = 1;     //kv actseq全为0时，s1不切
                s2OuterNum[bIdx] = 1;     //kv actseq全为0时，每个batch s2份数强制为1
            } else {
                s1OuterNum[bIdx] = (s1 + (souter - 1)) / souter;                                // s1总共切多少分，即线段个数
                s2OuterNum[bIdx] = (actual_seq_kv[bIdx] + s2BasicSize - 1) / s2BasicSize;       // 线段长度
            }
            
            uint32_t bTotalS2Length = s1OuterNum[bIdx] * s2OuterNum[bIdx] * n2Size;         // 线段个数*线段长度*N2=当前batch线段总长度

            totalS2Length += bTotalS2Length;                                 // 更新一次总长度
            OPS_LOG_I(context_->opName, "s1OuterNum[%u]:%u, s2OuterNum[%u]:%u\n", bIdx, s1OuterNum[bIdx], bIdx, s2OuterNum[bIdx]);
            if ((s1OuterNum[bIdx] > 0) && (s2OuterNum[bIdx] > 0)) {
                lastValidBIdx = bIdx;
            }
        }
        uint64_t avgS2Length = 1;
        if (totalS2Length > coreNum_) {
            avgS2Length = (totalS2Length + coreNum_ - 1) / coreNum_;   // 平均长度向上取整
        }

    // 启动分核
    uint64_t accumS2Length = 0;       // 当前累积的权重
    uint32_t currCoreIdx = 0;
    uint32_t *coreBEnd = tilingDataMla_.increFlashAttentionCoreParams.get_coreBEnd();
    uint32_t *coreS1OuterEnd = tilingDataMla_.increFlashAttentionCoreParams.get_coreS1OuterEnd();
    uint32_t *coreS2End = tilingDataMla_.increFlashAttentionCoreParams.get_coreS2End();
    uint32_t *balanceFDCoreBArr = tilingDataMla_.tndSplitCoreParams.get_balanceFDCoreBArr();
    uint32_t *balanceFDCoreS1Arr = tilingDataMla_.tndSplitCoreParams.get_balanceFDCoreS1Arr();
    uint32_t *balanceFDCoreKVSplitArr = tilingDataMla_.tndSplitCoreParams.get_balanceFDCoreKVSplitArr();
    uint32_t *balanceFDCoreStartKVSplitNum = tilingDataMla_.tndSplitCoreParams.get_balanceFDCoreStartKVSplitNum();
    balanceFDCoreStartKVSplitNum[0] = 0;
    bool needUpdate = false;

        OPS_LOG_I(context_->opName, "totalS2Length:%lu, avgS2Length:%lu, coreNum_:%u\n", totalS2Length, avgS2Length, coreNum_);

        uint32_t maxKvSplitPart_ = 0;
        uint32_t tndFDCoreArrLen = 0;
        for (uint32_t bIdx=0; bIdx<bSize; bIdx++) {
            uint32_t s1 = actual_seq_q[bIdx];
            uint32_t s2 = actual_seq_kv[bIdx];                              // 线段长度
            OPS_LOG_I(context_->opName, "bIdx:%u, s1:%u, s2:%u\n", bIdx, s1, s2);
            for (uint32_t nIdx=0; nIdx<n2Size; nIdx++) {
                for (uint32_t s1OuterIdx=0; s1OuterIdx<s1OuterNum[bIdx]; s1OuterIdx++) {
                    uint32_t currKvSplitPart = 1;           // [B,N2,S1]确定后，S2被切了几份
                    for (uint32_t s2Idx=0; s2Idx<s2OuterNum[bIdx]; s2Idx++) {
                        uint64_t targetS2Length = (currCoreIdx + 1) * avgS2Length;         // 计算当前的目标权重
                        if (accumS2Length + 1 >= targetS2Length) {
                            accumS2Length += 1;
                            coreLoad[currCoreIdx] = accumS2Length;
                            // 更新当前核的End分核信息
                            coreBEnd[currCoreIdx] = bIdx;
                            coreS1OuterEnd[currCoreIdx] = s1OuterIdx;
                            coreS2End[currCoreIdx] = s2Idx;
                            currCoreIdx += 1;
                            if (s2Idx < s2OuterNum[bIdx] - 1) {    // 只有切到S2的中间位置，才涉及规约，将currKvSplitPart加1
                                currKvSplitPart += 1;
                                balanceFDCoreStartKVSplitNum[currCoreIdx] = currKvSplitPart - 1;
                            } else {
                                balanceFDCoreStartKVSplitNum[currCoreIdx] = 0;
                             }
                            needUpdate = false;
                        } else {
                            accumS2Length += 1;
                            needUpdate = true;
                        }
                    }
                    maxKvSplitPart_ = std::max(maxKvSplitPart_, currKvSplitPart);
                    if (currKvSplitPart > 1) {
                        // S2被切过了，需要规约，记录[B,N,S1]三根轴的idx和切分份数，用于规约
                        balanceFDCoreBArr[tndFDCoreArrLen] = bIdx;
                        balanceFDCoreS1Arr[tndFDCoreArrLen] = s1OuterIdx;
                        balanceFDCoreKVSplitArr[tndFDCoreArrLen] = currKvSplitPart;
                        tndFDCoreArrLen += 1;
                    }
                }
            }
        }
        if (needUpdate) {
            // 更新最后一个核的End分核信息
            coreBEnd[currCoreIdx] = lastValidBIdx;
            coreS1OuterEnd[currCoreIdx] = s1OuterNum[lastValidBIdx] - 1;
            coreS2End[currCoreIdx] = s2OuterNum[lastValidBIdx]  - 1;
            coreLoad[currCoreIdx] = accumS2Length;
            currCoreIdx += 1;
        }

        usedCoreNum_ = currCoreIdx;
        tilingDataMla_.tndSplitCoreParams.set_tndFDCoreArrLen(tndFDCoreArrLen);
        OPS_LOG_I(context_->opName, "usedCoreNum_:%u", usedCoreNum_);
        OPS_LOG_I(context_->opName, "tndFDCoreArrLen:%u", tndFDCoreArrLen);
        OPS_LOG_I(context_->opName, "maxKvSplitPart_:%u", maxKvSplitPart_);
        OPS_LOG_I(context_->opName, "avgS2Length:%lu", avgS2Length);
        OPS_LOG_I(context_->opName, "sInnerSize_:%u", sInnerSize_);

    if (IsFlashDecode(coreNum_, perfMode_)) {
        splitKVFlag_ = true;
        kvSplit_++;
        kvSplitPart_ = maxKvSplitPart_;
    }

    // 这里后续可以加个check
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::SplitUnbalanced() {
    if (amlaMode_ == IfaAmlaMode::AMLA_3BUF) {
        gMax_ = 512;  // 3buf场景下切512
    }
    if (gqaMtpFlag_) {
        gMax_ = antiQuantFlag_ ? 32U : 64U;  // 伪量化场景下，g切32，非伪量化场景切64
    }

    if (ropeFlag_ || gqaMtpFlag_) {
        if (inputLayout_ == IfaLayout::BSH_BSND) {
            s1SplitSize_ = gMax_ / nNumOfQInOneGroup_;
            if (s1SplitSize_ > qSeqSize_){
                s1SplitSize_ = qSeqSize_;
            }
            s1Outer_ = (qSeqSize_ + s1SplitSize_ - 1) / s1SplitSize_;
        } else {
            // mla 模式支持G切分
            groupSplitSize_ = gMax_ / qSeqSize_;
            groupSplitSize_ -= (groupSplitSize_ & 1);
            if (groupSplitSize_ > nNumOfQInOneGroup_){
                groupSplitSize_ = nNumOfQInOneGroup_;
            }
            gOuter_ = (nNumOfQInOneGroup_ + groupSplitSize_ - 1) / groupSplitSize_;
        }
    }

    if (IsFlashDecode(coreNum_, perfMode_)) {
        OPS_LOG_I(context_->opName, "Enable flashdecode.");
        splitKVFlag_ = true;
        kvSplit_++;
        return SplitBNS();
    }

    CalcInnerSize(seqSize_);
    return SplitBN();
}

ge::graphStatus IFATiling::SplitBN()
{
    uint32_t bn;
    if (inputLayout_ == IfaLayout::BSH_BSND) {
        bn = batchSize_ * numKvHeads_ * s1Outer_;
    } else {
        bn = batchSize_ * numKvHeads_ * gOuter_;
    }

    for (uint32_t i = 0; i < MAX_CORE_NUM; i++) {
        startIdxEachCore_[i] = bn;
    }

    if (isSysPrefixTiling_) {
        return SplitBN_V0();
    }

    if (actualLenDims_ == 1 || bn <= coreNum_ || (actualLenDims_ == 0 && kvListSeqLens_.size() == 1) ||
        DealSameSeqEachBatch()) {
        return SplitBN_V0();
    }

    std::vector<int64_t> validArray;
    if (actualLenDims_ > 0) {
        const int64_t *actualLenData = context_->actualSeqLengths.tensor->GetData<int64_t>();
        validArray = InitSparseValidArray(actualLenData);
    } else {
        validArray = InitSparseValidArray(&kvListSeqLens_[0]);
    }

    SetSparseStartIdx(validArray, bn, coreNum_, startIdxEachCore_, CeilDivision(bn, coreNum_));

    usedCoreNum_ = coreNum_;
    return ge::GRAPH_SUCCESS;
}

std::vector<int64_t> IFATiling::InitSparseValidArray(const int64_t *actualLens)
{
    uint32_t outer;
    if (inputLayout_ == IfaLayout::BSH_BSND) {
        outer = s1Outer_;
    } else {
        outer = gOuter_;
    }
    std::vector<int64_t> res((batchSize_ * numKvHeads_ * outer));
    for (uint32_t b = 0; b < batchSize_; b++) {
        for (uint32_t n = 0; n < numKvHeads_ * outer; n++) {
            int64_t estimatedLoad = seqSize_;
            if (actualLens != nullptr) {
                estimatedLoad = actualLens[b];
                if (antiQuantFlag_ && estimatedLoad < MSD_VEC_LOAD) {
                    estimatedLoad = MSD_VEC_LOAD;
                } else if (actualLens[b] == 0) {
                    // 空tensor输出也计入负载，否则当最后一个batch为空tensor时，分核算法会将该batch优化掉
                    estimatedLoad = 1;
                }
            }
            res[b * numKvHeads_ * outer + n] = estimatedLoad;
        }
    }
    return res;
}
// code copy from flash_attention_score_tiling
bool IFATiling::BalanceLoad(const std::vector<int64_t> &sparseValidArray, int64_t totalSize, int64_t validAivNum,
                            std::vector<int64_t> &localValue, std::vector<int64_t> &sparseStartIdx)
{
    // to avoid buffer overflow, or maybe sometimes we want to only verify single
    // core
    int64_t maxVal = *std::max_element(localValue.begin(), localValue.end());
    int64_t tmpMaxVal = maxVal;

    // 从前往后遍历
    for (int64_t idx = 1; idx < validAivNum; ++idx) {
        int64_t start = sparseStartIdx[idx];
        if (start < totalSize && start > 0 && ((localValue[idx - 1] + sparseValidArray[start]) < maxVal)) {
            localValue[idx - 1] += sparseValidArray[start];
            localValue[idx] -= sparseValidArray[start];
            sparseStartIdx[idx] += 1;
        } else if (start == totalSize) {
            break;
        }
    }
    tmpMaxVal = *std::max_element(localValue.begin(), localValue.end());

    // 从后往前遍历
    for (int64_t idx = validAivNum - 1; idx > 0; --idx) {
        int64_t start = sparseStartIdx[idx];
        if (start == totalSize) {
            if (sparseStartIdx[idx - 1] == totalSize) {
                continue;
            }
            localValue[idx - 1] -= sparseValidArray[start - 1];
            localValue[idx] = sparseValidArray[start - 1];
            sparseStartIdx[idx] -= 1;
        } else if (start > 0) {
            if ((localValue[idx] + sparseValidArray[start - 1]) >= tmpMaxVal) {
                continue;
            }
            localValue[idx - 1] -= sparseValidArray[start - 1];
            localValue[idx] += sparseValidArray[start - 1];
            sparseStartIdx[idx] -= 1;
        } else {
            break;
        }
    }
    tmpMaxVal = *std::max_element(localValue.begin(), localValue.end());

    return (tmpMaxVal >= maxVal) ? false : true;
}

void IFATiling::InitLoadValue(const std::vector<int64_t> &sparseValidArray, int64_t totalSize, int64_t validAivNum,
                              const std::vector<int64_t> &sparseStartIdx, std::vector<int64_t> &localValue)
{
    for (int64_t idx = 0; idx < validAivNum; ++idx) {
        int64_t start = sparseStartIdx[idx];
        int64_t end = ((idx + 1) < validAivNum) ? sparseStartIdx[idx + 1] : totalSize;
        if (start < totalSize) {
            localValue[idx] = std::accumulate(sparseValidArray.begin() + start, sparseValidArray.begin() + end, 0);
        } else {
            break;
        }
    }
}

void IFATiling::SetSparseStartIdx(const std::vector<int64_t> &sparseValidArray, int64_t totalSize, int64_t validAivNum,
                                  uint32_t *sparseStartIdx, int64_t splitFactorSize)
{
    // initLoad: 使用均分策略, 保证后续不会比均分差
    std::vector<int64_t> localSparseStartIdx(MAX_CORE_NUM, totalSize);
    for (int64_t idx = 0; idx < MAX_CORE_NUM; ++idx) {
        localSparseStartIdx[idx] = std::min((idx * splitFactorSize), totalSize);
    }
    std::vector<int64_t> localValue(validAivNum, 0);
    InitLoadValue(sparseValidArray, totalSize, validAivNum, localSparseStartIdx, localValue);

    // 负载均衡粗调
    std::vector<int64_t> tmpLocalValue(validAivNum, 0);
    std::vector<int64_t> tmpsparseStartIdx(MAX_CORE_NUM, totalSize);
    int64_t sparseArraySum = std::accumulate(sparseValidArray.begin(), sparseValidArray.end(), 0);
    int64_t avgVal = CeilDivision(sparseArraySum, validAivNum);

    tmpsparseStartIdx[0] = 0;
    for (int64_t idx = 1; idx < MAX_CORE_NUM; ++idx) {
        int64_t start = tmpsparseStartIdx[idx - 1];
        int64_t singleLoadValue = 0;
        tmpsparseStartIdx[idx] = start;
        while (singleLoadValue < avgVal && tmpsparseStartIdx[idx] < totalSize) {
            singleLoadValue += sparseValidArray[tmpsparseStartIdx[idx]];
            tmpsparseStartIdx[idx] += 1;
        }

        if ((start + 1) < tmpsparseStartIdx[idx]) {
            int64_t redoSingleLoadValue = singleLoadValue - sparseValidArray[tmpsparseStartIdx[idx] - 1];
            if ((singleLoadValue - avgVal) > (avgVal - redoSingleLoadValue)) {
                tmpsparseStartIdx[idx] = tmpsparseStartIdx[idx] - 1;
                singleLoadValue = redoSingleLoadValue;
            }
            sparseArraySum -= singleLoadValue;
            avgVal = CeilDivision(sparseArraySum, (validAivNum - idx));
        }
    }

    InitLoadValue(sparseValidArray, totalSize, validAivNum, tmpsparseStartIdx, tmpLocalValue);

    // 负载均衡精调
    while (BalanceLoad(sparseValidArray, totalSize, validAivNum, tmpLocalValue, tmpsparseStartIdx)) {
        // 根据负载均衡是否能得到更好预测结果决定是否结束循环
    }

    // exchange initLoad and 负载均衡
    if ((*std::max_element(localValue.begin(), localValue.end())) >
        (*std::max_element(tmpLocalValue.begin(), tmpLocalValue.end()))) {
        localSparseStartIdx.swap(tmpsparseStartIdx);
        localValue.swap(tmpLocalValue);
    }
    for (int64_t idx = 0; idx < MAX_CORE_NUM; ++idx) {
        sparseStartIdx[idx] = localSparseStartIdx[idx];
    }
}

ge::graphStatus IFATiling::SplitBN_V0()
{
    uint32_t bn;
    if (inputLayout_ == IfaLayout::BSH_BSND) {
        bn = batchSize_ * numKvHeads_ * s1Outer_;
    } else {
        bn = batchSize_ * numKvHeads_ * gOuter_;
    }
    // MLA场景，在单核的最大负载不变的情况下，尽可能少的启动核
    if (perfMode_ == IfaPerfMode::CUBE_VIEW_MM_MLA) {
        coreNum_ = static_cast<uint32_t>(CeilDivision(static_cast<int64_t>(bn),
            CeilDivision(static_cast<int64_t>(bn), static_cast<int64_t>(aicNum_))));
    }
    formerCoreNum_ = bn % coreNum_;
    if (formerCoreNum_ == 0) {
        blockSplitBn2Range_ = bn / coreNum_;
        tailSplitedBatchRange_ = blockSplitBn2Range_;
    } else {
        blockSplitBn2Range_ = bn / coreNum_ + 1;
        tailSplitedBatchRange_ = blockSplitBn2Range_ - 1;
    }

    usedCoreNum_ = bn > coreNum_ ? coreNum_ : bn;

    for (uint32_t i = 0; i < formerCoreNum_; i++) {
        startIdxEachCore_[i] = blockSplitBn2Range_ * i;
    }

    uint32_t formerBase = formerCoreNum_ * blockSplitBn2Range_;
    for (uint32_t i = formerCoreNum_; i < usedCoreNum_; i++) {
        startIdxEachCore_[i] = formerBase + tailSplitedBatchRange_ * (i - formerCoreNum_);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::SplitBNS()
{
    formerCoreNum_ = 0;
    blockSplitBn2Range_ = 1;
    tailSplitedBatchRange_ = 1;

    uint32_t bn = batchSize_ * numKvHeads_;
    kvSplitPart_ = coreNum_ / bn;
    while (((maxActualseq_ / kvSplitPart_) < 512) && (kvSplitPart_ > 1)) { // 512, 经验值
        kvSplitPart_--;
    }

    usedCoreNum_ = bn * kvSplitPart_;
    uint32_t computeSeqSize = (seqSize_ + (kvSplitPart_ - 1)) / kvSplitPart_;
    if (pageAttentionFlag_) {
        computeSeqSize = Align(computeSeqSize, blockSize_);
    }
    if (inputKvType_ == ge::DT_INT4) {
        computeSeqSize = Align(computeSeqSize, 2U);
    }
    CalcInnerSize(computeSeqSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CalcInnerSize(uint32_t seqSize)
{
    /**
     * sInnerSize：s2的切分大小，直接决定了MM的singleN/K和vector的切块大小，但当前切分也并非适用所有case。
     * 1、非GQA场景：按照vector的最大基本块8*1024进行切分，sInnerSize=8192
     * 2、GQA场景：(1) 非伪量化：vector计算比较少，cube MTE2bound，
     *                          因此，cube发射大块，减少通信次数。sInnerSize=8192
     *            (2) 伪量化：vector比较重，尽量较少vector的循环次数,
     *                          因此，cube发小块，期望vector尽量被cube的mte2掩盖。sInnerSize=1024
     */
    sInnerSize_ = MAX_SPLIT_SIZE; // 8192
    if (antiQuantFlag_ && nNumOfQInOneGroup_ > 1) {
        if (perfMode_ == IfaPerfMode::CUBE_VIEW_MM || perfMode_ == IfaPerfMode::CUBE_VIEW_MM_FULL_LOAD || perfMode_ == IfaPerfMode::CUBE_VIEW_MM_DD) {
            sInnerSize_ = 2048U;
        } else {            
            sInnerSize_ = 1024U;
        }
    } else if (!antiQuantFlag_) {
        /** 当前版本限制workspace大小不超过32MB，否则会影响网络中前后算子性能，
         *  GQA场景下 nNumOfQInOneGroup_和sInnerSize_切分大小直接影响workspace大小,
         *  具体计算参考CalcWorkSpace函数，这里根据nNumOfQInOneGroup_将sInnerSize_
         *  分为8192，4096，2048三档，nNumOfQInOneGroup_增大时减小sInnerSize_，
         *  保证最终workspace大小不超过32MB。
         */
        uint32_t sInnerSize[3U] = {8192U, 4096U, 2048U};
        uint32_t idx = std::min(nNumOfQInOneGroup_ / 5U, 2U);
        sInnerSize_ = sInnerSize[idx];
    }
    // for ifa_cube_310P
    if ((socVersion_ == IfaSocVersion::SOC_ASCEND_310P) && (nNumOfQInOneGroup_ > 1)) {
        auto bmm1BufferSize = antiQuantFlag_ ? 40U * 1024U : 64U * 1024U;
        sInnerSize_ = std::min(bmm1BufferSize / nNumOfQInOneGroup_ / static_cast<uint32_t>(sizeof(float)), MAX_SPLIT_SIZE);
        sInnerSize_ = (sInnerSize_ / 128U) *  128U;
    }

    if (ropeFlag_) {
        sInnerSize_ = 512;
        // FlashDecode时，如果S2的计算量>=256(确保切分后不小于128)但又不足以分2次计算时，则修改sInnerSize_，均分为2份进行计算，确保Nbuffer=2
        if (splitKVFlag_ && inputLayout_ != IfaLayout::TND) {
            if (seqSize == 256) {
                sInnerSize_ = 128;
            } else if (seqSize > 256 && seqSize <= sInnerSize_) {
                sInnerSize_ = (sInnerSize_ + 1) / 2;
            }
        }
        if (antiQuantFlag_) {
            sInnerSize_ = 1024; // 1024: 伪量化场景下，sInnerSize_设置为1024
        }
    }

    // PA特性泛化场景，blockSize_可能为112等值，无法被sInnerSize_整除，当step*base跨block时，搬运处理复杂，通过向下对齐避免
    if (pageAttentionFlag_ && blockSize_ != 0) {
        if (sInnerSize_ % blockSize_ != 0) {
            sInnerSize_ = (sInnerSize_ / blockSize_) * blockSize_;
        }
    }

    sInnerLoopTimes_ = (seqSize + sInnerSize_ - 1) / sInnerSize_;
    sInnerSizeTail_ = seqSize - (sInnerLoopTimes_ - 1) * sInnerSize_;
    // tiling下沉 && flash decoder场景时，sInnerSize_基块大小不按照真实值修改
    // 否则会导致 tiling下沉 && flash decoder 场景时开辟workspace空间大小小于真实运行时所需的workspace大小
    if (sInnerSize_ > seqSize && (!(isWorkspace_ && splitKVFlag_))) {
        sInnerSize_ = seqSize;
    }
    if (inputKvType_ == ge::DT_INT4) {
        sInnerSize_ = Align(sInnerSize_, 2U);
        sInnerSizeTail_ = seqSize - (sInnerLoopTimes_ - 1) * sInnerSize_;
        sInnerSizeAlign_ = Align(sInnerSize_, 64U); // 元素个数按照基本块大小对齐
    } else {
        sInnerSizeAlign_ = Align(sInnerSize_, BYTE_BLOCK); // 元素个数按照基本块大小对齐
    }

    CheckUbSpace();
    return ge::GRAPH_SUCCESS;
}

void IFATiling::SetDealBN2Num()
{
    uint32_t elemNum = Align(maxActualseq_, 32U) * ((nNumOfQInOneGroup_ + 1) / 2);
    dealBN2Num_ = (8192 + elemNum - 1) / elemNum;
    if (dealBN2Num_ < DEAL_BN2_NUM) {
        dealBN2Num_ = DEAL_BN2_NUM;
    }
}

bool IFATiling::CalcUbBmm()
{
    uint32_t cubeMSize = nNumOfQInOneGroup_ * qSeqSize_;
    if (perfMode_ == IfaPerfMode::CUBE_VIEW_MM_MLA) {
        uint32_t maxMSize = (inputLayout_ == IfaLayout::TND) ? FIA_BALANCE_SG_BASIC_SIZE : gMax_;
        if (cubeMSize > maxMSize) {
            cubeMSize = maxMSize;
        }
        if (amlaMode_ != IfaAmlaMode::DISABLE_AMLA) {
            cubeMSize = Align(cubeMSize, 16U);
        }
    }
    if (ropeFlag_) {
        mmResUbSize_ = sInnerSizeAlign_ * cubeMSize;
        bmm2ResUbSize_ = headDimAlign_ * cubeMSize;
    } else {
        mmResUbSize_ = msdIterNum_ * sInnerSizeAlign_ * cubeMSize;
        bmm2ResUbSize_ = msdIterNum_ * headDimAlign_ * cubeMSize;
    }

    if (quantFlag_ && ropeFlag_) {
        mmResUbSize_ = mmResUbSize_ * 2; // nope and rope
    }

    qPreSizeMla_ = msdIterNum_ * nNumOfQInOneGroup_ * (headDimAlign_ + 64U) * qSeqSize_;
    if (perfMode_ == IfaPerfMode::CUBE_VIEW_MM_FULL_LOAD) {
        SetDealBN2Num();
        mmResUbSize_ *= dealBN2Num_;
        bmm2ResUbSize_ *= dealBN2Num_;
    }

    if (isSysPrefixTiling_) {
        mmResUbSize_ *= batchSizeQ_;
        bmm2ResUbSize_ *= batchSizeQ_;
    }
    return true;
}

bool IFATiling::CalcUbSoftMax()
{
    auto tmpShape = Shape({nNumOfQInOneGroup_, Align(sInnerSize_, BYTE_BLOCK / blockTypeSize_)});
    softmaxFlashTmpSize_ = GetSoftMaxFlashV2MinTmpSize(tmpShape, blockTypeSize_, blockTypeSize_, true, false);
    return true;
}

bool IFATiling::CalcUbAttenMask()
{
    if (!attenMaskFlag_) {
        selectWithByteMaskTmpMinSize_ = 0;
        return true;
    }
    // bool/int8/uint8类型的mask，每个占1字节
    attenMaskTypeSize_ = 1; // 1:sizeof(bool)
    if (ropeFlag_) {
        auto selectWithByteMaskTmpShape =
            Shape({nNumOfQInOneGroup_, Align(sInnerSize_, BYTE_BLOCK / attenMaskTypeSize_)});
        selectWithByteMaskTmpMinSize_ = GetSelectWithBytesMaskMinTmpSize(
            selectWithByteMaskTmpShape, Shape({1, 1}), FP32_BYTES, selectWithByteMaskTmpShape, FP32_BYTES, false);
    } else {
        auto selectWithByteMaskTmpShape =
            Shape({msdIterNum_ * nNumOfQInOneGroup_, Align(sInnerSize_, BYTE_BLOCK / attenMaskTypeSize_)});
        selectWithByteMaskTmpMinSize_ = GetSelectWithBytesMaskMinTmpSize(
            selectWithByteMaskTmpShape, Shape({1, 1}), FP32_BYTES, selectWithByteMaskTmpShape, FP32_BYTES, false);
    }

    return true;
}

ge::graphStatus IFATiling::CalcWorkSpace()
{
    uint32_t mmResElemSize = 4;         // 4:fp32
    uint32_t vec1ResElemSize = 2;       // 2:fp16/bf16
    uint32_t bmm2ResElemSize = 4;       // 4:fp32
    uint32_t vec2ResElemSize = 4;       // 4:fp32
    uint32_t qPreProcResElemSize = 0;   // 普通场景不涉及Q预处理
    uint32_t mmPACallBackDataSize = 64; // 64: matmul回调信息需要7个uint32值，dcci cacheline需要64B对齐
    uint32_t nUpdateElemSize = 4;   // 4:int32
    uint32_t softmaxSumElemSize = 4;   // 4:int32
    float kvDtypeRatio = 1.0;
    if (antiQuantFlag_) {
        if (ropeFlag_) {
            mmResElemSize = 2;       // 2: S已经被转换成FP16存在workspace上
            bmm2ResElemSize = 2;     // 2: O已经被转换成FP16在workspace上
            vec2ResElemSize = 2;
        } else {
            mmResElemSize = 4;       // 4:int32
            bmm2ResElemSize = 4;     // 4:int32
            vec2ResElemSize = 4;     // 4:float
        }
        vec1ResElemSize = 1;     // 1:int8
        qPreProcResElemSize = 1; // int8
        kvDtypeRatio = inputKvType_ == ge::DT_INT4 ? 0.5 : 1.0; // 0.5:int4 1.0:elseType
    }

    workspaceSize_ = libapiSize_;
    uint32_t preLoadNum = 1;
    uint32_t actCoreNum = coreNum_;
    if (perfMode_ == IfaPerfMode::CUBE_VIEW_MM || perfMode_ == IfaPerfMode::CUBE_VIEW_MM_FULL_LOAD) {
        preLoadNum = PRE_LOAD_NUM;
    } else if (perfMode_ == IfaPerfMode::CUBE_VIEW_MM_DD) {
        preLoadNum = BUF_NUM;
    } else if (perfMode_ == IfaPerfMode::CUBE_VIEW_MM_MLA) {
        preLoadNum = PRE_LOAD_NUM_MLA;
        if (isWorkspace_) {
            actCoreNum = aicNum_;
        }
    }

    if (perfMode_ != IfaPerfMode::BMM_ALL_BY_VEC) {
        workspaceSize_ += preLoadNum * (mmResUbSize_ * actCoreNum * mmResElemSize);
        if (ropeFlag_) {
            workspaceSize_ += preLoadNum * (size_t)((float)(mmResUbSize_ * msdIterNum_ * actCoreNum * vec1ResElemSize) * kvDtypeRatio);
		} else {
            workspaceSize_ += preLoadNum * (size_t)((float)(mmResUbSize_ * actCoreNum * vec1ResElemSize) * kvDtypeRatio);
        }
        workspaceSize_ += preLoadNum * bmm2ResUbSize_ * actCoreNum * bmm2ResElemSize;
        workspaceSize_ += preLoadNum * bmm2ResUbSize_ * actCoreNum * vec2ResElemSize;
        if (ropeFlag_) {
            workspaceSize_ += preLoadNum * (size_t)((float)(qPreSizeMla_ * actCoreNum * qPreProcResElemSize) * kvDtypeRatio);
        } else {
            workspaceSize_ += preLoadNum * (size_t)((float)(bmm2ResUbSize_ * actCoreNum * qPreProcResElemSize) * kvDtypeRatio);
        }
        workspaceSize_ += preLoadNum * gMax_ * actCoreNum * nUpdateElemSize; // aMla nUpdate, Gmax=128
        workspaceSize_ += preLoadNum * gMax_ * actCoreNum * softmaxSumElemSize; // aMla softmaxSum, Gmax=128
        if (perfMode_ == IfaPerfMode::CUBE_VIEW_MM_FULL_LOAD) {
            uint32_t tmpWsNum = 1; // 1块workspace: aMaxBmm1Gm
            if (antiquantMode_ == PER_TOKEN_MODE) {
                tmpWsNum = 4; // 4块workspace: aMaxBmm1Gm/qRowSumGm/softmaxResAmaxGm/softmaxResRowSumGm
            }
            workspaceSize_ += preLoadNum * (size_t)((float)(actCoreNum * dealBN2Num_ * nNumOfQInOneGroup_ * 32)) * tmpWsNum;
            workspaceSize_ += preLoadNum * (size_t)((float)(actCoreNum * dealBN2Num_ * nNumOfQInOneGroup_ * 32)); // SoftmaxSumGm
        }
    }

    CalcFDWorkSpace(actCoreNum);

    if (pageAttentionFlag_) {
        workspaceSize_ += actCoreNum * mmPACallBackDataSize * 2; // bmm1 bmm2 2份
    }

    if (isSysPrefixTiling_) {
        if (antiQuantFlag_) {
            size_t blockSize = nNumOfQInOneGroup_ * BYTE_BLOCK * batchSizeQ_;
            workspaceSize_ += actCoreNum * blockSize * 4; // 4, rowMax1 rowMax2 rowSum1 rowSum2
        }

        size_t blockSize = nNumOfQInOneGroup_ * BYTE_BLOCK * batchSizeQ_;
        workspaceSize_ += actCoreNum * blockSize * 3; // 3, sum log exp

        if (!antiQuantFlag_) {
            workspaceSize_ += batchSizeQ_ * nNumOfQInOneGroup_ * headDimAlign_ * 2 * actCoreNum; // 2:fp16/bf16
        }
    }

    if (context_->workSpaces) {
        context_->workSpaces[0] = workspaceSize_;
    }
    return ge::GRAPH_SUCCESS;
}

void IFATiling::CalcFDWorkSpace(const uint32_t actCoreNum) {
    if (perfMode_ == IfaPerfMode::CUBE_VIEW_MM_MLA) {
        MLACalcFDWorkSpace(actCoreNum);
    } else {
        NormalCalcFDWorkSpace(actCoreNum);
    }
}

void IFATiling::NormalCalcFDWorkSpace(const uint32_t actCoreNum) {
    if (splitKVFlag_) {
        uint32_t accumOutSize = 0;
        uint32_t logSumExpSize = 0;
        uint32_t FDParamNums = balanceModeFlag_ ? CalcBalanceFDParamNums(actCoreNum) : CalcUnbalanceFDParamNums();
        accumOutSize = FDParamNums * headDimAlign_;
        logSumExpSize = 2 * FDParamNums * (BYTE_BLOCK / blockTypeSize_);  // log和sum的存储空间一致，共需要2份内存
        workspaceSize_ += (accumOutSize + logSumExpSize) * blockTypeSize_;
        if (socVersion_ == IfaSocVersion::SOC_ASCEND_310P) {
            workspaceSize_ += static_cast<size_t>(actCoreNum) * 32; // 每个核SyncAll软同步需要32Byte记录状态
        }
    }
}

void IFATiling::MLACalcFDWorkSpace(const uint32_t actCoreNum) {
    uint32_t accumOutSize = 0;
    uint32_t logSumExpSize = 0;
    
    // BALANCE
    uint32_t FDParamNumsBalance = CalcBalanceFDParamNums(actCoreNum);
    uint32_t accumOutSizeBalance = FDParamNumsBalance * headDimAlign_;
    uint32_t logSumExpSizeBalance = 2 * FDParamNumsBalance * (BYTE_BLOCK / blockTypeSize_);

    // UNBALANCE
    uint32_t FDParamNumsUnbalance = CalcUnbalanceFDParamNums();
    uint32_t accumOutSizeUnbalance = FDParamNumsUnbalance * headDimAlign_;
    uint32_t logSumExpSizeUnbalance = 2 * FDParamNumsUnbalance * (BYTE_BLOCK / blockTypeSize_);

    if (isWorkspace_) {  // tiling下沉场景，无法通过actual_seq_kv判断走哪种分核，针对不同layout采取不同workspace分配策略
        if (inputLayout_ == IfaLayout::TND) {
            accumOutSize = accumOutSizeBalance;
            logSumExpSize = logSumExpSizeBalance;
        } else if (inputLayout_ == IfaLayout::BSH_BSND) {
            accumOutSize = std::max(accumOutSizeBalance, accumOutSizeUnbalance);
            logSumExpSize = std::max(logSumExpSizeBalance, logSumExpSizeUnbalance);
        } else {
            accumOutSize = accumOutSizeUnbalance;
            logSumExpSize = logSumExpSizeUnbalance;
        }
        workspaceSize_ += (accumOutSize + logSumExpSize) * blockTypeSize_;
    } else {
        NormalCalcFDWorkSpace(actCoreNum);
    }
}

uint32_t IFATiling::CalcBalanceFDParamNums(const uint32_t actCoreNum) {
    return actCoreNum * 2 * numKvHeads_ * FIA_BALANCE_SG_BASIC_SIZE;  // 每个核可能有头规约和尾规约，一共两份规约信息
}

uint32_t IFATiling::CalcUnbalanceFDParamNums() {
    return batchSizeQ_ * numHeads_ * kvSplitPart_;
}

ge::graphStatus IFATiling::FillTiling()
{
    if (ropeFlag_) {
        return FillTilingMla();
    }
    FillTilingBaseParams();
    FillTilingSplitKV();
    FillTilingCoreParams();
    FillTilingSingleCoreParams();
    FillTilingSingleCoreTensorSize();
    FillTilingSoftmax();
    FillTilingOutputParams();
    return FillTilingBmm() ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

void IFATiling::FillTilingBaseParams()
{
    tilingData_->baseParams.set_batchSize(batchSize_);
    tilingData_->baseParams.set_seqSize(sMax_);
    tilingData_->baseParams.set_qSeqSize(qSeqSize_);
    tilingData_->baseParams.set_headSize(headDim_);
    tilingData_->baseParams.set_blockSize(blockSize_);
    tilingData_->baseParams.set_maxBlockNumPerBatch(maxBlockNumPerBatch_);
    tilingData_->baseParams.set_scaleValue(scaleValue_);
    tilingData_->baseParams.set_kvHeadNum(numKvHeads_);
    tilingData_->baseParams.set_qHeadNum(numHeads_);
    tilingData_->baseParams.set_nNumOfQInOneGroup(numHeads_ / numKvHeads_);
    tilingData_->baseParams.set_batchContinuousFlag(batchContinuousFlag_);
    tilingData_->baseParams.set_pseShiftFlag((pseShiftFlag_) ? 1 : 0);
    tilingData_->baseParams.set_pseShiftB(pseShiftBatch_);
    tilingData_->baseParams.set_pseShiftS(pseShiftS1_);
    tilingData_->baseParams.set_selectWithByteMaskTmpMinSize(selectWithByteMaskTmpMinSize_); // mask

    tilingData_->baseParams.set_actualLenQDims(actualLenQDims_);
    tilingData_->baseParams.set_actualLenDims(isSysPrefixTiling_ ? actualLenDimsPrefix_ : actualLenDims_);
    tilingData_->baseParams.set_msdIterNum(msdIterNum_);
    tilingData_->baseParams.set_kvPaddingFlag(kvPaddingSizeFlag_ ? 1 : 0);
    tilingData_->baseParams.set_antiquantPerTensorFlag(antiquantPerTensorFlag_);
    tilingData_->baseParams.set_antiquantPerHeadFlag(antiquantPerHeadFlag_);
    tilingData_->baseParams.set_antiquantParamsInPagedAttentionFlag(antiquantParamsInPagedAttentionFlag_);
    tilingData_->baseParams.set_attenMaskFlag(attenMaskFlag_ ? 1 : 0);
    tilingData_->baseParams.set_attenMaskSize(attenMaskSize_);
    tilingData_->baseParams.set_l2CacheOffFlag(l2CacheOffFlag_);
    tilingData_->baseParams.set_softmaxLseFlag(softmaxLseFlag_); // whether return lse
    tilingData_->baseParams.set_totalBlockNum(totalBlockNum_);
    tilingData_->baseParams.set_antiqSeqSize(antiqSeqSize_);
    tilingData_->baseParams.set_sparseMode(sparseMode_);
}

// for flash decode
void IFATiling::FillTilingSplitKV()
{
    tilingData_->splitKVParams.set_s2(kvSplitPart_);
    uint32_t sInnerLoopSize_ = (maxActualseq_ + (kvSplitPart_ - 1)) / kvSplitPart_;
    if (pageAttentionFlag_) {
        sInnerLoopSize_ = Align(sInnerLoopSize_, blockSize_);
        OPS_LOG_D(context_->opName, "PA FlashDecode is enabled, sInnerLoopSize is %u, blockSize is %u",
                  sInnerLoopSize_, blockSize_);
    }
    if (inputKvType_ == ge::DT_INT4) {
        sInnerLoopSize_ = Align(sInnerLoopSize_, 2U);
    }
    tilingData_->splitKVParams.set_sInnerLoopSize(sInnerLoopSize_);
    if (inputLayout_ == IfaLayout::TND) {
        tilingData_->splitKVParams.set_accumOutSize(tSeqSize_ * numHeads_ * kvSplitPart_ * headDimAlign_);
        tilingData_->splitKVParams.set_logSumExpSize(2 * batchSizeQ_ * numHeads_ * kvSplitPart_ * qSeqSize_ *   // 2份
                                                    (BYTE_BLOCK / blockTypeSize_)); // 2: sum + max
    } else {
        tilingData_->splitKVParams.set_accumOutSize(batchSizeQ_ * numHeads_ * kvSplitPart_ * headDimAlign_);
        tilingData_->splitKVParams.set_logSumExpSize(2 * batchSizeQ_ * numHeads_ * kvSplitPart_ *
                                                    (BYTE_BLOCK / blockTypeSize_)); // 2: sum + max
    }
    if (!splitKVFlag_) {
        tilingData_->splitKVParams.set_s2(0);
    }
}

void IFATiling::FillTilingCoreParams()
{
    uint32_t *coreStartIdx = tilingData_->increFlashAttentionCoreParams.get_coreSidxEnd();
    memcpy_s(coreStartIdx, MAX_CORE_NUM * sizeof(uint32_t), startIdxEachCore_, MAX_CORE_NUM * sizeof(uint32_t));
}

void IFATiling::FillTilingSingleCoreParams()
{
    tilingData_->increFlashAttentionSingleCoreParams.set_sInnerLoopTimes(sInnerLoopTimes_);
    tilingData_->increFlashAttentionSingleCoreParams.set_singleProcessSInnerSize(sInnerSize_);
    tilingData_->increFlashAttentionSingleCoreParams.set_singleProcessSInnerSizeTail(sInnerSizeTail_);
    tilingData_->increFlashAttentionSingleCoreParams.set_usedCoreNum(usedCoreNum_);
    tilingData_->increFlashAttentionSingleCoreParams.set_formerCoreNum(formerCoreNum_);
    tilingData_->increFlashAttentionSingleCoreParams.set_blockSplitBn2Range(blockSplitBn2Range_);
    tilingData_->increFlashAttentionSingleCoreParams.set_tailSplitedBatchRange(tailSplitedBatchRange_);
    tilingData_->increFlashAttentionSingleCoreParams.set_groupSplitSize(groupSplitSize_);
    tilingData_->increFlashAttentionSingleCoreParams.set_s1SplitSize(s1SplitSize_);
}

void IFATiling::FillTilingSingleCoreTensorSize()
{
    tilingData_->increFlashAttentionSingleCoreTensorSize.set_mmResUbSize(mmResUbSize_);
    tilingData_->increFlashAttentionSingleCoreTensorSize.set_bmm2ResUbSize(bmm2ResUbSize_);
}

void IFATiling::FillTilingSoftmax()
{
    auto softmaxShape = Shape({1, Align(sInnerSize_, BYTE_BLOCK / blockTypeSize_)});
    SoftMaxFlashV2TilingFunc(softmaxShape, blockTypeSize_, blockTypeSize_, softmaxFlashTmpSize_,
                             tilingData_->softmaxFlashTilingData, true, false);
}

// for zero output
void IFATiling::FillTilingOutputParams()
{
    tilingData_->outputParams.set_isOutQuantTypeBf16(isOutQuantTypeBf16_);
    tilingData_->outputParams.set_isPerChnOut(isOutQuantPerChnOut_);
}

void IFATiling::AdjustPABmm1Tiling(uint32_t &bmm1BaseN)
{
    if (bmm1BaseN < blockSize_) {
        while (blockSize_ % bmm1BaseN != 0) {
            bmm1BaseN /=
                2; // 2:不断减半，确保1个base块不会跨block拷贝。已校验过blockSize 16/32对齐，因此bmm1BaseN最小值为16/32
        }
    } else if (bmm1BaseN > blockSize_) {
        // nd2nz拷贝时ndnum>1场景性能较差，通过设置baseN <= blocksize避免
        uint32_t tmpBaseN = increGcd(bmm1BaseN, blockSize_);
        bmm1BaseN = tmpBaseN;
    }
    OPS_LOG_D(context_->opName, "PA is enabled, blockSize is %u, bmm1 baseN is adjusted to %u", blockSize_, bmm1BaseN);
}

void IFATiling::AdjustPABmm2Tiling() const
{
    uint32_t targetBaseK = 128;
    if (targetBaseK < blockSize_) {
        while ((blockSize_ % targetBaseK != 0) ||
               (targetBaseK * tilingData_->bmm2TilingData.get_baseN() * sizeof(float) > L0B_SIZE)) {
            targetBaseK /=
                2; // 2:不断减半，确保1个base块不会跨block拷贝，已校验过blockSize_16/32对齐，因此targetBaseK最小值为16/32
        }
    } else {
        uint32_t tmpBaseK = increGcd(targetBaseK, blockSize_);
        while (tmpBaseK * tilingData_->bmm2TilingData.get_baseN() * sizeof(float) > L0B_SIZE) {
            tmpBaseK /= 2; // 2: 不断减半，确保base块大小在LOB有效范围内
        }
        targetBaseK = tmpBaseK;
    }
    // mm api不支持通过 SetFixSplit 设置baseK，需要直接配置tiling结构体
    tilingData_->bmm2TilingData.set_baseK(targetBaseK);
    OPS_LOG_D(context_->opName, "PA is enabled, blockSize is %u, bmm2 baseK is adjusted to %u", blockSize_,
              targetBaseK);
}

bool IFATiling::GetBmm1Tiling(const matmul_tiling::DataType &qType, const matmul_tiling::DataType &kvType,
                              const uint32_t M)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
    matmul_tiling::MatmulApiTiling bmm1(ascendcPlatform);
    uint32_t baseN;
    uint32_t bmm1OrgKa;
    bmm1.SetShape(M, sInnerSize_, headDim_);
    bmm1.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, kvType, false);
    bmm1.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, kvType, true);
    if (antiQuantFlag_) {
        bmm1.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND_ALIGN,
                      matmul_tiling::DataType::DT_INT32);
        bmm1OrgKa = headDimAlign_;
        baseN = MAX_MATMUL_BASE; // antiquant to split K
    } else {
        bmm1.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
        bmm1OrgKa = headDim_;
        baseN = MATMUL_BASE_N;
    }
    // 存在输入query是BNSD格式，但使能PA，需要按BSH SetOrgShape
    if (inputLayout_ == IfaLayout::BSH_BSND) {
        bmm1.SetOrgShape(M, seqSize_, bmm1OrgKa, headDim_ * numKvHeads_);
    } else {
        bmm1.SetOrgShape(M, seqSize_, bmm1OrgKa, headDim_);
    }
    bmm1.SetBias(false);

    uint32_t bmm1BaseN = std::min(Align(sInnerSize_, 16U), baseN);
    if (pageAttentionFlag_) {
        AdjustPABmm1Tiling(bmm1BaseN);
    }

    if (!isSysPrefixTiling_) {
        // 向下对齐保证M*N不超过L0C，且由于bmm1BaseN有最大限制，L0C_SIZE / sizeof(float) / bmm1BaseN不会小于16
        uint32_t bmm1MaxBaseM = Align(static_cast<uint32_t>(L0C_SIZE / sizeof(float) / bmm1BaseN) - 16U, 16U);
        OPS_ERR_IF((bmm1.SetFixSplit(std::min(Align(M, 16U), bmm1MaxBaseM), bmm1BaseN) == -1),
                   OPS_LOG_E(context_->opName, "bmm1 SetFixSplit fail"), return false);
    } else {
        // prefix 模式下A矩阵较大，可能超过L0A，使用默认值-1，由matmul计算baseM
        OPS_ERR_IF((bmm1.SetFixSplit(-1, bmm1BaseN) == -1), OPS_LOG_E(context_->opName, "bmm1 SetFixSplit fail"),
                   return false);
    }

    OPS_ERR_IF((bmm1.SetTraverse(matmul_tiling::MatrixTraverse::FIRSTN) == -1),
               OPS_LOG_E(context_->opName, "bmm1 SetTraverse fail"), return false);

    if (bmm1.GetTiling(tilingData_->bmm1TilingData) == -1) {
        OPS_LOG_E(context_->opName, "bmm1 get tiling fail");
        return false;
    }
    return true;
}

bool IFATiling::GetBmm2Tiling(const matmul_tiling::DataType &qType, const matmul_tiling::DataType &kvType,
                              const uint32_t M)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
    matmul_tiling::MatmulApiTiling bmm2(ascendcPlatform);
    bmm2.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, kvType, false);
    bmm2.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, kvType, false);
    if (antiQuantFlag_) {
        bmm2.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND_ALIGN,
                      matmul_tiling::DataType::DT_INT32);
    } else {
        bmm2.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND_ALIGN,
                      matmul_tiling::DataType::DT_FLOAT);
    }
    // (m, n, k) (so, d, si)
    bmm2.SetShape(M, headDim_, sInnerSize_);
    // 存在输入query是BNSD格式，但使能PA，需要按BSH SetOrgShape
    if (inputLayout_ == IfaLayout::BSH_BSND) {
        bmm2.SetOrgShape(M, headDim_ * numKvHeads_, sInnerSizeAlign_, seqSize_);
    } else {
        bmm2.SetOrgShape(M, headDim_, sInnerSizeAlign_, seqSize_);
    }
    bmm2.SetBias(false);
    OPS_ERR_IF((bmm2.SetFixSplit(std::min(Align(M, 16U), MAX_MATMUL_BASE_M)) == -1),
               OPS_LOG_E(context_->opName, "bmm2 SetFixSplit fail"), return false);

    if (bmm2.GetTiling(tilingData_->bmm2TilingData) == -1) {
        OPS_LOG_E(context_->opName, "bmm2 get tiling fail");
        return false;
    }
    if (pageAttentionFlag_) {
        AdjustPABmm2Tiling();
    }
    return true;
}

bool IFATiling::FillTilingBmm()
{
    matmul_tiling::DataType qType;
    matmul_tiling::DataType kvType;

    if (!GetMatmulType(inputQType_, &qType) || !GetMatmulType(inputKvType_, &kvType)) {
        OPS_LOG_E(context_->opName, "get matmul type error");
        return false;
    }
    uint32_t M = msdIterNum_ * nNumOfQInOneGroup_;
    if (isSysPrefixTiling_) {
        M *= batchSizeQ_;
    }
    return GetBmm1Tiling(qType, kvType, M) && GetBmm2Tiling(qType, kvType, M);
}

ge::graphStatus IFATiling::FillTilingMla()
{
    FillTilingBaseParamsMla();
    FillTilingSplitKVMla();
    FillTilingCoreParamsMla();
    FillTilingSingleCoreParamsMla();
    FillTilingSingleCoreTensorSizeMla();
    return ge::GRAPH_SUCCESS;
}

void IFATiling::FillTilingBaseParamsMla()
{
    tilingDataMla_.baseParams.set_batchSize(batchSize_);
    tilingDataMla_.baseParams.set_seqSize(sMax_);
    tilingDataMla_.baseParams.set_qSeqSize(qSeqSize_);
    tilingDataMla_.baseParams.set_blockSize(blockSize_);
    tilingDataMla_.baseParams.set_maxBlockNumPerBatch(maxBlockNumPerBatch_);
    tilingDataMla_.baseParams.set_scaleValue(scaleValue_);
    tilingDataMla_.baseParams.set_nNumOfQInOneGroup(numHeads_ / numKvHeads_);
    tilingDataMla_.baseParams.set_actualLenQDims(actualLenQDims_);
    tilingDataMla_.baseParams.set_actualLenDims(actualLenDims_);
    tilingDataMla_.baseParams.set_attenMaskFlag(attenMaskFlag_ ? 1 : 0);
    tilingDataMla_.baseParams.set_attenMaskSize(attenMaskSize_);
    tilingDataMla_.baseParams.set_outputLayout(outputLayout_);
}

// for flash decode
void IFATiling::FillTilingSplitKVMla()
{
    tilingDataMla_.splitKVParams.set_s2(kvSplitPart_);
    uint32_t sInnerLoopSize_ = (maxActualseq_ + (kvSplitPart_ - 1)) / kvSplitPart_;
    if (pageAttentionFlag_) {
        sInnerLoopSize_ = Align(sInnerLoopSize_, blockSize_);
        OPS_LOG_D(context_->opName, "PA FlashDecode is enabled, sInnerLoopSize is %u, blockSize is %u",
                  sInnerLoopSize_, blockSize_);
    }
    if (inputKvType_ == ge::DT_INT4) {
        sInnerLoopSize_ = Align(sInnerLoopSize_, 2U);
    }
    tilingDataMla_.splitKVParams.set_sInnerLoopSize(sInnerLoopSize_);
    if (balanceModeFlag_) {
        tilingDataMla_.splitKVParams.set_accumOutSize(aicNum_ * 2 * numKvHeads_ * FIA_BALANCE_SG_BASIC_SIZE * headDimAlign_);   // 每个核可能有头规约和尾规约，一共两份规约信息
        tilingDataMla_.splitKVParams.set_logSumExpSize(2 * aicNum_ * 2 * numKvHeads_ * FIA_BALANCE_SG_BASIC_SIZE *  // 每个核可能有头规约和尾规约，一共两份规约信息;sum + max
                                                    (BYTE_BLOCK / blockTypeSize_));
    } else {
        tilingDataMla_.splitKVParams.set_accumOutSize(batchSizeQ_ * numHeads_ * kvSplitPart_ * headDimAlign_);
        tilingDataMla_.splitKVParams.set_logSumExpSize(2 * batchSizeQ_ * numHeads_ * kvSplitPart_ *
                                                    (BYTE_BLOCK / blockTypeSize_)); // 2: sum + max
    }
    if (!splitKVFlag_) {
        tilingDataMla_.splitKVParams.set_s2(0);
    }
}

void IFATiling::FillTilingCoreParamsMla()
{
    uint32_t *coreStartIdx = tilingDataMla_.increFlashAttentionCoreParams.get_coreSidxEnd();
    memcpy_s(coreStartIdx, MAX_AIC_CORE_NUM * sizeof(uint32_t), startIdxEachCore_, MAX_AIC_CORE_NUM * sizeof(uint32_t));
}

void IFATiling::FillTilingSingleCoreParamsMla()
{
    tilingDataMla_.increFlashAttentionSingleCoreParams.set_singleProcessSInnerSize(sInnerSize_);
    tilingDataMla_.increFlashAttentionSingleCoreParams.set_usedCoreNum(usedCoreNum_);
    tilingDataMla_.increFlashAttentionSingleCoreParams.set_groupSplitSize(groupSplitSize_);
    tilingDataMla_.increFlashAttentionSingleCoreParams.set_s1SplitSize(s1SplitSize_);
}

void IFATiling::FillTilingSingleCoreTensorSizeMla()
{
    tilingDataMla_.increFlashAttentionSingleCoreTensorSize.set_mmResUbSize(mmResUbSize_);
    tilingDataMla_.increFlashAttentionSingleCoreTensorSize.set_bmm2ResUbSize(bmm2ResUbSize_);
}

bool IFATiling::GetMatmulType(ge::DataType getype, matmul_tiling::DataType *mmType)
{
    static struct {
        ge::DataType a;
        matmul_tiling::DataType b;
    } typeTrans[] = {{ge::DT_FLOAT16, matmul_tiling::DataType::DT_FLOAT16},
                     {ge::DT_BF16, matmul_tiling::DataType::DT_BF16},
                     {ge::DT_INT8, matmul_tiling::DataType::DT_INT8},
                     {ge::DT_INT4, matmul_tiling::DataType::DT_INT4},
                     {ge::DT_FLOAT, matmul_tiling::DataType::DT_FLOAT}};

    for (uint32_t i = 0; i < sizeof(typeTrans) / sizeof(typeTrans[0]); i++) {
        if (typeTrans[i].a == getype) {
            *mmType = typeTrans[i].b;
            return true;
        }
    }
    return false;
}
 // S1 * G > 128
IfaAmlaMode IFATiling::GetAmlaMode()
{
    // 1.只有NZ才应该走进这个函数，提前判断, 2.伪量化和全量化不走amla
    if ((!ropeFlag_) || inputKvLayout_ != IfaLayout::NZ || antiQuantFlag_ || quantFlag_) {
        return IfaAmlaMode::DISABLE_AMLA;
    }
    OPS_LOG_I(context_->opName, "input Key and Value format is NZ and blockSize_[%u], nNumOfQInOneGroup_[%u]",
        blockSize_, nNumOfQInOneGroup_);
    // 当前暂时只支持 大于24batch G128 MTP1,3 512对齐 走3buf模板
    if (blockSize_ == 128) {
        return IfaAmlaMode::AMLA; // s1 * G <= 128 nz amla
    }
    return IfaAmlaMode::DISABLE_AMLA;
}

ge::graphStatus IFATiling::GenTilingKey()
{
    uint8_t layoutVal{0}, inputQVal{0}, inputKvVal{0}, outputVal{0}, originVal{0};
    uint8_t splitKvVal = kvSplit_ > 0 ? 1 : 0;
    uint8_t paVal = pageAttentionFlag_ == true ? 1 * 2 : 0;
    uint8_t antiquantModeVal = antiquantMode_ == PER_TOKEN_MODE ? 1 * 4 : 0;
    uint64_t modeVal = sysPrefixFlag_ ? 2 : 1;
    if(atbRunFlag_){ 
        modeVal = static_cast<uint64_t>(ATB_MODE_VAL); 
    }
    uint8_t kvLayoutVal = 0;
    uint8_t amlaMode = 0;
    uint8_t balanceMode = static_cast<uint8_t>(balanceModeFlag_);

    if (perfMode_ == IfaPerfMode::CUBE_VIEW_MM_MLA || perfMode_ == IfaPerfMode::CUBE_VIEW_MM_DD) {
        switch (inputKvLayout_) {
            case IfaLayout::NZ:
                kvLayoutVal = 2;
                amlaMode = static_cast<uint8_t>(amlaMode_);
                break;
            case IfaLayout::BSH_BSND:
                kvLayoutVal = 1;
                break;
            case IfaLayout::BNSD:
                kvLayoutVal = 0;
                break;
            default:
                OPS_LOG_E(context_->opName, "not support inputKvLayout%u", kvLayoutVal);
                return ge::GRAPH_FAILED;
        }
    }

    // page attention 新模板上线后删除这里的特殊处理
    if (pageAttentionFlag_ && sMax_ == 0) {
        paVal = 0;
    }

    switch (inputLayout_) {
        case IfaLayout::TND:
            layoutVal = 2;      // 2:TND
            break;
        case IfaLayout::BSH_BSND:
            layoutVal = 1;
            break;
        case IfaLayout::BNSD:
            layoutVal = 0;
            break;
        default:
            OPS_LOG_E(context_->opName, "not support inputLayout%u", inputLayout_);
            return ge::GRAPH_FAILED;
    }
    switch (inputQType_) {
        case ge::DT_FLOAT16:
            inputQVal = 0;
            break;
        case ge::DT_BF16:
            inputQVal = 2U;
            break;
        case ge::DT_INT8:
            inputQVal = 3U;
            break;
        default:
            OPS_LOG_E(context_->opName, "not support inputQType%d", inputQType_);
            return ge::GRAPH_FAILED;
    }
    switch (inputKvType_) {
        case ge::DT_FLOAT16:
            inputKvVal = 0;
            break;
        case ge::DT_BF16:
            inputKvVal = 2U;
            break;
        case ge::DT_INT8:
            inputKvVal = 3U;
            break;
        case ge::DT_INT4:
            inputKvVal = 4U;
            break;
        default:
            OPS_LOG_E(context_->opName, "not support inputKvType%d", inputKvType_);
            return ge::GRAPH_FAILED;
    }
    switch (outputType_) {
        case ge::DT_FLOAT16:
            outputVal = 0;
            break;
        case ge::DT_BF16:
            outputVal = 2U;
            break;
        case ge::DT_INT8:
            outputVal = 3U;
            break;
        default:
            OPS_LOG_E(context_->opName, "not support outputType %d", outputType_);
            return ge::GRAPH_FAILED;
    }

    originVal = inputQVal;
    if (ropeFlag_ && quantFlag_) {
        originVal = outputVal; // 此处应该获取ROPE的类型，需要修改
    }

    uint64_t baseOffset =
        modeVal * IFA_TILINGKEYOFFSET + (static_cast<uint64_t>(perfMode_)) * IFA_PERF_MODE_TILINGKEYOFFSET;
    if (antiquantMode_ == PER_TOKEN_MODE || antiquantMode_ == PER_CHANNEL_MODE){
        context_->tilingKey = baseOffset + IFA_GET_TILINGKEY(layoutVal, inputQVal, inputKvVal, outputVal, originVal,
                                                            (paVal + splitKvVal + antiquantModeVal), 0, kvLayoutVal, amlaMode, balanceMode);
    } else {
        context_->tilingKey = baseOffset + IFA_GET_TILINGKEY(layoutVal, inputQVal, inputKvVal, outputVal, originVal,
                                                            (paVal + splitKvVal), antiquantMode_, kvLayoutVal, amlaMode, balanceMode);
    }

    OPS_LOG_I(context_->opName, "IFA tilingKey: %lu.", context_->tilingKey);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CalcBlockDim()
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
    auto aicNum = aicNum_;
    auto aivNum = aivNum_;
    UpdatePerfMode();
    if (socVersion_ == IfaSocVersion::SOC_ASCEND_310P) {
        aivNum = aicNum;
    } else {
        if (perfMode_ == IfaPerfMode::CUBE_VIEW_MM_MLA || !splitKVFlag_) {
            if (perfMode_ == IfaPerfMode::C1_V1) { // 2:bn数不超过vector core一半时，CV开启CV 1:1
                aivNum = usedCoreNum_;             // CV 1:1时,GetTaskRation()的结果为1,所以aivNum与aicNum相等
                aicNum = aivNum;
            } else if (perfMode_ == IfaPerfMode::CUBE_VIEW_MM || perfMode_ == IfaPerfMode::CUBE_VIEW_MM_FULL_LOAD ||
                perfMode_ == IfaPerfMode::CUBE_VIEW_MM_MLA || perfMode_ == IfaPerfMode::CUBE_VIEW_MM_DD) {
                aivNum = 2 * usedCoreNum_;
                aicNum = usedCoreNum_;
            } else {
                aivNum = Align(usedCoreNum_, 2U); // aivNum必须为偶数达成CV 1:2
                aicNum = (aivNum + 1) / 2;        // cube核的数量为vector核的数量按2向上对齐
            }
        }
    }
    context_->blockDim = ascendcPlatform.CalcTschBlockDim(aivNum, aicNum, aivNum); // 暂时与当前代码一致
    OPS_LOG_I(context_->opName, "IFA block dim: %u aiv Num: %u aic Num: %u.", context_->blockDim, aivNum, aicNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::SharedPrefixTiling()
{
    // 重新配置长度
    isSysPrefixTiling_ = true;
    splitKVFlag_ = false;
    batchSizeQ_ = batchSize_;
    batchSize_ = 1;
    maxActualseq_ = maxActualPrefixLen_;
    sMax_ = sMaxPrefix_;
    seqSize_ = sMax_;
    batchContinuousFlag_ = true;

    (void)ZeroTensorProcess();
    (void)Split();
    (void)SplitForLseCombine();
    (void)CalcSysPrefixWorkSpace();
    (void)FillSysPrefixTiling();
    (void)CalcSysPrefixBlockDim();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::FillSysPrefixTiling()
{
    tilingDataPrefix_->set_prefixAttenOutOffset(prefixAttenOutOffset_);
    tilingDataPrefix_->set_userPromptAttenOutOffset(userPromptAttenOutOffset_);
    tilingDataPrefix_->set_tmpLseOffset(tmpLseOffset_);
    tilingDataPrefix_->set_prefixLen(maxActualPrefixLen_);
    tilingDataPrefix_->set_formerCoreNum(formerCoreNumSp_);
    tilingDataPrefix_->set_blockSplitBn2Range(blockSplitBn2RangeSp_);
    tilingDataPrefix_->set_tailSplitedBatchRange(tailSplitedBatchRangeSp_);
    tilingDataPrefix_->set_usedCoreNum(combinUsedCore_);
    tilingDataPrefix_->set_batchSizeQ(batchSizeQ_);
    tilingData_ = &tilingDataPrefix_->base;
    return FillTiling();
}

ge::graphStatus IFATiling::CalcSysPrefixWorkSpace()
{
    size_t size0 = workspaceSize_;
    size_t outSize = batchSizeQ_ * numHeads_ * headDimAlign_ * blockTypeSize_;
    size_t lseSize = 4 * batchSizeQ_ * numHeads_ * BYTE_BLOCK;

    CalcWorkSpace();

    workspaceSize_ = std::max(workspaceSize_, size0);
    workspaceSize_ = Align(workspaceSize_, 512UL);
    prefixAttenOutOffset_ = workspaceSize_ - libapiSize_;
    workspaceSize_ += outSize;
    userPromptAttenOutOffset_ = workspaceSize_ - libapiSize_;
    workspaceSize_ += outSize;

    tmpLseOffset_ = workspaceSize_ - libapiSize_;
    workspaceSize_ += lseSize;

    if (context_->workSpaces) {
        context_->workSpaces[0] = workspaceSize_;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CalcSysPrefixBlockDim()
{
    uint32_t blockDim0 = context_->blockDim;
    CalcBlockDim();

    context_->blockDim = std::max(blockDim0, context_->blockDim);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::SplitForLseCombine()
{
    uint32_t coreNum = usedCoreNum_;

    uint32_t bn = batchSizeQ_ * numKvHeads_;
    formerCoreNumSp_ = bn % coreNum;
    if (formerCoreNumSp_ == 0) {
        blockSplitBn2RangeSp_ = bn / coreNum;
        tailSplitedBatchRangeSp_ = blockSplitBn2RangeSp_;
    } else {
        blockSplitBn2RangeSp_ = bn / coreNum + 1;
        tailSplitedBatchRangeSp_ = blockSplitBn2RangeSp_ - 1;
    }
    combinUsedCore_ = bn > coreNum ? coreNum : bn;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ConvertContext(gert::TilingContext &context, IncreFlashAttentionContext &ifaContext)
{
    if (context.GetNodeName() == nullptr) {
        OPS_LOG_E("IncreFlashAttention", "opName got from TilingContext is nullptr");
        return ge::GRAPH_FAILED;
    }
    ifaContext.opName = context.GetNodeName();
    ifaContext.platformInfo = context.GetPlatformInfo();
    ifaContext.query.desc = context.GetInputDesc(QUERY_INPUT_INDEX);
    ifaContext.query.shape = context.GetInputShape(QUERY_INPUT_INDEX);
    ifaContext.key.desc = context.GetInputDesc(KEY_INPUT_INDEX);
    ifaContext.key.shape = context.GetInputShape(KEY_INPUT_INDEX);
    OPS_ERR_IF((ifaContext.query.shape == nullptr) || (ifaContext.key.shape == nullptr),
               OPS_LOG_E(context.GetNodeName(), "shape of query or shape of key is null."), return ge::GRAPH_FAILED);
    auto batchOfQuery = ifaContext.query.shape->GetStorageShape().GetDim(0);
    auto batchOfKey = ifaContext.key.shape->GetStorageShape().GetDim(0);
    if (batchOfQuery != batchOfKey) {
        ifaContext.kCache.resize(batchOfQuery);
        ifaContext.vCache.resize(batchOfQuery);
        for (int64_t size = 0; size < batchOfQuery; ++size) {
            ifaContext.kCache[size] =
                const_cast<gert::StorageShape *>(context.GetDynamicInputShape(KEY_INPUT_INDEX, size));
            ifaContext.vCache[size] =
                const_cast<gert::StorageShape *>(context.GetDynamicInputShape(VALUE_INPUT_INDEX, size));
        }
    } else {
        ifaContext.kCache.resize(1);
        ifaContext.vCache.resize(1);
        ifaContext.kCache[0] = const_cast<gert::StorageShape *>(context.GetDynamicInputShape(KEY_INPUT_INDEX, 0));
        ifaContext.vCache[0] = const_cast<gert::StorageShape *>(context.GetDynamicInputShape(VALUE_INPUT_INDEX, 0));
    }

    ifaContext.value.desc = context.GetInputDesc(VALUE_INPUT_INDEX);
    ifaContext.value.shape = context.GetInputShape(VALUE_INPUT_INDEX);
    ifaContext.pseShift.desc = context.GetOptionalInputDesc(PSE_SHIFT_INPUT_INDEX);
    ifaContext.pseShift.tensor = context.GetOptionalInputTensor(PSE_SHIFT_INPUT_INDEX);
    ifaContext.attenMask.desc = context.GetOptionalInputDesc(ATTEN_MASK_INPUT_INDEX);
    ifaContext.attenMask.tensor = context.GetOptionalInputTensor(ATTEN_MASK_INPUT_INDEX);
    ifaContext.attenOut.desc = context.GetOutputDesc(OUTPUT_INDEX);
    ifaContext.attenOut.shape = context.GetOutputShape(OUTPUT_INDEX);

    ifaContext.actualSeqLengths.tensor = context.GetOptionalInputTensor(ACT_SEQ_LEN_INPUT_INDEX);
    ifaContext.deqScale1.tensor = context.GetOptionalInputTensor(DEQUANT_SCALE_1_INPUT_INDEX);
    ifaContext.quantScale1.tensor = context.GetOptionalInputTensor(QUANT_SCALE_1_INPUT_INDEX);
    ifaContext.deqScale2.tensor = context.GetOptionalInputTensor(DEQUANT_SCALE_2_INPUT_INDEX);
    ifaContext.quantScale2.tensor = context.GetOptionalInputTensor(QUANT_SCALE_2_INPUT_INDEX);
    ifaContext.quantOffset2.tensor = context.GetOptionalInputTensor(QUANT_OFFSET_2_INPUT_INDEX);
    ifaContext.deqScale1.desc = context.GetOptionalInputDesc(DEQUANT_SCALE_1_INPUT_INDEX);
    ifaContext.quantScale1.desc = context.GetOptionalInputDesc(QUANT_SCALE_1_INPUT_INDEX);
    ifaContext.deqScale2.desc = context.GetOptionalInputDesc(DEQUANT_SCALE_2_INPUT_INDEX);
    ifaContext.quantScale2.desc = context.GetOptionalInputDesc(QUANT_SCALE_2_INPUT_INDEX);
    ifaContext.quantOffset2.desc = context.GetOptionalInputDesc(QUANT_OFFSET_2_INPUT_INDEX);
    ifaContext.antiquantScale.tensor = context.GetOptionalInputTensor(ANTIQUANT_SCALE_INPUT_INDEX);
    ifaContext.antiquantOffset.tensor = context.GetOptionalInputTensor(ANTIQUANT_OFFSET_INPUT_INDEX);
    ifaContext.antiquantScale.desc = context.GetOptionalInputDesc(ANTIQUANT_SCALE_INPUT_INDEX);
    ifaContext.antiquantOffset.desc = context.GetOptionalInputDesc(ANTIQUANT_OFFSET_INPUT_INDEX);
    ifaContext.blockTable.tensor = context.GetOptionalInputTensor(BLOCK_TABLE_INPUT_INDEX);
    ifaContext.blockTable.desc = context.GetOptionalInputDesc(BLOCK_TABLE_INPUT_INDEX);
    ifaContext.kvPaddingSize.tensor = context.GetOptionalInputTensor(KV_PADDING_SIZE_INPUT_INDEX);
    ifaContext.kvPaddingSize.desc = context.GetOptionalInputDesc(KV_PADDING_SIZE_INPUT_INDEX);

    auto attrs = context.GetAttrs();
    OPS_ERR_IF(attrs == nullptr, OPS_LOG_E(context.GetNodeName(), "attrs got from GE is nullptr"),
               return ge::GRAPH_FAILED);

    ifaContext.numHeads = attrs->GetAttrPointer<uint32_t>(NUM_HEADS_ATTR_INDEX);
    ifaContext.scaleValue = attrs->GetAttrPointer<float>(SCALE_VALUE_ATTR_INDEX);
    ifaContext.layOut = attrs->GetStr(LAYOUT_ATTR_INDEX);
    ifaContext.kvHeadNums = attrs->GetAttrPointer<uint32_t>(KV_NUM_HEADS_ATTR_INDEX);
    ifaContext.blockSize = attrs->GetAttrPointer<uint32_t>(BLOCK_SIZE_ATTR_INDEX);
    ifaContext.innerPrecise = attrs->GetAttrPointer<uint32_t>(INNER_PRECISE_ATTR_INDEX);

    OPS_ERR_IF(context.GetWorkspaceSizes(1) == nullptr,
               OPS_REPORT_VECTOR_INNER_ERR(context.GetNodeName(), "workSpaceSize got from GE is nullptr"),
               return ge::GRAPH_FAILED);
    ifaContext.workSpaces = context.GetWorkspaceSizes(1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::RunBigKernelTiling(IncreFlashAttentionContext &context,
                                              IncreFlashAttentionTilingDataV2 &tilingData, bool isWorkspace)
{
    this->context_ = &context;
    this->tilingData_ = &tilingData.tilingBase;
    this->tilingDataPrefix_ = &tilingData.tilingPrefix;
    this->isWorkspace_ = isWorkspace;

    if ((this->context_->actualSeqLengths.tensor && !this->context_->actualSeqLengths.tensor->GetData<int64_t>()) ||
       (this->context_->actualSeqLengthsQ.tensor && !this->context_->actualSeqLengthsQ.tensor->GetData<int64_t>())) {
        this->isWorkspace_ = true;
        OPS_LOG_I(context_->opName, "IFA tiling sink.");
    }

    if (ProcessCheckAtbFormat() == ge::GRAPH_SUCCESS && atbRunFlag_) {
        return AtbTilingProcess();
    }

    if ((GetNpuInfo() != ge::GRAPH_SUCCESS) || (PreProcess() != ge::GRAPH_SUCCESS)) {
        return ge::GRAPH_FAILED;
    }

    // user prompt tiling
    if ((ZeroTensorProcess() != ge::GRAPH_SUCCESS) ||
        (Split() != ge::GRAPH_SUCCESS) ||
        (FillTiling() != ge::GRAPH_SUCCESS) ||
        (CalcWorkSpace() != ge::GRAPH_SUCCESS) ||
        (CalcBlockDim() != ge::GRAPH_SUCCESS)) {
        return ge::GRAPH_FAILED;
    }

    if (sysPrefixFlag_ && SharedPrefixTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    return GenTilingKey();
}

ge::graphStatus IFATiling::IncreFlashAttentionSetTilingData(gert::TilingContext &context,
                                                            IncreFlashAttentionTilingDataV2 &tilingData)
{
    OPS_ERR_IF(context.GetRawTilingData() == nullptr,
               OPS_REPORT_VECTOR_INNER_ERR(context.GetNodeName(), "RawTilingData got from GE context is nullptr."),
               return GRAPH_FAILED);

    if (ropeFlag_) {
        tilingDataMla_.SaveToBuffer(context.GetRawTilingData()->GetData(), context.GetRawTilingData()->GetCapacity());
        context.GetRawTilingData()->SetDataSize(tilingDataMla_.GetDataSize());
        return ge::GRAPH_SUCCESS;
    }
    
    if (atbRunFlag_ && pageAttentionFlag_) {
        ifaTilingAtbData.SaveToBuffer(context.GetRawTilingData()->GetData(), context.GetRawTilingData()->GetCapacity());
        context.GetRawTilingData()->SetDataSize(ifaTilingAtbData.GetDataSize());
    } else {
        tilingData.SaveToBuffer(context.GetRawTilingData()->GetData(), context.GetRawTilingData()->GetCapacity());
        context.GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    }

    return ge::GRAPH_SUCCESS;
}

std::string DataTypeToSerialString(ge::DataType type)
{
    const auto it = DATATYPE_TO_STRING_MAP.find(type);
    if (it != DATATYPE_TO_STRING_MAP.end()) {
        return it->second;
    } else {
        OPS_LOG_E("IncreFlashAttention", "datatype %d not support", type);
        return "UNDEFINED";
    }
}

ge::graphStatus PFAConvertContext(ContextParamsForPFATiling &contextKeyParams, gert::TilingContext *context)
{
    contextKeyParams.opName = context->GetNodeName();
    contextKeyParams.isKvContinuous = 1;
    contextKeyParams.emptyTensor = 0;
    contextKeyParams.fromTilingSink = 0;
    contextKeyParams.fromFused = 71; // 71 for default value
    contextKeyParams.pseShift = context->GetOptionalInputTensor(PSE_SHIFT_INPUT_INDEX);
    contextKeyParams.attentionMask = context->GetOptionalInputTensor(ATTEN_MASK_INPUT_INDEX);
    contextKeyParams.actualSeqenceLengthQ = nullptr;
    contextKeyParams.actualSeqenceLengthKV = context->GetOptionalInputTensor(ACT_SEQ_LEN_INPUT_INDEX);
    contextKeyParams.antiquantScale = context->GetOptionalInputTensor(ANTIQUANT_SCALE_INPUT_INDEX);
    contextKeyParams.antiquantOffset = context->GetOptionalInputTensor(ANTIQUANT_OFFSET_INPUT_INDEX);
    contextKeyParams.inputDataType = context->GetInputDesc(QUERY_INPUT_INDEX)->GetDataType();
    contextKeyParams.kDataType = context->GetInputDesc(KEY_INPUT_INDEX)->GetDataType();
    contextKeyParams.vDataType = context->GetInputDesc(VALUE_INPUT_INDEX)->GetDataType();
    contextKeyParams.blockTable = context->GetOptionalInputTensor(BLOCK_TABLE_INPUT_INDEX);
    contextKeyParams.kvPaddingSize = context->GetOptionalInputTensor(KV_PADDING_SIZE_INPUT_INDEX);
    contextKeyParams.keySharedPrefix = (nullptr);
    contextKeyParams.valueSharedPrefix = (nullptr);
    contextKeyParams.actualSharedPrefixLen = (nullptr);
    contextKeyParams.pseShiftDataType = (contextKeyParams.pseShift != nullptr) ?
        context->GetOptionalInputDesc(PSE_SHIFT_INPUT_INDEX)->GetDataType() : contextKeyParams.inputDataType;
    contextKeyParams.maskDataType = (contextKeyParams.attentionMask != nullptr) ?
        context->GetOptionalInputDesc(ATTEN_MASK_INPUT_INDEX)->GetDataType() : contextKeyParams.inputDataType;
    contextKeyParams.blockTableType = (context->GetOptionalInputDesc(BLOCK_TABLE_INPUT_INDEX) != nullptr) ?
        context->GetOptionalInputDesc(BLOCK_TABLE_INPUT_INDEX)->GetDataType() : ge::DT_INT32;
    contextKeyParams.outputDataType = context->GetOutputDesc(0)->GetDataType();
    contextKeyParams.queryInputShape = context->GetInputShape(QUERY_INPUT_INDEX);
    contextKeyParams.keyInputShape = context->GetInputShape(KEY_INPUT_INDEX);
    contextKeyParams.valueInputShape = context->GetInputShape(VALUE_INPUT_INDEX);
    contextKeyParams.pseShiftShape = context->GetOptionalInputShape(PSE_SHIFT_INPUT_INDEX);
    contextKeyParams.attentionMaskShape = context->GetOptionalInputShape(ATTEN_MASK_INPUT_INDEX);
    contextKeyParams.deqScale1Shape = context->GetOptionalInputShape(DEQUANT_SCALE_1_INPUT_INDEX);
    contextKeyParams.scale1Shape = context->GetOptionalInputShape(QUANT_SCALE_1_INPUT_INDEX);
    contextKeyParams.deqScale2Shape = context->GetOptionalInputShape(DEQUANT_SCALE_2_INPUT_INDEX);
    contextKeyParams.scale2Shape = context->GetOptionalInputShape(QUANT_SCALE_2_INPUT_INDEX);
    contextKeyParams.offset2Shape = context->GetOptionalInputShape(QUANT_OFFSET_2_INPUT_INDEX);
    contextKeyParams.antiquantScaleShape = context->GetOptionalInputShape(ANTIQUANT_SCALE_INPUT_INDEX);
    contextKeyParams.antiquantOffsetShape = context->GetOptionalInputShape(ANTIQUANT_OFFSET_INPUT_INDEX);
    contextKeyParams.blockTableShape = context->GetOptionalInputShape(BLOCK_TABLE_INPUT_INDEX);
    contextKeyParams.outputShape = context->GetOutputShape(0);
    auto attrs = context->GetAttrs();
    contextKeyParams.innerPrecisePtr = attrs->GetAttrPointer<int64_t>(INNER_PRECISE_ATTR_INDEX);
    contextKeyParams.headsNumber = attrs->GetAttrPointer<int32_t>(NUM_HEADS_ATTR_INDEX);
    contextKeyParams.sparseMode = &sparseDefault;
    contextKeyParams.preToken = &tokenDefault;
    contextKeyParams.nextToken = &tokenDefault;
    contextKeyParams.blockSize = attrs->GetAttrPointer<int32_t>(BLOCK_SIZE_ATTR_INDEX);
    contextKeyParams.scaleValue = attrs->GetAttrPointer<float>(SCALE_VALUE_ATTR_INDEX);
    contextKeyParams.layout = attrs->GetAttrPointer<char>(LAYOUT_ATTR_INDEX);
    contextKeyParams.numKeyValueHeads = attrs->GetAttrPointer<int32_t>(KV_NUM_HEADS_ATTR_INDEX);
    contextKeyParams.workspaceSize = context->GetWorkspaceSizes(1);
    contextKeyParams.compileInfoPtr = reinterpret_cast<const PromptFlashAttentionCompileInfo *>(context->GetCompileInfo());
    contextKeyParams.isBSNDOut = (string(contextKeyParams.layout) == "BNSD_BSND") ? 1 : 0;

    contextKeyParams.deqScaleType = (context->GetOptionalInputDesc(DEQUANT_SCALE_1_INPUT_INDEX) != nullptr) ?
        context->GetOptionalInputDesc(DEQUANT_SCALE_1_INPUT_INDEX)->GetDataType() : contextKeyParams.inputDataType;
    contextKeyParams.deqScale2Type = (context->GetOptionalInputDesc(DEQUANT_SCALE_2_INPUT_INDEX) != nullptr) ?
        context->GetOptionalInputDesc(DEQUANT_SCALE_2_INPUT_INDEX)->GetDataType() : contextKeyParams.inputDataType;

    contextKeyParams.quantScale2Type = (context->GetOptionalInputDesc(QUANT_SCALE_2_INPUT_INDEX) != nullptr) ?
        context->GetOptionalInputDesc(QUANT_SCALE_2_INPUT_INDEX)->GetDataType() : ge::DT_FLOAT;
    contextKeyParams.quantOffset2Type = (context->GetOptionalInputDesc(QUANT_OFFSET_2_INPUT_INDEX) != nullptr) ?
        context->GetOptionalInputDesc(QUANT_OFFSET_2_INPUT_INDEX)->GetDataType() : ge::DT_FLOAT;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingIncreFlashAttentionAdapter(gert::TilingContext *context, IncreFlashAttentionContext &ifaContext,
                                                 IncreFlashAttentionTilingDataV2 &ifaTilingData)
{
    auto platformInfoPtr = context->GetPlatformInfo();
        OPS_ERR_IF(platformInfoPtr == nullptr,
            OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "platformInfoPtr is null!"),
            return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    auto socShortName = ascendcPlatform.GetSocVersion();
    if (socShortName != platform_ascendc::SocVersion::ASCEND910_95 && socShortName != platform_ascendc::SocVersion::ASCEND910_55) {
        IFATiling ifaTilingNew;
        if (ifaTilingNew.RunBigKernelTiling(ifaContext, ifaTilingData) == ge::SUCCESS) {
            context->SetTilingKey(ifaContext.tilingKey);
            context->SetBlockDim(ifaContext.blockDim);
            ifaTilingNew.IncreFlashAttentionSetTilingData(*context, ifaTilingData);
            return ge::GRAPH_SUCCESS;
        }
    } else {
        if (ifaContext.key.desc->GetDataType() == ge::DT_FLOAT16 || ifaContext.key.desc->GetDataType() == ge::DT_BF16) {
            PromptFlashAttentionCompileInfo tempCompileInfoPtr = {0, 0, 0, 0, 0, 0, 0, 0,
                platform_ascendc::SocVersion::ASCEND310P};
            auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
            tempCompileInfoPtr.aivNum = ascendcPlatform.GetCoreNumAiv();
            tempCompileInfoPtr.aicNum = ascendcPlatform.GetCoreNumAic();
            ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, tempCompileInfoPtr.ubSize);
            ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, tempCompileInfoPtr.l1Size);
            ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, tempCompileInfoPtr.l0CSize);
            ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, tempCompileInfoPtr.l0ASize);
            ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, tempCompileInfoPtr.l0BSize);
            tempCompileInfoPtr.socShortName = ascendcPlatform.GetSocVersion();
            if (tempCompileInfoPtr.socShortName == platform_ascendc::SocVersion::ASCEND310P) {
                // sys workspace size default value
                tempCompileInfoPtr.defaultSysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
            } else {
                tempCompileInfoPtr.defaultSysWorkspaceSize = 0;
            }

            ContextParamsForPFATiling contextParamsForPFATiling;
            auto ret = PFAConvertContext(contextParamsForPFATiling, context);
            contextParamsForPFATiling.compileInfoPtr = &tempCompileInfoPtr;
            OPS_ERR_IF(ret == ge::GRAPH_FAILED, OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "fail to convert to PFAParams"),
                return ge::GRAPH_FAILED);
            uint64_t tilingKey = 7;
            uint32_t blockDimToBeSet;
            PromptFlashAttentionTilingV2 flashTilingV2(nullptr);
            PromptFlashAttentionTilingData tilingData;
            ret = flashTilingV2.RunBigKernelTilingWithParams(contextParamsForPFATiling, tilingKey, blockDimToBeSet, tilingData);
            tilingKey += PFA_BENCHMARK_TILING_KEY;
            context->SetTilingKey(tilingKey);
            context->SetBlockDim(blockDimToBeSet);
            flashTilingV2.PromptFlashAttentionSetTilingData(context, tilingData);
            return ret;
        } else {
            IFATilingV2 ifaTilingNewV2;
            if (ifaTilingNewV2.RunBigKernelTiling(ifaContext, ifaTilingData) == ge::SUCCESS) {
                context->SetTilingKey(ifaContext.tilingKey);
                context->SetBlockDim(ifaContext.blockDim);
                ifaTilingNewV2.IncreFlashAttentionSetTilingData(*context, ifaTilingData);
                return ge::GRAPH_SUCCESS;
            }
        }
    }
    return ge::GRAPH_FAILED;
}

ge::graphStatus IFATiling::ProcessCheckAtbFormat()
{
    OPS_ERR_IF(context_->platformInfo == nullptr,
            OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "GetPlatformInfo is nullptr."), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
    pageAttentionFlag_ = context_->blockTable.tensor != nullptr;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bSize_);
    aicNum_ = ascendcPlatform.GetCoreNumAic();
    aivNum_ = ascendcPlatform.GetCoreNumAiv();
    libapiSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();
    context_->blockDim = ascendcPlatform.CalcTschBlockDim(aivNum_, aicNum_, aivNum_);
    if (ascendcPlatform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P) {
        socVersion_ = IfaSocVersion::SOC_ASCEND_310P;
        coreNum_ = aicNum_;
    } else {
        socVersion_ = IfaSocVersion::SOC_ASCEND_910B;
        coreNum_ = aivNum_;
    }
    if (ascendcPlatform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P 
        && *context_->innerPrecise == ATB_INNER_PRECISE
        && pageAttentionFlag_){
        atbRunFlag_ = AtbCheckFlag();
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::AtbCheckFlag()
{
    if(context_->query.shape->GetStorageShape().GetDimNum() == DIM_NUM_TWO){
        return context_->query.shape->GetStorageShape().GetDim(1) == *context_->numHeads * BLOCK_SIZE;
    }else if(context_->query.shape->GetStorageShape().GetDimNum() == DIM_NUM_THREE){
        return context_->query.shape->GetStorageShape().GetDim(DIM_NUM_TWO) == *context_->numHeads * BLOCK_SIZE;
    }else if(context_->query.shape->GetStorageShape().GetDimNum() == DIM_NUM_FOUR){
        return context_->query.shape->GetStorageShape().GetDim(DIM_NUM_THREE) == BLOCK_SIZE;
    }else{
        return false;
    }
}

ge::graphStatus IFATiling::AtbCheckMask()
{
    if (!attenMaskFlag_) {
        return ge::GRAPH_SUCCESS;
    }

    OPS_LOG_D(context_->opName, "attenMaskFlag_:%d", attenMaskFlag_);
    auto maskShape = context_->pseShift.tensor;
    auto maxPromptLen = maskShape->GetStorageShape().GetDim(1) * BLOCK_SIZE;
    auto maskDimZero = maskShape->GetStorageShape().GetDim(0);
    switch (sparseMode_) {
        case IfaMaskType::NO_MASK:
            maskHeadStride_ = 0;
            maskBatchStride_ = (maskDimZero == static_cast<int64_t>(batchSize_)) ?
                                maskShape->GetStorageShape().GetDim(DIM_NUM_TWO) * maxPromptLen : 0;
            break;
        default:
            return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus IFATiling::AtbTilingCheck()
{
    numHeads_ = *context_->numHeads;
    numKvHeads_ = *context_->kvHeadNums == 0 ? numHeads_ : *context_->kvHeadNums;
    blockSize_ = *context_->blockSize;

    inputQType_ = context_->query.desc->GetDataType();
    inputKvType_ = context_->key.desc->GetDataType();
    outputType_ = context_->attenOut.desc->GetDataType();
    batchSize_ = pageAttentionFlag_ ? context_->blockTable.tensor->GetStorageShape().GetDim(0):
                                      context_->actualSeqLengths.tensor->GetShapeSize();
    headDim_ = context_->query.shape->GetStorageShape().GetDim(1) * BLOCK_SIZE / numHeads_;
    std::string layout(context_->layOut);
    if (layout == "BSH" || layout == "BSND") {
        inputLayout_ = IfaLayout::BSH_BSND;
    } else if (layout == "BNSD") {
        inputLayout_ = IfaLayout::BNSD;
    } else {
        return ge::GRAPH_FAILED;
    }
    OPS_ERR_IF(context_->attenMask.tensor != nullptr,
            OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "increFlashAttention gqa mode not support mask tensor, please use pseShift tensor for input"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->deqScale1.tensor != nullptr,
            OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "increFlashAttention gqa mode not support deqScale1"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->quantScale1.tensor != nullptr,
            OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "increFlashAttention gqa mode not support quantScale1"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->deqScale2.tensor != nullptr,
            OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "increFlashAttention gqa mode not support deqScale2"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->quantScale2.tensor != nullptr,
            OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "increFlashAttention gqa mode not support quantScale2"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->quantOffset2.tensor != nullptr,
            OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "increFlashAttention gqa mode not support quantOffset2"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->antiquantScale.tensor != nullptr,
            OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "increFlashAttention gqa mode not support antiquantScale"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->kvPaddingSize.tensor != nullptr,
            OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "increFlashAttention gqa mode not support kvPaddingSize"), return ge::GRAPH_FAILED);
    if (CheckInputFormatAndLimits() != ge::SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::AtbParamGet()
{
    scaleValue_ = *context_->scaleValue;
    qTokens_ = context_->query.shape->GetStorageShape().GetDim(DIM_NUM_TWO);
    if (pageAttentionFlag_) {
        maxBlockNumPerBatch_ = context_->blockTable.tensor->GetStorageShape().GetDim(1);
        totalBlockNum_ = context_->kCache[0]->GetStorageShape().GetDim(0);
        sMax_ = maxBlockNumPerBatch_ * blockSize_;
        const uint32_t headUBSize = 128;
        headSplit_ = std::max(1u, headUBSize / ((blockSize_ + BLOCK_SIZE * 4 - 1) / BLOCK_SIZE * 4));
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::AtbParamSet()
{
    tilingDataBase_->set_batchSize(batchSize_);
    tilingDataBase_->set_headSize(headDim_);
    tilingDataBase_->set_qHeadNum(numHeads_);
    tilingDataBase_->set_kvHeadNum(numKvHeads_);
    tilingDataBase_->set_totalBlockNum(totalBlockNum_);
    tilingDataBase_->set_scaleValue(scaleValue_);
    tilingDataCore_->set_qTokens(qTokens_);
    tilingDataCore_->set_isTriu(0);
    if (attenMaskFlag_) {
        sparseMode_ = sparseMode_ == 0 ? 1 : sparseMode_;
        attenMaskFlag_ = sparseMode_;
    }
    tilingDataBase_->set_attenMaskFlag(attenMaskFlag_);
    tilingDataCore_->set_maskHeadStride(maskHeadStride_);
    tilingDataCore_->set_maskBatchStride(maskBatchStride_);
    if (pageAttentionFlag_) {
        tilingDataBase_->set_blockSize(blockSize_);
        tilingDataBase_->set_maxBlockNumPerBatch(maxBlockNumPerBatch_);
        tilingDataCore_->set_headSplit(headSplit_);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::AtbSplitBlock()
{
    const uint32_t taskNum = batchSize_ * numHeads_;
    context_->blockDim = taskNum < context_->blockDim ? taskNum : context_->blockDim;
    const uint32_t taskNumPerCore = taskNum / context_->blockDim;
    const uint32_t tailTaskNum = taskNum % context_->blockDim;
    uint32_t taskStart = 0;
    uint32_t taskEnd = 0;
    std::vector<uint32_t> startBlk(MAX_CORE_NUM, 0U);
    std::vector<uint32_t> endBlk(MAX_CORE_NUM, 0U);
    std::vector<uint32_t> startBatch(MAX_CORE_NUM, 0U);
    std::vector<uint32_t> endBatch(MAX_CORE_NUM, 0U);
    for (uint32_t blockIdx = 0; blockIdx < context_->blockDim; blockIdx++) {
        taskStart = taskEnd;
        taskEnd = blockIdx < tailTaskNum ? taskEnd + taskNumPerCore + 1 : taskEnd + taskNumPerCore;
        startBlk[blockIdx] = taskStart;
        endBlk[blockIdx] = taskEnd;
        startBatch[blockIdx] = static_cast<uint32_t>(taskStart / numHeads_);
        endBatch[blockIdx] = static_cast<uint32_t>((taskEnd - 1) / numHeads_);
    }
    tilingDataCore_->set_startBlk(startBlk.data());
    tilingDataCore_->set_endBlk(endBlk.data());
    tilingDataCore_->set_startBatch(startBatch.data());
    tilingDataCore_->set_endBatch(endBatch.data());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::AtbTilingProcess()
{
    pageAttentionFlag_ = context_->blockTable.tensor != nullptr;
    if (pageAttentionFlag_) {
        this->tilingDataBase_ = &ifaTilingAtbData.tilingBase;
        this->tilingDataCore_ = &ifaTilingAtbData.tilingPerCore;
    }
    
    if (CheckBaseInputsNull() != ge::SUCCESS || AtbTilingCheck() != ge::SUCCESS || AtbParamGet() != ge::SUCCESS ||
        AtbCheckMask() != ge::SUCCESS || AtbParamSet() != ge::SUCCESS || AtbSplitBlock() != ge::SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    workspaceSize_ = libapiSize_;
    if (context_->workSpaces) {
        context_->workSpaces[0] = workspaceSize_;
    }
    OPS_LOG_D(context_->opName, "IFA block dim:%u aivNum:%u aicNum:%u", context_->blockDim, aivNum_, aicNum_);
    OPS_LOG_D(context_->opName, "batchSize_:%d", batchSize_);

    OPS_LOG_D(context_->opName, "headDim_:%d", headDim_);
    OPS_LOG_D(context_->opName, "numHeads_:%d", numHeads_);
    OPS_LOG_D(context_->opName, "numKvHeads_:%d", numKvHeads_);
    OPS_LOG_D(context_->opName, "maxBlockNumPerBatch_:%d", maxBlockNumPerBatch_);
    OPS_LOG_D(context_->opName, "totalBlockNum_:%d", totalBlockNum_);
    OPS_LOG_D(context_->opName, "scaleValue_:%lf", scaleValue_);

    return GenTilingKey();
}

IFA_EXTERN_C ge::graphStatus TilingIncreFlashAttention(gert::TilingContext *context)
{
    OPS_ERR_IF(context == nullptr, OPS_REPORT_VECTOR_INNER_ERR("IncreFlashAttention", "Context is nullptr."),
               return ge::GRAPH_FAILED);
    IncreFlashAttentionTilingDataV2 tilingData;
    IncreFlashAttentionContext ifaContext{.opName = nullptr,
                                          .platformInfo = nullptr,
                                          .query = {nullptr, nullptr},
                                          .key = {nullptr, nullptr},
                                          .value = {nullptr, nullptr},
                                          .pseShift = {nullptr, nullptr},
                                          .attenMask = {nullptr, nullptr},
                                          .actualSeqLengthsQ = {nullptr, nullptr},
                                          .actualSeqLengths = {nullptr, nullptr},
                                          .deqScale1 = {nullptr, nullptr},
                                          .quantScale1 = {nullptr, nullptr},
                                          .deqScale2 = {nullptr, nullptr},
                                          .quantScale2 = {nullptr, nullptr},
                                          .quantOffset2 = {nullptr, nullptr},
                                          .antiquantScale = {nullptr, nullptr},
                                          .antiquantOffset = {nullptr, nullptr},
                                          .blockTable = {nullptr, nullptr},
                                          .queryPaddingSize = {nullptr, nullptr},
                                          .kvPaddingSize = {nullptr, nullptr},
                                          .keyAntiquantScale = {nullptr, nullptr},
                                          .keyAntiquantOffset = {nullptr, nullptr},
                                          .valueAntiquantScale = {nullptr, nullptr},
                                          .valueAntiquantOffset = {nullptr, nullptr},
                                          .keySharedPrefix = {nullptr, nullptr},
                                          .valueSharedPrefix = {nullptr, nullptr},
                                          .actualSharedPrefixLen = {nullptr, nullptr},
                                          .queryRope = {nullptr, nullptr},
                                          .keyRope = {nullptr, nullptr},
                                          .keyRopeAntiquantScale = {nullptr, nullptr},
                                          .dequantScaleQuery = {nullptr, nullptr},
                                          .attenOut = {nullptr, nullptr},
                                          .lseOut = {nullptr, nullptr},
                                          .numHeads = nullptr,
                                          .preToken = nullptr,
                                          .nextToken = nullptr,
                                          .scaleValue = nullptr,
                                          .kvHeadNums = nullptr,
                                          .layOut = nullptr,
                                          .blockSize = nullptr,
                                          .innerPrecise = nullptr,
                                          .antiquantMode = nullptr,
                                          .softmaxLseFlag = nullptr,
                                          .keyAntiquantMode = nullptr,
                                          .valueAntiquantMode = nullptr,
                                          .sparseMode = nullptr,
                                          .queryQuantMode = nullptr,
                                          .workSpaces = nullptr,
                                          .kCache = {nullptr},
                                          .vCache = {nullptr},
                                          .tilingKey = 0,
                                          .blockDim = 0};
    if (IFATiling::ConvertContext(*context, ifaContext) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(context->GetNodeName(), "Error occurred while converting tilingContext to ifa context");
        return ge::GRAPH_FAILED;
    }
    return TilingIncreFlashAttentionAdapter(context, ifaContext, tilingData);
}
} // namespace optiling
