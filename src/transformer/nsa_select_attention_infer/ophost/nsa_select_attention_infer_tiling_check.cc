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
 * \file nsa_select_attention_infer_tiling_check.cc
 * \brief
 */

#include <numeric>
#include <algorithm>
#include <graph/utils/type_utils.h>
#include "error/ops_error.h"
#include "register/op_def_registry.h"
#include "nsa_select_attention_infer_tiling.h"
#include "nsa_select_attention_infer_tiling_base.h"

using namespace ge;
using namespace AscendC;
namespace optiling {

ge::graphStatus NsaSelectTiling::CheckPABlockSize()
{
    OPS_ERR_IF(
        blockSize_ == 0,
        OPS_LOG_E(context_->opName, "When Page Attention is enabled, input attribute blocksize can not be 0."),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        ((inputKvType_ == ge::DT_FLOAT16) || (inputKvType_ == ge::DT_BF16)) && (blockSize_ % 16 != 0),
        OPS_LOG_E(context_->opName,
            "When Page Attention is enabled, "
            "if kv cache dtype is float16/bfloat16, input attr blocksize should be 16 aligned"),
            return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NsaSelectTiling::CheckBaseInputsNull() {
    // Check base input tensors
    OPS_ERR_IF(context_->query.shape == nullptr, OPS_LOG_E(context_->opName, "Shape of tensor query is nullptr"),
            return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->query.shape->GetStorageShape().GetShapeSize() == 0,
            OPS_LOG_E(context_->opName, "Tensor q is empty cause shapesize is 0."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->query.desc == nullptr, OPS_LOG_E(context_->opName, "Desc of tensor query is nullptr"),
            return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->key.shape == nullptr, OPS_LOG_E(context_->opName, "Shape of tensor k is nullptr"),
            return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->key.desc == nullptr, OPS_LOG_E(context_->opName, "Desc of tensor k is nullptr"),
            return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->value.shape == nullptr, OPS_LOG_E(context_->opName, "Shape of tensor value is nullptr"),
            return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->value.desc == nullptr, OPS_LOG_E(context_->opName, "Desc of tensor value is nullptr"),
            return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->topkIndices.shape == nullptr, OPS_LOG_E(context_->opName, "Shape of tensor topkIndices is nullptr"),
            return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->topkIndices.desc == nullptr, OPS_LOG_E(context_->opName, "Desc of tensor topkIndices is nullptr"),
            return ge::GRAPH_FAILED);

    OPS_ERR_IF(context_->actualKVSeqLengths.tensor == nullptr, OPS_LOG_E(context_->opName, "Tensor of tensor actualKVSeqLengths is nullptr"),
            return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->actualKVSeqLengths.desc == nullptr, OPS_LOG_E(context_->opName, "Desc of tensor actualKVSeqLengths is nullptr"),
            return ge::GRAPH_FAILED);

    OPS_ERR_IF(context_->blockTable.tensor == nullptr, OPS_LOG_E(context_->opName, "Tensor of tensor blockTable is nullptr"),
            return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->blockTable.desc == nullptr, OPS_LOG_E(context_->opName, "Desc of tensor blockTable is nullptr"),
            return ge::GRAPH_FAILED);

    OPS_ERR_IF(context_->attenOut.desc == nullptr, OPS_LOG_E(context_->opName, "Desc of tensor output is nullptr"),
            return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->attenOut.shape == nullptr, OPS_LOG_E(context_->opName, "Shape of tensor output is nullptr"),
            return ge::GRAPH_FAILED);

    // Check base input attrs
    OPS_ERR_IF(context_->numHeads == nullptr, OPS_LOG_E(context_->opName, "attr numHeads is nullptr"),
            return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->scaleValue == nullptr, OPS_LOG_E(context_->opName, "attr scaleValue is nullptr"),
            return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->kvHeadNums == nullptr, OPS_LOG_E(context_->opName, "attr kvHeadNums is nullptr"),
            return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->layOut == nullptr, OPS_LOG_E(context_->opName, "attr layOut is nullptr"),
            return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->blockSize == nullptr, OPS_LOG_E(context_->opName, "attr blockSize is nullptr"),
            return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->selectedBlockSize == nullptr, OPS_LOG_E(context_->opName, "attr selectedBlockSize is nullptr"),
            return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->selectedBlockCount == nullptr, OPS_LOG_E(context_->opName, "attr selectedBlockCount is nullptr"),
            return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NsaSelectTiling::CheckInputParameterFormat()
{
    auto qFormat = context_->query.desc->GetOriginFormat();
    auto kFormat = context_->key.desc->GetOriginFormat();
    auto vFormat = context_->value.desc->GetOriginFormat();

    OPS_ERR_IF((qFormat != ge::FORMAT_ND && qFormat != ge::FORMAT_NCHW && qFormat != ge::FORMAT_NHWC),
            OPS_LOG_E(context_->opName, "Query format %u should be ND/NCHW/NHWC", qFormat), return ge::GRAPH_FAILED);
    OPS_ERR_IF((kFormat != ge::FORMAT_ND && kFormat != ge::FORMAT_NCHW && kFormat != ge::FORMAT_NHWC),
            OPS_LOG_E(context_->opName, "Key format %u should be ND/NCHW/NHWC", kFormat), return ge::GRAPH_FAILED);
    OPS_ERR_IF((vFormat != ge::FORMAT_ND && vFormat != ge::FORMAT_NCHW && vFormat != ge::FORMAT_NHWC),
            OPS_LOG_E(context_->opName, "Value format %u should be ND/NCHW/NHWC", vFormat), return ge::GRAPH_FAILED);
    if(context_->attenMask.desc != nullptr){
        auto mFormat = context_->attenMask.desc->GetOriginFormat();
        OPS_ERR_IF((mFormat != ge::FORMAT_ND && mFormat != ge::FORMAT_NCHW && mFormat != ge::FORMAT_NHWC),
                OPS_LOG_E(context_->opName, "atten_mask format should be ND/NCHW/NHWC"),
                return ge::GRAPH_FAILED);
    }
return ge::GRAPH_SUCCESS;
}

ge::graphStatus NsaSelectTiling::CheckInputFormatAndLimits()
{
    if (CheckInputParameterFormat() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    OPS_ERR_IF(
        ((inputQType_ != inputKvType_)),
        OPS_LOG_E(context_->opName, "when input Q type %d is not equal to input KV type %d", inputQType_, inputKvType_),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(
        (inputKvType_ == ge::DT_FLOAT16 || inputKvType_ == ge::DT_BF16) && (blockSize_ % 16 != 0),
        OPS_LOG_E(context_->opName, "blockSize=%ld, it need align to 16 when kv dtype is fp16/bf16.", blockSize_),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(
        (batchSize_ > 65536),
        OPS_LOG_E(context_->opName, "batch size:%u cannot be greater than 65536.", batchSize_),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((blockSize_ != 64) && (blockSize_ != 128), OPS_LOG_E(context_->opName, "blockSize is not 64 or 128"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(selectedBlockSize_ % 16 != 0, OPS_LOG_E(context_->opName, "selectedBlockSize %ld is not 16 aligned", selectedBlockSize_), return ge::GRAPH_FAILED);
    OPS_ERR_IF((headDim_ > 192),
        OPS_LOG_E(context_->opName, "headDim:%u cannot be greater than 192.", headDim_),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF((headDim_ <= headDimV_),
        OPS_LOG_E(context_->opName, "headDim:%u cannot be smaller than headDimV:%u.", headDim_, headDimV_),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF((numKvHeads_ > 256),
        OPS_LOG_E(context_->opName, "numHead of key and value:%ld cannot be greater than 256.", numKvHeads_),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NsaSelectTiling::CheckQKOutShape()
{
    const gert::StorageShape *queryShape = context_->query.shape;
    const gert::StorageShape *keyShape = context_->key.shape;
    const std::string inputLayoutStr = context_->layOut;

    auto dimOfQ = queryShape->GetStorageShape().GetDimNum();
    auto dimOfK = keyShape->GetStorageShape().GetDimNum();
    auto dimOfOut = context_->attenOut.shape->GetStorageShape().GetDimNum();
    if (inputLayoutStr == "BSH") {
        OPS_ERR_IF(
            (dimOfQ != DIM_BSH) || (dimOfK != DIM_BSH) || (dimOfOut != DIM_BSH),
            OPS_LOG_E("[NsaSelectInfer]",
                    "When input layout is BSH, the dimension should be 3, dimOfQ: %lu, dimOfK: %lu, dimOfOut: %lu",
                    dimOfQ, dimOfK, dimOfOut),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(queryShape->GetStorageShape().GetDim(1) != 1,
                OPS_LOG_E("[NsaSelectInfer]", "When input layout is BSH, the 2nd dimOfQ should be 1,the 2nd dimOfQ: %ld",
                            queryShape->GetStorageShape().GetDim(1)),
                return ge::GRAPH_FAILED);
        OPS_ERR_IF(queryShape->GetStorageShape().GetDim(2) / numHeads_ !=
                    keyShape->GetStorageShape().GetDim(2) / numKvHeads_,
                OPS_LOG_E("[NsaSelectInfer]","When input layout is BSH,"
                            "the 3rd dimOfQ/numHeads(%ld) should be equal to the 3rd dimOfK/numKvHeads(%ld)",
                            queryShape->GetStorageShape().GetDim(2) / numHeads_,
                            keyShape->GetStorageShape().GetDim(2) / numKvHeads_),
                return ge::GRAPH_FAILED);
    } else {
        OPS_ERR_IF(
            (dimOfQ != DIM_BNSD_OR_BNSD) || (dimOfK != DIM_BNSD_OR_BNSD) || (dimOfOut != DIM_BNSD_OR_BNSD),
            OPS_LOG_E("[NsaSelectInfer]",
                    "When input layout is BNSD/BSND, the dim should be 4, 4th dimOfQ: %lu, 4th dimOfK: %lu, fourth dimOfOut: %lu",
                    dimOfQ, dimOfK, dimOfOut),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            queryShape->GetStorageShape().GetDim(3) != keyShape->GetStorageShape().GetDim(3),
            OPS_LOG_E(
                "[NsaSelectInfer]",
                "When input layout is BNSD/BSND, the 4th dimOfQ not be equal the 4th dimOfK, dimOfQ: %ld, dimOfK: %ld",
                queryShape->GetStorageShape().GetDim(3), keyShape->GetStorageShape().GetDim(3)),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NsaSelectTiling::CheckUbSpace()
{
    if (!CalcUbBmm()) {
        return false;
    }
    return true;
}

} // namespace optiling
 