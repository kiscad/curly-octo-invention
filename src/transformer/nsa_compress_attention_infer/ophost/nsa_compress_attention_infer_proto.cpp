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
 * \file nsa_compress_attention_infer_proto.cpp
 * \brief
 */

#include <register/op_impl_registry.h>
#include "log/ops_log.h"
#include "platform/platform_info.h"

using namespace ge;

namespace ops {

constexpr uint32_t QUERY_INPUT_INDEX = 0;
constexpr uint32_t VALUE_INPUT_INDEX = 2;
constexpr uint32_t ATTEN_OUTPUT_INDEX = 0;
constexpr uint32_t TOPK_OUTPUT_INDEX = 1;
constexpr uint32_t KV_NUM_HEADS_ATTR_INDEX = 1;
constexpr uint32_t SELECT_BLOCK_ATTR_INDEX = 3;
static const uint64_t DIM_NUM_0 = 0;
static const uint64_t DIM_NUM_1 = 1;
static const uint64_t DIM_NUM_2 = 2;
static const uint64_t DIM_NUM_3 = 3;

static ge::graphStatus InferShapeNsaCompressAttentionInfer(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape *queryShape = context->GetInputShape(QUERY_INPUT_INDEX);
    gert::Shape *outShape = context->GetOutputShape(ATTEN_OUTPUT_INDEX);
    const gert::Shape *valueShape = context->GetInputShape(VALUE_INPUT_INDEX);
    
    auto attrs = context->GetAttrs();
    OPS_LOG_E_IF_NULL(context, attrs, return ge::GRAPH_FAILED)
    const uint32_t *kvHeadNumsPtr = attrs->GetAttrPointer<uint32_t>(KV_NUM_HEADS_ATTR_INDEX);
    const int *selectBlockCountPtr = attrs->GetAttrPointer<int32_t>(SELECT_BLOCK_ATTR_INDEX);
    auto kvHeadNums = *kvHeadNumsPtr;
    auto selectBlockCount = *selectBlockCountPtr;

    auto shapeD2 = valueShape->GetDim(DIM_NUM_2);
    *outShape = *queryShape;
    outShape->SetDim(DIM_NUM_2, shapeD2 / kvHeadNums);

    int64_t batchSize = queryShape->GetDim(0);
    gert::Shape *topkIndicesOutShape = context->GetOutputShape(TOPK_OUTPUT_INDEX);
    OPS_LOG_E_IF_NULL(context, topkIndicesOutShape, return ge::GRAPH_FAILED)

    topkIndicesOutShape->SetDimNum(DIM_NUM_3);
    topkIndicesOutShape->SetDim(DIM_NUM_0, batchSize);
    topkIndicesOutShape->SetDim(DIM_NUM_1, kvHeadNums);
    topkIndicesOutShape->SetDim(DIM_NUM_2, selectBlockCount);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeNsaCompressAttentionInfer(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    context->SetOutputDataType(1, ge::DataType::DT_INT32);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(NsaCompressAttentionInfer)
    .InferShape(InferShapeNsaCompressAttentionInfer)
    .InferDataType(InferDataTypeNsaCompressAttentionInfer);
} // namespace ops