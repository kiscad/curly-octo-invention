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
 * \file nsa_compress_proto.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "platform/platform_info.h"
#include "log/ops_log.h"

using namespace ge;
namespace ops {

constexpr size_t INPUT_INPUT_INDEX = 0;
constexpr size_t WEIGHT_INPUT_INDEX = 1;
constexpr size_t ACTSEQLEN_INPUT_INDEX = 2;
constexpr size_t COMPRESSBLOCKSIZE_ATTRS_INDEX = 1;
constexpr size_t COMPRESSSTRIDE_ATTRS_INDEX = 2;
constexpr size_t OUPUT_INDEX = 0;

static ge::graphStatus InferShapeNsaCompress(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::Shape *inputShape = context->GetInputShape(INPUT_INPUT_INDEX);
    OPS_LOG_E_IF_NULL(context, inputShape, return ge::GRAPH_FAILED)
    uint32_t headNums = inputShape->GetDim(1);
    uint32_t headDims = inputShape->GetDim(2);

    const gert::Shape *actSeqLenShape = context->GetInputShape(ACTSEQLEN_INPUT_INDEX);
    OPS_LOG_E_IF_NULL(context, actSeqLenShape, return ge::GRAPH_FAILED)
    uint32_t batchSize = actSeqLenShape->GetDim(0);

    const gert::Tensor *actSeqLenTensor = context->GetOptionalInputTensor(ACTSEQLEN_INPUT_INDEX);
    const int64_t *actualSeqLen = actSeqLenTensor->GetData<int64_t>();
    OPS_LOG_E_IF_NULL(context, actualSeqLen, return ge::GRAPH_FAILED)

    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    auto compressBlockSizePtr = attrs->GetAttrPointer<int32_t>(COMPRESSBLOCKSIZE_ATTRS_INDEX);
    uint32_t compressBlockSize = *compressBlockSizePtr;

    auto compressStridePtr = attrs->GetAttrPointer<int32_t>(COMPRESSSTRIDE_ATTRS_INDEX);
    uint32_t compressStride = *compressStridePtr;

    int64_t compress_kv_num = 0;
    int64_t pre_seq_len = 0;
    for (size_t i = 0; i < batchSize; i++) {
        int64_t cur_seq_len = actualSeqLen[i] - pre_seq_len;
        if (cur_seq_len >= compressBlockSize) {
            compress_kv_num += (cur_seq_len - compressBlockSize + compressStride) / compressStride;
        }
        pre_seq_len += cur_seq_len;
    }
    gert::Shape out = gert::Shape({compress_kv_num, headNums, headDims});

    gert::Shape *y_shape = context->GetOutputShape(0);
    *y_shape = out;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeNsaCompress(gert::InferDataTypeContext *context)
{
    const auto inputDataType = context->GetInputDataType(INPUT_INPUT_INDEX);
    context->SetOutputDataType(OUPUT_INDEX, inputDataType);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(NsaCompress).InferShape(InferShapeNsaCompress).InferDataType(InferDataTypeNsaCompress);


} // namespace ops
