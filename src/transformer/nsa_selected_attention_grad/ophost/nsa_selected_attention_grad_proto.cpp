/**
 * Copyright (c) 2024-2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file nsa_selected_attention_grad_proto.cpp
 * \brief
 */

#include <register/op_impl_registry.h>
#include "log/ops_log.h"

using namespace ge;

namespace ops {
namespace nsa {

enum InputIndex {
    QUERY = 0,
    KEY,
    VALUE,
    ATTENTION_OUT,
    ATTENTION_OUT_GRAD,
    SOFTMAX_MAX,
    SOFTMAX_SUM,
    TOPK_INDICES,
    ACTUAL_SEQ_Q_LEN,
    ACTUAL_SEQ_KV_LEN,
    ATTEN_MASK
};

enum OutputIndex {
    DQ = 0,
    DK,
    DV
};

enum AttrIndex {
    SCALE_VALUE = 0,
    SELECTED_BLOCK_COUNT,
    SELECTED_BLOCK_SIZE,
    HEAD_NUM, // N1
    INPUT_LAYOUT
};

ge::graphStatus InferShape4NsaSelectedAttentionGrad(gert::InferShapeContext *context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);
    OPS_LOG_D(context, "Enter InferShape4NsaSelectedAttentionGrad.");

    const gert::Shape *queryShape = context->GetInputShape(QUERY);
    const gert::Shape *keyShape = context->GetInputShape(KEY);
    const gert::Shape *valueShape = context->GetInputShape(VALUE);
    OPS_LOG_E_IF_NULL(context, queryShape, return ge::GRAPH_FAILED)
    OPS_LOG_E_IF_NULL(context, keyShape, return ge::GRAPH_FAILED)
    OPS_LOG_E_IF_NULL(context, valueShape, return ge::GRAPH_FAILED)

    auto attrs = context->GetAttrs();
    auto scaleValue = attrs->GetInt(SCALE_VALUE);
    auto selectedBlockCount = attrs->GetInt(SELECTED_BLOCK_COUNT);
    auto selectedBlockSize = attrs->GetInt(SELECTED_BLOCK_SIZE);
    auto headNum = attrs->GetInt(HEAD_NUM);
    const char *inputLayout = attrs->GetAttrPointer<char>(INPUT_LAYOUT);
    OPS_LOG_E_IF_NULL(context, attrs, return ge::GRAPH_FAILED)
    OPS_LOG_E_IF_NULL(context, scaleValue, return ge::GRAPH_FAILED)
    OPS_LOG_E_IF_NULL(context, selectedBlockCount, return ge::GRAPH_FAILED)
    OPS_LOG_E_IF_NULL(context, selectedBlockSize, return ge::GRAPH_FAILED)
    OPS_LOG_E_IF_NULL(context, headNum, return ge::GRAPH_FAILED)
    OPS_LOG_E_IF_NULL(context, inputLayout, return ge::GRAPH_FAILED)

    std::string inputLayoutStr = std::string(inputLayout);
    for (auto &c : inputLayoutStr) {
        c = toupper(c);
    }
    if (inputLayoutStr != "TND") {
        OPS_LOG_E(context, "The inputLayout should be TND(case-insensitive), but got %s.", inputLayoutStr.c_str());
        return GRAPH_FAILED;
    }

    gert::Shape *dqShape = context->GetOutputShape(DQ);
    gert::Shape *dkShape = context->GetOutputShape(DK);
    gert::Shape *dvShape = context->GetOutputShape(DV);
    OPS_LOG_E_IF_NULL(context, dqShape, return ge::GRAPH_FAILED)
    OPS_LOG_E_IF_NULL(context, dkShape, return ge::GRAPH_FAILED)
    OPS_LOG_E_IF_NULL(context, dvShape, return ge::GRAPH_FAILED)
    *dqShape = *queryShape;
    *dkShape = *keyShape;
    *dvShape = *valueShape;

    return GRAPH_SUCCESS;
}

ge::graphStatus InferDataType4NsaSelectedAttentionGrad(gert::InferDataTypeContext *context)
{
    OPS_LOG_E_IF_NULL("context", context, return ge::GRAPH_FAILED);
    OPS_LOG_D(context, "Enter InferDataType4NsaSelectedAttentionGrad.");

    auto dtype = context->GetInputDataType(QUERY);
    context->SetOutputDataType(DQ, dtype);
    context->SetOutputDataType(DK, dtype);
    context->SetOutputDataType(DV, dtype);

    return GRAPH_SUCCESS;
}

IMPL_OP(NsaSelectedAttentionGrad)
    .InferShape(InferShape4NsaSelectedAttentionGrad)
    .InferDataType(InferDataType4NsaSelectedAttentionGrad);
} // namespace nsa
} // namespace ops
