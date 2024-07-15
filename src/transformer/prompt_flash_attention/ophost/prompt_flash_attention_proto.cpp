/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2024. All rights reserved.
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

/*!
 * \file prompt_flash_attention.cc
 * \brief
 */
#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include "log/ops_log.h"

using namespace ge;
namespace {
const uint32_t ATTR_INPUT_LAYOUT_INDEX = 4;
}  // namespace
namespace ops {
ge::graphStatus InferShapePromptFlashAttention(gert::InferShapeContext* context) {
  OPS_LOG_I(context->GetNodeName(), "Enter PromptFlashAttention infershape impl.");
  // query shape : (B, S, H)
  const gert::Shape* query_shape = context->GetInputShape(0);
  OPS_LOG_E_IF_NULL(context, query_shape, return ge::GRAPH_FAILED)

  // attentionOut: (B, S, H)
  gert::Shape* attentionOutShape = context->GetOutputShape(0);
  OPS_LOG_E_IF_NULL(context, attentionOutShape, return ge::GRAPH_FAILED)

  // Get attr
  auto attrs = context->GetAttrs();
  OPS_LOG_E_IF_NULL(context, attrs, return ge::GRAPH_FAILED)
  std::string inputLayout = std::string(attrs->GetAttrPointer<char>(ATTR_INPUT_LAYOUT_INDEX));

  // Set output shape
  if (inputLayout == "BNSD_BSND") {
    *attentionOutShape = *query_shape;
    attentionOutShape->SetDim(0, query_shape->GetDim(0));
    attentionOutShape->SetDim(1, query_shape->GetDim(2));
    attentionOutShape->SetDim(2, query_shape->GetDim(1));
    attentionOutShape->SetDim(3, query_shape->GetDim(3));
  } else {
    *attentionOutShape = *query_shape;
  }
  OPS_LOG_I(context->GetNodeName(), "PromptFlashAttention infershape end.");
  return GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypePromptFlashAttention(gert::InferDataTypeContext* context) {
  OPS_LOG_I(context->GetNodeName(), "Enter PromptFlashAttention infershape impl.");
  // default set q's dtype as ifa's output type
  ge::DataType outputType = context->GetInputDataType(0);
  if (context->GetOptionalInputDataType(9) != ge::DT_UNDEFINED) { // 9 is quant_scale2's index
    outputType = ge::DT_INT8;
  } else if (outputType == ge::DT_INT8) {
    outputType = ge::DT_FLOAT16;
  }
  // attention_out, outidx:0
  context->SetOutputDataType(0, outputType);

  return GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeIncreFlashAttention(gert::InferDataTypeContext* context) {
  OPS_LOG_I(context->GetNodeName(), "Enter IncreFlashAttention inferDataShape impl.");
  // default set q's dtype as ifa's output type
  ge::DataType outputType = context->GetInputDataType(0);
  if (context->GetOptionalInputDataType(9) != ge::DT_UNDEFINED) { // 9 is quant_scale2's index
    outputType = ge::DT_INT8;
  } else if (outputType == ge::DT_INT8) {
    outputType = ge::DT_FLOAT16;
  }
  // attention_out, outidx:0
  context->SetOutputDataType(0, outputType);

  return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(PromptFlashAttention).InferShape(InferShapePromptFlashAttention).InferDataType(InferDataTypePromptFlashAttention);
IMPL_OP_INFERSHAPE(IncreFlashAttention).InferShape(InferShapePromptFlashAttention).InferDataType(InferDataTypeIncreFlashAttention);

}  // namespace ops