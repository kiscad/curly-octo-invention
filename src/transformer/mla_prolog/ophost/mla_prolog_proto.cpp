/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License. 
 */

#include <graph/utils/type_utils.h>
#include <register/op_impl_registry.h>
#include "log/ops_log.h"

using namespace ge;
namespace {
const uint32_t TOKEN_X_INDEX = 0;
const uint32_t WEIGHT_UK_INDEX = 3;
const uint32_t ROPE_SIN_INDEX = 7;
const uint32_t KV_CACHE_INDEX = 10;
const uint32_t KR_CACHE_INDEX = 11;
const uint32_t QUERY_INDEX = 0;
const uint32_t QUERY_ROPE_INDEX = 1;
const uint32_t KV_CACHE_OUT_INDEX = 2;
const uint32_t KR_CACHE_OUT_INDEX = 3;
const uint32_t QUERY_DIM_NUM = 4;
const uint32_t QUERY_ROPE_DIM_NUM = 4;
const uint32_t DIM_INDEX_NUM_3 = 3;
const uint32_t DIM_INDEX_NUM_2 = 2;
}  // namespace
namespace ops {
static ge::graphStatus InferShapeMlaProlog(gert::InferShapeContext* context) {
  OPS_LOG_I(context->GetNodeName(), "Enter MlaProlog infershape impl.");
  // tokenX shape : (B, S, He) or (T, He)
  const gert::Shape* tokenXShape = context->GetInputShape(TOKEN_X_INDEX);
  OPS_LOG_E_IF_NULL(context, tokenXShape, return ge::GRAPH_FAILED)
  const gert::Shape* weightUkShape = context->GetInputShape(WEIGHT_UK_INDEX);
  OPS_LOG_E_IF_NULL(context, weightUkShape, return ge::GRAPH_FAILED)
  const gert::Shape* repoSinShape = context->GetInputShape(ROPE_SIN_INDEX);
  OPS_LOG_E_IF_NULL(context, repoSinShape, return ge::GRAPH_FAILED)
  const gert::Shape* kvCacheShape = context->GetInputShape(KV_CACHE_INDEX);
  OPS_LOG_E_IF_NULL(context, kvCacheShape, return ge::GRAPH_FAILED)
  const gert::Shape* krCacheShape = context->GetInputShape(KR_CACHE_INDEX);
  OPS_LOG_E_IF_NULL(context, krCacheShape, return ge::GRAPH_FAILED)

  // query: (B, S, N, Hckv) or (T, N, Hckv)
  gert::Shape* queryShape = context->GetOutputShape(QUERY_INDEX);
  OPS_LOG_E_IF_NULL(context, queryShape, return ge::GRAPH_FAILED)
  // queryRope: (B, S, N, Hckv)
  gert::Shape* queryRopeShape = context->GetOutputShape(QUERY_ROPE_INDEX);
  OPS_LOG_E_IF_NULL(context, queryRopeShape, return ge::GRAPH_FAILED)
  // kvCacheOut: (B, Nkv, Skv, Hckv)
  gert::Shape* kvCacheOutShape = context->GetOutputShape(KV_CACHE_OUT_INDEX);
  OPS_LOG_E_IF_NULL(context, kvCacheOutShape, return ge::GRAPH_FAILED)
  // krCacheOut: (B, Nkv, Skv, Dr)
  gert::Shape* krCacheOutShape = context->GetOutputShape(KR_CACHE_OUT_INDEX);
  OPS_LOG_E_IF_NULL(context, krCacheOutShape, return ge::GRAPH_FAILED)

  // Set output shape
  // case 1: matching with the input tokenX shape: (B, S, He) dim = 3
  if (tokenXShape->GetDimNum() == DIM_INDEX_NUM_3) {
    queryShape->SetDimNum(QUERY_DIM_NUM);
    queryShape->SetDim(0, tokenXShape->GetDim(0));
    queryShape->SetDim(1, tokenXShape->GetDim(1));       // 1: Obtain the second dimension
    queryShape->SetDim(DIM_INDEX_NUM_2, weightUkShape->GetDim(0));
    queryShape->SetDim(DIM_INDEX_NUM_3, weightUkShape->GetDim(DIM_INDEX_NUM_2));

    queryRopeShape->SetDimNum(QUERY_ROPE_DIM_NUM);
    queryRopeShape->SetDim(0, tokenXShape->GetDim(0));
    queryRopeShape->SetDim(1, tokenXShape->GetDim(1));       // 1: Obtain the second dimension
    queryRopeShape->SetDim(DIM_INDEX_NUM_2, weightUkShape->GetDim(0));
    queryRopeShape->SetDim(DIM_INDEX_NUM_3, repoSinShape->GetDim(DIM_INDEX_NUM_2));
  }

  if (tokenXShape->GetDimNum() == DIM_INDEX_NUM_2) {
    queryShape->SetDimNum(DIM_INDEX_NUM_3);
    queryShape->SetDim(0, tokenXShape->GetDim(0));
    queryShape->SetDim(1, weightUkShape->GetDim(0));
    queryShape->SetDim(DIM_INDEX_NUM_2, weightUkShape->GetDim(DIM_INDEX_NUM_2));

    queryRopeShape->SetDimNum(DIM_INDEX_NUM_3);
    queryRopeShape->SetDim(0, tokenXShape->GetDim(0));
    queryRopeShape->SetDim(1, weightUkShape->GetDim(0));
    queryRopeShape->SetDim(DIM_INDEX_NUM_2, repoSinShape->GetDim(1));
  }

  *kvCacheOutShape = *kvCacheShape;
  *krCacheOutShape = *krCacheShape;

  OPS_LOG_I(context->GetNodeName(), "MlaProlog infershape end.");
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeMlaProlog(gert::InferDataTypeContext* context) {
  OPS_LOG_I(context->GetNodeName(), "Enter MlaProlog infershape impl.");

  ge::DataType queryOutputType = context->GetInputDataType(WEIGHT_UK_INDEX);
  ge::DataType queryRopeOutputType = context->GetInputDataType(WEIGHT_UK_INDEX);
  ge::DataType kvCacheOutputType = context->GetInputDataType(KV_CACHE_INDEX);
  ge::DataType krCacheOutputType = context->GetInputDataType(KR_CACHE_INDEX);
  
  context->SetOutputDataType(QUERY_INDEX, queryOutputType);
  context->SetOutputDataType(QUERY_ROPE_INDEX, queryRopeOutputType);
  context->SetOutputDataType(KV_CACHE_OUT_INDEX, kvCacheOutputType);
  context->SetOutputDataType(KR_CACHE_OUT_INDEX, krCacheOutputType);

  return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlaProlog).InferShape(InferShapeMlaProlog).InferDataType(InferDataTypeMlaProlog);

}  // namespace ops