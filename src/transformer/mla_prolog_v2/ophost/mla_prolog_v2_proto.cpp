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
//input
const uint32_t TOKEN_X_INDEX = 0;
const uint32_t WEIGHT_UK_INDEX = 3;
const uint32_t ROPE_SIN_INDEX = 7;
const uint32_t KV_CACHE_INDEX = 10;
const uint32_t KR_CACHE_INDEX = 11;
const uint32_t DEQUANT_SCALE_X_INDEX = 12;
const uint32_t QUANT_SCALE_CKV_INDEX = 16;
// output
const uint32_t QUERY_INDEX = 0;
const uint32_t QUERY_ROPE_INDEX = 1;
const uint32_t KV_CACHE_OUT_INDEX = 2;
const uint32_t KR_CACHE_OUT_INDEX = 3;
const uint32_t DEQUANT_SCALE_Q_NOPE_INDEX = 4;
// tmp
const uint32_t DIM_NUM_1 = 1;
const uint32_t DIM_NUM_3 = 3;
const uint32_t DIM_NUM_4 = 4;
const uint32_t DIM_INDEX_0 = 0;
const uint32_t DIM_INDEX_1 = 1;
const uint32_t DIM_INDEX_2 = 2;
const uint32_t DIM_INDEX_3 = 3;
}  // namespace

namespace ops {
static ge::graphStatus InferShapeMlaPrologV2(gert::InferShapeContext* context) {
  OPS_LOG_I(context->GetNodeName(), "Enter MlaProlog infershape impl.");
  // tokenX shape : (B, S, He) | (T, He)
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

  // query: (B, S, N, Hckv) | (T, N, Hckv)
  gert::Shape* queryShape = context->GetOutputShape(QUERY_INDEX);
  OPS_LOG_E_IF_NULL(context, queryShape, return ge::GRAPH_FAILED)
  // queryRope: (B, S, N, Dr) | (T, N, Dr)
  gert::Shape* queryRopeShape = context->GetOutputShape(QUERY_ROPE_INDEX);
  OPS_LOG_E_IF_NULL(context, queryRopeShape, return ge::GRAPH_FAILED)
  // kvCacheOut: (B, Nkv, Skv, Hckv)
  gert::Shape* kvCacheOutShape = context->GetOutputShape(KV_CACHE_OUT_INDEX);
  OPS_LOG_E_IF_NULL(context, kvCacheOutShape, return ge::GRAPH_FAILED)
  // krCacheOut: (B, Nkv, Skv, Dr)
  gert::Shape* krCacheOutShape = context->GetOutputShape(KR_CACHE_OUT_INDEX);
  OPS_LOG_E_IF_NULL(context, krCacheOutShape, return ge::GRAPH_FAILED)
  // dequantScaleQNope: (BS, N ,1) | (T, N, 1). (1) if not enabled
  gert::Shape* dequantScaleQNopeShape = context->GetOutputShape(DEQUANT_SCALE_Q_NOPE_INDEX);
  OPS_LOG_E_IF_NULL(context, dequantScaleQNopeShape, return ge::GRAPH_FAILED)

  // Set output shape
  const gert::Shape* dequantScaleXShape = context->GetOptionalInputShape(DEQUANT_SCALE_X_INDEX);
  const gert::Shape* quantScaleCkvShape = context->GetOptionalInputShape(QUANT_SCALE_CKV_INDEX);
  bool isQuantCkv = (dequantScaleXShape != nullptr && quantScaleCkvShape != nullptr);  // full quant

  // set dequantScaleQNope default shape
  dequantScaleQNopeShape->SetDimNum(DIM_NUM_1);
  dequantScaleQNopeShape->SetDim(DIM_INDEX_0, DIM_NUM_1);

  if (tokenXShape->GetDimNum() == DIM_NUM_3) {
    queryShape->SetDimNum(DIM_NUM_4);                                         // (B, S, N, Hckv)
    queryShape->SetDim(DIM_INDEX_0, tokenXShape->GetDim(DIM_INDEX_0));        // tokenX: (B, S, He)
    queryShape->SetDim(DIM_INDEX_1, tokenXShape->GetDim(DIM_INDEX_1));
    queryShape->SetDim(DIM_INDEX_2, weightUkShape->GetDim(DIM_INDEX_0));      // weightUk: (N, D, Hckv)
    queryShape->SetDim(DIM_INDEX_3, weightUkShape->GetDim(DIM_INDEX_2));

    queryRopeShape->SetDimNum(DIM_NUM_4);                                     // (B, S, N, Dr)
    queryRopeShape->SetDim(DIM_INDEX_0, tokenXShape->GetDim(DIM_INDEX_0));    // tokenX: (B, S, He)
    queryRopeShape->SetDim(DIM_INDEX_1, tokenXShape->GetDim(DIM_INDEX_1));
    queryRopeShape->SetDim(DIM_INDEX_2, weightUkShape->GetDim(DIM_INDEX_0));  // weightUk: (N, D, Hckv)
    queryRopeShape->SetDim(DIM_INDEX_3, repoSinShape->GetDim(DIM_INDEX_2));

    if (isQuantCkv) {
      dequantScaleQNopeShape->SetDimNum(DIM_NUM_3);                                         // (B*S, N, 1)
      auto shape_dim = tokenXShape->GetDim(DIM_INDEX_0) * tokenXShape->GetDim(DIM_INDEX_1); // tokenX: (B, S, He)
      dequantScaleQNopeShape->SetDim(DIM_INDEX_0, shape_dim);
      dequantScaleQNopeShape->SetDim(DIM_INDEX_1, weightUkShape->GetDim(DIM_INDEX_0));      // weightUk: (N, D, Hckv)
      dequantScaleQNopeShape->SetDim(DIM_INDEX_2, DIM_NUM_1);                               // Fix dim 1
    }
  } else {
    queryShape->SetDimNum(DIM_NUM_3);                                         // (T, N, Hckv)
    queryShape->SetDim(DIM_INDEX_0, tokenXShape->GetDim(DIM_INDEX_0));        // tokenX: (T, He)
    queryShape->SetDim(DIM_INDEX_1, weightUkShape->GetDim(DIM_INDEX_0));      // weightUk: (N, D, Hckv)
    queryShape->SetDim(DIM_INDEX_2, weightUkShape->GetDim(DIM_INDEX_2));

    queryRopeShape->SetDimNum(DIM_NUM_3);                                     // (T, N, Dr)
    queryRopeShape->SetDim(DIM_INDEX_0, tokenXShape->GetDim(DIM_INDEX_0));    // tokenX: (T, He)
    queryRopeShape->SetDim(DIM_INDEX_1, weightUkShape->GetDim(DIM_INDEX_0));  // weightUk: (N, D, Hckv)
    queryRopeShape->SetDim(DIM_INDEX_2, repoSinShape->GetDim(DIM_INDEX_1));   // ropeSine: (T, Dr)

    if (isQuantCkv) {
      dequantScaleQNopeShape->SetDimNum(DIM_NUM_3);                                     // (T, N, 1)
      dequantScaleQNopeShape->SetDim(DIM_INDEX_0, tokenXShape->GetDim(DIM_INDEX_0));    // tokenX: (T, He)
      dequantScaleQNopeShape->SetDim(DIM_INDEX_1, weightUkShape->GetDim(DIM_INDEX_0));  // weightUk: (N, D, Hckv)
      dequantScaleQNopeShape->SetDim(DIM_INDEX_2, DIM_NUM_1);                           // Fix dim 1
    }
  }

  *kvCacheOutShape = *kvCacheShape;
  *krCacheOutShape = *krCacheShape;

  OPS_LOG_I(context->GetNodeName(), "MlaPrologV2 infershape end.");
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeMlaPrologV2(gert::InferDataTypeContext* context) {
  OPS_LOG_I(context->GetNodeName(), "Enter MlaPrologV2 infershape impl.");

  // full quant
  bool isQuantCkv = (context->GetInputDataType(TOKEN_X_INDEX) == ge::DT_INT8 &&
        context->GetOptionalInputDataType(QUANT_SCALE_CKV_INDEX) != ge::DT_UNDEFINED);

  ge::DataType queryOutputType = (isQuantCkv) ? ge::DT_INT8 : context->GetInputDataType(WEIGHT_UK_INDEX);
  ge::DataType queryRopeOutputType = context->GetInputDataType(WEIGHT_UK_INDEX);
  ge::DataType kvCacheOutputType = context->GetInputDataType(KV_CACHE_INDEX);
  ge::DataType krCacheOutputType = context->GetInputDataType(KR_CACHE_INDEX);
  
  context->SetOutputDataType(QUERY_INDEX, queryOutputType);
  context->SetOutputDataType(QUERY_ROPE_INDEX, queryRopeOutputType);
  context->SetOutputDataType(KV_CACHE_OUT_INDEX, kvCacheOutputType);
  context->SetOutputDataType(KR_CACHE_OUT_INDEX, krCacheOutputType);
  context->SetOutputDataType(DEQUANT_SCALE_Q_NOPE_INDEX, ge::DT_FLOAT);

  return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlaPrologV2).InferShape(InferShapeMlaPrologV2).InferDataType(InferDataTypeMlaPrologV2);

}  // namespace ops