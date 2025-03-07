/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2022. All rights reserved.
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
 * \file matmul_infer_fns.cc
 * \brief
 */
#include <map>
#include <string>

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/storage_shape.h"
#include "error/ops_error.h"
#include "register/op_impl_registry.h"

namespace {
constexpr int64_t kFraczK1Index = 0;
constexpr int64_t kFraczN1Index = 1;
constexpr int64_t kFraczN0Index = 2;
constexpr int64_t kFraczK0Index = 3;
constexpr int64_t kK1CopressRatio = 2;
const size_t kCompressFcOpShapeSize = 1;
const size_t kCompressFcOpMaxShapeSize = 4;
const size_t KCompressInfoValue = 3;
const size_t kMatmulV2MinShapeSize = 2;
const size_t kMatmulV2MaxShapeSize = 4;
const size_t kBatchMatmulMinShapeSize = 2;
const size_t kBatchMatmulMaxShapeSize = 8;
const size_t kBatchMatMulFixpipeBiasIdx = 3;
const int64_t kBlockSize = 16;
const size_t kBatchMatMulBiasIdx = 2; // input_bias index is different with op_type
std::map<std::string, size_t> OptypeBiasIndex = {
  {"WeightQuantBatchmatmul", 5},
  {"MatMulV2CompressDequant", 4},
  {"QuantBatchMatmul", 3},
  {"WeightQuantBatchmatmulV3", 8},
  {"QuantBatchMatmulV3", 4},
};
std::map<std::string, size_t> OptypeDeqScaleIndex = {
  {"WeightQuantBatchmatmul", 4},
  {"MatMulV2CompressDequant", 3},
  {"QuantBatchMatmul", 2},
  {"BatchMatmulFixpipe", 2},
};
}  // namespace

using namespace gert;
namespace ops {
static void InferComplementedInput(Shape &shape_x1_new, Shape &shape_x2_new, bool &shape_x1_reshape_flag,
                                   bool &shape_x2_reshape_flag) {
  if (shape_x1_new.GetDimNum() == 1 && shape_x1_new.GetDim(0) > 0) {
    shape_x1_reshape_flag = true;
    int64_t ori_dim = shape_x1_new.GetDim(0);
    shape_x1_new.SetDimNum(kBatchMatmulMinShapeSize);
    shape_x1_new.SetDim(0, 1);
    shape_x1_new.SetDim(1, ori_dim);
  }

  if (shape_x2_new.GetDimNum() == 1 && shape_x2_new.GetDim(0) > 0) {
    shape_x2_reshape_flag = true;
    int64_t ori_dim = shape_x2_new.GetDim(0);
    shape_x2_new.SetDimNum(kBatchMatmulMinShapeSize);
    shape_x2_new.SetDim(0, ori_dim);
    shape_x2_new.SetDim(1, 1);
  }
}

static void InferComplementedOutput(bool shape_x1_reshape_flag, bool shape_x2_reshape_flag, Shape &shape_out) {
  size_t dim_num = shape_out.GetDimNum();
  if (dim_num >= kBatchMatmulMinShapeSize) {
    if (shape_x1_reshape_flag && !shape_x2_reshape_flag) {
      shape_out.SetDim(dim_num - kBatchMatmulMinShapeSize, shape_out.GetDim(dim_num - 1));
      shape_out.SetDimNum(dim_num - 1);
    }

    if (!shape_x1_reshape_flag && shape_x2_reshape_flag) {
      shape_out.SetDimNum(dim_num - 1);
    }
  }
}

static ge::graphStatus InferShapeForMatMul(InferShapeContext *context, bool is_matmul_v2) {
  auto op_name = context->GetNodeName();
  auto shape_x1 = context->GetInputShape(0);
  auto shape_x2 = context->GetInputShape(1);
  auto shape_out = context->GetOutputShape(0);
  auto tensor_x1 = context->GetInputDesc(0);
  auto attrs = context->GetAttrs();
  OPS_ERR_IF(shape_x1 == nullptr || shape_x2 == nullptr || shape_out == nullptr || tensor_x1 == nullptr || attrs == nullptr,
        OPS_REPORT_CUBE_INNER_ERR(op_name, "shape or attrs is null"), return ge::GRAPH_FAILED);

  const bool *trans_a = attrs->GetAttrPointer<bool>(0);
  const bool *trans_b = attrs->GetAttrPointer<bool>(1);
  OPS_ERR_IF(trans_a == nullptr || trans_b == nullptr, OPS_REPORT_CUBE_INNER_ERR(op_name, "attribute is null"),
        return ge::GRAPH_FAILED);

  ge::DataType dtype = tensor_x1->GetDataType();
  if (dtype == ge::DT_FLOAT) {
    OPS_LOG_W(op_name, "%s fp32 op has poor performance!", context->GetNodeName());
  }

  Shape shape_x1_new(*shape_x1);
  Shape shape_x2_new(*shape_x2);
  bool shape_x1_reshape_flag = false;
  bool shape_x2_reshape_flag = false;
  InferComplementedInput(shape_x1_new, shape_x2_new, shape_x1_reshape_flag, shape_x2_reshape_flag);

  const Shape *shape_bias = nullptr;
  if (is_matmul_v2) {
    if (attrs->GetAttrNum() >= 5) {  // 5 attrs at least: transpose_x1, transpose_x2, offset_x, input_size, hidden_size
      auto input_size = attrs->GetAttrPointer<int64_t>(3);   // 3: input_size
      auto hidden_size = attrs->GetAttrPointer<int64_t>(4);  // 4: hidden_size
      if (input_size != nullptr && hidden_size != nullptr && *input_size > 0 && *hidden_size > 0) {
        OPS_LOG_D(op_name, "get private attr, input_size: %ld, hidden_size: %ld", *input_size, *hidden_size);
        shape_x2_new.SetDim(1, shape_x1_new.GetDim(1));
        int64_t align_dim = (*input_size + kBlockSize - 1) / kBlockSize * kBlockSize +
                            (*hidden_size + kBlockSize) / kBlockSize * kBlockSize;
        shape_x2_new.SetDim(0, align_dim);
      }
    }

    shape_bias = context->GetOptionalInputShape(kBatchMatMulBiasIdx);
    OPS_LOG_D(op_name, "check the input shape length.");
    if (shape_x1_new.GetDimNum() != kMatmulV2MinShapeSize && shape_x1_new.GetDimNum() != kMatmulV2MaxShapeSize) {
      OPS_REPORT_CUBE_INNER_ERR(op_name, "first input dim num[%zu] is not 2 or 4!", shape_x1_new.GetDimNum());
      return ge::GRAPH_FAILED;
    }
  }

  size_t idx_m = 0;
  size_t idx_k_a = 1;
  size_t idx_k_b = 0;
  size_t idx_n = 1;
  if (*trans_a) {
    idx_m = 1;
    idx_k_a = 0;
  }

  if (*trans_b) {
    idx_k_b = 1;
    idx_n = 0;
  }

  OPS_ERR_IF(shape_x1_new.GetDim(idx_k_a) != shape_x2_new.GetDim(idx_k_b),
        OPS_REPORT_CUBE_INNER_ERR(op_name, "The k-axis of a(%ld) and b(%ld) tensors must be the same",
                              shape_x1_new.GetDim(idx_k_a), shape_x2_new.GetDim(idx_k_b)),
        return ge::GRAPH_FAILED);

  shape_out->SetDimNum(kBatchMatmulMinShapeSize);
  shape_out->SetDim(0, shape_x1_new.GetDim(idx_m));
  shape_out->SetDim(1, shape_x2_new.GetDim(idx_n));
  if (shape_bias != nullptr && shape_bias->GetDimNum() > 0) {
    int64_t bias_dim = shape_bias->GetDimNum();
    OPS_ERR_IF(shape_bias->GetDim(bias_dim - 1) != shape_out->GetDim(1),
          OPS_LOG_E(op_name, "The dimension of n [%ld] and bias [%ld] tensors must be the same", shape_out->GetDim(1),
                  shape_bias->GetDim(bias_dim - 1)),
          return ge::GRAPH_FAILED);
  }

  InferComplementedOutput(shape_x1_reshape_flag, shape_x2_reshape_flag, *shape_out);

  OPS_LOG_D(op_name, "end infershape.");
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeForMatMulV2(InferShapeContext *context) {
  OPS_ERR_IF(context == nullptr, OPS_REPORT_CUBE_INNER_ERR("MatMulV2", "context is null"), return ge::GRAPH_FAILED);
  return InferShapeForMatMul(context, true);
}

IMPL_OP_INFERSHAPE(DetectMatMul)
    .InferShape(InferShapeForMatMulV2);
}  // namespace gert
