/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

#include "matmul_stress_detect.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(DetectMatMul);

static const aclTensor *DetectMatMulCommon(const aclTensor *x1, const aclTensor *x2, const aclTensor *bias,
                                                 const op::DataType output_dtype, const op::Format output_format,
                                                 const op::Format output_ori_format, const bool transposeX1,
                                                 const bool transposeX2, const bool offsetX, const bool enableHf32,
                                                 aclOpExecutor *executor) {
  const aclTensor *offsetW = nullptr;
  L0_DFX(DetectMatMulCommon, x1, x2, transposeX1, transposeX2, offsetX, enableHf32);
  auto mm_out = executor->AllocTensor(output_dtype, output_format, output_ori_format);
  auto ret = INFER_SHAPE(DetectMatMul, OP_INPUT(x1, x2, bias, offsetW), OP_OUTPUT(mm_out),
                         OP_ATTR(transposeX1, transposeX2, offsetX, enableHf32));
  if (ret != ACLNN_SUCCESS) {
    OP_LOGE(ACLNN_ERR_INNER_INFERSHAPE_ERROR, "InferShape failed.");
    return nullptr;
  }
  uint32_t execMode = enableHf32 ? static_cast<uint32_t>(OpExecMode::OP_EXEC_MODE_HF32) : 0U;
  ret = ADD_TO_LAUNCHER_LIST_AICORE(DetectMatMul, OP_INPUT(x1, x2, bias, offsetW), OP_OUTPUT(mm_out),
                                    OP_ATTR(transposeX1, transposeX2, offsetX, enableHf32), OP_MODE(execMode));
  OP_LOGD("ADD_TO_LAUNCHER_LIST_AICORE ret: %u", ret);
  OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(ret != ACLNN_SUCCESS, return nullptr, "Add to launcher list aicore failed.");
  return mm_out;
}

const aclTensor *DetectMatMulNd(const aclTensor *x1, const aclTensor *x2, const aclTensor *bias,
                                    const bool transposeX1, const bool transposeX2, const bool offsetX,
                                    const bool enableHf32, aclOpExecutor *executor) {
  L0_DFX(DetectMatMulNd);
  return DetectMatMulCommon(x1, x2, bias, x1->GetDataType(), Format::FORMAT_ND, Format::FORMAT_ND, transposeX1,
                                  transposeX2, offsetX, enableHf32, executor);
};
}  // namespace l0op
