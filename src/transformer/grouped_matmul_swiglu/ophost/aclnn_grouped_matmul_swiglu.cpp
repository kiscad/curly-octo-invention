/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <dlfcn.h>
#include <new>
#include "aclnn_kernels/transdata.h"
#include "grouped_matmul_swiglu.h"
#include "aclnn_kernels/contiguous.h"
#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"
#include "aclnn_grouped_matmul_swiglu.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static constexpr int64_t X_Y_SEPARATED = 0;  // x,y no split
static constexpr int64_t Y_SEPARATED = 1;   // x split
static constexpr int64_t X_SEPARATED = 2;   // y split
static constexpr int64_t NO_SEPARATED = 3;  // x,y split
static constexpr int64_t MAX_GROUP_LIST_SIZE_ARRAY = 128;
static constexpr int64_t MAX_GROUP_LIST_SIZE_TENSOR = 1024;
static constexpr int64_t NO_SPLIT = -1;
static constexpr int64_t SPLIT_M = 0;
static constexpr int64_t SPLIT_K = 2;
static constexpr int64_t SPLIT_N = 1;
static constexpr int64_t MAX_INNER_AXIS = 65535;
static constexpr size_t MAX_FM_DIM = 6;
static constexpr size_t MIN_FM_DIM = 2;
static constexpr size_t SEPARATED_WEIGHT_DIM = 2;
static constexpr size_t SPLIT_M_SINGLE_WEIGHT_DIM = 3;
static constexpr size_t SPLIT_K_SINGLE_WEIGHT_DIM = 2;
static constexpr int64_t END_ACT_TYPE_ENUM = 6;

aclnnStatus aclnnGroupedMatmulSwigluGetWorkspaceSize(const aclTensor *x, 
                                                     const aclTensor *weight, 
                                                     const aclTensor *perChannelScale,
                                                     const aclTensor *perTokenScale, 
                                                     const aclTensor *groupList,  
                                                     aclTensor *quantOutput, 
                                                     aclTensor *quantScaleOutput, 
                                                     uint64_t *workspaceSize,
                                                     aclOpExecutor **executor) {
  OP_CHECK_COMM_INPUT(workspaceSize, executor);
  // Standard syntax, Check parameters.
  L2_DFX_PHASE_1(aclnnGroupedMatmulSwiglu,
                 DFX_IN(x, weight, perChannelScale, perTokenScale, groupList),
                 DFX_OUT(quantOutput, quantScaleOutput));
  auto uniqueExecutor = CREATE_EXECUTOR();  // fixed written style, create OpExecutor
  aclOpExecutor *executorPtr = uniqueExecutor.get();
  CHECK_RET(executorPtr != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
  auto ret_0 = l0op::GroupedMatmulSwiglu(x, weight, perChannelScale, perTokenScale, groupList, executorPtr);
  CHECK_RET(ret_0 != std::tuple(nullptr, nullptr), ACLNN_ERR_INNER_NULLPTR);
  auto out0 = std::get<0>(ret_0);
  auto ret_1 = l0op::ViewCopy(out0, quantOutput, uniqueExecutor.get());
  CHECK_RET(ret_1 != nullptr, ACLNN_ERR_INNER_NULLPTR);
  auto out1 = std::get<1>(ret_0);
  auto ret_2 = l0op::ViewCopy(out1, quantScaleOutput, uniqueExecutor.get());
  CHECK_RET(ret_2 != nullptr, ACLNN_ERR_INNER_NULLPTR);
  *workspaceSize = uniqueExecutor->GetWorkspaceSize();
  uniqueExecutor.ReleaseTo(executor);
  return ACLNN_SUCCESS;
}

aclnnStatus aclnnGroupedMatmulSwiglu(void *workspace, 
                                     uint64_t workspaceSize, 
                                     aclOpExecutor *executor,
                                     aclrtStream stream) {
  L2_DFX_PHASE_2(aclnnGroupedMatmulSwiglu);
  CHECK_COND(CommonOpExecutorRun(workspace, workspaceSize, executor, stream) == ACLNN_SUCCESS, ACLNN_ERR_INNER,
             "This is an error in GMM launch aicore");
  return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif