/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "grouped_matmul_swiglu.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(GroupedMatmulSwiglu);

const std::tuple<aclTensor*, aclTensor*> GroupedMatmulSwiglu(const aclTensor *x,
                                        const aclTensor *weight,
                                        const aclTensor *perChannelScale,
                                        const aclTensor *perTokenScale,
                                        const aclTensor *groupList,
                                        aclOpExecutor *executor) {
L0_DFX(GroupedMatmulSwiglu, x, weight, perChannelScale, perTokenScale, groupList);
if (x == nullptr) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x is nullptr.");
    return std::tuple(nullptr, nullptr);
}
uint64_t m = perTokenScale->GetViewShape().GetDim(0);
uint64_t n = perChannelScale->GetViewShape().GetDim(2);
gert::Shape outShape({m, n / 2});
gert::Shape scaleOutShape({m});
auto out = executor->AllocTensor(outShape, DataType::DT_INT8, ge::FORMAT_ND);
auto scaleOut = executor->AllocTensor(scaleOutShape, DataType::DT_FLOAT, ge::FORMAT_ND);
auto ret = INFER_SHAPE(GroupedMatmulSwiglu,
                    OP_INPUT(x, weight, perChannelScale, perTokenScale, groupList),
                    OP_OUTPUT(out, scaleOut));
if (ret != ACLNN_SUCCESS) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "InferShape failed.");
    return std::tuple(nullptr, nullptr);
}
ret = ADD_TO_LAUNCHER_LIST_AICORE(GroupedMatmulSwiglu,
                                OP_INPUT(x, weight, perChannelScale, perTokenScale, groupList),
                                OP_OUTPUT(out, scaleOut));
if (ret != ACLNN_SUCCESS) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ADD_TO_LAUNCHER_LIST_AICORE failed.");
    return std::tuple(nullptr, nullptr);
}
return std::tie(out, scaleOut);
}

}  // namespace l0op
 