/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_matmul_swiglu_quant_proto.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/ops_log.h"
#include "platform/platform_info.h"

using namespace ge;
namespace ops {

static ge::graphStatus InferShape4GroupedMatmulSwigluQuant(gert::InferShapeContext* context) {
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* weightShape = context->GetInputShape(1);
    int64_t m = xShape->GetDim(0);
    int64_t n = static_cast<int64_t>(weightShape->GetDim(1) * weightShape->GetDim(4) / 2);
    auto outShape = context->GetOutputShape(0);
    outShape->SetDimNum(2);
    outShape->SetDim(0, m);
    outShape->SetDim(1, n);
    auto outScaleShape = context->GetOutputShape(1);
    outScaleShape->SetDimNum(1);
    outScaleShape->SetDim(0, m);
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4GroupedMatmulSwigluQuant(gert::InferDataTypeContext* context) {
    context->SetOutputDataType(0, DataType::DT_INT8);
    context->SetOutputDataType(1, DataType::DT_FLOAT);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GroupedMatmulSwigluQuant)
    .InferShape(InferShape4GroupedMatmulSwigluQuant)
    .InferDataType(InferDataType4GroupedMatmulSwigluQuant);
}  // namespace ops
