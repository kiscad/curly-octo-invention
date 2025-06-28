/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_grouped_matmul_weight_quant_910_95_checker.h"

using namespace gmm;

aclnnStatus AclnnGroupedMatmulWeightQuant91095Checker::CheckTensorListDtype(const aclTensorList *tensorList,
                                                                            const DataType dtype) const
{
    if (tensorList != nullptr) {
        for (size_t i = 0; i < tensorList->Size(); i++) {
            const aclTensor *tensor = (*tensorList)[i];
            OP_CHECK_NULL(tensor, continue);
            OP_CHECK_DTYPE_NOT_MATCH(tensor, dtype, return ACLNN_ERR_PARAM_INVALID);
        }
    }
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmulWeightQuant91095Checker::CheckTensorListShape(const aclTensorList *tensorList,
                                                                            const std::string &tensorType) const
{
    // Check bias, antiquant scale, antiquant offset length, tensor's dims and shape under single weight condition
    if (tensorList == nullptr) {
        return ACLNN_SUCCESS;
    }

    uint64_t tensorSize = tensorList->Size();
    uint64_t weightGroupedSize = gmmParams_.weight->Size();
    // Check tensorList length matches weight.
    CHECK_COND(tensorSize == weightGroupedSize, ACLNN_ERR_PARAM_INVALID,
               "%s size[%lu] must be "
               "equal with weight size[%lu].",
               tensorType.c_str(), tensorSize, weightGroupedSize);

    auto tensor0Shape = (*tensorList)[0]->GetViewShape();
    auto w0Shape = (*gmmParams_.weight)[0]->GetViewShape();

    size_t tensorDimNum = tensor0Shape.GetDimNum();
    // Check tensor dimensions must be 2
    CHECK_COND(tensorDimNum == 2, ACLNN_ERR_PARAM_INVALID, "%s Dim must be 2, but now is [%zu].", tensorType.c_str(),
               tensorDimNum);

    // Check the first dimension, batch size must match the group size.
    uint64_t groupNum = w0Shape.GetDim(0);
    uint64_t batchSize = tensor0Shape.GetDim(0);
    CHECK_COND(batchSize == groupNum, ACLNN_ERR_PARAM_INVALID,
               "%s batch size[%lu] should be euqal "
               "with groupList length[%lu].",
               tensorType.c_str(), batchSize, groupNum);

    // Check tensor’s Ndim must match weight’s Ndim.
    uint64_t weightNDimIdx = w0Shape.GetDimNum() - 1;
    int64_t weightNDimValue = w0Shape.GetDim(weightNDimIdx);
    int64_t tensorNDimValue = tensor0Shape.GetDim(tensorDimNum - 1);
    CHECK_COND(tensorNDimValue == weightNDimValue, ACLNN_ERR_PARAM_INVALID,
               "NDim[%ld] of %s should be equal with NDim[%ld] of weight.", tensorNDimValue, tensorType.c_str(),
               weightNDimValue);

    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmulWeightQuant91095Checker::CheckGmmQuantParamsEmpty() const
{
    CHECK_RET(gmmParams_.scaleOptional == nullptr, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(gmmParams_.offsetOptional == nullptr, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(gmmParams_.perTokenScaleOptional == nullptr, ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmulWeightQuant91095Checker::CheckWeightFormatAndShape(const DataType &weightDtype) const
{
    // check single weight format and shape
    if (weightDtype == DataType::DT_INT8) {
        CHECK_COND(!op::IsPrivateFormat((*gmmParams_.weight)[0]->GetStorageFormat()), ACLNN_ERR_PARAM_INVALID,
                   "The format of weight %s is invalid. It should only be ND when weight dtype is int8.",
                   op::ToString((*gmmParams_.weight)[0]->GetStorageFormat()).GetString());
    }

    size_t weightDimNum = (*gmmParams_.weight)[0]->GetViewShape().GetDimNum();
    CHECK_COND(weightDimNum == SPLIT_M_SINGLE_WEIGHT_DIM, ACLNN_ERR_PARAM_INVALID,
               "The weight dim num should be [%lu] in this case, but now is [%lu].", SPLIT_M_SINGLE_WEIGHT_DIM,
               weightDimNum);

    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmulWeightQuant91095Checker::CheckTransposeStatus(const DataType &weightDtype) const
{
    CHECK_COND(!gmmParams_.transposeX, ACLNN_ERR_PARAM_INVALID, "In weight quant case, x must not be transposed.");

    if (weightDtype == DataType::DT_INT8) {
        CHECK_COND(gmmParams_.transposeWeight, ACLNN_ERR_PARAM_INVALID,
                   "In weight quant case, when weight dtype is int8, weight must be transposed.");
    }
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmulWeightQuant91095Checker::CheckNKValue() const
{
    auto w0Shape = (*gmmParams_.weight)[0]->GetViewShape();
    auto weightNIdx = w0Shape.GetDimNum() - 1;
    auto weightKIdx = w0Shape.GetDimNum() - 2;
    auto weightNDim = w0Shape.GetDim(weightNIdx);
    auto weightKDim = w0Shape.GetDim(weightKIdx);

    CHECK_COND(weightNDim > 0 && weightNDim <= N_K_MAX_VALUE_WEIGHT_QUANT, ACLNN_ERR_PARAM_INVALID,
               "The n dim value should be positive and not larger than [%ld], but the actual value is [%ld].",
               N_K_MAX_VALUE_WEIGHT_QUANT, weightNDim);
    CHECK_COND(weightKDim > 0 && weightKDim <= N_K_MAX_VALUE_WEIGHT_QUANT, ACLNN_ERR_PARAM_INVALID,
               "The k dim value should be positive and not larger than [%ld], but the actual value is [%ld].",
               N_K_MAX_VALUE_WEIGHT_QUANT, weightKDim);
    CHECK_COND((weightNDim % N_K_ALIGN_VALUE_WEIGHT_QUANT == 0) && (weightKDim % N_K_ALIGN_VALUE_WEIGHT_QUANT == 0),
               ACLNN_ERR_PARAM_INVALID,
               "The value of dim n, k should be an integer multiple of [%ld], but actual n is [%ld], k is [%ld].",
               N_K_ALIGN_VALUE_WEIGHT_QUANT, weightNDim, weightKDim);

    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmulWeightQuant91095Checker::CheckBiasDtype(const DataType &xDtype) const
{
    if (gmmParams_.biasOptional != nullptr) {
        DataType biasDtype = (*gmmParams_.biasOptional)[0]->GetDataType();
        if (xDtype == DataType::DT_BF16) {
            CHECK_COND(
                biasDtype == DataType::DT_BF16 || biasDtype == DataType::DT_FLOAT, ACLNN_ERR_PARAM_INVALID,
                "When xDtype is bfloat16, the bias dtype should be bfloat16 or float32, but the actual dtype is [%s].",
                op::ToString(biasDtype).GetString());
        } else if (xDtype == DataType::DT_FLOAT16) {
            CHECK_COND(biasDtype == DataType::DT_FLOAT16, ACLNN_ERR_PARAM_INVALID,
                       "When xDtype is float16, the bias dtype should be float16, but the actual dtype is [%s].",
                       op::ToString(biasDtype).GetString());
        }
    }

    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmulWeightQuant91095Checker::CheckAntiQuantDtype(const DataType &xDtype) const
{
    CHECK_COND(CheckTensorListDtype(gmmParams_.antiquantScaleOptional, xDtype) == ACLNN_SUCCESS,
               ACLNN_ERR_PARAM_INVALID, "AntiquantScale dtype does not match with x dtype [%s].",
               op::ToString(xDtype).GetString());

    CHECK_COND(CheckTensorListDtype(gmmParams_.antiquantOffsetOptional, xDtype) == ACLNN_SUCCESS,
               ACLNN_ERR_PARAM_INVALID, "AntiquantOffset dtype does not match with x dtype [%s].",
               op::ToString(xDtype).GetString());

    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmulWeightQuant91095Checker::CheckAntiQuantShape() const
{
    CHECK_COND(CheckTensorListShape(gmmParams_.antiquantScaleOptional, "antiquantScale") == ACLNN_SUCCESS,
               ACLNN_ERR_PARAM_INVALID, "Invalid antiquantScale");
    CHECK_COND(CheckTensorListShape(gmmParams_.antiquantOffsetOptional, "antiquantOffset") == ACLNN_SUCCESS,
               ACLNN_ERR_PARAM_INVALID, "Invalid antiquantOffset");
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmulWeightQuant91095Checker::CheckGroupedMatmulWeightQuant91095() const
{
    DataType xDtype = gmmParams_.xDtype;
    DataType weightDtype = (*gmmParams_.weight)[0]->GetDataType();

    CHECK_COND(gmmParams_.groupType == SPLIT_M, ACLNN_ERR_PARAM_INVALID,
               "Weight quant cases only support groupType 0 (split M), but the actual groupType is [%ld].",
               gmmParams_.groupType);

    CHECK_COND(gmmParams_.antiquantScaleOptional != nullptr, ACLNN_ERR_PARAM_NULLPTR,
               "AntiquantScale must not be nullptr in antiquant, but now is nullptr.");

    CHECK_COND(gmmParams_.x->Size() == 1 && gmmParams_.weight->Size() == 1 && gmmParams_.y->Size() == 1,
               ACLNN_ERR_PARAM_INVALID,
               "In weight quant case, the size of x, weight and y should all be 1, but the actual sizes are [%zu], "
               "[%zu] and [%zu].",
               gmmParams_.x->Size(), gmmParams_.weight->Size(), gmmParams_.y->Size());

    CHECK_COND((xDtype == DataType::DT_BF16 || xDtype == DataType::DT_FLOAT16) && (weightDtype == DataType::DT_INT8),
               ACLNN_ERR_PARAM_INVALID, "Weight quant case with x dtype [%s] and weight dtype [%s] is not supported.",
               op::ToString(xDtype).GetString(), op::ToString(weightDtype).GetString());

    CHECK_COND(CheckGmmQuantParamsEmpty() == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID,
               "Detected antiquant, but quant inputs are not empty!");

    CHECK_RET(CheckWeightFormatAndShape(weightDtype) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckTransposeStatus(weightDtype) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckNKValue() == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);

    CHECK_RET(CheckBiasDtype(xDtype) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckAntiQuantDtype(xDtype) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckAntiQuantShape() == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}