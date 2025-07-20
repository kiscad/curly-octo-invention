/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_matmul_proto_weight_quant_checker.cpp
 * \brief
 */
#include "grouped_matmul_proto_weight_quant_checker.h"

#include "grouped_matmul_proto_common_util.h"

using namespace ge;
namespace ops {
static const std::unordered_set<DataType> X_TYPE_SUPPORT_SET = {ge::DT_FLOAT16, ge::DT_BF16};
static const std::unordered_set<DataType> WEIGHT_TYPE_SUPPORT_SET = {ge::DT_INT8};
static const std::map<DataType, std::unordered_set<DataType>> BIAS_TYPE_SUPPORT_MAP = {
    {ge::DT_FLOAT16, {ge::DT_FLOAT16}}, {ge::DT_BF16, {ge::DT_BF16, ge::DT_FLOAT}}};

static bool inline IsNonEmpty(const gert::Shape *shape)
{
    return (shape != nullptr && !(shape->GetDimNum() == 1 && shape->GetDim(0) == 0));
}

graphStatus GroupedMatmulWeightQuantChecker::GetXAndWeightDimValue(const gert::InferShapeContext *context,
                                                                   const GMMAttrs &gmmAttrs)
{
    auto xShape = context->GetDynamicInputShape(GMM_INDEX_IN_X, 0);
    auto weightShape = context->GetDynamicInputShape(GMM_INDEX_IN_WEIGHT, 0);
    OPS_CHECK(!(IsNonEmpty(xShape) && IsNonEmpty(weightShape)),
              OPS_LOG_E(context->GetNodeName(), "The 1st tensor of tensor list x and weight cannot be empty."),
              return GRAPH_FAILED);

    xdimNum_ = xShape->GetDimNum();
    weightdimNum_ = weightShape->GetDimNum();
    OPS_CHECK(xdimNum_ < GMM_MIN_FM_DIM,
              OPS_LOG_E(context->GetNodeName(),
                        "The dim num of x's 1st tensor should be greater than 1, but it is [%zu].", xdimNum_),
              return GRAPH_FAILED);
    OPS_CHECK(weightdimNum_ < GMM_MIN_WEIGHT_DIM,
              OPS_LOG_E(context->GetNodeName(),
                        "The dim num of weight's 1st tensor should be greater than 1, but it is [%zu].", weightdimNum_),
              return GRAPH_FAILED);

    xMDim_ = gmmAttrs.transposeX ? xShape->GetDim(xdimNum_ - 1) : xShape->GetDim(xdimNum_ - PENULTIMATE_DIM);
    xKDim_ = gmmAttrs.transposeX ? xShape->GetDim(xdimNum_ - PENULTIMATE_DIM) : xShape->GetDim(xdimNum_ - 1);
    weightKDim_ = gmmAttrs.transposeWeight ? weightShape->GetDim(weightdimNum_ - 1)
                                           : weightShape->GetDim(weightdimNum_ - PENULTIMATE_DIM);
    weightNDim_ = gmmAttrs.transposeWeight ? weightShape->GetDim(weightdimNum_ - PENULTIMATE_DIM)
                                           : weightShape->GetDim(weightdimNum_ - 1);
    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulWeightQuantChecker::CheckShapeForXAndWeight(const gert::InferShapeContext *context,
                                                                     const GMMAttrs &gmmAttrs) const
{
    OPS_CHECK(
        xKDim_ != weightKDim_,
        OPS_LOG_E(context->GetNodeName(),
                  "The k dim of x should be equal to the k dim of weight, but x's k is [%ld] and weight's k is [%ld].",
                  xKDim_, weightKDim_),
        return GRAPH_FAILED);

    OPS_CHECK(!(weightNDim_ > 0 && weightNDim_ <= GMM_MAX_INNER_AXIS),
              OPS_LOG_E(context->GetNodeName(),
                        "The n dim value should be positive and not larger than [%ld], but the actual value is [%ld].",
                        GMM_MAX_INNER_AXIS, weightNDim_),
              return GRAPH_FAILED);

    OPS_CHECK(!(weightKDim_ > 0 && weightKDim_ <= GMM_MAX_INNER_AXIS),
              OPS_LOG_E(context->GetNodeName(),
                        "The k dim value should be positive and not larger than [%ld], but the actual value is [%ld].",
                        GMM_MAX_INNER_AXIS, weightKDim_),
              return GRAPH_FAILED);

    OPS_CHECK(
        !((weightNDim_ % GMM_N_K_ALIGN_VALUE_WEIGHT_QUANT == 0) &&
          (weightKDim_ % GMM_N_K_ALIGN_VALUE_WEIGHT_QUANT == 0)),
        OPS_LOG_E(context->GetNodeName(),
                  "The value of dim n, k should be an integer multiple of [%ld], but actual n is [%ld], k is [%ld].",
                  GMM_N_K_ALIGN_VALUE_WEIGHT_QUANT, weightNDim_, weightKDim_),
        return GRAPH_FAILED);

    auto weightShape = context->GetDynamicInputShape(GMM_INDEX_IN_WEIGHT, 0);
    if (gmmAttrs.groupType == GMM_SPLIT_M) {
        OPS_CHECK(xdimNum_ != 2 || weightdimNum_ != 3,
                  OPS_LOG_E(context->GetNodeName(),
                            "When split m, x dim num should be 2, weight dim num should be 3, "
                            "but the actual x dim num is [%zu], actual weight dim num is [%zu].",
                            xdimNum_, weightdimNum_),
                  return GRAPH_FAILED);
        OPS_CHECK(
            weightShape->GetDim(0) != groupNum_,
            OPS_LOG_E(
                context->GetNodeName(),
                "When split m, 1st dim value of weight should be g, which is [%ld], but the actual value is [%ld].",
                groupNum_, weightShape->GetDim(0)),
            return GRAPH_FAILED);
    }

    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulWeightQuantChecker::CheckScenarioValidForShape(const gert::InferShapeContext *context,
                                                                        const GMMAttrs &gmmAttrs) const
{
    // only support for single/single/single Scenario
    auto xSecondTensorShape = context->GetDynamicInputShape(GMM_INDEX_IN_X, 1);
    auto weightSecondTensorShape = context->GetDynamicInputShape(GMM_INDEX_IN_WEIGHT, 1);
    OPS_CHECK(
        IsNonEmpty(xSecondTensorShape),
        OPS_LOG_E(
            context->GetNodeName(),
            "Only support single/single/single scenario for now, but the second tensor of tensor list x is not empty."),
        return GRAPH_FAILED);
    OPS_CHECK(IsNonEmpty(weightSecondTensorShape),
              OPS_LOG_E(context->GetNodeName(),
                        "Only support single/single/single scenario for now, but the second tensor of tensor list "
                        "weight is not empty."),
              return GRAPH_FAILED);

    // check split item value valid
    OPS_CHECK(gmmAttrs.splitItem != GMM_X_SEPARATED && gmmAttrs.splitItem != GMM_NO_SEPARATED,
              OPS_LOG_E(context->GetNodeName(), "Invalid splitItem, which can only be one of 2 or 3, but it is [%ld].",
                        gmmAttrs.splitItem),
              return GRAPH_FAILED);
    OPS_CHECK(gmmAttrs.groupType != GMM_SPLIT_M,
              OPS_LOG_E(context->GetNodeName(), "Invalid groupType, which can only be 0, but it is [%ld].",
                        gmmAttrs.groupType),
              return GRAPH_FAILED);
    // check activation is null
    OPS_CHECK(gmmAttrs.activeType != static_cast<int64_t>(GMMActType::GMM_ACT_TYPE_NONE),
              OPS_LOG_E(context->GetNodeName(), "Activation function is not supported in weight quant mode now."),
              return GRAPH_FAILED);

    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulWeightQuantChecker::CheckShapeForGrouplist(const gert::InferShapeContext *context,
                                                                    const gert::Shape *groupListShape) const
{
    OPS_CHECK(groupListShape->GetDimNum() != 1,
              OPS_LOG_E(context->GetNodeName(),
                        "The groupList only support 1 dim num for now, but the actual dim num is [%zu].",
                        groupListShape->GetDimNum()),
              return GRAPH_FAILED);
    OPS_CHECK(groupListShape->GetDim(0) <= 0,
              OPS_LOG_E(context->GetNodeName(),
                        "The groupList 1st dim value should be greater than 0, but the actual value is [%ld].",
                        groupListShape->GetDim(0)),
              return GRAPH_FAILED);
    OPS_CHECK(groupListShape->GetDim(0) > GMM_MAX_GROUP_LIST_SIZE_TENSOR,
              OPS_LOG_E(context->GetNodeName(),
                        "Only support [%ld] groups at MAX for now, but the actual group number is [%ld].",
                        GMM_MAX_GROUP_LIST_SIZE_TENSOR, groupListShape->GetDim(0)),
              return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulWeightQuantChecker::CheckShapeForTensorList(const gert::InferShapeContext *context,
                                                                     size_t gmm_index,
                                                                     const std::string &tensorType) const
{
    auto tensorShape = context->GetDynamicInputShape(gmm_index, 0);
    if (IsNonEmpty(tensorShape)) {
        size_t tensorDimNum = tensorShape->GetDimNum();
        OPS_CHECK(tensorDimNum != 2,
                  OPS_LOG_E(context->GetNodeName(),
                            "When %s is not null, its dim should be 2, but the actual dim num is [%zu].",
                            tensorType.c_str(), tensorDimNum),
                  return GRAPH_FAILED);
        OPS_CHECK(
            tensorShape->GetDim(0) != groupNum_ || tensorShape->GetDim(1) != weightNDim_,
            OPS_LOG_E(context->GetNodeName(),
                      "The shape of %s should be (g, n), which is (%ld, %ld), but the actual shape is (%ld, %ld).",
                      tensorType.c_str(), groupNum_, weightNDim_, tensorShape->GetDim(0), tensorShape->GetDim(1)),
            return GRAPH_FAILED);
    }
    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulWeightQuantChecker::CheckShapeForWeightQuantParam(const gert::InferShapeContext *context) const
{
    auto scaleShape = context->GetDynamicInputShape(GMM_INDEX_IN_SCALE, 0);
    auto offsetShape = context->GetDynamicInputShape(GMM_INDEX_IN_OFFSET, 0);
    auto perTokenScaleShape = context->GetDynamicInputShape(GMM_INDEX_IN_PERTOKEN_SCALE, 0);
    auto antiquantScaleShape = context->GetDynamicInputShape(GMM_INDEX_IN_ANTIQUANT_SCALE, 0);
    OPS_CHECK(
        IsNonEmpty(scaleShape) || IsNonEmpty(offsetShape) || IsNonEmpty(perTokenScaleShape),
        OPS_LOG_E(context->GetNodeName(), "In weight quant case, scale, offset, and pertokenScale must be empty."),
        return GRAPH_FAILED);

    OPS_CHECK(!IsNonEmpty(antiquantScaleShape),
              OPS_LOG_E(context->GetNodeName(), "In weight quant case, antiquantScale must be not empty."),
              return GRAPH_FAILED);

    OPS_CHECK(CheckShapeForTensorList(context, GMM_INDEX_IN_ANTIQUANT_SCALE, "antiquantScale") != GRAPH_SUCCESS,
              OPS_LOG_E(context->GetNodeName(), "CheckShapeForAntiquantScale failed."), return GRAPH_FAILED);

    OPS_CHECK(CheckShapeForTensorList(context, GMM_INDEX_IN_ANTIQUANT_OFFSET, "antiquantOffset") != GRAPH_SUCCESS,
              OPS_LOG_E(context->GetNodeName(), "CheckShapeForAntiquantOffset failed."), return GRAPH_FAILED);

    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulWeightQuantChecker::CheckShapeValid(const gert::InferShapeContext *context,
                                                             const GMMAttrs &gmmAttrs)
{
    auto groupListShape = context->GetOptionalInputShape(GMM_INDEX_IN_GROUP_LIST);
    OPS_LOG_E_IF_NULL("groupListShape", groupListShape, return GRAPH_FAILED);
    OPS_CHECK(CheckShapeForGrouplist(context, groupListShape) != GRAPH_SUCCESS,
              OPS_LOG_E(context->GetNodeName(), "CheckShapeForGrouplist failed."), return GRAPH_FAILED);
    groupNum_ = groupListShape->GetDim(0);

    OPS_CHECK(CheckShapeForXAndWeight(context, gmmAttrs) != GRAPH_SUCCESS,
              OPS_LOG_E(context->GetNodeName(), "CheckShapeForXAndWeight failed."), return GRAPH_FAILED);

    OPS_CHECK(CheckShapeForTensorList(context, GMM_INDEX_IN_BIAS, "bias") != GRAPH_SUCCESS,
              OPS_LOG_E(context->GetNodeName(), "CheckShapeForBias failed."), return GRAPH_FAILED);

    OPS_CHECK(CheckShapeForWeightQuantParam(context) != GRAPH_SUCCESS,
              OPS_LOG_E(context->GetNodeName(), "CheckShapeForWeightQuantParam failed."), return GRAPH_FAILED);

    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulWeightQuantChecker::CheckFormatValid(const gert::InferShapeContext *context) const
{
    const auto xDesc = context->GetDynamicInputDesc(GMM_INDEX_IN_X, 0);
    OPS_LOG_E_IF_NULL("xDesc", xDesc, return GRAPH_FAILED);
    const auto xFormat = xDesc->GetOriginFormat();
    OPS_CHECK(xFormat == ge::FORMAT_FRACTAL_NZ, OPS_LOG_E(context->GetNodeName(), "Format of x does not support NZ."),
              return GRAPH_FAILED);

    const auto weightDesc = context->GetDynamicInputDesc(GMM_INDEX_IN_WEIGHT, 0);
    OPS_LOG_E_IF_NULL("weightDesc", weightDesc, return GRAPH_FAILED);
    const auto weightFormat = weightDesc->GetOriginFormat();
    OPS_CHECK(weightFormat != ge::FORMAT_ND && weightFormat != ge::FORMAT_NCL,
              OPS_LOG_E(context->GetNodeName(), "Format of weight only support ND or NCL, but given format is [%s].",
                        ge::TypeUtils::FormatToAscendString(weightFormat).GetString()),
              return GRAPH_FAILED);

    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulWeightQuantChecker::CheckShape(const gert::InferShapeContext *context,
                                                        const GroupedMatmulCommonUtil &commonUtil)
{
    if (xMDim_ < 0) {
        return GRAPH_SUCCESS;
    }

    OPS_CHECK(CheckScenarioValidForShape(context, commonUtil.attrsInfo) != GRAPH_SUCCESS,
              OPS_LOG_E(context->GetNodeName(), "CheckScenarioValidForShape failed."), return GRAPH_FAILED);
    OPS_CHECK(CheckShapeValid(context, commonUtil.attrsInfo) != GRAPH_SUCCESS,
              OPS_LOG_E(context->GetNodeName(), "CheckShapeValid failed."), return GRAPH_FAILED);
    OPS_CHECK(CheckFormatValid(context) != GRAPH_SUCCESS, OPS_LOG_E(context->GetNodeName(), "CheckFormatValid failed."),
              return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulWeightQuantChecker::UpdateShapeY(gert::InferShapeContext *context, size_t idxY,
                                                          std::vector<int64_t> &yDims) const
{
    gert::Shape *yShape = context->GetOutputShape(idxY);
    OPS_LOG_E_IF_NULL(context, yShape, return GRAPH_FAILED);
    yShape->SetDimNum(yDims.size());
    for (size_t dim = 0; dim < yDims.size(); ++dim) {
        yShape->SetDim(dim, yDims[dim]);
    }
    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulWeightQuantChecker::InferOutShape(gert::InferShapeContext *context) const
{
    std::vector<int64_t> yDims = {xMDim_, weightNDim_};
    OPS_CHECK(UpdateShapeY(context, GMM_INDEX_OUT_Y, yDims) != GRAPH_SUCCESS,
              OPS_LOG_E(context->GetNodeName(), "Failed to update y shape."), return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulWeightQuantChecker::CheckDtype(const gert::InferDataTypeContext *context) const
{
    auto xDtype = context->GetDynamicInputDataType(GMM_INDEX_IN_X, 0);
    auto weightDtype = context->GetDynamicInputDataType(GMM_INDEX_IN_WEIGHT, 0);
    // mandory param dtype check
    OPS_CHECK(X_TYPE_SUPPORT_SET.find(xDtype) == X_TYPE_SUPPORT_SET.end(),
              OPS_LOG_E(context->GetNodeName(), "Data type [%s] is not supported for x's 1st tensor.",
                        TypeUtils::DataTypeToAscendString(xDtype).GetString()),
              return GRAPH_FAILED);

    OPS_CHECK(WEIGHT_TYPE_SUPPORT_SET.find(weightDtype) == WEIGHT_TYPE_SUPPORT_SET.end(),
              OPS_LOG_E(context->GetNodeName(), "Data type [%s] is not supported for weight.",
                        TypeUtils::DataTypeToAscendString(weightDtype).GetString()),
              return GRAPH_FAILED);

    auto antiquantScaleDtype = context->GetDynamicInputDataType(GMM_INDEX_IN_ANTIQUANT_SCALE, 0);
    OPS_CHECK(antiquantScaleDtype != xDtype,
              OPS_LOG_E(context->GetNodeName(), "AntiquantScale datatype [%s] does not match xDtype [%s].",
                        ge::TypeUtils::DataTypeToAscendString(antiquantScaleDtype).GetString(),
                        ge::TypeUtils::DataTypeToAscendString(xDtype).GetString()),
              return GRAPH_FAILED);

    auto antiquantOffsetDtype = context->GetDynamicInputDataType(GMM_INDEX_IN_ANTIQUANT_OFFSET, 0);
    OPS_CHECK(antiquantOffsetDtype != xDtype,
              OPS_LOG_E(context->GetNodeName(), "AntiquantOffset datatype [%s] does not match xDtype [%s].",
                        ge::TypeUtils::DataTypeToAscendString(antiquantOffsetDtype).GetString(),
                        ge::TypeUtils::DataTypeToAscendString(xDtype).GetString()),
              return GRAPH_FAILED);

    OPS_CHECK(BIAS_TYPE_SUPPORT_MAP.find(xDtype) == BIAS_TYPE_SUPPORT_MAP.end(),
              OPS_LOG_E(context->GetNodeName(), "Cannot find bias dtype match with xDtype [%s].",
                        ge::TypeUtils::DataTypeToAscendString(xDtype).GetString()),
              return GRAPH_FAILED);
    auto biasDtype = context->GetDynamicInputDataType(GMM_INDEX_IN_BIAS, 0);
    OPS_CHECK(BIAS_TYPE_SUPPORT_MAP.at(xDtype).find(biasDtype) == BIAS_TYPE_SUPPORT_MAP.at(xDtype).end(),
              OPS_LOG_E(context->GetNodeName(), "Data type [%s] is not supported for bias, when xDtype is [%s].",
                        ge::TypeUtils::DataTypeToAscendString(biasDtype).GetString(),
                        ge::TypeUtils::DataTypeToAscendString(xDtype).GetString()),
              return GRAPH_FAILED);

    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulWeightQuantChecker::InferOutDtype(gert::InferDataTypeContext *context) const
{
    auto attrs = context->GetAttrs();
    OPS_LOG_E_IF_NULL(context, attrs, return ge::GRAPH_FAILED);
    const int64_t *outputDtype = attrs->GetInt(GMM_INDEX_ATTR_OUTPUT_DTYPE);
    DataType yDtype = context->GetDynamicInputDataType(GMM_INDEX_IN_X, 0);
    auto it = GMM_OUTPUT_DTYPE_MAP.find(*outputDtype);
    OPS_CHECK(it == GMM_OUTPUT_DTYPE_MAP.end(),
              OPS_LOG_E(context->GetNodeName(),
                        "The output dtype should be bfloat16 or float16 , but the actual output dtype is [%s].",
                        ge::TypeUtils::DataTypeToAscendString(yDtype).GetString()),
              return GRAPH_FAILED);
    yDtype = it->second;
    context->SetOutputDataType(GMM_INDEX_OUT_Y, yDtype);
    return GRAPH_SUCCESS;
}

}  // namespace ops