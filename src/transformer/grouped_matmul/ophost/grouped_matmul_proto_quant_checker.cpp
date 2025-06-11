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
 * \file grouped_matmul_proto_quant_checker.cpp
 * \brief
 */
#include "grouped_matmul_proto_common_util.h"
#include "grouped_matmul_proto_quant_checker.h"

using namespace ge;
namespace ops {

static const std::unordered_set<DataType> X_TYPE_SUPPORT_SET = {ge::DT_INT8, ge::DT_FLOAT8_E4M3FN, ge::DT_FLOAT8_E5M2, ge::DT_HIFLOAT8};
static const std::unordered_set<DataType> WEIGHT_TYPE_SUPPORT_SET = {ge::DT_INT8, ge::DT_FLOAT8_E4M3FN,
                                                                     ge::DT_FLOAT8_E5M2, ge::DT_HIFLOAT8};
static const std::unordered_set<DataType> BIAS_TYPE_SUPPORT_SET = {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT,
                                                                   ge::DT_INT32};
static const std::unordered_set<DataType> SCALE_TYPE_SUPPORT_SET = {ge::DT_UINT64, ge::DT_INT64, ge::DT_FLOAT,
                                                                    ge::DT_BF16};
static const std::unordered_set<DataType> PERTOEKN_SCALE_TYPE_SUPPORT_SET = {ge::DT_FLOAT};

static bool inline IsNonEmpty(const gert::Shape *shape)
{
    return (shape != nullptr && !(shape->GetDimNum() == 1 && shape->GetDim(0) == 0));
}

graphStatus GroupedMatmulQuantChecker::GetXAndWeightDimValue(const gert::InferShapeContext *context,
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
              OPS_LOG_E(context->GetNodeName(), "The dim num of x's 1st tensor should be greater than 1, but it is \
[%zu].", xdimNum_), return GRAPH_FAILED);
    OPS_CHECK(weightdimNum_ < GMM_MIN_WEIGHT_DIM,
              OPS_LOG_E(context->GetNodeName(), "The dim num of weight's 1st tensor should be greater than 1, \
but it is [%zu].", weightdimNum_), return GRAPH_FAILED);
    xMDim_ = gmmAttrs.transposeX ? xShape->GetDim(xdimNum_ - 1) : xShape->GetDim(xdimNum_ - PENULTIMATE_DIM);
    xKDim_ = gmmAttrs.transposeX ? xShape->GetDim(xdimNum_ - PENULTIMATE_DIM) : xShape->GetDim(xdimNum_ - 1);
    weightKDim_ =
        gmmAttrs.transposeWeight ?
            weightShape->GetDim(weightdimNum_ - 1) : weightShape->GetDim(weightdimNum_ - PENULTIMATE_DIM);
    weightNDim_ =
        gmmAttrs.transposeWeight ?
            weightShape->GetDim(weightdimNum_ - PENULTIMATE_DIM) : weightShape->GetDim(weightdimNum_ - 1);
    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulQuantChecker::CheckDtypeValid(const gert::InferDataTypeContext *context)
{
    auto xDtype = context->GetDynamicInputDataType(GMM_INDEX_IN_X, 0);
    auto weightDtype = context->GetDynamicInputDataType(GMM_INDEX_IN_WEIGHT, 0);
    // mandory param dtype check
    OPS_CHECK(X_TYPE_SUPPORT_SET.find(xDtype) == X_TYPE_SUPPORT_SET.end(),
              OPS_LOG_E(context->GetNodeName(), "Data type [%s] is not supported for x's 1st tensor.",
              TypeUtils::DataTypeToAscendString(xDtype).GetString()), return GRAPH_FAILED);

    OPS_CHECK(
        WEIGHT_TYPE_SUPPORT_SET.find(weightDtype) == WEIGHT_TYPE_SUPPORT_SET.end(),
        OPS_LOG_E(context->GetNodeName(), "Data type [%s] is not supported for weight.",
        TypeUtils::DataTypeToAscendString(weightDtype).GetString()), return GRAPH_FAILED);
    if (xDtype == DataType::DT_INT8 || weightDtype == DataType::DT_INT8) {
        OPS_CHECK(!(xDtype == DataType::DT_INT8 && weightDtype == DataType::DT_INT8),
                  OPS_LOG_E(context->GetNodeName(),
                  "When data type of x is int8, data type of weight should also be int8, vice versa. But data type of \
x is [%s] and the data type of weight is [%s].",
                  TypeUtils::DataTypeToAscendString(xDtype).GetString(),
                  TypeUtils::DataTypeToAscendString(weightDtype).GetString()), return GRAPH_FAILED);
    }
    auto ScaleDtype = context->GetDynamicInputDataType(GMM_INDEX_IN_SCALE, 0);
    OPS_CHECK(
        SCALE_TYPE_SUPPORT_SET.find(ScaleDtype) == SCALE_TYPE_SUPPORT_SET.end(),
        OPS_LOG_E(context->GetNodeName(), "Data type [%s] is not supported for scale.",
        ge::TypeUtils::DataTypeToAscendString(ScaleDtype).GetString()), return GRAPH_FAILED);

    auto biasDtype = context->GetDynamicInputDataType(GMM_INDEX_IN_BIAS, 0);
    OPS_CHECK(BIAS_TYPE_SUPPORT_SET.find(biasDtype) == BIAS_TYPE_SUPPORT_SET.end(),
              OPS_LOG_E(context->GetNodeName(), "Data type [%s] is not supported for bias.",
              ge::TypeUtils::DataTypeToAscendString(biasDtype).GetString()), return GRAPH_FAILED);

    auto pertokenScaleDtype = context->GetDynamicInputDataType(GMM_INDEX_IN_PERTOKEN_SCALE, 0);
    if (pertokenScaleDtype != DT_UNDEFINED) {
        OPS_CHECK(PERTOEKN_SCALE_TYPE_SUPPORT_SET.find(pertokenScaleDtype) == PERTOEKN_SCALE_TYPE_SUPPORT_SET.end(),
                  OPS_LOG_E(context->GetNodeName(), "Data type [%s] is not supported for pertokenScale.",
                  ge::TypeUtils::DataTypeToAscendString(pertokenScaleDtype).GetString()), return GRAPH_FAILED);
    }
    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulQuantChecker::CheckNotZeroValueForNoneSplitAxis(const gert::InferShapeContext *context,
                                                                         const GMMAttrs &gmmAttrs)
{
    auto weightShape = context->GetDynamicInputShape(GMM_INDEX_IN_WEIGHT, 0);
    if (gmmAttrs.groupType == GMM_SPLIT_M) {
        auto eDimValue = weightShape->GetDim(0);
        OPS_CHECK(xKDim_ == 0 || eDimValue == 0 || weightNDim_ == 0,
                  OPS_LOG_E(context->GetNodeName(),
                            "Non split axis' dim value cannot be zero, but kDimValue is [%ld], eDimValue is [%ld], \
nDimValue is [%ld].", xKDim_, eDimValue, weightNDim_), return GRAPH_FAILED);
    } else {
        OPS_CHECK(xMDim_ == 0 || weightNDim_ == 0,
                  OPS_LOG_E(context->GetNodeName(),
                            "Non split axis' dim value cannot be zero but mDimValue is [%ld], nDimValue is [%ld].",
                            xMDim_, weightNDim_), return GRAPH_FAILED);
    }
    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulQuantChecker::CheckScenarioValidForShape(const gert::InferShapeContext *context,
                                                                  const GMMAttrs &gmmAttrs)
{
    // only support for single/single/single Scenario
    auto xSecondTensorShape = context->GetDynamicInputShape(GMM_INDEX_IN_X, 1);
    auto weightSecondTensorShape = context->GetDynamicInputShape(GMM_INDEX_IN_WEIGHT, 1);
    OPS_CHECK(IsNonEmpty(xSecondTensorShape),
              OPS_LOG_E(context->GetNodeName(), "Only support single/single/single scenario for now, but the second \
tensor of tensor list x is not empty."), return GRAPH_FAILED);
    OPS_CHECK(IsNonEmpty(weightSecondTensorShape),
              OPS_LOG_E(context->GetNodeName(), "Only support single/single/single scenario for now, but the second \
tensor of tensor list weight is not empty."), return GRAPH_FAILED);
    // check split item value valid
    OPS_CHECK(gmmAttrs.splitItem != GMM_X_SEPARATED && gmmAttrs.splitItem != GMM_NO_SEPARATED,
              OPS_LOG_E(context->GetNodeName(), "Invalid splitItem, which can only be one of 2/3, but it is [%ld].",
                        gmmAttrs.splitItem), return GRAPH_FAILED);
    OPS_CHECK(gmmAttrs.groupType != GMM_SPLIT_M && gmmAttrs.groupType != GMM_SPLIT_K,
              OPS_LOG_E(context->GetNodeName(), "Invalid groupType, which can only be one of 0/2, but it is [%ld].",
                        gmmAttrs.groupType), return GRAPH_FAILED);
    // check activation is null
    OPS_CHECK(gmmAttrs.activeType != static_cast<int64_t>(GMMActType::GMM_ACT_TYPE_NONE),
              OPS_LOG_E(context->GetNodeName(), "Activation function is not supported in quant mode now."),
              return GRAPH_FAILED);
    // non split axis cannot be empty tensor
    OPS_CHECK(CheckNotZeroValueForNoneSplitAxis(context, gmmAttrs) != GRAPH_SUCCESS,
              OPS_LOG_E(context->GetNodeName(), "CheckNotZeroValueForNoneSplitAxis Failed."), return GRAPH_FAILED);

    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulQuantChecker::CheckFormatValid(const gert::InferShapeContext *context)
{
    const auto xDesc = context->GetDynamicInputDesc(GMM_INDEX_IN_X, 0);
    OPS_LOG_E_IF_NULL("xDesc", xDesc, return ge::GRAPH_FAILED);
    const auto xFormat = xDesc->GetOriginFormat();
    OPS_CHECK(xFormat != ge::FORMAT_ND && xFormat != ge::FORMAT_NCL,
              OPS_LOG_E(context->GetNodeName(), "Format of x only support ND or NCL for now, but now is [%s].",
                        ge::TypeUtils::FormatToAscendString(xFormat).GetString()), return GRAPH_FAILED);
    const auto weightDesc = context->GetDynamicInputDesc(GMM_INDEX_IN_WEIGHT, 0);
    OPS_LOG_E_IF_NULL("weightDesc", weightDesc, return ge::GRAPH_FAILED);
    const auto weightFormat = weightDesc->GetOriginFormat();
    OPS_CHECK(weightFormat != ge::FORMAT_ND && weightFormat != ge::FORMAT_NCL,
              OPS_LOG_E(context->GetNodeName(), "Format of weight only support ND or NCL for now, but now is [%s].",
                        ge::TypeUtils::FormatToAscendString(weightFormat).GetString()), return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulQuantChecker::CheckShapeForBias(const gert::InferShapeContext *context)
{
    auto biasShape = context->GetDynamicInputShape(GMM_INDEX_IN_BIAS, 0);
    if (IsNonEmpty(biasShape)) {
        size_t biasDimNum = biasShape->GetDimNum();
        OPS_CHECK(biasDimNum != 2,
                  OPS_LOG_E(context->GetNodeName(),
                            "When bias is not null, its dim should be 2, but the actual is [%zu].", biasDimNum),
                  return GRAPH_FAILED);
        OPS_CHECK(
            biasShape->GetDim(0) != groupNum_ || biasShape->GetDim(1) != static_cast<int64_t>(weightNDim_),
            OPS_LOG_E(context->GetNodeName(),
                      "The shape of bias should be (g, n), which is ([%ld], [%ld]), but the actual is ([%ld], [%ld]).",
                      groupNum_, weightNDim_, biasShape->GetDim(0), biasShape->GetDim(1)),
            return GRAPH_FAILED);
    }
    return GRAPH_SUCCESS;
}

bool GroupedMatmulQuantChecker::IsDoubleScaleScenario(const gert::Shape *scaleShape,
                                                      const gert::Shape *perTokenScaleShape)
{   // pertoken dim num support 2 or 1 for now
    if (perTokenScaleShape->GetDimNum() != 2 && perTokenScaleShape->GetDimNum() != 1) {
        return false;
    }
    bool IsScaleMatchedDoubleScale = false;
    bool IsPertokenScaleMatchedDoubleScale = false;
    if (scaleShape->GetDimNum() == 2) { // dim num 2 with shape (e, 1)
        IsScaleMatchedDoubleScale =
            (scaleShape->GetDim(0) == groupNum_) && (scaleShape->GetDim(1) == 1);
    } else {
        IsScaleMatchedDoubleScale  = scaleShape->GetDim(0) == groupNum_;
    }

    if (perTokenScaleShape->GetDimNum() == 2) { // dim num 2 with shape (e, 1)
        IsPertokenScaleMatchedDoubleScale =
            (perTokenScaleShape->GetDim(0) == groupNum_) && (perTokenScaleShape->GetDim(1) == 1);
    } else {
        IsPertokenScaleMatchedDoubleScale  = perTokenScaleShape->GetDim(0) == groupNum_;
    }
    return IsScaleMatchedDoubleScale && IsPertokenScaleMatchedDoubleScale;
}

graphStatus GroupedMatmulQuantChecker::CheckShapeForQuantParam(const gert::InferShapeContext *context,
                                                               const GMMAttrs &gmmAttrs)
{
    auto scaleShape = context->GetDynamicInputShape(GMM_INDEX_IN_SCALE, 0);
    auto perTokenScaleShape = context->GetDynamicInputShape(GMM_INDEX_IN_PERTOKEN_SCALE, 0);
    OPS_CHECK(!IsNonEmpty(scaleShape),
              OPS_LOG_E(context->GetNodeName(), "The 1st tensor of tensor list scale cannot be empty."),
              return GRAPH_FAILED);
    OPS_CHECK(scaleShape->GetDimNum() != 2 && scaleShape->GetDimNum() != 1,
              OPS_LOG_E(context->GetNodeName(), "The dim num of scale should be 1 or 2, but the actual is [%zu].",
                        scaleShape->GetDimNum()), return GRAPH_FAILED);
    if (scaleShape->GetDimNum() == 1) {
        OPS_CHECK(
            scaleShape->GetDim(0) != groupNum_,
            OPS_LOG_E(context->GetNodeName(),
                      "The 1st dim value of scale should be g[%ld], but the actual 1st dim value is [%ld].",
                      groupNum_, scaleShape->GetDim(0)), return GRAPH_FAILED);
    } else {
        OPS_CHECK(
            scaleShape->GetDim(0) != groupNum_ && (scaleShape->GetDim(1) != 1 || scaleShape->GetDim(1) != weightNDim_),
            OPS_LOG_E(context->GetNodeName(),
                      "The 1st dim value of scale should be g[%ld] and 2nd dim value of scale should be 1 or n[%ld] \
, but the actual 1st dim value is [%ld], and the 2nd dim value is [%ld].",
                      groupNum_, weightNDim_, scaleShape->GetDim(0), scaleShape->GetDim(1)), return GRAPH_FAILED);
    }

    if (IsNonEmpty(perTokenScaleShape)) {
        if (IsDoubleScaleScenario(scaleShape, perTokenScaleShape)) {
            return GRAPH_SUCCESS;
        }
        if (gmmAttrs.groupType == GMM_SPLIT_M) {
            OPS_CHECK(perTokenScaleShape->GetDimNum() != 1,
                      OPS_LOG_E(context->GetNodeName(),
                                "The dim num of perTokenScaleShape should be 1 when split m, but the actual is [%zu].",
                                perTokenScaleShape->GetDimNum()), return GRAPH_FAILED);
            OPS_CHECK(perTokenScaleShape->GetDim(0) != xMDim_, OPS_LOG_E(context->GetNodeName(),
                      "The 1st dim value of perTokenScaleShape should be m when split m, but the actual is [%ld] \
and m dim value is [%ld].", perTokenScaleShape->GetDim(0), xMDim_), return GRAPH_FAILED);
        } else {
            OPS_CHECK(perTokenScaleShape->GetDimNum() != 2,
                      OPS_LOG_E(context->GetNodeName(),
                                "The dim num of perTokenScaleShape should be 2 when split k, but the actual is [%zu].",
                                perTokenScaleShape->GetDimNum()), return GRAPH_FAILED);
            OPS_CHECK(perTokenScaleShape->GetDim(0) != groupNum_ && perTokenScaleShape->GetDim(1) != xMDim_,
                      OPS_LOG_E(context->GetNodeName(),
                                "The 1st dim value of perTokenScaleShape should be g[%ld] when split k and the 2nd dim \
value of it should be m[%ld], but the actual 1st dim value is [%ld] and 2nd dim value is [%ld].",
                                groupNum_, xMDim_, perTokenScaleShape->GetDim(0), perTokenScaleShape->GetDim(1)),
                      return GRAPH_FAILED);
        }
    }
    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulQuantChecker::CheckShapeForGrouplist(const gert::InferShapeContext *context,
                                                              const gert::Shape *groupListShape)
{
    OPS_CHECK(groupListShape->GetDimNum() != 1,
              OPS_LOG_E(context->GetNodeName(),
                        "The groupList only support 1 dim num for now, but the actual is [%zu].",
                        groupListShape->GetDimNum()),
              return GRAPH_FAILED);
    OPS_CHECK(groupListShape->GetDim(0) <= 0,
              OPS_LOG_E(context->GetNodeName(),
                        "The groupList 1st dim value should be greater than 0, but the actual is [%ld].",
                        groupListShape->GetDim(0)),
              return GRAPH_FAILED);
    OPS_CHECK(groupListShape->GetDim(0) > 1024,
              OPS_LOG_E(context->GetNodeName(),
                        "Only support 1024 groups at MAX for now, but the actual group number is [%ld].",
                        groupListShape->GetDim(0)),
              return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulQuantChecker::CheckShapeValid(const gert::InferShapeContext *context,
                                                       const GMMAttrs &gmmAttrs)
{
    auto weightShape = context->GetDynamicInputShape(GMM_INDEX_IN_WEIGHT, 0);
    auto groupListShape = context->GetOptionalInputShape(GMM_INDEX_IN_GROUP_LIST);
    OPS_LOG_E_IF_NULL("groupListShape", groupListShape, return ge::GRAPH_FAILED);
    OPS_CHECK(xKDim_ != weightKDim_, OPS_LOG_E(context->GetNodeName(),
              "The k dim of x should be equal to the k dim of weight, but x's k is [%ld] and weight's k is [%ld].",
              xKDim_, weightKDim_), return GRAPH_FAILED);
    groupNum_ = groupListShape->GetDim(0);
    OPS_CHECK(CheckShapeForGrouplist(context, groupListShape) != GRAPH_SUCCESS,
              OPS_LOG_E(context->GetNodeName(), "CheckShapeForQuantParam failed."), return GRAPH_FAILED);
    if (gmmAttrs.groupType == GMM_SPLIT_M) {
        OPS_CHECK(xdimNum_ != 2 && weightdimNum_ != 3,
                  OPS_LOG_E(context->GetNodeName(),
                            "When split m, x dim num should be 2, weight dim num should be 3, y dim num should be 2 \
but the actual x dim num is [%zu], actual weight dim num is [%zu].",
                            xdimNum_, weightdimNum_), return GRAPH_FAILED);
        OPS_CHECK(
            weightShape->GetDim(0) != groupNum_,
            OPS_LOG_E(context->GetNodeName(),
                      "When split m, 1st dim value of weight should be g, which is [%ld], but actual value is [%ld].",
                      groupNum_, weightShape->GetDim(0)), return GRAPH_FAILED);
    } else {
        OPS_CHECK(xdimNum_ != 2 && weightdimNum_ != 2,
                  OPS_LOG_E(context->GetNodeName(),
                            "When split k, x dim num should be 2, weight dim num should be 2, y dim num should be 3 \
but the actual x dim num is [%zu], actual weight dim num is [%zu].", xdimNum_, weightdimNum_), return GRAPH_FAILED);
    }
    OPS_CHECK(CheckShapeForBias(context) != GRAPH_SUCCESS,
              OPS_LOG_E(context->GetNodeName(), "CheckShapeForBias failed."), return GRAPH_FAILED);

    OPS_CHECK(CheckShapeForQuantParam(context, gmmAttrs) != GRAPH_SUCCESS,
              OPS_LOG_E(context->GetNodeName(), "CheckShapeForQuantParam failed."), return GRAPH_FAILED);

    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulQuantChecker::CheckShape(const gert::InferShapeContext *context,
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

graphStatus GroupedMatmulQuantChecker::UpdateShapeY(gert::InferShapeContext *context, size_t idxY,
                                                    std::vector<int64_t> &yDims)
{
    gert::Shape *yShape = context->GetOutputShape(idxY);
    OPS_LOG_E_IF_NULL(context, yShape, return ge::GRAPH_FAILED);
    yShape->SetDimNum(yDims.size());
    for (size_t dim = 0; dim < yDims.size(); ++dim) {
        yShape->SetDim(dim, yDims[dim]);
    }
    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulQuantChecker::InferOutShape(gert::InferShapeContext *context,
                                                     GMMAttrs &gmmAttrs)
{
    std::vector<int64_t> yDims = {xMDim_, weightNDim_};
    if (gmmAttrs.groupType == GMM_SPLIT_K) {
        yDims.insert(yDims.begin(), groupNum_);
    }
    OPS_CHECK(UpdateShapeY(context, GMM_INDEX_OUT_Y, yDims) != GRAPH_SUCCESS,
              OPS_LOG_E(context->GetNodeName(), "Failed to update y shape."), return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulQuantChecker::CheckScenarioValidForDtype(const gert::InferDataTypeContext *context,
                                                                  const GMMAttrs &gmmAttrs)
{
    auto xDtype = context->GetDynamicInputDataType(GMM_INDEX_IN_X, 0);
    auto scaleDtype = context->GetDynamicInputDataType(GMM_INDEX_IN_SCALE, 0);

    if (gmmAttrs.groupType == GMM_SPLIT_K) {
        OPS_CHECK(xDtype == ge::DT_INT8 || scaleDtype == ge::DT_INT64 || scaleDtype == ge::DT_UINT64,
                  OPS_LOG_E(context->GetNodeName(),
                            "When split k, x with int8 dtype or scale with int64/uint64 dtype \
is not supported, but the acutal x dtype is [%s] and actual scale dtype is [%s].",
                            TypeUtils::DataTypeToAscendString(xDtype).GetString(),
                            TypeUtils::DataTypeToAscendString(scaleDtype).GetString()), return GRAPH_FAILED);
    }
    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulQuantChecker::CheckDtype(const gert::InferDataTypeContext *context,
                                                  const GroupedMatmulCommonUtil &commonUtil)
{
    OPS_CHECK(CheckDtypeValid(context) != GRAPH_SUCCESS,
              OPS_LOG_E(context->GetNodeName(), "CheckDtypeValid failed."), return GRAPH_FAILED);
    OPS_CHECK(CheckScenarioValidForDtype(context, commonUtil.attrsInfo) != GRAPH_SUCCESS,
              OPS_LOG_E(context->GetNodeName(), "CheckScenarioValidForDtype failed."), return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

graphStatus GroupedMatmulQuantChecker::InferOutDtype(gert::InferDataTypeContext *context)
{
    auto attrs = context->GetAttrs();
    const int64_t *outputDtype = attrs->GetInt(GMM_INDEX_ATTR_OUTPUT_DTYPE);
    DataType yDtype = context->GetDynamicInputDataType(GMM_INDEX_IN_X, 0);
    auto it = GMM_OUTPUT_DTYPE_MAP.find(*outputDtype);
    OPS_CHECK(it == GMM_OUTPUT_DTYPE_MAP.end(),
              OPS_LOG_E(context->GetNodeName(), "The output dtype should be int8, bfloat16, int32, float16 or float32 \
, but the actual output dtype is [%s].",
              ge::TypeUtils::DataTypeToAscendString(yDtype).GetString()), return GRAPH_FAILED);
    yDtype = it->second;
    context->SetOutputDataType(GMM_INDEX_OUT_Y, yDtype);
    return GRAPH_SUCCESS;
}
} // namespace ops