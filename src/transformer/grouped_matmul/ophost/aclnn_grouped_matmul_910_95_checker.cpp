/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_grouped_matmul_910_95_checker.h"

using namespace gmm;

bool AclnnGroupedMatmul91095Checker::IsQuant(DataType &xDtype, DataType &weightDtype) const
{
    if (std::find(SPECIAL_QUANT_DTYPES.begin(), SPECIAL_QUANT_DTYPES.end(), xDtype) != SPECIAL_QUANT_DTYPES.end()) {
        return true;
    }
    return ge::GetSizeByDataType(xDtype) == 1 && ge::GetSizeByDataType(weightDtype) == 1;
}

aclnnStatus AclnnGroupedMatmul91095Checker::LastTwoDimValueIsOne(const aclTensor *tensor) const
{
    // 检查tensor维度是否小于2
    if (tensor->GetViewShape().GetDimNum() < 2) {
        return false;
    }
    auto dim1 = tensor->GetViewShape().GetDimNum() - 1;
    auto dim2 = tensor->GetViewShape().GetDimNum() - LAST_TOW_DIM_INDEX;
    if (tensor->GetViewShape().GetDim(dim1) == 1 && tensor->GetViewShape().GetDim(dim2) == 1) {
        return true;
    }
    return false;
}

bool AclnnGroupedMatmul91095Checker::CheckTensorListSizeForEachInput() const
{
    if (gmmParams_.scaleOptional->Size() != gmmParams_.x->Size()) {
        return false;
    }
    if (gmmParams_.perTokenScaleOptional != nullptr &&
        gmmParams_.perTokenScaleOptional->Size() != gmmParams_.x->Size()) {
        return false;
    }
    return true;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckGeneralQuantShape() const
{
    if (!CheckTensorListSizeForEachInput()) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    auto groupNum = gmmParams_.groupTensorOptional->GetViewShape().GetDim(0);
    for (size_t i = 0; i < gmmParams_.x->Size(); i++) {
        auto weightNIndex = (*gmmParams_.weight)[i]->GetViewShape().GetDimNum() - 1;
        CHECK_COND((*gmmParams_.weight)[i]->GetViewShape().GetDim(weightNIndex) > 0, ACLNN_ERR_PARAM_INVALID,
                   "In quant case, the N value[%ld] should be positive.",
                   (*gmmParams_.weight)[i]->GetViewShape().GetDim(weightNIndex));
        if (gmmParams_.groupType == SPLIT_M) {
            CHECK_COND((*gmmParams_.x)[i]->GetViewShape().GetDim(1) > 0, ACLNN_ERR_PARAM_INVALID,
                       "When groupType is 0 (split M), the K value[%ld] in x should be positive.",
                       (*gmmParams_.x)[i]->GetViewShape().GetDim(1));
            CHECK_COND((*gmmParams_.weight)[i]->GetViewShape().GetDim(1) > 0, ACLNN_ERR_PARAM_INVALID,
                       "When groupType is 0 (split M), the K value[%ld] in weight should be positive.",
                       (*gmmParams_.weight)[i]->GetViewShape().GetDim(1));
        } else if (gmmParams_.groupType == SPLIT_K) {
            CHECK_COND((*gmmParams_.x)[i]->GetViewShape().GetDim(0) > 0, ACLNN_ERR_PARAM_INVALID,
                       "When groupType is 2 (split K), the M value[%ld] in x should be positive.",
                       (*gmmParams_.x)[i]->GetViewShape().GetDim(0));
            CHECK_COND((*gmmParams_.y)[i]->GetViewShape().GetDim(0) == groupNum, ACLNN_ERR_PARAM_INVALID,
                       "When groupType is 2 (split K), the first dim of y[%ld] should be equal to that of \
groupTensorOptional[%ld].",
                       (*gmmParams_.y)[i]->GetViewShape().GetDim(0), groupNum);
        }
    }
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckQuantCasesFormat() const
{
    for (size_t i = 0; i < gmmParams_.x->Size(); i++) {
        CHECK_COND(!op::IsPrivateFormat((*gmmParams_.x)[i]->GetStorageFormat()), ACLNN_ERR_PARAM_INVALID,
                   "The format of x[%zu] %s is invalid. It should only be ND.", i,
                   op::ToString((*gmmParams_.x)[i]->GetStorageFormat()).GetString());
        CHECK_COND(!op::IsPrivateFormat((*gmmParams_.weight)[i]->GetStorageFormat()), ACLNN_ERR_PARAM_INVALID,
                   "The format of weight[%zu] %s is invalid. It should only be ND.", i,
                   op::ToString((*gmmParams_.weight)[i]->GetStorageFormat()).GetString());
        CHECK_COND(!op::IsPrivateFormat((*gmmParams_.y)[i]->GetStorageFormat()), ACLNN_ERR_PARAM_INVALID,
                   "The format of y[%zu] %s is invalid. It should only be ND.", i,
                   op::ToString((*gmmParams_.y)[i]->GetStorageFormat()).GetString());
    }
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckGroupedMatmulMxfp8Dtype() const
{
    DataType perTokenDtype = (*gmmParams_.perTokenScaleOptional)[0]->GetDataType();
    CHECK_COND(perTokenDtype == DataType::DT_FLOAT8_E8M0, ACLNN_ERR_PARAM_INVALID,
               "The perTokenScaleOptional dtype in mxfp8 should be FLOAT8_E8M0, but actual dtype is %s.",
               op::ToString(perTokenDtype).GetString());

    DataType yDtype = (*gmmParams_.y)[0]->GetDataType();
    CHECK_COND(yDtype == DataType::DT_FLOAT16 || yDtype == DataType::DT_BF16 || yDtype == DataType::DT_FLOAT,
               ACLNN_ERR_PARAM_INVALID,
               "The output dtype should be float16, bfloat16 or float32 in mx quant case, but now y dtype is %s",
               op::ToString(yDtype).GetString());
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckGroupedMatmulPerGroupDim() const
{
    for (size_t i = 0; i < gmmParams_.x->Size(); i++) {
        auto xDimNumber = (*gmmParams_.x)[i]->GetViewShape().GetDimNum();
        auto weightDimNumber = (*gmmParams_.weight)[i]->GetViewShape().GetDimNum();
        auto scaleDimNumber = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDimNum();
        auto perTokenDimNumber = (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDimNum();
        CHECK_COND(xDimNumber == MIN_FM_DIM, ACLNN_ERR_PARAM_INVALID,
                   "The dim num of x should be 2, but actual dim num is %zu.", xDimNumber);
        if (gmmParams_.groupType == SPLIT_M) {
            CHECK_COND(weightDimNumber == SPLIT_M_SINGLE_WEIGHT_DIM, ACLNN_ERR_PARAM_INVALID,
                       "The dim num of weight should be 3 when groupType is 0 (split M), but actual dim num is %zu.",
                       weightDimNumber);
        } else if (gmmParams_.groupType == SPLIT_K) {
            CHECK_COND(weightDimNumber == SPLIT_K_SINGLE_WEIGHT_DIM, ACLNN_ERR_PARAM_INVALID,
                       "The dim num of weight should be 2 when groupType is 2 (split K), but actual dim num is %zu.",
                       weightDimNumber);
        }
        if (gmmParams_.groupType == SPLIT_M) {
            CHECK_COND(scaleDimNumber == weightDimNumber, ACLNN_ERR_PARAM_INVALID,
                       "The dim num of scale[%zu] should be equal to that of weight[%zu] when groupType is %ld.",
                       scaleDimNumber, weightDimNumber, gmmParams_.groupType);
            CHECK_COND(perTokenDimNumber == xDimNumber, ACLNN_ERR_PARAM_INVALID,
                       "The dim num of perTokenScale[%zu] should be equal to that of x[%zu].", perTokenDimNumber,
                       xDimNumber);
        }
    }
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckMxFp8TypeMCaseInputShape(const TensorDimInfo &dimInfo,
                                                                          size_t index) const
{
    auto weightNIndex = (*gmmParams_.weight)[index]->GetViewShape().GetDimNum() - 1;
    size_t xDimNum = dimInfo.xDimNum;
    size_t weightDimNum = dimInfo.weightDimNum;
    size_t scaleDimNum = dimInfo.scaleDimNum;
    size_t pertokenScaleDimNum = dimInfo.pertokenScaleDimNum;
    int64_t groupNum = dimInfo.groupNum;
    // split m, x is (m,k), weight is (e,k,n), scale is (e, ceil(k/64)*2, n), pertoken is (m, ceil(k/64)*2)
    CHECK_COND(xDimNum == MX_SPLIT_M_SINGLE_X_DIM, ACLNN_ERR_PARAM_INVALID,
               "The x dim num should be 2 when split m, but actual is [%zu].", xDimNum);
    CHECK_COND(weightDimNum == MX_SPLIT_M_SINGLE_WEIGHT_DIM, ACLNN_ERR_PARAM_INVALID,
               "The weight dim num should be 3 when split m, but actual is [%zu].", weightDimNum);
    CHECK_COND(scaleDimNum == MX_SPLIT_M_SCALE_DIM, ACLNN_ERR_PARAM_INVALID,
               "The scale dim num should be 3 when split m, but actual is [%zu].", scaleDimNum);
    CHECK_COND(pertokenScaleDimNum == MX_SPLIT_M_PER_TOKEN_SCALE_DIM, ACLNN_ERR_PARAM_INVALID,
               "The pertokenScale dim num should be 2 when split m, but actual is [%zu].", pertokenScaleDimNum);
    auto xMDimValue = (*gmmParams_.x)[index]->GetViewShape().GetDim(0);
    auto xKDimValue = (*gmmParams_.x)[index]->GetViewShape().GetDim(1);
    auto pertokenMDimValue = (*gmmParams_.perTokenScaleOptional)[index]->GetViewShape().GetDim(0);
    auto pertokenScaleKDimValue = (*gmmParams_.perTokenScaleOptional)[index]->GetViewShape().GetDim(1);
    auto weightNDimValue = (*gmmParams_.weight)[index]->GetViewShape().GetDim(weightNIndex);
    auto scaleNDimValue = (*gmmParams_.scaleOptional)[index]->GetViewShape().GetDim(weightNIndex);
    auto scaleGDimValue = (*gmmParams_.scaleOptional)[index]->GetViewShape().GetDim(0);
    auto scaleKDimValue = (*gmmParams_.scaleOptional)[index]->GetViewShape().GetDim(1);
    CHECK_COND(xMDimValue == pertokenMDimValue, ACLNN_ERR_PARAM_INVALID,
               "The m dim of x[%ld] and m dim of perTokenScale[%ld] should be equal.", xMDimValue, pertokenMDimValue);
    CHECK_COND(weightNDimValue == scaleNDimValue, ACLNN_ERR_PARAM_INVALID,
               "The n dim of weight[%ld] and n dim of scale[%ld] should be equal.", weightNDimValue, scaleNDimValue);
    CHECK_COND(scaleGDimValue == groupNum, ACLNN_ERR_PARAM_INVALID,
               "The group dim of scale[%ld] and group number[%ld] should be equal.", scaleGDimValue, groupNum);
    auto inferedScaleKDimValue = (xKDimValue + MXFP_DIVISOR_SIZE - 1) / MXFP_DIVISOR_SIZE * MXFP_MULTI_BASE_SIZE;
    CHECK_COND(scaleKDimValue == inferedScaleKDimValue, ACLNN_ERR_PARAM_INVALID,
               "The k dim of scale[%ld] should be equal to ceil(k/64) * 2, which is [%ld].", scaleKDimValue,
               inferedScaleKDimValue);
    CHECK_COND(pertokenScaleKDimValue == inferedScaleKDimValue, ACLNN_ERR_PARAM_INVALID,
               "The k dim of pertokenScale[%ld] should be equal to ceil(k/64) * 2, which is [%ld].",
               pertokenScaleKDimValue, inferedScaleKDimValue);
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckMxFp8TypeKCaseInputShape(const TensorDimInfo &dimInfo,
                                                                          size_t index) const
{
    size_t xDimNum = dimInfo.xDimNum;
    size_t weightDimNum = dimInfo.weightDimNum;
    size_t scaleDimNum = dimInfo.scaleDimNum;
    size_t pertokenScaleDimNum = dimInfo.pertokenScaleDimNum;
    int64_t groupNum = dimInfo.groupNum;
    // split k, x is (m,k), weight is (k,n), scale is (k//64+g, n, 2), pertoken is (m, k//64+g, 2)
    CHECK_COND(xDimNum == MX_SPLIT_K_SINGLE_X_DIM, ACLNN_ERR_PARAM_INVALID,
               "The x dim num should be 2 when split k, but actual is [%zu].", xDimNum);
    CHECK_COND(weightDimNum == MX_SPLIT_K_SINGLE_WEIGHT_DIM, ACLNN_ERR_PARAM_INVALID,
               "The weight dim num should be 2 when split k, but actual is [%zu].", weightDimNum);
    CHECK_COND(scaleDimNum == MX_SPLIT_K_SCALE_DIM, ACLNN_ERR_PARAM_INVALID,
               "The scale dim num should be 3 when split k, but actual is [%zu].", scaleDimNum);
    CHECK_COND(pertokenScaleDimNum == MX_SPLIT_K_PER_TOKEN_SCALE_DIM, ACLNN_ERR_PARAM_INVALID,
               "The pertokenScale dim num should be 3 when split k, but actual is [%zu].", pertokenScaleDimNum);
    auto xMDimValue = (*gmmParams_.x)[index]->GetViewShape().GetDim(0);
    auto xKDimValue = (*gmmParams_.x)[index]->GetViewShape().GetDim(1);
    auto weightNDimValue = (*gmmParams_.weight)[index]->GetViewShape().GetDim(1);
    auto pertokenMDimValue = (*gmmParams_.perTokenScaleOptional)[index]->GetViewShape().GetDim(0);
    auto pertokenKDimValue = (*gmmParams_.perTokenScaleOptional)[index]->GetViewShape().GetDim(1);
    auto pertokenLastDimValue =
        (*gmmParams_.perTokenScaleOptional)[index]->GetViewShape().GetDim(MX_SPLIT_K_PER_TOKEN_SCALE_DIM - 1);
    auto scaleKDimValue = (*gmmParams_.scaleOptional)[index]->GetViewShape().GetDim(0);
    auto scaleNDimValue = (*gmmParams_.scaleOptional)[index]->GetViewShape().GetDim(1);
    auto scaleLastDimValue = (*gmmParams_.scaleOptional)[index]->GetViewShape().GetDim(MX_SPLIT_K_SCALE_DIM - 1);
    CHECK_COND(xMDimValue == pertokenMDimValue, ACLNN_ERR_PARAM_INVALID,
               "The m dim of x[%ld] and m dim of perTokenScale[%ld] should be equal.", xMDimValue, pertokenMDimValue);
    CHECK_COND(weightNDimValue == scaleNDimValue, ACLNN_ERR_PARAM_INVALID,
               "The n dim of weight[%ld] and n dim of scale[%ld] should be equal.", weightNDimValue, scaleNDimValue);
    CHECK_COND(pertokenKDimValue == (xKDimValue / MXFP_DIVISOR_SIZE + groupNum), ACLNN_ERR_PARAM_INVALID,
               "The k dim of pertokenScale[%ld] should be equal to k // 64 + g, which it is[%ld].", pertokenKDimValue,
               xKDimValue / MXFP_DIVISOR_SIZE + groupNum);
    CHECK_COND(scaleKDimValue == (xKDimValue / MXFP_DIVISOR_SIZE + groupNum), ACLNN_ERR_PARAM_INVALID,
               "The k dim of scale[%ld] should be equal to k // 64 + g, but it is[%ld].", scaleKDimValue,
               (xKDimValue / MXFP_DIVISOR_SIZE + groupNum));
    CHECK_COND(scaleLastDimValue == 2, ACLNN_ERR_PARAM_INVALID, // last dim should be 2 in mx typek quant mode
               "The last dim of scale[%ld] should be 2 when split k in mx quant mode.", scaleLastDimValue);
    CHECK_COND(pertokenLastDimValue == 2, ACLNN_ERR_PARAM_INVALID, // last dim should be 2 in mx typek quant mode
               "The last dim of pertokenscale[%ld] should be 2 when split k in mx quant mode.", pertokenLastDimValue);
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckGroupedMatmulMxfp8Shape() const
{
    for (size_t i = 0; i < gmmParams_.x->Size(); i++) {
        auto xDimNum = (*gmmParams_.x)[i]->GetViewShape().GetDimNum();
        auto weightDimNum = (*gmmParams_.weight)[i]->GetViewShape().GetDimNum();
        auto scaleDimNum = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDimNum();
        auto pertokenScaleDimNum = (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDimNum();
        auto groupNum = gmmParams_.groupTensorOptional->GetViewShape().GetDim(0);
        const TensorDimInfo dimInfo = {xDimNum, weightDimNum, scaleDimNum, pertokenScaleDimNum, groupNum};
        if (gmmParams_.groupType == SPLIT_M) {
            CHECK_COND(CheckMxFp8TypeMCaseInputShape(dimInfo, i) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID,
                       "CheckMxFp8TypeMCaseInputShape failed.");
        } else {
            CHECK_COND(CheckMxFp8TypeKCaseInputShape(dimInfo, i) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID,
                       "CheckMxFp8TypeKCaseInputShape failed.");
        }
    }
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckGroupedMatmulMxfp8() const
{
    CHECK_COND(gmmParams_.biasOptional == nullptr, ACLNN_ERR_PARAM_INVALID, "mxfp8 does not support bias.");
    CHECK_COND(gmmParams_.perTokenScaleOptional != nullptr, ACLNN_ERR_PARAM_INVALID,
               "perTokenScale should not be nullptr in mxfp8 case.");
    CHECK_COND(CheckGroupedMatmulMxfp8Dtype() == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID,
               "CheckGroupedMatmulMxfp8Dtype failed");
    if (gmmParams_.groupType == SPLIT_M) {
        CHECK_COND(gmmParams_.transposeWeight && !gmmParams_.transposeX, ACLNN_ERR_PARAM_INVALID,
                   "When groupType is 0 (split m), the transposition of X/weight only support false/true, but actual \
 tranpositions are %d/%d.",
                   gmmParams_.transposeX, gmmParams_.transposeWeight);
    } else if (gmmParams_.groupType == SPLIT_K) {
        CHECK_COND(!gmmParams_.transposeWeight && gmmParams_.transposeX, ACLNN_ERR_PARAM_INVALID,
                   "When groupType is 2 (split K), the transposition of X/weight only support true/false, but actual \
 transpositions are %d/%d.",
                   gmmParams_.transposeX, gmmParams_.transposeWeight);
    }
    bool transposeScale = IsTransposeLastTwoDims((*gmmParams_.scaleOptional)[0]);
    bool transposePerTokenScale = IsTransposeForPertoken((*gmmParams_.perTokenScaleOptional)[0]);
    CHECK_COND(transposeScale == gmmParams_.transposeWeight, ACLNN_ERR_PARAM_INVALID,
               "The transposition of scale/weight should be equal, but actual transpositions are %d/%d.",
               transposeScale, gmmParams_.transposeWeight);
    CHECK_COND(transposePerTokenScale == gmmParams_.transposeX, ACLNN_ERR_PARAM_INVALID,
               "The transposition of perTokenScale/X should be equal, but actual transpositions are %d/%d.",
               transposePerTokenScale, gmmParams_.transposeX);
    CHECK_COND(CheckGroupedMatmulPerGroupDim() == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID,
               "CheckGroupedMatmulPerGroupDim failed");
    CHECK_COND(CheckGroupedMatmulMxfp8Shape() == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID,
               "CheckGroupedMatmulMxfp8Shape failed");
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckNonMxQuantTransposeStatus() const
{
    if (gmmParams_.groupType == SPLIT_M) {
        CHECK_COND(!gmmParams_.transposeX, ACLNN_ERR_PARAM_INVALID,
                   "In non-mx case, when groupType is 0 (split M), x must not be transposed.");
    } else if (gmmParams_.groupType == SPLIT_K) {
        CHECK_COND(gmmParams_.transposeX && !gmmParams_.transposeWeight, ACLNN_ERR_PARAM_INVALID,
                   "In non-mx case, when groupType is 2 (split K), the transposition of x and weight must be \
true/false, but actual transpositions are %d/%d.",
                   gmmParams_.transposeX, gmmParams_.transposeWeight);
    }
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckNonGroupQuantDim() const
{
    for (size_t i = 0; i < gmmParams_.x->Size(); ++i) {
        auto scaleDimNumber = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDimNum();
        // 2: (E, N)
        CHECK_COND(scaleDimNumber == 1 || scaleDimNumber == 2, ACLNN_ERR_PARAM_INVALID,
                   "In non-mx case, the dim num of scaleOptional should be 1 or 2, but actual dim num is %lu",
                   scaleDimNumber);

        if (gmmParams_.perTokenScaleOptional != nullptr) {
            auto perTokenDimNumber = (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDimNum();
            CHECK_COND(
                perTokenDimNumber == 1 || perTokenDimNumber == 2, ACLNN_ERR_PARAM_INVALID, // 2: (E, M)
                "In non-mx case, the dim num of perTokenScaleOptional should be 1 or 2, but actual dim num is %lu.",
                perTokenDimNumber);
        }
    }
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckNonGroupQuantShape() const
{
    auto groupNum = gmmParams_.groupTensorOptional->GetViewShape().GetDim(0);
    for (size_t i = 0; i < gmmParams_.x->Size(); ++i) {
        auto scaleDimNumber = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDimNum();
        auto scaleNDim = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDim(scaleDimNumber - 1);
        auto weightNIndex = (*gmmParams_.weight)[i]->GetViewShape().GetDimNum() - 1;
        auto weightNDim = (*gmmParams_.weight)[i]->GetViewShape().GetDim(weightNIndex);
        CHECK_COND(
            (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDim(0) == groupNum, ACLNN_ERR_PARAM_INVALID,
            "In non-mx case, the first dim of scaleOptional[%ld] should be equal to that of groupTensorOptional[%ld].",
            (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDim(0), groupNum);
        if (scaleDimNumber > 1) {
            CHECK_COND(scaleNDim == 1 || scaleNDim == weightNDim, ACLNN_ERR_PARAM_INVALID,
                       "In non-mx case, the N dim of scaleOptional[%ld] should be 1 or equal to that of weight[%ld].",
                       scaleNDim, weightNDim);
        }

        if (gmmParams_.perTokenScaleOptional != nullptr) {
            auto perTokenDimNumber = (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDimNum();
            auto perTokenMDim = (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDim(perTokenDimNumber - 1);
            auto xMDim = (*gmmParams_.x)[i]->GetViewShape().GetDim(0);
            if (perTokenDimNumber == 1) {
                CHECK_COND(perTokenMDim == groupNum || perTokenMDim == xMDim, ACLNN_ERR_PARAM_INVALID,
                           "In non-mx case, when perTokenScaleOptional has 1 dim, its first dim[%ld] should be equal \
to that of groupTensorOptional[%ld] or that of x[%ld]",
                           perTokenMDim, groupNum, xMDim);
            } else {
                CHECK_COND((*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDim(0) == groupNum,
                           ACLNN_ERR_PARAM_INVALID,
                           "In non-mx case, when perTokenScaleOptional has 2 dims, its first dim[%ld] should be equal \
to that of groupTensorOptional[%ld].",
                           (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDim(0), groupNum);
                CHECK_COND(
                    perTokenMDim == 1 || perTokenMDim == xMDim, ACLNN_ERR_PARAM_INVALID,
                    "In non-mx case, when perTokenScaleOptional has 2 dims, its second dim[%ld] should be equal \
to 1 or M dim of x[%ld]",
                    perTokenMDim, xMDim);
            }
        }
    }
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckInt8QuantDtype() const
{
    DataType yDtype = (*gmmParams_.y)[0]->GetDataType();
    CHECK_COND(yDtype == DataType::DT_BF16 || yDtype == DataType::DT_FLOAT16, ACLNN_ERR_PARAM_INVALID,
               "Expect yDtype to be float16 or bfloat16 in int8 quant case, but actual dtype is %s",
               op::ToString(yDtype).GetString());

    if (gmmParams_.biasOptional != nullptr) {
        DataType biasDtype = (*gmmParams_.biasOptional)[0]->GetDataType();
        if (yDtype == DataType::DT_BF16) {
            CHECK_COND(
                biasDtype == DataType::DT_INT32 || biasDtype == DataType::DT_BF16 || biasDtype == DataType::DT_FLOAT,
                ACLNN_ERR_PARAM_INVALID,
                "When yDtype is bfloat16, the bias dtype should be int32, bfloat16 or float32, but actual dtype is %s",
                op::ToString(biasDtype).GetString());
        } else if (yDtype == DataType::DT_FLOAT16) {
            CHECK_COND(
                biasDtype == DataType::DT_INT32 || biasDtype == DataType::DT_FLOAT16 || biasDtype == DataType::DT_FLOAT,
                ACLNN_ERR_PARAM_INVALID,
                "When yDtype is float16, the bias dtype should be int32, float16 or float32, but actual dtype is %s",
                op::ToString(biasDtype).GetString());
        }
    }

    DataType scaleDtype = (*gmmParams_.scaleOptional)[0]->GetDataType();
    if (yDtype == DataType::DT_BF16) {
        CHECK_COND(scaleDtype == DataType::DT_BF16 || scaleDtype == DataType::DT_UINT64 ||
                       scaleDtype == DataType::DT_INT64 || scaleDtype == DataType::DT_FLOAT,
                   ACLNN_ERR_PARAM_INVALID,
                   "When yDtype is bfloat16, the scale dtype should be bfloat16, uint64, int64 or float32, but actual \
dtype is %s",
                   op::ToString(scaleDtype).GetString());
    } else if (yDtype == DataType::DT_FLOAT16) {
        CHECK_COND(scaleDtype == DataType::DT_UINT64 || scaleDtype == DataType::DT_INT64 ||
                       scaleDtype == DataType::DT_FLOAT,
                   ACLNN_ERR_PARAM_INVALID,
                   "When yDtype is float16, the scale dtype should be uint64, int64 or float32, but actual dtype is %s",
                   op::ToString(scaleDtype).GetString());
    }

    if (gmmParams_.perTokenScaleOptional != nullptr) {
        CHECK_COND((*gmmParams_.perTokenScaleOptional)[0]->GetDataType() == DataType::DT_FLOAT, ACLNN_ERR_PARAM_INVALID,
                   "The perTokenScaleOptional dtype should be float32 in int8 quant case, but actual dtype is %s",
                   op::ToString((*gmmParams_.perTokenScaleOptional)[0]->GetDataType()).GetString());
        if (yDtype == DataType::DT_BF16) {
            CHECK_COND(scaleDtype == DataType::DT_BF16 || scaleDtype == DataType::DT_FLOAT, ACLNN_ERR_PARAM_INVALID,
                       "When perTokenScaleOptional is not nullptr and yDtype is bfloat16, the scale dtype should be \
bfloat16 or float32, but actual dtype is %s",
                       op::ToString(scaleDtype).GetString());
        } else if (yDtype == DataType::DT_FLOAT16) {
            CHECK_COND(scaleDtype == DataType::DT_FLOAT, ACLNN_ERR_PARAM_INVALID,
                       "When perTokenScaleOptional is not nullptr and yDtype is float16, the scale dtype should be \
float32, but actual dtype is %s",
                       op::ToString(scaleDtype).GetString());
        }
    }
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckInt8QuantParams() const
{
    CHECK_RET(CheckInt8QuantDtype() == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckNonMxQuantTransposeStatus() == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckNonGroupQuantDim() == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckNonGroupQuantShape() == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);

    if (gmmParams_.perTokenScaleOptional != nullptr) {
        CHECK_COND((*gmmParams_.perTokenScaleOptional)[0]->GetViewShape().GetDimNum() == 1, ACLNN_ERR_PARAM_INVALID,
                   "In int8 quant case, the dim num of perTokenScaleOptional should be 1, but actual dim num is %lu",
                   (*gmmParams_.perTokenScaleOptional)[0]->GetViewShape().GetDimNum());
        auto perTokenMDim = (*gmmParams_.perTokenScaleOptional)[0]->GetViewShape().GetDim(0);
        CHECK_COND(perTokenMDim == (*gmmParams_.x)[0]->GetViewShape().GetDim(0), ACLNN_ERR_PARAM_INVALID,
                   "In int8 quant case, the M dim[%ld] of perTokenScaleOptional should be equal to that of x[%ld]",
                   perTokenMDim, (*gmmParams_.x)[0]->GetViewShape().GetDim(0));
    }
    return ACLNN_SUCCESS;
}

bool AclnnGroupedMatmul91095Checker::IsPerTileQuantMode() const
{
    bool isPerTileQuantMode = false;
    if (gmmParams_.perTokenScaleOptional == nullptr) {
        return isPerTileQuantMode;
    }
    auto groupNum = gmmParams_.groupTensorOptional->GetViewShape().GetDim(0);
    for (size_t i = 0; i < gmmParams_.weight->Size(); ++i) {
        auto scaleDimNumber = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDimNum();
        auto weightDimNumber = (*gmmParams_.weight)[i]->GetViewShape().GetDimNum();
        // 2 is the minimum dimension for scale in perTile case
        if (scaleDimNumber < 2 || weightDimNumber != scaleDimNumber) {
            return false;
        }
        auto xDimNumber = (*gmmParams_.x)[i]->GetViewShape().GetDimNum();
        auto perTokenDimNumber = (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDimNum();
        // 2 is the minimum dimension for perTokenScaleOptional in perTile case
        if (perTokenDimNumber < 2 || xDimNumber != perTokenDimNumber) {
            return false;
        }
        bool transposePerTokenScale = IsTransposeLastTwoDims((*gmmParams_.perTokenScaleOptional)[i]);
        // m轴分组通过校验weight与scale是否维度一致可区分开其他场景，这里仅通过判断k分组时x与perToken的转置是否一致区分其他场景
        if (!LastTwoDimValueIsOne((*gmmParams_.perTokenScaleOptional)[i]) &&
            transposePerTokenScale != gmmParams_.transposeX) {
            return false;
        }
        auto scaleNDim = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDim(scaleDimNumber - 1);
        auto scaleKDim = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDim(scaleDimNumber - LAST_TOW_DIM_INDEX);
        auto weightNDim = (*gmmParams_.weight)[i]->GetViewShape().GetDim(weightDimNumber - 1);
        auto weightKDim = (*gmmParams_.weight)[i]->GetViewShape().GetDim(weightDimNumber - LAST_TOW_DIM_INDEX);
        isPerTileQuantMode = false;
        bool isKdimValid =
            ((gmmParams_.groupType == SPLIT_K && scaleKDim == (weightKDim / PERTILE_GROUP_SIZE) + groupNum) ||
             (gmmParams_.groupType == SPLIT_M &&
              scaleKDim == (weightKDim + PERTILE_GROUP_SIZE - 1) / PERTILE_GROUP_SIZE));
        if (scaleNDim == (weightNDim + PERTILE_GROUP_SIZE - 1) / PERTILE_GROUP_SIZE && isKdimValid) {
            isPerTileQuantMode = true;
        }
    }
    return isPerTileQuantMode;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckGroupedMatmulPerTileShape() const
{
    for (size_t i = 0; i < gmmParams_.x->Size(); i++) {
        auto xMIndex = 0;
        auto weightNIndex = (*gmmParams_.weight)[i]->GetViewShape().GetDimNum() - 1;
        auto xKIndex = 1;
        auto weightKIndex = (*gmmParams_.weight)[i]->GetViewShape().GetDimNum() - LAST_TOW_DIM_INDEX;
        auto weightKDim = (*gmmParams_.weight)[i]->GetViewShape().GetDim(weightKIndex);
        auto xMDim = (*gmmParams_.x)[i]->GetViewShape().GetDim(xMIndex);
        auto weightNDim = (*gmmParams_.weight)[i]->GetViewShape().GetDim(weightNIndex);
        auto scaleKDim = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDim(weightKIndex);
        auto perTokenKDim = (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDim(xKIndex);
        auto scaleNDim = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDim(weightNIndex);
        auto perTokenMDim = (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDim(xMIndex);
        CHECK_COND(xMDim == perTokenMDim, ACLNN_ERR_PARAM_INVALID,
                   "When quantification mode is G-B quantification, the M value in x[%ld] and \
perTokenScale[%ld] should be consistent.",
                   xMDim, perTokenMDim);
        CHECK_COND(scaleNDim == (weightNDim + PERTILE_GROUP_SIZE - 1) / PERTILE_GROUP_SIZE, ACLNN_ERR_PARAM_INVALID,
                   "When quantification mode is G-B quantification, the N value in \
scaleOptional [%ld] must be equal to the N value in weight [%ld] divided by 128.",
                   scaleNDim, weightNDim);
        if (gmmParams_.groupType == SPLIT_M) {
            int64_t expectScaleKValue = (weightKDim + PERTILE_GROUP_SIZE - 1) / PERTILE_GROUP_SIZE;
            CHECK_COND(perTokenKDim == scaleKDim && scaleKDim == expectScaleKValue, ACLNN_ERR_PARAM_INVALID,
                       "When quantification mode is G-B quantification, and groupType is 0 (split M), the K dim of \
perTokenScaleOptional [%ld] should equal the K dim of scaleOptional [%ld], and its value should be equal to the K dim \
of weight [%ld] divided by 128, rounded up to the next integer.",
                       perTokenKDim, scaleKDim, weightKDim);
        } else {
            int64_t expectScaleKValue =
                (weightKDim / PERTILE_GROUP_SIZE) + gmmParams_.groupTensorOptional->GetViewShape().GetDim(0);
            CHECK_COND(perTokenKDim == scaleKDim && scaleKDim == expectScaleKValue, ACLNN_ERR_PARAM_INVALID,
                       "When quantification mode is G-B quantification, and groupType is 2 (split K), the K dim of \
perTokenScaleOptional [%ld] should equal the K dim of scaleOptional [%ld], its value must be equal to the K dim of \
weight [%ld] divided by 128, plus the groupSize [%ld].",
                       perTokenKDim, scaleKDim, weightKDim, gmmParams_.groupTensorOptional->GetViewShape().GetDim(0));
        }
    }
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckGroupedMatmulPerTile() const
{
    CHECK_COND(CheckGroupedMatmulPerGroupDim() == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID,
               "CheckGroupedMatmulPerGroupDim failed");
    bool transposeScale = IsTransposeLastTwoDims((*gmmParams_.scaleOptional)[0]);
    bool transposePerTokenScale = IsTransposeLastTwoDims((*gmmParams_.perTokenScaleOptional)[0]);
    CHECK_COND(transposeScale == gmmParams_.transposeWeight || LastTwoDimValueIsOne((*gmmParams_.scaleOptional)[0]),
               ACLNN_ERR_PARAM_INVALID,
               "When quantification mode is G-B quantification, the transposition of scale/weight should be equal, \
but actual transpositions are %d/%d.",
               transposeScale, gmmParams_.transposeWeight);
    CHECK_COND(transposePerTokenScale == gmmParams_.transposeX ||
               LastTwoDimValueIsOne((*gmmParams_.perTokenScaleOptional)[0]), ACLNN_ERR_PARAM_INVALID,
               "When quantification mode is G-B quantification, the transposition of perTokenScale/x should be equal, \
but actual transpositions are %d/%d.",
               transposePerTokenScale, gmmParams_.transposeX);
    CHECK_COND(CheckGroupedMatmulPerTileShape() == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID,
               "CheckGroupedMatmulMxfp8Shape failed");
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckFp8Hif8QuantParams() const
{
    CHECK_COND(gmmParams_.biasOptional == nullptr, ACLNN_ERR_PARAM_INVALID, "Float8/hifloat8 does not support bias.");
    CHECK_RET(CheckNonMxQuantTransposeStatus() == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);

    DataType scaleDtype = (*gmmParams_.scaleOptional)[0]->GetDataType();
    if (scaleDtype == DataType::DT_UINT64 || scaleDtype == DataType::DT_INT64) {
        CHECK_COND(gmmParams_.groupType == SPLIT_M, ACLNN_ERR_PARAM_INVALID,
                   "When scaleOptional dtype is uint64 or int64, float8/hifloat8 only supports groupType 0 (split M).");
    } else {
        CHECK_COND(gmmParams_.groupType != SPLIT_N, ACLNN_ERR_PARAM_INVALID,
                   "When scaleOptional dtype is float32, float8/hifloat8 only supports groupType 0 (split M) and \
groupType 2 (split K).");
    }

    if (gmmParams_.perTokenScaleOptional != nullptr) {
        DataType perTokenScaleDtype = (*gmmParams_.perTokenScaleOptional)[0]->GetDataType();
        CHECK_COND(perTokenScaleDtype == DataType::DT_FLOAT, ACLNN_ERR_PARAM_INVALID,
                   "The perTokenScaleOptional dtype should be float32 in float8/hifloat8 case, but actual dtype is %s",
                   op::ToString(perTokenScaleDtype).GetString());
        CHECK_COND(scaleDtype == DataType::DT_FLOAT, ACLNN_ERR_PARAM_INVALID,
                   "The scaleOptional dtype should be float32 when perTokenScaleOptional is not nullptr in \
float8/hifloat8 case, but actual dtype is %s",
                   op::ToString(scaleDtype).GetString());
    }
    DataType yDtype = (*gmmParams_.y)[0]->GetDataType();
    CHECK_COND(yDtype == DataType::DT_FLOAT || yDtype == DataType::DT_BF16 || yDtype == DataType::DT_FLOAT16,
               ACLNN_ERR_PARAM_INVALID,
               "Expect yDtype to be float32, float16 or bfloat16 in float8/hifloat8 quant case, but actual dtype is %s",
               op::ToString(yDtype).GetString());
    if (IsPerTileQuantMode()) {
        CHECK_RET(CheckGroupedMatmulPerTile() == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
        return ACLNN_SUCCESS;
    }
    CHECK_RET(CheckNonGroupQuantDim() == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckNonGroupQuantShape() == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckFp8Params(DataType &scaleDtype) const
{
    if (scaleDtype == DataType::DT_FLOAT8_E8M0) {
        return CheckGroupedMatmulMxfp8();
    } else if (scaleDtype == DataType::DT_FLOAT || scaleDtype == DataType::DT_UINT64 ||
               scaleDtype == DataType::DT_INT64) {
        return CheckFp8Hif8QuantParams();
    } else {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Unsupported quant scale dtype %s with float8 case",
                op::ToString(scaleDtype).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckGroupedMatmul91095() const
{
    DataType xDtype = gmmParams_.xDtype;
    DataType weightDtype = (*gmmParams_.weight)[0]->GetDataType();
    if (IsQuant(xDtype, weightDtype)) {
        CHECK_COND(gmmParams_.scaleOptional != nullptr, ACLNN_ERR_PARAM_INVALID,
                   "In quant case, scaleOptional should not be nullptr.");
        CHECK_COND(gmmParams_.groupTensorOptional != nullptr, ACLNN_ERR_PARAM_INVALID,
                   "In quant case, groupListOptional should not be nullptr.");
        CHECK_COND(gmmParams_.offsetOptional == nullptr, ACLNN_ERR_PARAM_INVALID,
                   "Quant case does not support offset.");
        CHECK_COND(gmmParams_.groupType != SPLIT_N, ACLNN_ERR_PARAM_INVALID,
                   "Quant case does not support groupType 1 (split N).");
        CHECK_COND(gmmParams_.x->Size() == 1 && gmmParams_.weight->Size() == 1 && gmmParams_.y->Size() == 1,
                   ACLNN_ERR_PARAM_INVALID,
                   "In quant case, the size of x, weight and y should all be 1, but actual sizes are %zu, %zu and %zu.",
                   gmmParams_.x->Size(), gmmParams_.weight->Size(), gmmParams_.y->Size());
        CHECK_RET(CheckQuantCasesFormat() == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(CheckGeneralQuantShape() == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);

        DataType scaleDtype = (*gmmParams_.scaleOptional)[0]->GetDataType();
        if (xDtype == DataType::DT_INT8 && weightDtype == DataType::DT_INT8) {
            CHECK_COND(gmmParams_.groupType == SPLIT_M, ACLNN_ERR_PARAM_INVALID,
                       "Int8 case only supports groupType 0 (split M), but actual groupType is %ld",
                       gmmParams_.groupType);
            return CheckInt8QuantParams();
        } else if (xDtype == DataType::DT_HIFLOAT8 && weightDtype == DataType::DT_HIFLOAT8) {
            CHECK_COND(scaleDtype == DataType::DT_UINT64 || scaleDtype == DataType::DT_FLOAT ||
                           scaleDtype == DataType::DT_INT64,
                       ACLNN_ERR_PARAM_INVALID,
                       "With hifloat8 inputs, scale dtype should be uint64, int64 or float32, but actual dtype is %s",
                       op::ToString(scaleDtype).GetString());
            return CheckFp8Hif8QuantParams();
        } else if ((xDtype == DataType::DT_FLOAT8_E4M3FN || xDtype == DataType::DT_FLOAT8_E5M2) &&
                   (weightDtype == DataType::DT_FLOAT8_E4M3FN || weightDtype == DataType::DT_FLOAT8_E5M2)) {
            return CheckFp8Params(scaleDtype);
        } else {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Quant case with x dtype %s and weight dtype %s is not supported.",
                    op::ToString(xDtype).GetString(), op::ToString(weightDtype).GetString());
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}