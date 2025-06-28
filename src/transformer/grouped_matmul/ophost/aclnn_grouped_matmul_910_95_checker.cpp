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

aclnnStatus AclnnGroupedMatmul91095Checker::CheckGeneralQuantShape() const
{
    auto groupNum = gmmParams_.groupTensorOptional->GetViewShape().GetDim(0);
    for (size_t i = 0; i < gmmParams_.x->Size(); i++) {
        auto weightNIdx = (*gmmParams_.weight)[i]->GetViewShape().GetDimNum() - 1;
        CHECK_COND((*gmmParams_.weight)[i]->GetViewShape().GetDim(weightNIdx) > 0, ACLNN_ERR_PARAM_INVALID,
                   "In quant case, the N value[%ld] should be positive.",
                   (*gmmParams_.weight)[i]->GetViewShape().GetDim(weightNIdx));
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
        CHECK_COND(!op::IsPrivateFormat((*gmmParams_.x)[i]->GetStorageFormat()),
                   ACLNN_ERR_PARAM_INVALID, "The format of x[%zu] %s is invalid. It should only be ND.", i,
                   op::ToString((*gmmParams_.x)[i]->GetStorageFormat()).GetString());
        CHECK_COND(!op::IsPrivateFormat((*gmmParams_.weight)[i]->GetStorageFormat()),
                   ACLNN_ERR_PARAM_INVALID, "The format of weight[%zu] %s is invalid. It should only be ND.", i,
                   op::ToString((*gmmParams_.weight)[i]->GetStorageFormat()).GetString());
        CHECK_COND(!op::IsPrivateFormat((*gmmParams_.y)[i]->GetStorageFormat()),
                   ACLNN_ERR_PARAM_INVALID, "The format of y[%zu] %s is invalid. It should only be ND.", i,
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
        auto xDimNum = (*gmmParams_.x)[i]->GetViewShape().GetDimNum();
        auto weightDimNum = (*gmmParams_.weight)[i]->GetViewShape().GetDimNum();
        auto scaleDimNum = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDimNum();
        auto perTokenDimNum = (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDimNum();
        CHECK_COND(xDimNum == MIN_FM_DIM, ACLNN_ERR_PARAM_INVALID,
                   "The dim num of x should be 2, but actual dim num is %zu.", xDimNum);
        if (gmmParams_.groupType == SPLIT_M) {
            CHECK_COND(weightDimNum == SPLIT_M_SINGLE_WEIGHT_DIM, ACLNN_ERR_PARAM_INVALID,
                       "The dim num of weight should be 3 when groupType is 0 (split M), but actual dim num is %zu.",
                       weightDimNum);
        } else if (gmmParams_.groupType == SPLIT_K) {
            CHECK_COND(weightDimNum == SPLIT_K_SINGLE_WEIGHT_DIM, ACLNN_ERR_PARAM_INVALID,
                       "The dim num of weight should be 2 when groupType is 2 (split K), but actual dim num is %zu.",
                       weightDimNum);
        }
        CHECK_COND(scaleDimNum == weightDimNum, ACLNN_ERR_PARAM_INVALID,
                   "The dim num of scale[%zu] should be equal to that of weight[%zu] when groupType is %ld.",
                   scaleDimNum, weightDimNum, gmmParams_.groupType);
        CHECK_COND(perTokenDimNum == xDimNum, ACLNN_ERR_PARAM_INVALID,
                   "The dim num of perTokenScale[%zu] should be equal to that of x[%zu].", perTokenDimNum, xDimNum);
    }
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckGroupedMatmulMxfp8Shape() const
{
    for (size_t i = 0; i < gmmParams_.x->Size(); i++) {
        auto xMIdx = 0;
        auto weightNIdx = (*gmmParams_.weight)[i]->GetViewShape().GetDimNum() - 1;
        auto xKIdx = 1;
        auto weightKIdx = gmmParams_.groupType == SPLIT_M ? 1 : 0;
        auto xKDim = (*gmmParams_.x)[i]->GetViewShape().GetDim(xKIdx);
        auto weightKDim = (*gmmParams_.weight)[i]->GetViewShape().GetDim(weightKIdx);
        auto scaleKDim = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDim(weightKIdx);
        auto perTokenKDim = (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDim(xKIdx);
        CHECK_COND((*gmmParams_.x)[i]->GetViewShape().GetDim(xMIdx) ==
                       (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDim(xMIdx),
                   ACLNN_ERR_PARAM_INVALID, "The M value in X[%ld] and perTokenScale[%ld] should be consistent.",
                   (*gmmParams_.x)[i]->GetViewShape().GetDim(xMIdx),
                   (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDim(xMIdx));
        CHECK_COND((*gmmParams_.weight)[i]->GetViewShape().GetDim(weightNIdx) ==
                       (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDim(weightNIdx),
                   ACLNN_ERR_PARAM_INVALID, "The N value in weight[%ld] and scale[%ld] should be consistent.",
                   (*gmmParams_.weight)[i]->GetViewShape().GetDim(weightNIdx),
                   (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDim(weightNIdx));
        CHECK_COND(perTokenKDim % EVEN_FACTOR == 0, ACLNN_ERR_PARAM_INVALID,
                   "The K dim of perTokenScaleOptional[%ld] should be even", perTokenKDim);
        CHECK_COND(scaleKDim % EVEN_FACTOR == 0, ACLNN_ERR_PARAM_INVALID,
                   "The K dim of scaleOptional[%ld] should be even", scaleKDim);
        if (gmmParams_.groupType == SPLIT_M) {
            CHECK_COND(
                perTokenKDim == (xKDim + MX_GROUP_SIZE - 1) / MX_GROUP_SIZE, ACLNN_ERR_PARAM_INVALID,
                "When groupType is 0 (split M), the K dim of perTokenScaleOptional[%ld] should be that of x[%ld] \
 divided by 32, rounded up to the next integer.",
                perTokenKDim, xKDim);
            CHECK_COND(scaleKDim == (weightKDim + MX_GROUP_SIZE - 1) / MX_GROUP_SIZE, ACLNN_ERR_PARAM_INVALID,
                       "When groupType is 0 (split M), the K dim of scaleOptional[%ld] should be that of weight[%ld] \
 divided by 32, rounded up to the next integer.",
                       scaleKDim, weightKDim);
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
    bool transposePerTokenScale = IsTransposeLastTwoDims((*gmmParams_.perTokenScaleOptional)[0]);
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
        auto scaleDimNum = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDimNum();
        // 2: (E, N)
        CHECK_COND(scaleDimNum == 1 || scaleDimNum == 2, ACLNN_ERR_PARAM_INVALID,
                   "In non-mx case, the dim num of scaleOptional should be 1 or 2, but actual dim num is %lu",
                   scaleDimNum);

        if (gmmParams_.perTokenScaleOptional != nullptr) {
            auto perTokenDimNum = (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDimNum();
            CHECK_COND(
                perTokenDimNum == 1 || perTokenDimNum == 2, ACLNN_ERR_PARAM_INVALID, // 2: (E, M)
                "In non-mx case, the dim num of perTokenScaleOptional should be 1 or 2, but actual dim num is %lu.",
                perTokenDimNum);
        }
    }
    return ACLNN_SUCCESS;
}

aclnnStatus AclnnGroupedMatmul91095Checker::CheckNonGroupQuantShape() const
{
    auto groupNum = gmmParams_.groupTensorOptional->GetViewShape().GetDim(0);
    for (size_t i = 0; i < gmmParams_.x->Size(); ++i) {
        auto scaleDimNum = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDimNum();
        auto scaleNDim = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDim(scaleDimNum - 1);
        auto weightNIdx = (*gmmParams_.weight)[i]->GetViewShape().GetDimNum() - 1;
        auto weightNDim = (*gmmParams_.weight)[i]->GetViewShape().GetDim(weightNIdx);
        CHECK_COND(
            (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDim(0) == groupNum, ACLNN_ERR_PARAM_INVALID,
            "In non-mx case, the first dim of scaleOptional[%ld] should be equal to that of groupTensorOptional[%ld].",
            (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDim(0), groupNum);
        if (scaleDimNum > 1) {
            CHECK_COND(scaleNDim == 1 || scaleNDim == weightNDim, ACLNN_ERR_PARAM_INVALID,
                       "In non-mx case, the N dim of scaleOptional[%ld] should be 1 or equal to that of weight[%ld].",
                       scaleNDim, weightNDim);
        }

        if (gmmParams_.perTokenScaleOptional != nullptr) {
            auto perTokenDimNum = (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDimNum();
            auto perTokenMDim = (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDim(perTokenDimNum - 1);
            auto xMDim = (*gmmParams_.x)[i]->GetViewShape().GetDim(0);
            if (perTokenDimNum == 1) {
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
                CHECK_COND(perTokenMDim == 1 || perTokenMDim == xMDim, ACLNN_ERR_PARAM_INVALID,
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
        CHECK_COND(
            scaleDtype == DataType::DT_UINT64 || scaleDtype == DataType::DT_INT64 || scaleDtype == DataType::DT_FLOAT,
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
        CHECK_COND(
            (*gmmParams_.perTokenScaleOptional)[0]->GetViewShape().GetDimNum() == 1, ACLNN_ERR_PARAM_INVALID, "In int8 quant case, the dim num of perTokenScaleOptional should be 1, but actual dim num is %lu",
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
        auto scaleDimNum = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDimNum();
        auto weightDimNum = (*gmmParams_.weight)[i]->GetViewShape().GetDimNum();
        // 2 is the minimum dimension for scale in perTile case
        if (scaleDimNum < 2 || weightDimNum != scaleDimNum) {
            return false;
        }
        auto xDimNum = (*gmmParams_.x)[i]->GetViewShape().GetDimNum();
        auto perTokenDimNum = (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDimNum();
        // 2 is the minimum dimension for perTokenScaleOptional in perTile case
        if (perTokenDimNum < 2 || xDimNum != perTokenDimNum) {
            return false;
        }
        bool transposePerTokenScale = IsTransposeLastTwoDims((*gmmParams_.perTokenScaleOptional)[i]);
        // m轴分组通过校验weight与scale是否维度一致可区分开其他场景，这里仅通过判断k分组时x与perToken的转置是否一致区分其他场景
        if (transposePerTokenScale != gmmParams_.transposeX) {
            return false;
        }
        auto scaleNDim = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDim(scaleDimNum - 1);
        auto scaleKDim = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDim(scaleDimNum - LAST_TOW_DIM_INDEX);
        auto weightNDim = (*gmmParams_.weight)[i]->GetViewShape().GetDim(weightDimNum - 1);
        auto weightKDim = (*gmmParams_.weight)[i]->GetViewShape().GetDim(weightDimNum - LAST_TOW_DIM_INDEX);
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
        auto xMIdx = 0;
        auto weightNIdx = (*gmmParams_.weight)[i]->GetViewShape().GetDimNum() - 1;
        auto xKIdx = 1;
        auto weightKIdx = (*gmmParams_.weight)[i]->GetViewShape().GetDimNum() - LAST_TOW_DIM_INDEX;
        auto weightKDim = (*gmmParams_.weight)[i]->GetViewShape().GetDim(weightKIdx);
        auto xMDim = (*gmmParams_.x)[i]->GetViewShape().GetDim(xMIdx);
        auto weightNDim = (*gmmParams_.weight)[i]->GetViewShape().GetDim(weightNIdx);
        auto scaleKDim = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDim(weightKIdx);
        auto perTokenKDim = (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDim(xKIdx);
        auto scaleNDim = (*gmmParams_.scaleOptional)[i]->GetViewShape().GetDim(weightNIdx);
        auto perTokenMDim = (*gmmParams_.perTokenScaleOptional)[i]->GetViewShape().GetDim(xMIdx);
        CHECK_COND(perTokenMDim == xMDim,
                   ACLNN_ERR_PARAM_INVALID, "When quantification mode is G-B quantification, the M value in x[%ld] and \
perTokenScale[%ld] should be consistent.",
                   xMDim, perTokenMDim);
        CHECK_COND(scaleNDim == (weightNDim + PERTILE_GROUP_SIZE - 1) / PERTILE_GROUP_SIZE,
                   ACLNN_ERR_PARAM_INVALID, "When quantification mode is G-B quantification, the N value in \
scaleOptional [%ld] must be equal to the N value in weight [%ld] divided by 128.", scaleNDim, weightNDim);
        if (gmmParams_.groupType == SPLIT_M) {
            int64_t expectScaleKValue  = (weightKDim + PERTILE_GROUP_SIZE - 1) / PERTILE_GROUP_SIZE;
            CHECK_COND(perTokenKDim == scaleKDim && scaleKDim == expectScaleKValue, ACLNN_ERR_PARAM_INVALID,
                       "When quantification mode is G-B quantification, and groupType is 0 (split M), the K dim of \
perTokenScaleOptional [%ld] should equal the K dim of scaleOptional [%ld], and its value should be equal to the K dim \
of weight [%ld] divided by 128, rounded up to the next integer.", perTokenKDim, scaleKDim, weightKDim);
        } else {
            int64_t expectScaleKValue = (weightKDim / PERTILE_GROUP_SIZE) +
                                         gmmParams_.groupTensorOptional->GetViewShape().GetDim(0);
            CHECK_COND(
                perTokenKDim == scaleKDim && scaleKDim == expectScaleKValue, ACLNN_ERR_PARAM_INVALID,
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
    CHECK_COND(transposeScale == gmmParams_.transposeWeight, ACLNN_ERR_PARAM_INVALID,
               "When quantification mode is G-B quantification, the transposition of scale/weight should be equal, \
but actual transpositions are %d/%d.", transposeScale, gmmParams_.transposeWeight);
    CHECK_COND(transposePerTokenScale == gmmParams_.transposeX, ACLNN_ERR_PARAM_INVALID,
               "When quantification mode is G-B quantification, the transposition of perTokenScale/x should be equal, \
but actual transpositions are %d/%d.", transposePerTokenScale, gmmParams_.transposeX);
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
        CHECK_COND(gmmParams_.offsetOptional == nullptr, ACLNN_ERR_PARAM_INVALID, "Quant case does not support offset.");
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