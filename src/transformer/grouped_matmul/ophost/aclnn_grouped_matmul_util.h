/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_GROUPED_MATMUL_UTIL_H
#define OP_API_INC_GROUPED_MATMUL_UTIL_H
#include "opdev/common_types.h"

using namespace op;

namespace gmm {
constexpr int64_t NO_SPLIT = -1;
constexpr int64_t SPLIT_M = 0;
constexpr int64_t SPLIT_K = 2;
constexpr int64_t SPLIT_N = 1;

constexpr int64_t GROUP_LIST_SPARSE_M = 2;

constexpr size_t MAX_FM_DIM = 6;
constexpr size_t MIN_FM_DIM = 2;
constexpr size_t SPLIT_M_SINGLE_WEIGHT_DIM = 3;
constexpr size_t SPLIT_K_SINGLE_WEIGHT_DIM = 2;
// mx dim num
constexpr size_t MX_SPLIT_M_SINGLE_X_DIM = 2;
constexpr size_t MX_SPLIT_M_SINGLE_WEIGHT_DIM = 3;
constexpr size_t MX_SPLIT_M_SCALE_DIM = 3;
constexpr size_t MX_SPLIT_M_PER_TOKEN_SCALE_DIM = 2;
constexpr size_t MX_SPLIT_K_SINGLE_X_DIM = 2;
constexpr size_t MX_SPLIT_K_SINGLE_WEIGHT_DIM = 2;
constexpr size_t MX_SPLIT_K_SCALE_DIM = 3;
constexpr size_t MX_SPLIT_K_PER_TOKEN_SCALE_DIM = 3;

constexpr size_t MX_TUPLE_X_DIM_INDEX = 0;
constexpr size_t MX_TUPLE_WEIGHT_DIM_INDEX = 1;
constexpr size_t MX_TUPLE_SCALE_DIM_INDEX = 2;
constexpr size_t MX_TUPLE_PERTOKENSCALE_DIM_INDEX = 3;
constexpr size_t MX_TUPLE_GROUP_NUMBER_DIM_INDEX = 4;

constexpr int64_t PERTILE_GROUP_SIZE = 128;
constexpr int64_t MXFP_DIVISOR_SIZE = 64;
constexpr int64_t MXFP_MULTI_BASE_SIZE = 2;
constexpr int64_t EVEN_FACTOR = 2;
constexpr int64_t LAST_TOW_DIM_INDEX = 2;

constexpr int64_t N_K_MAX_VALUE_WEIGHT_QUANT = 65535;
constexpr int64_t N_K_ALIGN_VALUE_WEIGHT_QUANT = 32;

enum class GMMApiVersion : uint32_t {
    V1 = 1,
    V2 = 2,
    V3 = 3,
    V4 = 4,
    V5 = 5,
    WeightNz = 6
};

struct GroupedMatmulParams {
    const aclTensorList *x = nullptr;
    const aclTensorList *weight = nullptr;
    const aclTensorList *biasOptional = nullptr;
    const aclIntArray *groupListOptional = nullptr;
    const aclTensor *groupTensorOptional = nullptr;
    const aclTensorList *scaleOptional = nullptr;
    const aclTensorList *offsetOptional = nullptr;
    const aclTensorList *antiquantScaleOptional = nullptr;
    const aclTensorList *antiquantOffsetOptional = nullptr;
    const aclTensorList *perTokenScaleOptional = nullptr;
    const aclTensorList *activationInputOptional = nullptr;
    const aclTensorList *activationQuantScaleOptional = nullptr;
    const aclTensorList *activationQuantOffsetOptional = nullptr;
    int64_t splitItem = 0;
    int64_t groupListType = 0;
    int64_t activeType = 0;
    bool transposeWeight = false;
    bool transposeX = false;
    bool isSingleWeight = false;
    GMMApiVersion apiVersion = GMMApiVersion::V1;
    int64_t groupType = -1;
    aclIntArray *tuningConfigOptional = nullptr;
    const aclTensorList *y = nullptr;
    const aclTensorList *activationFeatureOutOptional = nullptr;
    const aclTensorList *dynQuantScaleOutOptional = nullptr;
    DataType xDtype = DataType::DT_FLOAT16;
};

const std::map<DataType, aclDataType> BIAS_DTYPE {
    {DataType::DT_FLOAT16, aclDataType::ACL_FLOAT16},
    {DataType::DT_BF16, aclDataType::ACL_FLOAT},
    {DataType::DT_INT8, aclDataType::ACL_INT32},
    {DataType::DT_FLOAT, aclDataType::ACL_FLOAT},
    {DataType::DT_FLOAT8_E4M3FN, aclDataType::ACL_FLOAT},
    {DataType::DT_FLOAT8_E5M2, aclDataType::ACL_FLOAT},
    {DataType::DT_HIFLOAT8, aclDataType::ACL_FLOAT},
    {DataType::DT_INT4, aclDataType::ACL_FLOAT16}
};

const std::map<DataType, std::string> DTYPE_STRING{
    {DataType::DT_FLOAT16, "FLOAT16"},
    {DataType::DT_BF16, "BF16"},
    {DataType::DT_INT8, "INT8"},
    {DataType::DT_INT4, "INT4"},
    {DataType::DT_FLOAT, "FLOAT"},
    {DataType::DT_FLOAT8_E4M3FN, "FLOAT8_E4M3FN"},
    {DataType::DT_FLOAT8_E5M2, "FLOAT8_E5M2"},
    {DataType::DT_HIFLOAT8, "HIFLOAT8"}
};

const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16,
                                                                DataType::DT_BF16};

bool IsTransposeLastTwoDims(const aclTensor *tensor);
bool IsTransposeForPertoken(const aclTensor *tensor);
}
#endif