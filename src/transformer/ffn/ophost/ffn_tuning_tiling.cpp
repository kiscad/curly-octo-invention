/**
 * Copyright (c) 2023-2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ffn_tuning_tiling.cpp
 * \brief
 */

#include "ffn_tuning_tiling.h"
#include <algorithm>
#include <cassert>

#include "error/ops_error.h"

namespace tuningtiling {
constexpr uint32_t X_INDEX = 0;
constexpr uint32_t WEIGHT1_INDEX = 1;
constexpr uint32_t TOKENS_ARR_INDEX = 3;
constexpr uint32_t MAX_UINT32 = 4294967295;
 
template <typename T>
bool AppendTensorDataToVecFFN(const gert::Tensor* tensor, const size_t& size,
                              int32_t dataVec[])
{
    const T* value = tensor->GetData<T>();
    // check whether value is empty
    const bool emptyValue = value == nullptr;
    OPS_ERR_IF(emptyValue, OPS_REPORT_VECTOR_INNER_ERR("FFNTuningTiling", "tensor value is empty."),
               return false);
    for (size_t i = 0; i < size; i++) {
        dataVec[i] = static_cast<int32_t>(value[i]);
    }
    return true;
}

void FindMaxTwoTokensFFN(int32_t tokensArrRepoFFN[], uint32_t expertNumRepoFFN, int32_t maxTwoTokensRepoFFN[])
{
    maxTwoTokensRepoFFN[0] = 0;
    maxTwoTokensRepoFFN[1] = 0;
    for (size_t i = 0; i < expertNumRepoFFN; ++i) {
        if (tokensArrRepoFFN[i] >= maxTwoTokensRepoFFN[0]) {
            maxTwoTokensRepoFFN[1] = maxTwoTokensRepoFFN[0];
            maxTwoTokensRepoFFN[0] = tokensArrRepoFFN[i];
        } else if (tokensArrRepoFFN[i] > maxTwoTokensRepoFFN[1]) {
            maxTwoTokensRepoFFN[1] = tokensArrRepoFFN[i];
        }
    }
}

// get bsFFN(batch shape) of weight
void GetBsRepoFFN(const gert::StorageShape* xShape, uint32_t& bsFFN)
{
    uint64_t tempBs = xShape->GetStorageShape().GetDim(0);
    size_t dimNum = xShape->GetStorageShape().GetDimNum() - 1 >= 0 ? xShape->GetStorageShape().GetDimNum() - 1 : 0;
    for (size_t i = 1; i < dimNum; i++) {
        tempBs *= xShape->GetStorageShape().GetDim(i);
    }
    if (tempBs < MAX_UINT32) {
        bsFFN = tempBs;
    }
}
 
// define the function to adjust and tiling the FFN when GetBankKeyConvertFunc() is used in update
bool TilingForFFNWithAscendC(const gert::TilingContext* context, std::shared_ptr<void>& inputArgs, size_t& size)
{
    OPS_ERR_IF(context == nullptr, OPS_REPORT_VECTOR_INNER_ERR("FFNTuningTiling", "Input context is nullptr."),
               return false);
  
    std::shared_ptr<FFNInputArgs> input = std::make_shared<FFNInputArgs>();
  
    OPS_ERR_IF(input == nullptr, OPS_REPORT_VECTOR_INNER_ERR("FFNTuningTiling", "FFN input ptr is nullptr."),
               return false);
  
    const gert::StorageShape* xShape = context->GetInputShape(X_INDEX);
    OPS_ERR_IF(xShape == nullptr, OPS_REPORT_VECTOR_INNER_ERR("FFNTuningTiling", "x InputShape is nullptr."),
               return false);
    const gert::StorageShape* weight1Shape = context->GetInputShape(WEIGHT1_INDEX);
    OPS_ERR_IF(weight1Shape == nullptr, OPS_REPORT_VECTOR_INNER_ERR("FFNTuningTiling", "weight1 InputShape is nullptr."),
               return false);
    auto tokensArrTensor = context->GetInputTensor(TOKENS_ARR_INDEX);
    OPS_ERR_IF(tokensArrTensor == nullptr, OPS_REPORT_VECTOR_INNER_ERR("FFNTuningTiling", "tokensArrTensor is nullptr."),
               return false);

    uint32_t bsFFN = 0;
    int32_t maxTwoTokensRepoFFN[2] = {0, 0};
    uint32_t totalTokensRepoFFN = 0;
    uint32_t nRepoFFN = 0;
    uint32_t hRepoFFN = 0;
    uint32_t expertNumRepoFFN = 0;
    uint32_t maxTokensRepoFFN = 0;
    int32_t tokensArrRepoFFN[MAX_EXPERT_NUM_FFN_TILING] = {0};
  
    // high-dimension input fuses m-axis
    GetBsRepoFFN(xShape, bsFFN);  // get bsFFN
  
    totalTokensRepoFFN = bsFFN;
    nRepoFFN = weight1Shape->GetStorageShape().GetDim(2);  // 2: the index of nRepoFFN in weight(E, K, nRepoFFN)
    hRepoFFN = xShape->GetStorageShape().GetDim(xShape->GetStorageShape().GetDimNum() - 1);
    expertNumRepoFFN = tokensArrTensor->GetShapeSize();
    bool ret = AppendTensorDataToVecFFN<int64_t>(tokensArrTensor, expertNumRepoFFN, tokensArrRepoFFN);
    OPS_ERR_IF(ret == false, OPS_REPORT_VECTOR_INNER_ERR("FFNTuningTiling", "run AppendTensorDataToVecFFN faild."),
               return false);
    FindMaxTwoTokensFFN(tokensArrRepoFFN, expertNumRepoFFN, maxTwoTokensRepoFFN);
    maxTokensRepoFFN = maxTwoTokensRepoFFN[0];
  
    input->totalTokensRepoFFN = totalTokensRepoFFN;
    input->nRepoFFN = nRepoFFN;
    input->hRepoFFN = hRepoFFN;
    input->expertNumRepoFFN = expertNumRepoFFN;
    input->maxTokensRepoFFN = maxTokensRepoFFN;
    for (size_t i = 0; i < MAX_EXPERT_NUM_FFN_TILING; ++i) {
        input->tokensArrRepoFFN[i] = tokensArrRepoFFN[i];
    }
  
    inputArgs = input;
    size = sizeof(FFNInputArgs);
  
    return true;
}

REGISTER_OP_BANK_KEY_CONVERT_FUN_V2(FFN, TilingForFFNWithAscendC);
 
DECLARE_STRUCT_RELATE_WITH_OP_V2(FFN, FFNInputArgs,
totalTokensRepoFFN, nRepoFFN, hRepoFFN, expertNumRepoFFN, maxTokensRepoFFN, tokensArrRepoFFN);
 
REGISTER_TUNING_TILING_CLASS(FFN, FfnTunnerTiling);
REGISTER_TUNING_TILING_CLASS(MatmulTunnerTiling, MatmulTunnerTiling);
}  // namespace tuningtiling