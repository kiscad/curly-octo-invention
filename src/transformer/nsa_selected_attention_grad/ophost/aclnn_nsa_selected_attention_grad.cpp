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
 * \file aclnn_nsa_selected_attention_grad.cpp
 * \brief
 */

#include "aclnn_nsa_selected_attention_grad.h"

#include <dlfcn.h>
#include <new>

#include "nsa_selected_attention_grad.h"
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
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/pad.h"
#include "aclnn_kernels/slice.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

struct NsaSelectedAttentionGradParams {
    const aclTensor *query = nullptr;
    const aclTensor *key = nullptr;
    const aclTensor *value = nullptr;
    const aclTensor *attentionOut = nullptr;
    const aclTensor *attentionOutGrad = nullptr;
    const aclTensor *softmaxMax = nullptr;
    const aclTensor *softmaxSum = nullptr;
    const aclTensor *topkIndices = nullptr;
    const aclIntArray *actualSeqQLenOptional = nullptr;
    const aclIntArray *actualSeqKvLenOptional = nullptr;
    const aclTensor *attenMaskOptional = nullptr;
    double scaleValue;
    int64_t selectedBlockSize;
    int64_t selectedBlockCount;
    int64_t headNum;
    char *inputLayout;
    int64_t sparseMode;
    const aclTensor *dqOut = nullptr;
    const aclTensor *dkOut = nullptr;
    const aclTensor *dvOut = nullptr;
};

struct NsagShapeInfo {
    int64_t dqkDim;
    int64_t dvDim;
    bool needPadDimD;
};

static inline const aclTensor *GenerateNsagPaddings(int32_t dimNum, int32_t padNum, aclOpExecutor *executor)
{
    // 2代表每根轴的前后都可以补0
    FVector<int64_t> padVec(dimNum * 2, 0);
    padVec[padVec.size() - 1] = padNum;

    auto padArray = executor->AllocIntArray(padVec.data(), padVec.size());
    if (padArray == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Try alloc padVec failed");
        return nullptr;
    }

    auto padTensor = executor->ConvertToTensor(padArray, DataType::DT_INT64);
    return padTensor;
}

static aclnnStatus PaddingNsagValueDim(const aclTensor **key, const aclTensor **value,
                                       const aclTensor **attentionOutGrad, const aclTensor **attentionOut,
                                       NsagShapeInfo nsagShape, aclOpExecutor *executor)
{
    if (!(nsagShape.needPadDimD)) {
        return ACLNN_SUCCESS;
    }
    auto paddings = GenerateNsagPaddings(3, nsagShape.dqkDim - nsagShape.dvDim, executor);

    *value = l0op::Pad(*value, paddings, executor);
    CHECK_RET(*value != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *attentionOutGrad = l0op::Pad(*attentionOutGrad, paddings, executor);
    CHECK_RET(*attentionOutGrad != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *attentionOut = l0op::Pad(*attentionOut, paddings, executor);
    CHECK_RET(*attentionOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    return ACLNN_SUCCESS;
}


static aclnnStatus SliceNsagDvOut(std::array<const aclTensor *, l0op::NSA_GRAD_OUTPUT_CNT> &nsagOut,
                                  NsagShapeInfo nsagShape, aclOpExecutor *executor)
{
    if (!(nsagShape.needPadDimD)) {
        return ACLNN_SUCCESS;
    }


    FVector<int64_t, MAX_DIM_NUM> dvOutSizeVector = ToShapeVector(nsagOut[2]->GetViewShape());
    dvOutSizeVector.back() -= nsagShape.dqkDim - nsagShape.dvDim;
    auto dvOutSize = executor->AllocIntArray(dvOutSizeVector.data(), dvOutSizeVector.size());
    FVector<int64_t, 3> offsets(3, 0);

    nsagOut[2] = l0op::Slice(nsagOut[2], executor->AllocIntArray(offsets.data(), offsets.size()), dvOutSize,
                             executor); // 2: dv
    CHECK_RET(nsagOut[2] != nullptr, ACLNN_ERR_INNER_NULLPTR);

    return ACLNN_SUCCESS;
}


static aclnnStatus CheckParams(const NsaSelectedAttentionGradParams &params)
{
    CHECK_COND(params.query != nullptr, ACLNN_ERR_PARAM_NULLPTR, "query must not be nullptr.");
    CHECK_COND(params.key != nullptr, ACLNN_ERR_PARAM_NULLPTR, "key must not be nullptr.");
    CHECK_COND(params.value != nullptr, ACLNN_ERR_PARAM_NULLPTR, "value must not be nullptr.");
    CHECK_COND(params.attentionOut != nullptr, ACLNN_ERR_PARAM_NULLPTR, "attentionOut must not be nullptr.");
    CHECK_COND(params.attentionOutGrad != nullptr, ACLNN_ERR_PARAM_NULLPTR, "attentionOutGrad must not be nullptr.");
    CHECK_COND(params.softmaxMax != nullptr, ACLNN_ERR_PARAM_NULLPTR, "softmaxMax must not be nullptr.");
    CHECK_COND(params.softmaxSum != nullptr, ACLNN_ERR_PARAM_NULLPTR, "softmaxSum must not be nullptr.");
    CHECK_COND(params.topkIndices != nullptr, ACLNN_ERR_PARAM_NULLPTR, "topkIndices must not be nullptr.");
    CHECK_COND(params.dqOut != nullptr, ACLNN_ERR_PARAM_NULLPTR, "dqOut must not be nullptr.");
    CHECK_COND(params.dkOut != nullptr, ACLNN_ERR_PARAM_NULLPTR, "dkOut must not be nullptr.");
    CHECK_COND(params.dvOut != nullptr, ACLNN_ERR_PARAM_NULLPTR, "dvOut must not be nullptr.");
    return ACLNN_SUCCESS;
}

aclnnStatus ContiguousAndNsaSelectedAttentionGrad(const NsaSelectedAttentionGradParams &params, aclOpExecutor *executor,
                                                  const aclTensor *dqOut, const aclTensor *dkOut,
                                                  const aclTensor *dvOut)
{
    auto keyShape = params.key->GetViewShape();
    auto valueShape = params.value->GetViewShape();
    NsagShapeInfo nsagShape;
    nsagShape.dqkDim = keyShape.GetDim(2);
    nsagShape.dvDim = valueShape.GetDim(2);
    nsagShape.needPadDimD = false;

    auto queryContiguous = l0op::Contiguous(params.query, executor);
    CHECK_RET(queryContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto keyContiguous = l0op::Contiguous(params.key, executor);
    CHECK_RET(keyContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto valueContiguous = l0op::Contiguous(params.value, executor);
    CHECK_RET(valueContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto attentionOutContiguous = l0op::Contiguous(params.attentionOut, executor);
    CHECK_RET(attentionOutContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto attentionOutGradContiguous = l0op::Contiguous(params.attentionOutGrad, executor);
    CHECK_RET(attentionOutGradContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto softmaxMaxContiguous = l0op::Contiguous(params.softmaxMax, executor);
    CHECK_RET(softmaxMaxContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto softmaxSumContiguous = l0op::Contiguous(params.softmaxSum, executor);
    CHECK_RET(softmaxSumContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto topkIndicesContiguous = l0op::Contiguous(params.topkIndices, executor);
    CHECK_RET(topkIndicesContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor *attenMaskOptionalContiguous = nullptr;
    if (params.attenMaskOptional != nullptr) {
        attenMaskOptionalContiguous = l0op::Contiguous(params.attenMaskOptional, executor);
        CHECK_RET(attenMaskOptionalContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    string inputLayoutStr = op::ToString(params.inputLayout).GetString();
    CHECK_RET(inputLayoutStr == "TND", ACLNN_ERR_INNER_NULLPTR);

    if (nsagShape.dqkDim != nsagShape.dvDim) {
        nsagShape.needPadDimD = true;
    }

    // 特定情况下，KV Dim不等长时，将HeadDim Padding到与K相同
    auto ret = PaddingNsagValueDim(&keyContiguous, &valueContiguous, &attentionOutGradContiguous,
                                   &attentionOutContiguous, nsagShape, executor);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // call l0 interface
    auto result = l0op::NsaSelectedAttentionGrad(
        queryContiguous, keyContiguous, valueContiguous, attentionOutContiguous, attentionOutGradContiguous,
        softmaxMaxContiguous, softmaxSumContiguous, topkIndicesContiguous, params.actualSeqQLenOptional,
        params.actualSeqKvLenOptional, attenMaskOptionalContiguous, params.scaleValue, params.selectedBlockCount,
        params.selectedBlockSize, params.headNum, inputLayoutStr.c_str(), params.sparseMode, executor);
    // convert output tensor to contiguous tensor
    CHECK_RET(result[0] != nullptr && result[1] != nullptr && result[2] != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // KV不等长时，将dVOut HeadDim还原
    ret = SliceNsagDvOut(result, nsagShape, executor);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto viewCopyResult = l0op::ViewCopy(result[0], dqOut, executor);
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    viewCopyResult = l0op::ViewCopy(result[1], dkOut, executor);
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    viewCopyResult = l0op::ViewCopy(result[2], dvOut, executor);
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnNsaSelectedAttentionGradGetWorkspaceSize(
    const aclTensor *query, const aclTensor *key, const aclTensor *value, const aclTensor *attentionOut,
    const aclTensor *attentionOutGrad, const aclTensor *softmaxMax, const aclTensor *softmaxSum,
    const aclTensor *topkIndices, const aclIntArray *actualSeqQLenOptional, const aclIntArray *actualSeqKvLenOptional,
    const aclTensor *attenMaskOptional, double scaleValue, int64_t selectedBlockSize, int64_t selectedBlockCount,
    int64_t headNum, char *inputLayout, int64_t sparseMode, const aclTensor *dqOut, const aclTensor *dkOut,
    const aclTensor *dvOut, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    L2_DFX_PHASE_1(aclnnNsaSelectedAttentionGrad,
                   DFX_IN(query, key, value, attentionOut, attentionOutGrad, softmaxMax, softmaxSum, topkIndices,
                          actualSeqQLenOptional, actualSeqKvLenOptional, attenMaskOptional, scaleValue,
                          selectedBlockSize, selectedBlockCount, headNum, inputLayout, sparseMode),
                   DFX_OUT(dqOut, dkOut, dvOut));
    NsaSelectedAttentionGradParams params{query,
                                          key,
                                          value,
                                          attentionOut,
                                          attentionOutGrad,
                                          softmaxMax,
                                          softmaxSum,
                                          topkIndices,
                                          actualSeqQLenOptional,
                                          actualSeqKvLenOptional,
                                          attenMaskOptional,
                                          scaleValue,
                                          selectedBlockSize,
                                          selectedBlockCount,
                                          headNum,
                                          inputLayout,
                                          sparseMode,
                                          dqOut,
                                          dkOut,
                                          dvOut};
    // check params
    aclnnStatus ret = CheckParams(params);
    CHECK_COND(ret == ACLNN_SUCCESS, ret, "aclnnNsaSelectedAttentionGradGetWorkspaceSize checkParams failed.");
    // create OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    if (query->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    // call l0 interface
    ret = ContiguousAndNsaSelectedAttentionGrad(params, uniqueExecutor.get(), dqOut, dkOut, dvOut);
    CHECK_COND(ret == ACLNN_SUCCESS, ret, "ContiguousAndNsaSelectedAttentionGrad failed.");
    // get workspace size
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnNsaSelectedAttentionGrad(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                          aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnNsaSelectedAttentionGrad);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif