/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_fa_case.cpp
 * \brief FlashAttentionScore / FlashAttentionScoreGrad Aclnn 测试用例.
 */

#include "aclnn_fa_case.h"
#include "tests/utils/log.h"
#include "aclnnop/aclnn_flash_attention_score.h"
#include "aclnnop/aclnn_flash_attention_score_grad.h"

using namespace ascendc::op::test::fa;

bool FasTilingRunCbf(void *curCase, uint64_t *workSpaceSize, aclOpExecutor **opExecutor)
{
    auto *cs = static_cast<AclnnFaCase *>(curCase);
    auto *param = &cs->param;

    aclnnStatus ret;
    if (!param->IsUnPaddingAttention()) {
        ret = aclnnFlashAttentionScoreGetWorkspaceSize(
            param->aclnnQuery.GetAclTensor(), param->aclnnKey.GetAclTensor(), param->aclnnValue.GetAclTensor(),
            param->aclnnPse.GetAclTensor(), param->aclnnDropMask.GetAclTensor(), param->aclnnPaddingMask.GetAclTensor(),
            param->aclnnAttenMask.GetAclTensor(), param->aclnnPrefixIntAry, param->scale, param->keepProb,
            param->preTokens, param->nxtTokens, param->n1, (char *)param->layout.c_str(), param->innerPrecise,
            param->sparseMode, param->aclnnSoftmaxMax.GetAclTensor(), param->aclnnSoftmaxSum.GetAclTensor(),
            param->aclnnSoftmaxRes.GetAclTensor(), param->aclnnAttenRes.GetAclTensor(), workSpaceSize, opExecutor);
        LOG_IF(ret != ACL_SUCCESS, LOG_ERR("aclnnFlashAttentionScoreGetWorkspaceSize failed, ERROR: %d", ret));
    } else {
        ret = aclnnFlashAttentionVarLenScoreGetWorkspaceSize(
            param->aclnnQuery.GetAclTensor(), param->aclnnKey.GetAclTensor(), param->aclnnValue.GetAclTensor(),
            param->aclnnPse.GetAclTensor(), param->aclnnDropMask.GetAclTensor(), param->aclnnPaddingMask.GetAclTensor(),
            param->aclnnAttenMask.GetAclTensor(), param->aclnnPrefixIntAry, param->aclnnActualSeqQLenIntAry,
            param->aclnnActualSeqKvLenIntAry, param->scale, param->keepProb, param->preTokens, param->nxtTokens,
            param->n1, (char *)param->layout.c_str(), param->innerPrecise, param->sparseMode,
            param->aclnnSoftmaxMax.GetAclTensor(), param->aclnnSoftmaxSum.GetAclTensor(),
            param->aclnnSoftmaxRes.GetAclTensor(), param->aclnnAttenRes.GetAclTensor(), workSpaceSize, opExecutor);
        LOG_IF(ret != ACL_SUCCESS, LOG_ERR("aclnnFlashAttentionVarLenScoreGetWorkspaceSize failed, ERROR: %d", ret));
    }
    return ret == ACL_SUCCESS;
}

bool FasKernelRunCbf(void *curCase)
{
    auto *cs = static_cast<AclnnFaCase *>(curCase);
    auto *param = &cs->param;
    auto *ctx = &cs->forwardCtx;

    aclnnStatus ret;
    if (!param->IsUnPaddingAttention()) {
        ret = aclnnFlashAttentionScore(ctx->GetWorkspacePtr(), ctx->GetWorkspaceSize(), ctx->GetAclOpExecutor(),
                                       ctx->GetAclRtStream());
        LOG_IF(ret != ACL_SUCCESS, LOG_ERR("aclnnFlashAttentionScore failed, ERROR: %d", ret));
    } else {
        ret = aclnnFlashAttentionVarLenScore(ctx->GetWorkspacePtr(), ctx->GetWorkspaceSize(), ctx->GetAclOpExecutor(),
                                             ctx->GetAclRtStream());
        LOG_IF(ret != ACL_SUCCESS, LOG_ERR("aclnnFlashAttentionVarLenScore failed, ERROR: %d", ret));
    }
    return ret == ACL_SUCCESS;
}

bool FagTilingRunCbf(void *curCase, uint64_t *workSpaceSize, aclOpExecutor **opExecutor)
{
    auto *cs = static_cast<AclnnFaCase *>(curCase);
    auto *param = &cs->param;

    aclnnStatus ret;
    if (!param->IsUnPaddingAttention()) {
        ret = aclnnFlashAttentionScoreGradGetWorkspaceSize(
            param->aclnnQuery.GetAclTensor(), param->aclnnKey.GetAclTensor(), param->aclnnValue.GetAclTensor(),
            param->aclnnDy.GetAclTensor(), param->aclnnPse.GetAclTensor(), param->aclnnDropMask.GetAclTensor(),
            param->aclnnPaddingMask.GetAclTensor(), param->aclnnAttenMask.GetAclTensor(),
            param->aclnnSoftmaxMax.GetAclTensor(), param->aclnnSoftmaxSum.GetAclTensor(),
            param->aclnnSoftmaxRes.GetAclTensor(), param->aclnnAttenRes.GetAclTensor(), param->aclnnPrefixIntAry,
            param->scale, param->keepProb, param->preTokens, param->nxtTokens, param->n1, (char *)param->layout.c_str(),
            param->innerPrecise, param->sparseMode, param->aclnnDq.GetAclTensor(), param->aclnnDk.GetAclTensor(),
            param->aclnnDv.GetAclTensor(), param->aclnnDpse.GetAclTensor(), workSpaceSize, opExecutor);
        LOG_IF(ret != ACL_SUCCESS, LOG_ERR("aclnnFlashAttentionScoreGradGetWorkspaceSize failed, ERROR: %d", ret));
    } else {
        ret = aclnnFlashAttentionUnpaddingScoreGradGetWorkspaceSize(
            param->aclnnQuery.GetAclTensor(), param->aclnnKey.GetAclTensor(), param->aclnnValue.GetAclTensor(),
            param->aclnnDy.GetAclTensor(), param->aclnnPse.GetAclTensor(), param->aclnnDropMask.GetAclTensor(),
            param->aclnnPaddingMask.GetAclTensor(), param->aclnnAttenMask.GetAclTensor(),
            param->aclnnSoftmaxMax.GetAclTensor(), param->aclnnSoftmaxSum.GetAclTensor(),
            param->aclnnSoftmaxRes.GetAclTensor(), param->aclnnAttenRes.GetAclTensor(), param->aclnnPrefixIntAry,
            param->aclnnActualSeqQLenIntAry, param->aclnnActualSeqKvLenIntAry, param->scale, param->keepProb,
            param->preTokens, param->nxtTokens, param->n1, (char *)param->layout.c_str(), param->innerPrecise,
            param->sparseMode, param->aclnnDq.GetAclTensor(), param->aclnnDk.GetAclTensor(),
            param->aclnnDv.GetAclTensor(), param->aclnnDpse.GetAclTensor(), workSpaceSize, opExecutor);
        LOG_IF(ret != ACL_SUCCESS,
               LOG_ERR("aclnnFlashAttentionUnpaddingScoreGradGetWorkspaceSize failed, ERROR: %d", ret));
    }
    return ret == ACL_SUCCESS;
}

bool FagKernelRunCbf(void *curCase)
{
    auto *cs = static_cast<AclnnFaCase *>(curCase);
    auto *param = &cs->param;
    auto *ctx = &cs->reverseCtx;

    aclnnStatus ret;
    if (!param->IsUnPaddingAttention()) {
        ret = aclnnFlashAttentionScoreGrad(ctx->GetWorkspacePtr(), ctx->GetWorkspaceSize(), ctx->GetAclOpExecutor(),
                                           ctx->GetAclRtStream());
        LOG_IF(ret != ACL_SUCCESS, LOG_ERR("aclnnFlashAttentionScoreGrad failed, ERROR: %d", ret));
    } else {
        ret = aclnnFlashAttentionUnpaddingScoreGrad(ctx->GetWorkspacePtr(), ctx->GetWorkspaceSize(),
                                                    ctx->GetAclOpExecutor(), ctx->GetAclRtStream());
        LOG_IF(ret != ACL_SUCCESS, LOG_ERR("aclnnFlashAttentionUnpaddingScoreGrad failed, ERROR: %d", ret));
    }
    return ret == ACL_SUCCESS;
}

AclnnFaCase::AclnnFaCase(int32_t deviceId)
    : AclnnFaCase(deviceId, "Undefined", true, "", OpInfo(), OpInfo(), AclnnFaParam(), kTilingTemplatePriority_Invalid)
{
}

AclnnFaCase::AclnnFaCase(const char *name, bool enable, const char *dbgInfo, OpInfo forward, OpInfo reverse,
                         AclnnFaParam param, int32_t tilingTemplatePriority)
    : AclnnFaCase(kDefaultDeviceId, name, enable, dbgInfo, forward, reverse, param, tilingTemplatePriority)
{
}

AclnnFaCase::AclnnFaCase(int32_t deviceId, const char *name, bool enable, const char *dbgInfo, OpInfo forward,
                         OpInfo reverse, AclnnFaParam param, int32_t tilingTemplatePriority)
    : AclnnCase(deviceId, name, enable, dbgInfo, tilingTemplatePriority), forward(std::move(forward)),
      reverse(std::move(reverse)), param(std::move(param))
{
    this->forward.name = "FlashAttentionScore";
    this->reverse.name = "FlashAttentionScoreGrad";
}

bool AclnnFaCase::Run()
{
    if (!enable) {
        return true;
    }
    if (!forward.ProcessTiling(name)) {
        return false;
    }
    if (!forward.ProcessKernel(name)) {
        return false;
    }
    if (!reverse.ProcessTiling(name)) {
        return false;
    }
    if (!reverse.ProcessKernel(name)) {
        return false;
    }
    return true;
}

bool AclnnFaCase::InitParam()
{
    return param.Init();
}

bool AclnnFaCase::InitOpInfo()
{
    auto rst = forwardCtx.SetOpName(this->forward.name.c_str());
    rst = rst && forwardCtx.SetTilingRunCbf(FasTilingRunCbf);
    rst = rst && forwardCtx.SetKernelRunCbf(FasKernelRunCbf);
    rst = rst && forwardCtx.SetOutputs(
                     {&param.aclnnSoftmaxMax, &param.aclnnSoftmaxSum, &param.aclnnSoftmaxRes, &param.aclnnAttenRes});
    rst = rst && forward.SetContext(&forwardCtx);
    rst = rst && reverseCtx.SetOpName(this->reverse.name.c_str());
    rst = rst && reverseCtx.SetTilingRunCbf(FagTilingRunCbf);
    rst = rst && reverseCtx.SetKernelRunCbf(FagKernelRunCbf);
    rst = rst && reverseCtx.SetOutputs({&param.aclnnDq, &param.aclnnDk, &param.aclnnDv, &param.aclnnDpse});
    rst = rst && reverse.SetContext(&reverseCtx);
    return rst;
}
