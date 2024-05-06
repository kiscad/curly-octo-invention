/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * ascendc_ops is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *
 * http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

/*!
 * \file aclnn_context.cpp
 * \brief  提供 Aclnn Tiling / Kernel 阶段上下文功能, 辅助 Tiling / Kernel 运行.
 */

#include "aclnn_context.h"
#include <acl/acl.h>
#include "tests/utils/log.h"
#include "tests/utils/case.h"

using namespace ascendc::op::test::utils;

AclnnContext::~AclnnContext()
{
    this->Destroy();
}

bool AclnnContext::SetTilingRunCbf(TilingRunCbf cbf)
{
    if (cbf == nullptr) {
        return false;
    }
    tilingRunCbf_ = cbf;
    return true;
}

bool AclnnContext::SetKernelRunCbf(KernelRunCbf cbf)
{
    if (cbf == nullptr) {
        return false;
    }
    kernelRunCbf_ = cbf;
    return true;
}

aclrtStream AclnnContext::GetAclRtStream() const
{
    return aclrtStream_;
}

aclOpExecutor *AclnnContext::GetAclOpExecutor() const
{
    return aclOpExecutor_;
}

bool AclnnContext::RunTiling()
{
    if (tilingRunCbf_ == nullptr) {
        LOG_ERR("Op[%s] TilingCbf nil", opName_.c_str());
        return false;
    }
    auto *curCase = ascendc::op::test::utils::Case::GetCurrentCase();
    if (curCase == nullptr) {
        LOG_ERR("Current case nil");
        return false;
    }
    if (!tilingRunCbf_(curCase, &workspaceSize_, &aclOpExecutor_)) {
        LOG_DBG("Op[%s] Run Tiling failed", opName_.c_str());
        aclOpExecutor_ = nullptr;
        return false;
    }
    return true;
}

bool AclnnContext::RunKernelProcess()
{
    if (aclrtStream_ == nullptr) {
        auto ret = aclrtCreateStream(&aclrtStream_);
        LOG_IF_EXPR(ret != ACL_SUCCESS, LOG_ERR("aclrtCreateStream failed, ERROR: %d", ret), return false);
    }
    auto *curCase = ascendc::op::test::utils::Case::GetCurrentCase();
    if (curCase == nullptr) {
        LOG_ERR("Current case nil");
        return false;
    }
    if (kernelRunCbf_ == nullptr) {
        LOG_ERR("Op[%s] KernelCbf nil", opName_.c_str());
        return false;
    }
    if (!kernelRunCbf_(curCase)) {
        LOG_DBG("Op[%s] Run Kernel failed", opName_.c_str());
        return false;
    }
    auto ret = aclrtSynchronizeStream(aclrtStream_);
    LOG_IF_EXPR(ret != ACL_SUCCESS, LOG_ERR("aclrtSynchronizeStream failed, ERROR: %d", ret), return false);
    return true;
}

uint8_t *AclnnContext::AllocWorkspaceImpl(uint64_t size)
{
    void *ptr = nullptr;
    auto ret = aclrtMalloc((void **)&ptr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    LOG_IF(ret != ACL_SUCCESS, LOG_ERR("aclrtMalloc failed, ERROR: %d", ret));
    return (uint8_t *)ptr;
}

void AclnnContext::FreeWorkspaceImpl(uint8_t *ptr)
{
    auto ret = aclrtFree(ptr);
    LOG_IF(ret != ACL_SUCCESS, LOG_ERR("aclrtFree failed, ERROR: %d", ret));
}

void AclnnContext::Destroy()
{
    if (aclrtStream_ != nullptr) {
        auto ret = aclrtDestroyStream(aclrtStream_);
        LOG_IF(ret != ACL_SUCCESS, LOG_ERR("aclrtDestroyStream failed, ERROR: %d", ret));
    }
    if (workspacePtr_ != nullptr) {
        this->FreeWorkspaceImpl(workspacePtr_);
        workspacePtr_ = nullptr;
    }
    workspaceSize_ = 0;
}
