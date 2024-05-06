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
 * \file aclnn_context.h
 * \brief  提供 Aclnn Tiling / Kernel 阶段上下文功能, 辅助 Tiling / Kernel 运行.
 */

#pragma once

#include "tests/utils/context_intf.h"
#include <aclnn/aclnn_base.h>

namespace ascendc::op::test::utils {

class AclnnContext : public ascendc::op::test::utils::ContextIntf {
public:
    /**
     * Tiling 运行回调函数
     */
    typedef bool (*TilingRunCbf)(void *curCase, uint64_t *workSpaceSize, aclOpExecutor **opExecutor);
    typedef bool (*KernelRunCbf)(void *curCase);

public:
    AclnnContext() = default;
    ~AclnnContext() override;

    /* 属性设置 */
    [[maybe_unused]] [[nodiscard]] bool SetTilingRunCbf(TilingRunCbf cbf);
    [[maybe_unused]] [[nodiscard]] bool SetKernelRunCbf(KernelRunCbf cbf);

    aclrtStream GetAclRtStream() const;
    aclOpExecutor *GetAclOpExecutor() const;

    /* Tiling */
    bool RunTiling() override;

protected:
    TilingRunCbf tilingRunCbf_ = nullptr;
    KernelRunCbf kernelRunCbf_ = nullptr;
    aclrtStream aclrtStream_ = nullptr;
    aclOpExecutor *aclOpExecutor_ = nullptr;

protected:
    bool RunKernelProcess() override;
    uint8_t *AllocWorkspaceImpl(uint64_t size) override;
    void FreeWorkspaceImpl(uint8_t *ptr) override;

private:
    void Destroy();
};

} // namespace ascendc::op::test::utils
