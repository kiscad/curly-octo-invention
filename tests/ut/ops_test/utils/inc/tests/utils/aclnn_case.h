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
 * \file aclnn_case.h
 * \brief  Aclnn 测试用例.
 */

#pragma once

#include "tests/utils/case.h"
#include <aclnn/aclnn_base.h>

namespace ascendc::op::test::utils {

class AclnnCase : public ascendc::op::test::utils::Case {
public:
    /**
     * 缺省 Device ID
     */
    static constexpr int32_t kDefaultDeviceId = 0;

public:
    /* 全局句柄 */
    int32_t m_deviceId = 0;
    aclrtContext m_aclrtContext = nullptr;

    explicit AclnnCase(int32_t deviceId = kDefaultDeviceId);
    AclnnCase(const char *name, bool enable, const char *dbgInfo,
              int32_t tilingTemplatePriority = kTilingTemplatePriority_Invalid);
    AclnnCase(int32_t deviceId, const char *name, bool enable, const char *dbgInfo,
              int32_t tilingTemplatePriority = kTilingTemplatePriority_Invalid);
    ~AclnnCase() override;

public:
    bool Init() override;

protected:
    bool m_aclInit = false;
    bool m_aclRtSetDevice = false;
    virtual bool InitEnv();
};
} // namespace ascendc::op::test::utils
