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
    virtual bool InitEnv();
};
} // namespace ascendc::op::test::utils
