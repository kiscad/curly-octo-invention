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
 * \file aclnn_case.cpp
 * \brief  Aclnn 测试用例.
 */

#include "tests/utils/aclnn_case.h"
#include <acl/acl.h>
#include "tests/utils/log.h"

using namespace ascendc::op::test::utils;

AclnnCase::AclnnCase(int32_t deviceId) : Case(), m_deviceId(deviceId), m_aclrtContext(nullptr)
{
}

AclnnCase::AclnnCase(const char *name, bool enable, const char *dbgInfo, int32_t tilingTemplatePriority)
    : AclnnCase(kDefaultDeviceId, name, enable, dbgInfo, tilingTemplatePriority)
{
}

AclnnCase::AclnnCase(int32_t deviceId, const char *name, bool enable, const char *dbgInfo,
                     int32_t tilingTemplatePriority)
    : Case(name, enable, dbgInfo, tilingTemplatePriority), m_deviceId(deviceId), m_aclrtContext(nullptr)
{
}

AclnnCase::~AclnnCase()
{
    bool ret;
    if (m_aclrtContext != nullptr) {
        ret = aclrtDestroyContext(m_aclrtContext);
        LOG_IF_EXPR(ret != ACL_SUCCESS, LOG_ERR("aclrtDestroyContext failed, ERROR: %d", ret), return);
    }
    if (m_aclRtSetDevice) {
        ret = aclrtResetDevice(m_deviceId);
        LOG_IF_EXPR(ret != ACL_SUCCESS, LOG_ERR("aclrtResetDevice failed, ERROR: %d", ret), return);
    }
    if (m_aclInit) {
        ret = aclFinalize();
        LOG_IF_EXPR(ret != ACL_SUCCESS, LOG_ERR("aclFinalize failed, ERROR: %d", ret), return);
    }
}

bool AclnnCase::Init()
{
    bool rst = this->InitEnv();
    rst = rst && Case::Init();
    return rst;
}

bool AclnnCase::InitEnv()
{
    /**
     * 固定写法，AscendCL初始化
     */
    auto ret = aclInit(nullptr);
    LOG_IF_EXPR(ret != ACL_SUCCESS, LOG_ERR("aclInit failed, ERROR: %d", ret), return false);
    m_aclInit = true;
    ret = aclrtSetDevice(m_deviceId);
    LOG_IF_EXPR(ret != ACL_SUCCESS, LOG_ERR("aclrtSetDevice[%d] failed, ERROR: %d", m_deviceId, ret), return false);
    m_aclRtSetDevice = true;
    ret = aclrtCreateContext(&m_aclrtContext, m_deviceId);
    LOG_IF_EXPR(ret != ACL_SUCCESS, LOG_ERR("aclrtCreateContext failed, ERROR: %d", ret), return false);
    ret = aclrtSetCurrentContext(m_aclrtContext);
    LOG_IF_EXPR(ret != ACL_SUCCESS, LOG_ERR("aclrtSetCurrentContext failed, ERROR: %d", ret), return false);
    return true;
}
