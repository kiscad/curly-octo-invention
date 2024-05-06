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
 * \file aclnn_fa_case.h
 * \brief FlashAttentionScore / FlashAttentionScoreGrad Aclnn 测试用例.
 */

#pragma once

#include "aclnn_case.h"
#include "tests/utils/op_info.h"
#include "aclnn_context.h"
#include "aclnn_fa_param.h"

namespace ascendc::op::test::fa {

class AclnnFaCase : public ascendc::op::test::utils::AclnnCase {
public:
    using OpInfo = ascendc::op::test::utils::OpInfo;
    using AclnnContext = ascendc::op::test::utils::AclnnContext;

public:
    /* 算子控制信息 */
    OpInfo forward;
    OpInfo reverse;
    AclnnContext forwardCtx;
    AclnnContext reverseCtx;

    /* 输入/输出 参数 */
    AclnnFaParam param;

public:
    explicit AclnnFaCase(int32_t deviceId = kDefaultDeviceId);
    AclnnFaCase(const char *name, bool enable, const char *dbgInfo,
                int32_t tilingTemplatePriority = kTilingTemplatePriority_Invalid);
    AclnnFaCase(int32_t deviceId, const char *name, bool enable, const char *dbgInfo,
                int32_t tilingTemplatePriority = kTilingTemplatePriority_Invalid);

    bool Run() override;

protected:
    bool InitParam() override;

    bool InitOpInfo() override;
};

} // namespace ascendc::op::test::fa
