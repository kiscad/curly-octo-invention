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
 * \file case.h
 * \brief 测试用例.
 */

#pragma once

#include <vector>
#include <string>
#include <cstdint>

namespace ascendc::op::test::utils {

class Case {
public:
    /**
     * Tiling Template Priority 无效值
     */
    static constexpr int32_t kTilingTemplatePriority_Invalid = 0;

public:
    /**
     * 用例名
     */
    std::string name;

    /**
     * 用例根目录
     */
    std::string rootPath;

    /**
     * 用例是否使能
     *
     * \attention
     * 非使能用例会执行 Init 但 Run 流程会返回执行成功.
     */
    bool enable = true;

    /**
     * 诊断信息
     */
    std::string dbgInfo;

    /**
     * Tiling Template Priority
     */
    int32_t tilingTemplatePriority = kTilingTemplatePriority_Invalid;

public:
    Case();
    Case(const char *name, bool enable, const char *dbgInfo,
         int32_t tilingTemplatePriority = kTilingTemplatePriority_Invalid);
    virtual ~Case() = default;

    /**
     * 初始化用例
     */
    virtual bool Init();

    /**
     * 获取当前用例
     */
    static void *GetCurrentCase();

    /**
     * 执行用例
     */
    virtual bool Run() = 0;

protected:
    /**
     * 初始化参数
     */
    virtual bool InitParam() = 0;

    /**
     * 初始化算子信息
     */
    virtual bool InitOpInfo() = 0;

    /**
     * 设置当前用例
     */
    virtual bool InitCurrentCasePtr();

protected:
    /**
     * 当前用例
     */
    static void *currentCasePtr;
};

} // namespace ascendc::op::test::utils
