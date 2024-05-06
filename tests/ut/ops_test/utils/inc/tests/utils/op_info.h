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
 * \file op_info.h
 * \brief 测试用例算子信息.
 */

#pragma once

#include <string>
#include "tests/utils/control_info.h"
#include "tests/utils/expect_info.h"
#include "tests/utils/context_intf.h"

namespace ascendc::op::test::utils {

class OpInfo {
public:
    /**
     * 算子名
     */
    std::string name;

    /**
     * 控制信息
     */
    ControlInfo ctr;

    /**
     * 期望结果
     */
    ExpectInfo exp;

    /**
     * 运行上下文
     */
    ContextIntf *ctx;

public:
    OpInfo();
    explicit OpInfo(const ControlInfo &ctr);
    OpInfo(const ControlInfo &ctr, const ExpectInfo &exp);
    OpInfo(const char *name, const ControlInfo &ctr, const ExpectInfo &exp);

    bool SetContext(ContextIntf *ctxParam);

    virtual bool ProcessTiling(std::string &caseName);
    virtual bool ProcessKernel(std::string &caseName);

    virtual bool RunTiling(std::string &caseName);
    virtual bool ChkTiling(std::string &caseName);

    virtual bool RunKernel(std::string &caseName);
    virtual bool ChkKernel(std::string &caseName);
};

} // namespace ascendc::op::test::utils
