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
 * \file case.cpp
 * \brief 测试用例.
 */

#include <utility>
#include "tests/utils/case.h"
#include "tests/utils/log.h"

using namespace ascendc::op::test::utils;

void *Case::currentCasePtr = nullptr;

Case::Case() : Case("Undefined", true, "", kTilingTemplatePriority_Invalid)
{
}

Case::Case(const char *name, bool enable, const char *dbgInfo, int32_t tilingTemplatePriority)
    : name(name), enable(enable), dbgInfo(dbgInfo), tilingTemplatePriority(tilingTemplatePriority)
{
}

bool Case::Init()
{
    bool rst = this->InitCurrentCasePtr();
    rst = rst && this->InitParam();
    rst = rst && this->InitOpInfo();
    LOG_IF(!rst, LOG_ERR("Case(%s, %s) Init failed", name.c_str(), dbgInfo.c_str()));
    return rst;
}

void *Case::GetCurrentCase()
{
    return Case::currentCasePtr;
}

bool Case::InitCurrentCasePtr()
{
    Case::currentCasePtr = this;
    return true;
}
