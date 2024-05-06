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
 * \file fas_case.cpp
 * \brief
 */

#include "fas_case.h"
#include <utility>

using namespace ascendc::op::test::fas;

FasCase::FasCase() : FasCase("Undefined", true, "", OpInfo(), FaParam())
{
}

FasCase::FasCase(const char *name, bool enable, const char *dbgInfo, OpInfo forward, FaParam param)
    : FaCase(name, enable, dbgInfo, std::move(forward), OpInfo(), std::move(param), kTilingTemplatePriority_Invalid)
{
}

bool FasCase::Run()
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
    return true;
}
