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
 * \file fag_case.cpp
 * \brief FlashAttentionScoreGrad 测试用例.
 */

#include "fag_case.h"
#include <utility>

using namespace ascendc::op::test::fag;

FagCase::FagCase() : FagCase("Undefined", true, "", OpInfo(), FaParam(), kTilingTemplatePriority_Invalid)
{
}

FagCase::FagCase(const char *name, bool enable, const char *dbgInfo, OpInfo reverse, FaParam param,
                 int32_t tilingTemplatePriority)
    : FaCase(name, enable, dbgInfo, OpInfo(), std::move(reverse), std::move(param), tilingTemplatePriority)
{
}

bool FagCase::Run()
{
    if (!enable) {
        return true;
    }
    if (!reverse.ProcessTiling(name)) {
        return false;
    }
    if (!reverse.ProcessKernel(name)) {
        return false;
    }
    return true;
}
