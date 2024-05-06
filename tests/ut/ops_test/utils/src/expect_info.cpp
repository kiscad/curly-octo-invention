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
 * \file expect_info.cpp
 * \brief 测试用例执行结果期望信息.
 */

#include "tests/utils/expect_info.h"

using namespace ascendc::op::test::utils;

ExpectInfo::ExpectInfo(bool success, uint64_t tilingKey, int64_t tilingBlockDim)
    : success(success), tilingKey(tilingKey), tilingBlockDim(tilingBlockDim)
{
}
