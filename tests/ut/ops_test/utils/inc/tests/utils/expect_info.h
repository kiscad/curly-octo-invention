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
 * \file expect_info.h
 * \brief 测试用例执行结果期望信息.
 */

#pragma once

#include <cstdint>
#include <limits>

namespace ascendc::op::test::utils {

class ExpectInfo {
public:
    static constexpr uint64_t kInvalidTilingKey = std::numeric_limits<uint64_t>::max();
    static constexpr int64_t kInvalidTilingBlockDim = 0;
    static constexpr int64_t kFullTilingBlockDim = -1;

public:
    /**
     * 期望该用例成功
     */
    bool success = true;

    /**
     * 期望 TilingKey 取值
     */
    uint64_t tilingKey = kInvalidTilingKey;

    /**
     * 期望 TilingBlockDim 取值
     */
    int64_t tilingBlockDim = kInvalidTilingBlockDim;

public:
    ExpectInfo() = default;
    ExpectInfo(bool success, uint64_t tilingKey, int64_t tilingBlockDim);
};

} // namespace ascendc::op::test::utils
