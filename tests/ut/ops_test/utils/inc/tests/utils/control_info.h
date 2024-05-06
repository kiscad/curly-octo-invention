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
 * \file control_info.h
 * \brief 测试用例控制信息.
 */

#pragma once

namespace ascendc::op::test::utils {

class ControlInfo {
public:
    /**
     * 是否执行 Tiling
     *
     * \attention
     * 默认值 true, 谨慎修改默认值, 默认 false 会导致未设置该值的用例不执行
     */
    bool runTiling = true;

    /**
     * 是否执行 Kernel
     *
     * \attention
     * 默认值 false, Kernel 执行比较耗时, 如需执行, 需指定开启
     */
    bool runKernel = false;

    /**
     * 确定性计算值
     */
    bool deterministic = false;

public:
    ControlInfo() = default;
    ControlInfo(bool runTiling, bool runKernel, bool deterministic = false);
};

} // namespace ascendc::op::test::utils
