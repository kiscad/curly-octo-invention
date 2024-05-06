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
 * \file fag_case.h
 * \brief
 */

#include "fa_case.h"

namespace ascendc::op::test::fag {

class FagCase : public ascendc::op::test::fa::FaCase {
public:
    /* 注册到 Tiling 公共框架的各模板优先级 */
    static constexpr int32_t kTemplatePriority_Ubngs1s2_Bb = 10000;     // Ubngs1s2Bb 模板
    static constexpr int32_t kTemplatePriority_Ungs1s2_Bbn = 11000;     // Ungs1s2Bbn 模板
    static constexpr int32_t kTemplatePriority_Us1s2_Bbn2 = 15000;      // S1s2Bn2 模板
    static constexpr int32_t kTemplatePriority_Us1s2_Bbn2gs1s2 = 16000; // S1s2Bn2gs1s2 模板

public:
    FagCase();
    FagCase(const char *name, bool enable, const char *dbgInfo, OpInfo reverse, FaParam param,
            int32_t tilingTemplatePriority);

    bool Run() override;
};

} // namespace ascendc::op::test::fag
