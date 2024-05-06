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
 * \file fa_case.h
 * \brief FlashAttentionScore / FlashAttentionScoreGrad 测试用例.
 */

#pragma once

#include <vector>
#include "tests/utils/case.h"
#include "tests/utils/op_info.h"
#include "tests/utils/context.h"
#include "fa_param.h"
#include <exe_graph/runtime/tiling_context.h>
#include <register/op_impl_registry.h>

namespace ascendc::op::test::fa {

/**
 * 算子 FlashAttentionScore / FlashAttentionScoreGrad 参数
 */
class FaCase : public ascendc::op::test::utils::Case {
public:
    using OpInfo = ascendc::op::test::utils::OpInfo;
    using Context = ascendc::op::test::utils::Context;
    using FaParam = ascendc::op::test::fa::FaParam;

    class DoTilingParam {
    public:
        gert::TilingContext *ctx = nullptr;
        ge::graphStatus ret = ge::GRAPH_SUCCESS;
        gert::Tensor *prefixTensor = nullptr;
        gert::Tensor *actSeqQLenTensor = nullptr;
        gert::Tensor *actSeqKVLenTensor = nullptr;
    };

public:
    OpInfo forward;
    OpInfo reverse;
    Context forwardCtx;
    Context reverseCtx;
    FaParam param;

    gert::OpImplKernelRegistry::TilingKernelFunc fasTilingFunc = nullptr;
    gert::OpImplKernelRegistry::TilingKernelFunc fagTilingFunc = nullptr;

public:
    FaCase();
    FaCase(const char *name, bool enable, const char *dbgInfo, OpInfo forward, OpInfo reverse, FaParam param,
           int32_t tilingTemplatePriority = kTilingTemplatePriority_Invalid);

    bool Run() override;
    bool DoOpTiling(DoTilingParam &tilingParam);

protected:
    bool InitParam() override;
    bool InitOpInfo() override;
    bool InitCurrentCasePtr() override;
};

} // namespace ascendc::op::test::fa
