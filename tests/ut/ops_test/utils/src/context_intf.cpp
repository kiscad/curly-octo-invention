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
 * \file context_intf.cpp
 * \brief 提供 Tiling / Kernel 阶段上下文功能基类, 辅助 Tiling / Kernel 运行.
 */

#include <algorithm>
#include "tests/utils/context_intf.h"
#include "tests/utils/case.h"
#include "tests/utils/log.h"

using namespace ascendc::op::test::utils;

[[maybe_unused]] [[nodiscard]] bool ContextIntf::SetOpName(const char *name)
{
    opName_ = name;
    return true;
}

bool ContextIntf::SetInputs(const std::vector<TensorIntf *> &inputs)
{
    if (std::any_of(inputs.begin(), inputs.end(), [](TensorIntf *t) { return t == nullptr; })) {
        return false;
    }
    inputs_.insert(inputs_.end(), inputs.begin(), inputs.end());
    return true;
}

bool ContextIntf::SetOutputs(const std::vector<TensorIntf *> &outputs)
{
    if (std::any_of(outputs.begin(), outputs.end(), [](TensorIntf *t) { return t == nullptr; })) {
        return false;
    }
    outputs_.insert(outputs_.end(), outputs.begin(), outputs.end());
    return true;
}

bool ContextIntf::SetKernelRunPrepareTensorDataCbf(KernelRunPrepareTensorDataCbf cbf)
{
    if (cbf == nullptr) {
        return false;
    }
    kernelRunPrepareTensorDataCbf_ = cbf;
    return true;
}

int64_t ContextIntf::GetTilingBlockDim() const
{
    return tilingBlockDim_;
}

uint64_t ContextIntf::GetTilingKey() const
{
    return tilingKey_;
}

uint8_t *ContextIntf::GetWorkspacePtr() const
{
    return workspacePtr_;
}

size_t ContextIntf::GetWorkspaceSize() const
{
    return workspaceSize_;
}

bool ContextIntf::RunKernel()
{
    auto ret = this->RunKernelPrepare();
    ret = ret && this->RunKernelProcess();
    return ret;
}

bool ContextIntf::SaveOutputsToDir(const std::string &dir, const std::string &filePrefix)
{
    for (auto o : outputs_) {
        if (o->GetExpDataSize() <= 0) {
            continue;
        }
        std::string filePath = dir + filePrefix + o->Name() + ".bin";
        if (!o->SaveDevDataToFile(filePath)) {
            return false;
        }
    }
    return true;
}

bool ContextIntf::RunKernelPrepare()
{
    if (workspaceSize_ > kMaxWorkspaceSize) {
        LOG_ERR("Op[%s] workspace(%ld) > kMaxWorkspaceSize(%ld)", opName_.c_str(), workspaceSize_, kMaxWorkspaceSize);
        return false;
    }
    if (workspaceSize_ > 0) {
        workspacePtr_ = this->AllocWorkspaceImpl(workspaceSize_);
        if (workspacePtr_ == nullptr) {
            return false;
        }
    }
    int initV = 0;
    for (auto i : inputs_) {
        if (i->GetExpDataSize() > 0) {
            if (i->AllocDevData(++initV, 0) == nullptr) {
                return false;
            }
        }
    }
    for (auto o : outputs_) {
        if (o->GetExpDataSize() > 0) {
            if (o->AllocDevData(0, 0) == nullptr) {
                return false;
            }
        }
    }
    if (kernelRunPrepareTensorDataCbf_ != nullptr) {
        auto *cs = static_cast<ascendc::op::test::utils::Case *>(ascendc::op::test::utils::Case::GetCurrentCase());
        LOG_IF_EXPR(cs == nullptr, LOG_ERR("Op[%s], Can't get current case", opName_.c_str()), return false);
        LOG_IF_EXPR(!KernelRunPrepareTensorDataCbf(cs),
                    LOG_ERR("Op[%s] KernelRunPrepareTensorDataCbf failed", opName_.c_str()), return false);
    }
    return true;
}
