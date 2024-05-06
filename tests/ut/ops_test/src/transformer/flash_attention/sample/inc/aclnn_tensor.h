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
 * \file aclnn_tensor.h
 * \brief 封装 ACLNN Tensor, 简化 Tiling 及 Kernel 阶段对 Tensor 操作.
 */

#pragma once

#include "tests/utils/tensor.h"
#include <aclnn/aclnn_base.h>

namespace ascendc::op::test::utils {

class AclnnTensor : public ascendc::op::test::utils::TensorIntf {
public:
    AclnnTensor() = default;
    AclnnTensor(const char *name, const std::initializer_list<int64_t> &shape, const char *shapeType,
                ge::DataType dType, ge::Format format, TensorType type = TensorType::REQUIRED_INPUT);
    AclnnTensor(const char *name, const std::vector<int64_t> &shape, const char *shapeType, ge::DataType dType,
                ge::Format format, TensorType type = TensorType::REQUIRED_INPUT);
    explicit AclnnTensor(const Tensor &t);
    AclnnTensor(const AclnnTensor &o) = default;
    AclnnTensor &operator=(const AclnnTensor &o) = default;
    ~AclnnTensor() override;

    aclDataType GetAclDataType() const;
    aclTensor *GetAclTensor() const;

    uint8_t *AllocDevData(int32_t initVal, int64_t minSize) override;
    void FreeDevData() override;

protected:
    aclDataType aclDataType_ = ACL_DT_UNDEFINED;
    std::vector<int64_t> aclTensorDataStrides_;
    aclTensor *aclTensor_ = nullptr;

    uint8_t *AllocDevDataImpl(int64_t size) override;
    void FreeDevDataImpl(uint8_t *devPtr) override;
    bool MemSetDevDataImpl(uint8_t *devPtr, int64_t devMax, int32_t val, int64_t cnt) override;
    bool MemCpyHostToDevDataImpl(uint8_t *devPtr, int64_t devMax, const void *hostPtr, int64_t cnt) override;
    bool MemCpyDevDataToHostImpl(void *hostPtr, int64_t hostMax, const uint8_t *devPtr, int64_t cnt) override;

private:
    void Destroy();
};

} // namespace ascendc::op::test::utils
