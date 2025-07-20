/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_GROUPED_MATMUL_910_95_CHECKER_H
#define OP_API_INC_GROUPED_MATMUL_910_95_CHECKER_H
#include "opdev/format_utils.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_grouped_matmul_util.h"

namespace gmm {
class AclnnGroupedMatmul91095Checker {
public:
    explicit AclnnGroupedMatmul91095Checker(const GroupedMatmulParams &gmmParams) : gmmParams_(gmmParams){};
    ~AclnnGroupedMatmul91095Checker(){};
    aclnnStatus CheckGroupedMatmul91095() const;
    bool IsPerTileQuantMode() const;

private:
    struct TensorDimInfo {
        size_t xDimNum = 0;
        size_t weightDimNum = 0;
        size_t scaleDimNum = 0;
        size_t pertokenScaleDimNum = 0;
        int64_t groupNum = 0;
    };

    bool IsQuant(DataType &xDtype, DataType &weightDtype) const;
    aclnnStatus CheckGeneralQuantShape() const;
    aclnnStatus CheckQuantCasesFormat() const;

    aclnnStatus CheckGroupedMatmulMxfp8Dtype() const;
    aclnnStatus CheckGroupedMatmulPerGroupDim() const;
    aclnnStatus CheckGroupedMatmulMxfp8Shape() const;
    aclnnStatus CheckGroupedMatmulPerTile() const;
    aclnnStatus CheckGroupedMatmulPerTileShape() const;
    aclnnStatus CheckGroupedMatmulMxfp8() const;

    aclnnStatus CheckNonGroupQuantDim() const;
    aclnnStatus CheckNonGroupQuantShape() const;
    aclnnStatus CheckInt8QuantDtype() const;
    aclnnStatus CheckInt8QuantParams() const;
    aclnnStatus CheckFp8Hif8QuantParams() const;
    aclnnStatus CheckFp8Params(DataType &scaleDtype) const;
    aclnnStatus CheckNonMxQuantTransposeStatus() const;
    bool CheckTensorListSizeForEachInput() const;
    aclnnStatus CheckMxFp8TypeKCaseInputShape(const TensorDimInfo &dimInfo, size_t index) const;
    aclnnStatus CheckMxFp8TypeMCaseInputShape(const TensorDimInfo &dimInfo, size_t index) const;
    aclnnStatus LastTwoDimValueIsOne(const aclTensor *tensor) const;

private:
    GroupedMatmulParams gmmParams_;
    const std::vector<op::DataType> SPECIAL_QUANT_DTYPES = {DataType::DT_FLOAT4_E1M2, DataType::DT_FLOAT4_E2M1,
                                                            DataType::DT_INT4};
};
} // namespace gmm
#endif