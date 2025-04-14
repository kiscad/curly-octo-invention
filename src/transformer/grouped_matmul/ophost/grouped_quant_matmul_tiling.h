/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_quant_matmul_tiling.h
 * \brief
 */
#ifndef GROUPED_QUANT_MATMUL_TILING_H
#define GROUPED_QUANT_MATMUL_TILING_H

#include "grouped_matmul_tiling.h"
#include "tiling/tiling_base.h"

namespace optiling {
struct GmmBasicTiling {
    uint32_t usedCoreNum = 1;
    uint32_t tilingMode = 0;
    uint64_t singleCoreM = 1;
    uint64_t singleCoreN = 1;
    uint64_t singleCoreK = 1;
    uint64_t baseM = 1;
    uint64_t baseN = 1;
    uint64_t baseK = 1;
    uint64_t stepKa = 1;
    uint64_t stepKb = 1;
    uint64_t depthA1 = 1;
    uint64_t depthB1 = 1;
    uint64_t stepM = 1;
    uint64_t stepN = 1;
    uint32_t iterateOrder = 0;
    uint32_t dbL0c = 1;
    uint32_t calOrder = 0;
    uint32_t scaleFactorA = 1;
    uint32_t scaleFactorB = 1;
};

class GroupedQbmmTiling : public TilingBaseClass {
public:
    explicit GroupedQbmmTiling(gert::TilingContext *context) : TilingBaseClass(context)
    {
        Reset();
    }
    ~GroupedQbmmTiling() override = default;

    void Reset(gert::TilingContext *context) override
    {
        TilingBaseClass::Reset(context);
        Reset();
    }

protected:
    bool IsCapable() override;
    // 1、获取平台信息比如CoreNum、UB/L1/L0C资源大小
    ge::graphStatus GetPlatformInfo() override;
    // 2、获取INPUT/OUTPUT/ATTR信息
    ge::graphStatus GetShapeAttrsInfo() override;
    // 3、计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 4、计算高阶API的TilingData
    ge::graphStatus DoLibApiTiling() override;
    // 5、计算TilingKey
    uint64_t GetTilingKey() const override;
    // 6、计算Workspace 大小
    ge::graphStatus GetWorkspaceSize() override;
    // 7、保存Tiling数据
    ge::graphStatus PostTiling() override;
    void Reset();

private:
    void CalBasicBlock();
    ge::graphStatus CalL1Tiling();
    ge::graphStatus CalL1Depth(uint64_t leftL1Size);
    uint64_t GetDepthA1B1(uint64_t leftSize, uint64_t perDepthSize, uint64_t depthInit);
    void CalStepKs();
    void CalScaleFactors();
    uint64_t GetSizeWithDataType(uint64_t shapeSize, ge::DataType dtype) const;
    uint64_t GetShapeWithDataType(uint64_t shapeSize, ge::DataType dtype) const;
    GMMTilingData tilingData_;
    GmmBasicTiling basicTiling_;
    GmmInputInfo inputParams_;
    GMMTiling gmmTiling_;
};
}  // namespace optiling

#endif  // GROUPED_QUANT_MATMUL_TILING_H