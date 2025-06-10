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
 * \file flash_attention_score_grad_tiling_mla.h
 * \brief
 */

#pragma once

#include "tiling/tiling_base.h"
#include "tiling/tiling_type.h"
#include "flash_attention_score_grad_tiling_mla_def.h"

namespace optiling {
struct MlaBaseInfoParams {
    uint32_t coreNum;
    int64_t aicNum;
    uint64_t ubSize;
    uint64_t l1Size;
    uint64_t l0aSize;
    uint64_t l0cSize;
    uint32_t queryType;
    uint64_t l2CacheSize{0};
    float scaleValue;
    int64_t b;
    int64_t t1;
    int64_t t2;
    int64_t n2;
    int64_t g;
    int64_t d;
    int64_t qSize;
    uint32_t sparseMode;
    
    int64_t dqWorkSpaceOffset;
    int64_t dkWorkSpaceOffset;
    int64_t dvWorkSpaceOffset;
    int64_t sfmgWorkspaceOffset;
    int64_t mm1WorkspaceOffset;
    int64_t mm2WorkspaceOffset;
    int64_t pWorkspaceOffset;
    int64_t dssWorkspaceOffset;
};

class FlashAttentionScoreGraTilingMla : public TilingBaseClass {
public:
    explicit FlashAttentionScoreGraTilingMla(gert::TilingContext *context) : TilingBaseClass(context)
    {
    }
    FlashAttentionGradMlaTilingData tilingData;

protected:
    bool IsCapable() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;
private:
    MlaBaseInfoParams fBaseParams;
};

} // namespace optiling