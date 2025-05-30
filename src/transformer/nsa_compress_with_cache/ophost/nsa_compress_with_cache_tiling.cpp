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
 * \file nsa_compress_with_cache_tiling.cpp
 * \brief
 */
#include "nsa_compress_with_cache_tiling.h"
#include "nsa_compress_with_cache_tiling_common.h"

#include <climits>
#include <graph/utils/type_utils.h>
#include "register/op_impl_registry.h"
#include "log/ops_log.h"
#include "error/ops_error.h"
#include "tiling/tiling_base.h"
using namespace ge;
using namespace AscendC;

namespace optiling {

constexpr size_t INPUT_INPUT_INDEX = 0;
constexpr size_t WEIGHT_INPUT_INDEX = 1;
constexpr size_t OUTPUT_CACHE_INPUT_INDEX = 3;

static ge::graphStatus CheckParams(const gert::TilingContext *context)
{
    if (context->GetInputShape(INPUT_INPUT_INDEX) != nullptr && context->GetInputShape(WEIGHT_INPUT_INDEX) != nullptr &&
        context->GetInputShape(OUTPUT_CACHE_INPUT_INDEX) != nullptr && context->GetAttrs() != nullptr) {
        return ge::SUCCESS;
    }
    OPS_LOG_W(context, "fail to get shape or attr from context");
    return ge::GRAPH_FAILED;
}

static bool IsEmptyInput(gert::TilingContext *context)
{
    auto inputShape = context->GetInputShape(INPUT_INPUT_INDEX);
    OPS_LOG_E_IF_NULL(context, inputShape, return false)
    auto weightShape = context->GetInputShape(WEIGHT_INPUT_INDEX);
    OPS_LOG_E_IF_NULL(context, weightShape, return false)
    auto outputCacheShape = context->GetOutputShape(OUTPUT_CACHE_INPUT_INDEX);
    OPS_LOG_E_IF_NULL(context, outputCacheShape, return false)

    int64_t inputShapeSize = inputShape->GetStorageShape().GetShapeSize();
    int64_t weightShapeSize = weightShape->GetStorageShape().GetShapeSize();
    int64_t outputCacheShapeSize = outputCacheShape->GetStorageShape().GetShapeSize();
    if (inputShapeSize == 0 || weightShapeSize == 0 || outputCacheShapeSize == 0) {
        return true;
    }
    return false;
}

ASCENDC_EXTERN_C ge::graphStatus NsaCompressWithCache(gert::TilingContext *context)
{
    if (CheckParams(context) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(context, "[NSACompressWithCache] CheckParams failed");
        return ge::GRAPH_FAILED;
    }
    if (IsEmptyInput(context)) {
        OPS_LOG_E(context, "[NSACompressWithCache] do not support empty input/weight/outputCache");
        return ge::GRAPH_FAILED;
    } else {
        auto resultCode = TilingRegistry::GetInstance().DoTilingImpl(context);
        return resultCode;
    }
    return ge::GRAPH_FAILED;
}

ASCENDC_EXTERN_C ge::graphStatus TilingPrepareForNsaCompressWithCache(gert::TilingParseContext *context)
{
    fe::PlatFormInfos *platformInfoPtr = context->GetPlatformInfo();
    OPS_LOG_E_IF_NULL(context, platformInfoPtr, return ge::GRAPH_FAILED);
    auto compileInfoPtr = context->GetCompiledInfo<NsaCompressWithCacheCompileInfo>();
    OPS_LOG_E_IF_NULL(context, compileInfoPtr, return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);

    OPS_ERR_IF((compileInfoPtr->aivNum == 0 || compileInfoPtr->ubSize == 0),
               OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "platform info is invalid, aivNum=%u, ubSize=%lu",
                                           compileInfoPtr->aivNum, compileInfoPtr->ubSize),
               return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(NsaCompressWithCache)
    .Tiling(NsaCompressWithCache)
    .TilingParse<NsaCompressWithCacheCompileInfo>(TilingPrepareForNsaCompressWithCache); // regist into the framework
} // namespace optiling
