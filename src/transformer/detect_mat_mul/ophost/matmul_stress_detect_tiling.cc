/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file matmul_stress_detect_tiling.cc
 * \brief
 */
#include "matmul_stress_detect_tiling.h"
#include "matmul_stress_detect_compile_info.h"
#include "matmul_stress_detect_base_tiling.h"

#include "platform/platform_infos_def.h"
#include "tiling/tiling_templates_registry.h"
#include "register/op_def_registry.h"
#include "error/ops_error.h"

using namespace optiling::matmul_stress_detect;

namespace {
static const size_t DEST_MAX = 100;
static const size_t MAX_LEN_SIMPLIFIED_KEY = 256;
static const int32_t INPUT0_INDEX = 0;
static const int32_t INPUT1_INDEX = 1;
static const int32_t BIAS_INDEX = 2;
}

namespace optiling {

REGISTER_TILING_TEMPLATE("DetectMatMul", MatmulV3BaseTiling, 0);

static ge::graphStatus MatmulV3TilingFunc(gert::TilingContext* context)
{
    OPS_ERR_IF(context == nullptr,
            OPS_REPORT_CUBE_INNER_ERR("DetectMatMul", "context is null"),
            return ge::GRAPH_FAILED);
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

static ge::graphStatus TilingPrepareForMatmulV3(gert::TilingParseContext *context) {
    OPS_ERR_IF(context == nullptr,
                OPS_REPORT_CUBE_INNER_ERR("DetectMatMul", "context is null"),
                return ge::GRAPH_FAILED);
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OPS_ERR_IF(platformInfo == nullptr,
                OPS_REPORT_CUBE_INNER_ERR(context->GetNodeName(), "platformInfoPtr is null"),
                return ge::GRAPH_FAILED);

    auto compileInfoPtr = context->GetCompiledInfo<DetectMatmulV3CompileInfo>();
    OPS_ERR_IF(compileInfoPtr == nullptr,
                OPS_REPORT_CUBE_INNER_ERR(context->GetNodeName(), "compileInfoPtr is null"),
                return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    platformInfo->GetPlatformRes("version", "SoC_version", compileInfoPtr->socVersionStr);
    std::string val;
    std::string dataMoveL12Bt;
    platformInfo->GetPlatformRes("AICoreintrinsicDtypeMap", "Intrinsic_fix_pipe_l0c2out", val);
    platformInfo->GetPlatformRes("AICoreintrinsicDtypeMap", "Intrinsic_data_move_l12bt", dataMoveL12Bt);
    compileInfoPtr->supportL0c2out = !val.empty();
    compileInfoPtr->supportL12BtBf16 = (dataMoveL12Bt.find("bf16") != std::string::npos);
    compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
    compileInfoPtr->socVersion = ascendcPlatform.GetSocVersion();
    compileInfoPtr->btSize = compileInfoPtr->supportL0c2out ? 1024UL : 0UL; // 1024 is btSize
    compileInfoPtr->btSize = compileInfoPtr->supportL12BtBf16 ? 4096UL : compileInfoPtr->btSize; // 4096 is btSize
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfoPtr->l0ASize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfoPtr->l0BSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfoPtr->l0CSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, compileInfoPtr->l2Size);

    OPS_LOG_I(context->GetNodeName(),
            "parse compile info success soc:%d, l1Size:%lu, l2Size:%lu, coreNum:%lu, supportL0c2out:%d, supportL12BtBf16:%d",
            static_cast<int>(compileInfoPtr->socVersion),
            compileInfoPtr->l1Size,
            compileInfoPtr->l2Size,
            compileInfoPtr->aicNum,
            compileInfoPtr->supportL0c2out,
            compileInfoPtr->supportL12BtBf16);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GenSimplifiedKeyForMatMulV3(gert::TilingContext *context, ge::char_t *simplifiedKey) {
    OPS_LOG_I(context->GetNodeName(), "Enter GenSimplifiedKeyForMatMulV3.");
    OPS_ERR_IF(simplifiedKey == nullptr, OPS_REPORT_CUBE_INNER_ERR("DetectMatMul", "simplifiedKey is null"),
                    return ge::GRAPH_FAILED);
    std::string simpKeyTemp = "";
    strcat_s(simplifiedKey, DEST_MAX, "diy,");
    OPS_LOG_E_IF_NULL(context->GetNodeName(), context->GetInputDesc(INPUT0_INDEX), return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context->GetNodeName(), context->GetInputDesc(INPUT1_INDEX), return ge::GRAPH_FAILED);
    OPS_LOG_E_IF_NULL(context->GetNodeName(), context->GetOutputDesc(0), return ge::GRAPH_FAILED);
    if (context->GetInputDesc(BIAS_INDEX) != nullptr) {
        simpKeyTemp = std::to_string(context->GetInputDesc(INPUT0_INDEX)->GetStorageFormat()) + "/" +
                      std::to_string(context->GetInputDesc(INPUT1_INDEX)->GetStorageFormat()) + "/" +
                      std::to_string(ge::FORMAT_ND) + "/" + // bias的format均为FormatND，因此约束为仅通过FORMAT_ND参与匹配
                      std::to_string(context->GetOutputDesc(0)->GetStorageFormat()) + "/" +
                      std::to_string(context->GetInputDesc(INPUT0_INDEX)->GetDataType()) + "/" +
                      std::to_string(context->GetInputDesc(INPUT1_INDEX)->GetDataType()) + "/" +
                      std::to_string(context->GetInputDesc(BIAS_INDEX)->GetDataType()) + "/" +
                      std::to_string(context->GetOutputDesc(0)->GetDataType());
        strcat_s(simplifiedKey, DEST_MAX, simpKeyTemp.c_str());
    } else {
        // 二进制发布json有无bias时合并为同一个json发布，当无法获取bias信息时，当前约定使用input0的信息代替
        simpKeyTemp = std::to_string(context->GetInputDesc(INPUT0_INDEX)->GetStorageFormat()) + "/" +
                      std::to_string(context->GetInputDesc(INPUT1_INDEX)->GetStorageFormat()) + "/" +
                      std::to_string(ge::FORMAT_ND) + "/" +
                      std::to_string(context->GetOutputDesc(0)->GetStorageFormat()) + "/" +
                      std::to_string(context->GetInputDesc(INPUT0_INDEX)->GetDataType()) + "/" +
                      std::to_string(context->GetInputDesc(INPUT1_INDEX)->GetDataType()) + "/" +
                      std::to_string(context->GetInputDesc(INPUT0_INDEX)->GetDataType()) + "/" +
                      std::to_string(context->GetOutputDesc(0)->GetDataType());
        strcat_s(simplifiedKey, DEST_MAX, simpKeyTemp.c_str());
    }
    OPS_ERR_IF(strlen(simplifiedKey) > MAX_LEN_SIMPLIFIED_KEY,
                           OPS_REPORT_CUBE_INNER_ERR("DetectMatMul", "len of simplifiedKey exceeds max length."),
                           return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DetectMatMul)
    .Tiling(MatmulV3TilingFunc)
    .TilingParse<DetectMatmulV3CompileInfo>(TilingPrepareForMatmulV3)
    .GenSimplifiedKey(GenSimplifiedKeyForMatMulV3);
}
