/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flash_attention_score_grad_tiling_mla.cpp
 * \brief
 */
#include "flash_attention_score_grad_tiling_mla.h"
#include <register/op_impl_registry.h>
#include "tiling/data_copy_transpose_tiling.h"
#include "tiling/tiling_templates_registry.h"
#include "tiling/tiling_type.h"

using namespace ge;
using namespace AscendC;

namespace optiling {

constexpr uint32_t QUERY = 0;
constexpr uint32_t ATTEN_MASK = 7;
constexpr uint32_t DROP_MASK = 5;

constexpr uint32_t PSE_SHIFT = 4;

constexpr uint32_t SCALEVALUE = 0;
constexpr uint32_t INPUT_LAYOUT = 5;
constexpr uint32_t KEEP_PROB = 1;
constexpr uint32_t PRE_TOKENS = 2;
constexpr uint32_t NEXT_TOKENS = 3;
constexpr uint32_t SPARSEMODE = 7;
constexpr uint32_t SPARSEMODE_3 = 3;
constexpr uint32_t ACTUAL_SEQ_QLEN_INDEX = 13;
constexpr uint32_t ACTUAL_SEQ_KVLEN_INDEX = 14;

constexpr int64_t ATTEN_MASK_DIM_NUM = 2;
constexpr int64_t ATTEN_MASK_NUM = 2048;
constexpr int64_t S_MAX = 8192;

int64_t seqQShapeSize;
uint32_t vectorCoreNum;
float scaleValue;
float keep_prob;
int64_t b;
int64_t t1;
int64_t t2;
int64_t n1;
int64_t n2;
int64_t d;
int64_t g;
int64_t qSize;
int64_t kvSize;
int64_t sfmgSize;

struct MultiHeadLatentAttentionGradCompileInfo {
    uint32_t aivNum;
    uint32_t aicNum;
    uint64_t ubSize;
    uint64_t l1Size;
    uint64_t l0aSize;
    uint64_t l0bSize;
    uint64_t l0cSize;
    uint64_t l2CacheSize;
    int64_t coreNum;
};

FlashAttentionGradMlaTilingData tilingData;

ge::graphStatus FlashAttentionScoreGraTilingMla::GetPlatformInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        auto compileInfoPtr = reinterpret_cast<const FlashAttentionScoreGradCompileInfo *>(context_->GetCompileInfo());
        OPS_ERR_IF(compileInfoPtr == nullptr, OPS_REPORT_VECTOR_INNER_ERR(context_, "compile_info is null"),
                   return ge::GRAPH_FAILED);

        aicoreParams_.blockDim = compileInfoPtr->aivNum;
        aicoreParams_.aicNum = compileInfoPtr->aicNum;
        aicoreParams_.ubSize = compileInfoPtr->ubSize;
        aicoreParams_.l1Size = compileInfoPtr->l1Size;
        aicoreParams_.l0aSize = compileInfoPtr->l0aSize;
        aicoreParams_.l0bSize = compileInfoPtr->l0bSize;
        aicoreParams_.l0cSize = compileInfoPtr->l0cSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        aicoreParams_.blockDim = ascendcPlatform.GetCoreNumAiv();
        aicoreParams_.aicNum = ascendcPlatform.GetCoreNumAic();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, aicoreParams_.ubSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, aicoreParams_.l1Size);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, aicoreParams_.l0aSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, aicoreParams_.l0bSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, aicoreParams_.l0cSize);
    }

    OPS_ERR_IF((aicoreParams_.blockDim == 0) || (aicoreParams_.aicNum == 0),
               OPS_REPORT_VECTOR_INNER_ERR(context_, "num of coreNum(aivNum) is %lu, num of aicNum is %lu.",
                                           aicoreParams_.blockDim, aicoreParams_.aicNum),
               return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGraTilingMla::GetShapeAttrsInfo()
{
    auto compileInfoPtr = context_->GetCompileInfo<MultiHeadLatentAttentionGradCompileInfo>();

    // setTilingData
    const gert::StorageShape *queryShape = context_->GetInputShape(0);
    const gert::StorageShape *keyShape = context_->GetInputShape(1);

    // calcu tiling params
    vectorCoreNum = compileInfoPtr->aivNum;
    scaleValue = *(context_->GetAttrs()->GetAttrPointer<float>(SCALEVALUE));

    // base shape
    t1 = queryShape->GetStorageShape().GetDim(0);
    t2 = keyShape->GetStorageShape().GetDim(0);
    n1 = queryShape->GetStorageShape().GetDim(1);
    n2 = keyShape->GetStorageShape().GetDim(1);
    d = queryShape->GetStorageShape().GetDim(2);
    g = n1 / n2;

    qSize = t1 * n2 * g * d;
    kvSize = t2 * n2 * 1 * d;
    sfmgSize = t1 * n1 * 8;

    keep_prob = *context_->GetAttrs()->GetAttrPointer<float>(KEEP_PROB);
    OPS_ERR_IF((keep_prob <= 0 || keep_prob > 1), OPS_REPORT_VECTOR_INNER_ERR(context_, "keepProb is illegal."),
               return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

bool FlashAttentionScoreGraTilingMla::IsCapable()
{
    // fp32不支持
    auto queryType = static_cast<uint32_t>(context_->GetInputDesc(QUERY)->GetDataType());
    fBaseParams.queryType = queryType;
    if (fBaseParams.queryType == ge::DT_FLOAT) {
        OPS_LOG_I(context_, "FlashAttentionScoreGradMla not support fp32.");
        return false;
    }

    const char *inputLayout = context_->GetAttrs()->GetAttrPointer<char>(INPUT_LAYOUT);
    if (strcmp(inputLayout, "TND") != 0) {
        OPS_LOG_I(context_, "FlashAttentionScoreGradMla layout should be TND.");
        return false;
    }

    // not support deterministic
    OPS_LOG_D(context_, "Get deterministic flag is %d", context_->GetDeterministic());
    if (context_->GetDeterministic() == 1) {
        return false;
    }

    uint32_t sparseMode = *(context_->GetAttrs()->GetAttrPointer<int>(SPARSEMODE));
    if (sparseMode != SPARSEMODE_3) {
        OPS_LOG_I(context_, "FlashAttentionScoreGradMla sparseMode should be 3.");
        return false;
    }

    auto pseShape = context_->GetOptionalInputShape(PSE_SHIFT);
    if (pseShape != nullptr) {
        OPS_LOG_I(context_, "FlashAttentionScoreGradMla pseShape should be None.");
        return false;
    }

    auto attenMaskShape = context_->GetOptionalInputShape(ATTEN_MASK);
    if (attenMaskShape != nullptr && attenMaskShape->GetStorageShape().GetDimNum() != 0) {
        auto storageShape = attenMaskShape->GetStorageShape();
        auto maskShapeDims = storageShape.GetDimNum();
        auto dim0 = storageShape.GetDim(0);
        auto dim1 = storageShape.GetDim(1);
        if (maskShapeDims != ATTEN_MASK_DIM_NUM) {
            return false;
        }
        if ((dim0 != ATTEN_MASK_NUM) && (dim1 != ATTEN_MASK_NUM)) {
            OPS_LOG_I(context_, "FlashAttentionScoreGradMla attenMaskShape should be 2048 * 2048.");
            return false;
        }
    }

    auto dropMask = context_->GetOptionalInputDesc(DROP_MASK);
    if (dropMask != nullptr) {
        OPS_LOG_I(context_, "FlashAttentionScoreGradMla dropMask should be None.");
        return false;
    }

    float epsilon = 1e-10f;
    if (1.0f - keep_prob > epsilon) {
        OPS_LOG_I(context_, "FlashAttentionScoreGradMla keep_prob should be 1.0.");
        return false;
    }

    int64_t pre_tokens = *context_->GetAttrs()->GetAttrPointer<int64_t>(PRE_TOKENS);
    if (pre_tokens < S_MAX) {
        OPS_LOG_I(context_, "FlashAttentionScoreGradMla pre_tokens should be greater than %ld.", S_MAX);
        return false;
    }

    int64_t next_tokens = *context_->GetAttrs()->GetAttrPointer<int64_t>(NEXT_TOKENS);
    if (next_tokens != 0) {
        OPS_LOG_I(context_, "FlashAttentionScoreGradMla next_tokens should be 0.");
        return false;
    }

    if (g < 4) {
        OPS_LOG_I(context_, "FlashAttentionScoreGradMla G should be greater than 4.");
        return false;
    }

    const gert::StorageShape *valueShape = context_->GetInputShape(2);
    int64_t dimV = valueShape->GetStorageShape().GetDim(2);
    if (d != dimV || d != 128) {
        OPS_LOG_I(context_, "FlashAttentionScoreGradMla dimqkv should be 128.");
        return false;
    }

    if (t1 != t2) {
        OPS_LOG_I(context_, "FlashAttentionScoreGradMla t1 should be equals to t2.");
        return false;
    }

    auto actualSeqQLenTensor = context_->GetOptionalInputTensor(ACTUAL_SEQ_QLEN_INDEX);
    auto &actualSeqQLenShape = actualSeqQLenTensor->GetShape().GetStorageShape();
    const int64_t *actQValue = actualSeqQLenTensor->GetData<int64_t>();
    auto actualSeqKvLenTensor = context_->GetOptionalInputTensor(ACTUAL_SEQ_KVLEN_INDEX);
    const int64_t *actKvValue = actualSeqKvLenTensor->GetData<int64_t>();
    for (int64_t i = 0; i < actualSeqQLenShape.GetDim(0); ++i) {
        if (i > 0 && actQValue[i] == actQValue[i - 1]) {
            return false;
        }
        if (actQValue[i] != actKvValue[i]) {
            OPS_LOG_I(context_, "FlashAttentionScoreGradMla act_qkv_len should be equal");
            return false;
        }
        if (i > 0 && actQValue[i] - actQValue[i - 1] > S_MAX) {
            OPS_LOG_I(context_, "FlashAttentionScoreGradMla act_qkv_len should be less than %ld", S_MAX);
            return false;
        }
    }
    std::cout << "FlashAttentionScoreGradMla tilingkey is " << GetTilingKey() << std::endl;
    return true;
}

ge::graphStatus FlashAttentionScoreGraTilingMla::DoOpTiling()
{
    auto actualSeqQlenTensor = context_->GetOptionalInputTensor(ACTUAL_SEQ_QLEN_INDEX);
    if (actualSeqQlenTensor == nullptr) {
        OPS_LOG_E(context_, "actualSeqQlenTensor or actualSeqKvlenTensor is nullptr");
        return ge::GRAPH_FAILED;
    }
    seqQShapeSize = static_cast<int64_t>(actualSeqQlenTensor->GetShapeSize());
    b = seqQShapeSize;
    tilingData.mlaTensorTilingData.set_coreNum(vectorCoreNum);
    tilingData.mlaTensorTilingData.set_scaleValue(scaleValue);
    tilingData.mlaTensorTilingData.set_b(b);
    tilingData.mlaTensorTilingData.set_t1(t1);
    tilingData.mlaTensorTilingData.set_t2(t2);
    tilingData.mlaTensorTilingData.set_n2(n2);
    tilingData.mlaTensorTilingData.set_g(g);
    tilingData.mlaTensorTilingData.set_d(d);
    tilingData.mlaTensorTilingData.set_qSize(qSize);
    tilingData.mlaTensorTilingData.set_kvSize(kvSize);
    tilingData.mlaTensorTilingData.set_sfmgSize(sfmgSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGraTilingMla::DoLibApiTiling()
{
    constexpr uint32_t tmpBufferSize = 33 * 1024;
    constexpr uint32_t s1VecSize = 64;
    constexpr uint32_t s2VecSize = 128;
    int64_t d = tilingData.mlaTensorTilingData.get_d();
    auto softmaxShape = ge::Shape({s1VecSize, s2VecSize});
    AscendC::SoftMaxTilingFunc(softmaxShape, sizeof(float), tmpBufferSize,
                               tilingData.mlaTensorTilingData.softmaxTilingData);

    // softmaxGrad tiling
    constexpr uint32_t inputBufferLen = 24 * 1024;
    constexpr uint32_t castBufferLen = 48 * 1024; // castBuffer 48K*2=96K
    // uint32_t outputBufferLen = CeilDiv(castBufferLen, d) * 8; // 输出(s1,8)
    uint32_t outputBufferLen = (castBufferLen + d - 1) / d * 8; // 输出(s1,8)
    uint32_t tempBufferLen = 40 * 1024 - outputBufferLen;

    int64_t singleLoopNBurstNum = inputBufferLen / sizeof(float) / d;
    auto softmaxGradShape = ge::Shape({singleLoopNBurstNum, d});
    AscendC::SoftMaxGradTilingFunc(softmaxGradShape, sizeof(float), tempBufferLen,
                                   tilingData.mlaTensorTilingData.softmaxGradTilingData, true);

    return ge::GRAPH_SUCCESS;
}

uint64_t FlashAttentionScoreGraTilingMla::GetTilingKey() const
{
    uint64_t tilingKey = 0;
    auto queryType = fBaseParams.queryType;
    if (queryType == ge::DT_FLOAT16) {
        tilingKey = 11011000000123456789UL;
    } else if (queryType == ge::DT_BF16) {
        tilingKey = 11011000000123456788UL;
    }
    OPS_LOG_I(context_, "FAGTiling MLA DoTiling success, tilingkey is %lu.", tilingKey);
    return tilingKey;
}

ge::graphStatus FlashAttentionScoreGraTilingMla::GetWorkspaceSize()
{
    auto compileInfoPtr = context_->GetCompileInfo<MultiHeadLatentAttentionGradCompileInfo>();
    uint32_t cubeCoreNum = compileInfoPtr->aicNum;
    constexpr size_t WORKSPACE_RSV_BYTE = 16 * 1024 * 1024;
    constexpr size_t GM_ALIGN = 512;
    constexpr size_t DB_NUM = 2;
    constexpr size_t matmulSize = 16 * 128 * 128;

    size_t *workspaces = context_->GetWorkspaceSizes(1);
    size_t workspaceOffset = WORKSPACE_RSV_BYTE;

    // matmal3 q
    tilingData.mlaTensorTilingData.set_dqWorkSpaceOffset(workspaceOffset);
    workspaceOffset =
        (workspaceOffset + tilingData.mlaTensorTilingData.get_qSize() * sizeof(float) + GM_ALIGN) / GM_ALIGN * GM_ALIGN;
    // matmal3 k
    tilingData.mlaTensorTilingData.set_dkWorkSpaceOffset(workspaceOffset);
    workspaceOffset = (workspaceOffset + tilingData.mlaTensorTilingData.get_kvSize() * sizeof(float) + GM_ALIGN) /
                      GM_ALIGN * GM_ALIGN;
    // matmal3 v
    tilingData.mlaTensorTilingData.set_dvWorkSpaceOffset(workspaceOffset);
    workspaceOffset = (workspaceOffset + tilingData.mlaTensorTilingData.get_kvSize() * sizeof(float) + GM_ALIGN) /
                      GM_ALIGN * GM_ALIGN;
    // sfmg workspace
    tilingData.mlaTensorTilingData.set_sfmgWorkspaceOffset(workspaceOffset);
    workspaceOffset = (workspaceOffset + tilingData.mlaTensorTilingData.get_sfmgSize() * sizeof(float) + GM_ALIGN) /
                      GM_ALIGN * GM_ALIGN;

    // matmal1/matmal2 workspace size
    tilingData.mlaTensorTilingData.set_mm1WorkspaceOffset(workspaceOffset);
    workspaceOffset =
        (workspaceOffset + cubeCoreNum * matmulSize * sizeof(float) * DB_NUM + GM_ALIGN) / GM_ALIGN * GM_ALIGN;

    tilingData.mlaTensorTilingData.set_mm2WorkspaceOffset(workspaceOffset);
    workspaceOffset =
        (workspaceOffset + cubeCoreNum * matmulSize * sizeof(float) * DB_NUM + GM_ALIGN) / GM_ALIGN * GM_ALIGN;

    constexpr uint32_t size_of_half = 2;

    tilingData.mlaTensorTilingData.set_pWorkspaceOffset(workspaceOffset);
    workspaceOffset =
        (workspaceOffset + cubeCoreNum * matmulSize * size_of_half * DB_NUM + GM_ALIGN) / GM_ALIGN * GM_ALIGN;

    tilingData.mlaTensorTilingData.set_dsWorkspaceOffset(workspaceOffset);
    workspaceOffset =
        (workspaceOffset + cubeCoreNum * matmulSize * size_of_half * DB_NUM + GM_ALIGN) / GM_ALIGN * GM_ALIGN;

    workspaceOffset += WORKSPACE_RSV_BYTE;
    // set workspace
    workspaces[0] = (workspaceOffset - 0);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FlashAttentionScoreGraTilingMla::PostTiling()
{
    auto compileInfoPtr = context_->GetCompileInfo<MultiHeadLatentAttentionGradCompileInfo>();

    // setBlockDim
    uint32_t cubeCoreNum = compileInfoPtr->aicNum;
    context_->SetBlockDim(cubeCoreNum);

    // set tilingData
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.mlaTensorTilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ASCENDC_EXTERN_C ge::graphStatus TilingPrepareForMultiHeadLatentAttentionGrad(gert::TilingParseContext *context)
{
    OPS_LOG_E_IF(context == nullptr, context, return ge::GRAPH_FAILED, "context is null.");
    fe::PlatFormInfos *platformInfoPtr = context->GetPlatformInfo();
    OPS_LOG_E_IF(platformInfoPtr == nullptr, context, return ge::GRAPH_FAILED, "platformInfoPtr is null.");

    auto compileInfoPtr = context->GetCompiledInfo<MultiHeadLatentAttentionGradCompileInfo>();
    OPS_LOG_E_IF(compileInfoPtr == nullptr, context, return ge::GRAPH_FAILED, "compileInfoPtr is null.");

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();
    compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfoPtr->l0aSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfoPtr->l0bSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfoPtr->l0cSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, compileInfoPtr->l2CacheSize);

    OPS_LOG_I(context,
              "parse TilingParseContext succ. aivNum:%u, aicNum:%u, "
              "ubSize:%lu, l1Size:%lu, l0aSize:%lu, l0bSize:%lu, l0cSize:%lu, l2CacheSize:%lu",
              compileInfoPtr->aivNum, compileInfoPtr->aicNum, compileInfoPtr->ubSize, compileInfoPtr->l1Size,
              compileInfoPtr->l0aSize, compileInfoPtr->l0bSize, compileInfoPtr->l0cSize, compileInfoPtr->l2CacheSize);

    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE_WITH_SOCVERSION(FlashAttentionScoreGrad, FlashAttentionScoreGraTilingMla, std::vector<int32_t>({(int32_t)platform_ascendc::SocVersion::ASCEND910B, (int32_t)platform_ascendc::SocVersion::ASCEND910_93}), 15600);
} // namespace optiling