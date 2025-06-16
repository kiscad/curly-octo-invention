/**
 * Copyright (c) 2024-2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file nsa_selected_attention_grad_bs1.h
 * \brief
 */

#include "nsa_selected_attention_grad_tiling_bs1.h"
#include "tiling/tiling_templates_registry.h"

namespace optiling {
namespace nsa {
constexpr uint32_t FLOAT_PRECISION_SIZE = 4;
constexpr uint32_t WORKSPACE_BASE_CAL = 32 * 1024 * 1024; // 100MB系统预留
constexpr uint32_t BLOCK = 32;                            // 32B
constexpr uint32_t B32 = 4;                               // 4B
constexpr uint32_t B16 = 2;
constexpr uint32_t BASE_LEN_256 = 256;
constexpr uint32_t BASE_LEN_64 = 64;
constexpr int64_t GM_ALIGN = 512;
constexpr uint32_t BUFFER_NUM = 1;
constexpr uint32_t PING_PONG_BUFFER = 2;

bool NsaSelectedAttentionGradTiling::IsCapable()
{
    return true;
}

uint64_t NsaSelectedAttentionGradTiling::GetTilingKey() const
{
    uint64_t tilingKey = tmpData.queryType == ge::DT_BF16 ? 0 : 1;
    if (tmpData.attenEnable) {
        tilingKey += 2;
    }
    OPS_LOG_I(context_, "NsaSelectedAttentionGrad DoTiling success, tilingkey is" " %lu.", tilingKey);
    return tilingKey;
}

ge::graphStatus NsaSelectedAttentionGradTiling::GetPlatformInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    uint64_t l2CacheSize;
    if (platformInfoPtr == nullptr) {
        auto compileInfoPtr = reinterpret_cast<const NsaSelectedAttentionGradCompileInfo *>(context_->GetCompileInfo());
        OPS_ERR_IF(compileInfoPtr == nullptr, OPS_REPORT_VECTOR_INNER_ERR(context_, "compile_info is null."),
                   return ge::GRAPH_FAILED);
        aicoreParams_.blockDim = compileInfoPtr->aivNum;
        aicoreParams_.aicNum = compileInfoPtr->aicNum;
        aicoreParams_.ubSize = compileInfoPtr->ubSize;
        aicoreParams_.l1Size = compileInfoPtr->l1Size;
        aicoreParams_.l0aSize = compileInfoPtr->l0aSize;
        aicoreParams_.l0bSize = compileInfoPtr->l0bSize;
        aicoreParams_.l0cSize = compileInfoPtr->l0cSize;
        l2CacheSize =
            compileInfoPtr->l2CacheSize; // AiCoreParams使用的是cann仓的结构体，l2CacheSize暂时定义成类成员变量
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        aicoreParams_.blockDim = ascendcPlatform.GetCoreNumAiv();
        aicoreParams_.aicNum = ascendcPlatform.GetCoreNumAic();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, aicoreParams_.ubSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, aicoreParams_.l1Size);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, l2CacheSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, aicoreParams_.l0aSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, aicoreParams_.l0bSize);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, aicoreParams_.l0cSize);
    }

    OPS_ERR_IF((aicoreParams_.blockDim == 0) || (aicoreParams_.aicNum == 0),
               OPS_REPORT_VECTOR_INNER_ERR(context_, "num of coreNum(aivNum) is %lu, num of aicNum is %lu.",
                                           aicoreParams_.blockDim, aicoreParams_.aicNum),
               return ge::GRAPH_FAILED);

    OPS_ERR_IF(aicoreParams_.ubSize <= 0 || l2CacheSize <= 0,
               OPS_REPORT_VECTOR_INNER_ERR(context_, "ubSize or l2CacheSize is invalid."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}


ge::graphStatus NsaSelectedAttentionGradTiling::GetShapeAttrsInfo()
{
    /*
    Get all shape info and attr
    */
    OPS_ERR_IF(context_ == nullptr, OPS_REPORT_VECTOR_INNER_ERR(context_, "context is nullptr."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->GetAttrs() == nullptr, OPS_REPORT_VECTOR_INNER_ERR(context_, "GetAttrs is nullptr."),
               return ge::GRAPH_FAILED);

    auto status = GetLayoutInfo();
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    status = GetBaseShapeInfo();
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    auto selcted_block_count = *context_->GetAttrs()->GetAttrPointer<int>(SELECTED_BLOCK_COUNT);
    auto selcted_block_size = *context_->GetAttrs()->GetAttrPointer<int>(SELECTED_BLOCK_SIZE);
    auto sparse_mode = *context_->GetAttrs()->GetAttrPointer<int>(SPARSE_MODE);
    tmpData.selcted_block_count = selcted_block_count;
    tmpData.selcted_block_size = selcted_block_size;
    if (sparse_mode == 0) {
        tmpData.attenEnable = false;
    } else if (sparse_mode == 2) {
        OPS_LOG_I(context_, "NsaSelectedAttentionGrad AttenMask enable.");
        tmpData.attenEnable = true;
    } else {
        OPS_LOG_E(context_, "NsaSelectedAttentionGrad only support sparse_mode=2, now sparse_mode=%d.", sparse_mode);
        return ge::GRAPH_FAILED;
    }

    tilingData.opInfo.set_scaleValue(*context_->GetAttrs()->GetAttrPointer<float>(SCALE_VALUE));
    tilingData.opInfo.set_selectedBlockCount(selcted_block_count);
    tilingData.opInfo.set_selectedBlockSize(selcted_block_size);
    return ge::GRAPH_SUCCESS;
}


ge::graphStatus NsaSelectedAttentionGradTiling::DoBlockTiling()
{
    tilingData.opInfo.set_usedCoreNum(aicoreParams_.blockDim);
    tilingData.opInfo.set_castUsedCoreNum(aicoreParams_.blockDim);
    int64_t nNums = tmpData.t1;
    int64_t formerCoreProcessNNums = CeilCommon(nNums, aicoreParams_.blockDim);
    int64_t remainCoreNum = formerCoreProcessNNums * aicoreParams_.blockDim - nNums;

    tilingData.opInfo.set_formerCoreNum(aicoreParams_.blockDim - remainCoreNum);
    tilingData.opInfo.set_formerCoreProcessNNum(formerCoreProcessNNums);
    tilingData.opInfo.set_remainCoreProcessNNum(static_cast<uint32_t>(formerCoreProcessNNums - 1));

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NsaSelectedAttentionGradTiling::DoSftTiling()
{
    constexpr int32_t maxProcessDataSize = 10 * 1024;
    uint32_t typeSize = tmpData.queryType == ge::DT_FLOAT ? B32 : B16;
    uint32_t dataSize = singleM * singleN * typeSize;

    uint32_t loop = CeilCommon(dataSize, maxProcessDataSize);
    uint32_t sftBaseM = (singleM + loop - 1) / loop;
    uint32_t sftBaseN = singleN;

    tilingData.splitCoreParams.set_sftBaseM(sftBaseM);
    tilingData.splitCoreParams.set_sftBaseN(sftBaseN);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NsaSelectedAttentionGradTiling::DoOpTiling()
{
    OPS_LOG_I(context_, "NsaSelectedAttentionGrad DoTiling start");

    // Init
    singleM = tilingData.opInfo.get_G();
    singleN = tmpData.selcted_block_count * tmpData.selcted_block_size;

    // setTilingData
    tilingData.splitCoreParams.set_singleM(singleM);
    tilingData.splitCoreParams.set_singleN(singleN);
    tilingData.splitCoreParams.set_s2OuterOuter(1);

    auto status = DoSftTiling();
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    status = DoBlockTiling();
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    status = DoCastTiling();
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    return ge::GRAPH_SUCCESS;
}

void NsaSelectedAttentionGradTiling::PrintShapeInfo()
{
    OPS_LOG_I(context_, "NsaSelectedAttentionGrad with shape b[%ld] n2[%ld] g[%ld] s1[%ld] s2[%ld] d[%ld]!",
              tilingData.opInfo.get_B(), tilingData.opInfo.get_N2(), tilingData.opInfo.get_G(),
              tilingData.opInfo.get_S1(), tilingData.opInfo.get_S2(), tilingData.opInfo.get_D());
}

ge::graphStatus NsaSelectedAttentionGradTiling::DoLibApiTiling()
{
    // calc for simpleSoftMax which dstShape is as same as srcShape
    auto simpleSoftMaxShape = ge::Shape({singleM, singleN});
    auto helpLenA = singleM * singleN * tmpData.dataTypeSize; // UB内数据类型
    AscendC::SoftMaxTilingFunc(simpleSoftMaxShape, sizeof(float), helpLenA, tilingData.softmaxTilingData);

    // calc for softmaxGrad
    auto softmaxGradShape = ge::Shape({singleM, BLOCK / tmpData.dataTypeSize});
    auto helpLenB = 2 * singleM * singleN * tmpData.dataTypeSize; // UB内数据类型 64KB
    AscendC::SoftMaxGradTilingFunc(softmaxGradShape, tmpData.dataTypeSize, helpLenB, tilingData.softmaxGradTilingData,
                                   true);

    matmul_tiling::DataType inputType = matmul_tiling::DataType::DT_FLOAT16;
    matmul_tiling::DataType outputType = matmul_tiling::DataType::DT_FLOAT;
    auto valueType = static_cast<uint32_t>(context_->GetInputDesc(VALUE)->GetDataType());
    if (valueType == ge::DT_BF16) {
        inputType = matmul_tiling::DataType::DT_BF16;
    }
    auto status = Setmm12TilingData(inputType, outputType);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    status = Setmm3TilingData(inputType, outputType);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    status = Setmm45TilingData(inputType, outputType);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NsaSelectedAttentionGradTiling::DoCastTiling()
{
    // query
    int64_t dAlign = (tilingData.opInfo.get_D() + 15) / 16 * 16;
    int64_t allNumQuery = tilingData.opInfo.get_B() * tilingData.opInfo.get_N2() * tilingData.opInfo.get_G() *
                          tilingData.opInfo.get_S1() * dAlign;
    // TND时候要按照真实的query的num数计算
    if (tilingData.opInfo.get_layout() == static_cast<uint32_t>(InputLayout::TND)) {
        allNumQuery = tmpData.t1 * tilingData.opInfo.get_N2() * tilingData.opInfo.get_G() * tilingData.opInfo.get_D();
    }

    // K V
    int64_t allNumKv = tilingData.opInfo.get_B() * tilingData.opInfo.get_N2() * tilingData.opInfo.get_S2() * dAlign;
    // TND时候要按照真实的k，v的num数计算
    if (tilingData.opInfo.get_layout() == static_cast<uint32_t>(InputLayout::TND)) {
        allNumKv = tmpData.t2 * tilingData.opInfo.get_N2() * 1 * tilingData.opInfo.get_D();
    }
    uint32_t typeSize = tmpData.queryType == ge::DT_FLOAT ? B32 : B16;
    uint32_t usedCoreNum = tilingData.opInfo.get_castUsedCoreNum();
    constexpr uint32_t postNzCoexNode = 10;
    constexpr uint32_t blockSize = 32;
    constexpr uint32_t postNzReservedN = 1;

    uint32_t postUbBaseSize = 0;
    uint32_t qPostBaseNum = 0;
    int64_t nzReservedSize = 0;
    int64_t curPostCoexNode = postNzCoexNode;
    nzReservedSize = dAlign / 16 * blockSize * postNzReservedN; // 16为一个单元长度
    postUbBaseSize = (aicoreParams_.ubSize - 2 * nzReservedSize) / curPostCoexNode /
                     BUFFER_NUM / // 开DB预留2份nzReservedSize
                     BASE_LEN_256 * BASE_LEN_256;
    qPostBaseNum = postUbBaseSize / typeSize / dAlign * tilingData.opInfo.get_D();

    OPS_ERR_IF(qPostBaseNum == 0, OPS_REPORT_VECTOR_INNER_ERR(context_, "qPostBaseNum is 0."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(usedCoreNum == 0, OPS_REPORT_VECTOR_INNER_ERR(context_, "castUsedCoreNum is 0."),
               return ge::GRAPH_FAILED);
    int64_t qPostBlockTotal = allNumQuery / dAlign * tilingData.opInfo.get_D();
    int64_t qSizeAlign = (qPostBlockTotal + BASE_LEN_256 - 1) / GM_ALIGN * GM_ALIGN * typeSize;
    int64_t qPostTailNumTmp = qPostBlockTotal % qPostBaseNum;
    int64_t qPostTailNum = qPostTailNumTmp == 0 ? qPostBaseNum : qPostTailNumTmp;
    int64_t qPostBlockOuterTotal = (qPostBlockTotal + qPostBaseNum - 1) / qPostBaseNum;
    int64_t qPostBlockFactor = (qPostBlockOuterTotal + usedCoreNum - 1) / usedCoreNum;

    int64_t kvPostBaseNum = qPostBaseNum;
    OPS_ERR_IF(kvPostBaseNum == 0, OPS_REPORT_VECTOR_INNER_ERR(context_, "kvPostBaseNum is 0."),
               return ge::GRAPH_FAILED);
    int64_t kvPostBlockTotal = allNumKv / dAlign * tilingData.opInfo.get_D();
    int64_t kvSizeAlign = (kvPostBlockTotal + GM_ALIGN - 1) / GM_ALIGN * GM_ALIGN * typeSize;
    int64_t kvPostTailNumTmp = kvPostBlockTotal % kvPostBaseNum;
    int64_t kvPostTailNum = kvPostTailNumTmp == 0 ? kvPostBaseNum : kvPostTailNumTmp;
    int64_t kvPostBlockOuterTotal = (kvPostBlockTotal + kvPostBaseNum - 1) / kvPostBaseNum;
    int64_t kvPostBlockFactor = (kvPostBlockOuterTotal + usedCoreNum - 1) / usedCoreNum;

    tilingData.postTilingData.set_coreNum(usedCoreNum);
    tilingData.postTilingData.set_scaleValue(tilingData.opInfo.get_scaleValue());
    tilingData.postTilingData.set_postUbBaseSize(postUbBaseSize);
    tilingData.postTilingData.set_qPostBlockFactor(qPostBlockFactor);
    tilingData.postTilingData.set_qPostBlockTotal(qPostBlockTotal);
    tilingData.postTilingData.set_qPostBaseNum(qPostBaseNum);
    tilingData.postTilingData.set_qPostTailNum(qPostTailNum);
    tilingData.postTilingData.set_qSizeAlign(qSizeAlign);

    tilingData.postTilingData.set_kvPostBlockFactor(kvPostBlockFactor);
    tilingData.postTilingData.set_kvPostBlockTotal(kvPostBlockTotal);
    tilingData.postTilingData.set_kvPostBaseNum(kvPostBaseNum);
    tilingData.postTilingData.set_kvPostTailNum(kvPostTailNum);
    tilingData.postTilingData.set_kvSizeAlign(kvSizeAlign);
    tilingData.postTilingData.set_nzReservedSize(nzReservedSize);

    tilingData.opInfo.set_dqWorkspaceLen((allNumQuery * B32 + GM_ALIGN - 1) / GM_ALIGN * GM_ALIGN);
    tilingData.opInfo.set_dkWorkspaceLen((allNumKv * B32 + GM_ALIGN - 1) / GM_ALIGN * GM_ALIGN);
    tilingData.opInfo.set_dvWorkspaceLen((allNumKv * B32 + GM_ALIGN - 1) / GM_ALIGN * GM_ALIGN);

    tilingData.postTilingData.set_b(tilingData.opInfo.get_B());
    tilingData.postTilingData.set_n2(tilingData.opInfo.get_N2());
    tilingData.postTilingData.set_g(tilingData.opInfo.get_G());
    tilingData.postTilingData.set_s1(tilingData.opInfo.get_S1());
    tilingData.postTilingData.set_s2(tilingData.opInfo.get_S2());
    tilingData.postTilingData.set_d(tilingData.opInfo.get_D());

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NsaSelectedAttentionGradTiling::GetWorkspaceSize()
{
    int64_t currentUseCoreNum = tilingData.opInfo.get_usedCoreNum();
    int64_t launchBlockDims = aicoreParams_.blockDim;
    int64_t inputDtypeSize = tmpData.queryType == ge::DT_FLOAT ? B32 : B16;
    int64_t selectedS2 = tmpData.selcted_block_count * tmpData.selcted_block_size;

    // Tiling传递的内存大小、起始地址，统一为字节数，单位为B
    auto blockdim = CalcTschBlockDim(launchBlockDims, aicoreParams_.aicNum, aicoreParams_.blockDim);
    OPS_ERR_IF(
        blockdim == 0, OPS_REPORT_VECTOR_INNER_ERR(context_, "blockdim is 0, aicNum is %lu, aivNum is %lu.",
                                           aicoreParams_.aicNum, aicoreParams_.blockDim),
               return ge::GRAPH_FAILED);
    context_->SetBlockDim(blockdim);

    // 系统预留
    int64_t sysLen = WORKSPACE_BASE_CAL;
    // mm
    int64_t mm1WorkspaceLen = singleM * singleN * B32;
    int64_t mm2WorkspaceLen = singleM * singleN * B32;
    int64_t mm3InputWorkspaceLen = singleM * singleN * inputDtypeSize;
    int64_t mm4InputWorkspaceLen = singleM * singleN * inputDtypeSize;
    mm1WorkspaceLen = AlignData(mm1WorkspaceLen, GM_ALIGN);
    mm2WorkspaceLen = AlignData(mm2WorkspaceLen, GM_ALIGN);
    mm3InputWorkspaceLen = AlignData(mm3InputWorkspaceLen, GM_ALIGN);
    mm4InputWorkspaceLen = AlignData(mm4InputWorkspaceLen, GM_ALIGN);

    mm1WorkspaceLen *= PING_PONG_BUFFER;
    mm2WorkspaceLen *= PING_PONG_BUFFER;
    mm3InputWorkspaceLen *= PING_PONG_BUFFER;
    mm4InputWorkspaceLen *= PING_PONG_BUFFER;

    // Gather/Scatter
    int64_t selectedKWorkspaceLen = selectedS2 * tmpData.d * inputDtypeSize;
    int64_t selectedVWorkspaceLen = selectedKWorkspaceLen;
    int64_t scatterDkWorkspaceLen = selectedS2 * tmpData.d * B32;
    int64_t scatterDvWorkspaceLen = scatterDkWorkspaceLen;
    selectedKWorkspaceLen = AlignData(selectedKWorkspaceLen, GM_ALIGN);
    selectedVWorkspaceLen = AlignData(selectedVWorkspaceLen, GM_ALIGN);
    scatterDkWorkspaceLen = AlignData(scatterDkWorkspaceLen, GM_ALIGN);
    scatterDvWorkspaceLen = AlignData(scatterDvWorkspaceLen, GM_ALIGN);

    selectedKWorkspaceLen *= PING_PONG_BUFFER;
    selectedVWorkspaceLen *= PING_PONG_BUFFER;
    scatterDkWorkspaceLen *= PING_PONG_BUFFER;
    scatterDvWorkspaceLen *= PING_PONG_BUFFER;

    int64_t dqWorkspaceLen = tilingData.opInfo.get_dqWorkspaceLen();
    int64_t dkWorkspaceLen = tilingData.opInfo.get_dkWorkspaceLen();
    int64_t dvWorkspaceLen = tilingData.opInfo.get_dvWorkspaceLen();
    // set global workspace
    // 内存顺序排布
    size_t *workspaces = context_->GetWorkspaceSizes(1);
    workspaces[0] = sysLen;
    workspaces[0] += (selectedKWorkspaceLen + selectedVWorkspaceLen) * currentUseCoreNum;
    workspaces[0] += (mm1WorkspaceLen + mm2WorkspaceLen) * currentUseCoreNum;
    workspaces[0] += (mm3InputWorkspaceLen + mm4InputWorkspaceLen) * currentUseCoreNum;
    workspaces[0] += (scatterDkWorkspaceLen + scatterDvWorkspaceLen) * currentUseCoreNum;
    workspaces[0] += dqWorkspaceLen + dkWorkspaceLen + dvWorkspaceLen;

    tilingData.opInfo.set_mm1WorkspaceLen(mm1WorkspaceLen);
    tilingData.opInfo.set_mm2WorkspaceLen(mm2WorkspaceLen);
    tilingData.opInfo.set_mm3InputWorkspaceLen(mm3InputWorkspaceLen);
    tilingData.opInfo.set_mm4InputWorkspaceLen(mm4InputWorkspaceLen);
    tilingData.opInfo.set_selectedKWorkspaceLen(selectedKWorkspaceLen);
    tilingData.opInfo.set_selectedVWorkspaceLen(selectedVWorkspaceLen);
    tilingData.opInfo.set_scatterDkWorkspaceLen(scatterDkWorkspaceLen);
    tilingData.opInfo.set_scatterDvWorkspaceLen(scatterDvWorkspaceLen);

    int64_t workspaceOffsets = (selectedKWorkspaceLen + selectedVWorkspaceLen) * currentUseCoreNum;
    workspaceOffsets += (mm1WorkspaceLen + mm2WorkspaceLen) * currentUseCoreNum;
    workspaceOffsets += (mm3InputWorkspaceLen + mm4InputWorkspaceLen) * currentUseCoreNum;
    workspaceOffsets += (scatterDkWorkspaceLen + scatterDvWorkspaceLen) * currentUseCoreNum;
    tilingData.postTilingData.set_dqWorkSpaceOffset(workspaceOffsets);

    workspaceOffsets = workspaceOffsets + tilingData.opInfo.get_dqWorkspaceLen();
    tilingData.postTilingData.set_dkWorkSpaceOffset(workspaceOffsets);

    workspaceOffsets = workspaceOffsets + tilingData.opInfo.get_dkWorkspaceLen();
    tilingData.postTilingData.set_dvWorkSpaceOffset(workspaceOffsets);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NsaSelectedAttentionGradTiling::PostTiling()
{
    // 判断如果GetDataSize > GetCapacity的异常情况,其中确定性计算下终止流程，非确定性计算流入下一个模板判断
    OPS_ERR_IF((tilingData.GetDataSize() > context_->GetRawTilingData()->GetCapacity()) &&
                   (context_->GetDeterministic() == 1),
               OPS_LOG_E(context_, "The size of TilingDataSize[%zu] is larger than the size of MaxDataCapacity[%zu].",
                         tilingData.GetDataSize(), context_->GetRawTilingData()->GetCapacity()),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF((tilingData.GetDataSize() > context_->GetRawTilingData()->GetCapacity()) &&
                   (context_->GetDeterministic() != 1),
               OPS_LOG_W(context_, "The size of TilingDataSize[%zu] is larger than the size of MaxDataCapacity[%zu].",
                         tilingData.GetDataSize(), context_->GetRawTilingData()->GetCapacity()),
               return ge::GRAPH_PARAM_INVALID);

    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NsaSelectedAttentionGradTiling::GetLayoutInfo()
{
    const char *inputLayout = context_->GetAttrs()->GetAttrPointer<char>(INPUT_LAYOUT);
    if (strcmp(inputLayout, TND_STR) != 0) {
        OPS_LOG_E(context_, "NsaSelectedAttentionGrad only support TND layout, now layout is %s.", inputLayout);
        return ge::GRAPH_FAILED;
    }

    tilingData.opInfo.set_layout(static_cast<uint32_t>(InputLayout::TND));
    tmpData.layout = tilingData.opInfo.get_layout();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NsaSelectedAttentionGradTiling::SetBaseInfo(const gert::Shape &queryShape, const gert::Shape &keyShape,
                                                            int64_t dimN1)
{
    OPS_ERR_IF(dimN1 == 0, OPS_LOG_W(context_, "headNum is 0."), return ge::GRAPH_PARAM_INVALID);

    uint32_t dimSize = queryShape.GetDimNum();
    const char *inputLayout = context_->GetAttrs()->GetAttrPointer<char>(INPUT_LAYOUT);
    OPS_ERR_IF(static_cast<size_t>(dimSize) != strlen(inputLayout),
               OPS_LOG_W(context_, "layout dims is not inputLayout's length."), return ge::GRAPH_PARAM_INVALID);

    if (tilingData.opInfo.get_layout() == static_cast<uint32_t>(InputLayout::TND)) {
        auto actualSeqQlenTensor = context_->GetOptionalInputTensor(ACTUAL_SEQ_Q_LEN);
        auto actualSeqKvlenTensor = context_->GetOptionalInputTensor(ACTUAL_SEQ_KV_LEN);
        OPS_ERR_IF((actualSeqQlenTensor == nullptr || actualSeqKvlenTensor == nullptr),
                   OPS_LOG_W(context_, "actualSeqQlenTensor or actualSeqKvlenTensor is nullptr."),
                   return ge::GRAPH_PARAM_INVALID);

        const size_t seqQShapeSize = static_cast<size_t>(actualSeqQlenTensor->GetShapeSize());
        const size_t kvSeqShapeSize = static_cast<size_t>(actualSeqKvlenTensor->GetShapeSize());
        OPS_ERR_IF((seqQShapeSize != kvSeqShapeSize),
                   OPS_LOG_W(context_, "actualSeqQlenTensor shapeSize is not equal actualSeqKvlenTensor."),
                   return ge::GRAPH_PARAM_INVALID);

        std::vector<int64_t> actualSeqQlen;
        std::vector<int64_t> actualSeqKvlen;
        const int64_t *qValue = actualSeqQlenTensor->GetData<int64_t>();
        const int64_t *kvValue = actualSeqKvlenTensor->GetData<int64_t>();
        OPS_ERR_IF((qValue == nullptr || kvValue == nullptr),
                   OPS_REPORT_VECTOR_INNER_ERR(context_, "qValue or kvValue is nullptr."), return ge::GRAPH_FAILED);
        int64_t tempN2 = keyShape.GetDim(DIM_1);
        for (size_t i = 0; i < seqQShapeSize; i++) {
            int64_t qSeqLen = (i == 0 ? qValue[i] : (qValue[i] - qValue[i - 1]));
            int64_t kvSeqLen = (i == 0 ? kvValue[i] : (kvValue[i] - kvValue[i - 1]));
            tmpData.actualSeqQlen.push_back(qSeqLen);
            tmpData.actualSeqKvlen.push_back(kvSeqLen);
            int64_t s1s2Product = tmpData.actualSeqQlen[i] * tmpData.actualSeqKvlen[i];
            tmpData.sumS1S2Product += s1s2Product;
            int64_t s1s2ProductAlign = s1s2Product;
            s1s2ProductAlign =
                CeilCommon(tmpData.actualSeqQlen[i], BASE_LEN_64) * CeilCommon(tmpData.actualSeqKvlen[i], BASE_LEN_64);
            // 将s1*s2的权重，按照B*N2的大小进行摊开存储，摊开顺序是先N2再B
            for (int64_t n2 = 0; n2 < tempN2; n2++) {
                tmpData.s1s2Weight.push_back(s1s2ProductAlign);
            }
            if (qSeqLen == 0 || kvSeqLen == 0) {
                tndEmptyTensorFlag = true;
                OPS_LOG_I(context_, "TND EmptyInput detected, tndEmptyTensorFlag is set to True");
            }
        }

        tmpData.t1 = queryShape.GetDim(DIM_0);
        tmpData.t2 = keyShape.GetDim(DIM_0);
        uint64_t tailZeroCount = 0;
        for (auto i = seqQShapeSize - 1; i >= 1; --i) {
            if (tmpData.actualSeqQlen[i] == 0) {
                ++tailZeroCount;
            } else {
                break;
            }
        }
        auto realBSize = seqQShapeSize - tailZeroCount;
        tilingData.opInfo.set_B(realBSize);

        // query [t1, n1, d]   kv [t2, n2, d]   dy [t1, n1, d]
        OPS_ERR_IF(keyShape.GetDim(DIM_1) == 0, OPS_LOG_W(context_, "dim 1 of key is 0."),
                   return ge::GRAPH_PARAM_INVALID);
        tilingData.opInfo.set_G(queryShape.GetDim(DIM_1) / keyShape.GetDim(DIM_1));
        OPS_ERR_IF(tilingData.opInfo.get_G() == 0, OPS_LOG_W(context_, "g is 0"), return ge::GRAPH_PARAM_INVALID);
        tilingData.opInfo.set_N2(keyShape.GetDim(DIM_1));
        tilingData.opInfo.set_S1(*std::max_element(tmpData.actualSeqQlen.begin(), tmpData.actualSeqQlen.end()));
        tilingData.opInfo.set_S2(*std::max_element(tmpData.actualSeqKvlen.begin(), tmpData.actualSeqKvlen.end()));
        tilingData.opInfo.set_D(queryShape.GetDim(DIM_2));
    } else {
        OPS_LOG_E(context_, "inputLayout is invalid");
        return ge::GRAPH_FAILED;
    }
    tmpData.b = tilingData.opInfo.get_B();
    tmpData.n2 = tilingData.opInfo.get_N2();
    tmpData.g = tilingData.opInfo.get_G();
    tmpData.d = tilingData.opInfo.get_D();
    tmpData.s1 = tilingData.opInfo.get_S1();
    tmpData.s2 = tilingData.opInfo.get_S2();

    auto ret = CheckDtypeValid(context_);
    OPS_ERR_IF(
        ret != ge::GRAPH_SUCCESS, OPS_LOG_W(context_, "dtype is invalid."), return ret);

    return CheckTndShapeValid(context_, tmpData.t1, dimN1, tmpData.d);
}

ge::graphStatus NsaSelectedAttentionGradTiling::GetBaseShapeInfo()
{
    OPS_ERR_IF(((context_->GetInputShape(QUERY) == nullptr) || (context_->GetInputShape(KEY) == nullptr)),
               OPS_REPORT_VECTOR_INNER_ERR(context_, "InputShape of query or key is nullptr."),
               return ge::GRAPH_FAILED);
    const gert::Shape &queryShape = context_->GetInputShape(QUERY)->GetStorageShape();
    const gert::Shape &keyShape = context_->GetInputShape(KEY)->GetStorageShape();
    int64_t dimN1 = *context_->GetAttrs()->GetAttrPointer<int>(HEAD_NUM); // headNum is as same as N1
    auto shapeStatus = SetBaseInfo(queryShape, keyShape, dimN1);
    if (shapeStatus != ge::GRAPH_SUCCESS) {
        return shapeStatus;
    }

    const gert::StorageShape *kShape = context_->GetInputShape(KEY);
    const gert::StorageShape *vShape = context_->GetInputShape(VALUE);

    auto ret = IsSameShape(kShape, vShape);
    OPS_ERR_IF(
        !ret, OPS_REPORT_VECTOR_INNER_ERR(context_, "NsaSelectedAttentionGrad different shape keyShape and valueShape."),
        return ge::GRAPH_FAILED);
    tmpData.dataTypeSize = FLOAT_PRECISION_SIZE;
    tmpData.queryType = static_cast<uint32_t>(context_->GetInputDesc(QUERY)->GetDataType());


    return ge::GRAPH_SUCCESS;
}


ge::graphStatus NsaSelectedAttentionGradTiling::Setmm12TilingData(matmul_tiling::DataType inputDtype,
                                                                  matmul_tiling::DataType outputDtype)
{
    matmul_tiling::MatmulApiTiling mm1;
    mm1.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, inputDtype, false);
    mm1.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, inputDtype, true);
    mm1.SetCType(matmul_tiling::TPosition::VECCALC, matmul_tiling::CubeFormat::ND, outputDtype);
    mm1.SetShape(singleM, singleN, tmpData.d);
    mm1.SetOrgShape(singleM, singleN, tmpData.d);
    mm1.SetBias(false);
    mm1.SetBufferSpace(aicoreParams_.l1Size, aicoreParams_.l0cSize);
    mm1.SetFixSplit(singleM, singleN, -1);

    OPS_ERR_IF((mm1.GetTiling(tilingData.mm1TilingData) != 0),
               OPS_LOG_W(context_, "NsaSelectedAttentionGrad mm1 GetTiling Failed."), return ge::GRAPH_PARAM_INVALID);
    tilingData.mm1TilingData.set_shareMode(0);
    tilingData.mm1TilingData.set_shareL1Size(aicoreParams_.l1Size);
    tilingData.mm1TilingData.set_shareL0CSize(aicoreParams_.l0cSize);
    tilingData.mm1TilingData.set_iterateOrder(1);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NsaSelectedAttentionGradTiling::Setmm3TilingData(matmul_tiling::DataType inputDtype,
                                                                 matmul_tiling::DataType outputDtype)
{
    matmul_tiling::MatmulApiTiling mm31;
    mm31.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, inputDtype, false);
    mm31.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, inputDtype, false);
    mm31.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, outputDtype);
    mm31.SetShape(singleM, tilingData.opInfo.get_D(), singleN);
    mm31.SetOrgShape(singleM, tilingData.opInfo.get_D(), singleN);
    mm31.SetBias(false);

    mm31.SetBufferSpace(aicoreParams_.l1Size, aicoreParams_.l0cSize);
    OPS_ERR_IF((mm31.GetTiling(tilingData.mm31TilingData) != 0),
               OPS_LOG_W(context_, "NsaSelectedAttentionGrad mm3 GetTiling Failed."), return ge::GRAPH_PARAM_INVALID);
    tilingData.mm31TilingData.set_shareMode(0);
    tilingData.mm31TilingData.set_shareL1Size(aicoreParams_.l1Size);
    tilingData.mm31TilingData.set_shareL0CSize(aicoreParams_.l0cSize);
    tilingData.mm31TilingData.set_iterateOrder(0);

    return ge::GRAPH_SUCCESS;
}


ge::graphStatus NsaSelectedAttentionGradTiling::Setmm45TilingData(matmul_tiling::DataType inputDtype,
                                                                  matmul_tiling::DataType outputDtype)
{
    matmul_tiling::MatmulApiTiling mm4;
    mm4.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, inputDtype, true);
    mm4.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, inputDtype, false);
    mm4.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, outputDtype);
    mm4.SetShape(singleN, tilingData.opInfo.get_D(), singleM);
    mm4.SetOrgShape(singleN, tilingData.opInfo.get_D(), singleM);
    mm4.SetBias(false);

    mm4.SetBufferSpace(aicoreParams_.l1Size, aicoreParams_.l0cSize);
    OPS_ERR_IF((mm4.GetTiling(tilingData.mm4TilingData) != 0),
               OPS_LOG_W(context_, "NsaSelectedAttentionGrad mm44 GetTiling Failed."), return ge::GRAPH_PARAM_INVALID);
    tilingData.mm4TilingData.set_shareMode(0);
    tilingData.mm4TilingData.set_shareL1Size(aicoreParams_.l1Size);
    tilingData.mm4TilingData.set_shareL0CSize(aicoreParams_.l0cSize);
    tilingData.mm4TilingData.set_iterateOrder(0);

    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("NsaSelectedAttentionGrad", NsaSelectedAttentionGradTiling, 1);

} // namespace nsa
} // namespace optiling
