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
 * \file nsa_compress_attention_infer_tiling.cpp
 * \brief
 */

#include "nsa_compress_attention_infer_tiling.h"
#include "nsa_compress_attention_infer_tiling_utils.h"
#include "register/op_def_registry.h"
#include "error/ops_error.h"

#include <register/op_impl_registry.h>
#include "tiling/data_copy_transpose_tiling.h"
#include "tiling/tiling_templates_registry.h"
using namespace AscendC;
using namespace matmul_tiling;

namespace optiling {

ge::graphStatus NCAITiling::GetNpuInfo()
{
    OPS_ERR_IF(ncaiContext_->platformInfo == nullptr,
        OPS_REPORT_VECTOR_INNER_ERR(ncaiContext_->opName, "GetPlatformInfo is nullptr."), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(this->ncaiContext_->platformInfo);
    OPS_ERR_IF(ascendcPlatform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P,
        OPS_LOG_E(ncaiContext_->opName, "does not support Atlas300I platform"), return ge::GRAPH_FAILED);
    aivNum_ = ascendcPlatform.GetCoreNumAiv();
    aicNum_ = ascendcPlatform.GetCoreNumAic();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    libapiSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NCAITiling::CheckQkv()
{
    auto qDtype = ncaiContext_->query.desc->GetDataType();
    auto kDtype = ncaiContext_->key.desc->GetDataType();
    auto vDtype = ncaiContext_->value.desc->GetDataType();
    auto qDimNum = ncaiContext_->query.shape->GetStorageShape().GetDimNum();
    auto kDimNum = ncaiContext_->key.shape->GetStorageShape().GetDimNum();
    auto vDimNum = ncaiContext_->value.shape->GetStorageShape().GetDimNum();
    OPS_ERR_IF(qDtype != ge::DataType::DT_FLOAT16 && qDtype != ge::DataType::DT_BF16,
        OPS_LOG_E(ncaiContext_->opName, "datatype of q must be fp16 or bf16"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(kDtype != qDtype || vDtype != qDtype,
        OPS_LOG_E(ncaiContext_->opName, "datatype of q, k, v are inconsistent"), return ge::GRAPH_FAILED);
    if (strcmp(ncaiContext_->layOut, "TND") == 0) {
        OPS_ERR_IF(qDimNum != 3U,
            OPS_LOG_E(ncaiContext_->opName, "q DimNum must be 3 in TND format"), return ge::GRAPH_FAILED);
    } else {
        OPS_LOG_E(ncaiContext_->opName, "q format only supports 'TND'");
        return ge::GRAPH_FAILED;
    }
    if (pagedAttentionFlag_ == true) {
        OPS_ERR_IF(kDimNum != 3U || vDimNum != 3U,
            OPS_LOG_E(ncaiContext_->opName, "k and v DimNum must be 3 for paged attention"), return ge::GRAPH_FAILED);
    } else {
        OPS_LOG_E(ncaiContext_->opName, "only supports paged kv cache");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NCAITiling::CheckQkvShape()
{
    // query、blockTable、actualCmpKvSeqLen的第一维是否相同
    uint32_t batchSizeInQ = ncaiContext_->query.shape->GetStorageShape().GetDim(DIM_0);
    uint64_t batchSizeInBlockTable = ncaiContext_->blockTable.tensor->GetStorageShape().GetDim(DIM_0);
    uint64_t batchSizeInCmpKvSeqLen = ncaiContext_->actualCmpKvSeqLengths.tensor->GetStorageShape().GetDim(DIM_0);
    OPS_ERR_IF(batchSizeInQ != batchSizeInBlockTable || batchSizeInBlockTable != batchSizeInCmpKvSeqLen,
        OPS_LOG_E(ncaiContext_->opName, "batchSize in q, blockTable, actualCmpKvSeqLengths must be equal"),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(batchSizeInQ <= 0U,
        OPS_LOG_E(ncaiContext_->opName, "batchSize should be greater than 0"), return ge::GRAPH_FAILED);
    
    // query第二维是否等于 attr中的qHeadNum_
    uint32_t headNumInQ = ncaiContext_->query.shape->GetStorageShape().GetDim(DIM_1);
    OPS_ERR_IF(headNumInQ != qHeadNum_,
        OPS_LOG_E(ncaiContext_->opName, "headNum in query, attr must be euqal"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(headNumInQ <= 0,
        OPS_LOG_E(ncaiContext_->opName, "headNum should be greater than 0"), return ge::GRAPH_FAILED);
    
    // key的第一维 和 value的第一维是否相同
    uint32_t numBlocksInK = ncaiContext_->key.shape->GetStorageShape().GetDim(DIM_0);
    uint32_t numBlocksInV = ncaiContext_->value.shape->GetStorageShape().GetDim(DIM_0);
    OPS_ERR_IF(numBlocksInK != numBlocksInV,
        OPS_LOG_E(ncaiContext_->opName, "numBlocks in k, v must be euqal"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(numBlocksInK <= 0,
        OPS_LOG_E(ncaiContext_->opName, "numBlocks should be greater than 0"), return ge::GRAPH_FAILED);
    
    // key的第2维 和 value的第2维 和 参数中的pageBlockSize是否相同
    uint32_t blockSizeInK = ncaiContext_->key.shape->GetStorageShape().GetDim(DIM_1);
    uint32_t blockSizeInV = ncaiContext_->value.shape->GetStorageShape().GetDim(DIM_1);
    OPS_ERR_IF(blockSizeInK != blockSizeInV || blockSizeInV != *ncaiContext_->blockSize,
        OPS_LOG_E(ncaiContext_->opName, "pageBlockSize in k, v, attr must be equal"), return ge::GRAPH_FAILED);
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NCAITiling::CheckTopK()
{   
    uint32_t selectKvSeqlenMax = (sMax_ - ONE) * compStrideD_ + compSizeL_;
    uint32_t selectBlockNumMax = (selectKvSeqlenMax + selectSize_ - ONE) / selectSize_;
    uint32_t selectKvSeqlenMin = (sMin_ - ONE) * compStrideD_ + compSizeL_;
    uint32_t selectBlockNumMin = (selectKvSeqlenMin + selectSize_ - ONE) / selectSize_;
    OPS_ERR_IF(selectBlockNumMax > 4096U, 
        OPS_LOG_E(ncaiContext_->opName, "selectBlockNum must be within (0, 4096]"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(selectBlockNumMin < *ncaiContext_->selectNum, 
        OPS_LOG_E(ncaiContext_->opName, "selectBlockCount should be smaller than the total candidate select blocks"),
                  return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NCAITiling::CheckAttr()
{   
    OPS_ERR_IF(compSizeL_ % 16U != 0, 
        OPS_LOG_E(ncaiContext_->opName, "compressBlockSize must be a multiple of 16"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(compStrideD_ % 16U != 0, 
        OPS_LOG_E(ncaiContext_->opName, "compressStride must be a multiple of 16"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(selectSize_ % 16U != 0, 
        OPS_LOG_E(ncaiContext_->opName, "selectBlockSize must be a multiple of 16"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(compSizeL_ < compStrideD_, 
        OPS_LOG_E(ncaiContext_->opName, "compressStride can not be greater than compressBlockSize"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(compSizeL_ > selectSize_, 
        OPS_LOG_E(ncaiContext_->opName, "compressBlockSize can not be greater than selectBlockSize"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(selectSize_ % compStrideD_ != 0, 
        OPS_LOG_E(ncaiContext_->opName, "selectBlockSize must be divisible by compressStride"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(compSizeL_ != 16U && compSizeL_ != 32U && compSizeL_ != 64U, 
        OPS_LOG_E(ncaiContext_->opName, "compressBlockSize must be 16 or 32 or 64"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(compStrideD_ != 16U && compStrideD_ != 32U && compStrideD_ != 64U, 
        OPS_LOG_E(ncaiContext_->opName, "compressStride must be 16 or 32 or 64"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(selectSize_ != 16U && selectSize_ != 32U && selectSize_ != 64U, 
        OPS_LOG_E(ncaiContext_->opName, "selectBlockSize must be 16 or 32 or 64"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(*ncaiContext_->blockSize <= 0 || *ncaiContext_->blockSize > 128U, 
        OPS_LOG_E(ncaiContext_->opName, "pageBlockSize must be within (0, 128]"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(*ncaiContext_->blockSize % 16U != 0, 
        OPS_LOG_E(ncaiContext_->opName, "pageBlockSize must be a multiple of 16"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(*this->ncaiContext_->numHeads % *this->ncaiContext_->kvHeadNums != 0, 
        OPS_LOG_E(ncaiContext_->opName, "numHeads must be a multiple of kvHeadNums"), return ge::GRAPH_FAILED);
    if (CheckTopK() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NCAITiling::ParamsPostCheck()
{   
    groupSize_ = qHeadNum_ / kvHeadNum_;
    OPS_ERR_IF(groupSize_ <= 0 || groupSize_ > 128U,
        OPS_LOG_E(ncaiContext_->opName, "groupSize_ must be within (0, 128]"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(128 % groupSize_ != 0,
        OPS_LOG_E(ncaiContext_->opName, "groupSize_ must be divisible by 128"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(blockSize_ <= 0 || blockSize_ > 128U,
        OPS_LOG_E(ncaiContext_->opName, "blockSize must be within (0, 128]"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(blockSize_ % 16U != 0,
        OPS_LOG_E(ncaiContext_->opName, "blockSize must be a multiple of 16"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(headSizeQk_ <= 0 || headSizeQk_ > 192U,
        OPS_LOG_E(ncaiContext_->opName, "headSizeQK must be within (0, 192]"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(headSizeVo_ <= 0 || headSizeVo_ > 128U,
        OPS_LOG_E(ncaiContext_->opName, "headSizeVO must be within (0, 128]"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(headSizeVo_ > headSizeQk_,
        OPS_LOG_E(ncaiContext_->opName, "headSizeVo_ can not be greater than headSizeQk_"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(sMax_ <= 0 || sMax_ > SEQLEN_LIMIT,
        OPS_LOG_E(ncaiContext_->opName, "maxSeqlen must be within (0, 8192]"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NCAITiling::ProcessQkv()
{   
    if (CheckQkv() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    batchSize_ = ncaiContext_->query.shape->GetStorageShape().GetDim(0);
    qHeadNum_ = *this->ncaiContext_->numHeads;
    kvHeadNum_ = *this->ncaiContext_->kvHeadNums;
    scaleValue_ = *this->ncaiContext_->scaleValue;
    qSeqSize_ = 1U;
    if (strcmp(ncaiContext_->layOut, "TND") == 0 && pagedAttentionFlag_ == true) {
        headSizeQk_ = ncaiContext_->query.shape->GetStorageShape().GetDim(DIM_2);
        headSizeVo_ = (ncaiContext_->value.shape->GetStorageShape().GetDim(DIM_2)) / kvHeadNum_;
        blockSize_ = ncaiContext_->value.shape->GetStorageShape().GetDim(DIM_1);
        maxBlockNumPerBatch_ = ncaiContext_->blockTable.tensor->GetStorageShape().GetDim(DIM_1);
        OPS_ERR_IF(GetMaxMinSeqlen() != ge::GRAPH_SUCCESS,
            OPS_LOG_E(ncaiContext_->opName, "get max/min seqlen failed"), return ge::GRAPH_FAILED);
    } else {
        return ge::GRAPH_FAILED;
    }
    if (CheckQkvShape() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NCAITiling::ProcessEpilogue()
{
    selectSize_ = *this->ncaiContext_->selectSize;
    selectNum_ = *this->ncaiContext_->selectNum;
    compSizeL_ = *this->ncaiContext_->compSizeL;
    compStrideD_ = *this->ncaiContext_->compStrideD;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NCAITiling::ProcessInput()
{
    if (ProcessQkv() != ge::GRAPH_SUCCESS ||
        ProcessEpilogue() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckAttr() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NCAITiling::SplitBN()
{   
    uint32_t corePerBatch = (aicNum_ + batchSize_ - ONE) / batchSize_;
    uint32_t kvHeadSplitSize = (kvHeadNum_ + corePerBatch - ONE) / corePerBatch;
    uint32_t rowLimitQp = ROW_LIMIT_QP;
    groupSize_ = qHeadNum_ / kvHeadNum_;
    uint32_t kvHeadSplitSizeLimit = rowLimitQp / groupSize_;
    kvHeadSplitSize_ = (kvHeadSplitSize > kvHeadSplitSizeLimit) ? kvHeadSplitSizeLimit : kvHeadSplitSize;
    processPerBatch_ = (kvHeadNum_ + kvHeadSplitSize_ - ONE) / kvHeadSplitSize_;
    processNum_ = processPerBatch_ * batchSize_;

    coreNumUsed_ = std::max(std::min(aicNum_, processNum_), ONE);
    ncaiContext_->blockDim = coreNumUsed_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NCAITiling::Split()
{
    return SplitBN();
}

ge::graphStatus NCAITiling::FillTilingData()
{
    tilingData_->baseParams.set_batchSize(batchSize_);
    tilingData_->baseParams.set_seqSize(sMax_);
    tilingData_->baseParams.set_qSeqSize(qSeqSize_);
    tilingData_->baseParams.set_qHeadNum(qHeadNum_);
    tilingData_->baseParams.set_kvHeadNum(kvHeadNum_);
    tilingData_->baseParams.set_headSizeQk(headSizeQk_);
    tilingData_->baseParams.set_headSizeVo(headSizeVo_);
    tilingData_->baseParams.set_blockSize(blockSize_);
    tilingData_->baseParams.set_groupSize(groupSize_);
    tilingData_->baseParams.set_maxBlockNumPerBatch(maxBlockNumPerBatch_);
    tilingData_->baseParams.set_scaleValue(scaleValue_);
    tilingData_->baseParams.set_attenMaskFlag(attenMaskFlag_);
    tilingData_->baseParams.set_selectSize(selectSize_);
    tilingData_->baseParams.set_selectNum(selectNum_);
    tilingData_->baseParams.set_compSizeL(compSizeL_);
    tilingData_->baseParams.set_compStrideD(compStrideD_);
    tilingData_->baseParams.set_ubSize(ubSize_);
    tilingData_->baseParams.set_workSpaceElemNum(workSpaceElemNum_);
    tilingData_->baseParams.set_mm1ResWorkSpaceSize(mm1ResWorkSpaceSize_);
    tilingData_->baseParams.set_mm2InWorkSpaceSize(mm2InWorkSpaceSize_);
    tilingData_->baseParams.set_scoreInWorkSpaceSize(scoreInWorkSpaceSize_);
    tilingData_->baseParams.set_topKInWorkSpaceSize(topKInWorkSpaceSize_);

    tilingData_->splitBNParams.set_coreNumUsed(coreNumUsed_);
    tilingData_->splitBNParams.set_kvHeadSplitSize(kvHeadSplitSize_);
    tilingData_->splitBNParams.set_processPerBatch(processPerBatch_);
    tilingData_->splitBNParams.set_processNum(processNum_);

    tilingData_->splitBNParams.set_bnTotalSize(bnTotalSize_);
    tilingData_->splitBNParams.set_headCoreNum(headCoreNum_);
    tilingData_->splitBNParams.set_tailCoreNum(tailCoreNum_);
    tilingData_->splitBNParams.set_bnPerHeadCore(bnPerHeadCore_);
    tilingData_->splitBNParams.set_bnPerTailCore(bnPerTailCore_);
    
    tilingData_->splitBNParams.set_rowLenPerHeadCore(rowLenPerHeadCore_);
    tilingData_->splitBNParams.set_rowLenPerTailCore(rowLenPerTailCore_);
    tilingData_->splitBNParams.set_baseRowLenHeadCore(baseRowLenHeadCore_);
    tilingData_->splitBNParams.set_baseRowLenTailCore(baseRowLenTailCore_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NCAITiling::CalcWorkSpace()
{
    // workspace总共分为四部分：S(fp32, db), P(fp32), P(fp16/bf16)
    groupSize_ = qHeadNum_ / kvHeadNum_;
    uint32_t rowNumSp = groupSize_ * kvHeadSplitSize_;
    uint32_t colNumSp = (sMax_ + BLOCK_SIZE - ONE) / BLOCK_SIZE * BLOCK_SIZE;
    uint32_t mm1ResElemSize = 4U;
    uint32_t mm2InElemSize = 2U;
    uint32_t scoreInElemSize = 4U;
    uint32_t bufferNum = 2U;
    workSpaceSize_ = libapiSize_;
    blockDim_ = coreNumUsed_;
    workSpaceElemNum_ = rowNumSp * colNumSp;
    mm1ResWorkSpaceSize_ = workSpaceElemNum_ * mm1ResElemSize * bufferNum * blockDim_;

    mm2InWorkSpaceSize_ = workSpaceElemNum_ * mm2InElemSize * bufferNum * blockDim_;  // mm2In开db
    scoreInWorkSpaceSize_ = workSpaceElemNum_ * scoreInElemSize * blockDim_;
    topKInWorkSpaceSize_  = workSpaceElemNum_ * scoreInElemSize * blockDim_ / groupSize_;

    workSpaceSize_ += mm1ResWorkSpaceSize_ + mm2InWorkSpaceSize_ + scoreInWorkSpaceSize_ + topKInWorkSpaceSize_;
    if (ncaiContext_->workSpaces) {
        ncaiContext_->workSpaces[0] = workSpaceSize_;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NCAITiling::SoftmaxTiling()
{
    ge::Shape srcShape;
    uint32_t alignedColLen = (sMax_ + COLLEN_ALIGNED_REQUIRED - ONE) / COLLEN_ALIGNED_REQUIRED * COLLEN_ALIGNED_REQUIRED;
    uint32_t used_ubSize = static_cast<uint32_t>(ubSize_) / SINGLE_UB_SIZE_BFLOAT16;
    uint32_t dataNumSingleUb = used_ubSize / SOFTMAX_INPUT_DATA_BYTE;
    uint32_t ubAvail = dataNumSingleUb / alignedColLen;
    uint32_t groupNumPerHeadCore = (kvHeadSplitSize_ + NUM_VECTOR_PER_CUBE - ONE) / NUM_VECTOR_PER_CUBE;
    uint32_t groupNumPerTailCore = kvHeadSplitSize_ / NUM_VECTOR_PER_CUBE;
    rowLenPerHeadCore_ = groupNumPerHeadCore * groupSize_;
    rowLenPerTailCore_ = groupNumPerTailCore * groupSize_;
    baseRowLenHeadCore_ = std::min(std::min(ubAvail, rowLenPerHeadCore_), COMPARE_INT);
    baseRowLenTailCore_ = std::min(std::min(ubAvail, rowLenPerTailCore_), COMPARE_INT);
    
    std::vector<int64_t> shapeVec = {std::max(baseRowLenHeadCore_, baseRowLenTailCore_), alignedColLen};
    srcShape = ge::Shape(shapeVec);
    const uint32_t localWorkSpaceSize = AscendC::GetSoftMaxMinTmpSize(srcShape, SOFTMAX_INPUT_DATA_BYTE, false);
    AscendC::SoftMaxTilingFunc(srcShape, SOFTMAX_INPUT_DATA_BYTE, localWorkSpaceSize, tilingData_->softmaxTilingData);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NCAITiling::TopKTiling()
{
    //调用topk接口
    uint32_t maxsize = 0;
    uint32_t minsize = 0;
    uint32_t dtypesize = 4;  // float类型
    uint32_t selectKvSeqlen = (sMax_ - ONE) * compStrideD_ + compSizeL_;
    uint32_t selectBlockNum = (selectKvSeqlen + selectSize_ - ONE) / selectSize_;
    uint32_t alignedTopkIn = (selectBlockNum + ALIGNED_32 - ONE) / ALIGNED_32 * ALIGNED_32;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(this->ncaiContext_->platformInfo);
    AscendC::TopKTilingFunc(ascendcPlatform, alignedTopkIn, 1, selectNum_, dtypesize, true , AscendC::TopKMode::TOPK_NORMAL, true, tilingData_->topkTilingData);
    AscendC::GetTopKMaxMinTmpSize(ascendcPlatform, alignedTopkIn, 1, false, true , AscendC::TopKMode::TOPK_NORMAL, true, dtypesize, maxsize, minsize);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NCAITiling::CalcTilingKey()
{
    auto qDtype = ncaiContext_->query.desc->GetDataType();
    auto kDtype = ncaiContext_->key.desc->GetDataType();

    uint32_t qDtypeKey = 0;
    uint32_t kvDtypeKey = 0;
    switch (qDtype) {
        case ge::DataType::DT_FLOAT16:
            qDtypeKey = 0U;
            break;
        case ge::DataType::DT_BF16:
            qDtypeKey = 1U;
            break;
        default:
            OPS_LOG_E(ncaiContext_->opName, "does not support qDtype");
            return ge::GRAPH_FAILED;
    }
    switch (kDtype) {
        case ge::DataType::DT_FLOAT16:
            kvDtypeKey = 0U;
            break;
        case ge::DataType::DT_BF16:
            kvDtypeKey = 1U;
            break;
        default:
            OPS_LOG_E(ncaiContext_->opName, "does not support kvDtype");
            return ge::GRAPH_FAILED;
    }
    // 目前4bit，从高到低kvDtypeKey(2bit)，qDtypeKey(2bit)
    uint32_t tilingKey = (kvDtypeKey << 2) + qDtypeKey;
    ncaiContext_->tilingKey = tilingKey;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NCAITiling::ConvertContext(gert::TilingContext &context, NsaCompressAttentionInferContext &ncaiContext)
{
    if (context.GetNodeName() == nullptr) {
        OPS_LOG_E("NsaCompressAttentionInfer", "opName got from TilingContext is nullptr");
        return ge::GRAPH_FAILED;
    }
    ncaiContext.opName = context.GetNodeName();
    ncaiContext.platformInfo = context.GetPlatformInfo();
    ncaiContext.query.desc = context.GetInputDesc(QUERY_INPUT_INDEX);
    ncaiContext.query.shape = context.GetInputShape(QUERY_INPUT_INDEX);
    ncaiContext.key.desc = context.GetInputDesc(KEY_INPUT_INDEX);
    ncaiContext.key.shape = context.GetInputShape(KEY_INPUT_INDEX);
    ncaiContext.value.desc = context.GetInputDesc(VALUE_INPUT_INDEX);
    ncaiContext.value.shape = context.GetInputShape(VALUE_INPUT_INDEX);

    ncaiContext.attenMask.desc = context.GetOptionalInputDesc(ATTEN_MASK_INPUT_INDEX);
    ncaiContext.attenMask.tensor = context.GetOptionalInputTensor(ATTEN_MASK_INPUT_INDEX);
    ncaiContext.blockTable.desc = context.GetOptionalInputDesc(BLOCK_TABLE_INPUT_INDEX);
    ncaiContext.blockTable.tensor = context.GetOptionalInputTensor(BLOCK_TABLE_INPUT_INDEX);
    ncaiContext.actualQSeqLengths.desc = context.GetOptionalInputDesc(ACT_Q_SEQ_LEN_INPUT_INDEX);
    ncaiContext.actualQSeqLengths.tensor = context.GetOptionalInputTensor(ACT_Q_SEQ_LEN_INPUT_INDEX);
    ncaiContext.actualCmpKvSeqLengths.desc = context.GetOptionalInputDesc(ACT_CMP_KV_SEQ_LEN_INPUT_INDEX);
    ncaiContext.actualCmpKvSeqLengths.tensor = context.GetOptionalInputTensor(ACT_CMP_KV_SEQ_LEN_INPUT_INDEX);
    ncaiContext.actualSelKvSeqLengths.desc = context.GetOptionalInputDesc(ACT_SEL_KV_SEQ_LEN_INPUT_INDEX);
    ncaiContext.actualSelKvSeqLengths.tensor = context.GetOptionalInputTensor(ACT_SEL_KV_SEQ_LEN_INPUT_INDEX);
    ncaiContext.topkMask.desc = context.GetOptionalInputDesc(TOPK_MASK_INPUT_INDEX);
    ncaiContext.topkMask.tensor = context.GetOptionalInputTensor(TOPK_MASK_INPUT_INDEX);

    ncaiContext.attenOut.desc = context.GetOutputDesc(ATTEN_OUTPUT_INDEX);
    ncaiContext.attenOut.shape = context.GetOutputShape(ATTEN_OUTPUT_INDEX);
    ncaiContext.selectOut.desc = context.GetOutputDesc(SELECT_OUTPUT_INDEX);
    ncaiContext.selectOut.shape = context.GetOutputShape(SELECT_OUTPUT_INDEX);

    auto attrs = context.GetAttrs();
    OPS_ERR_IF(attrs == nullptr, OPS_LOG_E(context.GetNodeName(), "attrs got from GE is nullptr"),
               return ge::GRAPH_FAILED);
    ncaiContext.numHeads = attrs->GetAttrPointer<uint32_t>(NUM_HEADS_ATTR_INDEX);
    ncaiContext.kvHeadNums = attrs->GetAttrPointer<uint32_t>(KV_NUM_HEADS_ATTR_INDEX);
    ncaiContext.selectSize = attrs->GetAttrPointer<uint32_t>(SELECT_SIZE_ATTR_INDEX);
    ncaiContext.selectNum = attrs->GetAttrPointer<uint32_t>(SELECT_NUM_ATTR_INDEX);
    ncaiContext.compSizeL = attrs->GetAttrPointer<uint32_t>(COMP_SIZE_ATTR_INDEX);
    ncaiContext.compStrideD = attrs->GetAttrPointer<uint32_t>(COMP_STRIDE_ATTR_INDEX);
    ncaiContext.scaleValue = attrs->GetAttrPointer<float>(SCALE_VALUE_ATTR_INDEX);
    ncaiContext.layOut = attrs->GetAttrPointer<char>(LAYOUT_ATTR_INDEX);
    ncaiContext.blockSize = attrs->GetAttrPointer<uint32_t>(BLOCK_SIZE_ATTR_INDEX);
    ncaiContext.sparseMode = attrs->GetAttrPointer<uint32_t>(SPARSE_MODE_ATTR_INDEX);

    OPS_ERR_IF(context.GetWorkspaceSizes(1) == nullptr,
               OPS_REPORT_VECTOR_INNER_ERR(context.GetNodeName(), "workSpaceSize got from GE is nullptr"),
               return ge::GRAPH_FAILED);
    ncaiContext.workSpaces = context.GetWorkspaceSizes(1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NCAITiling::GetNCAITiling(NsaCompressAttentionInferContext &ncaiContext,
                               NsaCompressAttentionInferTilingData &tilingData, bool isWorkspace)
{
    this->ncaiContext_ = &ncaiContext;
    this->tilingData_ = &tilingData;
    this->isWorkspace_ = isWorkspace;

    if (GetNpuInfo() != ge::GRAPH_SUCCESS ||
        ProcessInput() != ge::GRAPH_SUCCESS ||
        Split() != ge::GRAPH_SUCCESS ||
        ParamsPostCheck() != ge::GRAPH_SUCCESS ||
        SoftmaxTiling() != ge::GRAPH_SUCCESS ||
        TopKTiling() != ge::GRAPH_SUCCESS ||
        CalcWorkSpace() != ge::GRAPH_SUCCESS ||
        FillTilingData() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return CalcTilingKey();
}

ge::graphStatus NCAITiling::GetMaxMinSeqlen()
{
    if (batchSize_ == 0U) {
        OPS_LOG_E(ncaiContext_->opName, "must acquire actual batchSize before getting maxSeqlen");
        return ge::GRAPH_FAILED;
    }
    const int64_t *actualLenData = ncaiContext_->actualCmpKvSeqLengths.tensor->GetData<int64_t>();
    sMin_ = static_cast<uint32_t>(actualLenData[0]);
    for (uint32_t i = 0; i < batchSize_; i++) {
        int64_t actLen = actualLenData[i];
        sMax_ = sMax_ < static_cast<uint32_t>(actLen) ? static_cast<uint32_t>(actLen) : sMax_;
        sMin_ = sMin_ > static_cast<uint32_t>(actLen) ? static_cast<uint32_t>(actLen) : sMin_;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NCAITiling::NSICASetTilingData(gert::TilingContext &context,
                                               NsaCompressAttentionInferTilingData &tilingData)
{
    OPS_ERR_IF(context.GetRawTilingData() == nullptr,
               OPS_REPORT_VECTOR_INNER_ERR(context.GetNodeName(), "RawTilingData got from GE context is nullptr."),
               return ge::GRAPH_FAILED);
    tilingData.SaveToBuffer(context.GetRawTilingData()->GetData(), context.GetRawTilingData()->GetCapacity());
    context.GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ASCENDC_EXTERN_C ge::graphStatus TilingNsaCompressAttentionInfer(gert::TilingContext *context)
{
    OPS_ERR_IF(context == nullptr, OPS_REPORT_VECTOR_INNER_ERR("NsaCompressAttentionInfer",
               "Context is nullptr."), return ge::GRAPH_FAILED);
    NsaCompressAttentionInferTilingData tilingData;
    NsaCompressAttentionInferContext ncaiContext{.opName = nullptr,
                                                 .platformInfo = nullptr,
                                                 .query = {nullptr, nullptr},
                                                 .key = {nullptr, nullptr},
                                                 .value = {nullptr, nullptr},
                                                 .attenMask = {nullptr, nullptr},
                                                 .blockTable = {nullptr, nullptr},
                                                 .actualQSeqLengths = {nullptr, nullptr},
                                                 .actualCmpKvSeqLengths = {nullptr, nullptr},
                                                 .actualSelKvSeqLengths = {nullptr, nullptr},
                                                 .topkMask = {nullptr, nullptr},
                                                 .attenOut = {nullptr, nullptr},
                                                 .selectOut = {nullptr, nullptr},
                                                 .numHeads = nullptr,
                                                 .kvHeadNums = nullptr,
                                                 .selectSize = nullptr,
                                                 .selectNum = nullptr,
                                                 .compSizeL = nullptr,
                                                 .compStrideD = nullptr,
                                                 .scaleValue = nullptr,
                                                 .layOut = nullptr,
                                                 .blockSize = nullptr,
                                                 .sparseMode = nullptr,
                                                 .workSpaces = nullptr,
                                                 .tilingKey = 0,
                                                 .blockDim = 1};
    if (NCAITiling::ConvertContext(*context, ncaiContext) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(context->GetNodeName(), "Error occurred while converting tilingContext to ncai context");
        return ge::GRAPH_FAILED;
    }
    NCAITiling ncaiTiling;
    if (ncaiTiling.GetNCAITiling(ncaiContext, tilingData) == ge::SUCCESS) {
        context->SetTilingKey(ncaiContext.tilingKey);
        context->SetBlockDim(ncaiContext.blockDim);
        ncaiTiling.NSICASetTilingData(*context, tilingData);
        return ge::GRAPH_SUCCESS;
    } else {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ASCENDC_EXTERN_C ge::graphStatus TilingPrepareForNsaCompressAttentionInfer(gert::TilingParseContext* context) {
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(NsaCompressAttentionInfer)
    .Tiling(TilingNsaCompressAttentionInfer)
    .TilingInputsDataDependency({6}, {gert::TilingPlacement::TILING_ON_HOST, gert::TilingPlacement::TILING_ON_AICPU})
    .TilingParse<NsaCompressAttentionInferCompileInfo>(TilingPrepareForNsaCompressAttentionInfer); // 向框架注册入口函数;
} // namespace optiling
