/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file incre_flash_attention_tiling_check.cc
 * \brief
 */

#include "incre_flash_attention_tiling.h"
#include "incre_flash_attention_tiling_base.h"
#include <numeric>
#include <algorithm>
#include <graph/utils/type_utils.h>
#include "error/ops_error.h"
#include "register/op_def_registry.h"


using namespace ge;
using namespace AscendC;
namespace optiling {

ge::graphStatus IFATiling::CheckPABlockSize()
{
    OPS_ERR_IF(
        blockSize_ == 0,
        OPS_LOG_E(context_->opName, "When Page Attention is enabled, input attribute blocksize can not be 0."),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        blockSize_ > MAX_BLOCK_SIZE,
        OPS_LOG_E(context_->opName,
            "When Page Attention is enabled, input attribute blocksize %u can not be larger than %u.",
            blockSize_, MAX_BLOCK_SIZE),
            return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        ((inputKvType_ == ge::DT_INT8) && (blockSize_ % 32 != 0)),
        OPS_LOG_E(context_->opName, "When Page Attention is enabled, if kv cache dtype is int8, input attr "
            "blocksize[%u] should be 32 aligned.", blockSize_),
            return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        ((inputKvType_ == ge::DT_FLOAT16) || (inputKvType_ == ge::DT_BF16)) && (blockSize_ % 16 != 0),
        OPS_LOG_E(context_->opName,
            "When Page Attention is enabled, "
            "if kv cache dtype is float16/bfloat16, input attr blocksize should be 16 aligned"),
            return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckBaseInputsNull() {
    // Check base input tensors
    OPS_ERR_IF(context_->query.shape == nullptr, OPS_LOG_E(context_->opName, "Shape of tensor query is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->query.shape->GetStorageShape().GetShapeSize() == 0,
               OPS_LOG_E(context_->opName, "Tensor q is empty cause shapesize is 0."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->query.desc == nullptr, OPS_LOG_E(context_->opName, "Desc of tensor query is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->key.shape == nullptr, OPS_LOG_E(context_->opName, "Shape of tensor k is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->key.desc == nullptr, OPS_LOG_E(context_->opName, "Desc of tensor k is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->value.shape == nullptr, OPS_LOG_E(context_->opName, "Shape of tensor value is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->value.desc == nullptr, OPS_LOG_E(context_->opName, "Desc of tensor value is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->attenOut.desc == nullptr, OPS_LOG_E(context_->opName, "Desc of tensor output is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->attenOut.shape == nullptr, OPS_LOG_E(context_->opName, "Shape of tensor output is nullptr"),
               return ge::GRAPH_FAILED);

    // Check base input attrs
    OPS_ERR_IF(context_->numHeads == nullptr, OPS_LOG_E(context_->opName, "attr numHeads is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->scaleValue == nullptr, OPS_LOG_E(context_->opName, "attr scaleValue is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->kvHeadNums == nullptr, OPS_LOG_E(context_->opName, "attr kvHeadNums is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->layOut == nullptr, OPS_LOG_E(context_->opName, "attr layOut is nullptr"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->blockSize == nullptr, OPS_LOG_E(context_->opName, "attr blockSize is nullptr"),
               return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool IFATiling::IsSupportFormat(const ge::Format format)
{
    if (format == ge::FORMAT_ND) {
        return true;
    }
    if (format == ge::FORMAT_NCHW) {
        return true;
    }
    if (format == ge::FORMAT_NHWC) {
        return true;
    }
    if (format == ge::FORMAT_NCDHW) {
        return true;
    }
    return false;
}

ge::graphStatus IFATiling::CheckInputParameterFormat()
{
    auto qFormat = context_->query.desc->GetOriginFormat();
    auto kFormat = context_->key.desc->GetOriginFormat();
    auto vFormat = context_->value.desc->GetOriginFormat();

    OPS_ERR_IF(
        (!IsSupportFormat(qFormat)), OPS_LOG_E(context_->opName, "Query format %d should be ND/NCHW/NHWC/NCDHW", qFormat), return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        (!IsSupportFormat(kFormat)), OPS_LOG_E(context_->opName, "Key format %d should be ND/NCHW/NHWC/NCDHW", kFormat), return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        (!IsSupportFormat(vFormat)), OPS_LOG_E(context_->opName, "Value format %d should be ND/NCHW/NHWC/NCDHW", vFormat), return ge::GRAPH_FAILED);
    if(context_->attenMask.desc != nullptr){
        auto mFormat = context_->attenMask.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(mFormat)),
                OPS_LOG_E(context_->opName, "atten_mask format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    if(context_->kvPaddingSize.desc != nullptr){
        auto kvPaddingFormat = context_->kvPaddingSize.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(kvPaddingFormat)),
                OPS_LOG_E(context_->opName, "padding_size format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    if(context_->keySharedPrefix.desc != nullptr){
        auto kPrefixFormat = context_->keySharedPrefix.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(kPrefixFormat)),
                OPS_LOG_E(context_->opName, "k_prefix format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    if(context_->valueSharedPrefix.desc != nullptr){
        auto vPrefixFormat = context_->valueSharedPrefix.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(vPrefixFormat)),
                OPS_LOG_E(context_->opName, "v_prefix format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckInputAntiquantFormat()
{
    if(context_->antiquantScale.desc != nullptr){
        auto aScaleFormat = context_->antiquantScale.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(aScaleFormat)),
                OPS_LOG_E(context_->opName, "antiquantScale format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    if(context_->antiquantOffset.desc != nullptr){
        auto aOffsetFormat = context_->antiquantOffset.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(aOffsetFormat)),
                OPS_LOG_E(context_->opName, "antiquantOffset format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    if(context_->keyAntiquantScale.desc != nullptr){
        auto kScaleFormat = context_->keyAntiquantScale.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(kScaleFormat)),
                OPS_LOG_E(context_->opName, "keyAntiquantScale format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    if(context_->keyAntiquantOffset.desc != nullptr){
        auto kOffsetFormat = context_->keyAntiquantOffset.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(kOffsetFormat)),
                OPS_LOG_E(context_->opName, "keyAntiquantOffset format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    if(context_->valueAntiquantScale.desc != nullptr){
        auto vScaleFormat = context_->valueAntiquantScale.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(vScaleFormat)),
                OPS_LOG_E(context_->opName, "valueAntiquantScale format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    if(context_->valueAntiquantOffset.desc != nullptr){
        auto vOffsetFormat = context_->valueAntiquantOffset.desc->GetOriginFormat();
        OPS_ERR_IF((!IsSupportFormat(vOffsetFormat)),
                OPS_LOG_E(context_->opName, "valueAntiquantOffset format should be ND/NCHW/NHWC/NCDHW"),
                return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ProcessCheckATBInput()
{
    OPS_ERR_IF((numHeads_ <= 0),
        OPS_LOG_E(context_->opName, "headSize is invalid."),
        return ge::GRAPH_FAILED); //headsize和headnum

    OPS_ERR_IF((numKvHeads_ <= 0 || numKvHeads_ > numHeads_ || numHeads_ % numKvHeads_ != 0),
            OPS_LOG_E(context_->opName, "kvHead is invalid."),
            return ge::GRAPH_FAILED);

    static const size_t Q_CACHE_DIM_NUM = 4;
    static const size_t KV_CACHE_DIM_NUM = 4;
    static const size_t BLOCK_TABLE_DIM_NUM = 2;
    const gert::StorageShape *queryShape = context_->query.shape;
    const gert::StorageShape *keyShape = context_->kCache[0];
    const gert::StorageShape *valueShape = context_->vCache[0];

    OPS_ERR_IF((inputQType_ != ge::DT_FLOAT16),
        OPS_LOG_E(context_->opName, "query dtype %u invalid, should be float16", inputQType_),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF((inputKvType_ != ge::DT_FLOAT16),
        OPS_LOG_E(context_->opName, "key and vaule dtype %u invalid, should be float16", inputKvType_),
        return ge::GRAPH_FAILED);
    if (pageAttentionFlag_) {
        auto blockTablesShape = context_->blockTable.tensor->GetStorageShape();
        ge::DataType inputBlockTableType_ = context_->blockTable.desc->GetDataType();
        int64_t taskNumI64 = numHeads_ * batchSize_;
        uint32_t uint32_max = 4294967295;
        OPS_ERR_IF((inputBlockTableType_ != ge::DT_INT32),
                OPS_LOG_E(context_->opName, "block_table dtype dtype %u invalid, should be int32", inputKvType_),
                return ge::GRAPH_FAILED);
        OPS_ERR_IF((blockTablesShape.GetDimNum() != BLOCK_TABLE_DIM_NUM),
                OPS_LOG_E(context_->opName, "blockTables dim num %lu, invalid, should be %lu",
                blockTablesShape.GetDimNum(), BLOCK_TABLE_DIM_NUM),
                return ge::GRAPH_FAILED);
        OPS_ERR_IF((taskNumI64 > uint32_max || taskNumI64 < 0),
                OPS_LOG_E(context_->opName, "param is invalid"),
                return ge::GRAPH_FAILED);
        OPS_ERR_IF((blockSize_ <= 0 || blockSize_ % 16 != 0),
                OPS_LOG_E(context_->opName, "blockSize is invalid"),
                return ge::GRAPH_FAILED);
        OPS_ERR_IF((headDim_ * blockSize_ > 128 * 128),
                OPS_LOG_E(context_->opName, "headDim * blockSize should no greater than 128 * 128"),
                return ge::GRAPH_FAILED);
    }
    OPS_ERR_IF((context_->actualSeqLengths.tensor == nullptr),
            OPS_LOG_E(context_->opName, "only support the length of actualSeqLength is batch in gqa mode, not nullptr"),
            return ge::GRAPH_FAILED);

    OPS_ERR_IF((queryShape->GetStorageShape().GetDimNum() != Q_CACHE_DIM_NUM),
            OPS_LOG_E(context_->opName,
            "query dim num %lu, invalid, should be %lu", queryShape->GetStorageShape().GetDimNum(), Q_CACHE_DIM_NUM),
            return ge::GRAPH_FAILED);

    OPS_ERR_IF((keyShape->GetStorageShape().GetDimNum() != KV_CACHE_DIM_NUM),
            OPS_LOG_E(context_->opName,
            "key dim num %lu, invalid, should be %lu", keyShape->GetStorageShape().GetDimNum(), KV_CACHE_DIM_NUM),
            return ge::GRAPH_FAILED);

    OPS_ERR_IF((valueShape->GetStorageShape().GetDimNum() != KV_CACHE_DIM_NUM),
            OPS_LOG_E(context_->opName,
            "value dim num %lu, invalid, should be %lu", valueShape->GetStorageShape().GetDimNum(), KV_CACHE_DIM_NUM),
            return ge::GRAPH_FAILED);

    OPS_ERR_IF((keyShape->GetStorageShape().GetDim(3) != 16),
            OPS_LOG_E(context_->opName, "K_cache Shape should be in nz format"),
            return ge::GRAPH_FAILED);

    OPS_ERR_IF((valueShape->GetStorageShape().GetDim(3) != 16),
            OPS_LOG_E(context_->opName, "V_cache Shape should be in nz format"),
            return ge::GRAPH_FAILED);

    OPS_ERR_IF((headDim_ > 256 || headDim_ <= 0),
            OPS_LOG_E(context_->opName, "headdim is invalid"),
            return ge::GRAPH_FAILED);

    int32_t numTokens = queryShape->GetStorageShape().GetDim(2);

    OPS_ERR_IF((numTokens <= 0 || batchSize_ <= 0 || numHeads_ <= 0),
            OPS_LOG_E(context_->opName, "param must > 0"),
            return ge::GRAPH_FAILED);

    if (context_->pseShift.tensor != nullptr) {
        attenMaskFlag_ = true;
    }
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckInputFormatAndLimits()
{
    if (CheckInputParameterFormat() != ge::GRAPH_SUCCESS ||
        CheckInputAntiquantFormat() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    OPS_ERR_IF(
        (!ropeFlag_) && (nNumOfQInOneGroup_ > 64),
        OPS_LOG_E(context_->opName, "numHeads_ / numKvHeads_ = %u, cannot be greater than 64", nNumOfQInOneGroup_),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(
        ((!ropeFlag_) && inputQType_ == ge::DT_INT8 && inputKvType_ == ge::DT_INT8),
        OPS_LOG_E(context_->opName, "IFA not support qkv datatype all int8."), return ge::GRAPH_FAILED);

    OPS_ERR_IF(
        ((inputQType_ == ge::DT_FLOAT16) && (inputKvType_ != ge::DT_FLOAT16 && inputKvType_ != ge::DT_INT8 && inputKvType_ != ge::DT_INT4)), OPS_LOG_E(context_->opName, "when input Q type is fp16, KV type %d should be fp16 or int8 or int4", inputKvType_),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(
        ((inputQType_ == ge::DT_BF16) && (inputKvType_ != ge::DT_BF16 && inputKvType_ != ge::DT_INT8 && inputKvType_ != ge::DT_INT4)), OPS_LOG_E(context_->opName, "when input Q type is bf16, KV type %d should be bf16 or int8 or int4", inputKvType_),
        return ge::GRAPH_FAILED);

    if (pageAttentionFlag_) {
        OPS_ERR_IF(
            (inputKvType_ == ge::DT_FLOAT16 || inputKvType_ == ge::DT_BF16) && (blockSize_ % 16 != 0),
            OPS_LOG_E(context_->opName, "blockSize=%u, it need align to 16 when kv dtype is fp16/bf16.", blockSize_),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            (inputKvType_ == ge::DT_INT8) && (blockSize_ % 32 != 0),
            OPS_LOG_E(context_->opName, "blockSize=%u, it need align to 32 when kv dtype is int8.", blockSize_),
            return ge::GRAPH_FAILED);
    }

    if (socVersion_ == IfaSocVersion::SOC_ASCEND_310P) {
		if(atbRunFlag_ ){
            return ProcessCheckATBInput();
        }
        std::string layOutStr = context_->layOut;
        OPS_ERR_IF(
            (((layOutStr != "BNSD") || (headDim_ > 128U)) && (numHeads_ != numKvHeads_)) || (numHeads_ / numKvHeads_ > 8), // unsupport gqa
            OPS_LOG_E(context_->opName, "On 300I DUO, numHeads: %u of query must be equal to numHeads: %u of kv when layout != BNSD, otherwise, it requires that gqa <= 8 and headDim <=128.",
                numHeads_, numKvHeads_),
            return ge::GRAPH_FAILED);

        OPS_ERR_IF(
            (batchSize_ > 256),
            OPS_LOG_E(context_->opName, "batch size:%u cannot be greater than 256 when 310P.", batchSize_),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            (sMax_ > 65536),
            OPS_LOG_E(context_->opName, "sMax:%u cannot be greater than 65536 when 310P.", sMax_),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            (headDim_ % 16 != 0),
            OPS_LOG_E(context_->opName, "in 310P, headDim:%u need align to 16.", headDim_),
            return ge::GRAPH_FAILED);

        OPS_ERR_IF(
            (antiQuantFlag_ && (headDim_ % 32 != 0)),
            OPS_LOG_E(context_->opName, "in 310P, headDim:%u need align to 32 when kv dtype is int8.", headDim_),
            return ge::GRAPH_FAILED);
    } else {
        OPS_ERR_IF(
            (batchSize_ > 65536),
            OPS_LOG_E(context_->opName, "batch size:%u cannot be greater than 65536.", batchSize_),
            return ge::GRAPH_FAILED);
    }

    OPS_ERR_IF(
        (!ropeFlag_) && (headDim_ > 512),
        OPS_LOG_E(context_->opName, "headDim:%u cannot be greater than 512.", headDim_),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        (!ropeFlag_) && (numKvHeads_ > 256),
        OPS_LOG_E(context_->opName, "numHead of key and value:%u cannot be greater than 256.", numKvHeads_),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckKVHeadNum(const gert::StorageShape *inputShape)
{
    uint32_t tmpNumHeads = 0;
    std::string layOutStr = context_->layOut;
    if (layOutStr == "BSH") {
        auto H = inputShape->GetStorageShape().GetDim(2);
        tmpNumHeads = H / headDim_;
    } else if (layOutStr == "TND") {
        tmpNumHeads = inputShape->GetStorageShape().GetDim(1);
    } else if (layOutStr == "BNSD") {
        tmpNumHeads = inputShape->GetStorageShape().GetDim(1);
    } else if (layOutStr == "BSND") {
        tmpNumHeads = inputShape->GetStorageShape().GetDim(2);
    }
    OPS_ERR_IF(
        tmpNumHeads != numKvHeads_,
        OPS_LOG_E(context_->opName, "IFA check input param failed, tensor in list head num(%u) should be %u.",
            tmpNumHeads, numKvHeads_),
            return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckKVShape(const size_t &size, const gert::StorageShape *keyTensorInList, const gert::StorageShape *valueTensorInList)
{
    /* kv not continuous */
    std::string layOutStr = context_->layOut;
    if (layOutStr == "BSH") {
        OPS_ERR_IF(
            (keyTensorInList->GetStorageShape().GetDimNum() != DIM_BSH) ||
            (valueTensorInList->GetStorageShape().GetDimNum() != DIM_BSH),
            OPS_LOG_E(context_->opName,
                "IFA check input param failed, tensor in list dim num should be 3, k: %lu, v: %lu.",
                keyTensorInList->GetStorageShape().GetDimNum(),
                valueTensorInList->GetStorageShape().GetDimNum()),
                return ge::GRAPH_FAILED);
    }
    if ((layOutStr == "BNSD") || (layOutStr == "BSND")) {
        OPS_ERR_IF(
            (keyTensorInList->GetStorageShape().GetDimNum() != DIM_BNSD_OR_BNSD) ||
            (valueTensorInList->GetStorageShape().GetDimNum() != DIM_BNSD_OR_BNSD),
            OPS_LOG_E(context_->opName,
                "IFA check input param failed, tensor in list dim num should be 4, k: %lu, v: %lu.",
                keyTensorInList->GetStorageShape().GetDimNum(),
                valueTensorInList->GetStorageShape().GetDimNum()),
                return ge::GRAPH_FAILED);
    }
    if (layOutStr == "TND") {
        OPS_ERR_IF(
            (keyTensorInList->GetStorageShape().GetDimNum() != DIM_TND) ||
            (valueTensorInList->GetStorageShape().GetDimNum() != DIM_TND),
            OPS_LOG_E(context_->opName,
                "IFA check input param failed, tensor in list dim num should be 4, k: %lu, v: %lu.",
                keyTensorInList->GetStorageShape().GetDimNum(),
                valueTensorInList->GetStorageShape().GetDimNum()),
                return ge::GRAPH_FAILED);
    }
    OPS_ERR_IF(
        keyTensorInList->GetStorageShape().GetDim(0) != 1,
        OPS_LOG_E(
            context_->opName,
            "IFA check input param failed, b of tensor in tensor list should be 1, now b is: %ld, list index: %lu",
            keyTensorInList->GetStorageShape().GetDim(0), size),
        return ge::GRAPH_FAILED);
    if (CheckKVHeadNum(keyTensorInList) != ge::GRAPH_SUCCESS ||
        CheckKVHeadNum(valueTensorInList) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckQKOutShape()
{
    if (pageAttentionFlag_) { // page_attention don't check this place
        return ge::GRAPH_SUCCESS;
    }
    // queryShape (b, 1, h)
    const gert::StorageShape *queryShape = context_->query.shape;
    const gert::StorageShape *keyShape = context_->kCache[0];
    const std::string inputLayoutStr = context_->layOut;

    auto dimOfQ = queryShape->GetStorageShape().GetDimNum();
    auto dimOfK = keyShape->GetStorageShape().GetDimNum();
    auto dimOfOut = context_->attenOut.shape->GetStorageShape().GetDimNum();
    if (inputLayoutStr == "BSH" || inputLayoutStr == "BSH_NBSD") {
        OPS_ERR_IF(
            (dimOfQ != DIM_BSH) || (dimOfK != DIM_BSH) || (dimOfOut != DIM_BSH),
            OPS_LOG_E("[IFA]",
                      "When input layout is BSH, the dimension should be 3, dimOfQ: %lu, dimOfK: %lu, dimOfOut: %lu",
                      dimOfQ, dimOfK, dimOfOut),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(queryShape->GetStorageShape().GetDim(1) != 1 && !ropeFlag_ && !gqaMtpFlag_,
                   OPS_LOG_E("[IFA]", "When input layout is BSH, the 2nd dimOfQ should be 1,the 2nd dimOfQ: %ld",
                             queryShape->GetStorageShape().GetDim(1)),
                   return ge::GRAPH_FAILED);
        OPS_ERR_IF(queryShape->GetStorageShape().GetDim(2) / numHeads_ !=
                       keyShape->GetStorageShape().GetDim(2) / numKvHeads_,
                   OPS_LOG_E("[IFA]","When input layout is BSH,"
                             "the 3rd dimOfQ/numHeads(%ld) should be equal to the 3rd dimOfK/numKvHeads(%ld)",
                             queryShape->GetStorageShape().GetDim(2) / numHeads_,
                             keyShape->GetStorageShape().GetDim(2) / numKvHeads_),
                   return ge::GRAPH_FAILED);
    } else if (inputLayoutStr == "TND" || inputLayoutStr == "TND_NTD") {
        OPS_ERR_IF(
            (dimOfQ != DIM_TND) || (dimOfK != DIM_TND) || (dimOfOut != DIM_TND),
            OPS_LOG_E("[IFA]",
                        "When input layout is BSH, the dimension should be 2, dimOfQ: %lu, dimOfK: %lu, dimOfOut: %lu",
                        dimOfQ, dimOfK, dimOfOut),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(queryShape->GetStorageShape().GetDim(1) / numHeads_ !=
                        keyShape->GetStorageShape().GetDim(1) / numKvHeads_,
                    OPS_LOG_E("[IFA]","When input layout is TND,"
                                "the 2nd dimOfQ/numHeads(%ld) should be equal to the 2nd dimOfK/numKvHeads(%ld)",
                                queryShape->GetStorageShape().GetDim(1) / numHeads_,
                                keyShape->GetStorageShape().GetDim(1) / numKvHeads_),
                    return ge::GRAPH_FAILED);
    } else {
        OPS_ERR_IF(
            (dimOfQ != DIM_BNSD_OR_BNSD) || (dimOfK != DIM_BNSD_OR_BNSD) || (dimOfOut != DIM_BNSD_OR_BNSD),
            OPS_LOG_E("[IFA]",
                      "When input layout is BNSD/BSND, the dim should be 4, 4th dimOfQ: %lu, 4th dimOfK: %lu, fourth dimOfOut: %lu",
                      dimOfQ, dimOfK, dimOfOut),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            queryShape->GetStorageShape().GetDim(3) != keyShape->GetStorageShape().GetDim(3),
            OPS_LOG_E(
                "[IFA]",
                "When input layout is BNSD/BSND, the 4th dimOfQ not be equal the 4th dimOfK, dimOfQ: %ld, dimOfK: %ld",
                queryShape->GetStorageShape().GetDim(3), keyShape->GetStorageShape().GetDim(3)),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckKeyShapeTensor(const gert::Shape &aShape)
{
    auto firstKeyShape = context_->kCache[0];
    std::string layOutStr = context_->layOut;
    for (size_t idx = 0; idx < aShape.GetDimNum(); idx++) {
        if (((layOutStr == "BNSD") && (idx == 2)) || // BNSD s index is 2
            ((layOutStr == "BSND") && (idx == 1)) || // BSND s index is 1
            ((layOutStr == "BSH") && (idx == 1))) {  // BSH s index is 1
            continue;                                // s can be different
        }
        OPS_ERR_IF(
            firstKeyShape->GetStorageShape().GetDim(idx) != aShape.GetDim(idx),
            OPS_LOG_E(context_->opName,
                "IFA check input param failed, tensor in keyShape except S must be same, index:[%lu] is not same, k0: %ld, k: %ld",
                idx, firstKeyShape->GetStorageShape().GetDim(idx), aShape.GetDim(idx)),
                return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

bool IFATiling::CheckIfRollBack()
{
    if (sMax_ == 0) {
        return false; // 空tensor由新模板处理
    }

    if (socVersion_ != IfaSocVersion::SOC_ASCEND_310P) {
        // 1 page attention
        if (context_->blockTable.tensor != nullptr) {
            return false;
        }
    }

    // 2 qkv_quant
    if (inputQType_ == ge::DT_INT8) {
        return true;
    }

    // 4 D>=1024
    if (headDim_ >= 1024) {
        return true;
    }

    if (CanChangeToNew()) {
        return false;
    }

    return true;
}

bool IFATiling::ShapeEqual(const gert::Shape &aShape, const gert::Shape &bShape)
{
    if (aShape.GetDimNum() != bShape.GetDimNum()) {
        return false;
    }

    for (size_t idx = 0; idx < aShape.GetDimNum(); idx++) {
        if (aShape.GetDim(idx) != bShape.GetDim(idx)) {
            return false;
        }
    }

    return true;
}

bool IFATiling::CanChangeToNew()
{
    if (inOutMode_ == TilingInOutMode::BF16_BF16) {
        return true;
    }
    if (inOutMode_ == TilingInOutMode::BF16_INT8) {
        return true;
    }

    if (inOutMode_ == TilingInOutMode::FP16_FP16 || inOutMode_ == TilingInOutMode::FP16_INT8) {
        return true;
    }

    if (inOutMode_ == TilingInOutMode::INT8_BF16 || inOutMode_ == TilingInOutMode::INT8_FP16) {
        return true;
    }
    return false;
}

ge::graphStatus IFATiling::CheckQuant2Shape(const gert::Shape &inputParaShape)
{
    auto headsize = headDim_; // D
    auto headnum = numHeads_; // Q's N
    gert::Shape expectParamShapeBNSD = gert::Shape({1, headnum, 1, headsize});
    gert::Shape expectParamShapeBNSD_2 = gert::Shape({headnum, 1, headsize});
    gert::Shape expectParamShapeBNSD_3 = gert::Shape({headnum, headsize});
    gert::Shape expectParamShapeBSND = gert::Shape({1, 1, headnum, headsize});
    gert::Shape expectParamShapeBSND_2 = gert::Shape({1, headnum, headsize});
    gert::Shape expectParamShapeBSND_3 = gert::Shape({headnum, headsize});
    gert::Shape expectParamShapeBH = gert::Shape({1, headnum * headsize});
    gert::Shape expectParamShapeBH_2 = gert::Shape({1, 1, headnum * headsize});
    gert::Shape expectParamShapeBH_3 = gert::Shape({headnum * headsize});

    bool validShape = (inputParaShape == expectParamShapeBNSD) ||
                      (inputParaShape == expectParamShapeBSND) ||
                      (inputParaShape == expectParamShapeBH) ||
                      (inputParaShape == expectParamShapeBNSD_2) ||
                      (inputParaShape == expectParamShapeBSND_2) ||
                      (inputParaShape == expectParamShapeBH_2) ||
                      (inputParaShape == expectParamShapeBNSD_3) ||
                      (inputParaShape == expectParamShapeBSND_3) ||
                      (inputParaShape == expectParamShapeBH_3);

    if (!validShape && inputParaShape.GetDimNum() == DIM_BNSD) {
        OPS_LOG_E(context_->opName,
                  "The shape of postquant parameter[%ld, %ld, %ld, %ld] is not expected shape."
                  "Expect [1, %u, 1, %u] or [1, 1, %u, %u]",
                  inputParaShape.GetDim(BNSD_B_IDX), inputParaShape.GetDim(BNSD_N_IDX),
                  inputParaShape.GetDim(BNSD_S_IDX), inputParaShape.GetDim(BNSD_D_IDX), headnum, headsize, headnum,
                  headsize);
        return ge::GRAPH_FAILED;
    }

    if (!validShape && inputParaShape.GetDimNum() == 3) { // dim is 3
        OPS_LOG_E(context_->opName,
                  "The shape of postquant parameter[%ld, %ld, %ld] is not expected shape."
                  "Expect [%u, 1, %u], [1, %u, %u] or [1, 1, %u].",
                  inputParaShape.GetDim(BNSD_B_IDX), inputParaShape.GetDim(BNSD_N_IDX),
                  inputParaShape.GetDim(BNSD_S_IDX), headnum, headsize, headnum, headsize, headnum * headsize);
        return ge::GRAPH_FAILED;
    }

    if (!validShape && inputParaShape.GetDimNum() == DIM_BH) {
        OPS_LOG_E(context_->opName, "The shape of postquant parameter[%ld, %ld] is not expected[1, %u] or [%u, %u].",
                  inputParaShape.GetDim(BH_B_IDX), inputParaShape.GetDim(BH_H_IDX), headnum * headsize, headnum,
                  headsize);
        return ge::GRAPH_FAILED;
    }

    if (!validShape && inputParaShape.GetDimNum() == 1) {
        OPS_LOG_E(context_->opName, "The shape of postquant parameter[%ld] is not expected[%u].",
                  inputParaShape.GetDim(BH_B_IDX), headnum * headsize);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckKVAntiQuantPerHead(const gert::Shape &inputParaShape)
{
    if (antiquantMode_ == PER_TOKEN_MODE) { // per-token head
        OPS_ERR_IF((inputParaShape.GetDimNum() != 3), // 3: Dim of BGS is 3
                   OPS_LOG_E(context_->opName, "The dim of antiquant should be 3 instead of the current %lu",
                             inputParaShape.GetDimNum()),
                             return ge::GRAPH_FAILED);
        OPS_ERR_IF((inputParaShape.GetDim(0) != batchSize_),
                   OPS_LOG_E(context_->opName, "The 1st dim of antiquant should be %u instead of the current %ld",
                             batchSize_, inputParaShape.GetDim(0)),
                             return ge::GRAPH_FAILED);
        OPS_ERR_IF((inputParaShape.GetDim(1) != numKvHeads_),
                   OPS_LOG_E(context_->opName, "The 2nd dim of antiquant should be %u instead of the current %ld",
                             numKvHeads_, inputParaShape.GetDim(1)),
                             return ge::GRAPH_FAILED);
        OPS_ERR_IF((inputParaShape.GetDim(2) < seqSize_),
                   OPS_LOG_E(context_->opName, "The 3rd dim of antiquant should bigger than or equal to %u instead of the current %ld",
                             seqSize_, inputParaShape.GetDim(2)), // 2 : BGS S index is 2
                   return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    } else { // per-tensor head
        gert::Shape expectParamShape = gert::Shape({numKvHeads_});
        OPS_ERR_IF((inputParaShape != expectParamShape),
                   OPS_LOG_E(context_->opName,
                             "The shape of antiquant parameter[%ld] is not expected. Expect[%u] When per_tensor_head mode.",
                             inputParaShape.GetDim(0), numKvHeads_),
               return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }
}

ge::graphStatus IFATiling::CheckKVAntiQuantPerChannel(const gert::Shape& inputParaShape)
{
    std::string layOutStr = context_->layOut;
    if (gqaKvNZFlag_ && kvAntiParamSplitFlag_) {
        return CheckGqaAntiQuantPerChannel(inputParaShape);
    } else {
        bool validOffsetShape = false;
        gert::Shape expectParamShapeBNSD = gert::Shape({antiquantNum_, numKvHeads_, 1, headDim_});
        gert::Shape expectParamShapeBSNDType1 = gert::Shape({antiquantNum_, 1, numKvHeads_, headDim_});
        gert::Shape expectParamShapeBSNDType2 = gert::Shape({antiquantNum_, numKvHeads_, headDim_});
        gert::Shape expectParamShapeBH = gert::Shape({antiquantNum_, numKvHeads_ * headDim_});
        validOffsetShape = (inputParaShape == expectParamShapeBNSD) ||
                           (inputParaShape == expectParamShapeBSNDType1) ||
                           (inputParaShape == expectParamShapeBSNDType2) ||
                           (inputParaShape == expectParamShapeBH);
        OPS_ERR_IF(
            (!validOffsetShape && inputParaShape.GetDimNum() == DIM_PER_CHANNEL_BNSD),
            OPS_LOG_E(context_->opName, "The shape of antiquant parameter[%ld, %ld, %ld, %ld] is not expected. "
                "Expect [%u, %u, 1, %u] or [%u, %u, %u] or [%u, %u] when per_channel mode.", inputParaShape.GetDim(BNSD_B_IDX),
                inputParaShape.GetDim(BNSD_N_IDX), inputParaShape.GetDim(BNSD_S_IDX), inputParaShape.GetDim(BNSD_D_IDX),
                antiquantNum_, numKvHeads_, headDim_, antiquantNum_, numKvHeads_, headDim_, antiquantNum_, numKvHeads_ * headDim_),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            (!validOffsetShape && inputParaShape.GetDimNum() == DIM_PER_CHANNEL_BSND),
            OPS_LOG_E(context_->opName, "The shape of antiquant parameter[%ld, %ld, %ld] is not expected. "
                "Expect [%u, %u, 1, %u] or [%u, %u, %u] or [%u, %u] when per_channel mode.", inputParaShape.GetDim(BND_B_IDX),
                inputParaShape.GetDim(BND_N_IDX), inputParaShape.GetDim(BND_D_IDX), antiquantNum_, numKvHeads_, headDim_,
                antiquantNum_, numKvHeads_, headDim_, antiquantNum_, numKvHeads_ * headDim_),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            (!validOffsetShape && inputParaShape.GetDimNum() == DIM_BH),
            OPS_LOG_E(context_->opName, "The shape of antiquant parameter[%ld, %ld] is not expected. "
                "Expect [%u, %u, 1, %u] or [%u, %u, %u] or [%u, %u] when per_channel mode.", inputParaShape.GetDim(BH_B_IDX),
                inputParaShape.GetDim(BH_H_IDX), antiquantNum_, numKvHeads_, headDim_, antiquantNum_, numKvHeads_, headDim_,
                antiquantNum_, numKvHeads_ * headDim_),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckGqaAntiQuantPerChannel(const gert::Shape& inputParaShape)
{
    bool validOffsetShape = false;
    gert::Shape expectParamShapeBNSD = gert::Shape({numKvHeads_, 1, headDim_});
    gert::Shape expectParamShapeBSND = gert::Shape({numKvHeads_, headDim_});
    gert::Shape expectParamShapeBH = gert::Shape({numKvHeads_ * headDim_});
    validOffsetShape = (inputParaShape == expectParamShapeBNSD) ||
                        (inputParaShape == expectParamShapeBSND) ||
                        (inputParaShape == expectParamShapeBH);
    OPS_ERR_IF(
        (!validOffsetShape && inputParaShape.GetDimNum() == DIM_PER_CHANNEL_BNSD),
        OPS_LOG_E(context_->opName, "The shape of antiquant parameter[%ld, %ld, %ld, %ld] is not expected. "
            "Expect [%u, %u, %u] when per_channel mode in GQA KV NZ.", inputParaShape.GetDim(BNSD_B_IDX),
            inputParaShape.GetDim(BNSD_N_IDX), inputParaShape.GetDim(BNSD_S_IDX), inputParaShape.GetDim(BNSD_D_IDX),
            numKvHeads_, 1U, headDim_),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        (!validOffsetShape && inputParaShape.GetDimNum() == DIM_PER_CHANNEL_BSND),
        OPS_LOG_E(context_->opName, "The shape of antiquant parameter[%ld, %ld, %ld] is not expected. "
            "Expect [%u, %u] when per_channel mode in GQA KV NZ.", inputParaShape.GetDim(BND_B_IDX),
            inputParaShape.GetDim(BND_N_IDX), inputParaShape.GetDim(BND_D_IDX), numKvHeads_, headDim_),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        (!validOffsetShape && inputParaShape.GetDimNum() == DIM_BH),
        OPS_LOG_E(context_->opName, "The shape of antiquant parameter[%ld, %ld] is not expected. "
            "Expect [%u] when per_channel mode in GQA KV NZ.", inputParaShape.GetDim(BH_B_IDX),
            inputParaShape.GetDim(BH_H_IDX), numKvHeads_ * headDim_),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckAntiQuantParam(const gert::Tensor *antiquantScaleTensor,
                                               const gert::Tensor *antiquantOffsetTensor,
                                               const gert::CompileTimeTensorDesc *antiquantScaleDesc,
                                               const gert::CompileTimeTensorDesc *antiquantOffsetDesc)
{
    OPS_ERR_IF(
        (antiquantMode_ != 0) && (antiquantMode_ != 1) && (antiquantMode_ != 2), // unseparated antiquant need this
        OPS_LOG_E(context_->opName, "antiquantMode value:%u is invalid, it should be 0 or 1 or 2", antiquantMode_),
        return ge::GRAPH_FAILED);
    if (antiquantScaleTensor == nullptr) {
        OPS_LOG_E(context_->opName, "KV antiquant is enabled, but the input antiquant scale is NULL");
        return ge::GRAPH_FAILED;
    }
    if (antiquantOffsetTensor != nullptr &&
        antiquantScaleTensor->GetStorageShape().GetDimNum() != antiquantOffsetTensor->GetStorageShape().GetDimNum()) {
        OPS_LOG_E(context_->opName,
                  "KV antiquant is enabled, but antiquant params have different layouts[scale: %lu, offset: %lu].",
                  antiquantScaleTensor->GetStorageShape().GetDimNum(),
                  antiquantOffsetTensor->GetStorageShape().GetDimNum());
        return ge::GRAPH_FAILED;
    }
    auto tmpAntiquantScale = antiquantScaleTensor->GetStorageShape();
    if (CheckKVAntiQuantParaShapeLegal(tmpAntiquantScale) == ge::GRAPH_FAILED) {
        OPS_LOG_E(context_->opName, "illegal shape of antiquant scale.");
        return ge::GRAPH_FAILED;
    }
    if (antiquantOffsetTensor != nullptr) {
        auto tmpAntiquantOffset = antiquantOffsetTensor->GetStorageShape();
        if (CheckKVAntiQuantParaShapeLegal(tmpAntiquantOffset) == ge::GRAPH_FAILED) {
            return ge::GRAPH_FAILED;
        }
    }

    ge::DataType antiquantScaleType = antiquantScaleDesc->GetDataType();
    if (antiquantMode_ == DEQUANT_PER_CHANNEL_MODE) { // per-tensor and per-channel
        if (antiquantScaleType != inputQType_) {
            OPS_LOG_E(context_->opName, "illegal datatype of antiquant scale, it should be same with input qtype");
            return ge::GRAPH_FAILED;
        }
    }
    if (antiquantMode_ == DEQUANT_PER_TOKEN_MODE) {
        if (antiquantScaleType != ge::DT_FLOAT) {
            OPS_LOG_E(context_->opName, "per-token mode is enabled, datatype of antiquant scale should be float32 ");
            return ge::GRAPH_FAILED;
        }
    }

    if (antiquantOffsetTensor != nullptr && antiquantOffsetDesc != nullptr) {
        ge::DataType antiquantOffsetType = antiquantOffsetDesc->GetDataType();
        if (antiquantScaleType != antiquantOffsetType) {
            OPS_LOG_E(context_->opName, "datatype of antiquant scale and antiquant offset should be the same");
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckSupportKVLeftPadding()
{
    if (inputKvType_ == ge::DT_INT4) {
        OPS_LOG_E(context_->opName, "When input Kv Dtypes is INT4 or INT32, KvLeftPadding is not supported currently.");
        return ge::GRAPH_FAILED;
    }
    OPS_ERR_IF(ropeFlag_,
        OPS_LOG_E(context_->opName, "kvPadding is not supported in MLA."),
        return ge::GRAPH_FAILED);
    if (!batchContinuousFlag_ || !actualSeqLenFlag_ || pageAttentionFlag_) {
        OPS_LOG_D(context_->opName, "KVLeftPadding illegal condition:  \
      pagedAttention scene: %d, not isBatchContinues: %d, actualSeqLen not exist: %d.",
                  pageAttentionFlag_, !batchContinuousFlag_, !actualSeqLenFlag_);
        return ge::GRAPH_SUCCESS;
    }
    kvPaddingSizeFlag_ = true;
    OPS_LOG_D(context_->opName, "KVLeftPadding starts to be used.");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::SharedPrefixCheckBasic()
{
    OPS_ERR_IF(context_->keySharedPrefix.tensor == nullptr,
               OPS_LOG_E(context_->opName, "tensor  of key_shared_prefix is null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->keySharedPrefix.desc == nullptr,
               OPS_LOG_E(context_->opName, "desc  of key_shared_prefix is null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->valueSharedPrefix.tensor == nullptr,
               OPS_LOG_E(context_->opName, "tensor of value_shared_prefix is null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->valueSharedPrefix.desc == nullptr,
               OPS_LOG_E(context_->opName, "desc  of value_shared_prefix is null."), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->keySharedPrefix.desc->GetDataType() != inputKvType_,
               OPS_LOG_E(context_->opName, "type of key_shared_prefix not equal to type of KV"),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->valueSharedPrefix.desc->GetDataType() != inputKvType_,
               OPS_LOG_E(context_->opName, "type of value_shared_prefix not equal to type of KV"),
               return ge::GRAPH_FAILED);

    OPS_ERR_IF(pageAttentionFlag_, OPS_LOG_E(context_->opName, "shared prefix with page attention is not supported"),
               return ge::GRAPH_FAILED);

    OPS_ERR_IF(kvPaddingSizeFlag_, OPS_LOG_E(context_->opName, "shared prefix with kv padding is not supported"),
               return ge::GRAPH_FAILED);

    OPS_ERR_IF(socVersion_ == IfaSocVersion::SOC_ASCEND_310P,
               OPS_LOG_E(context_->opName, "shared prefix is not supported on 310p"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::SharedPrefixCheckShapes(const gert::Shape &keyShape, const gert::Shape &valueShape)
{
    OPS_ERR_IF(
        !ShapeEqual(keyShape, valueShape),
        OPS_LOG_E(context_->opName, "tensor shape of key_shared_prefix and value_shared_prefix not equal."),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(
        keyShape.GetDimNum() != context_->query.shape->GetStorageShape().GetDimNum(),
        OPS_LOG_E(context_->opName, "tensor shape dim of key_shared_prefix[%lu] is not compatable with query",
            keyShape.GetDimNum()),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(
        keyShape.GetDim(0) != 1,
        OPS_LOG_E(context_->opName, "batch of key_shared_prefix[%ld] must be 1", keyShape.GetDim(0)),
        return ge::GRAPH_FAILED);

    if (inputLayout_ == IfaLayout::BSH_BSND) {
        OPS_ERR_IF(
            keyShape.GetDimNum() == 3 && keyShape.GetDim(2) != numKvHeads_ * headDim_,
            OPS_LOG_E(context_->opName, "H of key_shared_prefix[%lu] is not equal to H of key", keyShape.GetDimNum()),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            keyShape.GetDimNum() == 4 && keyShape.GetDim(2) != numKvHeads_,
            OPS_LOG_E(context_->opName, "N of key_shared_prefix[%lu] is not equal to N of key", keyShape.GetDimNum()),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            keyShape.GetDimNum() == 4 && keyShape.GetDim(3) != headDim_,
            OPS_LOG_E(context_->opName, "D of key_shared_prefix[%lu] is not equal to D of key", keyShape.GetDimNum()),
            return ge::GRAPH_FAILED);
    } else {
        OPS_ERR_IF(
            keyShape.GetDim(1) != numKvHeads_,
            OPS_LOG_E(context_->opName, "N of key_shared_prefix[%ld] is not equal to N of key", keyShape.GetDim(1)),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(
            keyShape.GetDim(3) != headDim_,
            OPS_LOG_E(context_->opName, "D of key_shared_prefix[%ld] is not equal to D of key", keyShape.GetDim(3)),
            return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckUbSpace()
{
    if (!CalcUbBmm() || !CalcUbSoftMax() || !CalcUbAttenMask()) {
        return false;
    }
    return true;
}

bool IFATiling::IsFlashDecode(uint32_t coreNum, IfaPerfMode perfMode)
{
    if ((socVersion_ == IfaSocVersion::SOC_ASCEND_310P) && (nNumOfQInOneGroup_ > 1)) {
        OPS_LOG_D(context_ -> opName, "flash decode has not been implemented when 310P and GQA > 1.");
        return false;
    }
    if (balanceModeFlag_) {
        uint32_t tndFDCoreArrLen = tilingDataMla_.tndSplitCoreParams.get_tndFDCoreArrLen();
        return tndFDCoreArrLen > 0;
    }
    if (pageAttentionFlag_ && socVersion_ == IfaSocVersion::SOC_ASCEND_910B &&
        perfMode != IfaPerfMode::CUBE_VIEW_MM_MLA && maxActualseq_ <= 1024) { // 1024, 经验值
        return false;
    }
    if (ropeFlag_ && (qSeqSize_ > 1 || nNumOfQInOneGroup_ > 128)) {
        return false; // 投机推理 和 G > 64 切G待实现
    }

    if (gqaMtpFlag_) {
        return false; // 投机推理FD待实现
    }

    bool coreOkFlag = false;
    float flashDecodeBNRatio = static_cast<float>(0.4); // 0.4, 经验值
    if (perfMode == IfaPerfMode::CUBE_VIEW_MM_FULL_LOAD ||
        perfMode == IfaPerfMode::CUBE_VIEW_MM ||
        perfMode == IfaPerfMode::CUBE_VIEW_MM_MLA || 
        perfMode == IfaPerfMode::CUBE_VIEW_MM_DD) {
        flashDecodeBNRatio = 0.5; // 0.5, 经验值
        coreOkFlag = (batchSize_ * numKvHeads_ <= flashDecodeBNRatio * coreNum);
    } else if (perfMode == IfaPerfMode::BMM_ALL_BY_VEC) {
        flashDecodeBNRatio = 0.5; // 0.5, 全V模板可以按0.5切分
        coreOkFlag = (batchSize_ * numKvHeads_ < flashDecodeBNRatio * coreNum);
    } else {
        coreOkFlag = (batchSize_ * numKvHeads_ < flashDecodeBNRatio * coreNum);
    }

    if (coreOkFlag && (nNumOfQInOneGroup_ == 1)) {
        OPS_LOG_D(context_->opName, "Flash Decode Split kv."); // 非gqa时这里只判断bn是否满足
        return true;
    }

    if (coreOkFlag && (maxActualseq_ >= 2048)) { // 2048, 在flash decode + gqa时的经验值
        OPS_LOG_D(context_->opName, "Flash Decode And GQA Split kv.");
        return true;
    }
    return false;
}

bool IFATiling::EnableCubeViewMM()
{
    if (sysPrefixFlag_) {
        return false;
    }
    if (nNumOfQInOneGroup_ > 16) {
        return false;
    }
    if (headDim_ != 128) {
        return false;
    }
    if (innerPrecise_ == IFA_HIGH_PRECISION) {
        return false;
    }
    if (softmaxLseFlag_) {
        return false;
    }

    std::string layOutStr = context_->layOut;
    if (layOutStr == "BSH" || layOutStr == "BSND") {
        // 拷贝KV时, DataCopy ND2NZ指令不支持行Stride大于等于65536
        if (headDim_ * numKvHeads_ >= 65536) {
            return false;
        }
    }

    uint32_t s2Loop = (maxActualseq_ + 2048 - 1) / 2048;
    if (batchSize_ * numKvHeads_ * s2Loop <= 128) {
        return false;
    }

    if (antiQuantFlag_) {
        if (inputKvType_ == ge::DT_INT4) {
            return false;
        }
    }

    if (pageAttentionFlag_ && layOutStr == "BNSD") {
        bool quantFlag = antiQuantFlag_ && (antiquantMode_ == PER_CHANNEL_MODE) && (inputQType_ == ge::DT_FLOAT16 || inputQType_ == ge::DT_BF16) && (inputKvType_ == ge::DT_INT8);
        bool noQuantFlag = (inputQType_ == ge::DT_FLOAT16 && inputKvType_ == ge::DT_FLOAT16) || (inputQType_ == ge::DT_BF16 && inputKvType_ == ge::DT_BF16);
        if (quantFlag || noQuantFlag) {
            return true;
        }
    }

    return false;
}

bool IFATiling::EnableCubeViewMMDD()
{
    if (sysPrefixFlag_) {
        return false;
    }
    if (nNumOfQInOneGroup_ > 16) {
        return false;
    }
    if (headDim_ != 128) {
        return false;
    }
    if (innerPrecise_ == IFA_HIGH_PRECISION){
        return false;
    }
    if(softmaxLseFlag_){
        return false;
    }

    std::string layOutStr = context_->layOut;
    if (layOutStr == "BSH" || layOutStr == "BSND") {
        // 拷贝KV时, DataCopy ND2NZ指令不支持行Stride大于等于65536
        if (headDim_ * numKvHeads_ >= 65536) {
            return false;
        }
    }
    if (layOutStr == "TND" || layOutStr == "TND_NTD") {
        return false;
    }
    if (context_->antiquantOffset.desc != nullptr || context_->keyAntiquantOffset.desc != nullptr || context_->valueAntiquantOffset.desc != nullptr) {
        return false;
    }
    if (gqaKvNZFlag_ && pageAttentionFlag_ && antiQuantFlag_ && (antiquantMode_ == PER_CHANNEL_MODE) && 
        (inputQType_ == ge::DT_BF16) && (inputKvType_ == ge::DT_INT8)) {
        return true;
    }
    return false;
}

bool IFATiling::DealSameSeqEachBatch()
{
    if (!batchContinuousFlag_){
        if (actualSeqLenFlag_){
            return isSameActualseq_;
        } else {
            return isSameSeqAllKVTensor_;
        }
    } else {
        return isSameActualseq_;
    }
}
bool IFATiling::HasZeroSeqBatch()
{
    if (!batchContinuousFlag_){
        if (actualSeqLenFlag_){
            return hasZeroActualseq_;
        } else {
            return hasZeroSeqKVTensor_;
        }
    } else {
        return hasZeroActualseq_;
    }
}

bool IFATiling::EnableCubeViewMMFullLoad()
{
    if (sysPrefixFlag_) {
        return false;
    }
    if (nNumOfQInOneGroup_ > 16) {
        return false;
    }
    if (headDim_ != 128) {
        return false;
    }
    if (IsFlashDecode(aicNum_, IfaPerfMode::CUBE_VIEW_MM_FULL_LOAD)) {
        return false;
    }
    if (innerPrecise_ == IFA_HIGH_PRECISION) {
        return false;
    }
    if (softmaxLseFlag_) {
        return false;
    }

    std::string layOutStr = context_->layOut;
    if (layOutStr == "BSH" || layOutStr == "BSND") {
        // 拷贝KV时, DataCopy ND2NZ指令不支持行Stride大于等于65536
        if (headDim_ * numKvHeads_ >= 65536) {
            return false;
        }
    }

    if (!DealSameSeqEachBatch()) {
        return false;
    }
    if (HasZeroSeqBatch()) {
        return false;
    }
    if (maxActualseq_ > 2048 || maxActualseq_ == 0) {
        return false;
    }

    if (batchSize_ * numKvHeads_ <= 128) {
        return false;
    }

    if (antiQuantFlag_) {
        if (inputKvType_ == ge::DT_INT4) {
            return false;
        }
        return false;
    } else {
        return false;
    }
}

bool IFATiling::EnableAllVec()
{
    if (socVersion_ == IfaSocVersion::SOC_ASCEND_310P) {
        return true;
    }
    if (pageAttentionFlag_) {
        return false;
    }
    if (sysPrefixFlag_) {
        return false;
    }
    if (nNumOfQInOneGroup_ > 1) {
        return false;
    }
    if (headDim_ > 512) { // 全VEC模板仅支持headDim_不大于512
        return false;
    }
    return (inputQType_ == ge::DT_FLOAT16) && (inputKvType_ == ge::DT_FLOAT16) && (outputType_ == ge::DT_FLOAT16);
}

bool IFATiling::EnableC1V1()
{
    if (splitKVFlag_) {
        return false;
    }
    if (sysPrefixFlag_) {
        return false;
    }
    // 2:核数不超过vector总核数一半，可以按1:1启动cube和vector
    return (perfMode_ == IfaPerfMode::NORMAL) && (batchSize_ * numKvHeads_ * 2 <= aivNum_);
}

ge::graphStatus IFATiling::ProcessPseShift()
{
    // get pse shift data
    auto pseShiftInput = context_->pseShift.tensor;
    if (pseShiftInput == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    OPS_ERR_IF(context_->pseShift.desc == nullptr, OPS_LOG_E(context_->opName, "Desc of pse shift tensor is null."),
               return ge::GRAPH_FAILED);

    auto pseShiftDataType = context_->pseShift.desc->GetDataType();
    if (pseShiftDataType != ge::DT_FLOAT16 && pseShiftDataType != DT_BF16) {
        OPS_LOG_E(context_->opName, "Data type of pse shift is %s, which is not supported.",
                  DataTypeToSerialString(pseShiftDataType).c_str());
        return ge::GRAPH_FAILED;
    }

    switch (pseShiftDataType) {
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            OPS_ERR_IF(
                (inputQType_ != ge::DT_INT8) && (inputQType_ != pseShiftDataType),
                OPS_LOG_E(context_->opName,
                    "Data type of pse is %s, which does not match data type of query: %s.",
                    DataTypeToSerialString(pseShiftDataType).c_str(),
                    DataTypeToSerialString(inputQType_).c_str()),
                return ge::GRAPH_FAILED);
            break;
        default:
            OPS_LOG_E(context_->opName, "Data type of pse %s is not currently supported.",
                      DataTypeToSerialString(pseShiftDataType).c_str());
            return ge::GRAPH_FAILED;
    }

    // check pse shift shape (B/1, N, 1, Si)
    const gert::Shape pseShiftShape = pseShiftInput->GetStorageShape();
    uint32_t pseShiftDimNum = pseShiftShape.GetDimNum();
    OPS_ERR_IF(pseShiftDimNum != 4,
        OPS_LOG_E(context_->opName, "The input shape of pse shift must have 4 dims, current dim num is %u.",
            pseShiftDimNum),
        return GRAPH_FAILED);
    pseShiftBatch_ = pseShiftShape.GetDim(PSE_SHIFT_B);
    uint32_t pseShiftN = pseShiftShape.GetDim(PSE_SHIFT_N);
    uint32_t pseShiftS0 = pseShiftShape.GetDim(PSE_SHIFT_S0);
    pseShiftS1_ = pseShiftShape.GetDim(PSE_SHIFT_S1);

    OPS_ERR_IF(
        (pseShiftBatch_ != 1 && pseShiftBatch_ != batchSize_) || (pseShiftN != numHeads_) || (pseShiftS0 != 1),
        OPS_LOG_E(context_->opName,
            "The shape of pse shift is (%u, %u, %u, %u), which does not match (B, N, 1, S) or (1, N, 1, S).",
            pseShiftBatch_, pseShiftN, pseShiftS0, pseShiftS1_),
        return ge::GRAPH_FAILED);

    if (pseShiftS1_ < seqSize_) {
        OPS_LOG_E(context_->opName,
                  "The shape of pse shift is (%u, %u, %u, %u), the 3rd dim S[%u] shouldn't be less than sMax[%u]."
                  "When Page Attention is enabled, sMax is maxBlockNumPerBatch * blockSize.",
                  pseShiftBatch_, pseShiftN, pseShiftS0, pseShiftS1_, pseShiftS1_, seqSize_);
        return GRAPH_FAILED;
    }

    pseShiftFlag_ = true;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::ProcessAttenMask()
{
    // 与pfa保持一致，先判断sparsemode
    sparseMode_ = context_->sparseMode != nullptr ? *context_->sparseMode : 0;

    if (inputLayout_ == IfaLayout::TND) {
        auto maskShape = context_->attenMask.tensor; // input shape = 4
        if (sparseMode_ == 0) {  // sparse 0 模式只支持无mask
            OPS_ERR_IF(maskShape != nullptr,
                       OPS_LOG_E(context_->opName, "TND/TND_NTD only support noMask when sparse = 0."),
                       return ge::GRAPH_FAILED);
            attenMaskFlag_ = false;
        } else if (sparseMode_ == 3) {  // sparse 3 模式需要attenMask
            OPS_ERR_IF(maskShape == nullptr,
                OPS_LOG_E(context_->opName, "TND/TND_NTD need input attenMask when sparse = 3."),
                return ge::GRAPH_FAILED);

            auto shape = context_->attenMask.tensor->GetStorageShape();
            OPS_ERR_IF(shape.GetDimNum() != 2U || shape.GetDim(0) != 2048 || shape.GetDim(1) != 2048,  // 2， 只支持2维shape
                OPS_LOG_E(context_->opName, "TND/TND_NTD when sparse = 3, atten_mask tensor shape must be [2048, 2048]."),
                return ge::GRAPH_FAILED);
            attenMaskFlag_ = true;
        } else {
            OPS_LOG_E(context_->opName, "TND/TND_NTD only support sparse(%u) = 0 or 3.", sparseMode_);
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }

    OPS_ERR_IF((ropeFlag_ && qSeqSize_ > 1U && static_cast<int32_t>(sparseMode_) != 3),
               OPS_LOG_E(context_->opName, "when queryS > 1, sparseMode(%d) only support 3 in MLA.", static_cast<int32_t>(sparseMode_)),
               return ge::GRAPH_FAILED);

    OPS_ERR_IF((ropeFlag_ && qSeqSize_ > 1U && context_->attenMask.tensor == nullptr),
               OPS_LOG_E(context_->opName, "when queryS > 1 and sparse = 3, atten_mask tensor shape must be [2048, 2048] in MLA."),
               return ge::GRAPH_FAILED);

    OPS_ERR_IF((ropeFlag_ && qSeqSize_ == 1U && static_cast<int32_t>(sparseMode_) != 0),
               OPS_LOG_E(context_->opName, "when queryS = 1, sparseMode(%d) only support 0 in MLA.", static_cast<int32_t>(sparseMode_)),
               return ge::GRAPH_FAILED);

    OPS_ERR_IF((ropeFlag_ && qSeqSize_ == 1U && context_->attenMask.tensor != nullptr),
               OPS_LOG_E(context_->opName, "when queryS = 1, atten_mask tensor must be null in MLA."),
               return ge::GRAPH_FAILED);

    auto maskShape = context_->attenMask.tensor; // input shape = 4
    if (maskShape == nullptr) {
        attenMaskFlag_ = false;
        return ge::GRAPH_SUCCESS;
    }

    if (maskShape->GetStorageShape().GetShapeSize() == 0) {
        attenMaskFlag_ = false;
        OPS_LOG_W(context_->opName, "atten_mask tensor exist, but atten_mask shape size is 0.");
        return ge::GRAPH_SUCCESS;
    }

    ge::DataType attenMaskType = context_->attenMask.desc->GetDataType();
    if (attenMaskType != ge::DT_BOOL && attenMaskType != ge::DT_INT8 && attenMaskType != ge::DT_UINT8) {
        OPS_LOG_E(context_->opName, "not support atten_mask type %d, only support bool, int8 and uint8.",
                  attenMaskType);
        return ge::GRAPH_FAILED;
    }

    if ((ropeFlag_ && (qSeqSize_ > 1U)) || gqaMtpFlag_) {
        auto shape = context_->attenMask.tensor->GetStorageShape();
        OPS_ERR_IF(shape.GetDimNum() != 2U || shape.GetDim(0) != 2048 || shape.GetDim(1) != 2048,  // 2， 只支持2维shape
            OPS_LOG_E(context_->opName, "when queryS > 1 and sparse = 3, atten_mask tensor shape must be [2048, 2048] in MLA."),
            return ge::GRAPH_FAILED);

        attenMaskFlag_ = true;
        return ge::GRAPH_SUCCESS;
    }

    uint32_t batchSizeOfMask = maskShape->GetStorageShape().GetDim(0);
    if (batchSizeOfMask != batchSize_) {
        OPS_LOG_E(context_->opName, "batchSize[%u] of atten_mask must be equal to batchSize[%u] of query.",
                  batchSizeOfMask, batchSize_);
        return ge::GRAPH_FAILED;
    }

    auto dimNumOfMask = maskShape->GetStorageShape().GetDimNum();
    attenMaskSize_ = maskShape->GetStorageShape().GetDim(dimNumOfMask - 1);
    uint32_t minAttenMaskSize = pageAttentionFlag_ ? sMax_ : maxActualseq_;
    if (attenMaskSize_ < minAttenMaskSize) {
        OPS_LOG_E(context_->opName, "s Size[%u] of atten_mask must be greater than or equal to sMax[%u].",
                  attenMaskSize_, minAttenMaskSize);
        return ge::GRAPH_FAILED;
    }

    attenMaskFlag_ = true;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckMlaQueryRope()
{
    if (quantFlag_) {
        OPS_ERR_IF((context_->queryRope.desc->GetDataType() !=  ge::DT_BF16),
            OPS_LOG_E(context_->opName, "when the dtype of query is int8, queryRope [%d] must be bfloat16.",
                        context_->queryRope.desc->GetDataType()),
            return ge::GRAPH_FAILED);
    } else {
        OPS_ERR_IF((context_->queryRope.desc->GetDataType() != context_->query.desc->GetDataType()),
            OPS_LOG_E(context_->opName, "queryRope [%d] and query [%d] must have same dType",
                        context_->queryRope.desc->GetDataType(), context_->query.desc->GetDataType()),
            return ge::GRAPH_FAILED);
    }

    auto qRopeShape = context_->queryRope.tensor->GetStorageShape();

    auto qShape = context_->query.shape->GetStorageShape();
    OPS_ERR_IF(qRopeShape.GetDimNum() != qShape.GetDimNum(), OPS_LOG_E(context_->opName, "queryRope(%lu) and query(%lu) dimensions must be the same.",
                  qRopeShape.GetDimNum(), qShape.GetDimNum()),
        return ge::GRAPH_FAILED);

    if (inputLayout_ == IfaLayout::BSH_BSND) {
        OPS_ERR_IF(qRopeShape.GetDim(0) != qShape.GetDim(0),
            OPS_LOG_E(context_->opName, "queryRope [%ld] and query [%ld] must have same 'B'", qRopeShape.GetDim(0),
                      qShape.GetDim(0)),
            return ge::GRAPH_FAILED);

        OPS_ERR_IF(qRopeShape.GetDim(1) != qShape.GetDim(1),
            OPS_LOG_E(context_->opName, "queryRope [%ld] and query [%ld] must have same 'S'", qRopeShape.GetDim(1),
                      qShape.GetDim(1)),
            return ge::GRAPH_FAILED);

        if (qRopeShape.GetDimNum() != 4U) {
            headDimRope_ = qRopeShape.GetDim(2) / numHeads_; // 2: H
            return ge::GRAPH_SUCCESS;
        }

        OPS_ERR_IF(qRopeShape.GetDim(2) != qShape.GetDim(2), // 2: N
            OPS_LOG_E(context_->opName, "queryRope [%ld] and query [%ld] must have same 'N'", qRopeShape.GetDim(2),
                      qShape.GetDim(2)),
            return ge::GRAPH_FAILED);

        headDimRope_ = qRopeShape.GetDim(3); // 3:D
        return ge::GRAPH_SUCCESS;
    }

    if (inputLayout_ == IfaLayout::BNSD) {
        OPS_ERR_IF ((qRopeShape.GetDim(0) != qShape.GetDim(0)) ||
                    (qRopeShape.GetDim(1) != qShape.GetDim(1)) ||
                    (qRopeShape.GetDim(2) != qShape.GetDim(2)), // 2: S
            OPS_LOG_E(context_->opName,
                      "queryRope [%ld, %ld, %ld, %ld] and query [%ld, %ld, %ld, %ld] must have same 'B', 'N' and 'S'",
                       qRopeShape.GetDim(0), qRopeShape.GetDim(1), qRopeShape.GetDim(2), qRopeShape.GetDim(3),
                       qShape.GetDim(0), qShape.GetDim(1), qShape.GetDim(2),qShape.GetDim(3)),
            return ge::GRAPH_FAILED);

        headDimRope_ = qRopeShape.GetDim(3); // 3:D
        return ge::GRAPH_SUCCESS;
    }

    if (inputLayout_ == IfaLayout::TND) {
        OPS_ERR_IF ((qRopeShape.GetDim(0) != qShape.GetDim(0)) ||
                    (qRopeShape.GetDim(1) != qShape.GetDim(1)),
            OPS_LOG_E(context_->opName,
                      "queryRope [%ld, %ld, %ld] and query [%ld, %ld, %ld] must have same 'T' and 'N'.",
                       qRopeShape.GetDim(0), qRopeShape.GetDim(1), qRopeShape.GetDim(2),
                       qShape.GetDim(0), qShape.GetDim(1), qShape.GetDim(2)),
            return ge::GRAPH_FAILED);

        headDimRope_ = qRopeShape.GetDim(2); // 2:D
        return ge::GRAPH_SUCCESS;
    }

    return ge::GRAPH_SUCCESS; // never here
}

ge::graphStatus IFATiling::CheckMlaAttrs()
{
    OPS_ERR_IF(numKvHeads_ != 1U,
        OPS_LOG_E(context_->opName, "numKvHeads(%u) only support 1 in MLA.", numKvHeads_),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(nNumOfQInOneGroup_ !=1U && nNumOfQInOneGroup_ !=2U && nNumOfQInOneGroup_ !=4U &&
                nNumOfQInOneGroup_ !=8U && nNumOfQInOneGroup_ !=16U && nNumOfQInOneGroup_ !=32U &&
                nNumOfQInOneGroup_ != 64U && nNumOfQInOneGroup_ != 128U,
        OPS_LOG_E(context_->opName, "numHeads / numKvHeads = %u, MLA only support {1, 2, 4, 8, 16, 32, 64, 128}.", nNumOfQInOneGroup_),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(headDim_ != 512U,
        OPS_LOG_E(context_->opName, "queryD(%u) only support 512 in MLA.", headDim_),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(headDimRope_ != 64U,
        OPS_LOG_E(context_->opName, "headDimRope(%u) only support 64 in MLA.", headDimRope_),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((inputKvLayout_ == IfaLayout::NZ && inputLayout_ != IfaLayout::BSH_BSND && inputLayout_ != IfaLayout::TND),
        OPS_LOG_E(context_->opName, "When kv is NZ, layout only support {BSH, BSND, TND, BSH_NBSD, BSND_NBSD, TND_NTD}."),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckMlaKeyRope()
{
    if (!pageAttentionFlag_) {
        OPS_LOG_E(context_->opName, "only PageAttention KvCache is supported in MLA mode");
        return ge::GRAPH_FAILED;
    }

    if (quantFlag_) {
        OPS_ERR_IF((context_->keyRope.desc->GetDataType() != context_->queryRope.desc->GetDataType()),
            OPS_LOG_E(context_->opName,
                        "when the dtype of query is int8, keyRope [%d] and queryRope [%d] must have same dType.",
                        context_->keyRope.desc->GetDataType(), context_->queryRope.desc->GetDataType()),
            return ge::GRAPH_FAILED);
    } else {
        OPS_ERR_IF((context_->keyRope.desc->GetDataType() != context_->key.desc->GetDataType()),
               OPS_LOG_E(context_->opName, "keyRope [%d] and key [%d] must have same dType",
                         context_->keyRope.desc->GetDataType(), context_->key.desc->GetDataType()),
               return ge::GRAPH_FAILED);
    }

    auto keyRopeShape = context_->keyRope.tensor->GetStorageShape();
    auto keyShape = context_->key.shape->GetStorageShape();

    OPS_ERR_IF(keyRopeShape.GetShapeSize() == 0,
        OPS_LOG_E(context_->opName, "empty keyRope Tensor is not supported in MLA."),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(keyShape.GetShapeSize() == 0,
        OPS_LOG_E(context_->opName, "empty key Tensor is not supported in MLA."),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(keyRopeShape.GetDim(0) != keyShape.GetDim(0),
        OPS_LOG_E(context_->opName, "KeyRope(%ld) and Key(%ld) must have same BlockNum", keyRopeShape.GetDim(0),
                  keyShape.GetDim(0)),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        keyRopeShape.GetDimNum() != keyShape.GetDimNum(), OPS_LOG_E(context_->opName, "KeyRope(%lu) and Key(%lu) dimensions must be the same.", keyRopeShape.GetDimNum(),
                  keyShape.GetDimNum()),
        return ge::GRAPH_FAILED);

    if (inputKvLayout_ == IfaLayout::BSH_BSND) { // PA Dims=3
        OPS_ERR_IF(
            keyShape.GetDim(1) != blockSize_ ||
            keyShape.GetDim(2) != (numKvHeads_ * headDim_),
            OPS_LOG_E(context_->opName,
                      "KeyShape [%ld, %ld, %ld] must be [%ld, %u, %u] in MLA.",
                      keyShape.GetDim(0), keyShape.GetDim(1), keyShape.GetDim(2),
                      keyShape.GetDim(0), blockSize_, (numKvHeads_ * headDim_)),
            return ge::GRAPH_FAILED);

        OPS_ERR_IF(
            keyRopeShape.GetDim(1) != blockSize_ ||
            keyRopeShape.GetDim(2) != (numKvHeads_ * headDimRope_),
            OPS_LOG_E(context_->opName,
                      "KeyRopeShape [%ld, %ld, %ld] must be [%ld, %u, %u].",
                      keyRopeShape.GetDim(0), keyRopeShape.GetDim(1), keyRopeShape.GetDim(2),
                      keyRopeShape.GetDim(0), blockSize_, (numKvHeads_ * headDimRope_)),
            return ge::GRAPH_FAILED);

        return ge::GRAPH_SUCCESS;
    }

    if (inputKvLayout_ == IfaLayout::BNSD) { // Dims = 4
        OPS_ERR_IF(
            keyShape.GetDim(1) != numKvHeads_ ||
            keyShape.GetDim(2) != blockSize_ ||
            keyShape.GetDim(3) != headDim_,
            OPS_LOG_E(context_->opName,
                      "KeyShape [%ld, %ld, %ld, %ld] must be [%ld, %u, %u, %u] in MLA.",
                      keyShape.GetDim(0), keyShape.GetDim(1), keyShape.GetDim(2), keyShape.GetDim(3),
                      keyShape.GetDim(0), numKvHeads_, blockSize_, headDim_),
            return ge::GRAPH_FAILED);

        OPS_ERR_IF(
            keyRopeShape.GetDim(1) != numKvHeads_ ||
            keyRopeShape.GetDim(2) != blockSize_ ||
            keyRopeShape.GetDim(3) != headDimRope_,
            OPS_LOG_E(context_->opName,
                      "KeyRopeShape [%ld, %ld, %ld, %ld] must be [%ld, %u, %u, %u].",
                      keyRopeShape.GetDim(0), keyRopeShape.GetDim(1), keyRopeShape.GetDim(2), keyRopeShape.GetDim(3),
                      keyRopeShape.GetDim(0), numKvHeads_, blockSize_, headDimRope_),
            return ge::GRAPH_FAILED);
    }

    if (inputKvLayout_ == IfaLayout::NZ) { // Dims = 5   [B， N， headDim / (32 / sizeof(KV)), block_size 32/sizeof(KV)]
        size_t kvTypeSize = (size_t)GetTypeSize(context_->key.desc->GetDataType());
        size_t kvRopeTypeSize = (size_t)GetTypeSize(context_->keyRope.desc->GetDataType());
        OPS_ERR_IF(
            (size_t)keyShape.GetDim(1) != numKvHeads_ ||
            (size_t)keyShape.GetDim(2) != headDim_ / (32 / kvTypeSize) ||
            (size_t)keyShape.GetDim(3) != blockSize_ ||
            (size_t)keyShape.GetDim(4) != 32 / kvTypeSize,
            OPS_LOG_E(context_->opName,
                      "keyShape [%ld, %ld, %ld, %ld, %ld] must be [%ld, %u, %lu, %u, %lu] in MLA.",
                      keyShape.GetDim(0), keyShape.GetDim(1), keyShape.GetDim(2), keyShape.GetDim(3),
                      keyShape.GetDim(4), keyShape.GetDim(0), numKvHeads_, (headDim_ / (32 / kvTypeSize)),
                      blockSize_, (32 / kvTypeSize)),
            return ge::GRAPH_FAILED);

        OPS_ERR_IF(
            (size_t)keyRopeShape.GetDim(1) != numKvHeads_ ||
            (size_t)keyRopeShape.GetDim(2) != headDimRope_ / (32U / kvRopeTypeSize) ||
            (size_t)keyRopeShape.GetDim(3) != blockSize_ ||
            (size_t)keyRopeShape.GetDim(4) != 32U / kvRopeTypeSize,
            OPS_LOG_E(context_->opName,
                      "keyRopeShape [%ld, %ld, %ld, %ld, %ld] must be [%ld, %u, %lu, %u, %lu].",
                      keyRopeShape.GetDim(0), keyRopeShape.GetDim(1), keyRopeShape.GetDim(2), keyRopeShape.GetDim(3),
                      keyRopeShape.GetDim(4), keyRopeShape.GetDim(0), numKvHeads_, (headDimRope_ / (32U / kvRopeTypeSize)),
                      blockSize_, (32U / kvRopeTypeSize)),
            return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

// 本函数检查当前支持的MLA特性，泛化后删除
ge::graphStatus IFATiling::CheckMlaMisc()
{
    OPS_ERR_IF(antiQuantFlag_,
        OPS_LOG_E(context_->opName, "antiquant is not supported in MLA."),
        return ge::GRAPH_FAILED);

    if (CheckDefaultMisc("MLA") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (antiQuantFlag_) {
        OPS_ERR_IF(inputQType_ != ge::DT_BF16,
            OPS_LOG_E(context_->opName, "when antiquant is enabled, input Q dtype must be bf16 in MLA."),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(inputLayout_ == IfaLayout::BNSD,
            OPS_LOG_E(context_->opName,
                "when antiquant is enabled, BNSD or BNSD_NBSD input layout are not supported in MLA."),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(!pageAttentionFlag_,
            OPS_LOG_E(context_->opName, "when antiquant is enabled, Page Attention must be enabled in MLA."),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF(inputKvLayout_ != IfaLayout::NZ,
            OPS_LOG_E(context_->opName, "when antiquant is enabled, KvCache layout must be NZ in MLA."),
            return ge::GRAPH_FAILED);
    }

    // Kv NZ blocksize：128
    OPS_ERR_IF(inputKvLayout_ == IfaLayout::NZ && blockSize_ != 128U, // 128, NZ只支持
        OPS_LOG_E(context_->opName, "blockSize(%u), MLA only support {128} when KvCache layout is NZ.", blockSize_),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(blockSize_ != 16U && blockSize_ != 128U, // 16, 128  只支持
        OPS_LOG_E(context_->opName, "blockSize(%u), MLA only support {16, 128} when KvCache layout is ND.", blockSize_),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckDefaultMisc(std::string scene)
{
    OPS_ERR_IF(pseShiftFlag_,
        OPS_LOG_E(context_->opName, "PseShift is not supported in %s.", scene.c_str()),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(!batchContinuousFlag_,
        OPS_LOG_E(context_->opName, "Kvcache must be continues in %s.", scene.c_str()),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(sysPrefixFlag_,
        OPS_LOG_E(context_->opName, "SysPrefix is not supported in %s.", scene.c_str()),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(softmaxLseFlag_,
        OPS_LOG_E(context_->opName, "SoftmaxLse output is not supported in %s.", scene.c_str()),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(outputType_ == ge::DT_INT8,
        OPS_LOG_E(context_->opName, "PostQuant is not supported in %s.", scene.c_str()),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(kvPaddingSizeFlag_,
        OPS_LOG_E(context_->opName, "kvPaddingSizeFlag_ is not supported in %s.", scene.c_str()),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckGqaTensor()
{   
    if (CheckGqaIOTensor() != ge::GRAPH_SUCCESS || CheckGqaAntiquantTensor() != ge::GRAPH_SUCCESS || 
        CheckGqaBlockTable() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // other tensors should be empty
    return CheckGqaTensorEmpty();
}

ge::graphStatus IFATiling::CheckGqaIOTensor()
{
    if (!antiQuantFlag_) {
        return ge::GRAPH_FAILED;
    }
    OPS_ERR_IF(context_->query.desc->GetDataType() != ge::DT_BF16,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "In IFA GQA with KV NZ antiquant, query type should be BFLOAT16, but now it's %d!",
        context_->query.desc->GetDataType()), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->key.desc->GetDataType() != ge::DT_INT8,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "In IFA GQA with KV NZ antiquant, key type should be INT8, but now it's %d!",
        context_->key.desc->GetDataType()), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->value.desc->GetDataType() != ge::DT_INT8,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "In IFA GQA with KV NZ antiquant, value type should be INT8, but now it's %d!",
        context_->value.desc->GetDataType()), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->attenOut.desc->GetDataType() != ge::DT_BF16,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "In IFA GQA with KV NZ antiquant, attenOut type should be BFLOAT16, but now it's %d!",
        context_->attenOut.desc->GetDataType()), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckGqaAntiquantTensor()
{
    OPS_ERR_IF((context_->keyAntiquantScale.desc == nullptr || context_->valueAntiquantScale.desc == nullptr),
        OPS_LOG_E(context_->opName, "In IFA GQA with KV NZ antiquant, keyAntiquantScale/valueAntiquantScale desc should not be null!"),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF((context_->keyAntiquantScale.tensor == nullptr || context_->valueAntiquantScale.tensor == nullptr),
        OPS_LOG_E(context_->opName, "In IFA GQA with KV NZ antiquant, keyAntiquantScale/valueAntiquantScale tensor should not be null!"),
        return ge::GRAPH_FAILED);

    if (CheckGqaAntiquantType() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckGqaAntiquantType()
{
    // check type
    OPS_ERR_IF(context_->keyAntiquantScale.desc->GetDataType() != ge::DT_BF16,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "In IFA GQA with KV NZ antiquant, keyAntiquantScale type should be BFLOAT16, but now it's %d!",
        context_->keyAntiquantScale.desc->GetDataType()), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->valueAntiquantScale.desc->GetDataType() != ge::DT_BF16,
        OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "In IFA GQA with KV NZ antiquant, valueAntiquantScale type should be BFLOAT16, but now it's %d!",
        context_->valueAntiquantScale.desc->GetDataType()), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckGqaBlockTable()
{
    OPS_ERR_IF(!pageAttentionFlag_, 
        OPS_LOG_E(context_->opName, "In IFA GQA with KV NZ antiquant, blocktable should not be null!"),
            return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckGqaTensorEmpty()
{
    OPS_ERR_IF(context_->pseShift.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor pseShift for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->actualSeqLengthsQ.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor actualSeqLengthsQ for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->deqScale1.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor deqScale1 for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->quantScale1.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor quantScale1 for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->deqScale2.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor deqScale2 for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->quantScale2.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor quantScale2 for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->quantOffset2.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor quantOffset2 for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->antiquantScale.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor antiquantScale for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->antiquantOffset.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor antiquantOffset for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->queryPaddingSize.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor queryPaddingSize for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->kvPaddingSize.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor kvPaddingSize for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->keyAntiquantOffset.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor keyAntiquantOffset for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->valueAntiquantOffset.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor valueAntiquantOffset for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->keySharedPrefix.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor keySharedPrefix for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->valueSharedPrefix.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor valueSharedPrefix for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->actualSharedPrefixLen.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor actualSharedPrefixLen for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->queryRope.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor queryRope for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->keyRope.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor keyRope for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->keyRopeAntiquantScale.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor keyRopeAntiquantScale for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->dequantScaleQuery.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor dequantScaleQuery for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->lseOut.desc != nullptr, 
        OPS_LOG_E(context_->opName, "Redundant tensor lseOut for IFA GQA with KV NZ passed in!"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckGqaAttribute()
{
    OPS_ERR_IF(headDim_ != 128U,
        OPS_LOG_E(context_->opName, "headDim = %u, IFA GQA with KV NZ only support 128.", headDim_), return ge::GRAPH_FAILED);

    if (numHeads_ == 10U) {
        OPS_ERR_IF(numKvHeads_ != 1U,
            OPS_LOG_E(context_->opName, "When numHead = 10, numKvHeads should be 1, but now it's %u in IFA GQA with KV NZ.", numKvHeads_), return ge::GRAPH_FAILED);
    } else if (numHeads_ == 64U) {
        OPS_ERR_IF(numKvHeads_ != 8U,
            OPS_LOG_E(context_->opName, "When numHead = 64, numKvHeads should be 8, but now it's %u in IFA GQA with KV NZ.", numKvHeads_), return ge::GRAPH_FAILED);
    } else if (numHeads_ == 80U) {
        OPS_ERR_IF(numKvHeads_ != 8U,
            OPS_LOG_E(context_->opName, "When numHead = 80, numKvHeads should be 8, but now it's %u in IFA GQA with KV NZ.", numKvHeads_), return ge::GRAPH_FAILED);
    } else if (numHeads_ == 128U) {
        OPS_ERR_IF(numKvHeads_ != 16U,
            OPS_LOG_E(context_->opName, "When numHead = 128, numKvHeads should be 16, but now it's %u in IFA GQA with KV NZ.", numKvHeads_), return ge::GRAPH_FAILED);
    } else {
        OPS_LOG_E(context_->opName, "Parameters numHeads = %u, numKvHeads = %u is not expected in IFA GQA with KV NZ. "
            "Expect [10, 1], [64, 8], [80, 8], [128, 16].", numHeads_, numKvHeads_);
        return ge::GRAPH_FAILED;
    }

    OPS_ERR_IF(nNumOfQInOneGroup_ != 8U && nNumOfQInOneGroup_ != 10U,
        OPS_LOG_E(context_->opName, "NumHeads / numKvHeads = %u, GQA only support {8, 10}.", nNumOfQInOneGroup_), return ge::GRAPH_FAILED);

    std::string layout(context_->layOut);
    OPS_ERR_IF(layout != "BSH" && layout != "BSND" && layout != "BNSD",
        OPS_LOG_E(context_->opName, "In IFA GQA with KV NZ antiquant, only BSH, BSND and BNSD layout are supported, but now it's %s", layout.c_str()),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(context_->keyAntiquantMode == nullptr || context_->valueAntiquantMode == nullptr,
        OPS_LOG_E(context_->opName, "keyAntiquantMode or valueAntiquantMode is null!"), return ge::GRAPH_FAILED);
    int64_t keyAntiquantMode = context_->keyAntiquantMode != nullptr ? *context_->keyAntiquantMode : 0;
    int64_t valueAntiquantMode = context_->valueAntiquantMode != nullptr ? *context_->valueAntiquantMode : 0;
    OPS_ERR_IF(keyAntiquantMode != 0 || valueAntiquantMode != 0,
        OPS_LOG_E(context_->opName, "keyAntiquantMode(%ld) and valueAntiquantMode(%ld) should be 0 in GQA.", 
        keyAntiquantMode, valueAntiquantMode), return ge::GRAPH_FAILED);

    OPS_ERR_IF(blockSize_ != 128U && blockSize_ != 512U,  // block size only support 128 and 512 in GQA
        OPS_LOG_E(context_->opName, "blockSize(%u) only support 128 and 512 in GQA.", blockSize_), return ge::GRAPH_FAILED);

    OPS_ERR_IF((innerPrecise_ != IFA_HIGH_PERFORMANCE),
        OPS_LOG_E(context_->opName, "precision mode[%u] only support 1(hign performance) in GQA", innerPrecise_), return ge::GRAPH_FAILED);

    if (qSeqSize_ == 1U) {
        OPS_ERR_IF((sparseMode_ != 0),
            OPS_LOG_E(context_->opName, "SparseMode[%d] only support 0 in IFA GQA with KV NZ when query is 1", sparseMode_), return ge::GRAPH_FAILED);
        OPS_ERR_IF(context_->attenMask.desc != nullptr, 
            OPS_LOG_E(context_->opName, "Redundant tensor attenMask for IFA GQA with KV NZ passed in when query S is 1!"), return ge::GRAPH_FAILED);
    } else if (qSeqSize_ > 1U) {
        OPS_ERR_IF((sparseMode_ != 3),  // when qs bigger than 1, sparse mode only support 3
            OPS_LOG_E(context_->opName, "SparseMode[%d] only support 3 in IFA GQA with KV NZ when query is bigger than 1", sparseMode_), return ge::GRAPH_FAILED);
        auto attenMaskShape = context_->attenMask.desc;
        auto attenMaskTensor = context_->attenMask.tensor;
        OPS_ERR_IF(attenMaskShape == nullptr || attenMaskTensor == nullptr ||
            attenMaskTensor->GetStorageShape().GetDim(0) != 2048U || attenMaskTensor->GetStorageShape().GetDim(1) != 2048U,  // mask shape: 2048*2048
            OPS_LOG_E(context_->opName, "Redundant tensor attenMask for IFA GQA with KV NZ passed in when query S is 1!"), return ge::GRAPH_FAILED);
    } else {
        OPS_LOG_E(context_->opName, "Invalid query S %d", qSeqSize_);
        return ge::GRAPH_FAILED;
    }

    if (CheckDefaultMisc("IFA GQA with KV NZ") != ge::GRAPH_SUCCESS|| CheckGqaDefault() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATiling::CheckGqaDefault()
{
    int64_t queryQuantMode = context_->queryQuantMode != nullptr ? *context_->queryQuantMode : 0;
    OPS_ERR_IF(queryQuantMode != DEQUANT_PER_CHANNEL_MODE, 
        OPS_LOG_E(context_->opName, "Attribute queryQuantMode(%ld) for IFA GQA with KV NZ should be default value %u!", queryQuantMode, DEQUANT_PER_CHANNEL_MODE),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling