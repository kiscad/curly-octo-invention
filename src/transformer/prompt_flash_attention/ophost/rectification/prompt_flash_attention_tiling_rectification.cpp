/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file prompt_flash_attention_tiling.cpp
 * \brief
 */
#include <queue>
#include <vector>
#include <unordered_map>
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/data_copy_transpose_tiling.h"
#include "error/ops_error.h"
#include "prompt_flash_attention_tiling_rectification.h"

#include <cstdint>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <stdlib.h>
#include <dlfcn.h>
#include <unistd.h>
#include <stdio.h>
#include <numeric>
#include <algorithm>
#include <graph/utils/type_utils.h>
#include "register/tilingdata_base.h"

using namespace ge;
using namespace AscendC;
using namespace matmul_tiling;
namespace optiling {
#ifdef PFA_SRC
constexpr uint32_t BYTE_BLOCK = 32; // The block size of datacopy, which moves data at the block granularity.
constexpr uint32_t SOFTMAX_BUFFER_NUM = 3;

constexpr uint32_t NUM_2 = 2;
constexpr uint32_t INDEX_3 = 3;
constexpr uint32_t QUERY_INDEX = 0;
constexpr uint32_t KEY_INDEX = 1;
constexpr uint32_t VALUE_INDEX = 2;
constexpr uint32_t ATTENTION_OUT_INDEX = 0;
constexpr uint32_t PSE_SHIFT_INDEX = 3;
constexpr uint32_t ATTEN_MASK_INDEX = 4;
constexpr uint32_t ACTUAL_SEQ_Q_INDEX = 5;
constexpr uint32_t ACTUAL_SEQ_KV_INDEX = 6;
constexpr uint32_t DEQ_SCALE1_INDEX = 7;
constexpr uint32_t QUANT_SCALE1_INDEX = 8;
constexpr uint32_t DEQ_SCALE2_INDEX = 9;
constexpr uint32_t QUANT_SCALE2_INDEX = 10;
constexpr uint32_t QUANT_OFFSET2_INDEX = 11;
constexpr uint32_t ANTIQUANT_SCALE_INDEX = 12;
constexpr uint32_t ANTIQUANT_OFFSET_INDEX = 13;

constexpr uint32_t INPUT_QKV_SHAPE_MIN_DIMS = 2;
constexpr uint32_t INPUT_QKV_SHAPE_MAX_DIMS = 4;

constexpr uint32_t ATTR_N_INDEX = 0;
constexpr uint32_t ATTR_SCALE_INDEX = 1;
constexpr uint32_t ATTR_PRE_TOKEN_INDEX = 2;
constexpr uint32_t ATTR_NEXT_TOKEN_INDEX = 3;
constexpr uint32_t ATTR_INPUT_LAYOUT_INDEX = 4;
constexpr uint32_t ATTR_NUM_KV_HEADS_INDEX = 5;

constexpr uint64_t EMPTY_KV_TILING_KEY = 20;
constexpr uint32_t LOOP_BEGIN_NUM = 0;
constexpr uint32_t SPARSE_MODE_NO_MASK = 0;
constexpr uint32_t SPARSE_MODE_ALL_MASK = 1;
constexpr uint32_t SPARSE_MODE_LEFT_UP = 2;
constexpr uint32_t SPARSE_MODE_RIGHT_DOWN = 3;
constexpr uint32_t SPARSE_MODE_BAND = 4;
constexpr uint32_t SPARSE_MODE_INT_MAX = 214748647;
constexpr uint32_t ATTR_SPARSE_MODE = 6;
constexpr uint32_t ATTR_INNER_PRECISE = 7;
constexpr uint32_t SPARSE_OPTIMIZE_ATTENTION_SIZE = 2048;
constexpr uint32_t PSE_SHIFT_DIM = 4;
constexpr uint32_t ATTENTION_MASK_DIM2 = 2;
constexpr uint32_t ATTENTION_MASK_DIM3 = 3;
constexpr uint32_t ATTENTION_MASK_DIM4 = 4;
// The current requirement is a multiple of 128, and to prevent cross block handling, the mm base is also set to 128.
constexpr int32_t BLOCK_SIZE_BASE = 128;
constexpr int32_t BLOCK_SIZE_MAX = 512;

constexpr uint32_t CVDIFF_S2_THRESHOLDS = 1;
constexpr uint32_t CVDIFF_SMALL_QS_THRESHOLDS = 16;
constexpr uint32_t CVDIFF_MM1RES_UB_SIZE = 16384; // 128 * 128
constexpr uint32_t CVDIFF_SOUTER_FACTOR_DEFAULT = 128;
constexpr uint32_t CVDIFF_SMALL_KV_THRESHOLDS = 1024;
constexpr uint32_t CVDIFF_SINNER_FACTOR_SMALL_KVS = 512;   // kv_s <= 512 scene sinner slice size
constexpr uint32_t CVDIFF_SINNER_FACTOR_DEFAULT = 1024;    // CV diff general scene sinner slice size
constexpr uint32_t CVDIFF_SINNER_FACTOR_SMALL_QS = 2048;   // q_s <= 16 scene sinner slice size

constexpr uint32_t SPLIT_DOUBLE_UB = 2;
constexpr uint32_t DSPLIT_THRESHOLDS_512 = 512;
constexpr uint64_t DSPLIT_S2_D_TILING_KEY = 400;
constexpr uint64_t DSPLIT_S2_TILING_KEY = 300;
constexpr uint32_t UB_ALIGN = 32;
constexpr uint64_t BENCHMARK_TILING_KEY = 1000000000000000000;
constexpr uint32_t THIRTY_ONE = 31;
constexpr uint32_t FROM_FUSED_FLAG = 71;
constexpr uint32_t CV_RATIO = 2U; // Vector : Cube
constexpr uint32_t MATMUL_NORM_MIN_SEQ = 128;
constexpr uint32_t MATMUL_NORM_MIN_HEADSIZE = 128;

constexpr uint32_t BLIMIT = 65536;
constexpr uint32_t NLIMIT = 256;  // n <= 256
constexpr uint32_t SLIMIT = 20971520;  // s、kvs <= 20MB
constexpr uint32_t DLIMIT = 512; // D <= 512


static const std::unordered_map<ge::DataType, string> g_strDataTypePfa = {
    {ge::DT_FLOAT, "DT_FLOAT"},
    {ge::DT_FLOAT16, "DT_FLOAT16"},
    {ge::DT_INT8, "DT_INT8"},
    {ge::DT_INT16, "DT_INT16"},
    {ge::DT_UINT16, "DT_UINT16"},
    {ge::DT_UINT8, "DT_UINT8"},
    {ge::DT_INT32, "DT_INT32"},
    {ge::DT_INT64, "DT_INT64"},
    {ge::DT_UINT32, "DT_UINT32"},
    {ge::DT_UINT64, "DT_UINT64"},
    {ge::DT_BOOL, "DT_BOOL"},
    {ge::DT_DOUBLE, "DT_DOUBLE"},
    {ge::DT_STRING, "DT_STRING"},
    {ge::DT_DUAL_SUB_INT8, "DT_DUAL_SUB_INT8"},
    {ge::DT_DUAL_SUB_UINT8, "DT_DUAL_SUB_UINT8V"},
    {ge::DT_COMPLEX64, "DT_COMPLEX64"},
    {ge::DT_COMPLEX128, "DT_COMPLEX128"},
    {ge::DT_QINT8, "DT_QINT8"},
    {ge::DT_QINT16, "DT_QINT16"},
    {ge::DT_QINT32, "DT_QINT32"},
    {ge::DT_QUINT8, "DT_QUINT8"},
    {ge::DT_QUINT16, "DT_QUINT16"},
    {ge::DT_RESOURCE, "DT_RESOURCE"},
    {ge::DT_STRING_REF, "DT_STRING_REF"},
    {ge::DT_DUAL, "DT_DUAL"},
    {ge::DT_VARIANT, "DT_VARIANT"},
    {ge::DT_BF16, "DT_BF16"},
    {ge::DT_UNDEFINED, "DT_UNDEFINED"},
};

static ge::DataType ValidPfaDataType(ge::DataType type)
{
    return (g_strDataTypePfa.find(type) == g_strDataTypePfa.end()) ? ge::DT_UNDEFINED : type;
}

void PromptFlashAttentionTiling::ConvertContextToQuantParams(gert::TilingContext* context,
    ContextParamsForPFATiling& contextKeyParams) {
    contextKeyParams.scaleValue = context->GetAttrs()->GetAttrPointer<float>(ATTR_SCALE_INDEX);
    contextKeyParams.antiquantScale = context->GetOptionalInputTensor(ANTIQUANT_SCALE_INDEX);
    contextKeyParams.antiquantOffset = context->GetOptionalInputTensor(ANTIQUANT_OFFSET_INDEX);
    contextKeyParams.deqScale1Shape = context->GetOptionalInputShape(DEQ_SCALE1_INDEX);
    contextKeyParams.scale1Shape = context->GetOptionalInputShape(QUANT_SCALE1_INDEX);
    contextKeyParams.deqScale2Shape = context->GetOptionalInputShape(DEQ_SCALE2_INDEX);
    contextKeyParams.scale2Shape = context->GetOptionalInputShape(QUANT_SCALE2_INDEX);
    contextKeyParams.offset2Shape = context->GetOptionalInputShape(QUANT_OFFSET2_INDEX);
    contextKeyParams.antiquantScaleShape = context->GetOptionalInputShape(ANTIQUANT_SCALE_INDEX);
    contextKeyParams.antiquantOffsetShape = context->GetOptionalInputShape(ANTIQUANT_OFFSET_INDEX);
    contextKeyParams.deqScaleType = (context->GetOptionalInputDesc(DEQ_SCALE1_INDEX) != nullptr) ?
        context->GetOptionalInputDesc(DEQ_SCALE1_INDEX)->GetDataType() : contextKeyParams.inputDataType;
    contextKeyParams.deqScale2Type = (context->GetOptionalInputDesc(DEQ_SCALE2_INDEX) != nullptr) ?
        context->GetOptionalInputDesc(DEQ_SCALE2_INDEX)->GetDataType() : contextKeyParams.inputDataType;

    contextKeyParams.quantScale2Type = (context->GetOptionalInputDesc(QUANT_SCALE2_INDEX) != nullptr) ?
        context->GetOptionalInputDesc(QUANT_SCALE2_INDEX)->GetDataType() : ge::DT_FLOAT;
    contextKeyParams.quantOffset2Type = (context->GetOptionalInputDesc(QUANT_OFFSET2_INDEX) != nullptr) ?
        context->GetOptionalInputDesc(QUANT_OFFSET2_INDEX)->GetDataType() : ge::DT_FLOAT;
}

bool PromptFlashAttentionTiling::CheckNonEmptyShapeExceptions(ContextParamsForPFATiling& contextKeyParams,
    const gert::StorageShape* shape, const std::string &sName) {
    OPS_ERR_IF(shape == nullptr,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "%s shape is null.", sName.c_str()),
        return false);
    OPS_ERR_IF(shape->GetStorageShape().GetShapeSize() == gert::Shape::kInvalidDimValue,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "Shape size of %s is overflow.", sName.c_str()),
        return false);
    return true;
}

void PromptFlashAttentionTiling::PromptFlashAttentionInitOutputSplit(int64_t totalSize,
    PromptFlashAttentionTilingData &tilingData) {
    PromptAttentionInitOutputParams *initParams = &tilingData.promptAttentionInitOutputParams;
    // Upward rounding, coreNum has been verified to be non-zero when obtained.
    uint32_t singleCoreSize = (totalSize + coreNum - 1) / (coreNum);

    if (outputType == ge::DT_INT8) {
        // 2：In the int8 scenario, when initializing, fill in 0 according to the half type,
        // requiring that the number of points allocated to each kernel must be even.
        singleCoreSize = (singleCoreSize + 1) / 2 * 2;
    }

    initParams->set_singleCoreSize(singleCoreSize);
    initParams->set_totalOutputSize(totalSize);
}

void PromptFlashAttentionTiling::SetEmptyTensor(ContextParamsForPFATiling& contextKeyParams, uint64_t& tilingKey,
    uint32_t& blockDimToBeSet, PromptFlashAttentionTilingData& tilingData) {
    tilingKey = EMPTY_KV_TILING_KEY;
    PromptFlashAttentionInitOutputSplit(contextKeyParams.outputShape->GetStorageShape().GetShapeSize(), tilingData);
    tilingData.promptAttentionInitOutputParams.set_needInit(1);

    blockDimToBeSet = ascendcPlatform.CalcTschBlockDim(coreNum, aicNum, coreNum);

    size_t* workspace = contextKeyParams.workspaceSize;
    const size_t sysWorkspaceSize = 16 * 1024 * 1024;  // minimum size required by workspace
    workspace[0] = sysWorkspaceSize;
}

bool PromptFlashAttentionTiling::CheckIODataType(ContextParamsForPFATiling& contextKeyParams) {
    outputType = contextKeyParams.outputDataType;
    inputType = contextKeyParams.inputDataType;

    std::vector<ge::DataType> allowedDtypes = {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT8};
    std::vector<uint32_t> dataTypeSizeArray = {FLOAT16SIZE, BFLOAT16SIZE, INT8SIZE};

    auto inputTypeCheck = std::find(allowedDtypes.begin(), allowedDtypes.end(), inputType);
    auto outputTypeCheck = std::find(allowedDtypes.begin(), allowedDtypes.end(), outputType);
    if (inputTypeCheck != allowedDtypes.end()){
        int inputTypeIndex = std::distance(allowedDtypes.begin(), inputTypeCheck);
        dataTypeSize = dataTypeSizeArray[inputTypeIndex];
    }
    if (outputTypeCheck != allowedDtypes.end()){
        int outputTypeIndex = std::distance(allowedDtypes.begin(), outputTypeCheck);
        outputDataTypeSize = dataTypeSizeArray[outputTypeIndex];
    }

    if (inputType != ge::DT_FLOAT16) {
        OPS_LOG_W(contextKeyParams.opName, "innerprecise will not take effect when input type is %s!",
            g_strDataTypePfa.at(ValidPfaDataType(inputType)).c_str());
    }
    OPS_ERR_IF((inputTypeCheck == allowedDtypes.end() || outputTypeCheck == allowedDtypes.end()),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "inputType(%s) and outputType(%s) should be DT_FLOAT16, DT_BF16, DT_INT8",
            g_strDataTypePfa.at(ValidPfaDataType(inputType)).c_str(), g_strDataTypePfa.at(ValidPfaDataType(outputType)).c_str()),
        return false);
    return true;
}

bool PromptFlashAttentionTiling::SetInputLayout(const char* layout) {
    if (layout == nullptr) {
        inputLayout = InputLayout::BSH;
        return true;
    }

    std::string layoutStr(layout);
    if (layoutStr == "" || layoutStr == "BSH") {
        inputLayout = InputLayout::BSH;
    } else if (layoutStr == "BSND") {
        inputLayout = InputLayout::BSND;
    } else if (layoutStr == "BNSD" || layoutStr == "BNSD_BSND") { // Reuse BNSD process for BNSD_BSND
        inputLayout = InputLayout::BNSD;
    } else {
        return false;
    }

    return true;
}

bool PromptFlashAttentionTiling::SetShape(ContextParamsForPFATiling& contextKeyParams,
    const gert::StorageShape* shape, int64_t& b, int64_t& n, int64_t& s, int64_t& d, int64_t& h) {
    if ((inputLayout == InputLayout::BNSD)){
        b = shape->GetStorageShape().GetDim(0);
        n = shape->GetStorageShape().GetDim(1);
        s = shape->GetStorageShape().GetDim(2);
        d = shape->GetStorageShape().GetDim(3);
        h = n * d;
    } else if ((inputLayout == InputLayout::BSH)){
        b = shape->GetStorageShape().GetDim(0);
        s = shape->GetStorageShape().GetDim(1);
        h = shape->GetStorageShape().GetDim(2);
        n = static_cast<int64_t>(*contextKeyParams.headsNumber);
        d = n > 0 ? h / n : 0;
    } else if ((inputLayout == InputLayout::BSND)){
        b = shape->GetStorageShape().GetDim(0);
        s = shape->GetStorageShape().GetDim(1);
        n = shape->GetStorageShape().GetDim(2);
        d = shape->GetStorageShape().GetDim(3);
        h = n * d;
    } else {
        return false;
    }
    return true;
}

bool PromptFlashAttentionTiling::GetAndCheckShape(ContextParamsForPFATiling& contextKeyParams,
    PFAShapeInfo& shapeInfo, const gert::StorageShape* shape, const std::string& sName) {
    OPS_ERR_IF((shape->GetStorageShape().GetDimNum() != 3) && (inputLayout == InputLayout::BSH),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "dim num of %s should = 3 when inputLayout is BSH,"
            "but dim num is %zu", sName.c_str(), shape->GetStorageShape().GetDimNum()), return false);
    OPS_ERR_IF((shape->GetStorageShape().GetDimNum() != 4) && (inputLayout != InputLayout::BSH),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "dim num of %s should = 4 when inputLayout is not BSH,"
            "but dim num is %zu", sName.c_str(), shape->GetStorageShape().GetDimNum()), return false);

    int64_t b = 0;
    int64_t n = 0;
    int64_t s = 0;
    int64_t d = 0;
    int64_t h = 0;
    if (!SetShape(contextKeyParams, shape, b, n, s, d, h)) {
        return false;
    }
    OPS_ERR_IF((b > BLIMIT || b <= 0), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
        "batch size of %s should be less than %u and > 0, but batch size = %ld", sName.c_str(), BLIMIT, b), return false);
    OPS_ERR_IF((h > DLIMIT * NLIMIT || h <= 0), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
        "h size of %s should be less than %u and > 0, but h = %ld", sName.c_str(), DLIMIT * NLIMIT, h), return false);
    OPS_ERR_IF((s <= 0), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
        "seq size of %s should > 0, but sequence size = %ld", sName.c_str(), s), return false);
    if (s > SLIMIT) {
        OPS_LOG_W(contextKeyParams.opName, "sequence size of %s should <= 20M, but seq = %ld", sName.c_str(), s);
    }
    if (inputLayout == InputLayout::BSH) {
        OPS_ERR_IF((d > DLIMIT || d <= 0), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "d size of %s should be less than %u and > 0, but d = %ld, and layout is BSH, d = h / headsNumber",
            sName.c_str(), DLIMIT, n), return false);
        OPS_ERR_IF((n > NLIMIT || n <= 0), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "n size of %s should be less than %u and > 0, but n = %ld, and layout is BSH, n = headsNumber",
            sName.c_str(), NLIMIT, n), return false);
    } else {
        OPS_ERR_IF((n > NLIMIT || n <= 0), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "n size of %s should be less than %u and > 0, but n = %ld.", sName.c_str(), NLIMIT, n), return false);
        OPS_ERR_IF((d > DLIMIT || d <= 0), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "d size of %s should be less than %u and > 0, but d = %ld.", sName.c_str(), DLIMIT, d), return false);
    }
    if (((inputLayout == InputLayout::BSH) || (inputLayout == InputLayout::BSND)) && (h > 65535)) {
        OPS_LOG_W(contextKeyParams.opName, "h(%ld) size of %s should be less than 65535, "
            "which may cause precision problem! Please use BNSD or BNSD_BSND instead.", h, sName.c_str());
    }
    shapeInfo.b = static_cast<uint32_t>(b);
    shapeInfo.n = static_cast<uint32_t>(n);
    shapeInfo.s = static_cast<uint32_t>(s);
    shapeInfo.d = static_cast<uint32_t>(d);
    shapeInfo.h = static_cast<uint32_t>(h);
    return true;
}

bool PromptFlashAttentionTiling::CheckQueryOutParamsConsistency(ContextParamsForPFATiling& contextKeyParams,
    const gert::StorageShape* queryShape, const gert::StorageShape* outShape) {
    const size_t queryDimNum = queryShape->GetStorageShape().GetDimNum();
    const size_t outDimNum = outShape->GetStorageShape().GetDimNum();
    int64_t tmpqueryDim = 0;
    int64_t outDim = 0;
    std::string layoutStr(contextKeyParams.layout);

    OPS_ERR_IF(queryDimNum != outDimNum,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "tensor query shape dimNum(%zu) must be consistent with tensor output shape dimNum(%zu)!",
            queryDimNum, outDimNum),
        return false);
    OPS_ERR_IF((queryDimNum < INPUT_QKV_SHAPE_MIN_DIMS) || (queryDimNum > INPUT_QKV_SHAPE_MAX_DIMS),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "tensor query shape dimNum(%zu) is invalid! Only support range [%u, %u]", queryDimNum,
            INPUT_QKV_SHAPE_MIN_DIMS, INPUT_QKV_SHAPE_MAX_DIMS),
        return false);

    for (uint32_t i = 0; i < queryDimNum; ++i) {
        if (layoutStr == "BNSD_BSND") {
            if (i == 1) { // query:N, output:S
                tmpqueryDim = queryShape->GetStorageShape().GetDim(i);
                outDim = outShape->GetStorageShape().GetDim(i + 1);
            } else if (i == 2) {
                tmpqueryDim = queryShape->GetStorageShape().GetDim(i);
                outDim = outShape->GetStorageShape().GetDim(i - 1);
            }
        } else {
            tmpqueryDim = queryShape->GetStorageShape().GetDim(i);
            outDim = outShape->GetStorageShape().GetDim(i);
        }
        OPS_ERR_IF(tmpqueryDim != outDim, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "tensor query shape (%ld) do not equal to tensor output shape(%ld) in dim %u for %s",
            tmpqueryDim, outDim, i, layoutStr.c_str()),
            return false);
    }
    return true;
}

bool PromptFlashAttentionTiling::CheckKVDataType(ContextParamsForPFATiling& contextKeyParams) {
    ge::DataType keyDataType = contextKeyParams.kDataType;
    ge::DataType valueDataType = contextKeyParams.vDataType;

    std::vector<ge::DataType> allowedDtypes = {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT8};

    auto keyTypeCheck = std::find(allowedDtypes.begin(), allowedDtypes.end(), keyDataType);

    OPS_ERR_IF((keyDataType != valueDataType), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "DataType of key(%s) not equal datatype of value(%s)",
            g_strDataTypePfa.at(ValidPfaDataType(contextKeyParams.kDataType)).c_str(),
            g_strDataTypePfa.at(ValidPfaDataType(contextKeyParams.vDataType)).c_str()),
        return false);
    OPS_ERR_IF((keyTypeCheck == allowedDtypes.end()), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
         "DataType of key(%s) should be DT_FLOAT16, DT_BF16, DT_INT8",
            g_strDataTypePfa.at(ValidPfaDataType(contextKeyParams.kDataType)).c_str()),
        return false);
    return true;
}

bool PromptFlashAttentionTiling::CheckKeyValueParamsConsistency(ContextParamsForPFATiling& contextKeyParams,
    PFAShapeInfo& keyShapeInfo, PFAShapeInfo& valueShapeInfo,
    const gert::StorageShape* keyShape, const gert::StorageShape* valueShape) {
    if (enableTensorList) {
        return true;
    }
    const size_t keyDimNum = keyShape->GetStorageShape().GetDimNum();
    const size_t valueDimNum = valueShape->GetStorageShape().GetDimNum();
    OPS_ERR_IF(keyDimNum != valueDimNum, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
        "tensor key shape dimNum(%zu) must be consistent with tensor value shape dimNum(%zu)!", keyDimNum, valueDimNum),
        return false);
    OPS_ERR_IF((keyDimNum < INPUT_QKV_SHAPE_MIN_DIMS) || (keyDimNum > INPUT_QKV_SHAPE_MAX_DIMS),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "tensor key shape dimNum(%zu) is invalid! Only support range [%u, %u]",
            keyDimNum, INPUT_QKV_SHAPE_MIN_DIMS, INPUT_QKV_SHAPE_MAX_DIMS),
        return false);
    for (uint32_t i = 0; i < keyDimNum; ++i) {
        int64_t tmpKeyDim = keyShape->GetStorageShape().GetDim(i);
        int64_t tmpValueDim = valueShape->GetStorageShape().GetDim(i);
        OPS_ERR_IF(tmpKeyDim != tmpValueDim, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "tensor key shape (%ld) do not equal to tensor value shape(%ld) in dim %u", tmpKeyDim, tmpValueDim, i),
            return false);
    }
    return true;
}

bool PromptFlashAttentionTiling::CheckInputDimAndHeadNum(ContextParamsForPFATiling& contextKeyParams,
    const uint32_t nQAttr, const uint32_t nKVAttr) {
    uint32_t nQ = nQAttr;
    uint32_t nKV = nKVAttr;
    if (nKVAttr == 0U) { // Detected that nKVAttr is the default value, which means that the customer did not pass in.
        nKV = nQAttr;
    }

    const gert::StorageShape* queryShape = contextKeyParams.queryInputShape;
    const gert::StorageShape* keyShape = contextKeyParams.keyInputShape;
    const gert::StorageShape* valueShape = contextKeyParams.valueInputShape;
    uint32_t queryShapeHeadNum = nQ;
    uint32_t keyShapeHeadNum = nKV;
    uint32_t valueShapeHeadNum = nKV;
    const size_t queryDim = queryShape->GetStorageShape().GetDimNum();
    const size_t keyDim = keyShape->GetStorageShape().GetDimNum();
    const size_t valueDim = valueShape->GetStorageShape().GetDimNum();
    const size_t nIdx = (inputLayout == InputLayout::BNSD) ? 1U : 2U; // BNSD: 1; BSND:2

    if (((inputLayout == InputLayout::BNSD) || (inputLayout == InputLayout::BSND)) && (!enablePA)) {
        if ((queryDim == 4) && (keyDim == 4) && (valueDim == 4)) { // dim num: 4
            queryShapeHeadNum = queryShape->GetStorageShape().GetDim(nIdx);
            keyShapeHeadNum = keyShape->GetStorageShape().GetDim(nIdx);
            valueShapeHeadNum = valueShape->GetStorageShape().GetDim(nIdx);
        } else {
            OPS_LOG_E(contextKeyParams.opName, "input dim of q(%zu), k(%zu), v(%zu) must be 4 for BNSD or BSND format!",
                queryDim, keyDim, valueDim);
            return false;
        }
    }

    OPS_ERR_IF(nQ > 256U, // The maximum limit for head is 256.
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "numHeads(%u) should not be more than 256!", nQ),
        return false);
    OPS_ERR_IF(queryShapeHeadNum != nQ,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "numHeads(%u) in query shape must be equal to numHeads(%u) in attr!", queryShapeHeadNum, nQ),
        return false);
    OPS_ERR_IF(keyShapeHeadNum != nKV,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "numHeads(%u) in key shape do not match numKeyValueHeads(%u) in attr!", keyShapeHeadNum, nKV),
        return false);
    OPS_ERR_IF(valueShapeHeadNum != nKV,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "numHeads(%u) in value shape do not match numKeyValueHeads(%u) in attr!", valueShapeHeadNum, nKV),
        return false);
    return true;
}

bool PromptFlashAttentionTiling::SetAndCheckHeadNumRatio(ContextParamsForPFATiling& contextKeyParams,
    PromptFlashAttentionTilingData& tilingData) {
    const int32_t nQ = *contextKeyParams.headsNumber;
    const int32_t nKV = *contextKeyParams.numKeyValueHeads;

    if ((nQ < 0) || (nKV < 0)) {
        OPS_LOG_E(contextKeyParams.opName, "numHeads(%d) or numKeyValueHeads(%d) is negative!", nQ, nKV);
        return false;
    }

    if (!CheckInputDimAndHeadNum(contextKeyParams, nQ, nKV)) {
        return false;
    }

    if (nKV == 0) { // Detected that nKV is the default value, which means that the customer did not pass in.
        tilingData.promptAttentionBaseParams.set_headNumRatio(1);
        return true;
    }

    if (nQ % nKV != 0) {
        OPS_LOG_E(contextKeyParams.opName, "numHeads(%d) must be divisible by numKeyValueHeads(%d)!", nQ, nKV);
        return false;
    } else {
        if (nQ / nKV > 64) {   // G cannot be greater than 64.
            OPS_LOG_E(contextKeyParams.opName, "numHeads / numKeyValueHeads = %d, cannot be larger than 64", nQ / nKV);
            return false;
        }
        tilingData.promptAttentionBaseParams.set_headNumRatio(nQ / nKV);
        return true;
    }
}

bool PromptFlashAttentionTiling::CheckPostQuantShape(const ContextParamsForPFATiling& contextKeyParams, uint32_t quantD,
    const gert::StorageShape* quantOffset2Shape, const ge::DataType quantScale2Type, int64_t quantScale2ShapeSize, uint32_t h) const {
    // Cross characteristic verification: postquant per-channel does not support leftpadding, ring attention, and D non 32B alignment.
    OPS_ERR_IF((enableLeftPadding && quantScale2ShapeSize != 1), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
        "post quant per-channel do not support left padding."),
        return false);
    OPS_ERR_IF((contextKeyParams.isSoftMaxLseEnable && quantScale2ShapeSize != 1),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "post quant per-channel do not support ring attention."),
        return false);
    OPS_ERR_IF((quantD % BYTE_BLOCK > 0 && quantScale2ShapeSize != 1), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "post quant per-channel do not support D(%u) non-32-byte aligned.", quantD),
        return false);
    // dtype verification
    OPS_ERR_IF((quantScale2Type != ge::DT_BF16) && (quantScale2Type != ge::DT_FLOAT) && (quantScale2Type != ge::DT_FLOAT16),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "post quant scale dtype(%s) only support bf16, fp16 and fp32.",
            g_strDataTypePfa.at(ValidPfaDataType(quantScale2Type)).c_str()),
        return false);
    OPS_ERR_IF((quantOffset2Shape != nullptr) && (quantScale2Type != contextKeyParams.quantOffset2Type),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "post quant scale dtype(%s) and offset dtype(%s) must be consistent.",
            g_strDataTypePfa.at(ValidPfaDataType(quantScale2Type)).c_str(),
            g_strDataTypePfa.at(ValidPfaDataType(contextKeyParams.quantOffset2Type)).c_str()),
        return false);
    OPS_ERR_IF((inputType != ge::DT_BF16) && (quantScale2Type == ge::DT_BF16),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "post quant scale and offset support bf16 only if input dtype(%s) is bf16.",
            g_strDataTypePfa.at(ValidPfaDataType(inputType)).c_str()),
        return false);
    OPS_ERR_IF((inputType != ge::DT_FLOAT16) && (quantScale2Type == ge::DT_FLOAT16),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "post quant scale and offset support fp16 only if input dtype(%s) is fp16.",
            g_strDataTypePfa.at(ValidPfaDataType(inputType)).c_str()),
        return false);
    // shape verification
    if (quantOffset2Shape != nullptr) {
        int64_t quantOffset2ShapeSize = quantOffset2Shape->GetStorageShape().GetShapeSize();
        OPS_ERR_IF(quantScale2ShapeSize != quantOffset2ShapeSize, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "quant_scale2 dimension multiply result(%ld) do not equal quant_offset2 dimension multiply result(%ld).",
            quantScale2ShapeSize, quantOffset2ShapeSize),
            return false);
    }
    OPS_ERR_IF((quantScale2ShapeSize != 1) && (quantScale2ShapeSize != h),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "post quant scale2/offset2 dimension multiply result only support 1 and H(%u), now is (%ld)."
            "Maybe the shape of scale2/offset2 do not match that of query, or D is not 32 Byte aligned, "
            "which post quant per-channel do not support.", h, quantScale2ShapeSize),
        return false);
    return true;
}

bool PromptFlashAttentionTiling::CheckPostQuantParams(const ContextParamsForPFATiling& contextKeyParams, uint32_t h,
    uint32_t n) const {
    const gert::StorageShape* quantScale2Shape = contextKeyParams.scale2Shape;
    const gert::StorageShape* quantOffset2Shape = contextKeyParams.offset2Shape;
    const ge::DataType quantScale2Type = contextKeyParams.quantScale2Type;
    int64_t quantScale2ShapeSize = 0;
    uint32_t quantD = 0;
    uint32_t queryD = h / n;

    if (outputType == ge::DT_INT8) {
        // Basic verification: quantScale2 must be inputted and not an empty tensor
        OPS_ERR_IF(quantScale2Shape == nullptr, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "post quant scale is nullptr when output type is int8."),
            return false);
        quantScale2ShapeSize = quantScale2Shape->GetStorageShape().GetShapeSize();
        quantD = quantScale2ShapeSize / n;
        OPS_ERR_IF(quantScale2ShapeSize == 0, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "quant_scale2 is empty tensor when output type is int8."),
            return false);

        // altert unsupported situation(post quant per-tensor + BF16 + BSH + D unalign)
        if ((contextKeyParams.inputDataType == ge::DT_BF16) && (quantScale2ShapeSize == 1) &&
            (inputLayout == InputLayout::BSH) && (queryD % BYTE_BLOCK != 0)) {
            OPS_LOG_W(contextKeyParams.opName,
                "post quant per-tensor doesn't support D unaligned(%u), when qkv is bf16 and layout is BSH.", queryD);
        }
        OPS_ERR_IF(!CheckPostQuantShape(contextKeyParams, quantD, quantOffset2Shape, quantScale2Type, quantScale2ShapeSize, h),
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "post quant params check failed!"),
            return false);
    }
    return true;
}


bool PromptFlashAttentionTiling::CheckAntiquantScale(ContextParamsForPFATiling& contextKeyParams,
    const gert::StorageShape* antiquantScaleShape, const uint32_t n, const uint32_t d, const uint32_t h) {
    size_t antiquantScaleDimNum = antiquantScaleShape->GetStorageShape().GetDimNum();
    if (inputLayout == InputLayout::BNSD) {
        OPS_ERR_IF(antiquantScaleDimNum != 4, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "antiquant scale dim num[%zu] should be 4 if layout is BNSD!", antiquantScaleDimNum),
            return false);
        OPS_ERR_IF(antiquantScaleShape->GetStorageShape().GetDim(0) != 2 ||
            antiquantScaleShape->GetStorageShape().GetDim(1) != n ||
            antiquantScaleShape->GetStorageShape().GetDim(2) != 1 ||
            antiquantScaleShape->GetStorageShape().GetDim(3) != d,
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "antiquant scale dim [%ld, %ld, %ld, %ld] is wrong!",
                antiquantScaleShape->GetStorageShape().GetDim(0), antiquantScaleShape->GetStorageShape().GetDim(1),
                antiquantScaleShape->GetStorageShape().GetDim(2), antiquantScaleShape->GetStorageShape().GetDim(3)),
            return false);
    } else if ((inputLayout == InputLayout::BSH)) {
        OPS_ERR_IF(antiquantScaleDimNum != 2, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "antiquant scale dim num[%zu] should be 2 if layout is BSH!", antiquantScaleDimNum),
            return false);
        OPS_ERR_IF(antiquantScaleShape->GetStorageShape().GetDim(0) != 2 ||
            antiquantScaleShape->GetStorageShape().GetDim(1) != h, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "antiquant scale dim [%ld, %ld] is wrong!",
                antiquantScaleShape->GetStorageShape().GetDim(0), antiquantScaleShape->GetStorageShape().GetDim(1)),
            return false);
    } else if (inputLayout == InputLayout::BSND) {
        OPS_ERR_IF(antiquantScaleDimNum != 3, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "antiquant scale dim num[%zu] should be 3 if layout is BSND!", antiquantScaleDimNum),
            return false);
        OPS_ERR_IF(antiquantScaleShape->GetStorageShape().GetDim(0) != 2 ||
            antiquantScaleShape->GetStorageShape().GetDim(1) != n ||
            antiquantScaleShape->GetStorageShape().GetDim(2) != d,
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "antiquant scale dim [%ld, %ld, %ld] is wrong!", antiquantScaleShape->GetStorageShape().GetDim(0),
                antiquantScaleShape->GetStorageShape().GetDim(1), antiquantScaleShape->GetStorageShape().GetDim(2)),
            return false);
    }
    return true;
}

bool PromptFlashAttentionTiling::CheckAntiquantOffset(ContextParamsForPFATiling& contextKeyParams,
    const gert::StorageShape* antiquantOffsetShape, const uint32_t n, const uint32_t d, const uint32_t h) {
    bool antiquantOffsetCheck = antiquantOffsetShape != nullptr;
    if (inputLayout == InputLayout::BNSD) {
        OPS_ERR_IF(antiquantOffsetCheck && antiquantOffsetShape->GetStorageShape().GetDimNum() != 4,
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "antiquant offset dim num[%zu] should be 4 if layout is BNSD!",
            antiquantOffsetShape->GetStorageShape().GetDimNum()),
            return false);
        OPS_ERR_IF(antiquantOffsetCheck && (antiquantOffsetShape->GetStorageShape().GetDim(0) != 2 ||
            antiquantOffsetShape->GetStorageShape().GetDim(1) != n ||
            antiquantOffsetShape->GetStorageShape().GetDim(2) != 1 ||
            antiquantOffsetShape->GetStorageShape().GetDim(3) != d),
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "antiquant offset dim [%ld, %ld, %ld, %ld] is wrong!",
                antiquantOffsetShape->GetStorageShape().GetDim(0), antiquantOffsetShape->GetStorageShape().GetDim(1),
                antiquantOffsetShape->GetStorageShape().GetDim(2), antiquantOffsetShape->GetStorageShape().GetDim(3)),
            return false);
    } else if ((inputLayout == InputLayout::BSH)) {
        OPS_ERR_IF(antiquantOffsetCheck && antiquantOffsetShape->GetStorageShape().GetDimNum() != 2,
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "antiquant offset dim num[%zu] should be 2 if layout is BSH!",
            antiquantOffsetShape->GetStorageShape().GetDimNum()),
            return false);
        OPS_ERR_IF(antiquantOffsetCheck && (antiquantOffsetShape->GetStorageShape().GetDim(0) != 2 ||
            antiquantOffsetShape->GetStorageShape().GetDim(1) != h), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "antiquant offset dim [%ld, %ld] is wrong!", antiquantOffsetShape->GetStorageShape().GetDim(0),
                antiquantOffsetShape->GetStorageShape().GetDim(1)),
            return false);
    } else if (inputLayout == InputLayout::BSND) {
        OPS_ERR_IF(antiquantOffsetCheck && antiquantOffsetShape->GetStorageShape().GetDimNum() != 3,
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "antiquant offset dim num[%zu] should be 3 if layout is BSND!",
                antiquantOffsetShape->GetStorageShape().GetDimNum()),
            return false);
        OPS_ERR_IF(antiquantOffsetCheck && (antiquantOffsetShape->GetStorageShape().GetDim(0) != 2 ||
            antiquantOffsetShape->GetStorageShape().GetDim(1) != n ||
            antiquantOffsetShape->GetStorageShape().GetDim(2) != d),
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "antiquant offset dim [%ld, %ld, %ld] is wrong!", antiquantOffsetShape->GetStorageShape().GetDim(0),
                antiquantOffsetShape->GetStorageShape().GetDim(1), antiquantOffsetShape->GetStorageShape().GetDim(2)),
            return false);
    }
    return true;
}

bool PromptFlashAttentionTiling::CheckAntiquantParamsShape(ContextParamsForPFATiling& contextKeyParams,
    const uint32_t n, const uint32_t d, const uint32_t h, PromptFlashAttentionTilingData& tilingData) {
    const gert::StorageShape* antiquantScaleShape = contextKeyParams.antiquantScaleShape;
    const gert::StorageShape* antiquantOffsetShape = contextKeyParams.antiquantOffsetShape;
    OPS_ERR_IF(contextKeyParams.antiquantScale == nullptr || antiquantScaleShape == nullptr,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "antiquant scale is nullptr"),
        return false);
    bool antiquantOffsetCheck = antiquantOffsetShape != nullptr;
    size_t antiquantScaleDimNum = antiquantScaleShape->GetStorageShape().GetDimNum();

    tilingData.promptAttentionBaseParams.set_isAntiPerchannel(1);
    if (antiquantScaleDimNum == 1) {
        tilingData.promptAttentionBaseParams.set_isAntiPerchannel(0);
        OPS_ERR_IF(antiquantScaleShape->GetStorageShape().GetDim(0) != 2, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "antiquant scale dim[0] = %ld, but it should be 2 under Per-Tensor mode!",
            antiquantScaleShape->GetStorageShape().GetDim(0)),
            return false);
        OPS_ERR_IF(antiquantOffsetCheck && antiquantOffsetShape->GetStorageShape().GetDim(0) != 2,
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "antiquant offset dim[0] = %ld, but it should be 2 under Per-Tensor mode!",
                antiquantOffsetShape->GetStorageShape().GetDim(0)),
            return false);
    } else if (!CheckAntiquantScale(contextKeyParams, antiquantScaleShape, n, d, h)){
        return false;
    } else if (!CheckAntiquantOffset(contextKeyParams, antiquantOffsetShape, n, d, h)){
        return false;
    }

    return true;
}

bool PromptFlashAttentionTiling::GetAndCheckPrefixShape(ContextParamsForPFATiling& contextKeyParams,
    PFAShapeInfo& queryShapeInfo, PFAShapeInfo& prefixShapeInfo, const gert::StorageShape* queryShape,
    PromptFlashAttentionTilingData& tilingData) {
    int64_t prefixSeqInnerSize = 0;
    int64_t bPrefix = 0U;
    int64_t nPrefix = 0U;
    int64_t dPrefix = 0U;
    int64_t hPrefix = 0U;

    if (!SetShape(contextKeyParams, contextKeyParams.queryInputShape, bPrefix, nPrefix, prefixSeqInnerSize, dPrefix, hPrefix)) {
        return false;
    }
    OPS_ERR_IF((bPrefix != 1),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "prefix batch num(%ld) only support 1!", bPrefix),
        return false);
    if (inputLayout == InputLayout::BSH) {
        OPS_ERR_IF((hPrefix != queryShapeInfo.h / tilingData.promptAttentionBaseParams.get_headNumRatio()),
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "prefix H(%ld) should be same with KV H(%d)!",
                hPrefix, queryShapeInfo.h / tilingData.promptAttentionBaseParams.get_headNumRatio()),
            return false);
    } else {
        OPS_ERR_IF((nPrefix != queryShapeInfo.n / tilingData.promptAttentionBaseParams.get_headNumRatio()) ||
            (dPrefix != queryShapeInfo.h / queryShapeInfo.n), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "prefix N(%ld) and D(%ld) should be same with KV N(%d) and D(%u)!", nPrefix, dPrefix,
                queryShapeInfo.n / tilingData.promptAttentionBaseParams.get_headNumRatio(), queryShapeInfo.h / queryShapeInfo.n),
            return false);
    }
    prefixShapeInfo.b = static_cast<uint32_t>(bPrefix);
    prefixShapeInfo.n = static_cast<uint32_t>(nPrefix);
    prefixShapeInfo.s = static_cast<uint32_t>(prefixSeqInnerSize);
    prefixShapeInfo.d = static_cast<uint32_t>(dPrefix);
    prefixShapeInfo.h = static_cast<uint32_t>(hPrefix);
    return true;
}

bool PromptFlashAttentionTiling::CheckKeyValuePrefixConsistency(ContextParamsForPFATiling& contextKeyParams,
    const gert::StorageShape* keyShape) {
    size_t prefixKeyDim = contextKeyParams.keySharedPrefix->GetStorageShape().GetDimNum();
    size_t prefixValueDim = contextKeyParams.valueSharedPrefix->GetStorageShape().GetDimNum();
    size_t KVDim = keyShape->GetStorageShape().GetDimNum();
    OPS_ERR_IF(((prefixKeyDim != KVDim) || (prefixKeyDim != prefixValueDim)),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "dim num of key_shared_prefix and value_shared_prefix should be same with KV, "
            "but key_shared_prefix dim(%zu), value_shared_prefix dim(%zu), KV dim(%zu)!", prefixKeyDim, prefixValueDim, KVDim),
        return false);
    for (uint32_t i = 0; i < prefixKeyDim; i++) {
        int64_t tmpPrefixKeyDim = contextKeyParams.keySharedPrefix->GetStorageShape().GetDim(i);
        int64_t tmpPrefixValueDim = contextKeyParams.valueSharedPrefix->GetStorageShape().GetDim(i);
        OPS_ERR_IF(((tmpPrefixKeyDim == 0) || (tmpPrefixValueDim == 0)), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "key_shared_prefix and value_shared_prefix not support empty tensor,"
            "but key_shared_prefix[%u]:%ld, value_shared_prefix[%u]:%ld!", i, tmpPrefixKeyDim, i, tmpPrefixValueDim),
            return false);
        OPS_ERR_IF(((tmpPrefixKeyDim != tmpPrefixValueDim)),
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "shape of key_shared_prefix should be same with value_shared_prefix,"
                "but key_shared_prefix[%u]:%ld, value_shared_prefix[%u]:%ld!", i, tmpPrefixKeyDim, i, tmpPrefixValueDim),
            return false);
    }
    return true;
}

bool PromptFlashAttentionTiling::CheckActSharedPrefix(ContextParamsForPFATiling& contextKeyParams,
    const uint32_t sPrefix, const uint32_t sKV) {
    size_t prefixDimNum = contextKeyParams.actualSharedPrefixLen->GetStorageShape().GetDimNum();
    OPS_ERR_IF((prefixDimNum != 1), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
        "actualSharedPrefixLen dim num(%zu) should be 1!", prefixDimNum),
        return false);
    int64_t prefixShapeSize = contextKeyParams.actualSharedPrefixLen->GetStorageShape().GetShapeSize();
    OPS_ERR_IF((prefixShapeSize != 1), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
        "actualSharedPrefixLen length(%ld) should be 1!", prefixShapeSize),
        return false);
    OPS_ERR_IF((contextKeyParams.actualSharedPrefixLen->GetData<int64_t>() == nullptr),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "input actualSharedPrefixLen GetData is nullptr!"),
        return false);
    actualSharedPrefixLen = static_cast<uint32_t>(contextKeyParams.actualSharedPrefixLen->GetData<int64_t>()[0]);
    OPS_ERR_IF((actualSharedPrefixLen > sPrefix), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
        "actualSharedPrefixLen(%u) must be in range[0, %u]!", actualSharedPrefixLen, sPrefix),
        return false);

    if (actualSharedPrefixLen + sKV > SLIMIT) {
        OPS_LOG_W(contextKeyParams.opName,
            "Seq size of actualSharedPrefixLen(%u) + kv_s(%u) should <= 20m", actualSharedPrefixLen, sKV);
    }
    return true;
}

bool PromptFlashAttentionTiling::CheckPAKeyShape(ContextParamsForPFATiling& contextKeyParams, int64_t& keyDim1,
    PFAShapeInfo& queryShapeInfo, const int32_t* blockSize, int64_t blockNumValid, int32_t headNumRatio) {
    const gert::StorageShape* keyShape = contextKeyParams.keyInputShape;
    size_t keyDim = keyShape->GetStorageShape().GetDimNum();
    int64_t keyDim2 = keyShape->GetStorageShape().GetDim(1);
    int64_t keyDim3 = keyShape->GetStorageShape().GetDim(2);
    int64_t keyDim4 = 0;
    int64_t tempBlockSize = keyDim2;
    int64_t tempH = keyDim3;
    int64_t tempN = 0;
    int64_t tempD = 0;

    std::string layoutStr(contextKeyParams.layout);
    if (inputLayout == InputLayout::BNSD) {
        OPS_ERR_IF(((keyDim != 3) && (keyDim != 4)), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "the layout of query is %s, key and value layout should be [>=%ld, %d, %u] or [>=%ld, %u, %d, %u] when PA enable",
                layoutStr.c_str(), blockNumValid, *blockSize, queryShapeInfo.h, blockNumValid, queryShapeInfo.n,
                *blockSize, (queryShapeInfo.h / queryShapeInfo.n)),
            return false);
    } else if (inputLayout == InputLayout::BSH || inputLayout == InputLayout::BSND) {
        OPS_ERR_IF(keyDim != 3, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "the layout of query is %s, key and value layout should be [>=%ld, %d, %u] when PA enable",
                layoutStr.c_str(), blockNumValid, *blockSize, queryShapeInfo.h),
            return false);
    }
    if (keyDim == 3) {  // dim num: 3
        PAlayoutType = 1;  // If it is three-dimensional, PAlayoutType = 1
        OPS_ERR_IF(((tempBlockSize != *blockSize) || (tempH * headNumRatio != queryShapeInfo.h)),
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "the dim of key [%ld, %ld, %ld] is wrong, which should be [>=%ld, %d, %d] when PA enable", keyDim1,
                keyDim2, keyDim3, blockNumValid, *blockSize, queryShapeInfo.h / headNumRatio),
            return false);
        // In the BSH input of the PA scenario, it is required that the h of the KV matrix does not exceed 65535.
        // The dim and dim3 of the K/V have already been verified to be equal, so only the K matrix is verified here.
        OPS_ERR_IF(keyDim3 > 65535, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "layout of key/value is BSH, the h of key/value %ld should not > 65535 when PA enable", keyDim3),
            return false);
    } else {
        keyDim4 = keyShape->GetStorageShape().GetDim(3);  // 3: The third dimension.
        tempN = keyDim2;
        tempBlockSize = keyDim3;
        tempD = keyDim4;
        PAlayoutType = 0;  // If it is four-dimensional, PAlayoutType = 0
        OPS_ERR_IF(((tempN * headNumRatio != queryShapeInfo.n) || (tempBlockSize != *blockSize) ||
            (tempD != (queryShapeInfo.h / queryShapeInfo.n))), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "the dim of key [%ld, %ld, %ld, %ld] is wrong, which should be [>=%ld, %d, %d, %u] when PA enable",
                keyDim1, keyDim2, keyDim3, keyDim4, blockNumValid, queryShapeInfo.n / headNumRatio, *blockSize,
                (queryShapeInfo.h / queryShapeInfo.n)),
            return false);
    }
    return true;
}

bool PromptFlashAttentionTiling::CheckBlockTableShape(ContextParamsForPFATiling& contextKeyParams,
    PFAShapeInfo& queryShapeInfo, const int32_t* blockSize, const gert::StorageShape* blockTableShape,
    PromptFlashAttentionTilingData& tilingData) {
    const gert::Tensor* actSeqLenKV = contextKeyParams.actualSeqenceLengthKV;
    int32_t actualSeqKVPerBatch = 0;
    int32_t blockNumPerBatch = 0;
    int64_t blockNumValid = 0;
    int32_t maxBlockNumPerBatch = 0;
    for (uint32_t i = 0; i < queryShapeInfo.b; i++) {
        actualSeqKVPerBatch = (actSeqLenKV->GetShapeSize() > 1) ? static_cast<int32_t>(actSeqLenKV->GetData<int64_t>()[i]) :
            static_cast<int32_t>(actSeqLenKV->GetData<int64_t>()[0]);
        blockNumPerBatch = (actualSeqKVPerBatch + *blockSize - 1) / *blockSize;
        blockNumValid += blockNumPerBatch;
        if (blockNumPerBatch > maxBlockNumPerBatch) {
            maxBlockNumPerBatch = blockNumPerBatch;
        }
    }

    int64_t keyDim1 = contextKeyParams.keyInputShape->GetStorageShape().GetDim(0);  // block_num_sum
    int32_t headNumRatio = static_cast<int32_t>(tilingData.promptAttentionBaseParams.get_headNumRatio());
    if (!CheckPAKeyShape(contextKeyParams, keyDim1, queryShapeInfo, blockSize, blockNumValid, headNumRatio)) {
        return false;
    }
    // check blockTable Shape
    size_t blockTableDim = blockTableShape->GetStorageShape().GetDimNum();
    int64_t blockTableDim1 = blockTableShape->GetStorageShape().GetDim(0);
    OPS_ERR_IF(blockTableDim != 2,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "the dim of block table must be 2 when PA enable"),
        return false);

    OPS_ERR_IF(((blockTableDim1 != queryShapeInfo.b) || (blockTableDim2 < maxBlockNumPerBatch)),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "block table shape should be [%u, >=%d], now is [%ld, %d] when PA enable",
            queryShapeInfo.b, maxBlockNumPerBatch, blockTableDim1, blockTableDim2),
        return false);

    OPS_ERR_IF((keyDim1 < blockNumValid), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
        "the first dim of key(%ld) should not less than valid block num(%ld) when PA enable", keyDim1, blockNumValid),
        return false);

    PABlockNumSum = keyDim1;
    S2 = maxBlockNumPerBatch * (*blockSize);
    if (S2 > SLIMIT) {
        OPS_LOG_W(contextKeyParams.opName,
            "seq should <= 20m, but kv seq = %u when PA enable", S2);
    }
    return true;
}

bool PromptFlashAttentionTiling::CheckMaskShape(ContextParamsForPFATiling& contextKeyParams, const int32_t* sparseMode,
    int64_t& attenMaskBatch, int64_t& attenMaskS1, int64_t& attenMaskS2, bool& checkMask, const uint32_t sQ,
    const uint32_t sK, const uint32_t batchSize) {
    const gert::StorageShape* attenMaskShape = contextKeyParams.attentionMaskShape;
    size_t attenMaskDim = attenMaskShape->GetStorageShape().GetDimNum();
    int64_t attenMaskN = 1U;
    if (attenMaskDim == ATTENTION_MASK_DIM2) {
        attenMaskS1 = attenMaskShape->GetStorageShape().GetDim(0);
        attenMaskS2 = attenMaskShape->GetStorageShape().GetDim(1);
    } else if (attenMaskDim == ATTENTION_MASK_DIM3) {
        attenMaskBatch = attenMaskShape->GetStorageShape().GetDim(0);
        attenMaskS1 = attenMaskShape->GetStorageShape().GetDim(1);
        attenMaskS2 = attenMaskShape->GetStorageShape().GetDim(2);  // 2: When the dim is 3, the second dimension is S2.
    } else if (attenMaskDim == ATTENTION_MASK_DIM4) {
        attenMaskBatch = attenMaskShape->GetStorageShape().GetDim(0);
        attenMaskN = attenMaskShape->GetStorageShape().GetDim(1);
        attenMaskS1 = attenMaskShape->GetStorageShape().GetDim(2);  // 2: When the dim is 4, the second dimension is S1.
        attenMaskS2 = attenMaskShape->GetStorageShape().GetDim(3);  // 3: When the dim is 4, the third dimension is S2.
    } else {
        OPS_LOG_E(contextKeyParams.opName, "attenMask dim(%zu) must be 2 or 3 or 4!", attenMaskDim);
        return false;
    }
    if (isDefaultSparseMode || (sparseMode != nullptr && *sparseMode == SPARSE_MODE_ALL_MASK)) {
        checkMask = (attenMaskS1 >= sQ) && (attenMaskS2 >= sK) && (attenMaskBatch == 1 || attenMaskBatch == batchSize);
    } else if ((sparseMode != nullptr) && ((*sparseMode == SPARSE_MODE_LEFT_UP) ||
        (*sparseMode == SPARSE_MODE_RIGHT_DOWN) || (*sparseMode == SPARSE_MODE_BAND))) {
        checkMask = (attenMaskBatch == 1) && (attenMaskN == 1) &&
            (attenMaskS1 == SPARSE_OPTIMIZE_ATTENTION_SIZE) && (attenMaskS2 == SPARSE_OPTIMIZE_ATTENTION_SIZE);
    }
    return true;
}

void PromptFlashAttentionTiling::SetSparseModeData(ContextParamsForPFATiling& contextKeyParams,
    const gert::StorageShape* attenMaskShape, PromptFlashAttentionTilingData& tilingData,
    const int32_t* sparseMode, const int64_t* preTokens, const int64_t* nextTokens) {
    size_t attenMaskBatch = 1;
    if ((attenMaskShape != nullptr) && (attenMaskShape->GetStorageShape().GetDimNum() != NUM_2)) {
        // 2: target dimension of attenMask
        attenMaskBatch = attenMaskShape->GetStorageShape().GetDim(0);
    }
    tilingData.promptAttentionSingleCoreParams.set_attenMaskBatch(attenMaskBatch);

    if (*preTokens > SPARSE_MODE_INT_MAX) {
        sparsePreTokens = static_cast<int32_t>(SPARSE_MODE_INT_MAX);
    } else {
        sparsePreTokens = static_cast<int32_t>(*preTokens);
    }

    if (*nextTokens > SPARSE_MODE_INT_MAX) {
        sparseNextTokens = static_cast<int32_t>(SPARSE_MODE_INT_MAX);
    } else {
        sparseNextTokens = static_cast<int32_t>(*nextTokens);
    }
    if ((attenMaskShape != nullptr) && (sparseMode != nullptr)) {
        if (*sparseMode == SPARSE_MODE_LEFT_UP) {
            sparsePreTokens = SPARSE_MODE_INT_MAX;
            sparseNextTokens = 0;
        // Right down tokens are calculated on the kernel side.
        } else if (*sparseMode == SPARSE_MODE_RIGHT_DOWN) {
            sparsePreTokens = SPARSE_MODE_INT_MAX;
        } else if (*sparseMode == SPARSE_MODE_ALL_MASK) {
            sparsePreTokens = SPARSE_MODE_INT_MAX;
            sparseNextTokens = SPARSE_MODE_INT_MAX;
        } else if (*sparseMode == SPARSE_MODE_BAND) {
            isBandMode = true;
        } else if (*sparseMode == SPARSE_MODE_NO_MASK && enableMask) {
            sparsePreTokens = SPARSE_MODE_INT_MAX;
            sparseNextTokens = SPARSE_MODE_INT_MAX;
        }
        sparseModeVal = *sparseMode;
        OPS_LOG_I(contextKeyParams.opName, "sparseMode is %d", *sparseMode);
    }

    if (isDefaultSparseMode && enableLeftPadding) {
        // For scenes with sparse mode=0 and left padding, the attention mask part is fully calculated
        sparsePreTokens = SPARSE_MODE_INT_MAX;
        sparseNextTokens = SPARSE_MODE_INT_MAX;
    }
}

bool PromptFlashAttentionTiling::CheckMaskShapeCrossSparse(ContextParamsForPFATiling& contextKeyParams,
    const int32_t* sparseMode, const uint32_t sQ, const uint32_t sK, const uint32_t batchSize) {
    if ((contextKeyParams.fromTilingSink != 0) || (!enableMask)) {
        return true;
    }
    int64_t attenMaskBatch = 1;
    int64_t attenMaskS1 = 0;
    int64_t attenMaskS2 = 0;
    bool checkMask = 0;
    if (!CheckMaskShape(contextKeyParams, sparseMode, attenMaskBatch, attenMaskS1, attenMaskS2, checkMask, sQ, sK, batchSize)) {
        return false;
    }
    if (isDefaultSparseMode || ((sparseMode != nullptr) && (*sparseMode == SPARSE_MODE_ALL_MASK))) {
        OPS_ERR_IF(!checkMask, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "attenMask batch(%ld) must be 1 or %u, attenMask Q_S(%ld) must be larger than sQ(%u),"
            "attenMask KV_S(%ld) must be larger than sK(%u), please check",
            attenMaskBatch, batchSize, attenMaskS1, sQ, attenMaskS2, sK),
            return false);
    }
    if ((sparseMode != nullptr) && ((*sparseMode == SPARSE_MODE_LEFT_UP) ||
        (*sparseMode == SPARSE_MODE_RIGHT_DOWN) || (*sparseMode == SPARSE_MODE_BAND))) {
        OPS_ERR_IF(!checkMask, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "attenMask shape must be (2048, 2048) or (1, 2048, 2048) or (1, 1, 2048, 2048) when sparse mode = %d",
            *sparseMode),
            return false);
    }
    return true;
}

void PromptFlashAttentionTiling::SetTilingDataAttribute(ContextParamsForPFATiling& contextKeyParams,
    PromptFlashAttentionTilingData& tilingData) {
    tilingData.promptAttentionBaseParams.set_preTokens(sparsePreTokens);
    tilingData.promptAttentionBaseParams.set_nextTokens(sparseNextTokens);
    tilingData.promptAttentionBaseParams.set_sparseMode(static_cast<uint32_t>(sparseModeVal));

    bool isActualSeqLengthsNull = contextKeyParams.fromTilingSink == 0 ? !enableActSeqLen : false;
    bool isActualSeqLengthsKVNull = contextKeyParams.fromTilingSink == 0 ? !enableActSeqLenKV : false;
    tilingData.promptAttentionBaseParams.set_isActualSeqLengthsNull(static_cast<uint32_t>(isActualSeqLengthsNull));
    tilingData.promptAttentionBaseParams.set_isActualSeqLengthsKVNull(static_cast<uint32_t>(isActualSeqLengthsKVNull));
    tilingData.promptAttentionBaseParams.set_actualSeqLengthsSize(actSeqLenDims);
    tilingData.promptAttentionBaseParams.set_actualSeqLengthsKVSize(actSeqLenKVDims);

    tilingData.promptAttentionBaseParams.set_usePseShift(usePseShift);
    tilingData.promptAttentionBaseParams.set_pseShiftTypeByteNum(pseShiftTypeByteNum);
    tilingData.promptAttentionBaseParams.set_pseMaskMaxSize(pseMaskMaxSize);
    tilingData.promptAttentionSingleCoreParams.set_pseShiftBatch(pseShiftBatch);
    tilingData.promptAttentionBaseParams.set_pseShiftS1Size(pseShiftS1);
    tilingData.promptAttentionBaseParams.set_pseShiftS2Size(pseShiftS2);

    tilingData.promptAttentionBaseParams.set_isKvContinuous(contextKeyParams.isKvContinuous);
    tilingData.promptAttentionBaseParams.set_isQHasLeftPadding(contextKeyParams.queryPaddingSize != nullptr ? 1 : 0);
    tilingData.promptAttentionBaseParams.set_isKVHasLeftPadding(contextKeyParams.kvPaddingSize != nullptr ? 1 : 0);

    tilingData.promptAttentionBaseParams.set_fromFused((contextKeyParams.fromFused == FROM_FUSED_FLAG) ? 1 : 0);
    tilingData.promptAttentionBaseParams.set_isBSNDOut(contextKeyParams.isBSNDOut);
    tilingData.promptAttentionBaseParams.set_isSoftMaxLseEnable(contextKeyParams.isSoftMaxLseEnable);

    uint32_t originHeadSize = tilingData.promptAttentionBaseParams.get_headSize();
    uint32_t blockElementCnt = BYTE_BLOCK / dataTypeSize;
    if (originHeadSize % blockElementCnt != 0) { // Determine if D is aligned with 32B, using fp16 type with 16 elements.
        tilingData.promptAttentionBaseParams.set_alignedHeadSize(((
            originHeadSize + blockElementCnt - 1) / blockElementCnt) * blockElementCnt);
        isDNoTail = false;
    } else {
        tilingData.promptAttentionBaseParams.set_alignedHeadSize(originHeadSize);
    }
}

void PromptFlashAttentionTiling::SetTilingData(ContextParamsForPFATiling& contextKeyParams,
    PFAShapeInfo& queryShapeInfo, PromptFlashAttentionTilingData& tilingData) {
    typeByteNum = BYTE_BLOCK / dataTypeSize;
    outputTypeByteNum = BYTE_BLOCK / outputDataTypeSize;
    softmaxTypeByteNum = BYTE_BLOCK / softmaxDataTypeSize;
    maskTypeByteNum = BYTE_BLOCK / maskElemSize;
    tilingData.promptAttentionBaseParams.set_typeByteNum(typeByteNum);
    tilingData.promptAttentionBaseParams.set_maskTypeByteNum(maskTypeByteNum);
    tilingData.promptAttentionBaseParams.set_softmaxTypeByteNum(softmaxTypeByteNum);
    tilingData.promptAttentionBaseParams.set_outputTypeByteNum(outputTypeByteNum);

    uint32_t deqScaleTypeFlag = (contextKeyParams.deqScaleType == DT_UINT64) ? 0U : 1U;
    uint32_t deqScale2TypeFlag = (contextKeyParams.deqScale2Type == DT_UINT64) ? 0U : 1U;
    tilingData.promptAttentionBaseParams.set_deqScaleFlag(deqScaleTypeFlag);
    tilingData.promptAttentionBaseParams.set_deqScale2Flag(deqScale2TypeFlag);
    tilingData.promptAttentionBaseParams.set_scaleValue(*contextKeyParams.scaleValue);
    // Perchannel judgment to be adapted, maintain the existing logic firstly.
    tilingData.promptAttentionBaseParams.set_isQuant2Perchannel(0);
    tilingData.promptAttentionBaseParams.set_isQuant2BF16(0);
    tilingData.promptAttentionBaseParams.set_isQuant2FP16(0);
    if (outputType == ge::DT_INT8) {
        if (contextKeyParams.scale2Shape->GetStorageShape().GetShapeSize() > 1) {
            tilingData.promptAttentionBaseParams.set_isQuant2Perchannel(1);
        }
        if (contextKeyParams.quantScale2Type == ge::DT_BF16) {
            tilingData.promptAttentionBaseParams.set_isQuant2BF16(1);
        }
        if (contextKeyParams.quantScale2Type == ge::DT_FLOAT16 &&
            contextKeyParams.hasKeyAntiquantScale && contextKeyParams.hasValueAntiquantScale){
            tilingData.promptAttentionBaseParams.set_isQuant2FP16(1);
        }
    }

    if (enablePA) {
        tilingData.promptAttentionBaseParams.set_blockSize(*contextKeyParams.blockSize);
    } else {
        tilingData.promptAttentionBaseParams.set_blockSize(BLOCK_SIZE_BASE);
    }
    tilingData.promptAttentionBaseParams.set_blockTableDim2(blockTableDim2);
    tilingData.promptAttentionBaseParams.set_PABlockNumSum(PABlockNumSum);
    uint32_t isLayoutSH = (inputLayout == InputLayout::SH) ? 1U : 0U;
    tilingData.promptAttentionBaseParams.set_isLayoutSH(isLayoutSH);
    tilingData.promptAttentionBaseParams.set_dimNumOfseq(queryShapeInfo.b);
    tilingData.promptAttentionBaseParams.set_headSize(queryShapeInfo.d);
    tilingData.promptAttentionBaseParams.set_seqInnerSize(S2);
    tilingData.promptAttentionBaseParams.set_seqSize(queryShapeInfo.s);
    tilingData.promptAttentionBaseParams.set_headNumSize(queryShapeInfo.n);
    tilingData.promptAttentionBaseParams.set_batchSize(queryShapeInfo.b);

    SetTilingDataAttribute(contextKeyParams, tilingData);
}

void PromptFlashAttentionTiling::InferTilingMod(const ContextParamsForPFATiling& contextKeyParams,
    std::vector<int64_t>& actualSeqLengths, std::vector<int64_t>& actualSeqLengthsKV, uint32_t actualSeqArrayLen,
    uint32_t d, uint32_t seqInnerSize, int32_t sparseModeVal) {
    if (isDNoTail == true) {
        tilingMod = TilingMod::CVDIFF;
    }

    // Determine whether to use the norm template
    int64_t minActualSeqLengths = INT64_MAX;
    int64_t minActualSeqLengthsKV = INT64_MAX;
    for (uint32_t i = 0; i < actualSeqArrayLen; ++i) {
        minActualSeqLengths = std::min(minActualSeqLengths, actualSeqLengths[i]);
        minActualSeqLengthsKV = std::min(minActualSeqLengthsKV, actualSeqLengthsKV[i]);
    }
    if ((minActualSeqLengths >= MATMUL_NORM_MIN_SEQ) && (minActualSeqLengthsKV >= MATMUL_NORM_MIN_SEQ) &&
        (d == MATMUL_NORM_MIN_HEADSIZE) && (inputType == ge::DT_FLOAT16) && (contextKeyParams.kDataType == ge::DT_FLOAT16) &&
        (contextKeyParams.maskDataType == ge::DT_BOOL) && (outputType == ge::DT_FLOAT16) && (usePseShift == 0) &&
        (inputLayout == InputLayout::BNSD) && (sparseModeVal == SPARSE_MODE_BAND) && (!enablePA)) {
        // Currently, only the matmul norm template is open for the X1 scenario
        enableMatmulNorm = true;
    }
}

void PromptFlashAttentionTiling::GetRectangleFactor(uint32_t seqFactorThreshold, std::queue<uint32_t>& sQueue,
    int32_t threshold) {
    for (int i = seqFactorThreshold; i >= threshold ; i = (i - threshold)) { // threshold 16
        sQueue.push(i);
    }
}

void PromptFlashAttentionTiling::AdjustBasicBlock(PromptFlashAttentionTilingData& tilingData, uint32_t& sOuterFactor) {
    PromptAttentionBaseParams* baseParams = &tilingData.promptAttentionBaseParams;
    uint32_t headNumSize = baseParams->get_headNumSize();
    uint32_t sCoreNum = (coreNum / headNumSize);
    uint32_t sOuterBlockNum = (maxQuerySeq + sOuterFactor - 1U) / sOuterFactor;
    if ((coreNum % headNumSize == 0) && (sCoreNum > 1) && (sOuterBlockNum % sCoreNum == 0) &&
        sOuterBlockNum / sCoreNum == 1) {
      // Open all core in the n direction; Multiple cores are opened in the s direction and each core only processes one Souter.
      // At this point, the Souter is divided into two blocks for load balancing optimization.
      // To ensure that the basic block is an integer multiple of typeByteNum.
      sOuterFactor = (sOuterFactor / 2 + typeByteNum - 1) / typeByteNum * typeByteNum;  // split outer: 2
    }
}

void PromptFlashAttentionTiling::PromptFlashAttentionSetTensorSize(PromptFlashAttentionTilingData& tilingData,
    PromptAttentionSingleCoreTensorSize& tensorSize, uint32_t sOuterFactor, uint32_t sInnerFactor) {
    if (tilingData.promptAttentionBaseParams.get_useMask() == 0U && usePseShift == 0U) {
    // In scenarios where attentionMask is not configured and there is no pse, UB memory for attentionMask can be saved
    // But 2 BYTE_BLOCK (32BYTE) UB memory needs to be reserved for Bmm2UpdateDiv
        tensorSize.set_attenMaskUbSize(sOuterFactor * BYTE_BLOCK * NUM_2 / softmaxDataTypeSize);
    } else {
        tensorSize.set_attenMaskUbSize(sOuterFactor * sInnerFactor);
    }

    if (usePseShift == 0U) {
        tensorSize.set_pseShiftUbSize(0);
    } else {
        tensorSize.set_pseShiftUbSize(sOuterFactor * sInnerFactor);
    }

    tensorSize.set_mmResUbSize(sOuterFactor * sInnerFactor);
    tensorSize.set_softmaxExpSize(sOuterFactor * tilingData.promptAttentionBaseParams.get_softmaxTypeByteNum());
    tensorSize.set_bmm2ResUbSize(sOuterFactor * tilingData.promptAttentionBaseParams.get_alignedHeadSize());

    tensorSize.set_maskSize(tensorSize.get_mmResUbSize());
    tensorSize.set_softmaxSumSize(tensorSize.get_softmaxMaxSize());

    tensorSize.set_softmaxValueSize(sOuterFactor * sInnerFactor);
    tensorSize.set_tmpMMResBmm2PreUbSize(std::max(tensorSize.get_mmResUbSize(), tensorSize.get_bmm2ResUbSize()));
    tensorSize.set_tmpSoftmaxBmm2UbSize(SOFTMAX_BUFFER_NUM * tensorSize.get_softmaxMaxSize());
    if ((splitS2 == 1) && (splitD == 1)) {
        tensorSize.set_spmTmpSize(tensorSize.get_bmm2ResUbSize() + tensorSize.get_softmaxExpSize() * SPLIT_DOUBLE_UB);
    } else {
        tensorSize.set_spmTmpSize(tensorSize.get_bmm2ResUbSize());
    }
    tensorSize.set_softmaxMaxSize(sOuterFactor * (BYTE_BLOCK / sizeof(float)));

    if (tilingData.promptAttentionBaseParams.get_maskTypeByteNum() == (BYTE_BLOCK / BOOLSIZE)) {
        tensorSize.set_selectSpaceUbSize(GetSelectWithBytesMaskMinTmpSize(Shape({sOuterFactor, sInnerFactor}), Shape({1}),
        1, Shape({sOuterFactor, sInnerFactor}), 1, false));
    } else {
        tensorSize.set_selectSpaceUbSize(0);
    }
}

void PromptFlashAttentionTiling::GetMatMulType(matmul_tiling::DataType &mmInputType,
    matmul_tiling::DataType &mmOutputType) {
    if (inputType == ge::DT_FLOAT16 && innerPrecise == HIGH_PRECISION) {
        mmInputType = matmul_tiling::DataType::DT_FLOAT16;
        mmOutputType = matmul_tiling::DataType::DT_FLOAT;
    } else if (inputType == ge::DT_BF16) {
        mmInputType = matmul_tiling::DataType::DT_BF16;
        mmOutputType = matmul_tiling::DataType::DT_FLOAT;
    } else if (inputType == ge::DT_INT8) {
        mmInputType = matmul_tiling::DataType::DT_INT8;
        mmOutputType = matmul_tiling::DataType::DT_FLOAT16;
    }
}

bool PromptFlashAttentionTiling::EnableMTE2BmmPipe(PromptFlashAttentionTilingData& tilingData,
    matmul_tiling::MatmulApiTiling& bmm, TCubeTiling& bmmTilingData,
    uint32_t sOuterFactor, uint32_t sInnerFactor) {
    // When the size is greater than 16, use xiaoe speculative inference.
    if (tilingData.promptAttentionBaseParams.get_seqSize() > 16) {
        return true;
    }
    uint32_t baseK = 32U;
    uint32_t head_size = tilingData.promptAttentionBaseParams.get_headSize();
    if(head_size % baseK != 0) {
        return true;
    }

    uint32_t baseM = std::min(uint32_t(128), sOuterFactor);
    uint32_t baseN = std::min(uint32_t(512), sInnerFactor);
    if (enablePA) {
        baseN = BLOCK_SIZE_BASE;
    }
    int32_t ret = 0;
    ret = bmm.SetFixSplit(baseM, baseN, baseK);
    OPS_ERR_IF(ret != 0, OPS_REPORT_VECTOR_INNER_ERR("PromptFlashAttention", "bmm SetFixSplit failed, ret = %d!", ret),
        return false);
    bool res = bmm.GetTiling(bmmTilingData) != -1;
    return res;
}

void PromptFlashAttentionTiling::EnableBmmDoubleBuffer(TCubeTiling& bmmTilingData) {
    if ((bmmTilingData.get_depthA1() == 1) && (bmmTilingData.get_depthB1() == 1)) {
        bmmTilingData.set_depthA1(2); // 2 : depthA1
        bmmTilingData.set_depthB1(2); // 2 : depthB1
    }
}

bool PromptFlashAttentionTiling::PromptFlashAttentionCheckBmm1(PromptFlashAttentionTilingData& tilingData, TCubeTiling& bmm1TilingData,
    int64_t l1SizeRemain, int64_t l0CSize, uint32_t sOuterFactor, uint32_t sInnerFactor, bool allGM, bool autoBaseMNK) {
    int32_t ret = 0;
    matmul_tiling::MatmulApiTiling bmm1(ascendPlatformInfo);

    matmul_tiling::DataType bmm1InputType = matmul_tiling::DataType::DT_FLOAT16;
    matmul_tiling::DataType bmm1OutputType = matmul_tiling::DataType::DT_FLOAT16;
    GetMatMulType(bmm1InputType, bmm1OutputType);
    matmul_tiling::TPosition cPosition = allGM ? matmul_tiling::TPosition::GM : matmul_tiling::TPosition::VECCALC;
    bmm1.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, bmm1InputType, false);
    bmm1.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, bmm1InputType, true);
    bmm1.SetCType(cPosition, matmul_tiling::CubeFormat::ND, bmm1OutputType);

    ret = bmm1.SetShape(sOuterFactor, sInnerFactor, tilingData.promptAttentionBaseParams.get_headSize());
    OPS_ERR_IF(ret != 0, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParamsPtr->opName, "bmm1 SetShape failed, ret = %d!", ret),
        return false);
    int32_t ratio = tilingData.promptAttentionBaseParams.get_headNumRatio();
    int32_t strideQ = tilingData.promptAttentionBaseParams.get_headSize() * tilingData.promptAttentionBaseParams.get_headNumSize();
    int32_t strideK = strideQ / ratio;
    if ((inputLayout == InputLayout::BSH) || (inputLayout == InputLayout::BSND)) {
        bmm1.SetOrgShape(tilingData.promptAttentionBaseParams.get_seqSize(),
            tilingData.promptAttentionBaseParams.get_seqInnerSize(), strideQ, strideK);
        if (enableKVAntiquant) {
            bmm1.SetOrgShape(tilingData.promptAttentionBaseParams.get_seqSize(),
                tilingData.promptAttentionBaseParams.get_seqInnerSize(), strideQ, tilingData.promptAttentionBaseParams.get_headSize());
        }
    } else if ((inputLayout == InputLayout::BNSD)) {
        if (enablePA && PAlayoutType == 1) {  // The left matrix of PA is BNSD, and the right matrix is BSH.
            bmm1.SetOrgShape(tilingData.promptAttentionBaseParams.get_seqSize(),
                tilingData.promptAttentionBaseParams.get_seqInnerSize(), tilingData.promptAttentionBaseParams.get_headSize(), strideK);
        } else {
            bmm1.SetOrgShape(tilingData.promptAttentionBaseParams.get_seqSize(),
                tilingData.promptAttentionBaseParams.get_seqInnerSize(), tilingData.promptAttentionBaseParams.get_headSize());
        }
    }

    bmm1.SetBias(false);
    ret = bmm1.SetBufferSpace(l1SizeRemain, l0CSize);
    OPS_ERR_IF(ret != 0, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParamsPtr->opName,
        "bmm1 SetBufferSpace failed, l1SizeRemain = %ld, l0CSize = %ld, ret = %d!", l1SizeRemain, l0CSize, ret),
        return false);
    ret = (enablePA) ? bmm1.SetFixSplit(sOuterFactor, BLOCK_SIZE_BASE) : bmm1.SetFixSplit(sOuterFactor, sInnerFactor);
    OPS_ERR_IF(ret != 0, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParamsPtr->opName,
        "bmm1 SetFixSplit failed, l1SizeRemain = %ld, l0CSize = %ld, sOuterFactor = %u, sInnerFactor = %u, ret = %d!", l1SizeRemain, l0CSize, sOuterFactor, sInnerFactor, ret),
        return false);
    if (inputType == ge::DT_INT8) {
        bmm1.SetDequantType(matmul_tiling::DequantType::SCALAR);
    }

    ret = bmm1.GetTiling(bmm1TilingData);
    if (autoBaseMNK) {
        uint32_t baseM = std::min(uint32_t(128), sOuterFactor);
        if (enableMatmulNorm || splitCoreMode == SplitCoreMode::SPLIT_NBS_CUBE || splitCoreMode == SplitCoreMode::SPLIT_ONEN_CUBE) {
            uint32_t baseN = std::min(uint32_t(128), sInnerFactor);
            uint32_t baseK = 128U;
            ret = bmm1.SetFixSplit(baseM, baseN, baseK);
        } else {
            uint32_t baseN = (enablePA) ? BLOCK_SIZE_BASE : std::min(uint32_t(256), sInnerFactor);
            uint32_t baseK = 64U;
            if (ret != 0) {
                ret = bmm1.SetFixSplit(baseM, baseN, baseK);
            }
        }
        OPS_ERR_IF(ret != 0, OPS_REPORT_VECTOR_INNER_ERR("PromptFlashAttention", "bmm1 SetFixSplit failed, ret = %d!", ret),
            return false);
        ret = bmm1.GetTiling(bmm1TilingData);
    }

    OPS_ERR_IF(ret != 0, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParamsPtr->opName, // Get tiling fail for bmm1.
        "bmm1 GetTiling failed, l1SizeRemain = %ld, l0CSize = %ld, sOuterFactor = %u, sInnerFactor = %u, autoBaseMNK = %d, ret = %d!",
        l1SizeRemain, l0CSize, sOuterFactor, sInnerFactor, autoBaseMNK, ret),
        return false);

    bmm1TilingData.set_shareMode(0);
    bmm1TilingData.set_shareL1Size(l1SizeRemain);
    bmm1TilingData.set_shareL0CSize(l0CSize);
    bmm1TilingData.set_shareUbSize(0);
    EnableBmmDoubleBuffer(bmm1TilingData); // Open the double buffer for BMM1 calculation, and BMM1's MTE2 can be bound.

    bool res = EnableMTE2BmmPipe(tilingData, bmm1, bmm1TilingData, sOuterFactor, sInnerFactor);  // Open MTE2 Matmul pipeline.

    OPS_ERR_IF(!res, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParamsPtr->opName, "EnableMTE2BmmPipe failed!"),    // EnableMTE2BmmPipe fail.
        return false);
    return true;
}

bool PromptFlashAttentionTiling::PromptFlashAttentionCheckArgsLegal(PromptFlashAttentionTilingData& tilingData,
    int64_t ubSize, int64_t l1Size, int64_t l0CSize, uint32_t typeByteSize, uint32_t& sOuterFactor,
    uint32_t sInnerFactor, bool& updateDiv, uint32_t maskTypeSize, uint32_t dSplitFactor) {
    // Adjusting basic blocks
    AdjustBasicBlock(tilingData, sOuterFactor);

    auto tmpShape = Shape({sOuterFactor, sInnerFactor});  // [S,s]
    int64_t softmaxTmpSize = GetSoftMaxMinTmpSize(tmpShape, typeByteSize, true);
    int64_t softmaxFlashTmpSize = GetSoftMaxFlashV2MinTmpSize(tmpShape, typeByteSize, softmaxDataTypeNZ_, true, true);
    if ((softmaxTmpSize == 0) || (softmaxFlashTmpSize == 0)) {
        return false;
    }

    int64_t queueBufferSize = 0;
    int64_t pseShiftBufferSize = 0;

    PromptFlashAttentionSetTensorSize(tilingData, tilingData.promptAttentionTensorSizeRect, sOuterFactor, sInnerFactor);
    int32_t l1SizeRemain = l1Size - (typeByteSize * tilingData.promptAttentionTensorSizeRect.get_scmTmpSize());
    if (l1SizeRemain < 0) {
        updateDiv = true;
        bool res = false;
        return res;
    }

    bool res = (PromptFlashAttentionCheckBmm1(tilingData, tilingData.bmm1TilingDataRect, l1SizeRemain, l0CSize,
        sOuterFactor, sInnerFactor)) && (PromptFlashAttentionCheckBmm2(tilingData, tilingData.bmm2TilingDataRect,
        l1SizeRemain, l0CSize, sOuterFactor, sInnerFactor, dSplitFactor));

    OPS_ERR_IF(!res, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParamsPtr->opName,
        "PromptFlashAttentionCheckBmm1 or PromptFlashAttentionCheckBmm2 failed."),
        return false);

    queueBufferSize = tilingData.promptAttentionTensorSizeRect.get_attenMaskUbSize();

    pseShiftBufferSize = tilingData.promptAttentionTensorSizeRect.get_pseShiftUbSize();

    pseMaskMaxSize = std::max(maskTypeSize, pseShiftElemSize);

    uint32_t pseShiftCastSize = 0U;
    // In the case of high-precision effectiveness or BF16, PSE needs to do a cast and apply for UB
    if (((usePseShift == 1) && (inputType == ge::DT_FLOAT16) && (innerPrecise == HIGH_PRECISION)) || (pseShiftElemType == ge::DT_BF16)) {
        pseShiftCastSize = FLOAT32SIZE;
    }

    apiTmpSize = std::max(softmaxTmpSize, softmaxFlashTmpSize);
    if ((splitS2 == 1) && (splitD == 0)) {
        ubSizeRemain = ubSize - apiTmpSize - (tilingData.promptAttentionTensorSizeRect.get_mmResUbSize() +
            tilingData.promptAttentionTensorSizeRect.get_bmm2ResUbSize() * NUM_2 + SOFTMAX_BUFFER_NUM *  // 2:2 mm2 ub
            tilingData.promptAttentionTensorSizeRect.get_softmaxExpSize()) * typeByteSize - (queueBufferSize *
            pseMaskMaxSize) - tilingData.promptAttentionTensorSizeRect.get_selectSpaceUbSize() -
            pseShiftBufferSize * pseShiftCastSize;
    } else {
        ubSizeRemain = ubSize - apiTmpSize - (tilingData.promptAttentionTensorSizeRect.get_mmResUbSize() +
            SPLIT_DOUBLE_UB * tilingData.promptAttentionTensorSizeRect.get_softmaxExpSize()) * typeByteSize -
            (queueBufferSize * pseMaskMaxSize) - tilingData.promptAttentionTensorSizeRect.get_selectSpaceUbSize() -
            pseShiftBufferSize * pseShiftCastSize;
    }

    if (ubSizeRemain < 0) {
        updateDiv = true;
        res = false;
        return res;
    }
    updateDiv = (!res);
    return res;
}

bool PromptFlashAttentionTiling::PromptFlashAttentionCVDiffSetTensorSize(PromptFlashAttentionTilingData& tilingData,
    PromptAttentionSingleCoreTensorSize& tensorSize, uint32_t sOuterFactor, uint32_t sInnerFactor,
    uint32_t softmaxSOuterFactor) {
    if (usePseShift == 0) {
        tensorSize.set_pseShiftUbSize(0);
    } else {
        tensorSize.set_pseShiftUbSize(softmaxSOuterFactor * sInnerFactor);
    }

    tensorSize.set_attenMaskUbSize(softmaxSOuterFactor * sInnerFactor);
    tensorSize.set_mmResUbSize(tensorSize.get_attenMaskUbSize());

    tensorSize.set_maskSize(tensorSize.get_mmResUbSize());

    tensorSize.set_softmaxExpSize(sOuterFactor * tilingData.promptAttentionBaseParams.get_softmaxTypeByteNum());
    tensorSize.set_softmaxMaxSize(sOuterFactor * (BYTE_BLOCK / sizeof(float)));

    tensorSize.set_softmaxSumSize(tensorSize.get_softmaxMaxSize());
    tensorSize.set_softmaxValueSize(sOuterFactor * sInnerFactor);
    tensorSize.set_bmm2ResUbSize(sOuterFactor * tilingData.promptAttentionBaseParams.get_alignedHeadSize());
    tensorSize.set_tmpMMResBmm2PreUbSize(std::max(tensorSize.get_mmResUbSize(), tensorSize.get_bmm2ResUbSize()));
    tensorSize.set_tmpSoftmaxBmm2UbSize(SOFTMAX_BUFFER_NUM * tensorSize.get_softmaxMaxSize());

    if (tilingData.promptAttentionBaseParams.get_maskTypeByteNum() == (BYTE_BLOCK / BOOLSIZE)) {
        tensorSize.set_selectSpaceUbSize(
            GetSelectWithBytesMaskMinTmpSize(Shape({softmaxSOuterFactor, sInnerFactor}), Shape({1}), 1,
            Shape({softmaxSOuterFactor, sInnerFactor}), 1, false));
    } else {
        tensorSize.set_selectSpaceUbSize(0);
    }
    return true;
}

bool PromptFlashAttentionTiling::FindOptimalTilingSouter(PromptFlashAttentionTilingData& tilingData,
    uint32_t& sOuterFactor, uint32_t &sInnerFactor, uint32_t &softmaxSOuterFactor,
    int64_t ubSize, uint32_t typeByteSize, uint32_t maskTypeSize) {
    // This function has a fixed Sinner of 1024 or kvs, reducing Souter to make ub sufficient.
    // Currently, only Int8 is using it
    auto tmpShape = Shape({softmaxSOuterFactor, sInnerFactor});
    int64_t softmaxTmpSize = 0;
    int64_t softmaxFlashTmpSize = 0;
    int64_t queueBufferSize = 0;

    // Temporary solution, first calculate using the Tmp variable of type int32_t,
    // and then optimize by changing the input parameter to type int32_t
    int32_t sOuterFactorTmp = (int32_t)sOuterFactor;
    int32_t sInnerFactorTmp = (int32_t)sInnerFactor;
    int32_t softmaxSOuterFactorTmp = (int32_t)softmaxSOuterFactor;
    const int32_t sOuterFactorStep = 16;
    const int32_t softmaxSOuterFactorStep = 8;

    int64_t pseShiftBufferSize = 0;
    pseMaskMaxSize = std::max(maskTypeSize, pseShiftElemSize);

    uint32_t pseShiftCastSize = 0U;
    if (usePseShift == 1 && (((inputType == ge::DT_FLOAT16) && (innerPrecise == HIGH_PRECISION)) ||
        pseShiftElemType == ge::DT_BF16)) {
        // In the case of high-precision effectiveness or bf16, pse needs to do a cast and apply for ub
        pseShiftCastSize = FLOAT32SIZE;
    }

    uint32_t kvAntiquantApiSizeMax = 0U;
    uint32_t kvAntiquantApiSize = 0U;
    auto srcShape = Shape({1, tilingData.promptAttentionBaseParams.get_alignedHeadSize()});
    auto scaleShape = Shape({1, tilingData.promptAttentionBaseParams.get_alignedHeadSize()});
    GetAscendAntiQuantMaxMinTmpSize(srcShape, scaleShape, false, ge::DT_INT8, inputType,
        kvAntiquantApiSizeMax, kvAntiquantApiSize);
    // Minimum antiquant ub: api + scale offset + input/output only processes one line at a time
    // scale offset fp16 Input int8 and output fp16
    int64_t minAntiquantUbSizeNeed = kvAntiquantApiSize + tilingData.promptAttentionBaseParams.get_alignedHeadSize() *
        2 * FLOAT16SIZE + tilingData.promptAttentionBaseParams.get_alignedHeadSize() * (INT8SIZE + FLOAT16SIZE);

    // lse extra ub size
    int64_t lseUbSize = contextKeyParamsPtr->isSoftMaxLseEnable ? 256 : 0; // only the first 2 elements are valid

    ubSizeRemain = 0;
    while (ubSizeRemain <= 0 && sOuterFactorTmp > 0) {
        softmaxTmpSize = 0;
        softmaxFlashTmpSize = 0;
        while ((softmaxSOuterFactorTmp > 0) && (softmaxTmpSize == 0 || softmaxFlashTmpSize == 0)) {
            tmpShape = Shape({softmaxSOuterFactorTmp, sInnerFactorTmp});
            softmaxTmpSize = GetSoftMaxMinTmpSize(tmpShape, typeByteSize, true);
            softmaxFlashTmpSize = GetSoftMaxFlashV2MinTmpSize(tmpShape, typeByteSize, sizeof(float), true, true);
            if (softmaxFlashTmpSize == 0 || softmaxTmpSize == 0) {
                softmaxSOuterFactorTmp -= softmaxSOuterFactorStep;
            }
        }

        if (softmaxSOuterFactorTmp <= 0) {
            softmaxSOuterFactorTmp = (int32_t)softmaxSOuterFactor;
            sOuterFactorTmp -= sOuterFactorStep;
            continue;
        }
        if (!PromptFlashAttentionCVDiffSetTensorSize(tilingData, tilingData.promptAttentionTensorSizeRect,
            sOuterFactorTmp, sInnerFactorTmp, softmaxSOuterFactorTmp)) {
            return false;
        }

        pseShiftBufferSize = tilingData.promptAttentionTensorSizeRect.get_pseShiftUbSize();
        queueBufferSize = tilingData.promptAttentionTensorSizeRect.get_attenMaskUbSize();
        apiTmpSize = std::max(softmaxTmpSize, softmaxFlashTmpSize);

        int64_t maskBmm2ShareSize = std::max(int64_t(queueBufferSize * pseMaskMaxSize),
        int64_t(tilingData.promptAttentionTensorSizeRect.get_bmm2ResUbSize() * typeByteSize));
        ubSizeRemain = ubSize - apiTmpSize - (tilingData.promptAttentionTensorSizeRect.get_mmResUbSize() *
            NUM_2 + tilingData.promptAttentionTensorSizeRect.get_bmm2ResUbSize() + SOFTMAX_BUFFER_NUM *
            tilingData.promptAttentionTensorSizeRect.get_softmaxExpSize()) * typeByteSize - maskBmm2ShareSize -
            tilingData.promptAttentionTensorSizeRect.get_selectSpaceUbSize() - pseShiftBufferSize *
            pseShiftCastSize - lseUbSize; // 2:2 mm ub, bmm2ResPrev resident in UB
        if ((ubSizeRemain <= 0) || (enableKVAntiquant && ubSizeRemain < minAntiquantUbSizeNeed)) {
            sOuterFactorTmp -= sOuterFactorStep;
            sInnerFactorTmp = static_cast<int32_t>(sInnerFactor);
            softmaxSOuterFactorTmp = static_cast<int32_t>(softmaxSOuterFactor);
        }
    }

    OPS_ERR_IF((sInnerFactorTmp <= 0) || (sOuterFactorTmp <= 0) || (softmaxSOuterFactorTmp <= 0),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParamsPtr->opName,
            "cannot find valid sOuterFactor, sInnerFactor and softmaxSOuterFactor!"),
        return false);
    sOuterFactor = static_cast<int32_t>(sOuterFactorTmp);
    sInnerFactor = static_cast<int32_t>(sInnerFactorTmp);
    softmaxSOuterFactor = static_cast<int32_t>(softmaxSOuterFactorTmp);
    return true;
}

bool PromptFlashAttentionTiling::FindOptimalTilingBasicBLock(PromptFlashAttentionTilingData& tilingData,
    uint32_t& sOuterFactor, uint32_t &sInnerFactor, uint32_t &softmaxSOuterFactor,
    int64_t ubSize, uint32_t typeByteSize, uint32_t maskTypeSize) {
    auto tmpShape = Shape({softmaxSOuterFactor, sInnerFactor});
    int64_t softmaxTmpSize = 0;
    int64_t softmaxFlashTmpSize = 0;
    int64_t queueBufferSize = 0;

    // lse extra ub size
    int64_t lseUbSize = contextKeyParamsPtr->isSoftMaxLseEnable ? 256 : 0; // only the first 2 elements are valid

    // Temporary solution, first calculate using the Tmp variable of type int32_t,
    // and then optimize by changing the input parameter to type int32_t
    int32_t sOuterFactorTmp = (int32_t)sOuterFactor;
    int32_t sInnerFactorTmp = (int32_t)sInnerFactor;
    int32_t softmaxSOuterFactorTmp = (int32_t)softmaxSOuterFactor;
    const int32_t sOuterFactorStep = 16;
    int32_t sInnerFactorStep = 64;
    const int32_t softmaxSOuterFactorStep = 8;

    int64_t pseShiftBufferSize = 0;
    pseMaskMaxSize = std::max(maskTypeSize, pseShiftElemSize);

    uint32_t pseShiftCastSize = 0U;
    if ((usePseShift == 1) && (((inputType == ge::DT_FLOAT16) && (innerPrecise == HIGH_PRECISION)) ||
        pseShiftElemType == ge::DT_BF16)) {
        // In the case of high-precision effectiveness or bf16, pse needs to do a cast and apply for ub
        pseShiftCastSize = FLOAT32SIZE;
    }
    if (enablePA) {
        sInnerFactorStep = tilingData.promptAttentionBaseParams.get_blockSize();
    }
    uint32_t kvAntiquantApiSizeMax = 0U;
    uint32_t kvAntiquantApiSize = 0U;
    auto srcShape = Shape({1, tilingData.promptAttentionBaseParams.get_alignedHeadSize()});
    auto scaleShape = Shape({1, tilingData.promptAttentionBaseParams.get_alignedHeadSize()});
    GetAscendAntiQuantMaxMinTmpSize(srcShape, scaleShape, false, ge::DT_INT8, inputType, kvAntiquantApiSizeMax, kvAntiquantApiSize);
    // Minimum antiquant ub: api + scale offset + input/output only processes one line at a time
    // scale offset fp16, Input int8, Output fp16
    int64_t minAntiquantUbSizeNeed = kvAntiquantApiSize + tilingData.promptAttentionBaseParams.get_alignedHeadSize() *
        2 * FLOAT16SIZE + tilingData.promptAttentionBaseParams.get_alignedHeadSize() * (INT8SIZE + FLOAT16SIZE);

    // post quant perchannel ub size
    int64_t postQuantUbSize = 0;
    if (tilingData.promptAttentionBaseParams.get_isQuant2Perchannel() == 1) {
        uint32_t floatSize = 4;
        uint32_t bf16Size = 2;
        postQuantUbSize = 2 * floatSize * tilingData.promptAttentionBaseParams.get_headSize(); // 2: scale2, offset2
        if (tilingData.promptAttentionBaseParams.get_isQuant2BF16() == 1 || tilingData.promptAttentionBaseParams.get_isQuant2FP16() == 1) {
            postQuantUbSize += 2 * bf16Size * tilingData.promptAttentionBaseParams.get_headSize(); // 2: scale2, offset2
        }
    }

    // AscendQuant reserves ub space
    auto postQuantSrcShape = Shape({sOuterFactor, tilingData.promptAttentionBaseParams.get_alignedHeadSize()});
    uint32_t bmm2ResTypeSize = (((inputType == ge::DT_FLOAT16) && (innerPrecise == HIGH_PRECISION)) ||
        (inputType == ge::DT_BF16)) ? FLOAT32SIZE : FLOAT16SIZE;
    uint32_t postQuantApiSizeMax = 0U;
    uint32_t postQuantApiSizeMin = 0U;

    ubSizeRemain = 0;
    while (ubSizeRemain <= 0 && sOuterFactorTmp > 0) {
        while ((ubSizeRemain <= 0 && sInnerFactorTmp > 0) || (enableKVAntiquant && (ubSizeRemain <
            minAntiquantUbSizeNeed) && sInnerFactorTmp > 0)) {
            softmaxTmpSize = 0;
            softmaxFlashTmpSize = 0;
            while ((softmaxTmpSize == 0 || softmaxFlashTmpSize == 0) && (softmaxSOuterFactorTmp > 0)) {
                tmpShape = Shape({softmaxSOuterFactorTmp, sInnerFactorTmp});
                softmaxTmpSize = GetSoftMaxMinTmpSize(tmpShape, typeByteSize, true);
                softmaxFlashTmpSize = GetSoftMaxFlashV2MinTmpSize(tmpShape, typeByteSize, sizeof(float), true, true);
                if (softmaxTmpSize == 0 || softmaxFlashTmpSize == 0) {
                    softmaxSOuterFactorTmp -= softmaxSOuterFactorStep;
                }
            }

            if (softmaxSOuterFactorTmp <= 0) {
                sInnerFactorTmp -= sInnerFactorStep;
                softmaxSOuterFactorTmp = (int32_t)softmaxSOuterFactor;
                continue;
            }

            if (!PromptFlashAttentionCVDiffSetTensorSize(tilingData, tilingData.promptAttentionTensorSizeRect,
                sOuterFactorTmp, sInnerFactorTmp, softmaxSOuterFactorTmp)) {
                return false;
            }

            queueBufferSize = tilingData.promptAttentionTensorSizeRect.get_attenMaskUbSize();
            pseShiftBufferSize = tilingData.promptAttentionTensorSizeRect.get_pseShiftUbSize();
            apiTmpSize = std::max(softmaxTmpSize, softmaxFlashTmpSize);

            if (outputType == ge::DT_INT8) {
                postQuantSrcShape = Shape({sOuterFactorTmp, tilingData.promptAttentionBaseParams.get_alignedHeadSize()});
                GetAscendQuantMaxMinTmpSize(postQuantSrcShape, bmm2ResTypeSize, postQuantApiSizeMax, postQuantApiSizeMin);
            }

            int64_t maskBmm2ShareSize = std::max(int64_t(queueBufferSize * pseMaskMaxSize),
                int64_t(tilingData.promptAttentionTensorSizeRect.get_bmm2ResUbSize() * typeByteSize));
            // 2:2 mm ub
            ubSizeRemain = ubSize - apiTmpSize - (tilingData.promptAttentionTensorSizeRect.get_mmResUbSize() * NUM_2 +
                tilingData.promptAttentionTensorSizeRect.get_bmm2ResUbSize() + // bmm2ResPrev resident in UB
                SOFTMAX_BUFFER_NUM * tilingData.promptAttentionTensorSizeRect.get_softmaxExpSize()) *
                typeByteSize - maskBmm2ShareSize - tilingData.promptAttentionTensorSizeRect.get_selectSpaceUbSize() -
                pseShiftBufferSize * pseShiftCastSize - postQuantUbSize - postQuantApiSizeMin - lseUbSize;
            if (ubSizeRemain <= 0 || (enableKVAntiquant && ubSizeRemain < minAntiquantUbSizeNeed)) {
                sInnerFactorTmp -= sInnerFactorStep;
                softmaxSOuterFactorTmp = (int32_t)softmaxSOuterFactor;
            }
        }

        if ((ubSizeRemain <= 0) || (enableKVAntiquant && ubSizeRemain < minAntiquantUbSizeNeed)) {
            sOuterFactorTmp -= sOuterFactorStep;
            sInnerFactorTmp = (int32_t)sInnerFactor;
            softmaxSOuterFactorTmp = (int32_t)softmaxSOuterFactor;
        }
    }

    OPS_ERR_IF((sOuterFactorTmp <= 0) || (sInnerFactorTmp <= 0) || (softmaxSOuterFactorTmp <= 0),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParamsPtr->opName,
            "cannot find valid sOuterFactor, sInnerFactor and softmaxSOuterFactor!"),
        return false);
    sOuterFactor = (uint32_t)sOuterFactorTmp;
    sInnerFactor = (uint32_t)sInnerFactorTmp;
    softmaxSOuterFactor = (uint32_t)softmaxSOuterFactorTmp;
    return true;
}

bool PromptFlashAttentionTiling::PromptFlashAttentionCheckBmm2(PromptFlashAttentionTilingData& tilingData,
    TCubeTiling& bmm2TilingData,  int64_t l1SizeRemain, int64_t l0CSize, uint32_t sOuterFactor, uint32_t sInnerFactor,
    uint32_t dSplitFactor, bool allGM, bool autoBaseMNK) {
    int32_t ret = 0;
    matmul_tiling::MatmulApiTiling bmm2(ascendPlatformInfo);
    // This is for 910B.
    matmul_tiling::DataType bmm2InputType = matmul_tiling::DataType::DT_FLOAT16;
    matmul_tiling::DataType bmm2OutputType = matmul_tiling::DataType::DT_FLOAT16;
    GetMatMulType(bmm2InputType, bmm2OutputType);
    matmul_tiling::TPosition aPosition = allGM ? matmul_tiling::TPosition::GM : matmul_tiling::TPosition::TSCM;
    matmul_tiling::TPosition cPosition = allGM ? matmul_tiling::TPosition::GM : matmul_tiling::TPosition::VECCALC;
    bmm2.SetAType(aPosition, matmul_tiling::CubeFormat::NZ, bmm2InputType, false);
    bmm2.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, bmm2InputType, false);
    bmm2.SetCType(cPosition, matmul_tiling::CubeFormat::ND_ALIGN, bmm2OutputType);
    ret = bmm2.SetShape(sOuterFactor, tilingData.promptAttentionBaseParams.get_headSize(), sInnerFactor);
    OPS_ERR_IF(ret != 0,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParamsPtr->opName, "bmm2 set SetShape failed, sOuterFactor = %u, sInnerFactor = %u, ret = %d!",
        sOuterFactor, sInnerFactor, ret),
        return false);
    int32_t ratio = tilingData.promptAttentionBaseParams.get_headNumRatio();
    int32_t strideQ = tilingData.promptAttentionBaseParams.get_headSize() *
                    tilingData.promptAttentionBaseParams.get_headNumSize();
    int32_t strideV = strideQ / ratio;
    if ((inputLayout == InputLayout::BSH) || (inputLayout == InputLayout::BSND)) {
        bmm2.SetOrgShape(tilingData.promptAttentionBaseParams.get_seqSize(), strideV,
                        tilingData.promptAttentionBaseParams.get_seqInnerSize());
        if (enableKVAntiquant) {
            bmm2.SetOrgShape(tilingData.promptAttentionBaseParams.get_seqSize(),
                                tilingData.promptAttentionBaseParams.get_headSize(),
                                tilingData.promptAttentionBaseParams.get_seqInnerSize());
        }
    } else if ((inputLayout == InputLayout::BNSD)) {
        if (enablePA && PAlayoutType == 1) {  // The left matrix of PA is BNSD, and the right matrix is of PA is BSH.
            bmm2.SetOrgShape(tilingData.promptAttentionBaseParams.get_seqSize(), strideV,
                        tilingData.promptAttentionBaseParams.get_seqInnerSize());
        } else {
            bmm2.SetOrgShape(tilingData.promptAttentionBaseParams.get_seqSize(),
                        tilingData.promptAttentionBaseParams.get_headSize(),
                        tilingData.promptAttentionBaseParams.get_seqInnerSize());
        }
    }

    bmm2.SetBias(false);
    ret = bmm2.SetBufferSpace(l1SizeRemain, l0CSize);
    OPS_ERR_IF(ret != 0,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParamsPtr->opName, "bmm2 set SetBufferSpace failed, l1SizeRemain = %ld, l0CSize = %ld, sOuterFactor = %u, sInnerFactor = %u, ret = %d!",
        l1SizeRemain, l0CSize, sOuterFactor, sInnerFactor, ret),
        return false);
    if (inputType == ge::DT_INT8) {
        bmm2.SetDequantType(matmul_tiling::DequantType::SCALAR);
    }

    if (autoBaseMNK) {
        if (enableMatmulNorm || splitCoreMode == SplitCoreMode::SPLIT_NBS_CUBE || splitCoreMode == SplitCoreMode::SPLIT_ONEN_CUBE) {
            uint32_t baseM = std::min(uint32_t(128), sOuterFactor);
            uint32_t baseN = std::min(uint32_t(128), tilingData.promptAttentionBaseParams.get_headSize());
            uint32_t baseK = 128U;
            ret = bmm2.SetFixSplit(baseM, baseN, baseK);
            OPS_ERR_IF(ret != 0,
                       OPS_REPORT_VECTOR_INNER_ERR("PromptFlashAttention", "bmm2 SetFixSplit failed, ret = %d!", ret),
                       return false);
        }
        ret = bmm2.GetTiling(bmm2TilingData);
    } else {
        if ((isDNoTail) || (splitS2 == 0)) {
            ret = bmm2.SetFixSplit(sOuterFactor, dSplitFactor);
        } else {
            ret = bmm2.SetFixSplit(sOuterFactor, tilingData.promptAttentionBaseParams.get_alignedHeadSize());
        }
        OPS_ERR_IF(ret != 0,
                   OPS_REPORT_VECTOR_INNER_ERR("PromptFlashAttention", "bmm2 SetFixSplit failed, ret = %d!", ret),
                   return false);
        ret = bmm2.GetTiling(bmm2TilingData);
    }
    OPS_ERR_IF(ret != 0,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParamsPtr->opName, "bmm2 set GetTiling failed, l1SizeRemain = %ld, l0CSize = %ld, sOuterFactor = %u, sInnerFactor = %u, autoBaseMNK = %d, ret = %d!",
        l1SizeRemain, l0CSize, sOuterFactor, sInnerFactor, autoBaseMNK, ret),
        return false);
    bmm2TilingData.set_shareMode(0);
    bmm2TilingData.set_shareL1Size(l1SizeRemain);
    bmm2TilingData.set_shareL0CSize(l0CSize);
    OPS_ERR_IF(ret != 0,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParamsPtr->opName, "bmm2 set shareL0CSize failed, l1SizeRemain = %ld, l0CSize = %ld, sOuterFactor = %u, sInnerFactor = %u, autoBaseMNK = %d, ret = %d!",
        l1SizeRemain, l0CSize, sOuterFactor, sInnerFactor, autoBaseMNK, ret),
        return false);
    bmm2TilingData.set_shareUbSize(0);
    return true;
}

bool PromptFlashAttentionTiling::PromptFlashAttentionComputeCVDiffParams(PromptFlashAttentionTilingData& tilingData,
    int64_t ubSize, int64_t l1Size, int64_t l0CSize, uint32_t typeByteSize, uint32_t& sOuterFactor, uint32_t &sInnerFactor,
    uint32_t maskTypeSize, uint32_t &softmaxSOuterFactor) {
    bool res = false;
    int32_t l1SizeRemain = l1Size;
    AdjustBasicBlock(tilingData, sOuterFactor);

    if (inputType == ge::DT_INT8) {
        res = FindOptimalTilingSouter(tilingData, sOuterFactor, sInnerFactor, softmaxSOuterFactor, ubSize, typeByteSize, maskTypeSize);
    } else {
        res = FindOptimalTilingBasicBLock(tilingData, sOuterFactor, sInnerFactor, softmaxSOuterFactor, ubSize, typeByteSize, maskTypeSize);
    }
    OPS_ERR_IF(res == false, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParamsPtr->opName,
        "FindOptimalTilingBasicBLock failed!"),
        return false);

    // kvcache antiquant tiling
    if (enableKVAntiquant) {
        int32_t sKvAntiquantFactor = sInnerFactor;
        uint32_t kvAntiquantApiSizeMax = 0;
        uint32_t kvAntiquantApiSize = 0;
        auto srcShape = Shape({sKvAntiquantFactor, tilingData.promptAttentionBaseParams.get_alignedHeadSize()});
        auto scaleShape = Shape({1, tilingData.promptAttentionBaseParams.get_alignedHeadSize()});
        int64_t ubSizeRemainTmp = ubSizeRemain;
        do {
            srcShape = Shape({sKvAntiquantFactor, tilingData.promptAttentionBaseParams.get_alignedHeadSize()});
            GetAscendAntiQuantMaxMinTmpSize(srcShape, scaleShape, false, ge::DT_INT8, inputType, kvAntiquantApiSizeMax, kvAntiquantApiSize);
            // scale offset fp16, 2 is used for alignment
            ubSizeRemain = ubSizeRemainTmp - kvAntiquantApiSize - tilingData.promptAttentionBaseParams.get_alignedHeadSize() * 2 * FLOAT16SIZE -
                (sKvAntiquantFactor * tilingData.promptAttentionBaseParams.get_alignedHeadSize() * (INT8SIZE + FLOAT16SIZE) * 1); // Input/output
            if (ubSizeRemain < 0) {
                sKvAntiquantFactor -= 1;
            }
        } while (ubSizeRemain < 0 && sKvAntiquantFactor > 0);
        OPS_ERR_IF(sKvAntiquantFactor <= 0,
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParamsPtr->opName, "cannot find valid sKvAntiquantFactor!"),
            return false);
        tilingData.promptAttentionTensorSizeRect.set_kvAntiquantUbSize(sKvAntiquantFactor *
            tilingData.promptAttentionBaseParams.get_alignedHeadSize());
        tilingData.promptAttentionSingleCoreParams.set_kvAntiquantSInnerSize(sKvAntiquantFactor);
    }

    const uint32_t dSplitFactorBmm2 = 128U;
    res = PromptFlashAttentionCheckBmm1(tilingData, tilingData.bmm1TilingDataRect,
            l1SizeRemain, l0CSize, sOuterFactor, sInnerFactor, true, true);
    OPS_ERR_IF(res == false, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParamsPtr->opName,
        "PromptFlashAttentionCheckBmm1 failed!"),
        return false);

    res = PromptFlashAttentionCheckBmm2(tilingData, tilingData.bmm2TilingDataRect,
            l1SizeRemain, l0CSize, sOuterFactor, sInnerFactor, dSplitFactorBmm2, true, true);
    OPS_ERR_IF(res == false, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParamsPtr->opName,
        "PromptFlashAttentionCheckBmm2 failed!"),
        return false);

    return true;
}

void PromptFlashAttentionTiling::GetPreNextTokensLeftUp(PromptFlashAttentionTilingData& tilingData,
    uint32_t actualSeqLength, uint32_t actualSeqLengthKV, int64_t& preTokensLeftUp, int64_t& nextTokensLeftUp) {
    PromptAttentionBaseParams* baseParams = &tilingData.promptAttentionBaseParams;
    int64_t sparsePreTokens = baseParams->get_preTokens();
    int64_t sparseNextTokens = baseParams->get_nextTokens();
    if (baseParams->get_sparseMode() == SPARSE_MODE_RIGHT_DOWN) {
        preTokensLeftUp = SPARSE_MODE_INT_MAX;
        nextTokensLeftUp = (int64_t)actualSeqLengthKV - (int64_t)actualSeqLength;
    } else if (baseParams->get_sparseMode() == SPARSE_MODE_BAND) {
        preTokensLeftUp = sparsePreTokens - (int64_t)actualSeqLengthKV + (int64_t)actualSeqLength;
        nextTokensLeftUp = sparseNextTokens + (int64_t)actualSeqLengthKV - (int64_t)actualSeqLength;
    } else {
        preTokensLeftUp = sparsePreTokens;
        nextTokensLeftUp = sparseNextTokens;
    }
}

void PromptFlashAttentionTiling::ComputeSplitSeqOneN(uint32_t actualSeqLength, uint32_t actualSeqLengthKV, uint32_t curCoreNum,
    uint32_t sOuterSize, uint32_t& coreIndex, int64_t nextTokensLeftUp, int64_t preTokensLeftUp, int64_t outerBlockNums,
    uint32_t* coreSOuterIndexEnd, uint32_t* coreSOuterIndexStart) {
    int64_t outerBlockFirstColNums = (preTokensLeftUp < static_cast<int32_t>(actualSeqLength)) ?
                                     ((preTokensLeftUp + sOuterSize - 1) / sOuterSize + 1) : outerBlockNums;
    int64_t outerBlockLeftDownFirstColNums = outerBlockNums - outerBlockFirstColNums;
    int64_t leftDownBlockNums = (outerBlockLeftDownFirstColNums + 1) * outerBlockLeftDownFirstColNums / 2;

    int64_t innerBlockNums = (actualSeqLengthKV + sOuterSize - 1) / sOuterSize;
    int64_t innerBlockFirstRowNums = (nextTokensLeftUp < static_cast<int32_t>(actualSeqLengthKV)) ?
                                     ((nextTokensLeftUp + sOuterSize - 1) / sOuterSize + 1) : innerBlockNums;
    int64_t innerBlockRightUpFirstRowNums = innerBlockNums - innerBlockFirstRowNums;
    int64_t rightUpBlockNums = (innerBlockRightUpFirstRowNums + 1) * innerBlockRightUpFirstRowNums / 2;

    int64_t toCalcBlockNums = innerBlockNums * outerBlockNums - rightUpBlockNums - leftDownBlockNums;
    double perWeight = static_cast<double>(toCalcBlockNums) / static_cast<double>(curCoreNum);

    int64_t curWeight = 0;
    int64_t sInnerBlockNums = 0;
    int64_t sInnerIndexStart = 0;
    int64_t sInnerIndexEnd = innerBlockFirstRowNums;

    for (uint32_t sOuterIndex = 0; sOuterIndex < outerBlockNums; sOuterIndex++) {
        sInnerIndexStart = (sOuterIndex < outerBlockFirstColNums) ? 0 : (sInnerIndexStart + 1);
        sInnerBlockNums = sInnerIndexEnd - sInnerIndexStart;
        curWeight += sInnerBlockNums;
        if (curWeight >= (perWeight * (coreIndex + 1))) {
            coreSOuterIndexEnd[coreIndex] = sOuterIndex;
            coreIndex++;
            coreSOuterIndexStart[coreIndex] = sOuterIndex;
            if (coreIndex >= curCoreNum - 1) {
                coreSOuterIndexEnd[coreIndex] = outerBlockNums;
                break;
            }
        }
        sInnerIndexEnd = std::min(innerBlockNums, sInnerIndexEnd + 1);
    }
}

void PromptFlashAttentionTiling::PromptFlashAttentionSplitSeqOneN(PromptFlashAttentionTilingData& tilingData,
    bool isVectorCore) {
    PromptAttentionBaseParams* baseParams = &tilingData.promptAttentionBaseParams;
    PromptAttentionSingleCoreParams* singleCoreParams = &tilingData.promptAttentionSingleCoreParams;
    PromptAttentionSeqParams* seqParams = &tilingData.promptAttentionSeqParams;

    uint32_t actualSeqLength = baseParams->get_seqSize();
    uint32_t actualSeqLengthKV = baseParams->get_seqInnerSize();
    int64_t preTokensLeftUp = 0;
    int64_t nextTokensLeftUp = 0;
    uint32_t curCoreNum = coreNum;
    GetPreNextTokensLeftUp(tilingData, actualSeqLength, actualSeqLengthKV, preTokensLeftUp, nextTokensLeftUp);

    uint32_t sOuterSize = singleCoreParams->get_singleProcessSOuterSize();
    // When viewed from the perspective of a cube, sOuter * 2 is used for kernel partitioning,
    // and within each cube kernel, 2 vector kernels still receive sOuter.
    if (!isVectorCore) {
        sOuterSize = sOuterSize * CV_RATIO; // 2 : sOuter * 2 is used for kernel partitioning.
        curCoreNum = curCoreNum / CV_RATIO; // 2 : within each cube kernel, 2 vector kernels still receive sOuter.
    }

    uint32_t coreSOuterIndexStart[50] = {0};
    uint32_t coreSOuterIndexEnd[50] = {0};
    uint32_t coreIndex = 0;
    int64_t outerBlockNums = (actualSeqLength + sOuterSize - 1) / sOuterSize;

    ComputeSplitSeqOneN(actualSeqLength, actualSeqLengthKV, curCoreNum, sOuterSize, coreIndex, nextTokensLeftUp,
        preTokensLeftUp, outerBlockNums, coreSOuterIndexEnd, coreSOuterIndexStart);

    // The situation where the nuclear allocation is not full.
    coreSOuterIndexEnd[coreIndex] = outerBlockNums;
    seqParams->set_coreSeqPosStart(coreSOuterIndexStart);
    seqParams->set_coreSeqPosEnd(coreSOuterIndexEnd);
    uint32_t actualCoreNums = coreIndex + 1;
    if (!isVectorCore) {
        actualCoreNums = actualCoreNums * 2;  // 2 : Split core
    }
    singleCoreParams->set_actualCoreNums(actualCoreNums);
}

void PromptFlashAttentionTiling::SplitNSNewParamsCompute(PromptAttentionBaseParams* baseParams,
    PromptAttentionSingleCoreParams* singleCoreParams, std::vector<uint32_t>& sInnerLoopTimes,
    std::vector<uint32_t>& sOuterBlockNums, int64_t& totalBlockWight, int64_t& nextTokensPerBatch,
    std::vector<int64_t>& actualSeqLengths, std::vector<int64_t>& actualSeqLengthsKV) {
    uint32_t arrayLen = baseParams->get_dimNumOfseq();
    std::vector<uint32_t> accumSOuterTilingNums(static_cast<size_t>(arrayLen), 0U);
    int64_t totalOuterBlockNum = 0;
    uint32_t preAccumSOuterNum = 0U;
    uint32_t multiSmaxsInnerLoopTimes = 0U;
    uint32_t sInnerPrefixLoopTimes = (static_cast<uint32_t>(actualSharedPrefixLen) +
        singleCoreParams->get_singleProcessSInnerSize() - 1) / (singleCoreParams->get_singleProcessSInnerSize());
    for (uint32_t i = LOOP_BEGIN_NUM; i < arrayLen; i++) {
        int64_t seqLen = actualSeqLengths[i];
        int64_t subSeqInnerLen = actualSeqLengthsKV[i];
        sOuterBlockNums[i] = (seqLen + singleCoreParams->get_singleProcessSOuterSize() - 1) /
            (singleCoreParams->get_singleProcessSOuterSize());
        sInnerLoopTimes[i] = (subSeqInnerLen + singleCoreParams->get_singleProcessSInnerSize() - 1) /
            (singleCoreParams->get_singleProcessSInnerSize()) + sInnerPrefixLoopTimes;
        accumSOuterTilingNums[i] = (sOuterBlockNums[i] * baseParams->get_headNumSize()) + preAccumSOuterNum;
        preAccumSOuterNum = accumSOuterTilingNums[i];

        multiSmaxsInnerLoopTimes = std::max(multiSmaxsInnerLoopTimes, sInnerLoopTimes[i]);

        if (baseParams->get_sparseMode() == SPARSE_MODE_RIGHT_DOWN) {
            nextTokensPerBatch = subSeqInnerLen + actualSharedPrefixLen - seqLen;
        } else {
            nextTokensPerBatch = baseParams->get_nextTokens();
        }

        if (seqLen % singleCoreParams->get_singleProcessSOuterSize() != 0) {
            isSOuterNoTail = false;
        }
        if (subSeqInnerLen % singleCoreParams->get_singleProcessSInnerSize() != 0) {
            isSInnerNoTail = false;
        }
        totalOuterBlockNum += sOuterBlockNums[i];
        if (nextTokensPerBatch == 0) {
            totalBlockWight += (static_cast<int64_t>(sOuterBlockNums[i]) + 1) * static_cast<int64_t>(sOuterBlockNums[i]) / NUM_2;  // div 2
        } else {
            totalBlockWight += static_cast<int64_t>(sOuterBlockNums[i]) * static_cast<int64_t>(sInnerLoopTimes[i]);
        }
    }
    singleCoreParams->set_multiSmaxsInnerLoopTimes(multiSmaxsInnerLoopTimes);
}

void PromptFlashAttentionTiling::PromptFlashAttentionSplitNSNew(ContextParamsForPFATiling& contextKeyParams,
    PromptFlashAttentionTilingData& tilingData, std::vector<int64_t>& actualSeqLengths, std::vector<int64_t>& actualSeqLengthsKV) {
    PromptAttentionBaseParams* baseParams = &tilingData.promptAttentionBaseParams;

    uint32_t arrayLen = baseParams->get_dimNumOfseq();
    std::vector<uint32_t> sInnerLoopTimes(static_cast<size_t>(arrayLen), 0U);
    std::vector<uint32_t> sOuterBlockNums(static_cast<size_t>(arrayLen), 0U);

    int64_t totalBlockWight = 0;
    int64_t nextTokensPerBatch = 0;

    SplitNSNewParamsCompute(baseParams, &tilingData.promptAttentionSingleCoreParams, sInnerLoopTimes, sOuterBlockNums,
        totalBlockWight, nextTokensPerBatch, actualSeqLengths, actualSeqLengthsKV);
    // The tiling structure element length needs to greater than or equal to the length specified by TILING_DATA_FIELD_DEF_ARR.
    // If the tiling structure definition specifies a length of 50,
    // the vector definition needs to compare its size with coreNum and take the larger value.

    const size_t tilingElementArrayLen = (static_cast<size_t>(coreNum) > 50UL) ? static_cast<size_t>(coreNum) : 50UL;
    std::vector<uint32_t> coreSposEnd(tilingElementArrayLen, 0U);
    std::vector<uint32_t> coreSposStart(tilingElementArrayLen, 0U);
    std::vector<uint32_t> coreSidEnd(tilingElementArrayLen, 0U);
    std::vector<uint32_t> coreSidStart(tilingElementArrayLen, 0U);
    std::vector<uint32_t> coreNidEnd(tilingElementArrayLen, 0U);
    std::vector<uint32_t> coreNidStart(tilingElementArrayLen, 0U);
    // The temporary algorithm needs to be optimized.
    float coreWightTarget = (float(totalBlockWight * baseParams->get_headNumSize()) / float(coreNum));
    int curCore = 0;

    int curWight = 0;
    for (uint32_t i = LOOP_BEGIN_NUM; i < baseParams->get_headNumSize(); i++) {
        for (uint32_t j = 0; j < arrayLen; j++) {
            nextTokensPerBatch = (baseParams->get_sparseMode() == SPARSE_MODE_RIGHT_DOWN) ? (actualSeqLengthsKV[j] +
                actualSharedPrefixLen - actualSeqLengths[j]) : baseParams->get_nextTokens();
            for (uint32_t k = 0; k < sOuterBlockNums[j]; k++) {
                int64_t dif = int64_t(coreWightTarget * float(curCore + 1)) - curWight;
                int64_t curWightPlus = (nextTokensPerBatch == 0) ? k + 1 : sInnerLoopTimes[j];
                if (curWightPlus - dif > dif) {
                    coreNidEnd[curCore] = (j == 0) ? i : i + 1;
                    coreSidEnd[curCore] = (k == 0) ? ((j == 0) ? arrayLen : j) : j + 1;
                    coreSposEnd[curCore] = (k == 0) ? ((j == 0) ? sOuterBlockNums[arrayLen-1] : sOuterBlockNums[j-1]) : k;
                    curCore += 1;
                    coreNidStart[curCore] = i;
                    coreSidStart[curCore] = j;
                    coreSposStart[curCore] = k;
                }
                curWight += curWightPlus;
            }
        }
    }

    coreNidEnd[curCore] = (baseParams->get_headNumSize());
    coreSidEnd[curCore] = arrayLen;
    coreSposEnd[curCore] = sOuterBlockNums[arrayLen-1];

    // Temporary reuse
    PromptAttentionSeqParams* seqParams = &tilingData.promptAttentionSeqParams;
    seqParams->set_CoreHeadNumTail(coreNidStart.data());
    seqParams->set_actualS1(coreNidEnd.data());
    seqParams->set_actualCoreNums(coreSidStart.data());
    seqParams->set_singleCoreHeadNumSize(coreSidEnd.data());
    seqParams->set_coreSeqPosStart(coreSposStart.data());
    seqParams->set_coreSeqPosEnd(coreSposEnd.data());

    (&tilingData.promptAttentionSingleCoreParams)->set_actualCoreNums(curCore + 1);
}

uint32_t PromptGcd(uint32_t a, uint32_t b) {
    if ((b == 0) || (a % b == 0)) {
        return b;
	}
    return PromptGcd(b, a % b);
}

void PromptFlashAttentionTiling::PromptFlashAttentionSplitNS(ContextParamsForPFATiling& contextKeyParams,
    PromptFlashAttentionTilingData& tilingData, std::vector<int64_t>& actualSeqLengths) {
    PromptAttentionSingleCoreParams* singleCoreParams = &tilingData.promptAttentionSingleCoreParams;
    PromptAttentionBaseParams* baseParams = &tilingData.promptAttentionBaseParams;
    PromptAttentionSeqParams* seqParams = &tilingData.promptAttentionSeqParams;

    uint32_t arrayLen = baseParams->get_dimNumOfseq();

    std::vector<uint32_t> coreHeadNumTail(arrayLen, 0U);
    std::vector<uint32_t> actualS1(arrayLen, 0U);
    std::vector<uint32_t> singleCoreHeadNumSize(arrayLen, 0U);
    std::vector<uint32_t> actualCoreNums(arrayLen, 0U);

    uint32_t multiSmaxsInnerLoopTimes = 0;

    std::vector<uint32_t> sInnerLoopTimes(arrayLen, 0U);
    std::vector<uint32_t> sOuterBlockNums(arrayLen, 0U);

    for (uint32_t i = LOOP_BEGIN_NUM; i < arrayLen; i++) {
        sOuterBlockNums[i] = (actualSeqLengths[i] + singleCoreParams->get_singleProcessSOuterSize() - 1) /
            (singleCoreParams->get_singleProcessSOuterSize());
        sInnerLoopTimes[i] = (actualSeqLengths[i] + singleCoreParams->get_singleProcessSInnerSize() - 1) /
            (singleCoreParams->get_singleProcessSInnerSize());

        multiSmaxsInnerLoopTimes = std::max(multiSmaxsInnerLoopTimes, sInnerLoopTimes[i]);

        isSOuterNoTail = ((actualSeqLengths[i] % singleCoreParams->get_singleProcessSOuterSize()) != 0) ? false : true;
        isSInnerNoTail = ((actualSeqLengths[i] % singleCoreParams->get_singleProcessSInnerSize()) != 0) ? false : true;

        // Two strategies 1. gcd average core 2. Abandoning some core components
        uint32_t headNumSize = baseParams->get_headNumSize();
        uint32_t n1 = PromptGcd(coreNum, headNumSize);
        if (headNumSize / n1 > sOuterBlockNums[i]) {
            // Abandoning some cores or N-dimensional partitioning
            if (headNumSize > coreNum) {
                singleCoreHeadNumSize[i] = headNumSize / coreNum;
                coreHeadNumTail[i] = headNumSize % coreNum;
                actualS1[i] = 1;
                actualCoreNums[i] = coreNum;
            } else {
                singleCoreHeadNumSize[i] = 1;
                coreHeadNumTail[i] = 0;
                actualS1[i] = coreNum / headNumSize;
                actualCoreNums[i] = actualS1[i] * headNumSize;
            }
        } else { // gcd average core
            uint32_t s1 = (coreNum / n1);
            singleCoreHeadNumSize[i] = (headNumSize / n1);
            coreHeadNumTail[i] = 0;
            actualS1[i] = s1;
            actualCoreNums[i] = (n1 * actualS1[i]);
        }
    }
    seqParams->set_singleCoreHeadNumSize(singleCoreHeadNumSize.data());
    seqParams->set_actualS1(actualS1.data());
    seqParams->set_CoreHeadNumTail(coreHeadNumTail.data());
    seqParams->set_actualCoreNums(actualCoreNums.data());

    singleCoreParams->set_multiSmaxsInnerLoopTimes(multiSmaxsInnerLoopTimes);
}

void PromptFlashAttentionTiling::PromptFlashAttentionInitSoftmaxLseOutputSplit(int64_t totalSize,
    PromptFlashAttentionTilingData &tilingData) {
    PromptAttentionInitOutputParams *initParams = &tilingData.promptAttentionInitOutputParams;
    initParams->set_totalSoftMaxLseOutputSize(totalSize);
}

size_t PromptFlashAttentionTiling::GetPFAWorkSpaceSize(PromptFlashAttentionTilingData& tilingData) {
    size_t sysWorkspaceSize, workspaceSize;
    const uint64_t defaultSysWorkspaceSize910B = 16U * 1024U * 1024U;
    uint64_t maxSpmSize = tilingData.promptAttentionTensorSizeRect.get_spmTmpSize();
    sysWorkspaceSize = defaultSysWorkspaceSize910B; // sys workspace size default value
    if (tilingMod == TilingMod::CVDIFF) {
        int64_t mm1ResSize = tilingData.promptAttentionSingleCoreParams.get_singleProcessSOuterSize() * \
            tilingData.promptAttentionSingleCoreParams.get_singleProcessSInnerSize();
        int64_t mm2ResSize = tilingData.promptAttentionSingleCoreParams.get_singleProcessSOuterSize() * \
            tilingData.promptAttentionBaseParams.get_headSize();
        // 2:use 2mm ub
        workspaceSize = sysWorkspaceSize + coreNum * softmaxDataTypeSize * (maxSpmSize + mm1ResSize * NUM_2 + mm2ResSize * NUM_2);

        if (enableKVAntiquant) {
            int32_t KvAntiquantSize = tilingData.promptAttentionSingleCoreParams.get_singleProcessSInnerSize() * \
                tilingData.promptAttentionBaseParams.get_alignedHeadSize();
            workspaceSize += coreNum * dataTypeSize * KvAntiquantSize * 2; // key value, 2 is used to ensure alignment
        }
        if (enablePA) {
            // 2 bmm, db, ensure alignment of each structure 64B, dcci cacheline needs
            workspaceSize += static_cast<uint64_t>(coreNum) * 2 * 2 * 64;
        }
    } else {
        workspaceSize = sysWorkspaceSize + coreNum * softmaxDataTypeSize * (maxSpmSize + \
            tilingData.promptAttentionTensorSizeRect.get_bmm2ResUbSize() + \
            tilingData.promptAttentionTensorSizeRect.get_mmResUbSize() * \
            tilingData.promptAttentionSingleCoreParams.get_multiSmaxsInnerLoopTimes());
    }
    return workspaceSize;
}

void PromptFlashAttentionTiling::UpdateTilingKeyFlag(ContextParamsForPFATiling& contextKeyParams, uint64_t& tilingKey) {
    uint64_t binaryFlag = 0;
    auto queryDtype = contextKeyParams.inputDataType;
    auto kvDtype = contextKeyParams.kDataType;

    if ((queryDtype == ge::DT_FLOAT16) && (kvDtype == ge::DT_INT8)) {
        binaryFlag += 8;
        // 4bit flag bit, the leftmost side indicates whether to perform inverse quantization operation,
        // with a corresponding value of 2**3 = 8, and the remaining 3bit is reserved
    }
    // If inverse quantization is performed, tilingKey should increase by 8*100000000000.
    tilingKey += (binaryFlag * 100000000000);
    return;
}

ge::graphStatus PromptFlashAttentionTiling::SetPlatMemoryInfo(ContextParamsForPFATiling& contextKeyParams) {
    // In subsequent rectification, contextKeyParams will be written as a member variable of the class.
    auto compileInfoPtr = contextKeyParams.compileInfoPtr;
    contextKeyParamsPtr = &contextKeyParams;

    OPS_ERR_IF(compileInfoPtr == nullptr,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "compileInfoPtr is null"),
        return ge::GRAPH_FAILED);

    coreNum = compileInfoPtr->aivNum;
    OPS_ERR_IF(coreNum == 0,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "coreNum is 0"),
        return ge::GRAPH_FAILED);
    aivNum = compileInfoPtr->aivNum;
    OPS_ERR_IF(aivNum == 0,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "aivNum is 0"),
        return ge::GRAPH_FAILED);
    aicNum = compileInfoPtr->aicNum;
    OPS_ERR_IF(aicNum == 0,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "aicNum is 0"),
        return ge::GRAPH_FAILED);

    ascendPlatformInfo.socVersion = compileInfoPtr->socShortName;
    ascendPlatformInfo.l1Size = compileInfoPtr->l1Size;
    ascendPlatformInfo.l0CSize = compileInfoPtr->l0CSize;
    ascendPlatformInfo.l0ASize = compileInfoPtr->l0ASize;
    ascendPlatformInfo.l0BSize = compileInfoPtr->l0BSize;
    ascendPlatformInfo.ubSize = compileInfoPtr->ubSize;

    OPS_LOG_I(contextKeyParams.opName, "ascendPlatformInfo:aivNum = %u, aicNum = %u, l1Size = %llu, l0CSize = %llu,"
        "l0ASize = %llu, l0BSize = %llu, ubSize = %llu!", aivNum, aicNum, compileInfoPtr->l1Size, compileInfoPtr->l0CSize,
        compileInfoPtr->l0ASize, compileInfoPtr->l0BSize, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PromptFlashAttentionTiling::SetAttributeInfo(ContextParamsForPFATiling& contextKeyParams) {
    // antiquant check
    if (contextKeyParams.hasKeyAntiquantScale || contextKeyParams.hasValueAntiquantScale) {
        enableKVAntiquant = false;
    } else {
        if (contextKeyParams.inputDataType == ge::DT_FLOAT16 && contextKeyParams.kDataType == ge::DT_INT8){
            enableKVAntiquant = true;
        }
        OPS_ERR_IF(contextKeyParams.inputDataType == ge::DT_BF16 && contextKeyParams.kDataType == ge::DT_INT8,
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "keyAntiquantScale and valueAntiquantScale should not be null, when data type of query is bf16 and data type of key/value is int8"),
            return ge::GRAPH_FAILED);
    }

    // prefix check
    isKVHasPrefix = (contextKeyParams.keySharedPrefix != nullptr) &&
        (contextKeyParams.valueSharedPrefix != nullptr) ? true : false;
    OPS_ERR_IF((!isKVHasPrefix && ((contextKeyParams.keySharedPrefix != nullptr) ||
        contextKeyParams.valueSharedPrefix != nullptr)), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
        "when system prefix is used, key_shared_prefix and value_shared_prefix are required!"),
        return ge::GRAPH_FAILED);

    // actSeqLen check
    const gert::Tensor* actSeqLenData = contextKeyParams.actualSeqenceLengthQ;
    const gert::Tensor* actSeqLenDataKV = contextKeyParams.actualSeqenceLengthKV;
    actSeqLenDims = (actSeqLenData != nullptr) ? actSeqLenData->GetShapeSize() : 0;
    actSeqLenKVDims = (actSeqLenDataKV != nullptr) ? actSeqLenDataKV->GetShapeSize() : 0;
    enableActSeqLen = !((actSeqLenDims == 0) || (actSeqLenData == nullptr) ||
        (actSeqLenData->GetData<int64_t>() == nullptr));
    enableActSeqLenKV = !((actSeqLenKVDims == 0) || (actSeqLenDataKV == nullptr) ||
        (actSeqLenDataKV->GetData<int64_t>() == nullptr));

    // PA check
    if (contextKeyParams.blockTable != nullptr) {
        OPS_ERR_IF(contextKeyParams.blockSize == nullptr, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "blockSize can't be null when PA enable"),
            return ge::GRAPH_FAILED);
        enablePA = true;
    }

    // Pse
    const gert::StorageShape* pseShiftShape = contextKeyParams.pseShiftShape;
    if ((contextKeyParams.fromTilingSink == 0) && (contextKeyParams.pseShift != nullptr) &&
        (pseShiftShape != nullptr) && (pseShiftShape->GetStorageShape().GetShapeSize() > 0)) {
        enablePseShift = true;
    }

    // innerprecise, 910B defaults to high-performance.
    const int64_t* innerPrecisePtr = contextKeyParams.innerPrecisePtr;
    innerPrecise = innerPrecisePtr != nullptr ? *innerPrecisePtr : HIGH_PERFORMANCE;

    // mask check
    const gert::StorageShape* attenMaskShape = contextKeyParams.attentionMaskShape;
    enableMask = (contextKeyParams.attentionMask != nullptr) && (attenMaskShape != nullptr) &&
        (attenMaskShape->GetStorageShape().GetShapeSize() != 0);

    // sparsemode check
    const int32_t* sparseMode = contextKeyParams.sparseMode;
    isDefaultSparseMode = (sparseMode == nullptr) || ((sparseMode != nullptr) && (*sparseMode == SPARSE_MODE_NO_MASK));

    // tensorlist check
    enableTensorList = contextKeyParams.isKvContinuous == 1 ? false : true;

    // LeftPadding check
    enableLeftPadding = ((contextKeyParams.queryPaddingSize != nullptr) || (contextKeyParams.kvPaddingSize != nullptr));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PromptFlashAttentionTiling::CheckEmptyTensor(ContextParamsForPFATiling& contextKeyParams,
    PromptFlashAttentionTilingData& tilingData) {
    if (!CheckNonEmptyShapeExceptions(contextKeyParams, contextKeyParams.queryInputShape, "query")){
        return ge::GRAPH_FAILED;
    }
    if (!CheckNonEmptyShapeExceptions(contextKeyParams, contextKeyParams.keyInputShape, "key")){
        return ge::GRAPH_FAILED;
    }
    if (!CheckNonEmptyShapeExceptions(contextKeyParams, contextKeyParams.valueInputShape, "value")){
        return ge::GRAPH_FAILED;
    }
    if (!CheckNonEmptyShapeExceptions(contextKeyParams, contextKeyParams.outputShape, "output")){
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PromptFlashAttentionTiling::CheckIO(ContextParamsForPFATiling& contextKeyParams,
    PFAShapeInfo& queryShapeInfo) {
    const gert::StorageShape* queryShape = contextKeyParams.queryInputShape;
    const gert::StorageShape* outShape = contextKeyParams.outputShape;

    // check dtype
    if (!CheckIODataType(contextKeyParams)) {
        return ge::GRAPH_FAILED;
    }

    // check layout
    OPS_ERR_IF((!SetInputLayout(contextKeyParams.layout)),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "Invalid input layout:%s.", contextKeyParams.layout),
        return ge::GRAPH_FAILED);

    // check query shape size and bnsd
    OPS_ERR_IF((!GetAndCheckShape(contextKeyParams, queryShapeInfo, queryShape, "query")),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "Get and check empty query shape failed."),
        return ge::GRAPH_FAILED);

    // check query and output consistency
    OPS_ERR_IF((!CheckQueryOutParamsConsistency(contextKeyParams, queryShape, outShape)),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "Query and output consistency check failed."),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PromptFlashAttentionTiling::CheckKV(ContextParamsForPFATiling& contextKeyParams,
    PFAShapeInfo& keyShapeInfo, PFAShapeInfo& valueShapeInfo) {
    const gert::StorageShape* keyShape = contextKeyParams.keyInputShape;
    const gert::StorageShape* valueShape = contextKeyParams.valueInputShape;

    // check dtype
    if (!CheckKVDataType(contextKeyParams)) {
        return ge::GRAPH_FAILED;
    }

    // check key shape size and bnsd
    OPS_ERR_IF((!enablePA && !GetAndCheckShape(contextKeyParams, keyShapeInfo, keyShape, "key")),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "Get and check empty key shape failed."),
        return ge::GRAPH_FAILED);

    // check key and value consistency
    OPS_ERR_IF((!CheckKeyValueParamsConsistency(contextKeyParams, keyShapeInfo, valueShapeInfo, keyShape, valueShape)),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "Key and value consistency check failed."),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PromptFlashAttentionTiling::CheckQueryAndKey(ContextParamsForPFATiling& contextKeyParams,
    PFAShapeInfo& queryShapeInfo, PFAShapeInfo& keyShapeInfo, PromptFlashAttentionTilingData& tilingData) {
    // check numhead ratio
    if (!SetAndCheckHeadNumRatio(contextKeyParams, tilingData)) {
        return ge::GRAPH_FAILED;
    }

    // check b and s for not PA
    OPS_ERR_IF((contextKeyParams.fromTilingSink == 0) && (queryShapeInfo.b != keyShapeInfo.b) &&
        (!enableTensorList) && (!enablePA), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
        "query batch must be equal to key/value batch, query batch = %u , key/value batch = %u .",
        queryShapeInfo.b, keyShapeInfo.b), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PromptFlashAttentionTiling::CheckQuant(ContextParamsForPFATiling& contextKeyParams,
    PFAShapeInfo& queryShapeInfo, PFAShapeInfo& keyShapeInfo, PromptFlashAttentionTilingData& tilingData) {
    const gert::StorageShape* deqScale1Shape = contextKeyParams.deqScale1Shape;
    const gert::StorageShape* quantScale1Shape = contextKeyParams.scale1Shape;
    const gert::StorageShape* deqScale2Shape = contextKeyParams.deqScale2Shape;

    // int8 quant/dequant check
    if (inputType == ge::DT_INT8) {
        OPS_ERR_IF((deqScale1Shape == nullptr) || (quantScale1Shape == nullptr) || (deqScale2Shape == nullptr),
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "dequant scale or first quant scale is nullptr when input type is int8."),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF((deqScale1Shape != nullptr && deqScale1Shape->GetStorageShape().GetShapeSize() == 0) ||
            (quantScale1Shape != nullptr && quantScale1Shape->GetStorageShape().GetShapeSize() == 0) ||
            (deqScale2Shape != nullptr && deqScale2Shape->GetStorageShape().GetShapeSize() == 0),
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "dequant scale or first quant scale is empty tensor when input type is int8."),
            return ge::GRAPH_FAILED);
    }
    OPS_ERR_IF(((contextKeyParams.inputDataType == ge::DT_INT8) && (contextKeyParams.outputDataType == ge::DT_FLOAT16) &&
        ((contextKeyParams.scale2Shape != nullptr) || (contextKeyParams.offset2Shape != nullptr))),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "When query dtype is int8 and output dtype is fp16, quantScale2 and quantOffset2 should be null."),
        return ge::GRAPH_FAILED);

    // quant/dequant dtype check
    if ((inputType == ge::DT_FLOAT16) && (outputType == ge::DT_INT8)) {
        OPS_ERR_IF((deqScale1Shape != nullptr) || (quantScale1Shape != nullptr) || (deqScale2Shape != nullptr),
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "When input dtype is fp16 and output dtype is int8, PFA inputs "
                "dequantScale1, quantScale1 and dequantScale2 should be null."),
            return ge::GRAPH_FAILED);
    }

    // post-quant check
    OPS_ERR_IF(!CheckPostQuantParams(contextKeyParams, queryShapeInfo.h, queryShapeInfo.n),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "post quant params check failed!"),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(enableKVAntiquant && !CheckAntiquantParamsShape(contextKeyParams, keyShapeInfo.n, keyShapeInfo.d,
        keyShapeInfo.h, tilingData), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "post quant params check failed!"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PromptFlashAttentionTiling::CheckPrefix(ContextParamsForPFATiling& contextKeyParams,
    PFAShapeInfo& queryShapeInfo, PFAShapeInfo& keyShapeInfo, PFAShapeInfo& valueShapeInfo,
    PromptFlashAttentionTilingData& tilingData) {
    PFAShapeInfo prefixShapeInfo;
    tilingData.promptAttentionBaseParams.set_prefixSeqInnerSize(0);
    if (!isKVHasPrefix) {
        tilingData.promptAttentionBaseParams.set_isActualSharedPrefixLenNull(1);
        actualSharedPrefixLen = 0;
        return ge::GRAPH_SUCCESS;
    }
    // The prefix does not support tensorlist, PA, or left padding
    OPS_ERR_IF(enableTensorList, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "when tensorlist is used, system prefix is not supported!"),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(enableLeftPadding, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "when system prefix is used, leftpadding is not supported!"),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF((contextKeyParams.inputDataType == ge::DT_INT8) && (contextKeyParams.kDataType == ge::DT_INT8),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "when system prefix is used, query and key/value should not both be int8!"),
        return ge::GRAPH_FAILED);

    // get prefix shape
    const gert::StorageShape* queryShape = contextKeyParams.queryInputShape;
    const gert::StorageShape* keyShape = contextKeyParams.keyInputShape;

    OPS_ERR_IF(!GetAndCheckPrefixShape(contextKeyParams, queryShapeInfo, prefixShapeInfo, queryShape, tilingData),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "Get and check prefix shape failed."),
        return ge::GRAPH_FAILED);

    // check prefix kv consistency
    OPS_ERR_IF(!CheckKeyValuePrefixConsistency(contextKeyParams, keyShape),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "key value prefix consistency check failed."),
        return ge::GRAPH_FAILED);

    // check actSharedPrefix
    if ((contextKeyParams.fromTilingSink == 0U) && (contextKeyParams.actualSharedPrefixLen != nullptr) &&
        (contextKeyParams.actualSharedPrefixLen->GetStorageShape().GetShapeSize() > 0) &&
        !CheckActSharedPrefix(contextKeyParams, prefixShapeInfo.s, keyShapeInfo.s)) {
        tilingData.promptAttentionBaseParams.set_isActualSharedPrefixLenNull(0);
    } else {
        tilingData.promptAttentionBaseParams.set_isActualSharedPrefixLenNull(1);
        actualSharedPrefixLen = prefixShapeInfo.s;
    }
    tilingData.promptAttentionBaseParams.set_prefixSeqInnerSize(prefixShapeInfo.s);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PromptFlashAttentionTiling::CheckActSeqLen(ContextParamsForPFATiling& contextKeyParams,
    PFAShapeInfo& queryShapeInfo, PFAShapeInfo& keyShapeInfo, PromptFlashAttentionTilingData& tilingData) {
    const gert::Tensor* actSeqLen = contextKeyParams.actualSeqenceLengthQ;
    const gert::Tensor* actSeqLenKV = contextKeyParams.actualSeqenceLengthKV;

    int64_t actSeqTmp = 0;
    constexpr int64_t actSeqLenDimsQMin = 1; // The length of actualSeqQ is 1
    constexpr int64_t actSeqLenDimsKVMin = 1; // The length of actualSeqKV is 1

    if (enableActSeqLen) {   // check the length of actual_seq_lengthsQ, whether is 1 or batch size
        OPS_ERR_IF((actSeqLenDims < queryShapeInfo.b) && (actSeqLenDims > actSeqLenDimsQMin),
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "Dim(%ld) of actual_seq_lengths must equal to 1 or greater than or equal to batch size(%u)!",
                actSeqLenDims, queryShapeInfo.b),
            return ge::GRAPH_FAILED);
        uint32_t actSeqLengthSize = std::min(static_cast<uint32_t>(actSeqLenDims), queryShapeInfo.b);
        for (uint32_t i = LOOP_BEGIN_NUM; i < actSeqLengthSize; ++i) {
            actSeqTmp = static_cast<int64_t>(actSeqLen->GetData<int64_t>()[i]);
            OPS_ERR_IF(actSeqTmp < 0 || actSeqTmp > queryShapeInfo.s, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "Actual_seq_lengths[%u](%ld) must be in range[0, %u]!", i, actSeqTmp, queryShapeInfo.s),
                return ge::GRAPH_FAILED);
        }
    }

    if (enableActSeqLenKV) { // check the length of actual_seq_lengthsKV,whether is 1 or batch size
        OPS_ERR_IF((actSeqLenKVDims < queryShapeInfo.b) && (actSeqLenKVDims > actSeqLenDimsKVMin),
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "Dim(%ld) of actSeqLen kv must equal to 1 or greater than or equal to batch size(%u)!",
                actSeqLenKVDims, queryShapeInfo.b),
            return ge::GRAPH_FAILED);
        uint32_t actSeqLengthKVSize = std::min(static_cast<uint32_t>(actSeqLenKVDims), queryShapeInfo.b);
        for (uint32_t i = LOOP_BEGIN_NUM; i < actSeqLengthKVSize; ++i) {
            actSeqTmp = static_cast<int64_t>(actSeqLenKV->GetData<int64_t>()[i]);
            OPS_ERR_IF(((inputLayout == InputLayout::BSND) || (inputLayout == InputLayout::BSH)) && !enableTensorList &&
                (actSeqTmp < 0 || actSeqTmp > contextKeyParams.kTensorList[i]->GetStorageShape().GetDim(1)),
                OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "Actual_seq_lengths_kv[%u](%ld) must be in range[0, %ld]!",
                    i, actSeqTmp, contextKeyParams.kTensorList[i]->GetStorageShape().GetDim(1)),
                return ge::GRAPH_FAILED);
            OPS_ERR_IF((inputLayout != InputLayout::BSND) && (inputLayout != InputLayout::BSH) && !enableTensorList &&
                ((actSeqTmp < 0) || (actSeqTmp > contextKeyParams.kTensorList[i]->GetStorageShape().GetDim(2))),
                OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                    "Actual_seq_lengths_kv[%u](%ld) must be in range[0, %ld]!", i, actSeqTmp,
                    contextKeyParams.kTensorList[i]->GetStorageShape().GetDim(2)),
                return ge::GRAPH_FAILED);
            }
        }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PromptFlashAttentionTiling::CheckPATypeAndShape(ContextParamsForPFATiling& contextKeyParams,
    PFAShapeInfo& queryShapeInfo, PromptFlashAttentionTilingData& tilingData) {
    // The interception that is mutually exclusive with the left padding has been implemented in FIA.
    OPS_ERR_IF(enableTensorList,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "not support tensorlist when blockTable is not null"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape* blockTableShape = contextKeyParams.blockTableShape;
    // check empty
    OPS_ERR_IF((((blockTableShape != nullptr) && (blockTableShape->GetStorageShape().GetShapeSize() == 0)) ||
        (blockTableShape == nullptr)),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "blockTable can't be empty when PA enable"),
        return ge::GRAPH_FAILED);

    // check Dtype
    ge::DataType blockTableType = contextKeyParams.blockTableType;
    OPS_ERR_IF((blockTableType != ge::DT_INT32),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "blockTable only support int32 when PA enable"),
        return ge::GRAPH_FAILED);

    // check block table shape
    const int32_t* blockSize = contextKeyParams.blockSize;
    // Tiling sinking scene, workspace needs to be calculated, at this time, blockTableDim2 * blockSize is used as S2.
    blockTableDim2 = static_cast<int32_t>(blockTableShape->GetStorageShape().GetDim(1));
    OPS_ERR_IF((*blockSize % BLOCK_SIZE_BASE != 0 || *blockSize < BLOCK_SIZE_BASE || *blockSize > BLOCK_SIZE_MAX),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "block size(%d) should be a multiple of %d, and can't greater than %d when PA enable",
            *blockSize, BLOCK_SIZE_BASE, BLOCK_SIZE_MAX),
        return ge::GRAPH_FAILED);
    if (contextKeyParams.fromTilingSink != 0) {
        S2 = blockTableDim2 * (*blockSize);
        return ge::GRAPH_SUCCESS;
    }
    if (!CheckBlockTableShape(contextKeyParams, queryShapeInfo, blockSize, blockTableShape, tilingData)) {
        return ge::GRAPH_FAILED;
    }

    tilingData.promptAttentionBaseParams.set_PAlayoutType(PAlayoutType);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PromptFlashAttentionTiling::CheckPseShiftTypeAndShape(ContextParamsForPFATiling& contextKeyParams,
    uint32_t b, uint32_t n, uint32_t s1, uint32_t s2) {
    const gert::StorageShape* pseShiftShape = contextKeyParams.pseShiftShape;
    if (!CheckNonEmptyShapeExceptions(contextKeyParams, pseShiftShape, "pseShift")) {
        return ge::GRAPH_FAILED;
    }
    pseShiftElemType = contextKeyParams.pseShiftDataType;

    OPS_ERR_IF((inputType == ge::DT_FLOAT16 && pseShiftElemType != ge::DT_FLOAT16),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "q type is fp16, but pse shift type is not fp16, pse shift type = %s",
            g_strDataTypePfa.at(ValidPfaDataType(pseShiftElemType)).c_str()),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((inputType == ge::DT_BF16 && pseShiftElemType != ge::DT_BF16),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "q type is bf16, but pse shift type is not bf16, pse shift type = %s",
            g_strDataTypePfa.at(ValidPfaDataType(pseShiftElemType)).c_str()),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((inputType == ge::DT_INT8 && pseShiftElemType != ge::DT_FLOAT16),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "q type is int8, but pse shift type is not fp16, pse shift type = %s",
            g_strDataTypePfa.at(ValidPfaDataType(pseShiftElemType)).c_str()),
        return ge::GRAPH_FAILED);

    if (pseShiftElemType == ge::DT_FLOAT16) {
        pseShiftElemSize = FLOAT16SIZE;
    } else if (pseShiftElemType == ge::DT_BF16) {
        pseShiftElemSize = BFLOAT16SIZE;
    }
    pseShiftTypeByteNum = BYTE_BLOCK / pseShiftElemSize;

    size_t pseShiftDim = pseShiftShape->GetStorageShape().GetDimNum();
    OPS_ERR_IF((pseShiftDim != PSE_SHIFT_DIM),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
        "pse shift shape must be 4 dimension, rather than %zu dimension", pseShiftDim),
        return ge::GRAPH_FAILED);

    pseShiftBatch = pseShiftShape->GetStorageShape().GetDim(0);
    int64_t pseShiftN = pseShiftShape->GetStorageShape().GetDim(1); // 1: The sirst dimension is N.
    pseShiftS1 = pseShiftShape->GetStorageShape().GetDim(2); // 2: The second dimension is S1.
    pseShiftS2 = pseShiftShape->GetStorageShape().GetDim(3); // 3: The third dimension is S2.
    OPS_ERR_IF(((pseShiftBatch != 1 && pseShiftBatch != b) || (pseShiftN != n) || (pseShiftS1 < s1) || (pseShiftS2 < s2)),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "pse shift shape must be [1 or %u, %u, >=%u, >=%u], but now it is [%ld, %ld, %ld, %ld]",
            b, n ,s1, s2, pseShiftBatch, pseShiftN, pseShiftS1, pseShiftS2),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PromptFlashAttentionTiling::CheckInnerPrecise(ContextParamsForPFATiling& contextKeyParams,
    uint32_t d, PromptFlashAttentionTilingData& tilingData) {
    // 0: Invalid plural number; 4: Invalid if greater than or equal to 4; 0,1,2,3 are effective values for innerPrecise.
    if (innerPrecise >= 4) {
        OPS_LOG_W(contextKeyParams.opName, "innerPrecise [%u] should be 0,1,2,3, please check.", innerPrecise);
    }
    // Determine if the bit1 bit of innerPrecise requires invalid correction.
    if ((innerPrecise >> 1) & 1) {
        tilingData.promptAttentionBaseParams.set_isRowInvalid(1U);
    } else {
        tilingData.promptAttentionBaseParams.set_isRowInvalid(0U);
    }
    // Determine the bit0 bit of innerPrecise, high-performance or high-precision mode.
    innerPrecise = ((innerPrecise >> 0) & 1) ? HIGH_PERFORMANCE : HIGH_PRECISION;

    // FP16 pse is forced to enter high-precision mode.
    if ((contextKeyParams.pseShift != nullptr) && (inputType == ge::DT_FLOAT16) && (innerPrecise == HIGH_PERFORMANCE)) {
        innerPrecise = HIGH_PRECISION;
        OPS_LOG_W(contextKeyParams.opName, "when the input is fp16, the mode is forcibly switched to high-precision!");
    }
    if (inputType != ge::DT_FLOAT16) {
        OPS_LOG_W(contextKeyParams.opName, "innerPrecise will not take effect when input type is %s!",
            g_strDataTypePfa.at(ValidPfaDataType(inputType)).c_str());
    }
    if (((inputType == ge::DT_FLOAT16) && (innerPrecise == HIGH_PERFORMANCE)) || (inputType == ge::DT_INT8)) {
        softmaxDataTypeSize = FLOAT16SIZE; // The default size is fp32.
    }
    // High-precision currently only supports FP16, aligned at 32/2=16.
    const uint32_t precisionBlockEleCut = BYTE_BLOCK / FLOAT16SIZE;
    OPS_ERR_IF(((inputType == ge::DT_FLOAT16) && (innerPrecise == HIGH_PRECISION) && (d % precisionBlockEleCut) != 0),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "d should be align when high precision, d = %u", d),
        // d will be padded here and the original value cannot be obtained, so it will not be printed
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PromptFlashAttentionTiling::CheckMaskTypeAndShape(ContextParamsForPFATiling& contextKeyParams,
    PromptFlashAttentionTilingData& tilingData) {
    const gert::StorageShape* attenMaskShape = contextKeyParams.attentionMaskShape;
    OPS_ERR_IF((attenMaskShape->GetStorageShape().GetShapeSize() == gert::Shape::kInvalidDimValue),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "Shape size of attenMask is overflow."),
        return ge::GRAPH_FAILED);

    auto maskDataType = contextKeyParams.maskDataType;
    std::vector<ge::DataType> allowedMaskDtypes = {ge::DT_FLOAT16, ge::DT_BOOL, ge::DT_INT8, ge::DT_UINT8};
    std::vector<uint32_t> maskTypeSizeArray = {FLOAT16SIZE, BOOLSIZE, INT8SIZE, UINT8SIZE};

    auto maskTypeCheck = std::find(allowedMaskDtypes.begin(), allowedMaskDtypes.end(), maskDataType);

    OPS_ERR_IF((maskTypeCheck == allowedMaskDtypes.end()), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
        "maskType(%s) should be DT_FLOAT16, DT_BOOL, DT_INT8 and DT_UINT8",
        g_strDataTypePfa.at(ValidPfaDataType(maskDataType)).c_str()),
        return ge::GRAPH_FAILED);
    int32_t maskTypeIndex = std::distance(allowedMaskDtypes.begin(), maskTypeCheck);
    maskElemSize = maskTypeSizeArray[maskTypeIndex];

    // When in fp16 high-precision mode, the mask type only supports bool or int8.
    OPS_ERR_IF(((inputType == ge::DT_FLOAT16) && (innerPrecise == HIGH_PRECISION)) &&
        (maskDataType != ge::DT_BOOL) && (maskDataType != ge::DT_INT8) && (maskDataType != ge::DT_UINT8),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "maskType[%s] should be bool, int8 or uint8 when precision mode",
            g_strDataTypePfa.at(ValidPfaDataType(maskDataType)).c_str()),
        return ge::GRAPH_FAILED);
    // When bf16, the mask type only supports bool or int8.
    OPS_ERR_IF((inputType == ge::DT_BF16) && (maskDataType != ge::DT_BOOL) &&
        (maskDataType != ge::DT_INT8) && (maskDataType != ge::DT_UINT8),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
        "maskType[%s] should be bool, int8 or uint8 when input type is bfloat16",
        g_strDataTypePfa.at(ValidPfaDataType(maskDataType)).c_str()),
        return ge::GRAPH_FAILED);

    int64_t maskKVsSize = 2048; // 2048 : default the last frist dim.
    int64_t maskQsSize = 2048; // 2048 : default the last second dim.
    // 1: last frist dim, 2: last second dim
    maskKVsSize = attenMaskShape->GetStorageShape().GetDim(attenMaskShape->GetStorageShape().GetDimNum() - 1);
    maskQsSize = attenMaskShape->GetStorageShape().GetDim(attenMaskShape->GetStorageShape().GetDimNum() - 2);

    tilingData.promptAttentionBaseParams.set_maskKVsSize(maskKVsSize);
    tilingData.promptAttentionBaseParams.set_maskQsSize(maskQsSize);
    return ge::GRAPH_SUCCESS;
}

Status PromptFlashAttentionTiling::CheckSparseMode(ContextParamsForPFATiling& contextKeyParams,
    uint32_t s, PromptFlashAttentionTilingData& tilingData) {
    const int32_t* sparseMode = contextKeyParams.sparseMode;
    const int64_t* nextTokens = contextKeyParams.nextToken;
    const int64_t* preTokens = contextKeyParams.preToken;

    bool sparseCheck = false;
    if (sparseMode != nullptr) {
        sparseCheck = ((*sparseMode != SPARSE_MODE_NO_MASK) && (*sparseMode != SPARSE_MODE_LEFT_UP) &&
            (*sparseMode != SPARSE_MODE_RIGHT_DOWN) && (*sparseMode != SPARSE_MODE_ALL_MASK) &&
            (*sparseMode != SPARSE_MODE_BAND));
        OPS_ERR_IF(sparseCheck, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "sparse_mode = %d is out of range.", *sparseMode),
            return ge::GRAPH_FAILED);
    }
    const gert::StorageShape* attenMaskShape = contextKeyParams.attentionMaskShape;
    SetSparseModeData(contextKeyParams, attenMaskShape, tilingData, sparseMode, preTokens, nextTokens);

    OPS_ERR_IF(((attenMaskShape != nullptr) && (sparseMode != nullptr) && (*sparseMode == SPARSE_MODE_BAND) &&
        (*preTokens < 0 && *nextTokens < 0)), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "preTokens and nextTokens must not be negative in band mode, preTokens = %ld, nextTokens = %ld.",
            *preTokens, *nextTokens),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((sparsePreTokens < 0) && (sparseNextTokens < 0),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "preTokens and nextokens cannot neither be negative number, preTokens = %d, nextTokens = %d.",
            sparsePreTokens, sparseNextTokens),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF((sparseNextTokens * (-1)) > sparsePreTokens, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
        "nexttoken line should be higher than pretoken line."),
		return ge::GRAPH_FAILED);

    OPS_ERR_IF(isDefaultSparseMode && (sparseNextTokens < 0) && (sparseNextTokens * (-1)) >= (int32_t)s,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "nextTokens absolute value should be smaller than length of q, nextTokens = %d, length of q = %u.",
            sparseNextTokens, s),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(isDefaultSparseMode && (sparsePreTokens < 0) && (sparsePreTokens * (-1) >=
        ((int32_t)S2 + (int32_t)actualSharedPrefixLen)),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "preToken absolute value should be smaller than length of k and v "
            "(length of k and v + length of prefix when enable prefix), "
            "preTokens = %d, seqLengthKV = %u, actualSharedPrefixLen = %u", sparsePreTokens, S2, actualSharedPrefixLen),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF((outputType == ge::DT_INT8 && isBandMode && ((sparsePreTokens < 0) || sparseNextTokens < 0)),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "When output type is int8, sparse mode = 4, preTokens (%d) or nextTokens (%d) cannot be negative.",
            sparsePreTokens, sparseNextTokens),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PromptFlashAttentionTiling::CheckPACrossover(ContextParamsForPFATiling& contextKeyParams,
    PFAShapeInfo& queryShapeInfo, PFAShapeInfo& keyShapeInfo, PromptFlashAttentionTilingData& tilingData) {
    if (enablePA) {
        OPS_ERR_IF((isKVHasPrefix),
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "when system prefix is used, page attention is not supported!"),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF((enableKVAntiquant),
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "not support antiquant when blockTable is not null"),
            return ge::GRAPH_FAILED);
        OPS_ERR_IF((!enableActSeqLenKV && (contextKeyParams.fromTilingSink == 0)),
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "actual seq length kv can't be null when blockTable is not null"),
            return ge::GRAPH_FAILED);
    }
    if (enableActSeqLenKV && !enableTensorList) {
        const gert::Tensor* actSeqLenKV = contextKeyParams.actualSeqenceLengthKV;
        uint32_t actSeqLenKVSize = std::min(static_cast<uint32_t>(actSeqLenKVDims), queryShapeInfo.b);
        for (uint32_t i = LOOP_BEGIN_NUM; i < actSeqLenKVSize; ++i) {
            int64_t actSeqKVTmp = static_cast<int64_t>(actSeqLenKV->GetData<int64_t>()[i]);
            OPS_ERR_IF(!enablePA && (actSeqKVTmp < 0 || actSeqKVTmp > keyShapeInfo.s),
                OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                    "Actual_seq_lengths_kv[%u](%ld) must be in range[0, %u]!", i, actSeqKVTmp, keyShapeInfo.s),
                return ge::GRAPH_FAILED);
            OPS_ERR_IF(enablePA && (actSeqKVTmp < 0), OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "Actual_seq_lengths_kv[%u](%ld) must >= 0", i, actSeqKVTmp),
                return ge::GRAPH_FAILED);
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PromptFlashAttentionTiling::CheckMaskCrossover(ContextParamsForPFATiling& contextKeyParams,
    PFAShapeInfo& queryShapeInfo, PromptFlashAttentionTilingData& tilingData) {
    auto maskDataType = contextKeyParams.maskDataType;
    const int32_t* sparseMode = contextKeyParams.sparseMode;

    // When sparse=2, 3, 4, the mask type only supports bool, int8, uint8
    OPS_ERR_IF(((sparseMode != nullptr) && ((*sparseMode == SPARSE_MODE_LEFT_UP) ||
        (*sparseMode == SPARSE_MODE_RIGHT_DOWN) || (*sparseMode == SPARSE_MODE_BAND))) &&
        (maskDataType != ge::DT_BOOL) && (maskDataType != ge::DT_INT8) && (maskDataType != ge::DT_UINT8),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "maskType[%s] should be bool, int8 or uint8 when sparse mode is %d.",
            g_strDataTypePfa.at(ValidPfaDataType(maskDataType)).c_str(), *sparseMode),
        return ge::GRAPH_FAILED);
    // FP16 mask type does not support invalid line correction.
    OPS_ERR_IF((maskDataType == ge::DT_FLOAT16 && tilingData.promptAttentionBaseParams.get_isRowInvalid()),
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "maskType[%s] should not be float16 when innerPrecise = 2 or 3",
            g_strDataTypePfa.at(ValidPfaDataType(maskDataType)).c_str()),
        return ge::GRAPH_FAILED);
    if (!CheckMaskShapeCrossSparse(contextKeyParams, sparseMode, queryShapeInfo.s, S2 + actualSharedPrefixLen,
        queryShapeInfo.b)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PromptFlashAttentionTiling::CheckMultiFeatureCrossover(ContextParamsForPFATiling& contextKeyParams,
    PFAShapeInfo& queryShapeInfo, std::vector<int64_t> actualSeqLengths, std::vector<int64_t> actualSeqLengthsKV,
    PromptFlashAttentionTilingData& tilingData) {
    uint32_t lenDims = queryShapeInfo.b; // The current length of the actSeqLen array is equal to batch size b.

    int64_t preTokensPerbatch = 0;
    int64_t nextTokensPerbatch = 0;
    const gert::Tensor* actSeqLenData = contextKeyParams.actualSeqenceLengthQ;
    const gert::Tensor* actSeqLenDataKV = contextKeyParams.actualSeqenceLengthKV;
    actSeqLenDims = (actSeqLenData != nullptr) ? actSeqLenData->GetShapeSize() : 0;
    actSeqLenKVDims = (actSeqLenDataKV != nullptr) ? actSeqLenDataKV->GetShapeSize() : 0;

    for (uint32_t i = LOOP_BEGIN_NUM; i < lenDims; i++) {
        if (!enableActSeqLen) {
            actualSeqLengths[i] = queryShapeInfo.s;
            middleActualSeqLengths += actualSeqLengths[i];
        } else {
            actualSeqLengths[i] = (actSeqLenDims > 1) ? static_cast<uint32_t>(actSeqLenData->GetData<int64_t>()[i]) :
                static_cast<uint32_t>(actSeqLenData->GetData<int64_t>()[0]);
            if (actualSeqLengths[i] != queryShapeInfo.s) {
                needInit = 1;
                OPS_ERR_IF((sparseNextTokens < 0) && (sparseNextTokens * (-1) >= (int32_t)actualSeqLengths[i]) &&
                    isDefaultSparseMode, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                    "nexttoken absolute value should be smaller than actual length of q, "
                    "nextTokens = %d, actualSeqLengthsQ = %ld", sparseNextTokens, actualSeqLengths[i]),
                    return ge::GRAPH_FAILED);
            }
            middleActualSeqLengths += actualSeqLengths[i];
        }
        if (!enableActSeqLenKV) {       // The user did not input act_seq_kv
            if (!enableTensorList){
                actualSeqLengthsKV[i] = S2;
            } else {
                if ((inputLayout == InputLayout::BSND) || (inputLayout == InputLayout::BSH)) {
                    actualSeqLengthsKV[i] = contextKeyParams.kTensorList[i]->GetStorageShape().GetDim(1);
                } else { // 2: Obtain the second dimension
                    actualSeqLengthsKV[i] = contextKeyParams.kTensorList[i]->GetStorageShape().GetDim(2);
                }
            }
        } else {
            actualSeqLengthsKV[i] = (actSeqLenKVDims > 1) ? static_cast<uint32_t>(actSeqLenDataKV->GetData<int64_t>()[i]) :
                static_cast<uint32_t>(actSeqLenDataKV->GetData<int64_t>()[0]);
            if (actualSeqLengthsKV[i] != S2) {
                needInit = 1;
            }
        }
        OPS_ERR_IF(isDefaultSparseMode && (sparsePreTokens < 0) && \
            (sparsePreTokens * (-1) >= (actualSeqLengthsKV[i] + (int64_t)actualSharedPrefixLen)),
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "preToken absolute value should be smaller than actual length of k and v "
                "(actual length of k and v + length of prefix when enable prefix), preToken = %d,"
                "actual length of k and v = %ld, actual prefix len = %u.",
                sparsePreTokens, actualSeqLengthsKV[i], actualSharedPrefixLen),
            return ge::GRAPH_FAILED);
        if (sparseModeVal == SPARSE_MODE_RIGHT_DOWN) {
            preTokensPerbatch = SPARSE_MODE_INT_MAX;
            nextTokensPerbatch = actualSeqLengthsKV[i] + (int64_t)actualSharedPrefixLen - actualSeqLengths[i];
        } else if (sparseModeVal == SPARSE_MODE_BAND) {
            preTokensPerbatch = sparsePreTokens - actualSeqLengthsKV[i] - (int64_t)actualSharedPrefixLen + actualSeqLengths[i];
            nextTokensPerbatch = sparseNextTokens + actualSeqLengthsKV[i] + (int64_t)actualSharedPrefixLen - actualSeqLengths[i];
        } else {
            preTokensPerbatch = sparsePreTokens;
            nextTokensPerbatch = sparseNextTokens;
        }
        if ((nextTokensPerbatch < 0) ||
            (actualSeqLengths[i] > (actualSeqLengthsKV[i] + (int64_t)actualSharedPrefixLen + preTokensPerbatch))) {
            needInit = 1;
        }
        // If (preTokensPerbatch + actualSeqLengthsKV[i] + actualSharedPrefixLen - actualSeqLengths[i]) < 0 or nextTokensPerbatch < 0,
        // the last few lines or the first few lines of the QKt matrix are not computed.
        bool checkQuantValue = (outputType == ge::DT_INT8) && (contextKeyParams.offset2Shape != nullptr) &&
            (contextKeyParams.offset2Shape->GetStorageShape().GetShapeSize() != 0);
        OPS_ERR_IF((checkQuantValue && ((preTokensPerbatch + actualSeqLengthsKV[i] +
            (int64_t)actualSharedPrefixLen - actualSeqLengths[i] < 0) || (nextTokensPerbatch < 0))),
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "When sparse mode = %d, output dtype is int8, quantOffset2 is not null or empty tensor, "
                "preTokens = %ld and nextTokens = %ld, some rows of the matrix do not participate in the calculation, "
                "the accuracy of the final result will be incorrect. Please see the documentation for more details.",
                sparseModeVal, *contextKeyParams.preToken, *contextKeyParams.nextToken),
            return ge::GRAPH_FAILED);
        OPS_LOG_I(contextKeyParams.opName, "preTokensPerbatch[%u] is %ld, nextTokensPerbatch[%u] is %ld",
                i, preTokensPerbatch, i, nextTokensPerbatch);
        if (!isBandMode && actualSeqLengths[i] > actualSeqLengthsKV[i] + (int64_t)actualSharedPrefixLen + (int64_t)sparsePreTokens) {
            actualSeqLengths[i] = actualSeqLengthsKV[i] + (int64_t)actualSharedPrefixLen + (int64_t)sparsePreTokens;
        }

        OPS_ERR_IF((isBandMode && (sparseNextTokens < 0) &&
            (sparseNextTokens * (-1) >= actualSeqLengthsKV[i] + (int64_t)actualSharedPrefixLen)),
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "nextTokens absolute value should be smaller than actual length of k and v in band mode "
                "(actual length of k and v + length of prefix when enable prefix), "
                "nextTokens = %d, actual length of k and v = %ld, prefix length = %u",
                sparseNextTokens, actualSeqLengthsKV[i], actualSharedPrefixLen),
            return ge::GRAPH_FAILED);

        OPS_ERR_IF((isBandMode && (sparsePreTokens < 0) && (sparsePreTokens * (-1) >= actualSeqLengths[i])),
            OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
                "preTokens absolute value should be smaller than actual length of q in band mode,"
                "preTokens = %d, actual length of q = %ld", sparsePreTokens, actualSeqLengths[i]),
            return ge::GRAPH_FAILED);

        if (isBandMode && actualSeqLengths[i] > actualSeqLengthsKV[i] + (int64_t)actualSharedPrefixLen + preTokensPerbatch) {
            actualSeqLengths[i] = actualSeqLengthsKV[i] + (int64_t)actualSharedPrefixLen + preTokensPerbatch;
        }

        OPS_LOG_I(contextKeyParams.opName,
            "actualSeqLengths[%u] is %ld, actualSeqLengthsKV[%u] is %ld, actualSharedPrefixLen is %u, needInit is %u",
            i, actualSeqLengths[i], i, actualSeqLengthsKV[i], actualSharedPrefixLen, needInit);

        tilingData.promptAttentionInitOutputParams.set_needInit(needInit);
    }
    return ge::GRAPH_SUCCESS;
}

bool PromptFlashAttentionTiling::AdjustCVTiling(uint32_t d, uint32_t n, int64_t middleActualSeqLengths,
    int64_t ubSize, int64_t l1Size, int64_t l0CSize, uint32_t maskElemSize, uint32_t& sOuterFactor,
    uint32_t& sInnerFactor,  PromptFlashAttentionTilingData& tilingData) {
    // D is not split, S2 is fixed and cut into 128 sizes, S1 adjusts the size for splitting
    uint32_t minFactor = 128U;       // Souter
    uint32_t rectangleFactor = 128U; // Sinner
    uint32_t seqFactorThreshold = 128U;
    uint32_t dSplitFactor = d;

    const uint32_t littleDLimit = 64;
    if ((tilingData.promptAttentionBaseParams.get_useMask() == 0) && (d <= littleDLimit)) {
        // If attentionMask is not configured, it can save UB space for softmax calculation
        // In this scenario, when d is relatively small,
        // the size of the basic block Sinner can be adjusted to 256 to improve computational performance
        rectangleFactor = 256;
    }
    // Strategy: When there are not enough sub cores, halve the initial value of the souter to a minimum of 32
    while (n * middleActualSeqLengths / seqFactorThreshold <= coreNum) {
        seqFactorThreshold = seqFactorThreshold / 2;  // div 2
        if (seqFactorThreshold <= 32) { // Minimum to 32
            break;
        }
    }

    std::queue<uint32_t> rectangleQueue;
    GetRectangleFactor(seqFactorThreshold, rectangleQueue);
    minFactor = rectangleQueue.front();

    while (true) {
        bool updateDivRect = false;
        if (PromptFlashAttentionCheckArgsLegal(tilingData, ubSize, l1Size, l0CSize,
            softmaxDataTypeSize, minFactor, rectangleFactor, updateDivRect, maskElemSize, dSplitFactor)) {
            break;
        }
        if (updateDivRect) {
            rectangleQueue.pop();
            if (rectangleQueue.size() == 0) {
                return false;
            }
            minFactor = (rectangleQueue.front());
        }
    }
    sOuterFactor = minFactor;
    sInnerFactor = rectangleFactor;
    return true;
}

bool PromptFlashAttentionTiling::AdjustCVTilingCVDiff(int64_t ubSize, int64_t l1Size, int64_t l0CSize, uint32_t maskElemSize,
    uint32_t& sOuterFactor, uint32_t& sInnerFactor, uint32_t& softmaxSOuterFactor, PromptFlashAttentionTilingData& tilingData) {
    // New softmax tiling strategy, unified big tiling for mm1 mm2 (e.g. mm1=256x512, mm2=256xhead_size),
    // softmax calculates multiple long tiling based on the UB space by horizontally cutting the big tiling into multiple long tiling (e.g. softmax=32x512).
    // Softmax calculates multiple long tiling based on the UB space by horizontally slicing big tiling (e.g. softmax=32x512).
    uint32_t minFactor = CVDIFF_SOUTER_FACTOR_DEFAULT;
    uint32_t rectangleFactor = CVDIFF_SINNER_FACTOR_DEFAULT;
    const uint32_t softmaxUbSize = CVDIFF_MM1RES_UB_SIZE;
    if ((tilingData.promptAttentionBaseParams.get_seqInnerSize() <= CVDIFF_SMALL_KV_THRESHOLDS) && (inputType != ge::DT_INT8)) {
        rectangleFactor = CVDIFF_SINNER_FACTOR_SMALL_KVS;
    }

    softmaxSOuterFactor = softmaxUbSize / rectangleFactor;

    if (((inputType == ge::DT_FLOAT16) && (innerPrecise == HIGH_PRECISION)) || (inputType == ge::DT_BF16)) {  // When high-precision mode or BF16 takes effect, adjust the starting tiling block.
        if (tilingData.promptAttentionBaseParams.get_alignedHeadSize() >= 200) {           // D: [200, ...)
            softmaxSOuterFactor = 8;   // 8:   Adjust softmaxSOuter to 8.
        } else if (tilingData.promptAttentionBaseParams.get_alignedHeadSize() >= 128) {    // D: [128, 200)
            softmaxSOuterFactor = 8;   // 8:   Adjust softmaxSOuter to 8
        } else if (tilingData.promptAttentionBaseParams.get_alignedHeadSize() >= 32) {     // D: [32, 128)
            softmaxSOuterFactor = 16;  // 16:  Adjust softmaxSOuter to 16.
        } else {                                                                           // D: (0, 32)
            softmaxSOuterFactor = 32;  // 32:  Adjust softmaxSOuter to 32
        }
        minFactor = (tilingData.promptAttentionBaseParams.get_alignedHeadSize() >= 200) ? 64 : 128;
        rectangleFactor = 512;     // 512: Adjust the size of the basic block Sinner to 512
    }
    if (enablePA) {
        minFactor = 64;  // In the PA scenario, Souter starts cutting from 64 and tries to ensure that Sinner does not cut, so that Single is a multiple of blockSize
    }
    if (tilingData.promptAttentionBaseParams.get_seqSize() <= CVDIFF_SMALL_QS_THRESHOLDS) {   // Minimum basic block size.
        minFactor = CVDIFF_SMALL_QS_THRESHOLDS;  // Reduce S1 to avoid unnecessary calculation of mm1
        // Only in scenes without masks can it be set to 2048.
        if ((tilingData.promptAttentionBaseParams.get_seqInnerSize() > CVDIFF_SINNER_FACTOR_SMALL_QS) && (tilingData.promptAttentionBaseParams.get_useMask() == 0)) {
            rectangleFactor = CVDIFF_SINNER_FACTOR_SMALL_QS;   // Increase S2 to improve softmax throughput.
        }
        softmaxSOuterFactor = softmaxUbSize / rectangleFactor;

        // Reduce softmaxouter to the true souter.
        if ( tilingData.promptAttentionBaseParams.get_seqSize() < softmaxSOuterFactor) {
            softmaxSOuterFactor = tilingData.promptAttentionBaseParams.get_seqSize();
        }
    }

    if (enableKVAntiquant) {
        uint32_t sInnerMax = 1024 * 256 / tilingData.promptAttentionBaseParams.get_alignedHeadSize();   // The increase in workspace should not exceed 50M
        sInnerMax = (sInnerMax + THIRTY_ONE) / UB_ALIGN * UB_ALIGN;
        rectangleFactor = rectangleFactor > sInnerMax ? sInnerMax : rectangleFactor;
        softmaxSOuterFactor = softmaxUbSize / rectangleFactor;
    }

    bool res = PromptFlashAttentionComputeCVDiffParams(tilingData, ubSize, l1Size, l0CSize,
        softmaxDataTypeSize, minFactor, rectangleFactor, maskElemSize, softmaxSOuterFactor);
    OPS_ERR_IF(!res, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParamsPtr->opName, "PromptFlashAttentionComputeCVDiffParams failed!"),
        return false);

    sOuterFactor = minFactor;
    sInnerFactor = rectangleFactor;

    return true;
}

bool PromptFlashAttentionTiling::TilingGetTilingKeyAttentionAscendC(uint64_t& tilingKey,
    ContextParamsForPFATiling& contextKeyParams, PromptFlashAttentionTilingData &tilingData) {
    auto inputDataType = contextKeyParams.inputDataType; // input q
    auto attenMaskElemType = contextKeyParams.maskDataType;
    auto outputDataType = contextKeyParams.outputDataType; // output tensor
    tilingData.promptAttentionBaseParams.set_attenMaskElemType(attenMaskElemType);

    tilingKey = 0U;
    // If not in CV diff template,when there is a tail block, tilingKey should increase by 1.
    tilingKey += (tilingMod == TilingMod::CVDIFF) || (isSOuterNoTail && isSInnerNoTail && isDNoTail) ? 0U : 1U;
    tilingKey += inputDataType == ge::DT_BF16 ? 100U : 0U; // When the input qkv is BF16, add 100.
    tilingKey += inputDataType == ge::DT_INT8 ? 200U : 0U; // When the input qkv is INT8, add 200.
    // 1002: Add 1000 when using CV diff; Without distinguishing between tail and no tail, add 2 uniformly.
    tilingKey += tilingMod == TilingMod::CVDIFF ? 1002U : 0U;
    tilingKey += outputDataType == ge::DT_INT8 ? 20000U : 0U; // When output is INT8, add 20000.

    if (!useNewTiling) {
        return true; // The old template does not consider NSD differences, only 0, 1, 100, 101
    }
    tilingKey += 10U; // New Template 10、11、15、16、110、111、115、116.
    tilingKey += (inputLayout == InputLayout::BNSD) ? 5U : 0U;

    // The KV cache inverse quantization for CV diff currently only handles the case where Q in the CV diff template is FP16.
    if ((inputDataType == ge::DT_FLOAT16 || inputDataType == ge::DT_BF16) && (tilingMod == TilingMod::CVDIFF)) {
        tilingKey = 1012; // 1012：CV diff, +1000; new_tiling, +10; not distinguishing between tail and total, +2.
        // fp16 high precision mode, regarded as a type 600.
        tilingKey += ((inputDataType == ge::DT_FLOAT16) && (innerPrecise == HIGH_PRECISION)) ? 600 : 0;
        tilingKey += (inputDataType == ge::DT_BF16) ? 100 : 0; // 100: bf16
        // When the output dtype is bf16, tilingKey should increase by 10000.
        tilingKey += (outputDataType == ge::DT_BF16) ? 10000 : 0;
        // 20000: The situation of outputDataType == ge::DT_INT8
        tilingKey += (outputDataType == ge::DT_INT8) ? 20000 : 0;
        // When the inputLayout is BSH or BSND, plus 100000.
        tilingKey += ((inputLayout == InputLayout::BSH) || (inputLayout == InputLayout::BSND)) ? 100000 : 0;
        // Only enable matmul tiling optimization, do not enable l1reuse, add 1000000,
        // mutually exclusive with the following situation of 2000000.
        tilingKey += ((splitCoreMode != SplitCoreMode::SPLIT_NBS_CUBE && splitCoreMode != SplitCoreMode::SPLIT_ONEN_CUBE) &&
            enableMatmulNorm ? 1000000 : 0);
        // l1reuse defaults to enabling matmul tiling optimization, with an additional 2000000,
        // which is mutually exclusive from the 1000000 situation mentioned above.
        tilingKey += ((splitCoreMode == SplitCoreMode::SPLIT_NBS_CUBE ||
            splitCoreMode == SplitCoreMode::SPLIT_ONEN_CUBE) ? 2000000 : 0);
        // Determine whether to perform inverse quantization and generate a binary number
        // by combining it with the remaining reserved bits, and take its decimal representation.
        UpdateTilingKeyFlag(contextKeyParams, tilingKey);
    }
    if (enablePA) {
        tilingKey += 10000000; // 10000000: the situation of PA
    }

    if (isKVHasPrefix) {
        tilingKey += 100000000; // 100000000: the situation of prefix
    }

    return true;
};

bool PromptFlashAttentionTiling::PromptFlashAttentionApiTiling(PromptFlashAttentionTilingData& tilingData,
    uint32_t typeSize) {
    auto softmaxShapeRect = Shape({softmaxSOuterFactorTiling, softmaxSInnerFactorTiling});

    SoftMaxTilingFunc(softmaxShapeRect, sizeof(float), ubSizeRemain + apiTmpSize, tilingData.softmaxTilingDataRect);
    SoftMaxFlashV2TilingFunc(softmaxShapeRect, softmaxDataTypeSize, sizeof(float), ubSizeRemain + apiTmpSize,
        tilingData.softmaxFlashTilingDataRect, true, true);

    auto transposeSrcShapeRect = Shape({1, 1, sOuterFactorTiling, tilingData.promptAttentionBaseParams.get_headSize()});
    auto transposeDstShape = Shape({tilingData.promptAttentionBaseParams.get_batchSize(),
        tilingData.promptAttentionBaseParams.get_headNumSize(), tilingData.promptAttentionBaseParams.get_seqSize(),
        tilingData.promptAttentionBaseParams.get_headSize() * tilingData.promptAttentionBaseParams.get_headNumSize()});

    GetDataCopyTransposeTiling(transposeDstShape, transposeSrcShapeRect, typeSize, tilingData.transposeTilingDataRect);
    return true;
}

ge::graphStatus PromptFlashAttentionTiling::AdjustTilingData(ContextParamsForPFATiling& contextKeyParams,
    PFAShapeInfo& queryShapeInfo, PromptFlashAttentionTilingData& tilingData) {
    uint32_t sOuterFactor = 0;
    uint32_t sInnerFactor = 0;
    uint32_t softmaxSInnerFactor = 0;
    uint32_t softmaxSOuterFactor = 0;

    // Currently, there will be no D splitting scenario, and split D = 0 is default when splitting.
    auto compileInfoPtr = contextKeyParams.compileInfoPtr;
    if (tilingMod == TilingMod::CVSAME) {
        OPS_ERR_IF(queryShapeInfo.b > 128, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "when D axis size(%u) is unaligend with 32 bytes, batch size(%u) can not larger than 128.",
            queryShapeInfo.d, queryShapeInfo.b),
            return ge::GRAPH_FAILED);
        auto ret = AdjustCVTiling(queryShapeInfo.d, queryShapeInfo.n, middleActualSeqLengths, compileInfoPtr->ubSize,
            compileInfoPtr->l1Size, compileInfoPtr->l0CSize, maskElemSize, sOuterFactor, sInnerFactor, tilingData);
        OPS_ERR_IF(!ret, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "adjust tiling fail"),
            return ret);
        softmaxSOuterFactor = sOuterFactor;
        softmaxSInnerFactor = sInnerFactor;
    } else {
        auto ret = AdjustCVTilingCVDiff(compileInfoPtr->ubSize, compileInfoPtr->l1Size, compileInfoPtr->l0CSize,
            maskElemSize, sOuterFactor, sInnerFactor, softmaxSOuterFactor, tilingData);
        OPS_ERR_IF(!ret, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName,
            "adjust tiling cv diff fail"),
            return ret);
        softmaxSInnerFactor = sInnerFactor;
    }

    tilingData.promptAttentionBaseParams.set_softmaxOuterSize(softmaxSOuterFactor);
    tilingData.promptAttentionSingleCoreParams.set_singleProcessSOuterSize(sOuterFactor);
    tilingData.promptAttentionSingleCoreParams.set_singleProcessSInnerSize(sInnerFactor);
    tilingData.promptAttentionBaseParams.set_splitS2(splitS2);
    tilingData.promptAttentionBaseParams.set_splitD(splitD);

    sOuterFactorTiling = sOuterFactor;
    softmaxSInnerFactorTiling = softmaxSInnerFactor;
    softmaxSOuterFactorTiling = softmaxSOuterFactor;
    return ge::GRAPH_SUCCESS;
}


void PromptFlashAttentionTiling::GetTilingDataParams(PFAShapeInfo& queryShapeInfo, uint32_t sKV,
    PromptFlashAttentionTilingData& tilingData) {
    // Determine whether to add new tiling.
    uint32_t isActualSeqLengthsKVNull = tilingData.promptAttentionBaseParams.get_isActualSeqLengthsKVNull();
    if ((inputLayout != InputLayout::BNSD) && (tilingData.promptAttentionBaseParams.get_headNumRatio() == 1) &&
        (queryShapeInfo.b == 1) && (sKV != queryShapeInfo.s) && ((queryShapeInfo.n % coreNum == 0) &&
        (S2 < CVDIFF_S2_THRESHOLDS)) && isActualSeqLengthsKVNull == 1) {
        useNewTiling = false;
    }
    if (((inputType == ge::DT_FLOAT16) && (innerPrecise == HIGH_PRECISION)) || (enablePA)) {
        useNewTiling = true; // High-precision mode does not follow the old template.
    }

    // Only applicable to scenarios where bs=1 currently, awaiting optimization.
    if (((needInit == 1) || (queryShapeInfo.b != 1)) || (tilingData.promptAttentionBaseParams.get_headNumRatio() != 1)) {
        useBalanceTiling = false;
    }
}

ge::graphStatus PromptFlashAttentionTiling::ComputeTilingData(ContextParamsForPFATiling& contextKeyParams,
    PFAShapeInfo& queryShapeInfo, uint32_t sKV, std::vector<int64_t> actualSeqLengths, std::vector<int64_t> actualSeqLengthsKV,
    PromptFlashAttentionTilingData& tilingData) {
    GetTilingDataParams(queryShapeInfo, sKV, tilingData);
    // Compute tiling data.
    if (splitCoreMode == SplitCoreMode::SPLIT_ONEN_CUBE) {  // Enable N split kernel mode from the perspective of cube in long sequence scenes.
        tilingData.promptAttentionInitOutputParams.set_isOneN(1);
        PromptFlashAttentionSplitSeqOneN(tilingData, false);
    } else if (contextKeyParams.fromTilingSink == 0) {
        tilingData.promptAttentionInitOutputParams.set_isOneN(0);
        if (useNewTiling) {
            PromptFlashAttentionSplitNSNew(contextKeyParams, tilingData, actualSeqLengths,
                actualSeqLengthsKV);
        } else {
            PromptFlashAttentionSplitNS(contextKeyParams, tilingData, actualSeqLengths);
        }
    }

    if (needInit == 1) {
        PromptFlashAttentionInitOutputSplit(contextKeyParams.outputShape->GetStorageShape().GetShapeSize(), tilingData);
    }

    if (contextKeyParams.isSoftMaxLseEnable) {
        PromptFlashAttentionInitSoftmaxLseOutputSplit(contextKeyParams.lseoutputShape->GetStorageShape().GetShapeSize(),
            tilingData);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PromptFlashAttentionTiling::ComputeTilingKey(uint64_t& tilingKey, ContextParamsForPFATiling& contextKeyParams,
    uint32_t& blockDimToBeSet, PromptFlashAttentionTilingData& tilingData) {
    // Compute tiling key.
    bool tilingRet = TilingGetTilingKeyAttentionAscendC(tilingKey, contextKeyParams, tilingData);
    OPS_ERR_IF(!tilingRet, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "Get tilingKey fail"),
        return ge::GRAPH_FAILED);

    tilingRet = PromptFlashAttentionApiTiling(tilingData, outputDataTypeSize);
    OPS_ERR_IF(!tilingRet, OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "Get apiTiling fail"),
        return ge::GRAPH_FAILED);

    blockDimToBeSet = ascendcPlatform.CalcTschBlockDim(aivNum, aicNum, aivNum);

    size_t* workspaces = contextKeyParams.workspaceSize;
    workspaces[0] = GetPFAWorkSpaceSize(tilingData);
    OPS_LOG_I(contextKeyParams.opName, "The Tiling key is %llu", tilingKey);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ConvertContextToPFAParams(gert::TilingContext* context, ContextParamsForPFATiling& contextKeyParams) {
    contextKeyParams.opName = context->GetNodeName();
    bool inputOutputIsNullPtr = (context->GetInputDesc(QUERY_INDEX) == nullptr) ||
        (context->GetInputDesc(KEY_INDEX) == nullptr) || (context->GetInputDesc(VALUE_INDEX) == nullptr) ||
        (context->GetOutputDesc(ATTENTION_OUT_INDEX) == nullptr) || (context->GetInputShape(QUERY_INDEX) == nullptr) ||
        (context->GetInputShape(KEY_INDEX) == nullptr) || (context->GetInputShape(VALUE_INDEX) == nullptr) ||
        (context->GetOutputShape(ATTENTION_OUT_INDEX) == nullptr);
    OPS_ERR_IF(inputOutputIsNullPtr,
        OPS_REPORT_VECTOR_INNER_ERR(contextKeyParams.opName, "q, k, v or attenOut is nullptr!"),
        return ge::GRAPH_FAILED);

    contextKeyParams.isKvContinuous = 1;
    contextKeyParams.emptyTensor = 0;
    contextKeyParams.fromTilingSink = 0;
    contextKeyParams.pseShift = context->GetOptionalInputTensor(PSE_SHIFT_INDEX);
    contextKeyParams.attentionMask = context->GetOptionalInputTensor(ATTEN_MASK_INDEX);
    contextKeyParams.actualSeqenceLengthQ = context->GetOptionalInputTensor(ACTUAL_SEQ_Q_INDEX);
    contextKeyParams.actualSeqenceLengthKV = context->GetOptionalInputTensor(ACTUAL_SEQ_KV_INDEX);
    contextKeyParams.inputDataType = context->GetInputDesc(QUERY_INDEX)->GetDataType();
    contextKeyParams.kDataType = context->GetInputDesc(KEY_INDEX)->GetDataType();
    contextKeyParams.vDataType = context->GetInputDesc(VALUE_INDEX)->GetDataType();
    contextKeyParams.blockTable = nullptr;
    contextKeyParams.keySharedPrefix = (nullptr);
    contextKeyParams.valueSharedPrefix = (nullptr);
    contextKeyParams.actualSharedPrefixLen = (nullptr);
    contextKeyParams.pseShiftDataType = (contextKeyParams.pseShift != nullptr) ?
        context->GetOptionalInputDesc(PSE_SHIFT_INDEX)->GetDataType() : contextKeyParams.inputDataType;
    contextKeyParams.maskDataType = (contextKeyParams.attentionMask != nullptr) ?
        context->GetOptionalInputDesc(ATTEN_MASK_INDEX)->GetDataType() : contextKeyParams.inputDataType;
    contextKeyParams.outputDataType = context->GetOutputDesc(0)->GetDataType();
    contextKeyParams.queryInputShape = context->GetInputShape(QUERY_INDEX);
    contextKeyParams.keyInputShape = context->GetInputShape(KEY_INDEX);
    contextKeyParams.valueInputShape = context->GetInputShape(VALUE_INDEX);
    contextKeyParams.pseShiftShape = context->GetOptionalInputShape(PSE_SHIFT_INDEX);
    contextKeyParams.attentionMaskShape = context->GetOptionalInputShape(ATTEN_MASK_INDEX);

    contextKeyParams.outputShape = context->GetOutputShape(0);
    auto attrs = context->GetAttrs();
    contextKeyParams.innerPrecisePtr = attrs->GetAttrPointer<int64_t>(ATTR_INNER_PRECISE);
    contextKeyParams.headsNumber = attrs->GetAttrPointer<int32_t>(ATTR_N_INDEX);
    contextKeyParams.sparseMode = attrs->GetAttrPointer<int32_t>(ATTR_SPARSE_MODE);
    contextKeyParams.preToken = attrs->GetAttrPointer<int64_t>(ATTR_PRE_TOKEN_INDEX);
    contextKeyParams.nextToken = attrs->GetAttrPointer<int64_t>(ATTR_NEXT_TOKEN_INDEX);
    contextKeyParams.layout = attrs->GetAttrPointer<char>(ATTR_INPUT_LAYOUT_INDEX);
    contextKeyParams.numKeyValueHeads = attrs->GetAttrPointer<int32_t>(ATTR_NUM_KV_HEADS_INDEX);
    contextKeyParams.workspaceSize = context->GetWorkspaceSizes(1);
    contextKeyParams.compileInfoPtr = reinterpret_cast<const PromptFlashAttentionCompileInfo *>(context->GetCompileInfo());
    contextKeyParams.isBSNDOut = (string(contextKeyParams.layout) == "BNSD_BSND") ? 1 : 0;

    ConvertContextToQuantParams(context, contextKeyParams);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PromptFlashAttentionTiling::RunBigKernelTilingWithParams(ContextParamsForPFATiling& contextKeyParams,
    uint64_t& tilingKey, uint32_t& blockDimToBeSet, PromptFlashAttentionTilingData& tilingData) {
    // set memory parameters
    if (SetPlatMemoryInfo(contextKeyParams) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // set sttributes switch
    if (SetAttributeInfo(contextKeyParams) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    // empty tensor
    if (CheckEmptyTensor(contextKeyParams, tilingData) != ge::GRAPH_SUCCESS){
        return ge::GRAPH_FAILED;
    } else if ((contextKeyParams.keyInputShape->GetStorageShape().GetShapeSize() == 0) ||
        (contextKeyParams.valueInputShape->GetStorageShape().GetShapeSize() == 0) ||
        (contextKeyParams.outputShape->GetStorageShape().GetShapeSize() == 0) || (contextKeyParams.emptyTensor == 1)) {
        SetEmptyTensor(contextKeyParams, tilingKey, blockDimToBeSet, tilingData);
        return ge::GRAPH_SUCCESS;
    }
    // Input, output check
    PFAShapeInfo queryShapeInfo;
    PFAShapeInfo keyShapeInfo;
    PFAShapeInfo valueShapeInfo;

    if (CheckIO(contextKeyParams, queryShapeInfo) != ge::GRAPH_SUCCESS){
        return ge::GRAPH_FAILED;
    }
    if (CheckKV(contextKeyParams, keyShapeInfo, valueShapeInfo) != ge::GRAPH_SUCCESS){
        return ge::GRAPH_FAILED;
    }
    if (CheckQueryAndKey(contextKeyParams, queryShapeInfo, keyShapeInfo, tilingData) != ge::GRAPH_SUCCESS){
        return ge::GRAPH_FAILED;
    }

    // quant/dequant/antiquant
    if (CheckQuant(contextKeyParams, queryShapeInfo, keyShapeInfo, tilingData) != ge::GRAPH_SUCCESS){
        return ge::GRAPH_FAILED;
    }

    // prefix check
    if (CheckPrefix(contextKeyParams, queryShapeInfo, keyShapeInfo, valueShapeInfo, tilingData) != ge::GRAPH_SUCCESS){
        return ge::GRAPH_FAILED;
    }

    // aceSeqLen check
    if ((contextKeyParams.fromTilingSink == 0) &&
        CheckActSeqLen(contextKeyParams, queryShapeInfo, keyShapeInfo, tilingData) != ge::GRAPH_SUCCESS){
        return ge::GRAPH_FAILED;
    }

    // PA check
    if (enablePA) {
        if (CheckPATypeAndShape(contextKeyParams, queryShapeInfo, tilingData) != ge::GRAPH_SUCCESS){
            return ge::GRAPH_FAILED;
        }
    } else {
        S2 = keyShapeInfo.s;
    }

    // pse check
    if (enablePseShift) {
        if (CheckPseShiftTypeAndShape(contextKeyParams, queryShapeInfo.b, queryShapeInfo.n, queryShapeInfo.s, S2) !=
            ge::GRAPH_SUCCESS){
            return ge::GRAPH_FAILED;
        }
        usePseShift = 1;
    }

    // innerPrecise check
    if (CheckInnerPrecise(contextKeyParams, queryShapeInfo.d, tilingData) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // mask check
    if (enableMask) {
        if (CheckMaskTypeAndShape(contextKeyParams, tilingData) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        tilingData.promptAttentionBaseParams.set_useMask(1);
    } else {
        tilingData.promptAttentionBaseParams.set_useMask(0);
    }

    // sparseMode check
    isDefaultSparseMode = (contextKeyParams.sparseMode == nullptr) || ((contextKeyParams.sparseMode != nullptr) &&
        (*contextKeyParams.sparseMode == SPARSE_MODE_NO_MASK));
    if (CheckSparseMode(contextKeyParams, queryShapeInfo.s, tilingData) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // PA and prefix,antiquant,actseqlenKV features crossover
    if (CheckPACrossover(contextKeyParams, queryShapeInfo, keyShapeInfo, tilingData) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // Mask and innerprecise,sparseMode feature crossover
    if (CheckMaskCrossover(contextKeyParams, queryShapeInfo, tilingData) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // multi feature crossover check
    std::vector<int64_t> actualSeqLengths(queryShapeInfo.b);
    std::vector<int64_t> actualSeqLengthsKV(queryShapeInfo.b);
    if ((contextKeyParams.fromTilingSink == 0) && CheckMultiFeatureCrossover(contextKeyParams, queryShapeInfo,
        actualSeqLengths, actualSeqLengthsKV, tilingData) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    OPS_LOG_I(contextKeyParams.opName,
        "Tiling Info: b is %u, bKV is %d, n is %u, numKeyValueHeads is %u, s1 is %u, s2 is %u, h is %u, d is %u,"
        "headNumRatio = %d", queryShapeInfo.b, keyShapeInfo.b, queryShapeInfo.n, keyShapeInfo.b, queryShapeInfo.s,
        S2, queryShapeInfo.h, queryShapeInfo.d, tilingData.promptAttentionBaseParams.get_headNumRatio());

    OPS_LOG_I(contextKeyParams.opName,
        "inputLayout is %s, innerPrecise is %u, scaleValue is %f, preTokens is %ld, nextTokens is %ld",
        string(contextKeyParams.layout).c_str(), innerPrecise, *contextKeyParams.scaleValue, *contextKeyParams.preToken,
        *contextKeyParams.nextToken);

    // set tilingData
    SetTilingData(contextKeyParams, queryShapeInfo, tilingData);

    // Infering whether the tiling mode is D-axis split, S2 full load, CV diff, and whether to use the matmul norm template.
    InferTilingMod(contextKeyParams, actualSeqLengths, actualSeqLengthsKV, queryShapeInfo.b, queryShapeInfo.d, S2, sparseModeVal);

    if (AdjustTilingData(contextKeyParams, queryShapeInfo, tilingData) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (ComputeTilingData(contextKeyParams, queryShapeInfo, keyShapeInfo.s, actualSeqLengths, actualSeqLengthsKV,
        tilingData) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // Compute tiling key.
    if (ComputeTilingKey(tilingKey, contextKeyParams, blockDimToBeSet, tilingData) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PromptFlashAttentionTiling::PromptFlashAttentionSetTilingData(gert::TilingContext* context,
    PromptFlashAttentionTilingData& tilingData) {
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    return ge::GRAPH_SUCCESS;
}
#endif
PFA_EXTERN_C ge::graphStatus TilingPromptFlashAttentionRectification(gert::TilingContext* context) {
#ifdef PFA_SRC
    if (context == nullptr) {
        OPS_LOG_E("PromptFlashAttention", "tiling context is nullptr!");
        return ge::GRAPH_FAILED;
    }
    if (context->GetRawTilingData() == nullptr) {
        OPS_LOG_E("PromptFlashAttention", "tiling context GetRawTilingData is nullptr!");
        return ge::GRAPH_FAILED;
    }
    PromptFlashAttentionTiling flashTiling(nullptr);
    PromptFlashAttentionTilingData tilingData;
    OPS_ERR_IF(memset_s(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity(),
        0, context->GetRawTilingData()->GetCapacity()) != EOK,
        OPS_REPORT_VECTOR_INNER_ERR(context->GetNodeName(), "fail to memset tiling data"),
        return ge::GRAPH_FAILED);
    ContextParamsForPFATiling contextParamsForPFATiling;
    auto ret = ConvertContextToPFAParams(context, contextParamsForPFATiling);
    uint64_t tilingKey = 7; // 7: default tiling key
    uint32_t blockDimToBeSet;
    ret = flashTiling.RunBigKernelTilingWithParams(contextParamsForPFATiling, tilingKey, blockDimToBeSet, tilingData);
    tilingKey += BENCHMARK_TILING_KEY;
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(blockDimToBeSet);
    flashTiling.PromptFlashAttentionSetTilingData(context, tilingData);
    return ret;
#else
    return ge::GRAPH_SUCCESS;
#endif
}
}
