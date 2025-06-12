/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
 * \file incre_flash_attention_tiling_v2.cc
 * \brief
 */

#include "incre_flash_attention_tiling_v2.h"
#include "incre_flash_attention_tiling_base.h"
#include <numeric>
#include <algorithm>
#include <unordered_map>
#include <graph/utils/type_utils.h>
#include "error/ops_error.h"
#include "register/op_def_registry.h"

using namespace ge;
using namespace AscendC;
namespace optiling {

template <typename T>
inline T Align(T num, T rnd) {
  return (((rnd) == 0) ? 0 : (((num) + (rnd)-1) / (rnd) * (rnd)));
}

static int64_t CeilDivision(int64_t num1, int64_t num2) {
  if (num2 == 0) {
    return 0;
  }
  return (num1 + num2 - 1) / num2;
}

// 获取公约数
uint32_t increGcd(uint32_t a, uint32_t b)
{
  if (a % b == 0) {
    return b;
  }
  return increGcd(b, a % b);
}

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
  {ge::DT_HIFLOAT8, "DT_HIFLOAT8"},
  {ge::DT_FLOAT8_E5M2, "DT_FLOAT8_E5M2"},
  {ge::DT_FLOAT8_E4M3FN, "DT_FLOAT8_E4M3FN"},
  {ge::DT_UNDEFINED, "DT_UNDEFINED"},
};

static std::string GetPfaDataTypeStr(ge::DataType type) {
  ge::DataType findDype = (g_strDataTypePfa.find(type) == g_strDataTypePfa.end()) ? ge::DT_UNDEFINED : type;
  return g_strDataTypePfa.at(findDype);
}

constexpr uint64_t RecursiveSum() {
  return 0;
}

template <typename T, typename... Args>
constexpr uint64_t RecursiveSum(T templateId, Args... templateIds) {
  return static_cast<uint64_t>(templateId) + 10U * RecursiveSum(templateIds...);
}
constexpr uint64_t IFA_TILINGKEYOFFSET = uint64_t(10000000000000000UL);  // 10^16
constexpr uint64_t IFA_PERF_MODE_TILINGKEYOFFSET = uint64_t(1000000000000000UL);  // 10^15
template <typename... Args>
constexpr uint64_t IFA_GET_TILINGKEY(Args... templateIds) {
  return RecursiveSum(templateIds...);
}

ge::graphStatus IFATilingV2::GetNpuInfo() {
  OPS_ERR_IF(context_->platformInfo == nullptr,
             OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "GetPlatformInfo is null."), return ge::GRAPH_FAILED);

  auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
  libapiSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();

  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size_);
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize_);
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bSize_);

  aicNum_ = ascendcPlatform.GetCoreNumAic();
  aivNum_ = ascendcPlatform.GetCoreNumAiv();
  if (ascendcPlatform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND310P) {
    socVersion_ = IfaSocVersion::SOC_ASCEND_310P;
    coreNum_ = aicNum_;  // use aic num in 310p
  } else if (ascendcPlatform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND910B){
    socVersion_ = IfaSocVersion::SOC_ASCEND_910B;
    coreNum_ = aivNum_;  // default aiv num
  } else if (ascendcPlatform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND910_55){
    socVersion_ = IfaSocVersion::SOC_ASCEND_910_55;
    coreNum_ = 24;  // default aiv num
    aivNum_ = 24;
    aicNum_ = 24;
    OPS_LOG_D(context_->opName, "Platform is 910_55");
  } else {
    socVersion_ = IfaSocVersion::SOC_ASCEND_910D;
    coreNum_ = 64;  // default aiv num
    if (2 * aicNum_ <= aivNum_) {
      aivNum_ = 2 * aicNum_;
    } else {
      aivNum_ = aivNum_ / 2 * 2;
      aicNum_ = aivNum_ / 2;
    }
    OPS_LOG_D(context_->opName, "Platform is 910_95");
  }
  OPS_ERR_IF(aicNum_ == 0 || aivNum_ == 0, OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "Num of core obtained is 0."),
             return GRAPH_FAILED);

  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::PreProcess() {
  if (ProcessBaseTensors()) {
    return ge::GRAPH_FAILED;
  }
  bool ret = CheckIfRollBack();
  if (ret) {
    passToOldTiling_ = true;
    return ge::GRAPH_FAILED;
  }
  return ProcessOptionalTensors();
}

ge::graphStatus IFATilingV2::SetL2CacheFlag() {
  uint32_t kvTypeSize = NUM_BYTES_FLOAT16;
  auto kDType = context_->key.desc->GetDataType();
  switch (kDType) {
    case ge::DT_FLOAT:
      kvTypeSize = NUM_BYTES_FLOAT;
      break;
    case ge::DT_FLOAT16:
      kvTypeSize = NUM_BYTES_FLOAT16;
      break;
    case ge::DT_BF16:
      kvTypeSize = NUM_BYTES_BF16;
      break;
    case ge::DT_BOOL:
      kvTypeSize = NUM_BYTES_BOOL;
      break;
    case ge::DT_INT8:
    case ge::DT_UINT8:
    case ge::DT_INT4:
    case ge::DT_HIFLOAT8:
    case ge::DT_FLOAT8_E5M2:
    case ge::DT_FLOAT8_E4M3FN:
    case ge::DT_FLOAT4_E2M1:
    case ge::DT_FLOAT4_E1M2:
      kvTypeSize = NUM_BYTES_INT8;
      break;
    default:
      OPS_LOG_E(context_->opName, "Datatype %s is not currently supported.", DataTypeToSerialString(kDType).c_str());
      return ge::GRAPH_FAILED;
  }

  uint32_t kvSize = 0;
  auto batchOfQuery = context_->query.shape->GetStorageShape().GetDim(0);
  auto batchOfKey = context_->key.shape->GetStorageShape().GetDim(0);
  if (context_->blockTable.tensor != nullptr) {
    // 暂未实现
  } else if (batchOfQuery != batchOfKey) { /* kv noncontinuous */
    for (int64_t size = 0; size < batchOfQuery; ++size) {
      auto keyTensorInList = context_->kCache[size];
      kvSize += keyTensorInList->GetStorageShape().GetShapeSize();
    }
  } else {
    kvSize = context_->key.shape->GetStorageShape().GetShapeSize();
  }

  uint64_t l2CacheSize = 0;
  auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, l2CacheSize);
  // ×2考虑K、V，1.2为关闭L2Cache的系数
  if (kvSize * kvTypeSize * 2 >= l2CacheSize * 1.2) {
    OPS_LOG_D(context_->opName, "L2 cache off.");
    l2CacheOffFlag_ = 1;
  } else {
    l2CacheOffFlag_ = 0;
  }
  OPS_LOG_D(context_->opName, "L2CacheOffFlag_:%u, kvSize:%u, kvTypeSize:%u, l2CacheSize:%u.",
    l2CacheOffFlag_, kvSize, kvTypeSize, l2CacheSize);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::CheckPABlockSize() {
  if (pageAttentionFlag_) {
    OPS_ERR_IF(blockSize_ == 0,
               OPS_LOG_E(context_->opName,
               "When page attention is enabled, input attribute blocksize can not be 0."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(static_cast<int32_t>(blockSize_) < 0,
               OPS_LOG_E(context_->opName,
               "When page attention is enabled, input attribute blocksize[%d] can not be less than 0.",
               static_cast<int32_t>(blockSize_)),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(blockSize_ > MAX_BLOCK_SIZE,
               OPS_LOG_E(context_->opName,
               "When page attention is enabled, input attribute blocksize[%u] can not be greater than %u.",
               blockSize_, MAX_BLOCK_SIZE),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(((inputKvType_ == ge::DT_INT4) || (inputKvType_ == ge::DT_FLOAT4_E2M1) ||
               (inputKvType_ == ge::DT_FLOAT4_E1M2)) && (blockSize_ % 64 != 0),
               OPS_LOG_E(context_->opName,
               "When page attention is enabled, if kvCache datatype is int4(int32)/fp4_e1m2/fp4_e2m1, input attribute blocksize[%u] should be 64 aligned.", blockSize_),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(((inputKvType_ == ge::DT_INT8) || (inputKvType_ == ge::DT_HIFLOAT8) ||
               (inputKvType_ == ge::DT_FLOAT8_E5M2) || (inputKvType_ == ge::DT_FLOAT8_E4M3FN)) && 
               (blockSize_ % 32 != 0),
               OPS_LOG_E(context_->opName,
               "When page attention is enabled, if kvCache datatype is int8/hif8/fp8_e5m2/fp8_e4m3fn, input attribute blocksize[%u] should be 32 aligned.", blockSize_),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(((inputKvType_ == ge::DT_FLOAT16) || (inputKvType_ == ge::DT_BF16)) && 
               (blockSize_ % 16 != 0),
               OPS_LOG_E(context_->opName,
               "When page attention is enabled, "
               "if kvCache datatype is float16/bfloat16, input attribute blocksize[%u] should be 16 aligned.", blockSize_),
               return ge::GRAPH_FAILED);
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::CheckInputAntiquantFormat()
{
    auto antiquantScaleDesc = context_->antiquantScale.desc;
    auto antiquantOffsetDesc = context_->antiquantOffset.desc;
    auto keyAntiquantScaleDesc = context_->keyAntiquantScale.desc;
    auto keyAntiquantOffsetDesc = context_->keyAntiquantOffset.desc;
    auto valueAntiquantScaleDesc = context_->valueAntiquantScale.desc;
    auto valueAntiquantOffsetDesc = context_->valueAntiquantOffset.desc;
    OPS_ERR_IF(antiquantScaleDesc != nullptr && antiquantScaleDesc->GetOriginFormat() != ge::FORMAT_ND &&
               antiquantScaleDesc->GetOriginFormat() != ge::FORMAT_NCHW &&
               antiquantScaleDesc->GetOriginFormat() != ge::FORMAT_NHWC,
               OPS_LOG_E(context_->opName, "AntiquantScale format should be ND/NCHW/NHWC."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(antiquantOffsetDesc != nullptr && antiquantOffsetDesc->GetOriginFormat() != ge::FORMAT_ND &&
               antiquantOffsetDesc->GetOriginFormat() != ge::FORMAT_NCHW &&
               antiquantOffsetDesc->GetOriginFormat() != ge::FORMAT_NHWC,
               OPS_LOG_E(context_->opName, "AntiquantOffset format should be ND/NCHW/NHWC."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(keyAntiquantScaleDesc != nullptr && keyAntiquantScaleDesc->GetOriginFormat() != ge::FORMAT_ND &&
               keyAntiquantScaleDesc->GetOriginFormat() != ge::FORMAT_NCHW &&
               keyAntiquantScaleDesc->GetOriginFormat() != ge::FORMAT_NHWC,
               OPS_LOG_E(context_->opName, "KeyAntiquantScale format should be ND/NCHW/NHWC."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(keyAntiquantOffsetDesc != nullptr && keyAntiquantOffsetDesc->GetOriginFormat() != ge::FORMAT_ND &&
               keyAntiquantOffsetDesc->GetOriginFormat() != ge::FORMAT_NCHW &&
               keyAntiquantOffsetDesc->GetOriginFormat() != ge::FORMAT_NHWC,
               OPS_LOG_E(context_->opName, "KeyAntiquantOffset format should be ND/NCHW/NHWC."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(valueAntiquantScaleDesc != nullptr && valueAntiquantScaleDesc->GetOriginFormat() != ge::FORMAT_ND &&
               valueAntiquantScaleDesc->GetOriginFormat() != ge::FORMAT_NCHW &&
               valueAntiquantScaleDesc->GetOriginFormat() != ge::FORMAT_NHWC,
               OPS_LOG_E(context_->opName, "ValueAntiquantScale format should be ND/NCHW/NHWC."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(valueAntiquantOffsetDesc != nullptr && valueAntiquantOffsetDesc->GetOriginFormat() != ge::FORMAT_ND &&
               valueAntiquantOffsetDesc->GetOriginFormat() != ge::FORMAT_NCHW &&
               valueAntiquantOffsetDesc->GetOriginFormat() != ge::FORMAT_NHWC,
               OPS_LOG_E(context_->opName, "ValueAntiquantOffset format should be ND/NCHW/NHWC."),
               return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::ProcessBaseTensors() {
  OPS_ERR_IF(context_->query.shape == nullptr,
             OPS_LOG_E(context_->opName, "Shape of tensor query is null."), return ge::GRAPH_FAILED);

  OPS_ERR_IF(context_->query.shape->GetStorageShape().GetShapeSize() == 0,
             OPS_LOG_E(context_->opName, "Tensor query is empty cause shapesize is 0."),
             return ge::GRAPH_FAILED);

  OPS_ERR_IF(context_->query.desc == nullptr,
             OPS_LOG_E(context_->opName, "Desc of tensor query is null."), return ge::GRAPH_FAILED);
  OPS_ERR_IF(context_->key.shape == nullptr,
             OPS_LOG_E(context_->opName, "Shape of tensor key is null."), return ge::GRAPH_FAILED);
  OPS_ERR_IF(context_->key.desc == nullptr,
             OPS_LOG_E(context_->opName, "Desc of tensor key is null."), return ge::GRAPH_FAILED);
  OPS_ERR_IF(context_->value.shape == nullptr,
             OPS_LOG_E(context_->opName, "Shape of tensor value is null."), return ge::GRAPH_FAILED);
  OPS_ERR_IF(context_->value.desc == nullptr,
             OPS_LOG_E(context_->opName, "Desc of tensor value is null."), return ge::GRAPH_FAILED);
  OPS_ERR_IF(context_->attenOut.desc == nullptr,
             OPS_LOG_E(context_->opName, "Desc of tensor attentionOut is null."), return ge::GRAPH_FAILED);
  OPS_ERR_IF(context_->attenOut.shape == nullptr,
             OPS_LOG_E(context_->opName, "Shape of tensor attentionOut is null."), return ge::GRAPH_FAILED);

  OPS_ERR_IF(context_->key.desc->GetDataType() != context_->value.desc->GetDataType(),
             OPS_LOG_E(context_->opName, "Datatype of key and datatype of value are different."), return ge::GRAPH_FAILED);

  OPS_ERR_IF(context_->numHeads == nullptr,
             OPS_LOG_E(context_->opName, "Attribute numHeads is null."), return ge::GRAPH_FAILED);
  OPS_ERR_IF(context_->kvHeadNums == nullptr,
             OPS_LOG_E(context_->opName, "Attribute numKvHeads is null."), return ge::GRAPH_FAILED);
  OPS_ERR_IF(context_->scaleValue == nullptr,
             OPS_LOG_E(context_->opName, "Attribute scaleValue is null."), return ge::GRAPH_FAILED);
  OPS_ERR_IF(context_->layOut == nullptr,
             OPS_LOG_E(context_->opName, "Attribute inputLayout is null."), return ge::GRAPH_FAILED);
  OPS_ERR_IF(context_->blockSize == nullptr,
             OPS_LOG_E(context_->opName, "Attribute blockSize is null."), return ge::GRAPH_FAILED);

  numHeads_ = *context_->numHeads;
  numKvHeads_ = *context_->kvHeadNums;
  blockSize_ = *context_->blockSize;
  scaleValue_ = *context_->scaleValue;
  batchSize_ = context_->query.shape->GetStorageShape().GetDim(0);

  sparseMode_ = context_->sparseMode == nullptr ? 0 : *context_->sparseMode;
  preToken_ = context_->preToken == nullptr ? 0 : *context_->preToken;
  nextToken_ = context_->nextToken == nullptr ? 0 : *context_->nextToken;

  OPS_ERR_IF(numHeads_ == 0, OPS_LOG_E(context_->opName, "NumHeads is zero."), return ge::GRAPH_FAILED);
  numKvHeads_ = (numKvHeads_ == 0) ? numHeads_ : numKvHeads_;

  OPS_ERR_IF(((numKvHeads_ > numHeads_) || (numHeads_ % numKvHeads_ != 0)),
              OPS_LOG_E(context_->opName, "Attribute numKvHeads is invalid, numHeads:%u, numKvHeads:%u.", numHeads_, numKvHeads_),
              return ge::GRAPH_FAILED);

  inputQType_ = context_->query.desc->GetDataType();
  inputKvType_ = context_->key.desc->GetDataType();
  outputType_ = context_->attenOut.desc->GetDataType();
  blockTypeSize_ = sizeof(float);  // 默认按照float计算
  nNumOfQInOneGroup_ = numHeads_ / numKvHeads_;

  inputKvType_ = context_->key.desc->GetDataType();
  pageAttentionFlag_ = context_->blockTable.tensor != nullptr;

  if (!pageAttentionFlag_) {
    uint32_t kvBatch = context_->key.shape->GetStorageShape().GetDim(0);
    batchContinuousFlag_ = (batchSize_ == kvBatch);
  }

  if (context_->softmaxLseFlag != nullptr) {
    softmaxLseFlag_ = *context_->softmaxLseFlag;
  }

  std::string layout(context_->layOut);
  uint32_t nOfQuery = 0;
  if (layout == "BSH") {
    inputLayout_ = IfaLayout::BSH_BSND;
    OPS_ERR_IF(context_->query.shape->GetStorageShape().GetDim(2) % numHeads_ != 0,
               OPS_LOG_E(context_->opName, "H should be an interger multiple of numHeads."),
               return ge::GRAPH_FAILED);
    sOfQuery_ = context_->query.shape->GetStorageShape().GetDim(1);
    headDim_ = context_->query.shape->GetStorageShape().GetDim(2) / numHeads_;
    nOfQuery = numHeads_;
  } else if (layout == "BSND") {
    inputLayout_ = IfaLayout::BSH_BSND;
    sOfQuery_ = context_->query.shape->GetStorageShape().GetDim(1);
    nOfQuery = context_->query.shape->GetStorageShape().GetDim(2);
    headDim_ = context_->query.shape->GetStorageShape().GetDim(3);
  } else if (layout == "BNSD" || layout == "BNSD_BSND") {
    inputLayout_ = IfaLayout::BNSD;
    nOfQuery = context_->query.shape->GetStorageShape().GetDim(1);
    sOfQuery_ = context_->query.shape->GetStorageShape().GetDim(2); // 2 : Q_S
    headDim_ = context_->query.shape->GetStorageShape().GetDim(3);
  } else {
    OPS_LOG_E(context_->opName, "Only support inputLayout(BSH, BNSD, BSND, BNSD_BSND), actually is %s.", layout.c_str());
    return ge::GRAPH_FAILED;
  }

  if (((inputKvType_ == ge::DT_INT4) || (inputKvType_ == ge::DT_FLOAT4_E2M1) || (inputKvType_ == ge::DT_FLOAT4_E1M2)) &&
      headDim_ % KVINT4_BYTE_BLOCK != 0) {
      OPS_LOG_E(context_->opName,
                "When the KV_dtype is int4(int32)/fp4_e1m2/fp4_e2m1, headDims must be a multiple of %u, current dim of D is %u.",
                KVINT4_BYTE_BLOCK, headDim_);
      return ge::GRAPH_FAILED;
  }

  headDimAlign_ = Align(headDim_, BYTE_BLOCK); // 元素个数按照基本块大小对齐

  OPS_ERR_IF(nOfQuery != numHeads_, OPS_LOG_E(context_->opName,"N of query[%u] should be equal to numHeads[%u]",
             nOfQuery, numHeads_),
             return ge::GRAPH_FAILED);
  if (CheckLse() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  if (KvShapePostProcess() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  antiQuantFlag_ = (inputQType_ != inputKvType_) && ((inputKvType_ == ge::DT_INT8) ||
                   (inputKvType_ == ge::DT_INT4) || (inputKvType_ == ge::DT_HIFLOAT8) ||
                   (inputKvType_ == ge::DT_FLOAT8_E5M2) || (inputKvType_ == ge::DT_FLOAT8_E4M3FN) ||
                   (inputKvType_ == ge::DT_FLOAT4_E2M1) || (inputKvType_ == ge::DT_FLOAT4_E1M2));
  if (socVersion_ == IfaSocVersion::SOC_ASCEND_910D && antiQuantFlag_ && sOfQuery_ > 1) {
    isPFAFlag_ = true;
  }
  OPS_ERR_IF(sOfQuery_ != 1 && !isPFAFlag_,
    OPS_LOG_E(context_->opName, "S of query[%u] is invalid, it should be 1.", sOfQuery_),
    return ge::GRAPH_FAILED);

  const uint32_t *innerPrecisePtr = context_->innerPrecise;
  innerPrecise_ = innerPrecisePtr ? *innerPrecisePtr : IFA_HIGH_PERFORMANCE; // 910B默认高性能
  if (isPFAFlag_) {
    OPS_ERR_IF(((innerPrecise_ != IFA_HIGH_PERFORMANCE) && (innerPrecise_ != IFA_HIGH_PRECISION) &&
                (innerPrecise_ != HIGH_PERFORMANCE_ROW_INVALID) && (innerPrecise_ != HIGH_PRECISION_ROW_INVALID)),
                OPS_LOG_E(context_->opName, "Precision mode[%u] should be 0 or 1 or 2 or 3.", innerPrecise_),
                return ge::GRAPH_FAILED); // pfa支持0-3，第0位：0-高精度，1-高性能；第1位：0-不开启行无效修正，1-开启行无效修正
    isRowInvalid_ = (innerPrecise_ >> 1) & 1;
    innerPrecise_ &= 1;
  } else {
    OPS_ERR_IF(((innerPrecise_ != IFA_HIGH_PERFORMANCE) && (innerPrecise_ != IFA_HIGH_PRECISION)),
                OPS_LOG_E(context_->opName, "Precision mode[%u] should be 0 or 1.", innerPrecise_),
                return ge::GRAPH_FAILED); // 当前只支持高精度0和高性能1
  }
  OPS_LOG_D(context_->opName, "InnerPrecise is %u", innerPrecise_);

  if (!pageAttentionFlag_ && CheckQKOutShape() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED; // page_attention don't check this place
  }
  if (SetL2CacheFlag() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  if (socVersion_ == IfaSocVersion::SOC_ASCEND_910D || socVersion_ == IfaSocVersion::SOC_ASCEND_910_55) {
    antiqMSDFlag_ = false;
  } else {
    antiqMSDFlag_ = true;
  }
  if (antiQuantFlag_ && antiqMSDFlag_) {
    if (innerPrecise_ == IFA_HIGH_PRECISION) {
      msdIterNum_ = HIGH_PRECISION_ITER_NUM;
    } else {
      msdIterNum_ = ITER_NUM;
    }
  }
  quantFlag_ = (inputQType_ == ge::DT_INT8) && (inputKvType_ == ge::DT_INT8);
  if (CheckInputFormatAndLimits() != ge::GRAPH_SUCCESS ||
      CheckInputAntiquantFormat() != ge::GRAPH_SUCCESS) {
      return ge::GRAPH_FAILED;
  }

  // 310P
  if (socVersion_ == IfaSocVersion::SOC_ASCEND_310P) {
    perfMode_ = IfaPerfMode::BMM_ALL_BY_VEC;
  }
  bool allVecCond =
    (inputQType_ == ge::DT_FLOAT16) &&
    (inputKvType_ == ge::DT_FLOAT16) &&
    (outputType_ == ge::DT_FLOAT16) &&
    (nNumOfQInOneGroup_ == 1) &&
    (headDim_ <= 512) &&
    (!pageAttentionFlag_) &&
    (socVersion_ != IfaSocVersion::SOC_ASCEND_910D) &&
    (socVersion_ != IfaSocVersion::SOC_ASCEND_910_55);
  if (allVecCond) {
    perfMode_ = IfaPerfMode::BMM_ALL_BY_VEC;
  }
  return InitInOutMode();
}

bool IFATilingV2::EnableC1V1() {
  if(socVersion_ == IfaSocVersion::SOC_ASCEND_910_55) {
    return true;
  }
  if (splitKVFlag_) {
    return false;
  }
  // 2:IFA中核数不超过vector总核数一半，可以按1:1启动cube和vector
  return (perfMode_ == IfaPerfMode::NORMAL) && (batchSize_ * numKvHeads_ * 2 <= aivNum_) && sOfQuery_ == 1;
}

void IFATilingV2::UpdatePerfMode() {
  if (EnableC1V1()) {
    perfMode_ = IfaPerfMode::C1_V1;
  }
}

ge::graphStatus IFATilingV2::CheckInputFormatAndLimits() {
  auto qFormat = context_->query.desc->GetOriginFormat();
  auto kFormat = context_->key.desc->GetOriginFormat();
  auto vFormat = context_->value.desc->GetOriginFormat();

  OPS_ERR_IF((qFormat != ge::FORMAT_ND && qFormat != ge::FORMAT_NCHW && qFormat != ge::FORMAT_NHWC),
             OPS_LOG_E(context_->opName, "Query format should be ND/NCHW/NHWC."),
             return ge::GRAPH_FAILED);
  OPS_ERR_IF((kFormat != ge::FORMAT_ND && kFormat != ge::FORMAT_NCHW && kFormat != ge::FORMAT_NHWC),
             OPS_LOG_E(context_->opName, "Key format should be ND/NCHW/NHWC."),
             return ge::GRAPH_FAILED);
  OPS_ERR_IF((vFormat != ge::FORMAT_ND && vFormat != ge::FORMAT_NCHW && vFormat != ge::FORMAT_NHWC),
             OPS_LOG_E(context_->opName, "Value format should be ND/NCHW/NHWC."),
             return ge::GRAPH_FAILED);
  OPS_ERR_IF((context_->attenMask.desc != nullptr &&
              context_->attenMask.desc->GetOriginFormat() != ge::FORMAT_ND &&
              context_->attenMask.desc->GetOriginFormat() != ge::FORMAT_NCHW &&
              context_->attenMask.desc->GetOriginFormat() != ge::FORMAT_NHWC),
              OPS_LOG_E(context_->opName, "AttenMask format should be ND/NCHW/NHWC."),
              return ge::GRAPH_FAILED);
  OPS_ERR_IF((context_->pseShift.desc != nullptr &&
              context_->pseShift.desc->GetOriginFormat() != ge::FORMAT_ND &&
              context_->pseShift.desc->GetOriginFormat() != ge::FORMAT_NCHW &&
              context_->pseShift.desc->GetOriginFormat() != ge::FORMAT_NHWC),
              OPS_LOG_E(context_->opName, "PseShift format should be ND/NCHW/NHWC."),
              return ge::GRAPH_FAILED);
  OPS_ERR_IF((nNumOfQInOneGroup_ > 64),
             OPS_LOG_E(context_->opName, "numHeads / numKvHeads = %u, cannot be greater than 64.", nNumOfQInOneGroup_),
             return ge::GRAPH_FAILED);

  OPS_ERR_IF((inputQType_ == ge::DT_INT8 && inputKvType_ == ge::DT_INT8),
             OPS_LOG_E(context_->opName, "IFA not support query/key/value datatype all int8."),
             return ge::GRAPH_FAILED);

  if (socVersion_ == IfaSocVersion::SOC_ASCEND_310P) {
    OPS_ERR_IF((numHeads_ != numKvHeads_),  // unsupport gqa
      OPS_LOG_E(context_->opName, "NumHeads:%d of key must be equal to numHeads:%d of key/value when 310P.",
                                  numHeads_, numKvHeads_),
      return ge::GRAPH_FAILED);

    OPS_ERR_IF((batchSize_ > 256),
               OPS_LOG_E(context_->opName, "Batch size:%d cannot be greater than 256 when 310P.", batchSize_),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF((sMax_ > 65536),
               OPS_LOG_E(context_->opName, "SMax:%u cannot be greater than 65536 when 310P.", sMax_),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF((headDim_ % 16 != 0),
               OPS_LOG_E(context_->opName, "In 310P, headDims:%d need align to 16.", headDim_),
               return ge::GRAPH_FAILED);

    OPS_ERR_IF((antiQuantFlag_ && (headDim_ % 32 != 0)),
               OPS_LOG_E(context_->opName, "In 310P, headDims:%d  need align to 32 when key/value datatype is int8.", headDim_),
               return ge::GRAPH_FAILED);
  } else {
    OPS_ERR_IF((batchSize_ > 65536),
               OPS_LOG_E(context_->opName, "Batch size:%d cannot be greater than 65536.", batchSize_),
               return ge::GRAPH_FAILED);
  }

  OPS_ERR_IF((headDim_ > 512),
             OPS_LOG_E(context_->opName, "HeadDims:%u cannot be greater than 512.", headDim_),
             return ge::GRAPH_FAILED);
  OPS_ERR_IF((numKvHeads_ > 256),
             OPS_LOG_E(context_->opName, "NumHeads of key and value:%u cannot be greater than 256.", numKvHeads_),
             return ge::GRAPH_FAILED);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::CheckKVHeadNum(const gert::StorageShape *inputShape)
{
    uint32_t tmpNumHeads = 0;
    std::string layOutStr = context_->layOut;
    if (layOutStr == "BSH") {
        auto H = inputShape->GetStorageShape().GetDim(2);
        tmpNumHeads = H / headDim_;
    } else if (layOutStr == "BNSD" || layOutStr == "BNSD_BSND") {
        tmpNumHeads = inputShape->GetStorageShape().GetDim(1);
    } else if (layOutStr == "BSND") {
        tmpNumHeads = inputShape->GetStorageShape().GetDim(2);
    }
    OPS_ERR_IF(
        tmpNumHeads != numKvHeads_,
        OPS_LOG_E(context_->opName, "IFA check input param failed, tensor in list numHeads[%u] should be %u.",
            tmpNumHeads, numKvHeads_),
            return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::CheckKVShape() {
  if (pageAttentionFlag_) {
    return ge::GRAPH_SUCCESS; // page_attention don't check this place
  }
  auto batchOfQuery = context_->query.shape->GetStorageShape().GetDim(0);
  auto batchOfKey = context_->key.shape->GetStorageShape().GetDim(0);
  /* kv continuous */
  if (batchOfQuery == batchOfKey) {
    return ge::GRAPH_SUCCESS;
  }
  /* kv not continuous */
  for (int64_t size = 0; size < batchOfQuery; ++size) {
    auto keyTensorInList = context_->kCache[size];
    auto valueTensorInList = context_->vCache[size];
    OPS_ERR_IF((keyTensorInList == nullptr) || (valueTensorInList == nullptr),
      OPS_LOG_E("IncreFlashAttention", "IFA check input param failed, key/value tensor list length should be greater than or equal to query batch."),
      return ge::GRAPH_FAILED);
    std::string layOutStr = context_->layOut;
    if (layOutStr == "BSH") {
      OPS_ERR_IF((keyTensorInList->GetStorageShape().GetDimNum() != DIM_BSH) || (valueTensorInList->GetStorageShape().GetDimNum() != DIM_BSH),
        OPS_LOG_E(context_->opName, "IFA check input param failed, the dimension of tensor in tensorList should be 3, key:%lu, value:%lu.",
        keyTensorInList->GetStorageShape().GetDimNum(), valueTensorInList->GetStorageShape().GetDimNum()),
        return ge::GRAPH_FAILED);
    }
    if ((layOutStr == "BNSD") || (layOutStr == "BSND") || (layOutStr == "BNSD_BSND")) {
      OPS_ERR_IF((keyTensorInList->GetStorageShape().GetDimNum() != DIM_BNSD_OR_BNSD) || (valueTensorInList->GetStorageShape().GetDimNum() != DIM_BNSD_OR_BNSD),
        OPS_LOG_E(context_->opName, "IFA check input param failed, the dimension of tensor in tensorList should be 4, key:%lu, value:%lu.",
        keyTensorInList->GetStorageShape().GetDimNum(), valueTensorInList->GetStorageShape().GetDimNum()),
        return ge::GRAPH_FAILED);
    }
    OPS_ERR_IF(keyTensorInList->GetStorageShape().GetDim(0) != 1,
      OPS_LOG_E(context_->opName, "IFA check input param failed, the batch of tensor in tensorList should be 1, now batch is:%ld, list index:%ld.",
      keyTensorInList->GetStorageShape().GetDim(0), size), return ge::GRAPH_FAILED);

    if (CheckKVHeadNum(keyTensorInList) != ge::GRAPH_SUCCESS ||
        CheckKVHeadNum(valueTensorInList) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::CheckQKOutShape()
{
    // queryShape (b, 1, h)
  const gert::StorageShape *queryShape = context_->query.shape;
  const gert::StorageShape *keyShape = context_->kCache[0];
  const std::string inputLayoutStr = context_->layOut;

  auto dimOfQ = queryShape->GetStorageShape().GetDimNum();
  auto dimOfK = keyShape->GetStorageShape().GetDimNum();
  auto dimOfOut = context_->attenOut.shape->GetStorageShape().GetDimNum();
  if (inputLayoutStr == "BSH") {
    OPS_ERR_IF((dimOfQ != DIM_BSH) || (dimOfK != DIM_BSH) || (dimOfOut != DIM_BSH),
      OPS_LOG_E("[IFA]", "When inputLayout is BSH, the dimension should be 3, dimOfQ:%lu, dimOfK:%lu, dimOfOut:%lu.", dimOfQ, dimOfK, dimOfOut),
      return ge::GRAPH_FAILED);
    OPS_ERR_IF(queryShape->GetStorageShape().GetDim(1) != 1 && !isPFAFlag_,
      OPS_LOG_E("[IFA]", "When inputLayout is BSH, the 2nd dimOfQ should be 1,the 2nd dimOfQ:%ld.",
      queryShape->GetStorageShape().GetDim(1)), return ge::GRAPH_FAILED);
    OPS_ERR_IF(queryShape->GetStorageShape().GetDim(2) / numHeads_ != keyShape->GetStorageShape().GetDim(2) / numKvHeads_,
      OPS_LOG_E("[IFA]", "When inputLayout is BSH, the 3rd dimOfQ/numHeads not equal the 3rd dimOfK/numKvHeads, dimOfQ/numHeads:%ld, dimOfK/numKvHeads:%ld.",
      queryShape->GetStorageShape().GetDim(2) / numHeads_, keyShape->GetStorageShape().GetDim(2) / numHeads_),
      return ge::GRAPH_FAILED);
  } else {
    OPS_ERR_IF((dimOfQ != DIM_BNSD_OR_BNSD) || (dimOfK != DIM_BNSD_OR_BNSD) || (dimOfOut != DIM_BNSD_OR_BNSD),
      OPS_LOG_E("[IFA]", "When inputLayout is BNSD/BSND, the dimension should be 4, dimOfQ:%lu, dimOfK:%lu, dimOfOut:%lu.", dimOfQ, dimOfK, dimOfOut),
      return ge::GRAPH_FAILED);
    OPS_ERR_IF(queryShape->GetStorageShape().GetDim(3) != keyShape->GetStorageShape().GetDim(3),
      OPS_LOG_E("[IFA]", "When inputLayout is BNSD/BSND, the headDims in queryShape[%ld] is not equal to the headDims in keyShape[%ld].",
      queryShape->GetStorageShape().GetDim(3), keyShape->GetStorageShape().GetDim(3)),return ge::GRAPH_FAILED);
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::CheckLse()
{
  if (!softmaxLseFlag_) {
    return ge::GRAPH_SUCCESS;
  }
  const gert::StorageShape *lseShape = context_->lseOut.shape;
  const gert::StorageShape *queryShape = context_->query.shape;
  OPS_ERR_IF(lseShape == nullptr,
             OPS_LOG_E(context_->opName, "SoftmaxLse shape is nullptr but softmaxLseFlag is true!"),
             return ge::GRAPH_FAILED);
  OPS_ERR_IF(context_->lseOut.desc == nullptr, OPS_LOG_E(context_->opName, "Desc of lseOut tensor is null."),
             return ge::GRAPH_FAILED);
  auto lseOutType_ = context_->lseOut.desc->GetDataType();
  OPS_ERR_IF(lseOutType_ != ge::DT_FLOAT,
             OPS_LOG_E(context_->opName, "Datatype of lseOut is %s, which is not supported.",
                       DataTypeToSerialString(lseOutType_).c_str()),
             return ge::GRAPH_FAILED);

  OPS_ERR_IF(lseShape->GetStorageShape().GetDimNum() != 4,
    OPS_LOG_E(context_->opName, "SoftmaxLse shape dim(%zu) should be 4!", lseShape->GetStorageShape().GetDimNum()),
      return ge::GRAPH_FAILED);
  OPS_ERR_IF(((lseShape->GetStorageShape().GetDim(0) != queryShape->GetStorageShape().GetDim(0)) ||
            (lseShape->GetStorageShape().GetDim(1) != numHeads_) || (lseShape->GetStorageShape().GetDim(2) != sOfQuery_) ||
            (lseShape->GetStorageShape().GetDim(3) != 1)),
            OPS_LOG_E(context_->opName, "SoftmaxLse shape[%ld, %ld, %ld, %ld] does not match BNS1[%ld, %d, %u, 1]!",
                      lseShape->GetStorageShape().GetDim(0), lseShape->GetStorageShape().GetDim(1),
                      lseShape->GetStorageShape().GetDim(2), lseShape->GetStorageShape().GetDim(3),
                      queryShape->GetStorageShape().GetDim(0), numHeads_, sOfQuery_),
                      return ge::GRAPH_FAILED);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::CheckKvCache() {
    maxBlockNumPerSeq_ = context_->blockTable.tensor->GetStorageShape().GetDim(1);
    sMax_ = maxBlockNumPerSeq_ * blockSize_;
    seqSize_ = sMax_;
    uint32_t kDimNum = context_->key.shape->GetStorageShape().GetDimNum();
    OPS_ERR_IF((kDimNum != 3 && kDimNum != 4),
            OPS_LOG_E(context_->opName, "When Page Attention scene, kvCache dimensions[%u] should be 3 or 4", kDimNum),
            return ge::GRAPH_FAILED);
    if (kDimNum == 3U) { // BSH
      pageAttentionKvLayoutType_ = kvCacheLayout::KV_CACHE_BSH;
    } else { // BNSD
      pageAttentionKvLayoutType_ = kvCacheLayout::KV_CACHE_BNSD;
    }
    const std::string inputLayoutStr = context_->layOut;
    OPS_ERR_IF((kDimNum == DIM_BNSD && inputLayout_ != IfaLayout::BNSD),
            OPS_LOG_E(context_->opName, "When Page Attention is enabled, kvCache is BNBD, query layout must be BNSD or BNSD_BSND"),
            return ge::GRAPH_FAILED);
    if (kDimNum == 3U) { // BSH
      uint32_t blockSize = context_->key.shape->GetStorageShape().GetDim(1);
      uint32_t hOfKeyCache = context_->key.shape->GetStorageShape().GetDim(2);
      uint32_t hOfKey = numKvHeads_ * headDim_;
      OPS_ERR_IF((blockSize != blockSize_),
              OPS_LOG_E(context_->opName, "When Page Attention is enabled, blockSize of kvCache[%u] should be %u", blockSize, blockSize_),
              return ge::GRAPH_FAILED);
      OPS_ERR_IF((hOfKeyCache != hOfKey),
              OPS_LOG_E(context_->opName, "When Page Attention is enabled, H of kvCache[%u] should be %u", hOfKeyCache, hOfKey),
              return ge::GRAPH_FAILED);
    } else {
      uint32_t nOfKey = context_->key.shape->GetStorageShape().GetDim(1);
      uint32_t blockSize = context_->key.shape->GetStorageShape().GetDim(2);
      uint32_t dimOfKey = context_->key.shape->GetStorageShape().GetDim(3);
      OPS_ERR_IF((blockSize != blockSize_),
              OPS_LOG_E(context_->opName, "When Page Attention is enabled, blockSize of kvCache[%u] should be %u", blockSize, blockSize_),
              return ge::GRAPH_FAILED);
      OPS_ERR_IF((nOfKey != numKvHeads_),
              OPS_LOG_E(context_->opName, "When Page Attention is enabled, numHeads of kvCache[%u] should be %u", nOfKey, numKvHeads_),
              return ge::GRAPH_FAILED);
      OPS_ERR_IF((dimOfKey != headDim_),
              OPS_LOG_E(context_->opName, "When Page Attention is enabled, headDim of kvCache[%u] should be %u", dimOfKey, headDim_),
              return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::KvShapePostProcess() {
  if (pageAttentionFlag_) {
    if (CheckKvCache() != ge::GRAPH_SUCCESS) {
      return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
  }

  for (size_t i = 0; i < context_->kCache.size(); i++) {
    auto keyShape = context_->kCache[i];
    auto valueShape = context_->vCache[i];

    OPS_ERR_IF((keyShape == nullptr || valueShape == nullptr),
                OPS_LOG_E(context_->opName, "Tensor shape of list[%zu] is null.", i),
                return ge::GRAPH_FAILED);

    if (!ShapeEqual(keyShape->GetStorageShape(), valueShape->GetStorageShape())) {
      OPS_LOG_E(context_->opName, "Key and value shape shoud be same.");
      return ge::GRAPH_FAILED;
    }

    if (CheckKVShape() != ge::GRAPH_SUCCESS || CheckKeyShapeTensor(keyShape->GetStorageShape(), i) != ge::GRAPH_SUCCESS) {
      return ge::GRAPH_FAILED;
    }

    uint32_t seqSize;
    if (inputLayout_ == IfaLayout::BSH_BSND) {
      seqSize = keyShape->GetStorageShape().GetDim(1);
    } else {
      seqSize = keyShape->GetStorageShape().GetDim(2);  // 2, dim of S
    }

    /* 原则上空tensor为S=0，兼容ShapeSize=0场景 */
    if (seqSize != 0 && keyShape->GetStorageShape().GetShapeSize() == 0) {
      seqSize = 0;
    }

    sMax_ = std::max(seqSize, sMax_);
    kvListSeqLens_.push_back(seqSize);
  }
  seqSize_ = sMax_;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::ZeroTensorProcess() {
  if (sMax_ == 0) {
    /*
     * 1024，空tensor场景下，作为默认值完成后续计算
     * 避免matmal tiling  softmax tiling异常
     * kernel计算使用真实的seqSize=0, 与actuseq_len流程归一
     */
    seqSize_ = 1024;
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::CheckKeyShapeTensor(const gert::Shape& aShape, size_t idx) {
  auto firstKeyShape = context_->kCache[0];
  std::string layOutStr = context_->layOut;
  if (layOutStr == "BNSD" || layOutStr == "BNSD_BSND") {
    OPS_ERR_IF(firstKeyShape->GetStorageShape().GetDim(0) != aShape.GetDim(0),
              OPS_LOG_E(context_->opName, "IFA check input param failed, the batch in keyShape must be same, batch in keyShape[0] is %ld, but batch in keyShape[%zu] is %ld.",
              firstKeyShape->GetStorageShape().GetDim(0), idx, aShape.GetDim(0)), return ge::GRAPH_FAILED);
    OPS_ERR_IF(firstKeyShape->GetStorageShape().GetDim(1) != aShape.GetDim(1),
              OPS_LOG_E(context_->opName, "IFA check input param failed, the numKvHeads in keyShape must be same, numKvHeads in keyShape[0] is %ld, but numKvHeads in keyShape[%zu] is %ld.",
              firstKeyShape->GetStorageShape().GetDim(1), idx, aShape.GetDim(1)), return ge::GRAPH_FAILED);
    OPS_ERR_IF(firstKeyShape->GetStorageShape().GetDim(3) != aShape.GetDim(3),
              OPS_LOG_E(context_->opName, "IFA check input param failed, the headDims in keyShape must be same, headDims in keyShape[0] is %ld, but headDims in keyShape[%zu] is %ld.",
              firstKeyShape->GetStorageShape().GetDim(3), idx, aShape.GetDim(3)), return ge::GRAPH_FAILED);
  } else if (layOutStr == "BSND") {
    OPS_ERR_IF(firstKeyShape->GetStorageShape().GetDim(0) != aShape.GetDim(0),
              OPS_LOG_E(context_->opName, "IFA check input param failed, the batch in keyShape must be same, batch in keyShape[0] is %ld, but batch in keyShape[%zu] is %ld.",
              firstKeyShape->GetStorageShape().GetDim(0), idx, aShape.GetDim(0)), return ge::GRAPH_FAILED);
    OPS_ERR_IF(firstKeyShape->GetStorageShape().GetDim(2) != aShape.GetDim(2),
              OPS_LOG_E(context_->opName, "IFA check input param failed, the numKvHeads in keyShape must be same, numKvHeads in keyShape[0] is %ld, but numKvHeads in keyShape[%zu] is %ld.",
              firstKeyShape->GetStorageShape().GetDim(2), idx, aShape.GetDim(2)), return ge::GRAPH_FAILED);
    OPS_ERR_IF(firstKeyShape->GetStorageShape().GetDim(3) != aShape.GetDim(3),
              OPS_LOG_E(context_->opName, "IFA check input param failed, the headDims in keyShape must be same, headDims in keyShape[0] is %ld, but headDims in keyShape[%zu] is %ld.",
              firstKeyShape->GetStorageShape().GetDim(3), idx, aShape.GetDim(3)), return ge::GRAPH_FAILED);
  } else if (layOutStr == "BSH") {
    OPS_ERR_IF(firstKeyShape->GetStorageShape().GetDim(0) != aShape.GetDim(0),
              OPS_LOG_E(context_->opName, "IFA check input param failed, the batch in keyShape must be same, batch in keyShape[0] is %ld, but batch in keyShape[%zu] is %ld.",
              firstKeyShape->GetStorageShape().GetDim(0), idx, aShape.GetDim(0)), return ge::GRAPH_FAILED);
    OPS_ERR_IF(firstKeyShape->GetStorageShape().GetDim(2) != aShape.GetDim(2),
              OPS_LOG_E(context_->opName, "IFA check input param failed, the H in keyShape must be same, H in keyShape[0] is %ld, but H in keyShape[%zu] is %ld.",
              firstKeyShape->GetStorageShape().GetDim(2), idx, aShape.GetDim(2)), return ge::GRAPH_FAILED);
  }
  return ge::GRAPH_SUCCESS;
}

bool IFATilingV2::ShapeEqual(const gert::Shape &aShape, const gert::Shape &bShape) {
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

bool IFATilingV2::CanChangeToNew() {
  if (inOutMode_ == TilingInOutMode::BF16_BF16) {
    return true;
  }
  if (inOutMode_ == TilingInOutMode::BF16_INT8) {
    return true;
  }

  if (inOutMode_ == TilingInOutMode::FP16_FP16 || inOutMode_ == TilingInOutMode::FP16_INT8) {
    return true;
  }
  return false;
}

bool IFATilingV2::CheckIfRollBack() {
  if (sMax_ == 0) {
    return false;  // 空tensor由新模板处理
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

ge::graphStatus IFATilingV2::InitInOutMode() {
  if (inputQType_ == ge::DT_INT8 && outputType_ == ge::DT_INT8) {
    inOutMode_ = TilingInOutMode::INT8_INT8;
  } else if (inputQType_ == ge::DT_INT8 && outputType_ == ge::DT_FLOAT16) {
    inOutMode_ = TilingInOutMode::INT8_FP16;
  } else if (inputQType_ == ge::DT_FLOAT16 && outputType_ == ge::DT_INT8) {
    inOutMode_ = TilingInOutMode::FP16_INT8;
  } else if (inputQType_ == ge::DT_FLOAT16 && outputType_ == ge::DT_FLOAT16) {
    inOutMode_ = TilingInOutMode::FP16_FP16;
  } else if (inputQType_ == ge::DT_BF16 && outputType_ == ge::DT_BF16) {
    inOutMode_ = TilingInOutMode::BF16_BF16;
  } else if (inputQType_ == ge::DT_BF16 && outputType_ == ge::DT_INT8) {
    inOutMode_ = TilingInOutMode::BF16_INT8;
  } else if (inputQType_ == ge::DT_FLOAT && outputType_ == ge::DT_FLOAT) {
    inOutMode_ = TilingInOutMode::FP32_FP32;
  } else {
    OPS_LOG_E(context_->opName, "Input dataType[%d] with output dataType[%d] is not currently supported.",
                                inputQType_, outputType_);
    return ge::GRAPH_FAILED;
  }
  if ((socVersion_ == IfaSocVersion::SOC_ASCEND_310P) && (inOutMode_ != TilingInOutMode::FP16_FP16)) {
    OPS_LOG_E(context_->opName,
      "Input dataType float16 with output dataType float16 is currently supported when 310P, but current input dataType is %d and output dataType is %d.",
      inputQType_, outputType_);
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::ProcessOptionalTensors() {
  if ((ProcessActualSeqLen() != ge::GRAPH_SUCCESS) ||
      (ProcessPseShift() != ge::GRAPH_SUCCESS) ||
      (ProcessAttenMask() != ge::GRAPH_SUCCESS) || (ProcessAttenMaskSparsePFA() != ge::GRAPH_SUCCESS) ||
      (ProcessQuant1() != ge::GRAPH_SUCCESS) || (ProcessQuant2() != ge::GRAPH_SUCCESS) ||
      (ProcessDequant1() != ge::GRAPH_SUCCESS) || (ProcessDequant2() != ge::GRAPH_SUCCESS) ||
      (ProcessAntiQuant() != ge::GRAPH_SUCCESS) || (ProcessBlockTable() != ge::GRAPH_SUCCESS) ||
      (ProcessQPaddingSize() != ge::GRAPH_SUCCESS) || (ProcessKVPaddingSize() != ge::GRAPH_SUCCESS)) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::ProcessPseShift() {
  // get pse shift data
  auto pseShiftInput = context_->pseShift.tensor;
  if (pseShiftInput == nullptr) {
    return ge::GRAPH_SUCCESS;
  }
  OPS_ERR_IF(context_->pseShift.desc == nullptr, OPS_LOG_E(context_->opName,
             "Desc of pseShift tensor is null."), return ge::GRAPH_FAILED);
  
  auto pseShiftDataType = context_->pseShift.desc->GetDataType();
  if (pseShiftDataType != ge::DT_FLOAT16 && pseShiftDataType != DT_BF16) {
    OPS_LOG_E(context_->opName, "Datatype of pseShift is %s, which is not supported.",
                                DataTypeToSerialString(pseShiftDataType).c_str());
    return ge::GRAPH_FAILED;
  }

  switch (pseShiftDataType) {
    case ge::DT_FLOAT16:
    case ge::DT_BF16:
      OPS_ERR_IF((inputQType_ != ge::DT_INT8) && (inputQType_ != pseShiftDataType),
                  OPS_LOG_E(context_->opName,
                  "Datatype of pseShift is %s, which does not match datatype of query: %s.",
                  DataTypeToSerialString(pseShiftDataType).c_str(), DataTypeToSerialString(inputQType_).c_str()),
                  return ge::GRAPH_FAILED);
      break;
    default:
      OPS_LOG_E(context_->opName,"Datatype %s is not currently supported.",
                                  DataTypeToSerialString(pseShiftDataType).c_str());
      return ge::GRAPH_FAILED;
  }

  // check pse shift shape (B/1, N, S0, Si)
  const gert::Shape pseShiftShape = pseShiftInput->GetStorageShape();
  uint32_t pseShiftDimNum = pseShiftShape.GetDimNum();
  OPS_ERR_IF(pseShiftDimNum != 4, OPS_LOG_E(context_->opName,
             "The dimension of pseShift must be 4, current dimension num is %u.", pseShiftDimNum),
             return GRAPH_FAILED);
  pseShiftBatch_ = pseShiftShape.GetDim(PSE_SHIFT_B);
  uint32_t pseShiftN = pseShiftShape.GetDim(PSE_SHIFT_N);
  pseShiftS0_ = pseShiftShape.GetDim(PSE_SHIFT_S0);
  pseShiftS1_ = pseShiftShape.GetDim(PSE_SHIFT_S1);
  OPS_ERR_IF(sOfQuery_ == 1 && ((pseShiftBatch_ != 1 && pseShiftBatch_ != batchSize_) || (pseShiftN != numHeads_) || (pseShiftS0_ != 1)),
              OPS_LOG_E(context_->opName,
              "The shape of pseShift is (%u, %u, %u, %u), which does not match (B, N, 1, S) or (1, N, 1, S).",
              pseShiftBatch_, pseShiftN, pseShiftS0_, pseShiftS1_),
              return ge::GRAPH_FAILED);
  OPS_ERR_IF(isPFAFlag_ && ((pseShiftBatch_ != 1 && pseShiftBatch_ != batchSize_) || (pseShiftN != numHeads_) || (pseShiftS0_ < sOfQuery_) ||
             (pseShiftS1_ < seqSize_)), OPS_LOG_E(context_->opName,
             "pseShift shape must be (1 or %u, %u, >=%u, >=%u), but now it is (%u, %u, %u, %u)",
             pseShiftBatch_, pseShiftN, sOfQuery_, seqSize_, pseShiftBatch_, pseShiftN, pseShiftS0_, pseShiftS1_),
  return false);
  OPS_ERR_IF(pseShiftS1_ < seqSize_,
    OPS_LOG_E(context_->opName, "The shape of pseShift is (%u, %u, %u, %u), pseShiftS[%u] shouldn't be less than sMax[%u]. "
              "When page attention is enabled, sMax is maxBlockPerSeq * blockNum.",
              pseShiftBatch_, pseShiftN, pseShiftS0_, pseShiftS1_, pseShiftS1_, seqSize_),
              return GRAPH_FAILED);

  // pse shift D is not 16 aligned
  OPS_ERR_IF(headDim_ % 16 != 0,
             OPS_LOG_E(context_->opName, "When pseShift is enabled, headDims should be 16 aligned."),
             return ge::GRAPH_FAILED);

  pseShiftFlag_ = true;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::ProcessAttenMaskSparsePFA() {
  if (!isPFAFlag_) {
    return ge::GRAPH_SUCCESS;
  }
  
  const gert::Tensor* maskShape = context_->attenMask.tensor;
  ge::DataType attenMaskType = context_->attenMask.desc ? context_->attenMask.desc->GetDataType() : ge::DT_UNDEFINED;

  bool enableMask = (maskShape != nullptr) && (maskShape->GetStorageShape().GetShapeSize() != 0);
  bool isDefaultSparseMode = (context_->sparseMode == nullptr) || ((context_->sparseMode != nullptr) && 
    (sparseMode_ == SPARSE_MODE_NO_MASK));

  if (enableMask) {
    if (!CheckMaskTypeAndShape(maskShape, attenMaskType)) {
      return ge::GRAPH_FAILED;
    }
    attenMaskFlag_ = true;
  } else {
    attenMaskFlag_ =false;
  }

  if (!CheckSparseMode(isDefaultSparseMode, enableMask)) {
    return ge::GRAPH_FAILED;
  }

  if (!CheckMaskCrossover(maskShape, attenMaskType, enableMask, isDefaultSparseMode)) {
    return ge::GRAPH_FAILED;
  }

  return ge::GRAPH_SUCCESS;
}

bool IFATilingV2::CheckMaskTypeAndShape(const gert::Tensor* maskShape, ge::DataType attenMaskType) {
  OPS_ERR_IF((maskShape->GetStorageShape().GetShapeSize() == gert::Shape::kInvalidDimValue),
    OPS_REPORT_VECTOR_INNER_ERR(context_->opName, "Get the shape size of attenMask failed."),
    return false);

  std::vector<ge::DataType> allowedMaskDtypes = {ge::DT_FLOAT16, ge::DT_BOOL, ge::DT_INT8, ge::DT_UINT8};
  auto maskTypeCheck = std::find(allowedMaskDtypes.begin(), allowedMaskDtypes.end(), attenMaskType);

  OPS_ERR_IF((maskTypeCheck == allowedMaskDtypes.end()), OPS_REPORT_VECTOR_INNER_ERR(context_->opName,
    "maskType(%s) should be DT_FLOAT16, DT_BOOL, DT_INT8 and DT_UINT8",
    GetPfaDataTypeStr(attenMaskType).c_str()), return false);

  // When in fp16 high-precision mode, the mask type only supports bool or int8.
  OPS_ERR_IF(((inputQType_ == ge::DT_FLOAT16) && (innerPrecise_ == IFA_HIGH_PRECISION)) &&
    (attenMaskType != ge::DT_BOOL) && (attenMaskType != ge::DT_INT8) && (attenMaskType != ge::DT_UINT8),
    OPS_REPORT_VECTOR_INNER_ERR(context_->opName,
      "maskType[%s] should be bool, int8 or uint8 when innerprecise_ = %d and input type is fp16.",
      GetPfaDataTypeStr(attenMaskType).c_str(), innerPrecise_),
    return false);
  // When bf16, the mask type only supports bool or int8.
  OPS_ERR_IF((inputQType_ == ge::DT_BF16) && (attenMaskType != ge::DT_BOOL) &&
    (attenMaskType != ge::DT_INT8) && (attenMaskType != ge::DT_UINT8),
    OPS_REPORT_VECTOR_INNER_ERR(context_->opName,
      "maskType[%s] should be bool, int8 or uint8 when input type is bfloat16", GetPfaDataTypeStr(attenMaskType).c_str()),
    return false);

  return true;
}

bool IFATilingV2::CheckSparseMode(bool isDefaultSparseMode, bool enableMask) {
  bool sparseCheck = false;
  if (context_->sparseMode != nullptr) {
    sparseCheck = ((sparseMode_ != SPARSE_MODE_NO_MASK) && (sparseMode_ != SPARSE_MODE_LEFT_UP) &&
      (sparseMode_ != SPARSE_MODE_RIGHT_DOWN) && (sparseMode_ != SPARSE_MODE_ALL_MASK) &&
      (sparseMode_ != SPARSE_MODE_BAND));
    OPS_ERR_IF(sparseCheck, OPS_REPORT_VECTOR_INNER_ERR(context_->opName,
        "sparse_mode = %d is out of range. Currently only 0,1,2,3,4 are supported.", sparseMode_),
      return false);
  }
  bool isBandMode = false;
  SetSparseModeData(isBandMode, enableMask, isDefaultSparseMode);

  OPS_ERR_IF((enableMask && (context_->sparseMode != nullptr) && (sparseMode_ == SPARSE_MODE_BAND) &&
    (preToken_ < 0 && nextToken_ < 0)), OPS_REPORT_VECTOR_INNER_ERR(context_->opName,
      "preTokens and nextTokens must not be negative in band mode, preTokens = %ld, nextTokens = %ld.",
      preToken_, nextToken_),
    return false); 

  OPS_ERR_IF((preToken_ < 0) && (nextToken_ < 0),
    OPS_REPORT_VECTOR_INNER_ERR(context_->opName,
      "preTokens and nextTokens cannot neither be negative number, preTokens = %ld, nextTokens = %ld.",
      preToken_, nextToken_),
    return false);

  OPS_ERR_IF((nextToken_ * (-1)) > preToken_, OPS_REPORT_VECTOR_INNER_ERR(context_->opName,
    "nexttoken line should be higher than pretoken line, preTokens = %ld, nextTokens = %ld.",
    preToken_, nextToken_),
  return false);

  OPS_ERR_IF(isDefaultSparseMode && (nextToken_ < 0) && (nextToken_ * (-1)) >= static_cast<int32_t>(sOfQuery_),
    OPS_REPORT_VECTOR_INNER_ERR(context_->opName,
      "nextTokens absolute value should be smaller than length of q, nextTokens = %ld, length of q = %u.",
      nextToken_, sOfQuery_),
    return false);

  OPS_ERR_IF(isDefaultSparseMode && (preToken_ < 0) && (preToken_ * (-1) >= static_cast<int32_t>(seqSize_)),
    OPS_REPORT_VECTOR_INNER_ERR(context_->opName,
      "preToken absolute value should be smaller than length of k and v "
      "(length of k and v + length of prefix when enable prefix), "
      "preTokens = %ld, seqLengthKV = %u, actualSharedPrefixLen = 0", preToken_, seqSize_), // 预留prefix
    return false);
  OPS_ERR_IF((outputType_ == ge::DT_INT8 && isBandMode && ((preToken_ < 0) || nextToken_ < 0)),
    OPS_REPORT_VECTOR_INNER_ERR(context_->opName,
      "When output type is int8, sparse mode = 4, preTokens (%ld) or nextTokens (%ld) cannot be negative.",
      preToken_, nextToken_),
    return false);

  return true;
}

void IFATilingV2::SetSparseModeData(bool& isBandMode, bool enableMask, bool isDefaultSparseMode) {
  if (preToken_ > SPARSE_MODE_INT_MAX) {
    preToken_ = SPARSE_MODE_INT_MAX;
  } else if (preToken_ < -(SPARSE_MODE_INT_MAX)) {
    preToken_ = -(SPARSE_MODE_INT_MAX);
  }

  if (nextToken_ > SPARSE_MODE_INT_MAX) {
    nextToken_ = SPARSE_MODE_INT_MAX;
  } else if (nextToken_ < -(SPARSE_MODE_INT_MAX)) {
    nextToken_ = -(SPARSE_MODE_INT_MAX);
  }

  if (enableMask && (context_->sparseMode != nullptr)) {
    if (sparseMode_ == SPARSE_MODE_LEFT_UP) {
      preToken_ = SPARSE_MODE_INT_MAX;
      nextToken_ = 0;
      // Right down tokens are calculated on the kernel side.
    } else if (sparseMode_ == SPARSE_MODE_RIGHT_DOWN) {
      preToken_ = SPARSE_MODE_INT_MAX;
    } else if (sparseMode_ == SPARSE_MODE_ALL_MASK) {
      preToken_ = SPARSE_MODE_INT_MAX;
      nextToken_ = SPARSE_MODE_INT_MAX;
    } else if (sparseMode_ == SPARSE_MODE_BAND) {
      isBandMode = true;
    } 
    OPS_LOG_I(context_->opName, "sparseMode is %d.", sparseMode_);
  }
  if ((context_->sparseMode != nullptr) && (sparseMode_ == SPARSE_MODE_NO_MASK)) {
    // sparse mode need process attention mask when empty tensor scenes as same.
    if (!enableMask) {
      preToken_ = SPARSE_MODE_INT_MAX;
      nextToken_ = SPARSE_MODE_INT_MAX;
    }
  }
  if (isDefaultSparseMode && qPaddingSizeFlag_) {
    // For scenes with sparse mode=0 and left padding, the attention mask part is fully calculated
    preToken_ = SPARSE_MODE_INT_MAX;
    nextToken_ = SPARSE_MODE_INT_MAX;
  }
}

bool IFATilingV2::CheckMaskCrossover(const gert::Tensor* maskShape, ge::DataType attenMaskType,
  bool enableMask, bool isDefaultSparseMode) {
  if ((context_->sparseMode != nullptr) && (sparseMode_ == SPARSE_MODE_LEFT_UP || sparseMode_ == SPARSE_MODE_RIGHT_DOWN ||
    sparseMode_ == SPARSE_MODE_ALL_MASK || sparseMode_ == SPARSE_MODE_BAND)) {
    OPS_ERR_IF(!enableMask, OPS_REPORT_VECTOR_INNER_ERR(context_->opName, 
        "attenMask should not be null when sparse_mode is %d.", sparseMode_),
      return false);

    // When sparse=2, 3, 4, the mask type only supports bool, int8, uint8
    OPS_ERR_IF((sparseMode_ != SPARSE_MODE_ALL_MASK) && (attenMaskType != ge::DT_BOOL) &&
      (attenMaskType != ge::DT_INT8) && (attenMaskType != ge::DT_UINT8),
      OPS_REPORT_VECTOR_INNER_ERR(context_->opName,
        "maskType[%s] should be bool, int8 or uint8 when sparse mode is %d.",
        GetPfaDataTypeStr(attenMaskType).c_str(), sparseMode_),
      return false);
  } else if (!enableMask) {
    return true;
  }

  // FP16 mask type does not support invalid line correction.
  OPS_ERR_IF((attenMaskType == ge::DT_FLOAT16 && isRowInvalid_),
    OPS_REPORT_VECTOR_INNER_ERR(context_->opName,
      "maskType[%s] should not be float16 when innerPrecise = 2 or 3",
      GetPfaDataTypeStr(attenMaskType).c_str()),
    return false);
  if (!CheckMaskShapeCrossSparse(maskShape, isDefaultSparseMode)) {
    return false;
  }
  return true;
}

bool IFATilingV2::CheckMaskShapeCrossSparse(const gert::Tensor* maskShape, bool isDefaultSparseMode) {
  size_t attenMaskDim = maskShape->GetStorageShape().GetDimNum();
  int64_t attenMaskN = 1U;
  attenMaskQSize_ = 0;
  attenMaskSize_ = 0;
  bool checkMask = false;
  std::string strMaskShape;

  if (attenMaskDim == MASKDIM_SS) {
    attenMaskQSize_ = maskShape->GetStorageShape().GetDim(0);
    attenMaskSize_ = maskShape->GetStorageShape().GetDim(1);
    strMaskShape = std::to_string(attenMaskQSize_) + ", " + std::to_string(attenMaskSize_);
  } else if (attenMaskDim == MASKDIM_BSS) {
    attenMaskBatch_ = maskShape->GetStorageShape().GetDim(0);
    attenMaskQSize_ = maskShape->GetStorageShape().GetDim(1);
    attenMaskSize_ = maskShape->GetStorageShape().GetDim(2); // 2: When the dim is 3, the second dimension is S2.
    strMaskShape = std::to_string(attenMaskBatch_) + ", " + std::to_string(attenMaskQSize_) + ", " + 
      std::to_string(attenMaskSize_);
  } else if (attenMaskDim == MASKDIM_B1SS) {
    attenMaskBatch_ = maskShape->GetStorageShape().GetDim(0);
    attenMaskN = maskShape->GetStorageShape().GetDim(1);
    attenMaskQSize_ = maskShape->GetStorageShape().GetDim(2); // 2: When the dim is 4, the second dimension is S1.
    attenMaskSize_ = maskShape->GetStorageShape().GetDim(3); // 3: When the dim is 4, the third dimension is S2.
    strMaskShape = std::to_string(attenMaskBatch_) + ", " + std::to_string(attenMaskN) + ", " + 
      std::to_string(attenMaskQSize_) + ", " + std::to_string(attenMaskSize_);
  } else {
    OPS_LOG_E(context_->opName, "attenMask dim(%zu) must be 2 or 3 or 4!", attenMaskDim);
    return false;
  }

  if (isDefaultSparseMode || (context_->sparseMode != nullptr && sparseMode_ == SPARSE_MODE_ALL_MASK)) {
    checkMask = (attenMaskQSize_ >= sOfQuery_) && (attenMaskSize_ >= seqSize_) && 
      (attenMaskBatch_ == 1 || attenMaskBatch_ == batchSize_) && (attenMaskN == 1);
  } else if ((context_->sparseMode != nullptr) && ((sparseMode_ == SPARSE_MODE_LEFT_UP) ||
    (sparseMode_ == SPARSE_MODE_RIGHT_DOWN) || (sparseMode_ == SPARSE_MODE_BAND))) {
    checkMask = (attenMaskBatch_ == 1) && (attenMaskN == 1) &&
      (attenMaskQSize_ == SPARSE_OPTIMIZE_ATTENTION_SIZE) && (attenMaskSize_ == SPARSE_OPTIMIZE_ATTENTION_SIZE);
  }

  if (isDefaultSparseMode || ((context_->sparseMode != nullptr) && (sparseMode_ == SPARSE_MODE_ALL_MASK))) {
    OPS_ERR_IF(!checkMask, OPS_REPORT_VECTOR_INNER_ERR(context_->opName,
        "attenMask batch(%u) must be 1 or %u, attenMask Q_S(%u) must be larger than or equal to sQ(%u),"
        "attenMask KV_S(%u) must be larger than or equal to sK(%u), please check",
        attenMaskBatch_, batchSize_, attenMaskQSize_, sOfQuery_, attenMaskSize_, seqSize_),
      return false);
  }
  if ((context_->sparseMode != nullptr) && ((sparseMode_ == SPARSE_MODE_LEFT_UP) ||
    (sparseMode_ == SPARSE_MODE_RIGHT_DOWN) || (sparseMode_ == SPARSE_MODE_BAND)) && !checkMask) {
    OPS_LOG_E(context_->opName,
      "attenMask shape must be (2048, 2048) or (1, 2048, 2048) or (1, 1, 2048, 2048) when sparse mode = %d.", sparseMode_);
    OPS_LOG_E(context_->opName, "attenMask shape is (%s).", strMaskShape.c_str());
    return false;
  }
  return true;
}

ge::graphStatus IFATilingV2::ProcessAttenMask() {
  if (isPFAFlag_) {
    return ge::GRAPH_SUCCESS;
  }
  auto maskShape = context_->attenMask.tensor;  // input shape = 4
  if (maskShape == nullptr || maskShape->GetStorageShape().GetShapeSize() == 0) {
    attenMaskFlag_ = false;
    OPS_LOG_D(context_->opName, "AttenMask tensor exists, but attenMask is null or attenMask shapeSize is 0.");
    return ge::GRAPH_SUCCESS;
  }

  uint32_t batchSizeOfMask = maskShape->GetStorageShape().GetDim(0);
  ge::DataType attenMaskType = context_->attenMask.desc->GetDataType();
  OPS_ERR_IF(batchSizeOfMask != batchSize_,
    OPS_LOG_E(context_->opName, "BatchSize[%u] of attenMask must be equal to batchSize[%u] of query.",
              batchSizeOfMask, batchSize_),
              return ge::GRAPH_FAILED);

  OPS_ERR_IF((attenMaskType != ge::DT_BOOL && attenMaskType != ge::DT_INT8 && attenMaskType != ge::DT_UINT8),
    OPS_LOG_E(context_->opName, "Not support attenMask type %s, only support bool, int8 and uint8.", DataTypeToSerialString(attenMaskType).c_str()),
              return ge::GRAPH_FAILED);

  uint32_t minAttenMaskSize = pageAttentionFlag_ ? sMax_ : maxActualseq_;
  attenMaskSize_ = maskShape->GetStorageShape().GetDim(maskShape->GetStorageShape().GetDimNum() - 1);
  OPS_ERR_IF(attenMaskSize_ < minAttenMaskSize,
    OPS_LOG_E(context_->opName, "S Size[%u] of attenMask must be greater than or equal to sMax[%u].",
              attenMaskSize_, minAttenMaskSize),
              return ge::GRAPH_FAILED);

  attenMaskFlag_ = true;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::ProcessActualSeqLen() {
  if (isPFAFlag_ && context_->actualSeqLengthsQ.tensor != nullptr) {
    const gert::Tensor* actSeqLen = context_->actualSeqLengthsQ.tensor;
    actualLenQDims_ = actSeqLen->GetShapeSize();
    actualSeqLenQFlag_ = !(actualLenQDims_ == 0 || actSeqLen->GetData<int64_t>() == nullptr);
    if (actualSeqLenQFlag_) {
      OPS_ERR_IF(actualLenQDims_ != 1 && actualLenQDims_ < batchSize_,
        OPS_LOG_E(context_->opName, "ActualSeqLengths size(%d) of query should be greater than or equal to query batch[%u] or equal to 1.",
        actualLenQDims_, batchSize_),
        return ge::GRAPH_FAILED);
      uint32_t actSeqLengthSize = std::min(actualLenQDims_, batchSize_);
      for (uint32_t i = 0; i < actSeqLengthSize; ++i) {
        int64_t actSeqTmp = actSeqLen->GetData<int64_t>()[i];
        OPS_ERR_IF(actSeqTmp < 0 || actSeqTmp > sOfQuery_, OPS_LOG_E(context_->opName,
          "ActualSeqLengths[%u](%ld) must be in range[0, %u]!", i, actSeqTmp, sOfQuery_),
          return ge::GRAPH_FAILED);
        if (actSeqTmp != static_cast<int64_t>(sOfQuery_)) {
          needInit_ = true;
        }
      }
    }
  }
  if (context_->actualSeqLengths.tensor == nullptr) {
    maxActualseq_ = sMax_;

    // pa场景必须带actual_seq_lens；第1次tiling调用时(isWorkspace为true) actualSeqLengths会被强制置None，需要跳过校验
    OPS_LOG_D(context_->opName, "IsWorkspace:%d", isWorkspace_);
    OPS_ERR_IF(pageAttentionFlag_ && (!isWorkspace_),
               OPS_LOG_E(context_->opName, "When page attention scene, actualSeqLengths must exist."),
               return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
  }

  actualSeqLenFlag_ = true;
  actualLenDims_ = context_->actualSeqLengths.tensor->GetShapeSize();
  if (actualLenDims_ == 0) {
      // pa场景必须带actual_seq_lens
      if (pageAttentionFlag_) {
        OPS_LOG_E(context_->opName, "When page attention scene, size of actualSeqLengths can not be zero.");
        return ge::GRAPH_FAILED;
      }
      maxActualseq_ = sMax_;
      return ge::GRAPH_SUCCESS;
  }

  OPS_ERR_IF(actualLenDims_ != 1 && actualLenDims_ < batchSize_,
             OPS_LOG_E(context_->opName, "ActualSeqLengths size[%u] should be greater than or equal to query batch[%u] or equal to 1.",
             actualLenDims_, batchSize_),
             return ge::GRAPH_FAILED);

  actualLenDims_ = std::min(actualLenDims_, batchSize_);

  const int64_t* actualLenData = context_->actualSeqLengths.tensor->GetData<int64_t>();
  if (actualLenData != nullptr) {
    uint32_t loop = ((actualLenDims_ == 1) && (kvListSeqLens_.size() == 1)) ? 1 : batchSize_;
    for (uint32_t i = 0; i < loop; i++) {
      int64_t actLen = (actualLenDims_ == 1) ? actualLenData[0] : actualLenData[i];
      OPS_ERR_IF(actLen < 0,  //actulSeqLengths必须大于0
               OPS_LOG_E(context_->opName, "ActualSeqLengths must be greater than or equal to 0."),
               return ge::GRAPH_FAILED);
      if (!pageAttentionFlag_) {
        uint32_t seqSize = (kvListSeqLens_.size() == 1) ? kvListSeqLens_[0] : kvListSeqLens_[i];
        OPS_ERR_IF(static_cast<uint32_t>(actLen) > seqSize,
                   OPS_LOG_E(context_->opName,
                   "ActualSeqLengths[%d](%ld) cannot be greater than seqLength(%d) in input key.", i, actLen, seqSize),
                   return ge::GRAPH_FAILED);
      }
      totalBatchActlen += actLen;
      maxActualseq_ = maxActualseq_ < static_cast<uint32_t>(actLen) ? static_cast<uint32_t>(actLen) : maxActualseq_;
    }
  } else {
    // pa场景必须带actual_seq_lens
    if (pageAttentionFlag_ && (!isWorkspace_)) {
      OPS_LOG_E(context_->opName, "When page attention scene, data of actualSeqLengths can not be null.");
      return ge::GRAPH_FAILED;
    }
    maxActualseq_ = sMax_;
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::ProcessQuant1() {
  auto dqtScale1 = context_->deqScale1.tensor;
  auto qtScale1 = context_->quantScale1.tensor;
  auto dqtScale2 = context_->deqScale2.tensor;

  if (inputQType_ == ge::DT_INT8) {
    OPS_ERR_IF(dqtScale1 == nullptr,
               OPS_LOG_E(context_->opName, "Input dataType is int8, but dequantScale1 is null."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(qtScale1 == nullptr,
               OPS_LOG_E(context_->opName, "Input dataType is int8, but quantScale1 is null."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(dqtScale2 == nullptr,
               OPS_LOG_E(context_->opName, "Input dataType is int8, but dequantScale2 is null."),
               return ge::GRAPH_FAILED);

    if (dqtScale1->GetShapeSize() != 1 || qtScale1->GetShapeSize() != 1 || dqtScale2->GetShapeSize() != 1) {
      OPS_LOG_E(context_->opName,
                "Input dataType is int8, dequantScale1/quantScale1/dequantScale2 size should be 1. "
                "But their size are %ld, %ld, %ld.",
                dqtScale1->GetShapeSize(), qtScale1->GetShapeSize(), dqtScale2->GetShapeSize());
      return ge::GRAPH_FAILED;
    }
  } else {
    OPS_ERR_IF(dqtScale1 != nullptr,
               OPS_LOG_E(context_->opName, "Input dataType is not int8, but dequantScale1 exists."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(qtScale1 != nullptr,
               OPS_LOG_E(context_->opName, "Input dataType is not int8, but quantScale1 exists."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(dqtScale2 != nullptr,
               OPS_LOG_E(context_->opName, "Input dataType is not int8, but dequantScale2 exists."),
               return ge::GRAPH_FAILED);
  }

  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::CheckQuant2Shape(const gert::Shape &inputParaShape) {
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

  bool validShape = (inputParaShape == expectParamShapeBNSD) || (inputParaShape == expectParamShapeBSND) ||
      (inputParaShape == expectParamShapeBH) || (inputParaShape == expectParamShapeBNSD_2) ||
      (inputParaShape == expectParamShapeBSND_2) || (inputParaShape == expectParamShapeBH_2) ||
      (inputParaShape == expectParamShapeBNSD_3) || (inputParaShape == expectParamShapeBSND_3) ||
      (inputParaShape == expectParamShapeBH_3);

  if (!validShape && inputParaShape.GetDimNum() == DIM_BNSD) {
    OPS_LOG_E(context_->opName,
              "The shape of postquant parameter[%ld, %ld, %ld, %ld] is not expected shape. "
              "Expect [1, %u, 1, %u] or [1, 1, %u, %u].",
              inputParaShape.GetDim(BNSD_B_IDX), inputParaShape.GetDim(BNSD_N_IDX), inputParaShape.GetDim(BNSD_S_IDX),
              inputParaShape.GetDim(BNSD_D_IDX), headnum, headsize, headnum, headsize);
    return ge::GRAPH_FAILED;
  }

  if (!validShape && inputParaShape.GetDimNum() == 3) { // dim is 3
    OPS_LOG_E(context_->opName,
              "The shape of postquant parameter[%ld, %ld, %ld] is not expected shape. "
              "Expect [%u, 1, %u], [1, %u, %u] or [1, 1, %u].",
              inputParaShape.GetDim(BNSD_B_IDX), inputParaShape.GetDim(BNSD_N_IDX), inputParaShape.GetDim(BNSD_S_IDX),
              headnum, headsize, headnum, headsize, headnum * headsize);
    return ge::GRAPH_FAILED;
  }

  if (!validShape && inputParaShape.GetDimNum() == DIM_BH) {
    OPS_LOG_E(context_->opName, "The shape of postquant parameter[%ld, %ld] is not expected[1, %u] or [%u, %u].",
              inputParaShape.GetDim(BH_B_IDX), inputParaShape.GetDim(BH_H_IDX), headnum * headsize, headnum, headsize);
    return ge::GRAPH_FAILED;
  }

  if (!validShape && inputParaShape.GetDimNum() == 1) {
    OPS_LOG_E(context_->opName, "The shape of postquant parameter[%ld] is not expected[%u].",
              inputParaShape.GetDim(BH_B_IDX), headnum * headsize);
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::ProcessQuant2Dtype() {
  if (outputType_ == ge::DT_INT8) {
    OPS_ERR_IF(context_->quantScale2.tensor == nullptr,
               OPS_LOG_E(context_->opName,
               "Output datatype is int8, but input tensor quantScale2 is null."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->quantScale2.desc == nullptr,
               OPS_LOG_E(context_->opName, "Desc of quantScale2 input tensor is null."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->quantScale2.desc->GetDataType() != ge::DT_BF16 &&
               context_->quantScale2.desc->GetDataType() != ge::DT_FLOAT,
               OPS_LOG_E(context_->opName, "QuantScale2 type should be bf16 or fp32."),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->quantOffset2.desc != nullptr &&
               context_->quantScale2.desc->GetDataType() != context_->quantOffset2.desc->GetDataType(),
               OPS_LOG_E(context_->opName, "QuantScale2 datatype[%d] and quantOffset2 datatype[%d] are not the same.",
                         context_->quantScale2.desc->GetDataType(), context_->quantOffset2.desc->GetDataType()),
               return ge::GRAPH_FAILED);
    OPS_ERR_IF(inputQType_ != ge::DT_BF16 && context_->quantScale2.desc->GetDataType() == ge::DT_BF16,
               OPS_LOG_E(context_->opName, "QuantScale2 and quantOffset2 support bf16 when inputQ type is bf16."),
               return ge::GRAPH_FAILED);
    if (context_->quantScale2.desc->GetDataType() == ge::DT_BF16) {
      tilingData_->outputParams.set_isOutQuantTypeBf16(1);
    }
  } else {
    OPS_ERR_IF(context_->quantScale2.tensor != nullptr,
              OPS_LOG_E(context_->opName, "AttentionOut datatype is not int8, but quantScale2 exists."),
              return ge::GRAPH_FAILED);
    OPS_ERR_IF(context_->quantOffset2.tensor != nullptr,
              OPS_LOG_E(context_->opName, "AttentionOut datatype is not int8, but quantOffset2 exists."),
              return ge::GRAPH_FAILED);
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::ProcessQuant2() {
  auto qtScale2 = context_->quantScale2.tensor;
  auto qtOffset2 = context_->quantOffset2.tensor;
  auto qtScale2Desc = context_->quantScale2.desc;
  auto qtOffset2Desc = context_->quantOffset2.desc;

  if (ProcessQuant2Dtype() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  if (outputType_ == ge::DT_INT8) {
    if (qtScale2->GetShapeSize() == 1) {
      OPS_LOG_D(context_->opName, "QuantScale2 is a const value.");
    } else {
      OPS_LOG_D(context_->opName, "QuantScale2 is a tensor.");
      if (CheckQuant2Shape(qtScale2->GetStorageShape()) != ge::GRAPH_SUCCESS) {
        OPS_LOG_E(context_->opName, "Check quantScale2 shape failed.");
        return ge::GRAPH_FAILED;
      }
      tilingData_->outputParams.set_isPerChnOut(1);
    }

    // for offset optional
    if (qtOffset2 != nullptr && qtOffset2Desc != nullptr && qtScale2Desc != nullptr) {
      OPS_ERR_IF(qtScale2Desc->GetDataType() != qtOffset2Desc->GetDataType(),
                OPS_LOG_E(context_->opName, "QuantScale2 and quantOffset2 should have the same datatype."),
                return ge::GRAPH_FAILED);
      if (qtOffset2->GetShapeSize() == 1) {
        OPS_LOG_D(context_->opName, "QuantOffset2 is a const value.");
      } else {
        OPS_LOG_D(context_->opName, "QuantOffset2 is a tensor.");
        OPS_ERR_IF(CheckQuant2Shape(qtOffset2->GetStorageShape()) != ge::GRAPH_SUCCESS,
                  OPS_LOG_E(context_->opName, "Check quantOffset2 shape failed."),
                  return ge::GRAPH_FAILED);
        tilingData_->outputParams.set_isPerChnOut(1);
      }
    }
  }

  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::ProcessDequant1() {
  if (context_->deqScale1.tensor == nullptr) {
    return ge::GRAPH_SUCCESS;
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::ProcessDequant2() {
  if (context_->deqScale2.tensor == nullptr) {
    return ge::GRAPH_SUCCESS;
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::CheckKVAntiQuantPerChannel(const gert::Shape& inputParaShape) {
  std::string layOutStr = context_->layOut;
  gert::Shape expectParamShapeBNSD = gert::Shape({antiquantNum_, numKvHeads_, 1, headDim_});
  gert::Shape expectParamShapeBSNDType1 = gert::Shape({antiquantNum_, 1, numKvHeads_, headDim_});
  gert::Shape expectParamShapeBSNDType2 = gert::Shape({antiquantNum_, numKvHeads_, headDim_});
  gert::Shape expectParamShapeBH = gert::Shape({antiquantNum_, numKvHeads_ * headDim_});
  if (!kvAntiParamSplitFlag_ || sOfQuery_ == 1) {
    bool validOffsetShape = true;
    if (isPFAFlag_) {
      validOffsetShape = (inputParaShape == expectParamShapeBNSD) ||
                         (inputParaShape == expectParamShapeBSNDType2) || (inputParaShape == expectParamShapeBH);
    } else {
      validOffsetShape = (inputParaShape == expectParamShapeBNSD) || (inputParaShape == expectParamShapeBSNDType1) ||
                         (inputParaShape == expectParamShapeBSNDType2) || (inputParaShape == expectParamShapeBH);
    }

    OPS_ERR_IF((!validOffsetShape && inputParaShape.GetDimNum() == DIM_PER_CHANNEL_BNSD),
      OPS_LOG_E(context_->opName, "The shape of antiquant parameter[%ld, %ld, %ld, %ld] is not expected. "
        "Expect [%u, %u, 1, %u] or [%u, %u, %u] or [%u, %u] when per_channel mode.", inputParaShape.GetDim(BNSD_B_IDX),
        inputParaShape.GetDim(BNSD_N_IDX), inputParaShape.GetDim(BNSD_S_IDX), inputParaShape.GetDim(BNSD_D_IDX),
        antiquantNum_, numKvHeads_, headDim_, antiquantNum_, numKvHeads_, headDim_, antiquantNum_, numKvHeads_ * headDim_),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF((!validOffsetShape && inputParaShape.GetDimNum() == DIM_PER_CHANNEL_BSND),
      OPS_LOG_E(context_->opName, "The shape of antiquant parameter[%ld, %ld, %ld] is not expected. "
        "Expect [%u, %u, 1, %u] or [%u, %u, %u] or [%u, %u] when per_channel mode.", inputParaShape.GetDim(BND_B_IDX),
        inputParaShape.GetDim(BND_N_IDX), inputParaShape.GetDim(BND_D_IDX), antiquantNum_, numKvHeads_, headDim_,
        antiquantNum_, numKvHeads_, headDim_, antiquantNum_, numKvHeads_ * headDim_),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF((!validOffsetShape && inputParaShape.GetDimNum() == DIM_BH),
      OPS_LOG_E(context_->opName, "The shape of antiquant parameter[%ld, %ld] is not expected. "
        "Expect [%u, %u, 1, %u] or [%u, %u, %u] or [%u, %u] when per_channel mode.", inputParaShape.GetDim(BH_B_IDX),
        inputParaShape.GetDim(BH_H_IDX), antiquantNum_, numKvHeads_, headDim_, antiquantNum_, numKvHeads_, headDim_,
        antiquantNum_, numKvHeads_ * headDim_),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(!validOffsetShape,
      OPS_LOG_E(context_->opName, "The layout[%lu] does not match the dimension of antiquant, " 
                "when per_channel mode, it should be 2, 3 or 4.",
                inputParaShape.GetDimNum()),
                return ge::GRAPH_FAILED);
    } else {
      gert::Shape expectParamShapeN1D = gert::Shape({numKvHeads_, 1, headDim_});
      gert::Shape expectParamShapeND = gert::Shape({numKvHeads_, headDim_});
      gert::Shape expectParamShapeH = gert::Shape({numKvHeads_ * headDim_});
      bool validOffsetShape = (inputParaShape == expectParamShapeN1D) || (inputParaShape == expectParamShapeND) ||
                              (inputParaShape == expectParamShapeH) || (inputParaShape == expectParamShapeBNSD) ||
                              (inputParaShape == expectParamShapeBSNDType2) || (inputParaShape == expectParamShapeBH);
      OPS_ERR_IF((!validOffsetShape && inputParaShape.GetDimNum() == DIM_PER_CHANNEL_BNSD), // 1N1D
        OPS_LOG_E(context_->opName, "The shape of antiquant parameter[%ld, %ld, %ld, %ld] is not expected. "
          "Expect [1, %u, 1, %u] or [1, %u, %u] or [1, %u] or [%u, 1, %u] or [%u, %u] or [%u] when per_channel mode.",
          inputParaShape.GetDim(BNSD_B_IDX), inputParaShape.GetDim(BNSD_N_IDX), inputParaShape.GetDim(BNSD_S_IDX),
          inputParaShape.GetDim(BNSD_D_IDX), numKvHeads_, headDim_, numKvHeads_, headDim_, numKvHeads_ * headDim_,
          numKvHeads_, headDim_, numKvHeads_, headDim_, numKvHeads_ * headDim_),
          return ge::GRAPH_FAILED);
      OPS_ERR_IF((!validOffsetShape && inputParaShape.GetDimNum() == DIM_PER_CHANNEL_BSND), // N1D
        OPS_LOG_E(context_->opName, "The shape of antiquant parameter[%ld, %ld, %ld] is not expected. "
          "Expect [1, %u, 1, %u] or [1, %u, %u] or [1, %u] or [%u, 1, %u] or [%u, %u] or [%u] when per_channel mode.",
          inputParaShape.GetDim(BND_B_IDX), inputParaShape.GetDim(BND_N_IDX), inputParaShape.GetDim(BND_D_IDX),
          numKvHeads_, headDim_, numKvHeads_, headDim_, numKvHeads_ * headDim_, numKvHeads_, headDim_, numKvHeads_,
          headDim_, numKvHeads_ * headDim_),
          return ge::GRAPH_FAILED);
      OPS_ERR_IF((!validOffsetShape && inputParaShape.GetDimNum() == DIM_BH), // ND or 1H
        OPS_LOG_E(context_->opName, "The shape of antiquant parameter[%ld, %ld] is not expected. "
          "Expect [1, %u, 1, %u] or [1, %u, %u] or [1, %u] or [%u, 1, %u] or [%u, %u] or [%u] when per_channel mode.",
          inputParaShape.GetDim(BH_B_IDX), inputParaShape.GetDim(BH_H_IDX),
          numKvHeads_, headDim_, numKvHeads_, headDim_, numKvHeads_ * headDim_, numKvHeads_, headDim_, numKvHeads_,
          headDim_, numKvHeads_ * headDim_),
          return ge::GRAPH_FAILED);
      OPS_ERR_IF(!validOffsetShape,
        OPS_LOG_E(context_->opName, "The layout[%lu] does not match the dimension of antiquant when per_channel mode, it should be 1, 2, 3 or 4.",
                  inputParaShape.GetDimNum()),
                  return ge::GRAPH_FAILED);
    }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::CheckKVAntiQuantParamsShapeInPageAttention(const gert::Shape &inputParaShape) {
  if (antiquantPerHeadFlag_) { // per-token-head, [block_num, kv_head_num, block_size]
    OPS_ERR_IF((inputParaShape.GetDim(0) != totalBlockNum_),
        OPS_LOG_E(context_->opName,
            "The 1st dimension of antiquant parameter should be %u instead of the current %ld.",
            totalBlockNum_, inputParaShape.GetDim(0)),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        (inputParaShape.GetDim(1) != numKvHeads_),
        OPS_LOG_E(context_->opName,
            "The 2nd dimension of antiquant parameter should be %u instead of the current %ld.",
            numKvHeads_, inputParaShape.GetDim(1)),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        (inputParaShape.GetDim(2) != blockSize_),
        OPS_LOG_E(context_->opName,
            "The 3rd dimension of antiquant parameter should be %u instead of the current %ld.",
            blockSize_, inputParaShape.GetDim(2)),
        return ge::GRAPH_FAILED);
  } else { // per-token, [block_num, block_size]
      OPS_ERR_IF((inputParaShape.GetDim(0) != totalBlockNum_),
          OPS_LOG_E(context_->opName,
              "The 1st dimension of antiquant parameter should be %u instead of the current %ld.",
              totalBlockNum_, inputParaShape.GetDim(0)),
          return ge::GRAPH_FAILED);
      OPS_ERR_IF(
          (inputParaShape.GetDim(1) != blockSize_),
          OPS_LOG_E(context_->opName,
              "The 2nd dimension of antiquant parameter should be %u instead of the current %ld.",
              blockSize_, inputParaShape.GetDim(1)),
          return ge::GRAPH_FAILED);
  }
  return ge::GRAPH_SUCCESS;
}


ge::graphStatus IFATilingV2::CheckKVAntiQuantParaShapeLegal(const int64_t antiquantMode, const gert::Shape &inputParaShape) {
  if (kvAntiParamSplitFlag_) {
    antiquantNum_ = 1;
  }
  if (antiquantMode == PER_CHANNEL_MODE) { // per-channel or per-tensor
    if (inputParaShape.GetDimNum() == DIM_PER_TENSOR) {
      gert::Shape expectPerTensorShape = gert::Shape({antiquantNum_});
      if (inputParaShape == expectPerTensorShape) {
        antiquantPerTensorFlag_ = 1;
      } else {
        gert::Shape expectPerChannelShape = gert::Shape({numKvHeads_ * headDim_});
        if (isPFAFlag_ && inputParaShape == expectPerChannelShape) { // PFA PerChannel可能输入shape为H
          return ge::GRAPH_SUCCESS;
        } else if (isPFAFlag_ && inputParaShape != expectPerChannelShape) {
          OPS_LOG_E(context_->opName, "The shape of antiquant parameter[%ld] is not expected."
            "Expect[%u] when per-tensor mode or expect[%u] when per-channel mode.",
            inputParaShape.GetDim(BH_B_IDX), antiquantNum_, numKvHeads_ * headDim_);
            return ge::GRAPH_FAILED;
        } else {
          OPS_LOG_E(context_->opName, "The shape of antiquant parameter[%ld] is not expected. Expect[%u] when per-tensor mode.",
            inputParaShape.GetDim(BH_B_IDX), antiquantNum_);
            return ge::GRAPH_FAILED;
        }
      }
    } else {
      return CheckKVAntiQuantPerChannel(inputParaShape);
    }
  } else if (antiquantMode == PER_TOKEN_GROUP_MODE) {
    OPS_ERR_IF(((inputParaShape.GetDimNum() != 5)),
      OPS_LOG_E(context_->opName, "The dimension[%lu] of antiquant is illegal, it should be 5 when per_token_group mode.",
                inputParaShape.GetDimNum()),
                return ge::GRAPH_FAILED);
    gert::Shape expectParamShape = gert::Shape({antiquantNum_, batchSize_, numKvHeads_, seqSize_, headDim_/32});
    OPS_ERR_IF(inputParaShape != expectParamShape,
      OPS_LOG_E(context_->opName, "The shape of antiquant parameter[%ld, %ld, %ld, %ld, %ld] is not expect. "
                "Expect [%u, %u, %u, %u, %u] when per_token_group mode.", inputParaShape.GetDim(0),
                inputParaShape.GetDim(1), inputParaShape.GetDim(2), inputParaShape.GetDim(3),
                inputParaShape.GetDim(4), antiquantNum_, batchSize_, numKvHeads_, seqSize_, headDim_/32),
      return ge::GRAPH_FAILED);
  } else if (antiquantMode == PER_TOKEN_MODE) {
    //pertoken kv分离允许1BS/BS
    OPS_ERR_IF(((inputParaShape.GetDimNum() != 3) && !(kvAntiParamSplitFlag_ && inputParaShape.GetDimNum() == 2)),
      OPS_LOG_E(context_->opName, "The dimension[%lu] of antiquant is illegal, it should be 2 or 3 "
                "when split mode of per_token mode, or should be 2 when not split mode of per_token mode.",
                inputParaShape.GetDimNum()),
                return ge::GRAPH_FAILED);
    // [2/1, B, S]
    OPS_ERR_IF(inputParaShape.GetDimNum() == 3 && (inputParaShape.GetDim(0) != antiquantNum_ ||
               inputParaShape.GetDim(1) != batchSize_ || inputParaShape.GetDim(2) < seqSize_),
               OPS_LOG_E(context_->opName, "The shape of antiquant parameter[%ld, %ld, %ld] is not expected. Expect[%u, %u, %u] when per_token mode. "
                 "And antiquant seq size %ld should be equal to or greater than %u.",
                 inputParaShape.GetDim(0), inputParaShape.GetDim(1), inputParaShape.GetDim(2),
                 antiquantNum_, batchSize_, seqSize_, inputParaShape.GetDim(2), seqSize_),
               return ge::GRAPH_FAILED);
    // [B, S]
    OPS_ERR_IF(inputParaShape.GetDimNum() == 2 && (inputParaShape.GetDim(0) != batchSize_ || inputParaShape.GetDim(1) < seqSize_),
               OPS_LOG_E(context_->opName, "The shape of antiquant parameter[%ld, %ld] is not expected. Expect[%u, %u] when per_token mode. "
                 "And antiquant seq size %ld should be equal to or greater than %u.",
                 inputParaShape.GetDim(0), inputParaShape.GetDim(1),
                 batchSize_, seqSize_, inputParaShape.GetDim(1), seqSize_),
               return ge::GRAPH_FAILED);
    antiquantParaSeqSize_ = inputParaShape.GetDimNum() == 3 ? inputParaShape.GetDim(2) : inputParaShape.GetDim(1);
  } else if (antiquantMode == PER_TOKEN_HEAD_MODE || antiquantMode == PER_TENSOR_HEAD_MODE) {
    antiquantPerHeadFlag_ = 1;
    return CheckKVAntiQuantPerHead(inputParaShape);
  } else if (antiquantMode == PER_TOKEN_PA_MODE) {
    antiquantParamsInPageAttentionFlag_ = true;
    OPS_ERR_IF((inputParaShape.GetDimNum() != DIM_BB),
      OPS_LOG_E(context_->opName, "The dimension of antiquant should be 2 instead of the current %lu, when antiquant mode is 4.",
                inputParaShape.GetDimNum()),
                return ge::GRAPH_FAILED);
  } else if (antiquantMode == PER_TOKEN_HEAD_PA_MODE) {
    antiquantParamsInPageAttentionFlag_ = true;
    antiquantPerHeadFlag_ = 1;
    OPS_ERR_IF((inputParaShape.GetDimNum() != DIM_BNB),
      OPS_LOG_E(context_->opName, "The dimension of antiquant should be 3 instead of the current %lu, when antiquant mode is 5.",
                inputParaShape.GetDimNum()),
                return ge::GRAPH_FAILED);
  }
  OPS_ERR_IF((antiquantParamsInPageAttentionFlag_ && !pageAttentionFlag_),
      OPS_LOG_E(context_->opName,
               "KeyAntiquantMode/valueAntiquantMode 4 or 5 use page attention to manage scale/offset, must to enble page attention."),
                return ge::GRAPH_FAILED);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::CheckKVAntiQuantPerHead(const gert::Shape &inputParaShape)
{
  if (antiquantMode_ == PER_TOKEN_HEAD_MODE) { // per-token head
    OPS_ERR_IF((inputParaShape.GetDimNum() != 3), // 3: Dim of BGS is 3
                OPS_LOG_E(context_->opName, "The dimension of antiquant should be 3 instead of the current %lu.",
                          inputParaShape.GetDimNum()),
                          return ge::GRAPH_FAILED);
    OPS_ERR_IF((inputParaShape.GetDim(0) != batchSize_),
                OPS_LOG_E(context_->opName, "The 1st dimension of antiquant should be %u instead of the current %ld.",
                          batchSize_, inputParaShape.GetDim(0)),
                          return ge::GRAPH_FAILED);
    OPS_ERR_IF((inputParaShape.GetDim(1) != numKvHeads_),
                OPS_LOG_E(context_->opName, "The 2nd dimension of antiquant should be %u instead of the current %ld.",
                          numKvHeads_, inputParaShape.GetDim(1)),
                          return ge::GRAPH_FAILED);
    OPS_ERR_IF((inputParaShape.GetDim(2) < seqSize_),
                OPS_LOG_E(context_->opName, "The 3rd dimension of antiquant should be greater than or equal to %u instead of the current %ld.",
                          seqSize_, inputParaShape.GetDim(2)), // 2 : BGS S index is 2
                return ge::GRAPH_FAILED);
    antiquantParaSeqSize_ = inputParaShape.GetDim(2);
    return ge::GRAPH_SUCCESS;
  } else { // per-tensor head
    gert::Shape expectParamShape = gert::Shape({numKvHeads_});
    OPS_ERR_IF((inputParaShape.GetDimNum() != 1), // 1: Dim of N is 1
                OPS_LOG_E(context_->opName, "The dimension of antiquant should be 1 instead of the current %lu.",
                          inputParaShape.GetDimNum()),
                          return ge::GRAPH_FAILED);
    OPS_ERR_IF((inputParaShape != expectParamShape),
                OPS_LOG_E(context_->opName,
                          "The shape of antiquant parameter[%ld] is not expected. Expect[%u] When per_tensor_head mode.",
                          inputParaShape.GetDim(0), numKvHeads_),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
  }
}

ge::graphStatus IFATilingV2::CheckAntiQuantParam(const int64_t antiquantMode, const gert::Tensor* antiquantScaleTensor, const gert::Tensor* antiquantOffsetTensor,
                                               const gert::CompileTimeTensorDesc * antiquantScaleDesc, const gert::CompileTimeTensorDesc * antiquantOffsetDesc) {
  // 3:per-token+pergroup
  OPS_ERR_IF(((antiquantMode != PER_CHANNEL_MODE) && (antiquantMode != PER_TOKEN_MODE) &&
             (socVersion_ == IfaSocVersion::SOC_ASCEND_910D && antiquantMode != PER_TENSOR_HEAD_MODE &&
              antiquantMode != PER_TOKEN_HEAD_MODE && antiquantMode != PER_TOKEN_PA_MODE &&
              antiquantMode != PER_TOKEN_HEAD_PA_MODE && antiquantMode != PER_TOKEN_GROUP_MODE)),
             OPS_LOG_E(context_->opName, "AntiquantMode value:%ld is invalid, it should be 0, 1, 2, 3 4, 5 or 6.", antiquantMode),
             return ge::GRAPH_FAILED);

  OPS_ERR_IF(antiquantScaleTensor == nullptr,
            OPS_LOG_E(context_->opName, "Antiquant is enabled, but the input antiquantScale is null."),
            return ge::GRAPH_FAILED);
  OPS_ERR_IF((antiquantOffsetTensor != nullptr &&
              antiquantScaleTensor->GetStorageShape().GetDimNum() != antiquantOffsetTensor->GetStorageShape().GetDimNum()),
              OPS_LOG_E(context_->opName, "Antiquant is enabled, "
                                          "but antiquant params have different layouts[scale: %ld, offset: %ld].",
              antiquantScaleTensor->GetStorageShape().GetDimNum(), antiquantOffsetTensor->GetStorageShape().GetDimNum()),
              return ge::GRAPH_FAILED);

  OPS_ERR_IF((antiquantOffsetTensor != nullptr &&
             (inputKvType_ == ge::DT_HIFLOAT8 || inputKvType_ == ge::DT_FLOAT8_E5M2 || inputKvType_ == ge::DT_FLOAT8_E4M3FN ||
              inputKvType_ == ge::DT_FLOAT4_E2M1 || inputKvType_ == ge::DT_FLOAT4_E1M2)),
              OPS_LOG_E(context_->opName, "When input key/value dataType is fp8/hifp8/fp4, antiquantOffset is not supported."),
              return ge::GRAPH_FAILED);
  OPS_ERR_IF(((antiquantMode == PER_TOKEN_PA_MODE || antiquantMode == PER_TOKEN_HEAD_PA_MODE) && inputKvType_ != ge::DT_INT8),
            OPS_LOG_E(context_->opName, "When antiquantMode of key/value is 4 or 5, input key/value type should be int8, "
                      "but now is %s.", DataTypeToSerialString(inputKvType_).c_str()),
            return ge::GRAPH_FAILED);
  OPS_ERR_IF((antiquantOffsetTensor != nullptr && (!ShapeEqual(antiquantScaleTensor->GetStorageShape(), antiquantOffsetTensor->GetStorageShape()))),
            OPS_LOG_E(context_->opName, "antiquantScaleTensor and antiquantOffsetTensor should have the same shape"),
            return ge::GRAPH_FAILED);
  auto tmpAntiquantScale = antiquantScaleTensor->GetStorageShape();
  OPS_ERR_IF(CheckKVAntiQuantParaShapeLegal(antiquantMode, tmpAntiquantScale) == ge::GRAPH_FAILED,
            OPS_LOG_E(context_->opName, "Illegal shape of antiquant scale."),
            return ge::GRAPH_FAILED);

  if (antiquantOffsetTensor != nullptr) {
    auto tmpAntiquantOffset = antiquantOffsetTensor->GetStorageShape();
    if (CheckKVAntiQuantParaShapeLegal(antiquantMode, tmpAntiquantOffset) == ge::GRAPH_FAILED) {
      return ge::GRAPH_FAILED;
    }
  }

  ge::DataType antiquantScaleType = antiquantScaleDesc->GetDataType();

  OPS_ERR_IF(((antiquantMode == 0U || antiquantMode == 2U) && antiquantScaleType != inputQType_),  // per-tensor per-channel and per-tensor-head
             OPS_LOG_E(context_->opName,
                       "Datatype(%s) of antiquant scale is illegal, it should be same with input qtype(%s) when per-tensor mode or "
                       "per-channel mode or per-tensor-head mode.", DataTypeToSerialString(antiquantScaleType).c_str(),
                       DataTypeToSerialString(inputQType_).c_str()),
             return ge::GRAPH_FAILED);

  OPS_ERR_IF((antiquantMode == PER_TOKEN_MODE|| antiquantMode == PER_TOKEN_HEAD_MODE ||
              antiquantMode == PER_TOKEN_PA_MODE|| antiquantMode == PER_TOKEN_HEAD_PA_MODE) && (antiquantScaleType != ge::DT_FLOAT),
          OPS_LOG_E(context_->opName,
                    "Per-token/per-token-head/per-token-pa/per-token-head-pa mode is enabled, datatype of antiquant scale(%s) should be float32.",
                    DataTypeToSerialString(antiquantScaleType).c_str()),
          return ge::GRAPH_FAILED);

  OPS_ERR_IF((antiquantMode == 6U && antiquantScaleType != ge::DT_FLOAT8_E8M0),
             OPS_LOG_E(context_->opName,
                       "Per-token-group mode is enabled, datatype of antiquant scale(%s) should be float8_e8m0.",
                       DataTypeToSerialString(antiquantScaleType).c_str()),
             return ge::GRAPH_FAILED);

  if (antiquantOffsetTensor != nullptr && antiquantOffsetDesc != nullptr) {
    ge::DataType antiquantOffsetType = antiquantOffsetDesc->GetDataType();
    if (antiquantScaleType != antiquantOffsetType) {
      OPS_LOG_E(context_->opName, "Datatype of antiquant scale and antiquant offset should be the same.");
      return ge::GRAPH_FAILED;
    }
  }

  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::KeyAndValueAntiQuantParamConsistencyCheck(const gert::Tensor* keyAntiquantTensor,
                                                                       const gert::Tensor* valueAntiquantTensor,
                                                                       const gert::CompileTimeTensorDesc * keyAntiquantDesc,
                                                                       const gert::CompileTimeTensorDesc * valueAntiquantDesc,
                                                                       int64_t keyAntiquantMode, int64_t valueAntiquantMode, const std::string sName) {
  OPS_ERR_IF((keyAntiquantDesc == nullptr),
             OPS_LOG_E(context_->opName, "key %s exist, but it's dataType doesn't exist.", sName.c_str()),
             return ge::GRAPH_FAILED);
  OPS_ERR_IF((valueAntiquantDesc == nullptr),
            OPS_LOG_E(context_->opName, "value %s exist, but it's dataType doesn't exist.", sName.c_str()),
            return ge::GRAPH_FAILED);
  OPS_ERR_IF(((!kPerChnVPerTokFlag_) && (keyAntiquantDesc->GetDataType() != valueAntiquantDesc->GetDataType())),
            OPS_LOG_E(context_->opName, "key%s and value%s should have the same datatype "
                    "when keyAntiquantMode(%ld) isn't 0 and valueAntiquantMode(%ld) isn't 1.", sName.c_str(), sName.c_str(),
                    keyAntiquantMode, valueAntiquantMode),
            return ge::GRAPH_FAILED);
  if ((!kPerChnVPerTokFlag_) && (!ShapeEqual(keyAntiquantTensor->GetStorageShape(), valueAntiquantTensor->GetStorageShape()))) {
    OPS_LOG_E(context_->opName, "Key%s and value%s should have the same shape when keyAntiquantMode(%ld) "
              "isn't 0 and valueAntiquantMode(%ld) isn't 1.",sName.c_str(), sName.c_str(), keyAntiquantMode, valueAntiquantMode);
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::ProcessAntiQuant() {
  auto antiquantScaleTensor = context_->antiquantScale.tensor;
  auto antiquantScaleDesc = context_->antiquantScale.desc;
  auto antiquantOffsetTensor = context_->antiquantOffset.tensor;
  auto antiquantOffsetDesc = context_->antiquantOffset.desc;
  auto keyAntiquantScaleTensor = context_->keyAntiquantScale.tensor;
  auto keyAntiquantScaleDesc = context_->keyAntiquantScale.desc;
  auto keyAntiquantOffsetTensor = context_->keyAntiquantOffset.tensor;
  auto keyAntiquantOffsetDesc = context_->keyAntiquantOffset.desc;
  auto valueAntiquantScaleTensor = context_->valueAntiquantScale.tensor;
  auto valueAntiquantScaleDesc = context_->valueAntiquantScale.desc;
  auto valueAntiquantOffsetTensor = context_->valueAntiquantOffset.tensor;
  auto valueAntiquantOffsetDesc = context_->valueAntiquantOffset.desc;
  if (!antiQuantFlag_ && (antiquantScaleTensor != nullptr || antiquantOffsetTensor != nullptr
    || keyAntiquantScaleTensor != nullptr || keyAntiquantOffsetTensor != nullptr
    || valueAntiquantScaleTensor != nullptr || valueAntiquantOffsetTensor != nullptr)) {
    OPS_LOG_E(context_->opName, "KeyAntiquant/valueAntiquant is unenabled, but antiquantScale/antiquantOffset exists.");
    return ge::GRAPH_FAILED;
  }
 
  if (!antiQuantFlag_) {
    return ge::GRAPH_SUCCESS;
  }
  kvAntiParamSplitFlag_ = false;

  OPS_ERR_IF((keyAntiquantScaleTensor != nullptr && valueAntiquantScaleTensor == nullptr),
    OPS_LOG_E(context_->opName, "ValueAntiquantScaleTensor is null, but keyAntiquantScaleTensor exists."),
      return ge::GRAPH_FAILED);
  OPS_ERR_IF((valueAntiquantScaleTensor != nullptr && keyAntiquantScaleTensor == nullptr),
    OPS_LOG_E(context_->opName, "KeyAntiquantScaleTensor is null, but valueAntiquantScaleTensor exists."),
      return ge::GRAPH_FAILED);
  OPS_ERR_IF((keyAntiquantOffsetTensor != nullptr && valueAntiquantOffsetTensor == nullptr),
    OPS_LOG_E(context_->opName, "ValueAntiquantOffsetTensor is null, but keyAntiquantOffsetTensor exists."),
      return ge::GRAPH_FAILED);
  OPS_ERR_IF((valueAntiquantOffsetTensor != nullptr && keyAntiquantOffsetTensor == nullptr),
    OPS_LOG_E(context_->opName, "KeyAntiquantOffsetTensor is null, but valueAntiquantOffsetTensor exists."),
      return ge::GRAPH_FAILED);
  OPS_ERR_IF((keyAntiquantScaleTensor == nullptr && keyAntiquantOffsetTensor != nullptr),
    OPS_LOG_E(context_->opName, "KeyAntiquantScaleTensor is null, but keyAntiquantOffsetTensor exists."),
      return ge::GRAPH_FAILED);
  int64_t keyAntiquantMode = (context_->keyAntiquantMode != nullptr) ? *context_->keyAntiquantMode : 0;
  int64_t valueAntiquantMode = (context_->valueAntiquantMode != nullptr) ? *context_->valueAntiquantMode : 0;
  kPerChnVPerTokFlag_  = (inputKvType_ == ge::DT_INT4 || inputKvType_ == ge::DT_INT8) &&
                         (keyAntiquantMode == PER_CHANNEL_MODE && valueAntiquantMode == PER_TOKEN_MODE);
  if (keyAntiquantOffsetTensor != nullptr && valueAntiquantOffsetTensor != nullptr) {
    if (KeyAndValueAntiQuantParamConsistencyCheck(keyAntiquantOffsetTensor, valueAntiquantOffsetTensor, keyAntiquantOffsetDesc,
                                              valueAntiquantOffsetDesc, keyAntiquantMode, valueAntiquantMode, "AntiquantOffset")) {
      return ge::GRAPH_FAILED;                                          
    }
  }
  if (keyAntiquantScaleTensor != nullptr && valueAntiquantScaleTensor != nullptr) {
    if (KeyAndValueAntiQuantParamConsistencyCheck(keyAntiquantScaleTensor, valueAntiquantScaleTensor, keyAntiquantScaleDesc,
                                              valueAntiquantScaleDesc, keyAntiquantMode, valueAntiquantMode, "AntiquantScale")) {
      return ge::GRAPH_FAILED;
    }
    kvAntiParamSplitFlag_ = true;
  }
  if (kvAntiParamSplitFlag_) {
    if ((!kPerChnVPerTokFlag_) && (keyAntiquantMode != valueAntiquantMode)) {
      OPS_LOG_E(context_->opName, "KeyAntiquantMode and valueAntiquantMode should be the same "
               "when keyAntiquantMode(%ld) isn't 0 and ValueAntiquantMode(%ld) isn't 1.", keyAntiquantMode, valueAntiquantMode);
      return ge::GRAPH_FAILED;
    }
    antiquantMode_ = keyAntiquantMode;
    if (CheckAntiQuantParam(keyAntiquantMode, keyAntiquantScaleTensor, keyAntiquantOffsetTensor,
                            keyAntiquantScaleDesc, keyAntiquantOffsetDesc) == ge::GRAPH_FAILED) {
      return ge::GRAPH_FAILED;
    }
    if (kPerChnVPerTokFlag_) {
      if (CheckAntiQuantParam(valueAntiquantMode, valueAntiquantScaleTensor, valueAntiquantOffsetTensor,
                              valueAntiquantScaleDesc, valueAntiquantOffsetDesc) == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
      }
    }
  } else {
    OPS_ERR_IF((antiquantScaleTensor !=nullptr && antiquantScaleDesc == nullptr),
             OPS_LOG_E(context_->opName, "antiquantScaleTensor exist, but it's datatype doesn't exist."),
             return ge::GRAPH_FAILED);
    OPS_ERR_IF((antiquantOffsetTensor !=nullptr && antiquantOffsetDesc == nullptr),
             OPS_LOG_E(context_->opName, "antiquantOffsetTensor exist, but it's datatype doesn't exist."),
             return ge::GRAPH_FAILED);
    OPS_LOG_D(context_->opName, "KeyAntiquant/valueAntiquant is not split mode.");
    OPS_ERR_IF((inputKvType_ == ge::DT_HIFLOAT8 || inputKvType_ == ge::DT_FLOAT8_E5M2 || inputKvType_ == ge::DT_FLOAT8_E4M3FN ||
                inputKvType_ == ge::DT_FLOAT4_E2M1 || inputKvType_ == ge::DT_FLOAT4_E1M2),
                OPS_LOG_E(context_->opName, "When input key/value dataType is fp8/hifp8/fp4, keyAntiquant/valueAntiquant must be split mode."),
                return ge::GRAPH_FAILED);
    if (context_->antiquantMode != nullptr) {
      antiquantMode_ = *context_->antiquantMode;
    }
    
    if (CheckAntiQuantParam(antiquantMode_, antiquantScaleTensor, antiquantOffsetTensor, antiquantScaleDesc, antiquantOffsetDesc) == ge::GRAPH_FAILED) {
      return ge::GRAPH_FAILED;
    }
  }
  OPS_LOG_D(context_->opName, "Antiquant info, iterNum:%u, antiquantMode:%ld.", msdIterNum_, antiquantMode_);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::ProcessBlockTable() {
  if (!pageAttentionFlag_) {
    return ge::GRAPH_SUCCESS;
  }

  auto blockTable = context_->blockTable.tensor;
  OPS_ERR_IF(blockTable->GetStorageShape().GetDimNum() != 2U,
             OPS_LOG_E(context_->opName, "When Page Attention is enabled, input blockTable dimension[%lu] should be 2",
             blockTable->GetStorageShape().GetDimNum()), 
             return ge::GRAPH_FAILED);
  OPS_ERR_IF(blockTable->GetStorageShape().GetDim(0) != batchSize_,
             OPS_LOG_E(context_->opName, "The first dimension of blockTable is %ld, and it should be equal to batch.",
             blockTable->GetStorageShape().GetDim(0)), return ge::GRAPH_FAILED);
  OPS_ERR_IF(blockTable->GetStorageShape().GetDim(1) * blockSize_ < maxActualseq_,
             OPS_LOG_E(context_->opName, "The second dimension of blockTable is %ld, and it should be greater than or equal to maxBlockNumPerSeq.",
             blockTable->GetStorageShape().GetDim(1)), return ge::GRAPH_FAILED);
  // gm到l1，copynd2nz的srcDValue最大支持65535
  if ((pageAttentionKvLayoutType_ == kvCacheLayout::KV_CACHE_BSH) &&
    (numKvHeads_ * headDim_ > COPYND2NZ_SRC_STRIDE_LIMITATION)) { // 0: BSH
    OPS_LOG_E(context_->opName, "When input kvcache layout is BSH, the N * D of kvcache is %d, "
      "exceeds the maximum limit (%d) of the datacopy instruction.",
      numKvHeads_ * headDim_, COPYND2NZ_SRC_STRIDE_LIMITATION);
    return ge::GRAPH_FAILED;
  }

  if (CheckPABlockSize() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  uint32_t blockNum = context_->key.shape->GetStorageShape().GetDim(0);
  uint32_t needBlockNum = (static_cast<uint32_t>(totalBatchActlen) + blockSize_ - 1U) / blockSize_;
  OPS_ERR_IF(blockNum < needBlockNum,
              OPS_LOG_E(context_->opName, "blockNum[%u] cannot be less than the sum of blocks in each batch calculated based on actualSeqLenKv and blockSize[%u]", 
              blockNum, needBlockNum), return ge::GRAPH_FAILED);

  totalBlockNum_ = context_->kCache[0]->GetStorageShape().GetDim(0);
  if (antiquantParamsInPageAttentionFlag_) {
    auto keyAntiquantScaleTensor = context_->keyAntiquantScale.tensor;
    auto keyAntiquantScaleShape = keyAntiquantScaleTensor->GetStorageShape();
    if (CheckKVAntiQuantParamsShapeInPageAttention(keyAntiquantScaleShape) != ge::GRAPH_SUCCESS) {
      return ge::GRAPH_FAILED;
    }
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::ProcessQPaddingSize() {
  if (sOfQuery_ == 1) {
    return ge::GRAPH_SUCCESS;
  }
  auto qPaddingSize = context_->queryPaddingSize.tensor;
  if (qPaddingSize == nullptr) {
    OPS_LOG_D(context_->opName, "QLeftPadding illegal condition: QPaddingSize.tensor is nullptr: %d.",
      context_->queryPaddingSize.tensor == nullptr);
    return ge::GRAPH_SUCCESS;
  }

  if (qPaddingSize->GetStorageShape().GetShapeSize() == 0) {
    OPS_LOG_D(context_->opName, "QueryLeftPadding illegal condition: QueryPaddingSize.tensor shape is empty: %d.",
      qPaddingSize->GetStorageShape().GetShapeSize() == 0);
    return ge::GRAPH_SUCCESS;
  }

  ge::graphStatus ret = CheckSupportQLeftPadding();

  return ret;
}

ge::graphStatus IFATilingV2::CheckSupportQLeftPadding() {
  if (!batchContinuousFlag_ || !actualSeqLenQFlag_ || pageAttentionFlag_) {
    OPS_LOG_D(context_->opName,
      "QueryLeftPadding illegal condition:  \
      paged attention scene: %d, not isBatchContinues: %d, actualSeqLen not exist: %d.",
      pageAttentionFlag_, !batchContinuousFlag_, !actualSeqLenQFlag_);
    return ge::GRAPH_SUCCESS;
  }
  qPaddingSizeFlag_ = true;
  needInit_ = true;
  OPS_LOG_D(context_->opName, "QLeftPadding starts to be used.");
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::ProcessKVPaddingSize() {
  auto kvPaddingSize = context_->kvPaddingSize.tensor;
  if (kvPaddingSize == nullptr) {
    OPS_LOG_D(context_->opName, "KVLeftPadding illegal condition: kvPaddingSize.tensor is nullptr: %d.",
              context_->kvPaddingSize.tensor == nullptr);
    return ge::GRAPH_SUCCESS;
  }

  if (kvPaddingSize->GetStorageShape().GetShapeSize() == 0) {
    OPS_LOG_D(context_->opName, "KVLeftPadding illegal condition: kvPaddingSize.tensor shape is empty: %d.",
              kvPaddingSize->GetStorageShape().GetShapeSize() == 0);
    return ge::GRAPH_SUCCESS;
  }

  ge::graphStatus ret = CheckSupportKVLeftPadding();

  return ret;
}

ge::graphStatus IFATilingV2::CheckSupportKVLeftPadding() {
  if (!batchContinuousFlag_ || !actualSeqLenFlag_ || pageAttentionFlag_) {
    OPS_LOG_D(context_->opName,
      "KVLeftPadding illegal condition:  \
      paged attention scene: %d, not isBatchContinues: %d, actualSeqLen not exist: %d.",
      pageAttentionFlag_, !batchContinuousFlag_, !actualSeqLenFlag_);
    return ge::GRAPH_SUCCESS;
  }
  kvPaddingSizeFlag_ = true;
  if (isPFAFlag_) {
    needInit_ = true;
  }
  OPS_LOG_D(context_->opName, "KVLeftPadding starts to be used.");
  return ge::GRAPH_SUCCESS;
}

bool IFATilingV2::IsFlashDecode() const {
  // headDim_ > 1 规避D=1时走flash decode精度问题
  if ((pageAttentionFlag_ || (headDim_ == 1)) && socVersion_ == IfaSocVersion::SOC_ASCEND_910B) {
    return false;
  }
  float flashDecodeBNRatio = 0.4F; // 0.4, 经验值
  if (perfMode_ == IfaPerfMode::BMM_ALL_BY_VEC) {
    flashDecodeBNRatio = 0.5; // 0.5, 全V模板可以按0.5切分
  }

  if ((batchSize_ * numKvHeads_ < flashDecodeBNRatio * coreNum_) && (nNumOfQInOneGroup_ == 1)) {
    OPS_LOG_D(context_->opName, "Flash decode dplit key/value.");
    return true;
  }

  if ((batchSize_ * numKvHeads_ < flashDecodeBNRatio * coreNum_) &&
    (maxActualseq_ >= 2048)) { // 2048, 在flash decode + gqa时的经验值
    OPS_LOG_D(context_->opName, "Flash decode And GQA split key/value.");
    return true;
  }
  return false;
}

ge::graphStatus IFATilingV2::Split() {
  if (!isPFAFlag_) {
    if (IsFlashDecode()) {
      splitKVFlag_ = true;
      return SplitBNS();
    }
  }
  
  CalcInnerSize(seqSize_);
  if (isPFAFlag_) {
    return PromptFlashAttentionSplitBNSeq();
  }
  return SplitBN();
}

ge::graphStatus IFATilingV2::SplitBN() {
  uint32_t bn = batchSize_ * numKvHeads_;

  for (uint32_t i = 0; i < MAX_CORE_NUM_REGBASE; i++) {
    startIdxEachCore_[i] = bn;
  }

  if (actualLenDims_ == 1 || bn <= coreNum_ || (actualLenDims_ == 0 && kvListSeqLens_.size() == 1)) {
    return SplitBN_V0();
  }

  std::vector<int64_t> validArray;
  if (actualLenDims_ > 0) {
    const int64_t* actualLenData = context_->actualSeqLengths.tensor->GetData<int64_t>();
    validArray = InitSparseValidArray(actualLenData);
  } else {
    validArray = InitSparseValidArray(&kvListSeqLens_[0]);
  }

  SetSparseStartIdx(validArray, bn, coreNum_, startIdxEachCore_, CeilDivision(bn, coreNum_));

  usedCoreNum_ = coreNum_;
  return ge::GRAPH_SUCCESS;
}

std::vector<int64_t> IFATilingV2::InitSparseValidArray(const int64_t* actualLens) {
  std::vector<int64_t> res((batchSize_ * numKvHeads_));
  for (uint32_t b = 0; b < batchSize_; b++) {
    for (uint32_t n = 0; n < numKvHeads_; n++) {
      int64_t estimatedLoad = seqSize_;
      if (actualLens != nullptr) {
        estimatedLoad = actualLens[b];
        if (antiQuantFlag_ && estimatedLoad < MSD_VEC_LOAD) {
          estimatedLoad = MSD_VEC_LOAD;
        } else if (actualLens[b] == 0) {
          // 空tensor输出也计入负载，否则当最后一个batch为空tensor时，分核算法会将该batch优化掉
          estimatedLoad = 1;
        }
      }
      res[b * numKvHeads_ + n] = estimatedLoad;
    }
  }
  return res;
}
// code copy from flash_attention_score_tiling
bool IFATilingV2::BalanceLoad(const std::vector<int64_t>& sparseValidArray, int64_t totalSize, int64_t validAivNum,
                            std::vector<int64_t>& localValue, std::vector<int64_t>& sparseStartIdx) {
  // to avoid buffer overflow, or maybe sometimes we want to only verify single
  // core
  int64_t maxVal = *std::max_element(localValue.begin(), localValue.end());
  int64_t tmpMaxVal = maxVal;

  // 从前往后遍历
  for (int64_t idx = 1; idx < validAivNum; ++idx) {
    int64_t start = sparseStartIdx[idx];
    if (start < totalSize && start > 0 && ((localValue[idx - 1] + sparseValidArray[start]) < maxVal)) {
      localValue[idx - 1] += sparseValidArray[start];
      localValue[idx] -= sparseValidArray[start];
      sparseStartIdx[idx] += 1;
    } else if (start == totalSize) {
      break;
    }
  }
  tmpMaxVal = *std::max_element(localValue.begin(), localValue.end());

  // 从后往前遍历
  for (int64_t idx = validAivNum - 1; idx > 0; --idx) {
    int64_t start = sparseStartIdx[idx];
    if (start == totalSize) {
      if (sparseStartIdx[idx - 1] == totalSize) {
        continue;
      }
      localValue[idx - 1] -= sparseValidArray[start - 1];
      localValue[idx] = sparseValidArray[start - 1];
      sparseStartIdx[idx] -= 1;
    } else if (start > 0) {
      if ((localValue[idx] + sparseValidArray[start - 1]) >= tmpMaxVal) {
        continue;
      }
      localValue[idx - 1] -= sparseValidArray[start - 1];
      localValue[idx] += sparseValidArray[start - 1];
      sparseStartIdx[idx] -= 1;
    } else {
      break;
    }
  }
  tmpMaxVal = *std::max_element(localValue.begin(), localValue.end());

  return (tmpMaxVal >= maxVal) ? false : true;
}

void IFATilingV2::InitLoadValue(const std::vector<int64_t>& sparseValidArray, int64_t totalSize, int64_t validAivNum,
                              const std::vector<int64_t>& sparseStartIdx, std::vector<int64_t>& localValue) {
  for (int64_t idx = 0; idx < validAivNum; ++idx) {
    int64_t start = sparseStartIdx[idx];
    int64_t end = ((idx + 1) < validAivNum) ? sparseStartIdx[idx + 1] : totalSize;
    if (start < totalSize) {
      localValue[idx] = std::accumulate(sparseValidArray.begin() + start, sparseValidArray.begin() + end, 0);
    } else {
      break;
    }
  }
}

void IFATilingV2::SetSparseStartIdx(const std::vector<int64_t>& sparseValidArray, int64_t totalSize, int64_t validAivNum,
                                  uint32_t* sparseStartIdx, int64_t splitFactorSize) {
  // initLoad: 使用均分策略, 保证后续不会比均分差
  std::vector<int64_t> localSparseStartIdx(MAX_CORE_NUM_REGBASE, totalSize);
  for (int64_t idx = 0; idx < MAX_CORE_NUM_REGBASE; ++idx) {
    localSparseStartIdx[idx] = std::min((idx * splitFactorSize), totalSize);
  }
  std::vector<int64_t> localValue(validAivNum, 0);
  InitLoadValue(sparseValidArray, totalSize, validAivNum, localSparseStartIdx, localValue);

  // 负载均衡粗调
  std::vector<int64_t> tmpLocalValue(validAivNum, 0);
  std::vector<int64_t> tmpsparseStartIdx(MAX_CORE_NUM_REGBASE, totalSize);
  int64_t sparseArraySum = std::accumulate(sparseValidArray.begin(), sparseValidArray.end(), 0);
  int64_t avgVal = CeilDivision(sparseArraySum, validAivNum);

  tmpsparseStartIdx[0] = 0;
  for (int64_t idx = 1; idx < MAX_CORE_NUM_REGBASE; ++idx) {
    int64_t start = tmpsparseStartIdx[idx - 1];
    int64_t singleLoadValue = 0;
    tmpsparseStartIdx[idx] = start;
    while (singleLoadValue < avgVal && tmpsparseStartIdx[idx] < totalSize) {
      singleLoadValue += sparseValidArray[tmpsparseStartIdx[idx]];
      tmpsparseStartIdx[idx] += 1;
    }

    if ((start + 1) < tmpsparseStartIdx[idx]) {
      int64_t redoSingleLoadValue = singleLoadValue - sparseValidArray[tmpsparseStartIdx[idx] - 1];
      if ((singleLoadValue - avgVal) > (avgVal - redoSingleLoadValue)) {
        tmpsparseStartIdx[idx] = tmpsparseStartIdx[idx] - 1;
        singleLoadValue = redoSingleLoadValue;
      }
      sparseArraySum -= singleLoadValue;
      avgVal = CeilDivision(sparseArraySum, (validAivNum - idx));
    }
  }

  InitLoadValue(sparseValidArray, totalSize, validAivNum, tmpsparseStartIdx, tmpLocalValue);

  // 负载均衡精调
  while (BalanceLoad(sparseValidArray, totalSize, validAivNum, tmpLocalValue, tmpsparseStartIdx)) {
    // 根据负载均衡是否能得到更好预测结果决定是否结束循环
  }

  // exchange initLoad and 负载均衡
  if ((*std::max_element(localValue.begin(), localValue.end())) >
      (*std::max_element(tmpLocalValue.begin(), tmpLocalValue.end()))) {
    localSparseStartIdx.swap(tmpsparseStartIdx);
    localValue.swap(tmpLocalValue);
  }
  for (int64_t idx = 0; idx < MAX_CORE_NUM_REGBASE; ++idx) {
    sparseStartIdx[idx] = localSparseStartIdx[idx];
  }
}

void IFATilingV2::PromptFlashAttentionInitOutputSplit() {
  int64_t totalSize = context_->attenOut.shape->GetStorageShape().GetShapeSize();
  uint32_t singleCoreSize = (totalSize + coreNum_ - 1) / (coreNum_);
  if (outputType_ == ge::DT_INT8) {
      // 2：In the int8 scenario, when initializing, fill in 0 according to the half type,
      // requiring that the number of points allocated to each kernel must be even.
      singleCoreSize = ((singleCoreSize + 1) / 2) * 2; // 2 : fill in 0
  }
  tilingData_->outputParams.set_singleCoreSize(singleCoreSize);
  tilingData_->outputParams.set_totalOutputSize(totalSize);
  if (softmaxLseFlag_) {
    int64_t totalLseSize = context_->lseOut.shape->GetStorageShape().GetShapeSize();
    uint32_t singleCoreLseSize = (totalLseSize + coreNum_ - 1) / (coreNum_);
    tilingData_->outputParams.set_singleCoreLseSize(singleCoreLseSize);
    tilingData_->outputParams.set_totalLseOutputSize(totalLseSize);
  }
}

void IFATilingV2::GetActualSeqLength(int64_t &actualSeqLengths, int64_t &actualSeqLengthsKV, uint32_t bIdx) {
  if (actualSeqLenFlag_  && actualLenDims_ > 0 && context_->actualSeqLengths.tensor->GetData<int64_t>() != nullptr) { // kvLengths
    actualSeqLengthsKV = actualLenDims_ == 1 ? context_->actualSeqLengths.tensor->GetData<int64_t>()[0] :
      context_->actualSeqLengths.tensor->GetData<int64_t>()[bIdx];
  } else {
    actualSeqLengthsKV = kvListSeqLens_.size() == 1 ? kvListSeqLens_[0] : kvListSeqLens_[bIdx];
  }
  if (actualSeqLengthsKV < seqSize_) {
    needInit_ = true;
  }
  if (actualSeqLenQFlag_) { // qLengths
    actualSeqLengths = actualLenQDims_ == 1 ? context_->actualSeqLengthsQ.tensor->GetData<int64_t>()[0] :
      context_->actualSeqLengthsQ.tensor->GetData<int64_t>()[bIdx];
  } else {
    actualSeqLengths = sOfQuery_;
  }
}

void IFATilingV2::GetPreNextTokensLeftUp(int64_t actualSeqLength, int64_t actualSeqLengthKV,
  int64_t& preTokensLeftUp, int64_t& nextTokensLeftUp) {
  preTokensLeftUp = preToken_;
  nextTokensLeftUp = nextToken_;
  if (sparseMode_ == SPARSE_MODE_RIGHT_DOWN) {
    nextTokensLeftUp = actualSeqLengthKV - actualSeqLength;
  } else if (sparseMode_ == SPARSE_MODE_BAND) {
    preTokensLeftUp = preToken_ - actualSeqLengthKV + actualSeqLength;
    nextTokensLeftUp = nextToken_ + actualSeqLengthKV - actualSeqLength;
  }
}

void IFATilingV2::FixParamWithRowInvalid(int64_t& actualSeqLength, int64_t actualSeqLengthKV,
  int64_t& preTokensLeftUp, int64_t& nextTokensLeftUp) {
  // 若出现行无效，需要重新计算nexttokens，pretokens，actualseqlen，以便正确计算分核核数
  int64_t nextTokensError = (nextTokensLeftUp < 0) ? -nextTokensLeftUp : 0;
  int64_t preTokensError = (actualSeqLength > actualSeqLengthKV + preTokensLeftUp) ?
    (actualSeqLength - actualSeqLengthKV - preTokensLeftUp) : 0;

  // 若出现上方行无效，需要重新计算nexttokens，pretokens，actualseqlen
  nextTokensLeftUp += nextTokensError;
  preTokensLeftUp -= nextTokensError;
  actualSeqLength -= nextTokensError;

  // 若出现下方行无效，需要重新计算actualseqlen
  actualSeqLength -= preTokensError;
  if (nextTokensError != 0 || preTokensError != 0) {
    needInit_ = true;
  }
}

int64_t IFATilingV2::GetCutBlockNums(int64_t blockSeqLengthKV, int64_t blockSeqLength,
  int64_t sInner, int64_t sOuter, int64_t token) {
  int64_t blockNums = 0;
  int64_t blockToken = token > 0 ? ((token + sInner - 1) / sInner * sInner) : (token / sInner * sInner);
  int64_t outDivIn = sOuter > sInner ? sOuter / sInner : 1;
  int64_t InDivOut = sInner > sOuter ? sInner / sOuter : 1;
  int64_t tolerance = 0;
  int64_t smallSize = 0;
  if (outDivIn >= 1) {
    tolerance = outDivIn;
    smallSize = sInner;
  } else {
    tolerance = InDivOut;
    smallSize = sOuter;
  }
  int64_t innerCutBlockNums = (blockSeqLengthKV - blockToken) / smallSize - tolerance;
  int64_t innerCutBlockLeftNums = -blockToken / smallSize - tolerance;
  int64_t innerCutBlockDownNums = (blockSeqLengthKV - blockSeqLength- blockToken) / smallSize - tolerance;
  blockNums += (innerCutBlockNums > 0) ? (innerCutBlockNums % tolerance + innerCutBlockNums) *
    (innerCutBlockNums / tolerance + 1) / 2 : 0; // 2: The denominator of the arithmetic sequence summation formula
  blockNums -= (innerCutBlockLeftNums > 0) ? (innerCutBlockLeftNums % tolerance + innerCutBlockLeftNums) *
    (innerCutBlockLeftNums / tolerance + 1) / 2 : 0; // 2: The denominator of the arithmetic sequence summation formula
  blockNums -= (innerCutBlockDownNums > 0) ? (innerCutBlockDownNums % tolerance + innerCutBlockDownNums) *
    (innerCutBlockDownNums / tolerance + 1) / 2 : 0; // 2: The denominator of the arithmetic sequence summation formula
  return blockNums;
}

int64_t IFATilingV2::GetCalcBlockNumsOneHead(int64_t outerBlockNums, int64_t innerBlockNums,
  int64_t actualSeqLength, int64_t actualSeqLengthKV, int64_t preTokensLeftUp,
  int64_t nextTokensLeftUp) {
    if (!attenMaskFlag_) {
      return innerBlockNums * outerBlockNums;
    } else {
      int64_t blockSeqLength = outerBlockNums * static_cast<int64_t>(sOuterSize_);
      int64_t blockSeqLengthKV = innerBlockNums * static_cast<int64_t>(sInnerSize_);
      int64_t toCalcBlockNums = innerBlockNums * outerBlockNums;
      // Must meet this condition : pretoken + nexttoken > 0
      toCalcBlockNums -= GetCutBlockNums(blockSeqLengthKV, blockSeqLength, static_cast<int64_t>(sInnerSize_),
        static_cast<int64_t>(sOuterSize_), nextTokensLeftUp);
      toCalcBlockNums -= GetCutBlockNums(blockSeqLengthKV, blockSeqLength, static_cast<int64_t>(sInnerSize_),
        static_cast<int64_t>(sOuterSize_), blockSeqLengthKV - blockSeqLength + preTokensLeftUp);
      return toCalcBlockNums;
    }
}

int64_t IFATilingV2::GetActualInnerBlockNums(int64_t sInnerIndexStart, int64_t sInnerIndexEnd,
  int64_t innerBlockNums) {
  int64_t sInnerBlockNums = 0;

  if (sInnerIndexEnd < 0) {
    sInnerBlockNums = 0;
  } else if (sInnerIndexEnd < innerBlockNums) {
    sInnerBlockNums = (sInnerIndexStart < 0) ? (sInnerIndexEnd + 1) : (sInnerIndexEnd - sInnerIndexStart + 1);
  } else {
    sInnerBlockNums = (sInnerIndexStart < 0) ? innerBlockNums :
      (sInnerIndexStart < innerBlockNums ? innerBlockNums - sInnerIndexStart : 0);
  }

  return sInnerBlockNums;
}

void IFATilingV2::ComputeSplitBNSeq(std::vector<int64_t> sOuterLoopTimes, std::vector<int64_t> sInnerLoopTimes,
  double coreWightTarget) {
  int64_t curWight = 0;
  uint32_t curCore = 0;
  for (uint32_t bIdx = 0; bIdx < batchSize_; bIdx++) {
    int64_t actualSeqLengths = 0;
    int64_t actualSeqLengthsKV = 0;
    GetActualSeqLength(actualSeqLengths, actualSeqLengthsKV, bIdx);

    int64_t preTokensLeftUp = 0;
    int64_t nextTokensLeftUp = 0;
    GetPreNextTokensLeftUp(actualSeqLengths, actualSeqLengthsKV, preTokensLeftUp, nextTokensLeftUp);
    FixParamWithRowInvalid(actualSeqLengths, actualSeqLengthsKV, preTokensLeftUp, nextTokensLeftUp);

    int64_t outerBlockNums = sOuterLoopTimes[bIdx];
    int64_t innerBlockNums = sInnerLoopTimes[bIdx];
    for (uint32_t headNum = 0; headNum < numHeads_; headNum++) {
      int64_t preTokensLeftUpTmp = preTokensLeftUp;
      int64_t nextTokensLeftUpTmp = nextTokensLeftUp;
      for (uint32_t sOuterIndex = 0; sOuterIndex < outerBlockNums; sOuterIndex++) {
        int64_t dif = static_cast<int64_t>(coreWightTarget * double(curCore + 1)) - curWight;
        int64_t sInnerIndexStart = -(preTokensLeftUpTmp > 0 ? (preTokensLeftUpTmp + static_cast<int64_t>(sInnerSize_) - 1) /
          static_cast<int64_t>(sInnerSize_) : preTokensLeftUpTmp / static_cast<int64_t>(sInnerSize_));
        int64_t sInnerIndexEnd = nextTokensLeftUpTmp > 0 ? (nextTokensLeftUpTmp + static_cast<int64_t>(sInnerSize_) - 1) /
          static_cast<int64_t>(sInnerSize_) : nextTokensLeftUpTmp / static_cast<int64_t>(sInnerSize_);
        // The number of innerBlock blocks in each outBlock row represents the calculation amount of each outBlock row.
        int64_t actualInnerBlockNums = GetActualInnerBlockNums(sInnerIndexStart, sInnerIndexEnd, innerBlockNums);
        if (actualInnerBlockNums - dif > dif) {
          curCore += 1;
          startIdxEachCore_[curCore] = bIdx * numHeads_ + headNum;
          coreSposStart_[curCore] = sOuterIndex;
        }
        curWight += actualInnerBlockNums;
        preTokensLeftUpTmp -= sOuterSize_;
        nextTokensLeftUpTmp += sOuterSize_;
      }
    }
  }
  usedCoreNum_ = curCore + 1;
  startIdxEachCore_[usedCoreNum_] = batchSize_ * numHeads_;
  coreSposStart_[usedCoreNum_] = 0;
}

ge::graphStatus IFATilingV2::PromptFlashAttentionSplitBNSeq() {
  int64_t totalBlockNumsOneHead = 0; // The calculation amount of all sequences for a single head
  std::vector<int64_t> sOuterLoopTimes(batchSize_, 0U);
  std::vector<int64_t> sInnerLoopTimes(batchSize_, 0U);
  for (uint32_t bIdx = 0; bIdx < batchSize_; bIdx++) {
    int64_t actualSeqLengths = 0;
    int64_t actualSeqLengthsKV = 0;
    GetActualSeqLength(actualSeqLengths, actualSeqLengthsKV, bIdx);

    int64_t preTokensLeftUp = 0;
    int64_t nextTokensLeftUp = 0;
    GetPreNextTokensLeftUp(actualSeqLengths, actualSeqLengthsKV, preTokensLeftUp, nextTokensLeftUp);
    FixParamWithRowInvalid(actualSeqLengths, actualSeqLengthsKV, preTokensLeftUp, nextTokensLeftUp);

    sOuterLoopTimes[bIdx] = (actualSeqLengths + static_cast<int64_t>(sOuterSize_) - 1) / static_cast<int64_t>(sOuterSize_);
    sInnerLoopTimes[bIdx] = (actualSeqLengthsKV + static_cast<int64_t>(sInnerSize_) - 1) / static_cast<int64_t>(sInnerSize_);

    totalBlockNumsOneHead += GetCalcBlockNumsOneHead(sOuterLoopTimes[bIdx], sInnerLoopTimes[bIdx],
      actualSeqLengths, actualSeqLengthsKV, preTokensLeftUp, nextTokensLeftUp);
  }

  // Amount of computation per core
  double coreWightTarget = (double(totalBlockNumsOneHead * numHeads_) / double(coreNum_));
  if (needInit_) {
    PromptFlashAttentionInitOutputSplit();
  }
  ComputeSplitBNSeq(sOuterLoopTimes, sInnerLoopTimes, coreWightTarget);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::SplitBN_V0() {
  uint32_t bn = batchSize_ * numKvHeads_;
  formerCoreNum_ = bn % coreNum_;
  if (formerCoreNum_ == 0) {
    blockSplitBn2Range_ = bn / coreNum_;
    tailSplitedBatchRange_ = blockSplitBn2Range_;
  } else {
    blockSplitBn2Range_ = bn / coreNum_ + 1;
    tailSplitedBatchRange_ = blockSplitBn2Range_ - 1;
  }

  usedCoreNum_ = bn > coreNum_ ? coreNum_ : bn;

  for (uint32_t i = 0; i < formerCoreNum_; i++) {
    startIdxEachCore_[i] = blockSplitBn2Range_ * i;
  }

  uint32_t formerBase = formerCoreNum_ * blockSplitBn2Range_;
  for (uint32_t i = formerCoreNum_; i < usedCoreNum_; i++) {
    startIdxEachCore_[i] = formerBase + tailSplitedBatchRange_ * (i - formerCoreNum_);
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::SplitBNS() {
  formerCoreNum_ = 0;
  blockSplitBn2Range_ = 1;
  tailSplitedBatchRange_ = 1;
  uint32_t x;
  uint32_t bn = batchSize_ * numKvHeads_;
  kvSplitPart_ = coreNum_ / bn;

  if (socVersion_ == IfaSocVersion::SOC_ASCEND_310P || socVersion_ == IfaSocVersion::SOC_ASCEND_910B) {
    x = 512U;
  }else {
    x =256U;
  }
  while(((maxActualseq_ / kvSplitPart_) < x) && (kvSplitPart_ > 1)) { // 512, 经验值
    kvSplitPart_--;
  }

  usedCoreNum_ = bn * kvSplitPart_;
  uint32_t computeSeqSize = (seqSize_ + (kvSplitPart_ - 1)) / kvSplitPart_;
  if (antiquantParamsInPageAttentionFlag_) { // PA管理伪量化参数时，dstOffset必须32B对齐
    computeSeqSize = Align(static_cast<uint64_t>(computeSeqSize), BYTE_BLOCK / sizeof(float));
  }
  CalcInnerSize(computeSeqSize);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::CalcInnerSize(uint32_t seqSize) {
  /**
   * sInnerSize：s2的切分大小，直接决定了MM的singleN/K和vector的切块大小，但当前切分也并非适用所有case。
   * 1、非GQA场景：按照vector的最大基本块8*1024进行切分，sInnerSize=8192
   * 2、GQA场景：(1) 非伪量化：vector计算比较少，cube MTE2bound，
   *                          因此，cube发射大块，减少通信次数。sInnerSize=8192
   *            (2) 伪量化：vector比较重，尽量较少vector的循环次数,
   *                          因此，cube发小块，期望vector尽量被cube的mte2掩盖。sInnerSize=1024
   */
  if (socVersion_ == IfaSocVersion::SOC_ASCEND_910D || socVersion_ == IfaSocVersion::SOC_ASCEND_910_55) {
    sInnerSize_ = 256;
    sOuterSize_ = 16;
    if (headDim_ <= 64) {
      sInnerSize_ = 512;
      if (pseShiftFlag_ || sparseMode_ == SPARSE_MODE_BAND) {
        sOuterSize_ = 8;
      }
    } else if (headDim_ <= 128) {
      sInnerSize_ = 256;
    } else if (headDim_ <= 256) {
      sInnerSize_ = 128;
    } else {
      sInnerSize_ = 64;
    }
  } else {
    sInnerSize_ = MAX_SPLIT_SIZE;  // 8192
    if (antiQuantFlag_ && nNumOfQInOneGroup_ > 1) {
      sInnerSize_ = 1024U;
    }
    // GS 不能超过32K，按照32K反推S2切块大小。 需要向下对齐。
    // BMM2需要local workspac :Align(nNumOfQInOneGroup_, 16) * Align(S, 16) =32K
    sInnerSize_ = (32 * 1024 / sizeof(float) / ((nNumOfQInOneGroup_ + 15) / 16 * 16)); // 32*1024 Byte, 15/16 align
    sInnerSize_ = sInnerSize_ / BYTE_BLOCK * BYTE_BLOCK;
  }
  sInnerLoopTimes_ = (seqSize + sInnerSize_ - 1) / sInnerSize_;
  sInnerSizeTail_ = seqSize - (sInnerLoopTimes_ - 1) * sInnerSize_;
  if (sInnerSize_ > seqSize) {
      sInnerSize_ = seqSize;
  }
  sInnerSizeAlign_ = Align(sInnerSize_, BYTE_BLOCK); // 元素个数按照基本块大小对齐

  CheckUbSpace();
  return ge::GRAPH_SUCCESS;
}

bool IFATilingV2::CheckWorkSpace() {
  return true;
}

ge::graphStatus IFATilingV2::CheckUbSpace() {
  if (!CalcUbBmm() || !CalcUbSoftMax() || !CalcUbAttenMask() || !CalcUbPageAttention()) {
    return false;
  }
  return true;
}

bool IFATilingV2::CalcUbBmm() {
  mmResUbSize_ = msdIterNum_ * nNumOfQInOneGroup_ * sInnerSizeAlign_;
  bmm2ResUbSize_ = msdIterNum_ * nNumOfQInOneGroup_ * headDimAlign_;
  return true;
}

bool IFATilingV2::CalcUbSoftMax() {
  auto tmpShape = Shape({nNumOfQInOneGroup_, Align(sInnerSize_, BYTE_BLOCK / blockTypeSize_)});
  softmaxFlashTmpSize_ = GetSoftMaxFlashV2MinTmpSize(tmpShape, blockTypeSize_, blockTypeSize_, true, false);

  return true;
}

bool IFATilingV2::CalcUbAttenMask() {
  if (!attenMaskFlag_) {
    selectWithByteMaskTmpMinSize_ = 0;
    return true;
  }
  // bool/int8/uint8类型的mask，每个占1字节
  attenMaskTypeSize_ = 1; // 1:sizeof(bool)
  auto selectWithByteMaskTmpShape = Shape({msdIterNum_ * nNumOfQInOneGroup_,
                                          Align(sInnerSize_, BYTE_BLOCK / attenMaskTypeSize_)});
  selectWithByteMaskTmpMinSize_ = GetSelectWithBytesMaskMinTmpSize(selectWithByteMaskTmpShape, Shape({1, 1}),
      FP32_BYTES, selectWithByteMaskTmpShape, FP32_BYTES, false);

  return true;
}

bool IFATilingV2::CalcUbQuant() {
  if (!quantFlag_) {
    return true;
  }

  auto srcShape = Shape({1, Align(sInnerSize_, BYTE_BLOCK / blockTypeSize_)});
  uint32_t minSize = 0;
  uint32_t maxSize = 0;
  GetAscendQuantMaxMinTmpSize(srcShape, BYTE_BLOCK / blockTypeSize_, maxSize, minSize);
  quantUbSize_ = Align(minSize, BYTE_BLOCK);
  return true;
}

bool IFATilingV2::CalcUbPageAttention() {
  if (!pageAttentionFlag_) {
    kvPageResUbSize_ = 0;
    return true;
  }

  return false;
}

bool IFATilingV2::CalcUbDeQuant() {
  return true;
}
bool IFATilingV2::CalcUbAntiQuant() {
  return true;
}

bool IFATilingV2::CalcUbKvSplit() {
  return true;
}

ge::graphStatus IFATilingV2::CalcWorkSpace() {
  uint32_t cubeL1UbSize = (512 / 2) * 1024; // david L1 512K,提供给两个Vec使用,单个vector占用256K
  uint32_t cubeL0CUbSize = (256 / 2) * 1024; // david L0C 256K,提供给两个Vec使用,单个vector占用128K

  uint32_t mmResElemSize = 4; // 4:fp32
  uint32_t vec1ResElemSize = 2; // 2:fp16/bf16
  uint32_t bmm2ResElemSize = 4; // 4:fp32
  uint32_t vec2ResElemSize = 4; // 4:fp32
  uint32_t qPreProcResElemSize = 0; // 普通场景不涉及Q预处理
  uint32_t mmPACallBackDataSize = 64; // 64: matmul回调信息需要7个uint32值，dcci cacheline需要64B对齐
  if (antiQuantFlag_) {
    mmResElemSize = 4; // 4:int32
    if (antiqMSDFlag_) {
      vec1ResElemSize = 1; // int
    } else {
      vec1ResElemSize = 2; // 2:fp16/bf16
    }
    bmm2ResElemSize = 4; // 4:int32
    vec2ResElemSize = 4; // 4:float
    qPreProcResElemSize = 1; // int
  }
  workspaceSize_ = libapiSize_;
  if (perfMode_ != IfaPerfMode::BMM_ALL_BY_VEC) {
    workspaceSize_ += mmResUbSize_ * coreNum_ * mmResElemSize;
    workspaceSize_ += mmResUbSize_ * coreNum_ * vec1ResElemSize;
    workspaceSize_ += bmm2ResUbSize_ * coreNum_ * bmm2ResElemSize;
    workspaceSize_ += bmm2ResUbSize_ * coreNum_ * vec2ResElemSize;
    workspaceSize_ += bmm2ResUbSize_ * coreNum_ * qPreProcResElemSize;
  }
  // L1
  workspaceSize_ += cubeL1UbSize * coreNum_;
  // L0C
  workspaceSize_ += cubeL0CUbSize * coreNum_;
  if (splitKVFlag_) {
    workspaceSize_ += (tilingData_->splitKVParams.get_accumOutSize() +
                       tilingData_->splitKVParams.get_logSumExpSize() * 2) * blockTypeSize_;  // 2 : sMax 和 sSum
    if (socVersion_ == IfaSocVersion::SOC_ASCEND_310P) {
      workspaceSize_ += static_cast<size_t>(coreNum_) * 32; // 每个核SyncAll软同步需要32Byte记录状态
    }
  }
  if (socVersion_ == IfaSocVersion::SOC_ASCEND_910D ||socVersion_ == IfaSocVersion::SOC_ASCEND_910_55) {
    workspaceSize_ += 100*1024*1024; // 100*1024*1024: extra workspace for dump in david
  }
  if (pageAttentionFlag_) {
    workspaceSize_ += coreNum_ * mmPACallBackDataSize * 2; // bmm1 bmm2 2份
  }
  if (context_->workSpaces) {
    context_->workSpaces[0] = workspaceSize_;
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::FillTiling() {
  FillTilingBaseParams();
  FillTilingSplitKV();
  FillTilingCoreParams();
  FillTilingSingleCoreParams();
  FillTilingSingleCoreTensorSize();
  FillTilingSoftmax();
  FillTilingTranspose();
  FillTilingOutputParams();
  return FillTilingBmm() ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

void IFATilingV2::FillTilingBaseParams() {
  tilingData_->baseParams.set_batchSize(batchSize_);
  tilingData_->baseParams.set_seqSize(sMax_);
  tilingData_->baseParams.set_qSeqSize(sOfQuery_);
  tilingData_->baseParams.set_headSize(headDim_);
  tilingData_->baseParams.set_blockSize(blockSize_);
  tilingData_->baseParams.set_maxBlockNumPerSeq(maxBlockNumPerSeq_);
  tilingData_->baseParams.set_scaleValue(scaleValue_);
  tilingData_->baseParams.set_kvHeadNum(numKvHeads_);
  tilingData_->baseParams.set_qHeadNum(numHeads_);
  if (sOfQuery_ == 1) {
    tilingData_->baseParams.set_headNumRatio(1);
    tilingData_->baseParams.set_nNumOfQInOneGroup(numHeads_ / numKvHeads_);
  } else {
    tilingData_->baseParams.set_headNumRatio(numHeads_ / numKvHeads_);
    tilingData_->baseParams.set_nNumOfQInOneGroup(1);
  }
  tilingData_->baseParams.set_batchContinuousFlag(batchContinuousFlag_);
  tilingData_->baseParams.set_pseShiftB(pseShiftBatch_);
  tilingData_->baseParams.set_pseShiftS0(pseShiftS0_);
  tilingData_->baseParams.set_pseShiftS(pseShiftS1_);
  tilingData_->baseParams.set_selectWithByteMaskTmpMinSize(selectWithByteMaskTmpMinSize_);  // mask

  tilingData_->baseParams.set_actualLenDims(actualLenDims_);
  tilingData_->baseParams.set_actualLenQDims(actualLenQDims_);
  tilingData_->baseParams.set_msdIterNum(msdIterNum_);
  tilingData_->baseParams.set_qPaddingFlag(qPaddingSizeFlag_ ? 1 : 0);
  tilingData_->baseParams.set_kvPaddingFlag(kvPaddingSizeFlag_ ? 1 : 0);
  tilingData_->baseParams.set_antiquantPerTensorFlag(antiquantPerTensorFlag_);
  tilingData_->baseParams.set_antiquantPerHeadFlag(antiquantPerHeadFlag_);
  tilingData_->baseParams.set_attenMaskBatch(attenMaskBatch_);
  tilingData_->baseParams.set_attenMaskQSize(attenMaskQSize_);
  tilingData_->baseParams.set_attenMaskSize(attenMaskSize_);
  tilingData_->baseParams.set_sparseMode(sparseMode_);
  tilingData_->baseParams.set_preToken(preToken_);
  tilingData_->baseParams.set_nextToken(nextToken_);
  tilingData_->baseParams.set_isRowInvalid(isRowInvalid_);
  tilingData_->baseParams.set_l2CacheOffFlag(l2CacheOffFlag_);
  tilingData_->baseParams.set_softmaxLseFlag(softmaxLseFlag_); // whether return lse
  tilingData_->baseParams.set_totalBlockNum(totalBlockNum_);
  tilingData_->baseParams.set_paKvShapeType(pageAttentionKvLayoutType_);
  tilingData_->baseParams.set_antiqSeqSize(antiquantParaSeqSize_);
}

// for flash decode
void IFATilingV2::FillTilingSplitKV() {
  tilingData_->splitKVParams.set_s2(kvSplitPart_);
  tilingData_->splitKVParams.set_sInnerLoopSize((maxActualseq_ + (kvSplitPart_ - 1)) / kvSplitPart_);
  tilingData_->splitKVParams.set_accumOutSize(batchSize_ * numHeads_ * kvSplitPart_ * headDimAlign_);
  tilingData_->splitKVParams.set_logSumExpSize(batchSize_ * numHeads_ * kvSplitPart_ * (BYTE_BLOCK / blockTypeSize_));
}

void IFATilingV2::FillTilingCoreParams() {
  uint32_t* coreStartIdx = tilingData_->increFlashAttentionCoreParams.get_coreSidxEndRegbase();
  memcpy_s(coreStartIdx, MAX_CORE_NUM_REGBASE * sizeof(uint32_t), startIdxEachCore_, MAX_CORE_NUM_REGBASE * sizeof(uint32_t));
  uint32_t* coreSposStartIdx = tilingData_->increFlashAttentionCoreParams.get_coreSposStartRegbase();
  memcpy_s(coreSposStartIdx, MAX_CORE_NUM_REGBASE * sizeof(uint32_t), coreSposStart_, MAX_CORE_NUM_REGBASE * sizeof(uint32_t));
}

void IFATilingV2::FillTilingSingleCoreParams() {
  tilingData_->increFlashAttentionSingleCoreParams.set_sInnerLoopTimes(sInnerLoopTimes_);
  tilingData_->increFlashAttentionSingleCoreParams.set_singleProcessSInnerSize(sInnerSize_);
  tilingData_->increFlashAttentionSingleCoreParams.set_singleProcessSInnerSizeTail(sInnerSizeTail_);
  tilingData_->increFlashAttentionSingleCoreParams.set_usedCoreNum(usedCoreNum_);
  tilingData_->increFlashAttentionSingleCoreParams.set_formerCoreNum(formerCoreNum_);
  tilingData_->increFlashAttentionSingleCoreParams.set_blockSplitBn2Range(blockSplitBn2Range_);
  tilingData_->increFlashAttentionSingleCoreParams.set_tailSplitedBatchRange(tailSplitedBatchRange_);
}

void IFATilingV2::FillTilingSingleCoreTensorSize() {
  tilingData_->increFlashAttentionSingleCoreTensorSize.set_mmResUbSize(mmResUbSize_);
  tilingData_->increFlashAttentionSingleCoreTensorSize.set_bmm2ResUbSize(bmm2ResUbSize_);
}

void IFATilingV2::FillTilingSoftmax() {
  auto softmaxShape = Shape({1, Align(sInnerSize_, BYTE_BLOCK / blockTypeSize_)});
  SoftMaxFlashV2TilingFunc(softmaxShape, blockTypeSize_, blockTypeSize_, softmaxFlashTmpSize_,
                           tilingData_->softmaxFlashTilingData, true, false);
}

void IFATilingV2::FillTilingTranspose() {
}

// for zero output
void IFATilingV2::FillTilingOutputParams() {
  std::string layout(context_->layOut);
  tilingData_->outputParams.set_needInit(needInit_);
  tilingData_->outputParams.set_isBSNDOut(layout == "BNSD_BSND");
}

void IFATilingV2::AdjustPABmm1Tiling(uint32_t& bmm1BaseN) {
  if (bmm1BaseN < blockSize_) {
    while (blockSize_ % bmm1BaseN != 0) {
      bmm1BaseN /= 2; // 2:不断减半，确保1个base块不会跨block拷贝。已校验过blockSize 16/32对齐，因此bmm1BaseN最小值为16/32
    }
  } else if (bmm1BaseN > blockSize_) {
    // nd2nz拷贝时ndnum>1场景性能较差，通过设置baseN <= blocksize避免
    uint32_t tmpBaseN = increGcd(bmm1BaseN, blockSize_);
    bmm1BaseN = tmpBaseN;
  }
  OPS_LOG_D(context_->opName, "Page attention is enabled, blockSize is %d, bmm1 baseN is adjusted to %d.", blockSize_, bmm1BaseN);
}

void IFATilingV2::AdjustPABmm2Tiling() const {
  uint32_t targetBaseK = 128;
  if (targetBaseK < blockSize_) {
    while ((blockSize_ % targetBaseK != 0) || (targetBaseK * tilingData_->bmm2TilingData.get_baseN() * sizeof(float) > L0B_SIZE)) {
      targetBaseK /= 2; // 2:不断减半，确保1个base块不会跨block拷贝，已校验过blockSize_16/32对齐，因此targetBaseK最小值为16/32
    }
  } else {
    uint32_t tmpBaseK = increGcd(targetBaseK, blockSize_);
    while(tmpBaseK * tilingData_->bmm2TilingData.get_baseN() * sizeof(float) > L0B_SIZE) {
      tmpBaseK /= 2; // 2: 不断减半，确保base块大小在LOB有效范围内
    }
    targetBaseK = tmpBaseK;
  }
  // mm api不支持通过 SetFixSplit 设置baseK，需要直接配置tiling结构体
  tilingData_->bmm2TilingData.set_baseK(targetBaseK);
  OPS_LOG_D(context_->opName, "Page attention is enabled, blockSize is %d, bmm2 baseK is adjusted to %d.", blockSize_, targetBaseK);
}

bool IFATilingV2::FillTilingBmm() {
  auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
  matmul_tiling::MatmulApiTiling bmm1(ascendcPlatform);
  matmul_tiling::MatmulApiTiling bmm2(ascendcPlatform);

  matmul_tiling::DataType qType;
  matmul_tiling::DataType kvType;

  OPS_ERR_IF((!GetMatmulType(inputQType_, &qType) || !GetMatmulType(inputKvType_, &kvType)),
             OPS_LOG_E(context_->opName, "Get matmul type error."),
             return false);
  uint32_t baseN;
  uint32_t bmm1OrgKa;
  uint32_t singleM;
  if (isPFAFlag_) {
    singleM = sOuterSize_; // 16 : sOuterSize of PFA
  } else {
    singleM = msdIterNum_ * nNumOfQInOneGroup_;
  }
  bmm1.SetShape(singleM, sInnerSize_, headDim_);
  bmm1.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, kvType, false);
  bmm1.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, kvType, true);
  if (antiQuantFlag_) {
    if (antiqMSDFlag_) {
      bmm1.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND_ALIGN, matmul_tiling::DataType::DT_INT32);
      bmm1OrgKa = headDimAlign_;
      baseN = MAX_MATMUL_BASE;  // antiquant to split K
      if (inputLayout_ == IfaLayout::BSH_BSND ||
        (pageAttentionFlag_ && pageAttentionKvLayoutType_ == kvCacheLayout::KV_CACHE_BSH)) {
        bmm1.SetOrgShape(singleM, seqSize_, bmm1OrgKa, headDim_ * numKvHeads_);
      } else {
        bmm1.SetOrgShape(singleM, seqSize_, bmm1OrgKa, headDim_);
      }
    } else {
      bmm1.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, qType, false);
      bmm1.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, qType, true);
      bmm1.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND_ALIGN, matmul_tiling::DataType::DT_FLOAT);
      baseN = MAX_MATMUL_BASE;  // antiquant to split K
      bmm1.SetOrgShape(singleM, sInnerSize_, headDim_, headDimAlign_);
    }
  } else {
    bmm1.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    bmm1OrgKa = headDim_;
    baseN = MATMUL_BASE_N;
    if (inputLayout_ == IfaLayout::BSH_BSND ||
      (pageAttentionFlag_ && pageAttentionKvLayoutType_ == kvCacheLayout::KV_CACHE_BSH)) {
      bmm1.SetOrgShape(singleM, seqSize_, bmm1OrgKa, headDim_ * numKvHeads_);
    } else {
      bmm1.SetOrgShape(singleM, seqSize_, bmm1OrgKa, headDim_);
    }
  }
  // 存在输入query是BNSD格式，但使能PA，需要按BSH SetOrgShape
  bmm1.SetBias(false);

  uint32_t bmm1BaseN = std::min(Align(sInnerSize_, 16U), baseN);
  if (pageAttentionFlag_) {
    AdjustPABmm1Tiling(bmm1BaseN);
  }
  // 向下对齐保证M*N不超过L0C，且由于bmm1BaseN有最大限制，L0C_SIZE / sizeof(float) / bmm1BaseN不会小于16
  uint32_t bmm1MaxBaseM = Align(static_cast<uint32_t>(L0C_SIZE / sizeof(float) / bmm1BaseN) - 16U, 16U);

  OPS_ERR_IF((bmm1.SetFixSplit(std::min(Align(singleM, 16U), bmm1MaxBaseM), Align(bmm1BaseN, 16U)) == -1),
             OPS_LOG_E(context_->opName, "Bmm1 SetFixSplit fail."),
             return false);
  OPS_ERR_IF((bmm1.SetTraverse(matmul_tiling::MatrixTraverse::FIRSTN) == -1),
             OPS_LOG_E(context_->opName, "Bmm1 SetTraverse fail."),
             return false);
  OPS_ERR_IF((bmm1.GetTiling(tilingData_->bmm1TilingData) == -1),
             OPS_LOG_E(context_->opName, "Bmm1 get tiling fail."),
             return false);

  // (m, n, k) (so, d, si)
  bmm2.SetShape(singleM, headDim_, sInnerSize_);
  if (antiQuantFlag_) {
    if (antiqMSDFlag_) {
      bmm2.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, kvType, false);
      bmm2.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, kvType, false);
      bmm2.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND_ALIGN, matmul_tiling::DataType::DT_INT32);
      if (inputLayout_ == IfaLayout::BSH_BSND || (pageAttentionFlag_ && pageAttentionKvLayoutType_ == kvCacheLayout::KV_CACHE_BSH)) {
        bmm2.SetOrgShape(singleM, headDim_ * numKvHeads_, sInnerSizeAlign_, seqSize_);
      } else {
        bmm2.SetOrgShape(singleM, headDim_, sInnerSizeAlign_, seqSize_);
      } 
    } else {
      bmm2.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, qType, false);
      bmm2.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, qType, false);
      bmm2.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND_ALIGN, matmul_tiling::DataType::DT_FLOAT);
      bmm2.SetOrgShape(singleM, headDimAlign_, sInnerSizeAlign_, sInnerSize_);
    }
  } else {
    bmm2.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, kvType, false);
    bmm2.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, kvType, false);
    bmm2.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND_ALIGN, matmul_tiling::DataType::DT_FLOAT);
    if (inputLayout_ == IfaLayout::BSH_BSND || (pageAttentionFlag_ && pageAttentionKvLayoutType_ == kvCacheLayout::KV_CACHE_BSH)) {
      bmm2.SetOrgShape(singleM, headDim_ * numKvHeads_, sInnerSizeAlign_, seqSize_);
    } else {
      bmm2.SetOrgShape(singleM, headDim_, sInnerSizeAlign_, seqSize_);
    } 
  }
  // 存在输入query是BNSD格式，但使能PA，需要按BSH SetOrgShape
  bmm2.SetBias(false);
  OPS_ERR_IF((bmm2.SetFixSplit(std::min(Align(singleM, 16U), MAX_MATMUL_BASE_M)) == -1),
             OPS_LOG_E(context_->opName, "Bmm2 SetFixSplit fail."),
             return false);
  OPS_ERR_IF((bmm2.GetTiling(tilingData_->bmm2TilingData) == -1),
             OPS_LOG_E(context_->opName, "Bmm2 get tiling fail."),
             return false);
  if (pageAttentionFlag_) {
    AdjustPABmm2Tiling();
  }

  return true;
}

bool IFATilingV2::GetMatmulType(ge::DataType getype, matmul_tiling::DataType* mmType) {
  static struct {
    ge::DataType a;
    matmul_tiling::DataType b;
  } typeTrans[] = {{ge::DT_FLOAT16, matmul_tiling::DataType::DT_FLOAT16},
                   {ge::DT_BF16, matmul_tiling::DataType::DT_BF16},
                   {ge::DT_INT8, matmul_tiling::DataType::DT_INT8},
                   {ge::DT_FLOAT, matmul_tiling::DataType::DT_FLOAT},
                   {ge::DT_INT4, matmul_tiling::DataType::DT_INT8},
                   {ge::DT_HIFLOAT8, matmul_tiling::DataType::DT_INT8},
                   {ge::DT_FLOAT8_E5M2, matmul_tiling::DataType::DT_INT8},
                   {ge::DT_FLOAT8_E4M3FN, matmul_tiling::DataType::DT_INT8},
                   {ge::DT_FLOAT4_E2M1, matmul_tiling::DataType::DT_INT8},
                   {ge::DT_FLOAT4_E1M2, matmul_tiling::DataType::DT_INT8}
                   };

  for (uint32_t i = 0; i < sizeof(typeTrans) / sizeof(typeTrans[0]); i++) {
    if (typeTrans[i].a == getype) {
      *mmType = typeTrans[i].b;
      return true;
    }
  }
  return false;
}

uint8_t IFATilingV2::GenHeadDimProfileVal() {
  if (outputType_ == ge::DT_INT8 || perfMode_ != IfaPerfMode::NORMAL) {  // 后量化用例，不开这个比特
    return 0;
  }
  if (headDim_ <= 64) { // D小于64，常量化分档为1
    return 1; // D小于64，分档为1
  } else if (headDim_ <= 128) { // D大于64小于等于128，常量化分档为2
    return 2; // D大于64小于128，常量化分档为2
  } else if (headDim_ <= 256) { // D大于128小于等于256，常量化分档为3
    return 3; // D大于128小于等于256，常量化分档为3
  } else {
    return 4; // 常量化分档为4
  }
  return 0;
}

uint8_t IFATilingV2::GenAntiquantModeVal() {
  uint8_t ret = 0;
  switch (antiquantMode_) {
    case 0:
      ret = kPerChnVPerTokFlag_ ? 2 : 0;  // 2 : k_perchannel + v_pertoken
      break;
    case 1:
      ret = 1;
      break;
    case 2: // perTensorHead，使用0，通过perHeadFlag来区分
      ret = 0;
      break;
    case 3: // perTokenHead，使用1，通过perHeadFlag来区分
      ret = 1;
      break;
    case 4: // 4 : perTokenPa
      ret = 4; // 4 : tilingkey for perTokenPa
      break;
    case 5: // 5 : perTokenHeadPa
      ret = 5; // 5 : tilingkey for perTokenHeadPa
      break;
    default:
      break;
  }
  return ret;
}
ge::graphStatus IFATilingV2::GenTilingKey() {
  uint8_t layoutVal = 0;
  uint8_t inputQVal = 0;
  uint8_t inputKvVal = 0;
  uint8_t outputVal = 0;
  uint8_t originVal = 0;
  uint8_t splitKvVal = splitKVFlag_ == true ? 1 : 0;
  uint8_t paVal = pageAttentionFlag_ == true ? 1 * 2 : 0;
  uint8_t antiquantModeVal = GenAntiquantModeVal();
  uint8_t attenMaskVal = attenMaskFlag_ == true ? 1 : 0;
  uint8_t pseShiftVal = pseShiftFlag_ == true ? 1 * 2 : 0;
  uint8_t attenMaskBandVal = (sparseMode_ == SPARSE_MODE_BAND && headDim_ <= 64 && pseShiftFlag_ == false) ?
                              1 * 4 : 0; // d64非pse且band模式下需减小基本块大小，额外增加tilingkey
  uint8_t headDimProfileVal = GenHeadDimProfileVal();

  // page attention 新模板上线后删除这里的特殊处理
  if (pageAttentionFlag_ && sMax_ == 0) {
    paVal = 0;
  }

  if (inputLayout_ == IfaLayout::BSH_BSND){
    layoutVal = 1;
  } else {
    layoutVal = 0;
  }

  switch (inputQType_) {
    case ge::DT_FLOAT16:
      if ((inputKvType_ != ge::DT_FLOAT16) && (inputKvType_ != ge::DT_INT8) &&
         (inputKvType_ != ge::DT_INT4) && (inputKvType_ != ge::DT_HIFLOAT8) &&
         (inputKvType_ != ge::DT_FLOAT8_E5M2) && (inputKvType_ != ge::DT_FLOAT8_E4M3FN) &&
         (inputKvType_ != ge::DT_FLOAT4_E2M1) && (inputKvType_ != ge::DT_FLOAT4_E1M2)) {
        OPS_LOG_E(context_->opName, "When input query type is fp16, key/value type should be fp16/int8/fp8/hif8/int4/fp4.");
        return ge::GRAPH_FAILED;
      }
      inputQVal = 0;
      break;
    case ge::DT_BF16:
      if ((inputKvType_ != ge::DT_BF16) && (inputKvType_ != ge::DT_INT8) &&
         (inputKvType_ != ge::DT_INT4) && (inputKvType_ != ge::DT_HIFLOAT8) &&
         (inputKvType_ != ge::DT_FLOAT8_E5M2) && (inputKvType_ != ge::DT_FLOAT8_E4M3FN) &&
         (inputKvType_ != ge::DT_FLOAT4_E2M1) && (inputKvType_ != ge::DT_FLOAT4_E1M2)) {
        OPS_LOG_E(context_->opName, "When input query type is bf16, key/value type should be bf16/int8/fp8/hif8/int4/fp4.");
        return ge::GRAPH_FAILED;
      }
      inputQVal = 2U;
      break;
    case ge::DT_INT8:
      if (inputKvType_ != ge::DT_INT8) {
        OPS_LOG_E(context_->opName, "When input query type is int8, key/value type should be int8.");
        return ge::GRAPH_FAILED;
      }
      inputQVal = 3U;
      break;
    default :
      OPS_LOG_E(context_->opName, "Not support inputQType[%s].", DataTypeToSerialString(inputQType_).c_str());
      return ge::GRAPH_FAILED;
  }
  switch (inputKvType_) {
    case ge::DT_FLOAT16:
      inputKvVal = 0;
      break;
    case ge::DT_BF16:
      inputKvVal = 2U;
      break;
    case ge::DT_INT8:
      inputKvVal = 3;
      break;
      case ge::DT_INT4:
        inputKvVal = 4;
        break;
      case ge::DT_HIFLOAT8:
        inputKvVal = 5;
        break;
      case ge::DT_FLOAT8_E5M2:
        inputKvVal = 6;
        break;
      case ge::DT_FLOAT8_E4M3FN:
        inputKvVal = 7;
        break;
      case ge::DT_FLOAT4_E2M1:
        inputKvVal = 8;
        break;
      case ge::DT_FLOAT4_E1M2:
        inputKvVal = 9;
        break;
    default :
      OPS_LOG_E(context_->opName, "Not support inputKvType[%s].", DataTypeToSerialString(inputKvType_).c_str());
      return ge::GRAPH_FAILED;
  }
  switch (outputType_) {
    case ge::DT_FLOAT16:
      outputVal = 0;
      break;
    case ge::DT_BF16:
      outputVal = 2U;
      break;
    case ge::DT_INT8:
      outputVal = 3U;
      break;
    default :
      OPS_LOG_E(context_->opName, "Not support outputType[%s].", DataTypeToSerialString(outputType_).c_str());
      return ge::GRAPH_FAILED;
  }

  originVal = inputQVal;
  UpdatePerfMode();
  uint64_t baseOffset = IFA_TILINGKEYOFFSET;
  if (socVersion_ != IfaSocVersion::SOC_ASCEND_910D && socVersion_ != IfaSocVersion::SOC_ASCEND_910_55) {
    baseOffset += (static_cast<uint64_t>(perfMode_)) * IFA_PERF_MODE_TILINGKEYOFFSET;
  }
  context_->tilingKey = baseOffset + IFA_GET_TILINGKEY(layoutVal, inputQVal, inputKvVal, outputVal, originVal,
    (paVal + splitKvVal), (pseShiftVal + attenMaskVal + attenMaskBandVal), headDimProfileVal, antiquantModeVal);
  OPS_LOG_D(context_->opName, "IFA tilingKey:%llu.", context_->tilingKey);

  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::CalcBlockDim() {
  auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->platformInfo);
  auto aicNum = aicNum_;
  auto aivNum = aivNum_;
  if (socVersion_ == IfaSocVersion::SOC_ASCEND_310P) {
    aivNum = aicNum;
  } else {
    if (!splitKVFlag_ && !isPFAFlag_) {
      if (perfMode_ == IfaPerfMode::C1_V1) {  // 2:bn数不超过vector core一半时，CV开启CV 1:1
        if (socVersion_ == IfaSocVersion::SOC_ASCEND_910D) {
          aicNum = usedCoreNum_;
          aivNum = 2 * aicNum;  // 910D上CV1:1,暂时保持vector数是core数两倍
        } else if (socVersion_ == IfaSocVersion::SOC_ASCEND_910_55) {
          aicNum = usedCoreNum_;
          aivNum = aicNum;
        } else {
          aivNum = usedCoreNum_;  // CV 1:1时,GetTaskRation()的结果为1,所以aivNum与aicNum相等
          aicNum = aivNum;
        }
      } else {
        aivNum = Align(usedCoreNum_, 2U);  // aivNum必须为偶数达成CV 1:2
        aicNum = (aivNum + 1) / 2;  // cube核的数量为vector核的数量按2向上对齐
      }
    }
  }
  context_->blockDim = ascendcPlatform.CalcTschBlockDim(aivNum, aicNum, aivNum);  // 暂时与当前代码一致
  OPS_LOG_D(context_->opName, "IFA block dim:%u aivNum:%u aicNum:%u.", context_->blockDim, aivNum, aicNum);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::DoTiling(gert::TilingContext& context) {
  IncreFlashAttentionTilingDataV2 tilingData;
  IncreFlashAttentionContext ifaContext{0};

  if (ConvertContext(context, ifaContext) != ge::GRAPH_SUCCESS) {
    OPS_LOG_E(context.GetNodeName(), "Error occurred while convert tilingContext to ifa context.");
    return ge::GRAPH_FAILED;
  }

  if (RunBigKernelTiling(ifaContext, tilingData) == ge::SUCCESS) {
    context.SetTilingKey(ifaContext.tilingKey);
    context.SetBlockDim(ifaContext.blockDim);
  } else {
    return ge::GRAPH_FAILED;
  }

  return IncreFlashAttentionSetTilingData(context, tilingData);
}

ge::graphStatus IFATilingV2::ConvertContext(gert::TilingContext& context,
                                          IncreFlashAttentionContext& ifaContext) {
  OPS_ERR_IF(context.GetNodeName() == nullptr,
             OPS_LOG_E("IncreFlashAttention", "OpName got from TilingContext is null."),
             return ge::GRAPH_FAILED);
  ifaContext.opName = context.GetNodeName();
  ifaContext.platformInfo = context.GetPlatformInfo();
  ifaContext.query.desc = context.GetInputDesc(QUERY_INPUT_INDEX);
  ifaContext.query.shape = context.GetInputShape(QUERY_INPUT_INDEX);
  ifaContext.key.desc = context.GetInputDesc(KEY_INPUT_INDEX);
  ifaContext.key.shape = context.GetInputShape(KEY_INPUT_INDEX);
  OPS_ERR_IF((ifaContext.query.shape == nullptr) || (ifaContext.key.shape == nullptr),
             OPS_LOG_E(context.GetNodeName(), "Shape of query or shape of key is null."),
             return ge::GRAPH_FAILED);
  auto batchOfQuery = ifaContext.query.shape->GetStorageShape().GetDim(0);
  auto batchOfKey = ifaContext.key.shape->GetStorageShape().GetDim(0);
  if (batchOfQuery != batchOfKey) {
    ifaContext.kCache.resize(batchOfQuery);
    ifaContext.vCache.resize(batchOfQuery);
    for (int64_t size = 0; size < batchOfQuery; ++size) {
      ifaContext.kCache[size] = const_cast<gert::StorageShape *>(context.GetDynamicInputShape(KEY_INPUT_INDEX, size));
      ifaContext.vCache[size] = const_cast<gert::StorageShape *>(context.GetDynamicInputShape(VALUE_INPUT_INDEX, size));
    }
  } else {
    ifaContext.kCache.resize(1);
    ifaContext.vCache.resize(1);
    ifaContext.kCache[0] = const_cast<gert::StorageShape *>(context.GetDynamicInputShape(KEY_INPUT_INDEX, 0));
    ifaContext.vCache[0] = const_cast<gert::StorageShape *>(context.GetDynamicInputShape(VALUE_INPUT_INDEX, 0));
  }

  ifaContext.value.desc = context.GetInputDesc(VALUE_INPUT_INDEX);
  ifaContext.value.shape = context.GetInputShape(VALUE_INPUT_INDEX);
  ifaContext.pseShift.desc = context.GetOptionalInputDesc(PSE_SHIFT_INPUT_INDEX);
  ifaContext.pseShift.tensor = context.GetOptionalInputTensor(PSE_SHIFT_INPUT_INDEX);
  ifaContext.attenMask.desc = context.GetOptionalInputDesc(ATTEN_MASK_INPUT_INDEX);
  ifaContext.attenMask.tensor = context.GetOptionalInputTensor(ATTEN_MASK_INPUT_INDEX);
  ifaContext.attenOut.desc = context.GetOutputDesc(OUTPUT_INDEX);
  ifaContext.attenOut.shape = context.GetOutputShape(OUTPUT_INDEX);
  ifaContext.lseOut.desc = context.GetOutputDesc(LSE_OUTPUT_INDEX);
  ifaContext.lseOut.shape = context.GetOutputShape(LSE_OUTPUT_INDEX);

  ifaContext.actualSeqLengths.tensor = context.GetOptionalInputTensor(ACT_SEQ_LEN_INPUT_INDEX);
  ifaContext.deqScale1.tensor = context.GetOptionalInputTensor(DEQUANT_SCALE_1_INPUT_INDEX);
  ifaContext.quantScale1.tensor = context.GetOptionalInputTensor(QUANT_SCALE_1_INPUT_INDEX);
  ifaContext.deqScale2.tensor = context.GetOptionalInputTensor(DEQUANT_SCALE_2_INPUT_INDEX);
  ifaContext.quantScale2.tensor = context.GetOptionalInputTensor(QUANT_SCALE_2_INPUT_INDEX);
  ifaContext.quantOffset2.tensor = context.GetOptionalInputTensor(QUANT_OFFSET_2_INPUT_INDEX);
  ifaContext.deqScale1.desc = context.GetOptionalInputDesc(DEQUANT_SCALE_1_INPUT_INDEX);
  ifaContext.quantScale1.desc = context.GetOptionalInputDesc(QUANT_SCALE_1_INPUT_INDEX);
  ifaContext.deqScale2.desc = context.GetOptionalInputDesc(DEQUANT_SCALE_2_INPUT_INDEX);
  ifaContext.quantScale2.desc = context.GetOptionalInputDesc(QUANT_SCALE_2_INPUT_INDEX);
  ifaContext.quantOffset2.desc = context.GetOptionalInputDesc(QUANT_OFFSET_2_INPUT_INDEX);
  ifaContext.antiquantScale.tensor = context.GetOptionalInputTensor(ANTIQUANT_SCALE_INPUT_INDEX);
  ifaContext.antiquantOffset.tensor = context.GetOptionalInputTensor(ANTIQUANT_OFFSET_INPUT_INDEX);
  ifaContext.antiquantScale.desc = context.GetOptionalInputDesc(ANTIQUANT_SCALE_INPUT_INDEX);
  ifaContext.antiquantOffset.desc = context.GetOptionalInputDesc(ANTIQUANT_OFFSET_INPUT_INDEX);
  ifaContext.blockTable.tensor = context.GetOptionalInputTensor(BLOCK_TABLE_INPUT_INDEX);
  ifaContext.kvPaddingSize.tensor = context.GetOptionalInputTensor(KV_PADDING_SIZE_INPUT_INDEX);

  auto attrs = context.GetAttrs();
  OPS_ERR_IF(attrs == nullptr, OPS_LOG_E(context.GetNodeName(), "Attrs got from ge is null."),
             return ge::GRAPH_FAILED);

  ifaContext.numHeads = attrs->GetAttrPointer<uint32_t>(NUM_HEADS_ATTR_INDEX);
  ifaContext.scaleValue = attrs->GetAttrPointer<float>(SCALE_VALUE_ATTR_INDEX);
  ifaContext.layOut = attrs->GetStr(LAYOUT_ATTR_INDEX);
  ifaContext.kvHeadNums = attrs->GetAttrPointer<uint32_t>(KV_NUM_HEADS_ATTR_INDEX);
  ifaContext.blockSize = attrs->GetAttrPointer<uint32_t>(BLOCK_SIZE_ATTR_INDEX);
  ifaContext.innerPrecise = attrs->GetAttrPointer<uint32_t>(INNER_PRECISE_ATTR_INDEX);

  OPS_ERR_IF(context.GetWorkspaceSizes(1) == nullptr,
             OPS_REPORT_VECTOR_INNER_ERR(context.GetNodeName(), "WorkSpaceSize got from ge is null."),
             return ge::GRAPH_FAILED);
  ifaContext.workSpaces = context.GetWorkspaceSizes(1);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::RunBigKernelTiling(IncreFlashAttentionContext& context,
                                              IncreFlashAttentionTilingDataV2& tilingData,
                                              bool isWorkspace) {
  this->context_ = &context;
  this->tilingData_ = &tilingData.tilingBase;
  this->isWorkspace_ = isWorkspace;

  if ((GetNpuInfo() != ge::GRAPH_SUCCESS) || (PreProcess() != ge::GRAPH_SUCCESS) ||
      (ZeroTensorProcess() != ge::GRAPH_SUCCESS) || (Split() != ge::GRAPH_SUCCESS) ||
      (FillTiling() != ge::GRAPH_SUCCESS) || (GenTilingKey() != ge::GRAPH_SUCCESS) ||
      (CalcWorkSpace() != ge::GRAPH_SUCCESS) || (CalcBlockDim() != ge::GRAPH_SUCCESS)) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus IFATilingV2::IncreFlashAttentionSetTilingData(gert::TilingContext& context,
                                                            IncreFlashAttentionTilingDataV2& tilingData) {
  OPS_ERR_IF(context.GetRawTilingData() == nullptr,
             OPS_REPORT_VECTOR_INNER_ERR(context.GetNodeName(), "RawTilingData got from ge context is null."),
             return GRAPH_FAILED);
  tilingData.SaveToBuffer(context.GetRawTilingData()->GetData(), context.GetRawTilingData()->GetCapacity());
  context.GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

  return ge::GRAPH_SUCCESS;
}

#ifdef ASCEND_OPTILING_UT
// ut 测试框架通过算子名查找对应的tiling函数，
// 注册"IncreFlashAttentionNew" 作为算子名，模板归一后删除
static ge::graphStatus TilingIncreFlashAttentionNew(gert::TilingContext* context) {
  IFATilingV2 flash_tiling;
  OPS_ERR_IF(context == nullptr, OPS_REPORT_VECTOR_INNER_ERR("IncreFlashAttention", "Context is nullptr."),
             return ge::GRAPH_FAILED);
  return flash_tiling.DoTiling(*context);
}

static ge::graphStatus TilingPrepareForIncreFlashAttentionNew(gert::TilingParseContext* context) {
  return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(IncreFlashAttentionNew)
    .Tiling(TilingIncreFlashAttentionNew)
    .TilingParse<IncreFlashAttentionCompileInfo>(TilingPrepareForIncreFlashAttentionNew)
    .TilingInputsDataDependency({5});

#endif // ASCEND_OPTILING_UT

}  // namespace optiling