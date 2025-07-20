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
#include "aclnn_detect_matmul.h"

#include <array>
#include <map>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "matmul_stress_detect.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/transdata.h"
#include "aclnn_kernels/transpose.h"
#include "cube_util.h"
#include "matmul_util.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "op_api_def.h"


using namespace std;
using namespace op;

static const int64_t DIMS_TWO = 2;
static const int64_t M_DIM_SELF_IDX = 0;
static const int64_t K_DIM_SELF_IDX = 1;
static const int64_t N_DIM_SELF_IDX = 1;

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16,
                                                                       DataType::DT_BF16};
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_WITHOUT_BF16 = {DataType::DT_FLOAT,
                                                                                    DataType::DT_FLOAT16};

static inline bool CheckMathType(const aclTensor *self, const aclTensor *mat2, int8_t cubeMathType) {
  bool selfFloat = self->GetDataType() == DataType::DT_FLOAT;
  bool mat2Float = mat2->GetDataType() == DataType::DT_FLOAT;
  auto promoteType = (selfFloat || mat2Float) ? DataType::DT_FLOAT : DataType::DT_FLOAT16;
  return CheckCubeMathTypeForMm(promoteType, cubeMathType);
}

static inline bool CheckNotNull(const aclTensor *self, const aclTensor *mat2, const aclTensor *out) {
  OP_CHECK_NULL(self, return false);
  OP_CHECK_NULL(mat2, return false);
  OP_CHECK_NULL(out, return false);
  return true;
}

static inline bool CheckSocVersionIsSupportBf16(void) {
  return GetCurrentPlatformInfo().GetSocVersion() >= SocVersion::ASCEND910B &&
         GetCurrentPlatformInfo().GetSocVersion() <= SocVersion::ASCEND910E;
}

static bool CheckDtypeValid(const aclTensor *self, const aclTensor *mat2, const aclTensor *bias,
                            const aclTensor *out, int8_t cubeMathType) {
  bool bf16flag = CheckSocVersionIsSupportBf16();
  if (bf16flag) {
    OP_CHECK_DTYPE_NOT_SUPPORT(self, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(mat2, DTYPE_SUPPORT_LIST, return false);
    if (bias != nullptr) {
      OP_CHECK_DTYPE_NOT_SUPPORT(bias, DTYPE_SUPPORT_LIST, return false);
    }
  } else {
    OP_CHECK_DTYPE_NOT_SUPPORT(self, DTYPE_SUPPORT_LIST_WITHOUT_BF16, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(mat2, DTYPE_SUPPORT_LIST_WITHOUT_BF16, return false);
    if (bias != nullptr) {
      OP_CHECK_DTYPE_NOT_SUPPORT(bias, DTYPE_SUPPORT_LIST_WITHOUT_BF16, return false);
    }
  }

  auto socVersion = GetCurrentPlatformInfo().GetSocVersion();
  if (!bf16flag && (self->GetDataType() == op::DataType::DT_BF16 ||
                    mat2->GetDataType() == op::DataType::DT_BF16)) {
      OP_LOGE(ACLNN_ERR_PARAM_INVALID,
              "Bfloat16 is unsupported by the current SOC version [%s], now self is %s, mat2 is %s",
              op::ToString(socVersion).GetString(),
              op::ToString(self->GetDataType()).GetString(),
              op::ToString(mat2->GetDataType()).GetString());
      return false;
  }
  if (out != nullptr && cubeMathType == KEEP_DTYPE && out->GetDataType() == op::DataType::DT_FLOAT16 &&
      self->GetDataType() == op::DataType::DT_FLOAT) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "Input tensor's dtype[DT_FLOAT] should be same with output's dtype[DT_FLOAT16].");
    return false;
  }
  // self和mat2的dtype不相等时，会做promote处理
  bool dtype_match = self->GetDataType() == mat2->GetDataType();
  if (!dtype_match) {
    OP_LOGW("Self's dtype [%s] and mat2's dtype [%s] are not equal. Promotion of Data Type will be applied",
            op::ToString(self->GetDataType()).GetString(), op::ToString(mat2->GetDataType()).GetString());
  }
  return true;
}

static void UpdateCubeMathType(const aclTensor *self, const aclTensor *mat2, const aclTensor *out,
                               int8_t &cubeMathType) {
  if (self->GetDataType() == op::DataType::DT_FLOAT16 && out->GetDataType() == op::DataType::DT_FLOAT) {
    bool ndNdNd = (self->GetStorageFormat() == op::Format::FORMAT_ND &&
                   mat2->GetStorageFormat() == op::Format::FORMAT_ND &&
                   out->GetStorageFormat() == op::Format::FORMAT_ND);
    bool nzNzNz = (self->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ &&
                   mat2->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ &&
                   out->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ);
    if (ndNdNd || nzNzNz) {
      OP_LOGI("Set cubeMathType for fp16 in fp32 out: %d, ori: %d", FP16FP32_KEEP_DTYPE, cubeMathType);
      cubeMathType = FP16FP32_KEEP_DTYPE;
    }
  }
}

inline static bool CheckOutputDtypeValid(const aclTensor *self, const aclTensor *mat2, const aclTensor *out) {
  if (self->GetDataType() == op::DataType::DT_FLOAT16 && out->GetDataType() == op::DataType::DT_FLOAT) {
    bool ndNdNd = (self->GetStorageFormat() == op::Format::FORMAT_ND &&
                   mat2->GetStorageFormat() == op::Format::FORMAT_ND &&
                   out->GetStorageFormat() == op::Format::FORMAT_ND);
    bool nzNzNz = (self->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ &&
                   mat2->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ &&
                   out->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ);
    if (!ndNdNd && !nzNzNz) {
      // fp16 in fp32 out that is split k template, not precision-advanced now
      OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Split k only support ndnd_nd or nznz_nz.");
      return false;
    }
  } else {
    OP_CHECK_DTYPE_NOT_MATCH(self, out->GetDataType(), return false);
  }
  return true;
}

static bool CheckShapeValid(const aclTensor *self, const aclTensor *mat2) {
  OP_CHECK_WRONG_DIMENSION(self, DIMS_TWO, return false);
  OP_CHECK_WRONG_DIMENSION(mat2, DIMS_TWO, return false);
  op::Shape selfShape = self->GetViewShape();
  op::Shape mat2Shape = mat2->GetViewShape();
  int64_t selfKDim = selfShape.GetDim(1);
  int64_t mat2KDim = mat2Shape.GetDim(0);
  if (selfKDim != mat2KDim) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The k-axis of the two inputs are different.");
    return false;
  }
  return true;
}

static bool CheckOutputShapeValid(const aclTensor *self, const aclTensor *mat2, const aclTensor *out) {
  OP_CHECK_WRONG_DIMENSION(out, DIMS_TWO, return false);
  op::Shape selfShape = self->GetViewShape();
  op::Shape mat2Shape = mat2->GetViewShape();
  op::Shape outShape = out->GetViewShape();
  if (outShape[0] != selfShape[0] || outShape[1] != mat2Shape[1]) {
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "output's shape is not match input, "
            "out_m[%ld] must be same with self_m[%ld], out_n[%ld] must be same with mat2_n[%ld].",
            outShape[0], selfShape[0], outShape[1], mat2Shape[1]);
    return false;
  }
  return true;
}

inline static aclnnStatus CheckParam(const aclTensor *self, const aclTensor *mat2, const aclTensor *out,
                                     int8_t cubeMathType) {
  // 1. 检查参数是否为空指针
  CHECK_RET(CheckNotNull(self, mat2, out), ACLNN_ERR_PARAM_NULLPTR);
  // 2. 检查输入的数据类型是否在API支持的数据类型范围之内，需要根据api定义校验
  CHECK_RET(CheckDtypeValid(self, mat2, nullptr, out, cubeMathType), ACLNN_ERR_PARAM_INVALID);

  CHECK_RET(CheckOutputDtypeValid(self, mat2, out), ACLNN_ERR_PARAM_INVALID);
  // 4. 检查Shape是否支持
  CHECK_RET(CheckShapeValid(self, mat2), ACLNN_ERR_PARAM_INVALID);

  // 5. 检查OutputShape是否支持
  CHECK_RET(CheckOutputShapeValid(self, mat2, out), ACLNN_ERR_PARAM_INVALID);

  // 6. 检查cubeMathType
  CHECK_RET(CheckMathType(self, mat2, cubeMathType), ACLNN_ERR_PARAM_INVALID);
  return ACLNN_SUCCESS;
}

static MmOpInfo GetMatmulOpInfo(const aclTensor *self, const aclTensor *mat2, int8_t cubeMathType) {
  // 获取m、k、n轴的大小
  op::Shape selfShape = self->GetViewShape();
  op::Shape mat2Shape = mat2->GetViewShape();
  int64_t mDim = selfShape.GetDim(M_DIM_SELF_IDX);
  int64_t kDim = selfShape.GetDim(K_DIM_SELF_IDX);
  int64_t nDim = mat2Shape.GetDim(N_DIM_SELF_IDX);

  // Dtype和Format初始化
  MmOpInfo mmOpInfo;
  mmOpInfo.ori_info.self_dtype = self->GetDataType();
  mmOpInfo.ori_info.self_format = op::Format::FORMAT_ND;
  mmOpInfo.ori_info.mat2_dtype = mat2->GetDataType();
  mmOpInfo.ori_info.mat2_format = op::Format::FORMAT_ND;
  mmOpInfo.ori_info.output_dtype = self->GetDataType();
  if (cubeMathType == FP16FP32_KEEP_DTYPE) {
    mmOpInfo.ori_info.output_dtype = DataType::DT_FLOAT;
  }
  mmOpInfo.ori_info.output_format = op::Format::FORMAT_ND;

  mmOpInfo.shapeInfo.kDim = kDim;
  mmOpInfo.shapeInfo.nDim = nDim;
  mmOpInfo.shapeInfo.mDim = mDim;
  mmOpInfo.shapeInfo.transposeX1 = false;
  mmOpInfo.shapeInfo.transposeX2 = false;

  mmOpInfo.support_info = mmOpInfo.ori_info;

  bool inputFp32Flag =
      mmOpInfo.support_info.self_dtype == DataType::DT_FLOAT && mmOpInfo.support_info.mat2_dtype == DataType::DT_FLOAT;
  // 如果允许降精度处理， 则开启HF32模式（0x40），否则采用默认模式; 后续此字段配置需要按照字段表进行配置
  mmOpInfo.opImplModeEnum =
      (inputFp32Flag && ((cubeMathType == ALLOW_FP32_DOWN_PRECISION) || (cubeMathType == USE_HF32))) ? 0x40 : 0x1;
  mmOpInfo.enableHf32 = inputFp32Flag && ((cubeMathType == ALLOW_FP32_DOWN_PRECISION) || (cubeMathType == USE_HF32));
  OP_LOGD("opImplModeEnum=%ld, enableHf32=%d, cubeMathType=%d, inputFp32Flag= %d", mmOpInfo.opImplModeEnum,
          mmOpInfo.enableHf32, cubeMathType, inputFp32Flag);
  GetMmInfo(mmOpInfo);
  return mmOpInfo;
}

static const aclTensor *GetMatMulOp(const aclTensor *x1, const aclTensor *x2, const aclTensor *bias, MmOpInfo &mmOpInfo,
                             const bool transposeX1, const bool transposeX2, const bool offsetX,
                             const bool enableHf32, const int64_t opImplModeEnum, aclOpExecutor *executor) {
    const aclTensor *mmOut = l0op::DetectMatMulNd(x1, x2, bias, transposeX1, transposeX2, offsetX, enableHf32, executor);
    return mmOut;
}

static inline bool ContiguousAndCast(const aclTensor *&contiguousInput, const aclTensor *&castOut, bool &transposeFlag,
                                     op::DataType dtype, aclOpExecutor *executor) {
  auto contiguousOut = contiguousInput;
  if (IsTransposeLastTwoDims(contiguousInput)) {
    contiguousOut = executor->CreateView(contiguousInput, SwapLastTwoDimValue(contiguousInput->GetViewShape()),
                                         contiguousInput->GetViewOffset());
    transposeFlag = true;
  } else {
    contiguousOut = l0op::Contiguous(contiguousInput, executor);
  }
  CHECK_RET(contiguousOut != nullptr, false);

  // cast
  castOut = l0op::Cast(contiguousOut, dtype, executor);
  CHECK_RET(castOut != nullptr, false);
  return true;
}

/*
计算MatMul的workSize， 内涵MatMul算子的构图流程
*/
const aclTensor *ExecMmOpWithBiasStressDetect(const aclTensor *self, const aclTensor *mat2, const aclTensor *bias,
                                                     int8_t cubeMathType, aclOpExecutor *executor) {
  /*
                self            mat2
                 |               |
            contiguous       contiguous
                 |               |
               cast             cast
                 |               |
                pad             pad
                 |               |
              transpose      transpose
                 |               |
              transdata      transdata
                  \              /
                      matmul_op
                          |
                      transdata
                          |
                        cast
                          |
                       output
*/
  CHECK_RET(self != nullptr, nullptr);
  CHECK_RET(mat2 != nullptr, nullptr);
  CHECK_RET(CheckDtypeValid(self, mat2, bias, nullptr, cubeMathType), nullptr);
  CHECK_RET(CheckShapeValid(self, mat2), nullptr);
  CHECK_RET(CheckMathType(self, mat2, cubeMathType), nullptr);

  // 内部只处理ND格式，reformat，全部转成ND
  self = l0op::ReFormat(self, op::Format::FORMAT_ND);
  CHECK_RET(self != nullptr, nullptr);

  if (mat2->GetStorageFormat() != op::Format::FORMAT_FRACTAL_NZ) {
    mat2 = l0op::ReFormat(mat2, op::Format::FORMAT_ND);
    CHECK_RET(mat2 != nullptr, nullptr);
  }

  // 解析当前规格matmulop支持的dtype、format能力
  MmOpInfo mmOpInfo = GetMatmulOpInfo(self, mat2, cubeMathType);

  // 左输入非连续转连续
  auto selfCastOut = self;
  bool selfCastRes =
      ContiguousAndCast(self, selfCastOut, mmOpInfo.shapeInfo.transposeX1, mmOpInfo.support_info.self_dtype, executor);
  CHECK_RET(selfCastRes, nullptr);

  // 右输入非连续转连续
  auto mat2CastOut = mat2;
  auto mat2StorageShape = mat2->GetStorageShape();
  bool mat2CastRes =
      ContiguousAndCast(mat2, mat2CastOut, mmOpInfo.shapeInfo.transposeX2, mmOpInfo.support_info.mat2_dtype, executor);
  CHECK_RET(mat2CastRes, nullptr);
  if (mat2->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ) {
    aclTensor *mat2ShapeSet = const_cast<aclTensor *>(mat2CastOut);
    mat2ShapeSet->SetStorageShape(mat2StorageShape);
  }

  // bias非连续转连续以及转换dtype
  auto contiguousBias = bias;
  if (contiguousBias != nullptr) {
    contiguousBias = ContiguousBias(self, bias, executor);
    CHECK_RET(contiguousBias != nullptr, nullptr);
  }

  auto selfReshapeOutput = selfCastOut;
  auto mat2ReshapeOutput = mat2CastOut;

  auto selfTransdataOut = l0op::TransData(selfReshapeOutput, mmOpInfo.support_info.self_format, 0, executor);
  CHECK_RET(selfTransdataOut != nullptr, nullptr);
  auto mat2TransdataOut = l0op::TransData(mat2ReshapeOutput, mmOpInfo.support_info.mat2_format, 0, executor);
  CHECK_RET(mat2TransdataOut != nullptr, nullptr);

  const aclTensor *mmOut =
        GetMatMulOp(selfTransdataOut, mat2TransdataOut, contiguousBias, mmOpInfo, mmOpInfo.shapeInfo.transposeX1,
                    mmOpInfo.shapeInfo.transposeX2, 0, mmOpInfo.enableHf32, mmOpInfo.opImplModeEnum, executor);
  CHECK_RET(mmOut != nullptr, nullptr);

  auto mmTransdataOut = l0op::TransData(mmOut, mmOpInfo.ori_info.output_format, 0, executor);
  CHECK_RET(mmTransdataOut != nullptr, nullptr);

  // output cast
  auto castOut = l0op::Cast(mmTransdataOut, mmOpInfo.ori_info.output_dtype, executor);
  CHECK_RET(castOut != nullptr, nullptr);

  return castOut;
}

const aclTensor *ExecMmOpStressDetect(const aclTensor *self, const aclTensor *mat2, int8_t cubeMathType, aclOpExecutor *executor) {
  return ExecMmOpWithBiasStressDetect(self, mat2, nullptr, cubeMathType, executor);
}

aclnnStatus aclnnDetectMatMulNdGetWorkspaceSize(const aclTensor *self, const aclTensor *mat2, aclTensor *out,
                                                    int8_t cubeMathType, size_t *workspaceSize,
                                                    aclOpExecutor **executor) {
  L2_DFX_PHASE_1(aclnnDetectMatMulNd, DFX_IN(self, mat2, cubeMathType), DFX_OUT(out));
  // 固定写法，创建OpExecutor
  auto unique_executor = CREATE_EXECUTOR();
  CHECK_RET(unique_executor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

  // 入参检查
  auto ret = CheckParam(self, mat2, out, cubeMathType);
  CHECK_RET(ret == ACLNN_SUCCESS, ret);

  // mm/bmm
  UpdateCubeMathType(self, mat2, out, cubeMathType);
  auto matmulOut = ExecMmOpStressDetect(self, mat2, cubeMathType, unique_executor.get());
  CHECK_RET(matmulOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

  if (matmulOut->IsEmpty()) {
    // 当输出为空tensor的场景，空tensor处理
    *workspaceSize = 0;
    unique_executor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
  }

  auto viewCopyResult = l0op::ViewCopy(matmulOut, out, unique_executor.get());
  CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

  // 获取workspace
  *workspaceSize = unique_executor->GetWorkspaceSize();
  unique_executor.ReleaseTo(executor);

  return ACLNN_SUCCESS;
}

aclnnStatus aclnnDetectMatMulNd(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream) {
  L2_DFX_PHASE_2(aclnnDetectMatMulNd);
  // 固定写法，调用框架能力，完成计算
  return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
