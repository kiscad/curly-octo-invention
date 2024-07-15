/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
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
 * \file ifa_case.h
 * \brief IncreFlashAttention 测试用例.
 */

#pragma once
#include <vector>
#include <cstdint>
#include "graph/types.h"
#include "tests/utils/case.h"
#include "tests/utils/op_info.h"
#include "tests/utils/context.h"
#include "tests/utils/tensor.h"
#include <exe_graph/runtime/tiling_context.h>
#include <register/op_impl_registry.h>

namespace ops::adv::tests::ifa {
class IfaCase : public ops::adv::tests::utils::Case {
  using OpInfo = ops::adv::tests::utils::OpInfo;
  using Context = ops::adv::tests::utils::Context;
  using Tensor = ops::adv::tests::utils::Tensor;
 public:
  enum class PseShiftShapeType {
    NONE,
    B_N_1_S,
    _1_N_1_S,
  };
  enum class AttenMaskShapeType {
    NONE,
    B_N_1_S,
    B_1_S,
  };

  enum class QuantShapeType {
    NONE,
    PER_1,
    POST_1,
    ALL_1,
  };

  enum class AntiQuantShapeType {
    NONE,
    _2_H,
    _2_N_1_D,
    _2_N_D,
  };

  class Param {
   public:
    int64_t b = 0;
    int64_t n = 0;
    int64_t s = 0;
    int64_t d = 0;
    std::string layout = "BSH";
    int64_t numHeads = 1;
    int64_t kvNumHeads = 0;
    float scaleValue = 1.0f;
    int64_t blockSize = 0;
    int64_t innerPrecise = 1;
    ge::DataType qDataType = ge::DataType::DT_FLOAT16;
    ge::DataType kvDataType = ge::DataType::DT_FLOAT16;
    ge::DataType outDataType = ge::DataType::DT_FLOAT16;
    PseShiftShapeType pseShiftType = PseShiftShapeType::NONE;
    AttenMaskShapeType attenMaskType = AttenMaskShapeType::NONE;
    std::vector<int64_t> actualSeqLength = {};
    std::vector<int64_t> blocktable = {};
    QuantShapeType quantType = QuantShapeType::NONE;
    AntiQuantShapeType antiQuantType =AntiQuantShapeType::NONE;
    bool pageAttentionFlag = false;
    bool enbaleKvPaing = false;
    int64_t kvPaddingSize = 0;
    Param();
    Param(int64_t b, int64_t n, int64_t s, int64_t d, std::string layout, int64_t numHeads, int64_t kvNumHeads,
          float scaleValue, int64_t blockSize, int64_t innerPrecise, std::vector<int64_t> actualSeqLength);
  };


  int64_t h;
  Tensor query, key, value, pseShift, attenMask, actualSeqLengths, deqScale1, quantScale1,
      deqScale2, quantScale2, quantOffset2, antiquantScale, antiquantOffset, blocktable, kvPaddingSize, attentionOut;
  OpInfo incre;
  Context increCtx;
  Param param;
  IfaCase();
  IfaCase(const char* name, bool enable, const char* dbgInfo, OpInfo incre, Param param);
  bool Run() override;
  bool InitParam() override;
  bool InitOpInfo() override;
  bool InitCurrentCasePtr() override;
};

}  // namespace ops::adv::tests::ifa

