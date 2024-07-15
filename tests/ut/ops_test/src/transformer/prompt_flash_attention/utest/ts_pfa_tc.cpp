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
 * \file ts_pfa_tc.cpp
 * \brief PromptFlashAttention用例.
 */

#include "ts_pfa.h"
class Ts_Pfa_Ascend910B2_Case : public Ts_Pfa_WithParam_Ascend910B2 {};
class Ts_Pfa_Ascend310P3_Case : public Ts_Pfa_WithParam_Ascend310P3 {};


TEST_F(Ts_Pfa_Ascend910B2, case_empty_query) {
  PfaCase cs;
  cs.param.b = 1;
  cs.param.n = 40;
  cs.param.s = 1000;
  cs.param.d = 128;
  cs.param.layout = "BNSD";
  cs.param.numHeads = 40;
  cs.param.scaleValue = 1.0f;
  cs.prompt.exp.success = false;
  ASSERT_TRUE(cs.Init());
  cs.query = Tensor("query", {cs.param.b, cs.param.n, 0, cs.param.d}, "BNSD", cs.param.qDataType, ge::FORMAT_ND);
  ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}