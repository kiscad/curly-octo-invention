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
 * \file ts_fia_tc.cpp
 * \brief FusedInferAttentionScore用例.
 */

#include "ts_fia.h"

TEST_F(Ts_Fia_Ascend910B1, case_001) {
  FiaCase cs;
  cs.param.b = 1;
  cs.param.n = 20;
  cs.param.s = 1024;
  cs.param.d = 128;
  cs.param.layout = "BNSD";
  cs.param.numHeads = 20;
  cs.fia.exp.tilingKey = 11000000000100000;  // expected tiling key
  cs.fia.exp.tilingBlockDim = 24;            // expected block dim
  cs.fia.ctr.runTiling = true;
  cs.fia.ctr.runKernel = false;
  ASSERT_TRUE(cs.Init());
  ASSERT_TRUE(cs.Run());
}
