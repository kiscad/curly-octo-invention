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
 * \file ts_pfa.h
 * \brief PromptFlashAttention UTest 相关基类定义.
 */

#include "tests/utest/ts.h"
#include "pfa_case.h"

using PfaCase = ops::adv::tests::pfa::PfaCase;

class Ts_Pfa : public Ts<PfaCase> {};
class Ts_Pfa_Ascend910B2 : public Ts_Ascend910B2<PfaCase> {};
class Ts_Pfa_Ascend310P3 : public Ts_Ascend310P3<PfaCase> {};

class Ts_Pfa_WithParam : public Ts_WithParam<PfaCase> {};
class Ts_Pfa_WithParam_Ascend910B2 : public Ts_WithParam_Ascend910B2<PfaCase> {};
class Ts_Pfa_WithParam_Ascend310P3 : public Ts_WithParam_Ascend310P3<PfaCase> {};

