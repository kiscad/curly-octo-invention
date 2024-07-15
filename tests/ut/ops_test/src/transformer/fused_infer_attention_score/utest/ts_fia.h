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
 * \file ts_fia.h
 * \brief FusedInferAttentionScore UTest 相关基类定义.
 */

#include "tests/utest/ts.h"
#include "fia_case.h"

using FiaCase = ops::adv::tests::fia::FiaCase;
class Ts_Fia : public Ts<FiaCase> {};
class Ts_Fia_Ascend910B1 : public Ts_Ascend910B1<FiaCase> {};
class Ts_Fia_WithParam : public Ts_WithParam<FiaCase> {};
class Ts_Fia_WithParam_Ascend910B1 : public Ts_WithParam_Ascend910B1<FiaCase> {};

