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
 * \file ts_ifa.h
 * \brief IncreFlashAttention UTest 相关基类定义.
 */

#include "tests/utest/ts.h"
#include "ifa_case.h"

using IfaCase = ops::adv::tests::ifa::IfaCase;
using AntiQuantShapeType = IfaCase::AntiQuantShapeType;
using QuantShapeType = IfaCase::QuantShapeType;
using AttenMaskShapeType = IfaCase::AttenMaskShapeType;
using PseShiftShapeType = IfaCase::PseShiftShapeType;

class Ts_Ifa : public Ts<IfaCase> {};
class Ts_Ifa_Ascend910B2 : public Ts_Ascend910B2<IfaCase> {};
class Ts_Ifa_Ascend310P3 : public Ts_Ascend310P3<IfaCase> {};

class Ts_Ifa_WithParam : public Ts_WithParam<IfaCase> {};
class Ts_Ifa_WithParam_Ascend910B2 : public Ts_WithParam_Ascend910B2<IfaCase> {};
class Ts_Ifa_WithParam_Ascend310P3 : public Ts_WithParam_Ascend310P3<IfaCase> {};
