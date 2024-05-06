/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 *
 * ascendc_ops is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *
 * http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

/*!
 * \file ts_fa.h
 * \brief FlashAttentionScore / FlashAttentionScoreGrad UTest 相关基类定义.
 */

#pragma once

#include "tests/utest/ts.h"
#include "fa_case.h"

using FaParam = ascendc::op::test::fa::FaParam;
using PseShapeType = ascendc::op::test::fa::FaParam::PseShapeType;
using DropMaskShapeType = ascendc::op::test::fa::FaParam::DropMaskShapeType;
using PaddingMaskShapeType = ascendc::op::test::fa::FaParam::PaddingMaskShapeType;
using AttenMaskShapeType = ascendc::op::test::fa::FaParam::AttenMaskShapeType;
using PrefixShapeType = ascendc::op::test::fa::FaParam::PrefixShapeType;
using LayoutType = ascendc::op::test::fa::FaParam::LayoutType;
using FaCase = ascendc::op::test::fa::FaCase;

class Ts_Fa : public Ts<FaCase> {};
class Ts_Fa_Ascend910B1 : public Ts_Ascend910B1<FaCase> {};
class Ts_Fa_Ascend910B2 : public Ts_Ascend910B2<FaCase> {};
class Ts_Fa_Ascend910B3 : public Ts_Ascend910B3<FaCase> {};

class Ts_Fa_WithParam : public Ts_WithParam<FaCase> {};
class Ts_Fa_WithParam_Ascend910B1 : public Ts_WithParam_Ascend910B1<FaCase> {};
class Ts_Fa_WithParam_Ascend910B2 : public Ts_WithParam_Ascend910B2<FaCase> {};
class Ts_Fa_WithParam_Ascend910B3 : public Ts_WithParam_Ascend910B3<FaCase> {};
