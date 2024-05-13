/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ts_fa.h
 * \brief FlashAttentionScore / FlashAttentionScoreGrad UTest 相关基类定义.
 */

#pragma once

#include "tests/utest/ts.h"
#include "fa_case.h"
#include "aclnn_fa_case.h"

using FaParam = ascendc::op::test::fa::FaParam;
using PseShapeType = ascendc::op::test::fa::FaParam::PseShapeType;
using DropMaskShapeType = ascendc::op::test::fa::FaParam::DropMaskShapeType;
using PaddingMaskShapeType = ascendc::op::test::fa::FaParam::PaddingMaskShapeType;
using AttenMaskShapeType = ascendc::op::test::fa::FaParam::AttenMaskShapeType;
using PrefixShapeType = ascendc::op::test::fa::FaParam::PrefixShapeType;
using LayoutType = ascendc::op::test::fa::FaParam::LayoutType;
using FaCase = ascendc::op::test::fa::FaCase;
using AclnnFaCase = ascendc::op::test::fa::AclnnFaCase;
using AclnnFaParam = ascendc::op::test::fa::AclnnFaParam;

class Ts_Fa : public Ts<FaCase> {};
class Ts_Fa_Ascend910B1 : public Ts_Ascend910B1<FaCase> {};
class Ts_Fa_Ascend910B2 : public Ts_Ascend910B2<FaCase> {};
class Ts_Fa_Ascend910B3 : public Ts_Ascend910B3<FaCase> {};

class Ts_Fa_WithParam : public Ts_WithParam<FaCase> {};
class Ts_Fa_WithParam_Ascend910B1 : public Ts_WithParam_Ascend910B1<FaCase> {};
class Ts_Fa_WithParam_Ascend910B2 : public Ts_WithParam_Ascend910B2<FaCase> {};
class Ts_Fa_WithParam_Ascend910B3 : public Ts_WithParam_Ascend910B3<FaCase> {};

class Ts_Fa_Aclnn_WithParam : public Ts_WithParam<AclnnFaCase> {};
class Ts_Fa_Aclnn_WithParam_Ascend910B1 : public Ts_WithParam_Ascend910B1<AclnnFaCase> {};
class Ts_Fa_Aclnn_WithParam_Ascend910B2 : public Ts_WithParam_Ascend910B2<AclnnFaCase> {};
class Ts_Fa_Aclnn_WithParam_Ascend910B3 : public Ts_WithParam_Ascend910B3<AclnnFaCase> {};
