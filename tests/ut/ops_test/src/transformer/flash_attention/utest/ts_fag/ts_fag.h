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
 * \file ts_fag.h
 * \brief FlashAttentionScoreGrad UTest 基类定义.
 */

#include "ts_fa.h"
#include "fag_case.h"

using FagCase = ascendc::op::test::fag::FagCase;

class Ts_Fag : public Ts<FagCase> {};
class Ts_Fag_Ascend910B1 : public Ts_Ascend910B1<FagCase> {};
class Ts_Fag_Ascend910B2 : public Ts_Ascend910B2<FagCase> {};
class Ts_Fag_Ascend910B3 : public Ts_Ascend910B3<FagCase> {};

class Ts_Fag_WithParam : public Ts_WithParam<FagCase> {};
class Ts_Fag_WithParam_Ascend910B1 : public Ts_WithParam_Ascend910B1<FagCase> {};
class Ts_Fag_WithParam_Ascend910B2 : public Ts_WithParam_Ascend910B2<FagCase> {};
class Ts_Fag_WithParam_Ascend910B3 : public Ts_WithParam_Ascend910B3<FagCase> {};
