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
 * \file ts_fas.h
 * \brief FlashAttentionScore UTest 基类定义.
 */

#include "ts_fa.h"
#include "fas_case.h"

using FasCase = ascendc::op::test::fas::FasCase;

class Ts_Fas : public Ts<FasCase> {};
class Ts_Fas_Ascend910B1 : public Ts_Ascend910B1<FasCase> {};
class Ts_Fas_Ascend910B2 : public Ts_Ascend910B2<FasCase> {};
class Ts_Fas_Ascend910B3 : public Ts_Ascend910B3<FasCase> {};

class Ts_Fas_WithParam : public Ts_WithParam<FasCase> {};
class Ts_Fas_WithParam_Ascend910B1 : public Ts_WithParam_Ascend910B1<FasCase> {};
class Ts_Fas_WithParam_Ascend910B2 : public Ts_WithParam_Ascend910B2<FasCase> {};
class Ts_Fas_WithParam_Ascend910B3 : public Ts_WithParam_Ascend910B3<FasCase> {};
