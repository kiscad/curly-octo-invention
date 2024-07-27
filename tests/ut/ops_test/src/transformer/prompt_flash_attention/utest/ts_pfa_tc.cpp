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
 * \file ts_pfa_tc.cpp
 * \brief PromptFlashAttention用例.
 */

#include "ts_pfa.h"
class Ts_Pfa_Ascend910B2_Case : public Ts_Pfa_WithParam_Ascend910B2 {};
class Ts_Pfa_Ascend310P3_Case : public Ts_Pfa_WithParam_Ascend310P3 {};
TEST_P(Ts_Pfa_Ascend910B2_Case, general_case) {
//  ASSERT_TRUE(case_->Init());
//  ASSERT_TRUE(case_->Run());
}
TEST_P(Ts_Pfa_Ascend310P3_Case, general_case) {
//  ASSERT_TRUE(case_->Init());
//  ASSERT_TRUE(case_->Run());
}

const auto Tc_Pfa_General_Case = ::testing::Values(
    PfaCase("case_001", true, "",
            OpInfo(ControlInfo(true, false),
                   ExpectInfo(true, ExpectInfo::kInvalidTilingKey, ExpectInfo::kInvalidTilingBlockDim)),
            PfaCase::Param(1, 4, 1024, 128, "BSH", 4, 4, 1.0f, 0, 1, 0, 524288, 0)));

INSTANTIATE_TEST_SUITE_P(Pfa, Ts_Pfa_Ascend910B2_Case, Tc_Pfa_General_Case);
INSTANTIATE_TEST_SUITE_P(Pfa, Ts_Pfa_Ascend310P3_Case, Tc_Pfa_General_Case);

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


TEST_F(Ts_Pfa_Ascend910B2, case_empty_query_bf16) {
  PfaCase cs;
  cs.param.b = 1;
  cs.param.n = 40;
  cs.param.s = 1000;
  cs.param.d = 128;
  cs.param.layout = "BNSD";
  cs.param.numHeads = 40;
  cs.param.scaleValue = 1.0f;
  cs.param.qDataType=ge::DT_BF16;
  cs.prompt.exp.success = false;
  ASSERT_TRUE(cs.Init());
  cs.query = Tensor("query", {cs.param.b, cs.param.n, 0, cs.param.d}, "BNSD", cs.param.qDataType, ge::FORMAT_ND);
  ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
  }


TEST_F(Ts_Pfa_Ascend910B2, prompt_flash_attention_tiling_int8_in_fp16_out) {
    //  PfaCase cs;
    //  cs.param.b = 1;
    //  cs.param.n = 40;
    //  cs.param.s = 1000;
    //  cs.param.d = 128;
    //  cs.param.layout = "BNSD";
    //  cs.param.numHeads = 40;
    //  cs.param.scaleValue = 1.0f;
    //  cs.prompt.exp.success = true;
    //  ASSERT_TRUE(cs.Init());
    //  cs.query = Tensor("query", {cs.param.b, cs.param.n, cs.param.s, cs.param.d}, "BNSD", cs.param.qDataType,
    //  ge::FORMAT_ND); ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}

TEST_F(Ts_Pfa_Ascend910B2, prompt_flash_attention_BNSD_attenMask_sparse_mode4_case0) {
    //  PfaCase cs;
    //  cs.param.b = 1;
    //  cs.param.n = 8;
    //  cs.param.s = 2048;
    //  cs.param.d = 128;
    //  cs.param.layout = "BNSD";
    //  cs.param.numHeads = 8;
    //  cs.param.scaleValue = 1.0f;
    //  cs.prompt.exp.success = true;
    //  ASSERT_TRUE(cs.Init());
    //  cs.query = Tensor("query", {cs.param.b, cs.param.n, cs.param.s, cs.param.d}, "BNSD", cs.param.qDataType,
    //  ge::FORMAT_ND); ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}

TEST_F(Ts_Pfa_Ascend910B2, prompt_flash_attention_BNSD_attenMask_sparse_mode4_case1) {
    //  PfaCase cs;
    //  cs.param.b = 1;
    //  cs.param.n = 12;
    //  cs.param.s = 16384;
    //  cs.param.d = 128;
    //  cs.param.layout = "BNSD";
    //  cs.param.numHeads = 12;
    //  cs.param.scaleValue = 1.0f;
    //  cs.prompt.exp.success = true;
    //  ASSERT_TRUE(cs.Init());
    //  cs.query = Tensor("query", {cs.param.b, cs.param.n, cs.param.s, cs.param.d}, "BNSD", cs.param.qDataType,
    //  ge::FORMAT_ND); ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}

TEST_F(Ts_Pfa_Ascend910B2, prompt_flash_attention_tiling_bf16) {
    //  PfaCase cs;
    //  cs.param.b = 2;
    //  cs.param.n = 1;
    //  cs.param.s = 1024;
    //  cs.param.d = 5120;
    //  cs.param.layout = "BSH";
    //  cs.param.numHeads = 40;
    //  cs.param.scaleValue = 1.0f;
    //  cs.prompt.exp.success = true;
    //  ASSERT_TRUE(cs.Init());
    //  cs.query = Tensor("query", {cs.param.b, cs.param.s, cs.param.n * cs.param.d}, "BSH", cs.param.qDataType,
    //  ge::FORMAT_ND); ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}

TEST_F(Ts_Pfa_Ascend910B2, prompt_flash_attention_tiling_3) {
    //  PfaCase cs;
    //  cs.param.b = 2;
    //  cs.param.n = 2;
    //  cs.param.s = 1024;
    //  cs.param.d = 5120;
    //  cs.param.layout = "BSH";
    //  cs.param.numHeads = 40;
    //  cs.param.scaleValue = 1.0f;
    //  cs.prompt.exp.success = true;
    //  ASSERT_TRUE(cs.Init());
    //  cs.query = Tensor("query", {cs.param.b, cs.param.s, cs.param.n * cs.param.d}, "BSH", cs.param.qDataType,
    //  ge::FORMAT_ND); ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}

TEST_F(Ts_Pfa_Ascend910B2, prompt_flash_attention_tiling_int8_in_int8_out) {
    //  PfaCase cs;
    //  cs.param.b = 2;
    //  cs.param.n = 40;
    //  cs.param.s = 1000;
    //  cs.param.d = 128;
    //  cs.param.layout = "BNSD";
    //  cs.param.numHeads = 40;
    //  cs.param.scaleValue = 1.0f;
    //  cs.prompt.exp.success = true;
    //  ASSERT_TRUE(cs.Init());
    //  cs.query = Tensor("query", {cs.param.b, cs.param.n, cs.param.s, cs.param.d}, "BNSD", cs.param.qDataType,
    //  ge::FORMAT_ND); ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}

TEST_F(Ts_Pfa_Ascend910B2, prompt_flash_attention_tiling_4) {
    //  PfaCase cs;
    //  cs.param.b = 2;
    //  cs.param.n = 2;
    //  cs.param.s = 1000;
    //  cs.param.d = 5120;
    //  cs.param.layout = "BSH";
    //  cs.param.numHeads = 40;
    //  cs.param.scaleValue = 1.0f;
    //  cs.prompt.exp.success = true;
    //  ASSERT_TRUE(cs.Init());
    //  cs.query = Tensor("query", {cs.param.b, cs.param.s, cs.param.n * cs.param.d}, "BSH", cs.param.qDataType,
    //  ge::FORMAT_ND); ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}

TEST_F(Ts_Pfa_Ascend910B2, prompt_flash_attention_tiling_5) {
    //  PfaCase cs;
    //  cs.param.b = 1;
    //  cs.param.n = 40;
    //  cs.param.s = 1024;
    //  cs.param.d = 128;
    //  cs.param.layout = "BNSD";
    //  cs.param.numHeads = 40;
    //  cs.param.scaleValue = 1.0f;
    //  cs.prompt.exp.success = true;
    //  ASSERT_TRUE(cs.Init());
    //  cs.query = Tensor("query", {cs.param.b, cs.param.n, cs.param.s, cs.param.d}, "BNSD", cs.param.qDataType,
    //  ge::FORMAT_ND); ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}

TEST_F(Ts_Pfa_Ascend910B2, prompt_flash_attention_tiling_6) {
  PfaCase cs;
  cs.param.b = 2;
  cs.param.n = 40;
  cs.param.s = 1024;
  cs.param.d = 128;
  cs.param.layout = "NSD";
  cs.param.numHeads = 40;
  cs.param.scaleValue = 1.0f;
  cs.prompt.exp.success = false;
  ASSERT_TRUE(cs.Init());
  cs.query = Tensor("query", {cs.param.n, cs.param.s, cs.param.d}, "NSD", cs.param.qDataType, ge::FORMAT_ND);
  ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}

TEST_F(Ts_Pfa_Ascend910B2, prompt_flash_attention_tiling_7) {
  PfaCase cs;
  cs.param.b = 2;
  cs.param.n = 40;
  cs.param.s = 1024;
  cs.param.d = 128;
  cs.param.layout = "SH";
  cs.param.numHeads = 40;
  cs.param.scaleValue = 1.0f;
  cs.prompt.exp.success = false;
  ASSERT_TRUE(cs.Init());
  cs.query = Tensor("query", {256, 5120}, "SH", cs.param.qDataType, ge::FORMAT_ND);
  ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}


  TEST_F(Ts_Pfa_Ascend910B2, case_empty_key) {
  PfaCase cs;
  cs.param.b = 1;
  cs.param.n = 40;
  cs.param.s = 100;
  cs.param.d = 128;
  cs.param.layout = "BNSD";
  cs.param.numHeads = 40;
  cs.param.scaleValue = 1.0f;
  cs.param.qDataType=ge::DataType::DT_BF16;
  cs.prompt.exp.success = true;
  ASSERT_TRUE(cs.Init());
  cs.key = Tensor("key", {cs.param.b, cs.param.n, 0, cs.param.d}, "BNSD", cs.param.kvDataType, ge::FORMAT_ND);
  cs.value = Tensor("value", {cs.param.b, cs.param.n, 0, cs.param.d}, "BNSD", cs.param.kvDataType, ge::FORMAT_ND);
  ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
  }

  TEST_F(Ts_Pfa_Ascend910B2, case_invalid_quant_1) {
    //  PfaCase cs;
    //  cs.param.b = 1;
    //  cs.param.n = 40;
    //  cs.param.s = 1000;
    //  cs.param.d = 128;
    //  cs.param.layout = "BNSD";
    //  cs.param.qDataType = ge::DT_INT8;
    //  cs.param.kvDataType = ge::DT_INT8;
    //  cs.param.outDataType = ge::DT_INT8;
    //  cs.param.attenMaskType = AttenMaskShapeType::B_N_1_S;
    //  cs.param.quantType = QuantShapeType::ALL_1;
    //  cs.param.actualSeqLength = {1000};
    //  cs.param.numHeads = 40;
    //  cs.prompt.exp.success = true;
    //  ASSERT_TRUE(cs.Init());
    //  ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}

  TEST_F(Ts_Pfa_Ascend910B2, case_invalid_atten_mask_1) {
  PfaCase cs;
  cs.param.b = 1;
  cs.param.n = 40;
  cs.param.s = 1000;
  cs.param.d = 128;
  cs.param.layout = "BNSD";
  cs.param.attenMaskType = AttenMaskShapeType::B_N_1_S;
  cs.param.actualSeqLength = {1000};
  cs.param.numHeads = 40;
  cs.prompt.exp.success = false;
  ASSERT_TRUE(cs.Init());
  cs.attenMask= Tensor("attenMask", {2,40,1,1000}, "BNSD", ge::DT_FLOAT16, ge::FORMAT_ND);
  ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}

TEST_F(Ts_Pfa_Ascend910B2, case_invalid_hd) {
  PfaCase cs;
  cs.param.b = 4;
  cs.param.n = 11;
  cs.param.s = 2014;
  cs.param.d = 128;
  cs.param.layout = "BSH";
  cs.param.numHeads = 11;
  cs.param.scaleValue = 1.0f;
  cs.param.attenMaskType = AttenMaskShapeType::B_1_S;
  cs.prompt.exp.success = false;
  ASSERT_TRUE(cs.Init());
  cs.query = Tensor("query", {4, 1, 10}, "BSH", cs.param.qDataType, ge::FORMAT_ND);
  cs.key = Tensor("key", {4, 1, 10}, "BSH", cs.param.qDataType, ge::FORMAT_ND);
  cs.value = Tensor("value", {4, 1, 10}, "BSH", cs.param.qDataType, ge::FORMAT_ND);
  cs.attentionOut = Tensor("attentionOut", {4, 1, 10}, "BSH", cs.param.qDataType, ge::FORMAT_ND);
  ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}


TEST_F(Ts_Pfa_Ascend910B2, case_atten_mask_2) {
    //  PfaCase cs;
    //  cs.param.b = 1;
    //  cs.param.n = 40;
    //  cs.param.s = 1000;
    //  cs.param.d = 128;
    //  cs.param.layout = "BNSD";
    //  cs.param.attenMaskType = AttenMaskShapeType::B_N_1_S;
    //  cs.param.numHeads = 40;
    //  ASSERT_TRUE(cs.Init());
    //  ASSERT_TRUE(cs.Run());
}

TEST_F(Ts_Pfa_Ascend910B2, case_BN_greater_than_core_number) {
    //  PfaCase cs;
    //  cs.param.b = 1;
    //  cs.param.n = 49;
    //  cs.param.s = 1000;
    //  cs.param.d = 128;
    //  cs.param.layout = "BNSD";
    //  cs.param.attenMaskType = AttenMaskShapeType::B_N_1_S;
    //  cs.param.numHeads = 49;
    //  cs.param.kvNumHeads = 1;
    //  ASSERT_TRUE(cs.Init());
    //  ASSERT_TRUE(cs.Run());
}
TEST_F(Ts_Pfa_Ascend910B2, case_quant_1) {
    //  PfaCase cs;
    //  cs.param.b = 1;
    //  cs.param.n = 40;
    //  cs.param.s = 1000;
    //  cs.param.d = 128;
    //  cs.param.layout = "BNSD";
    //  cs.param.outDataType = ge::DT_INT8;
    //  cs.param.attenMaskType = AttenMaskShapeType::B_N_1_S;
    //  cs.param.quantType = QuantShapeType::POST_1;
    //  cs.param.actualSeqLength = {1000};
    //  cs.param.numHeads = 40;
    //  ASSERT_TRUE(cs.Init());
    //  ASSERT_TRUE(cs.Run());
}
TEST_F(Ts_Pfa_Ascend910B2, case_kvAntiQuant_1) {
  PfaCase cs;
  cs.param.b = 1;
  cs.param.n = 40;
  cs.param.s = 1000;
  cs.param.d = 128;
  cs.param.layout = "BNSD";
  cs.param.kvDataType = ge::DT_INT8;
  cs.param.attenMaskType = AttenMaskShapeType::B_N_1_S;
  cs.param.actualSeqLength = {1000};
  cs.param.numHeads = 40;
  cs.prompt.exp.success = false;
  ASSERT_TRUE(cs.Init());
  ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}
TEST_F(Ts_Pfa_Ascend310P3, case_kvAntiQuant_1) {
  PfaCase cs;
  cs.param.b = 1;
  cs.param.n = 40;
  cs.param.s = 1000;
  cs.param.d = 128;
  cs.param.layout = "BNSD";
  cs.param.kvDataType = ge::DT_INT8;
  cs.param.attenMaskType = AttenMaskShapeType::B_N_1_S;
  cs.param.actualSeqLength = {1000};
  cs.param.numHeads = 40;
  cs.prompt.exp.success = false;
  ASSERT_TRUE(cs.Init());
  ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}
TEST_F(Ts_Pfa_Ascend310P3, case_kvAntiQuant_1_01) {
  PfaCase cs;
  cs.param.b = 1;
  cs.param.n = 40;
  cs.param.s = 1000;
  cs.param.d = 128;
  cs.param.layout = "NSD";
  cs.param.kvDataType = ge::DT_INT8;
  cs.param.attenMaskType = AttenMaskShapeType::B_N_1_S;
  cs.param.actualSeqLength = {1000};
  cs.param.numHeads = 40;
  cs.prompt.exp.success = true;
  ASSERT_TRUE(cs.Init());
  cs.query=Tensor("query", {cs.param.b, cs.param.n, 0, cs.param.d}, "NSD", cs.param.qDataType, ge::FORMAT_ND);
  cs.key = Tensor("key", {cs.param.b, cs.param.n, 0, cs.param.d}, "NSD", cs.param.kvDataType, ge::FORMAT_ND);
  cs.value = Tensor("value", {cs.param.b, cs.param.n, 0, cs.param.d}, "NSD", cs.param.kvDataType, ge::FORMAT_ND);
  cs.attentionOut = Tensor("attentionOut", {cs.param.b, cs.param.n, 0, cs.param.d}, "NSD", cs.param.outDataType, ge::FORMAT_ND);
  ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}
TEST_F(Ts_Pfa_Ascend310P3, case_kvAntiQuant_1_02) {
  PfaCase cs;
  cs.param.b = 1;
  cs.param.n = 40;
  cs.param.s = 1000;
  cs.param.d = 128;
  cs.param.layout = "SH";
  cs.param.kvDataType = ge::DT_INT8;
  cs.param.attenMaskType = AttenMaskShapeType::B_N_1_S;
  cs.param.actualSeqLength = {1000};
  cs.param.numHeads = 40;
  cs.prompt.exp.success = true;
  ASSERT_TRUE(cs.Init());
  cs.query=Tensor("query", {cs.param.b, cs.param.n, 0, cs.param.d}, "SH", cs.param.qDataType, ge::FORMAT_ND);
  cs.key = Tensor("key", {cs.param.b, cs.param.n, 0, cs.param.d}, "SH", cs.param.kvDataType, ge::FORMAT_ND);
  cs.value = Tensor("value", {cs.param.b, cs.param.n, 0, cs.param.d}, "SH", cs.param.kvDataType, ge::FORMAT_ND);
  cs.attentionOut = Tensor("attentionOut", {cs.param.b, cs.param.n, 0, cs.param.d}, "SH", cs.param.outDataType, ge::FORMAT_ND);
  ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}

TEST_F(Ts_Pfa_Ascend910B2, case_qunat_kvAntiQuant_1) {
  PfaCase cs;
  cs.param.b = 1;
  cs.param.n = 40;
  cs.param.s = 1000;
  cs.param.d = 128;
  cs.param.layout = "BNSD";
  cs.param.kvDataType = ge::DT_INT8;
  cs.param.outDataType = ge::DT_INT8;
  cs.param.attenMaskType = AttenMaskShapeType::B_N_1_S;
  cs.param.quantType = QuantShapeType::POST_1;
  cs.param.actualSeqLength = {1000};
  cs.param.numHeads = 40;
  cs.prompt.exp.success = false;
  ASSERT_TRUE(cs.Init());
  ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}

TEST_F(Ts_Pfa_Ascend910B2, case_kvAntiQuant_bf16) {
    //  PfaCase cs;
    //  cs.param.b = 5;
    //  cs.param.n = 40;
    //  cs.param.s = 16000;
    //  cs.param.d = 128;
    //  cs.param.layout = "BNSD";
    //  cs.param.qDataType = ge::DT_BF16;
    //  cs.param.kvDataType = ge::DT_INT8;
    //  cs.param.outDataType = ge::DT_INT8;
    //  cs.param.attenMaskType = AttenMaskShapeType::B_N_1_S;
    //  cs.param.quantType = QuantShapeType::POST_1;
    //  cs.param.actualSeqLength = {1000,1000,1000,1000,1000};
    //  cs.param.numHeads = 40;
    //  ASSERT_TRUE(cs.Init());
    //  ASSERT_TRUE(cs.Run());
}

TEST_F(Ts_Pfa_Ascend910B2, case_kvAntiQuant_bf16_01) {
    //  PfaCase cs;
    //  cs.param.b = 1;
    //  cs.param.n = 40;
    //  cs.param.s = 1000;
    //  cs.param.d = 128;
    //  cs.param.layout = "BNSD";
    //  cs.param.qDataType = ge::DT_BF16;
    //  cs.param.kvDataType = ge::DT_INT8;
    //  cs.param.outDataType = ge::DT_INT8;
    //  cs.param.attenMaskType = AttenMaskShapeType::B_N_1_S;
    //  cs.param.quantType = QuantShapeType::POST_1;
    //  cs.param.actualSeqLength = {1000,1000,1000,1000,1000};
    //  cs.param.numHeads = 40;
    //  ASSERT_TRUE(cs.Init());
    //  ASSERT_TRUE(cs.Run());
}


TEST_F(Ts_Pfa_Ascend910B2, case_kvAntiQuant_unflash_splitB_largeS) {
    //  PfaCase cs;
    //  cs.param.b = 96;
    //  cs.param.n = 11;
    //  cs.param.s = 8192;
    //  cs.param.d = 128;
    //  cs.param.layout = "BSH";
    //  cs.param.qDataType = ge::DT_BF16;
    //  cs.param.kvDataType = ge::DT_INT8;
    //  cs.param.outDataType =ge::DT_BF16;
    //  cs.param.attenMaskType = AttenMaskShapeType::B_1_S;
    //  cs.param.numHeads = 11;
    //  cs.param.kvNumHeads=1;
    //  ASSERT_TRUE(cs.Init());
    //  ASSERT_TRUE(cs.Run());
}

TEST_F(Ts_Pfa_Ascend910B2, case_empty_kvPadding) {
    //  PfaCase cs;
    //  cs.param.b = 1;
    //  cs.param.n = 20;
    //  cs.param.s = 4096;
    //  cs.param.d = 16;
    //  cs.param.layout = "BNSD";
    //  cs.param.numHeads = 20;
    //  cs.param.kvNumHeads=2;
    //  cs.param.scaleValue = 1.0f;
    //  cs.param.actualSeqLength = {1};
    //  ASSERT_TRUE(cs.Init());
    //  ASSERT_TRUE(cs.Run());
}

TEST_F(Ts_Pfa_Ascend310P3, case_empty_kvPadding) {
    //  PfaCase cs;
    //  cs.param.b = 1;
    //  cs.param.n = 20;
    //  cs.param.s = 4096;
    //  cs.param.d = 16;
    //  cs.param.layout = "BNSD";
    //  cs.param.numHeads = 20;
    //  cs.param.kvNumHeads=2;
    //  cs.param.scaleValue = 1.0f;
    //  cs.param.actualSeqLength = {1};
    //  ASSERT_TRUE(cs.Init());
    //  ASSERT_TRUE(cs.Run());
}

TEST_F(Ts_Pfa_Ascend910B2, case_kvPadding) {
    //  PfaCase cs;
    //  cs.param.b = 1;
    //  cs.param.n = 20;
    //  cs.param.s = 4096;
    //  cs.param.d = 16;
    //  cs.param.layout = "BNSD";
    //  cs.param.numHeads = 20;
    //  cs.param.kvNumHeads = 2;
    //  cs.param.scaleValue = 1.0f;
    //  cs.param.actualSeqLength = {1};
    //  ASSERT_TRUE(cs.Init());
    //  ASSERT_TRUE(cs.Run());
}

TEST_F(Ts_Pfa_Ascend310P3, case_kvPadding) {
    //  PfaCase cs;
    //  cs.param.b = 1;
    //  cs.param.n = 20;
    //  cs.param.s = 4096;
    //  cs.param.d = 16;
    //  cs.param.layout = "BNSD";
    //  cs.param.numHeads = 20;
    //  cs.param.kvNumHeads = 2;
    //  cs.param.scaleValue = 1.0f;
    //  cs.param.actualSeqLength = {1};
    //  ASSERT_TRUE(cs.Init());
    //  ASSERT_TRUE(cs.Run());
}

TEST_F(Ts_Pfa_Ascend910B2, case_kvPadding_no_act_sqe_len) {
    //  PfaCase cs;
    //  cs.param.b = 1;
    //  cs.param.n = 20;
    //  cs.param.s = 4096;
    //  cs.param.d = 16;
    //  cs.param.layout = "BNSD";
    //  cs.param.numHeads = 20;
    //  cs.param.kvNumHeads = 2;
    //  cs.param.scaleValue = 1.0f;
    //  ASSERT_TRUE(cs.Init());
    //  ASSERT_TRUE(cs.Run());
}

TEST_F(Ts_Pfa_Ascend910B2, case_kvAntiquant_bf16_quant_scale2_type_3) {
    //  PfaCase cs;
    //  cs.param.b = 5;
    //  cs.param.n = 40;
    //  cs.param.s = 16000;
    //  cs.param.d = 128;
    //  cs.param.layout = "BNSD";
    //  cs.param.numHeads = 40;
    //  cs.param.kvNumHeads = 1;
    //  cs.param.scaleValue = 1.0f;
    //  cs.param.qDataType = ge::DT_BF16;
    //  cs.param.kvDataType = ge::DT_INT8;
    //  cs.param.outDataType = ge::DT_INT8;
    //  cs.param.actualSeqLength = {1};
    //  cs.param.quantType = QuantShapeType::POST_1;
    //  ASSERT_TRUE(cs.Init());
    //  ASSERT_TRUE(cs.Run());
}
TEST_F(Ts_Pfa_Ascend910B2, case_kvAntiquant_workspace_opt_unflashSplitB_largeS) {
    //  PfaCase cs;
    //  cs.param.b = 96;
    //  cs.param.n = 11;
    //  cs.param.s = 8192;
    //  cs.param.d = 128;
    //  cs.param.layout = "BSH";
    //  cs.param.numHeads = 11;
    //  cs.param.kvNumHeads = 1;
    //  cs.param.scaleValue = 1.0f;
    //  cs.param.qDataType = ge::DT_BF16;
    //  cs.param.kvDataType = ge::DT_INT8;
    //  cs.param.outDataType = ge::DT_BF16;
    //  cs.param.actualSeqLength = {1};
    //  ASSERT_TRUE(cs.Init());
    //  ASSERT_TRUE(cs.Run());
}

TEST_F(Ts_Pfa_Ascend910B2, case_kvAntiquant_workspace_opt_unflashSplitB) {
    //  PfaCase cs;
    //  cs.param.b = 96;
    //  cs.param.n = 11;
    //  cs.param.s = 4096;
    //  cs.param.d = 128;
    //  cs.param.layout = "BSH";
    //  cs.param.numHeads = 11;
    //  cs.param.kvNumHeads = 1;
    //  cs.param.scaleValue = 1.0f;
    //  cs.param.qDataType = ge::DT_BF16;
    //  cs.param.kvDataType = ge::DT_INT8;
    //  cs.param.outDataType = ge::DT_BF16;
    //  cs.param.actualSeqLength = {1};
    //  ASSERT_TRUE(cs.Init());
    //  ASSERT_TRUE(cs.Run());
}

TEST_F(Ts_Pfa_Ascend910B2, case_invalid_hn_bsh) {
  PfaCase cs;
  cs.param.b = 4;
  cs.param.s = 2048;
  cs.param.layout = "BSH";
  cs.param.numHeads = 11;
  cs.param.scaleValue = 1.0f;
  cs.param.attenMaskType= AttenMaskShapeType::B_1_S;
  ASSERT_TRUE(cs.Init());
  cs.query=Tensor("query", {4, 1, 10}, "BSH", cs.param.qDataType, ge::FORMAT_ND);
  cs.key = Tensor("key", {4, 2048, 10}, "BSH", cs.param.kvDataType, ge::FORMAT_ND);
  cs.value = Tensor("value", {4, 2048, 10}, "BSH", cs.param.kvDataType, ge::FORMAT_ND);
  cs.attentionOut = Tensor("attentionOut", {4, 1, 10}, "BSH", cs.param.outDataType, ge::FORMAT_ND);
  cs.prompt.exp.success =false;
  ASSERT_EQ(cs.Run(), cs.prompt.exp.success);
}

TEST_F(Ts_Pfa_Ascend910B2, case_attenmask_fp16) {
    //  PfaCase cs;
    //  cs.param.b = 1;
    //  cs.param.n = 4;
    //  cs.param.s = 8192;
    //  cs.param.d = 256;
    //  cs.param.layout = "BNSD";
    //  cs.param.numHeads = 4;
    //  cs.param.actualSeqLength = {1};
    //  cs.param.attenMaskType = AttenMaskShapeType::B_N_1_S;
    //  cs.param.pseShiftType = PseShiftShapeType::B_1_N_S;
    //  cs.param.qDataType = ge::DT_BF16;
    //  cs.pseShift = Tensor("pseShift", {cs.param.b, cs.param.n, 1, cs.param.s}, "B_1_N_S", cs.param.qDataType,
    //  ge::FORMAT_ND); ASSERT_TRUE(cs.Init()); ASSERT_TRUE(cs.Run());
}