/**
 * Copyright (c) 2023-2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "flash_attention_interface.h"
#include "flash_attention_score_types.h"

// Forward declarations
struct aclTensor;
struct aclIntArray;
class aclOpExecutor;

namespace l0op {

/**
 * @brief 现代化的 Flash Attention Score 接口 (兼容层)
 * 
 * 提供与原有接口兼容的函数签名，但内部使用现代化的实现。
 * 这个函数将被标记为废弃，建议使用新的 flash_attention 命名空间接口。
 * 
 * @deprecated 请使用 flash_attention::flash_attention_simple 或 flash_attention::FlashAttentionInterface
 */
[[deprecated("Use flash_attention::flash_attention_simple or flash_attention::FlashAttentionInterface instead")]]
const std::array<const aclTensor*, 4> FlashAttentionScore(
    const aclTensor* query, const aclTensor* key, const aclTensor* value, 
    const aclTensor* realShiftOptional,
    const aclTensor* dropMaskOptional, const aclTensor* paddingMaskOptional, 
    const aclTensor* attenMaskOptional,
    const aclIntArray* prefixOptional, const aclIntArray* actualSeqQLenOptional,
    const aclIntArray* actualSeqKvLenOptional, const aclIntArray* qStartIdxOptional,
    const aclIntArray* kvStartIdxOptional, const aclTensor* dScaleQOptional, 
    const aclTensor* dScaleKOptional,
    const aclTensor* dScaleVOptional, const aclTensor* queryRopeOptional, 
    const aclTensor* keyRopeOptional,
    double scaleValue, double keepProb, int64_t preTokens,  // 修正命名：preTockens -> preTokens
    int64_t nextTokens, int64_t headNum, const char* inputLayout, int64_t innerPrecise,
    int64_t sparseMode, int64_t pseType, int64_t seed, int64_t offset, int64_t outDtype,
    aclOpExecutor* executor);

/**
 * @brief 现代化的 Flash Attention Score 简化接口
 * 
 * 使用新的类型系统和接口设计，提供更好的类型安全和可维护性。
 * 
 * @param query Query张量
 * @param key Key张量
 * @param value Value张量
 * @param executor 执行器
 * @param config 配置参数（可选，使用默认值如果未提供）
 * @return 输出张量数组：[softmax_max, softmax_sum, softmax_out, attention_out]
 */
[[nodiscard]] std::array<const aclTensor*, 4> 
FlashAttentionScoreModern(
    const aclTensor* query,
    const aclTensor* key,
    const aclTensor* value,
    aclOpExecutor* executor,
    const flash_attention::FlashAttentionConfig& config = {});

/**
 * @brief 带可选参数的现代化接口
 * 
 * 支持所有可选参数，使用 std::optional 提供类型安全。
 * 
 * @param inputs 输入张量集合
 * @param executor 执行器
 * @param config 配置参数
 * @return 输出张量集合
 */
[[nodiscard]] flash_attention::FlashAttentionOutputs
FlashAttentionScoreAdvanced(
    const flash_attention::FlashAttentionInputs& inputs,
    aclOpExecutor* executor,
    const flash_attention::FlashAttentionConfig& config = {});

} // namespace l0op

/**
 * @brief 工具函数：从旧接口参数创建现代化配置
 * 
 * 帮助从传统的多参数接口迁移到新的结构化配置。
 */
namespace flash_attention::migration {

/**
 * @brief 从传统参数创建配置对象
 */
[[nodiscard]] FlashAttentionConfig create_config_from_legacy_params(
    double scale_value,
    double keep_prob, 
    int64_t pre_tokens,
    int64_t next_tokens,
    int64_t head_num,
    const char* input_layout,
    int64_t inner_precise,
    int64_t sparse_mode,
    int64_t pse_type,
    std::optional<int64_t> seed = std::nullopt,
    std::optional<int64_t> offset = std::nullopt,
    int64_t out_dtype = 0);

/**
 * @brief 从传统参数创建输入张量集合
 */
[[nodiscard]] FlashAttentionInputs create_inputs_from_legacy_params(
    const aclTensor* query, const aclTensor* key, const aclTensor* value,
    const aclTensor* real_shift_optional = nullptr,
    const aclTensor* drop_mask_optional = nullptr,
    const aclTensor* padding_mask_optional = nullptr,
    const aclTensor* atten_mask_optional = nullptr,
    const aclIntArray* prefix_optional = nullptr,
    const aclIntArray* actual_seq_q_len_optional = nullptr,
    const aclIntArray* actual_seq_kv_len_optional = nullptr,
    const aclIntArray* q_start_idx_optional = nullptr,
    const aclIntArray* kv_start_idx_optional = nullptr,
    const aclTensor* d_scale_q_optional = nullptr,
    const aclTensor* d_scale_k_optional = nullptr,
    const aclTensor* d_scale_v_optional = nullptr,
    const aclTensor* query_rope_optional = nullptr,
    const aclTensor* key_rope_optional = nullptr);

/**
 * @brief 解析输入布局字符串
 * @param layout_str 布局字符串（如 "BSND", "BSH" 等）
 * @return 强类型的布局枚举
 */
[[nodiscard]] std::optional<InputLayout> parse_input_layout(const char* layout_str);

/**
 * @brief 解析稀疏模式
 * @param sparse_mode 稀疏模式整数值
 * @return 强类型的稀疏模式枚举
 */
[[nodiscard]] SparseMode parse_sparse_mode(int64_t sparse_mode);

/**
 * @brief 解析位置编码类型
 * @param pse_type 位置编码类型整数值
 * @return 强类型的位置编码枚举
 */
[[nodiscard]] PositionEncodingType parse_position_encoding_type(int64_t pse_type);

} // namespace flash_attention::migration
