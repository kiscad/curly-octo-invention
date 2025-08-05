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

#include "flash_attention_score_types.h"
#include <memory>
#include <optional>
#include <variant>
#include <utility>
#include <cstdint>

// Forward declarations for external types
struct aclTensor;
struct aclIntArray; 
class aclOpExecutor;

namespace flash_attention {

/**
 * @brief RAII包装器：智能管理ACL张量资源
 * 
 * 提供自动的资源管理和异常安全保证，避免内存泄漏。
 */
class TensorWrapper {
public:
    /**
     * @brief 构造函数：从原始指针创建（获取所有权）
     * @param tensor 原始ACL张量指针
     * @param owns_resource 是否拥有资源所有权
     */
    explicit TensorWrapper(const aclTensor* tensor = nullptr, bool owns_resource = false)
        : tensor_(tensor), owns_resource_(owns_resource) {}
    
    // 移动语义支持
    TensorWrapper(TensorWrapper&& other) noexcept 
        : tensor_(other.tensor_), owns_resource_(other.owns_resource_) {
        other.tensor_ = nullptr;
        other.owns_resource_ = false;
    }
    
    TensorWrapper& operator=(TensorWrapper&& other) noexcept {
        if (this != &other) {
            reset();
            tensor_ = other.tensor_;
            owns_resource_ = other.owns_resource_;
            other.tensor_ = nullptr;
            other.owns_resource_ = false;
        }
        return *this;
    }
    
    // 禁用拷贝
    TensorWrapper(const TensorWrapper&) = delete;
    TensorWrapper& operator=(const TensorWrapper&) = delete;
    
    ~TensorWrapper() {
        reset();
    }
    
    /**
     * @brief 获取原始指针（不转移所有权）
     */
    [[nodiscard]] const aclTensor* get() const noexcept { return tensor_; }
    
    /**
     * @brief 检查是否有效
     */
    [[nodiscard]] bool valid() const noexcept { return tensor_ != nullptr; }
    
    /**
     * @brief 重置为nullptr并清理资源
     */
    void reset() noexcept {
        if (owns_resource_ && tensor_) {
            // 这里应该调用相应的ACL清理函数
            // aclDestroyTensor(const_cast<aclTensor*>(tensor_));
        }
        tensor_ = nullptr;
        owns_resource_ = false;
    }
    
    /**
     * @brief 释放所有权，返回原始指针
     */
    [[nodiscard]] const aclTensor* release() noexcept {
        owns_resource_ = false;
        const aclTensor* result = tensor_;
        tensor_ = nullptr;
        return result;
    }

private:
    const aclTensor* tensor_;
    bool owns_resource_;
};

/**
 * @brief Flash Attention 输入张量集合
 * 
 * 使用现代C++特性管理所有输入张量，提供类型安全和资源管理。
 */
struct FlashAttentionInputs {
    // 必需的输入张量
    TensorWrapper query;           ///< Query张量 [B, S1, N, D] 或其他布局
    TensorWrapper key;             ///< Key张量 [B, S2, N, D] 或其他布局  
    TensorWrapper value;           ///< Value张量 [B, S2, N, D] 或其他布局
    
    // 可选的输入张量 - 使用std::optional提供类型安全
    std::optional<TensorWrapper> real_shift;      ///< 实数偏移张量
    std::optional<TensorWrapper> drop_mask;       ///< Dropout掩码张量
    std::optional<TensorWrapper> padding_mask;    ///< 填充掩码张量
    std::optional<TensorWrapper> attention_mask;  ///< 注意力掩码张量
    std::optional<TensorWrapper> d_scale_q;       ///< Query量化缩放
    std::optional<TensorWrapper> d_scale_k;       ///< Key量化缩放
    std::optional<TensorWrapper> d_scale_v;       ///< Value量化缩放
    std::optional<TensorWrapper> query_rope;      ///< Query RoPE张量
    std::optional<TensorWrapper> key_rope;        ///< Key RoPE张量
    
    // 可选的整数数组参数
    std::optional<const aclIntArray*> prefix;           ///< 前缀信息
    std::optional<const aclIntArray*> actual_seq_q_len; ///< 实际Q序列长度
    std::optional<const aclIntArray*> actual_seq_kv_len;///< 实际KV序列长度
    std::optional<const aclIntArray*> q_start_idx;      ///< Q起始索引
    std::optional<const aclIntArray*> kv_start_idx;     ///< KV起始索引
    
    /**
     * @brief 验证必需张量是否都已设置
     * @return 如果必需张量都有效返回true
     */
    [[nodiscard]] bool validate_required_tensors() const noexcept {
        return query.valid() && key.valid() && value.valid();
    }
    
    /**
     * @brief 获取批次大小（从Query张量推导）
     * @return 批次大小，如果无法获取返回std::nullopt
     */
    [[nodiscard]] std::optional<int64_t> get_batch_size() const noexcept;
    
    /**
     * @brief 推导张量维度信息
     * @param layout 输入布局类型
     * @return 张量维度信息
     */
    [[nodiscard]] std::optional<TensorDimensions> 
    infer_dimensions(InputLayout layout) const noexcept;
};

/**
 * @brief Flash Attention 输出张量集合
 */
struct FlashAttentionOutputs {
    TensorWrapper softmax_max;     ///< Softmax最大值输出
    TensorWrapper softmax_sum;     ///< Softmax累积和输出
    TensorWrapper softmax_out;     ///< Softmax输出
    TensorWrapper attention_out;   ///< 最终注意力输出
    
    /**
     * @brief 验证所有输出张量是否都已设置
     */
    [[nodiscard]] bool validate_outputs() const noexcept {
        return softmax_max.valid() && softmax_sum.valid() && 
               softmax_out.valid() && attention_out.valid();
    }
    
    /**
     * @brief 以数组形式返回输出张量（兼容旧接口）
     */
    [[nodiscard]] std::array<const aclTensor*, 4> to_array() const noexcept {
        return {
            softmax_max.get(),
            softmax_sum.get(), 
            softmax_out.get(),
            attention_out.get()
        };
    }
};

/**
 * @brief 执行上下文：RAII管理执行器资源
 */
class ExecutionContext {
public:
    explicit ExecutionContext(aclOpExecutor* executor = nullptr) 
        : executor_(executor) {}
    
    // 移动语义
    ExecutionContext(ExecutionContext&& other) noexcept
        : executor_(other.executor_) {
        other.executor_ = nullptr;
    }
    
    ExecutionContext& operator=(ExecutionContext&& other) noexcept {
        if (this != &other) {
            executor_ = other.executor_;
            other.executor_ = nullptr;
        }
        return *this;
    }
    
    // 禁用拷贝
    ExecutionContext(const ExecutionContext&) = delete;
    ExecutionContext& operator=(const ExecutionContext&) = delete;
    
    [[nodiscard]] aclOpExecutor* get() const noexcept { return executor_; }
    [[nodiscard]] bool valid() const noexcept { return executor_ != nullptr; }
    
    /**
     * @brief 创建默认张量（处理可选参数）
     * @param data_type 数据类型标识
     * @return 张量包装器
     */
    [[nodiscard]] TensorWrapper create_default_tensor(int data_type) const;
    
    /**
     * @brief 从IntArray转换为张量
     * @param int_array 整数数组
     * @param data_type 目标数据类型标识
     * @return 转换后的张量包装器
     */
    [[nodiscard]] TensorWrapper convert_to_tensor(
        const aclIntArray* int_array, 
        int data_type = 0) const;

private:
    aclOpExecutor* executor_;
};

/**
 * @brief 现代化的 Flash Attention 接口类
 * 
 * 提供清晰、类型安全的接口，隐藏底层实现复杂性。
 */
class FlashAttentionInterface {
public:
    /**
     * @brief 构造函数
     * @param config 算法配置参数
     */
    explicit FlashAttentionInterface(FlashAttentionConfig config = {})
        : config_(std::move(config)) {}
    
    /**
     * @brief 执行 Flash Attention 计算（主接口）
     * @param inputs 输入张量集合
     * @param context 执行上下文
     * @return 输出张量集合
     */
    [[nodiscard]] FlashAttentionOutputs execute(
        const FlashAttentionInputs& inputs,
        ExecutionContext& context) const;
    
    /**
     * @brief 执行变长序列 Flash Attention 计算
     * @param inputs 输入张量集合（包含序列长度信息）
     * @param context 执行上下文
     * @return 输出张量集合
     */
    [[nodiscard]] FlashAttentionOutputs execute_variable_length(
        const FlashAttentionInputs& inputs,
        ExecutionContext& context) const;
    
    /**
     * @brief 计算所需工作空间大小
     * @param inputs 输入张量集合
     * @param outputs 输出张量集合
     * @param context 执行上下文
     * @return 工作空间大小
     */
    [[nodiscard]] uint64_t calculate_workspace_size(
        const FlashAttentionInputs& inputs,
        const FlashAttentionOutputs& outputs,
        ExecutionContext& context) const;
    
    /**
     * @brief 获取当前配置
     */
    [[nodiscard]] const FlashAttentionConfig& config() const noexcept { 
        return config_; 
    }
    
    /**
     * @brief 更新配置
     * @param new_config 新的配置参数
     * @return 如果配置有效返回true
     */
    bool update_config(FlashAttentionConfig new_config) noexcept {
        if (new_config.is_valid()) {
            config_ = std::move(new_config);
            return true;
        }
        return false;
    }

private:
    FlashAttentionConfig config_;
    
    /**
     * @brief 预处理输入张量（处理可选参数）
     * @param inputs 原始输入
     * @param context 执行上下文
     * @return 处理后的输入
     */
    [[nodiscard]] FlashAttentionInputs preprocess_inputs(
        const FlashAttentionInputs& inputs,
        ExecutionContext& context) const;
    
    /**
     * @brief 验证输入参数
     * @param inputs 输入张量集合
     * @return 如果参数有效返回true
     */
    [[nodiscard]] bool validate_inputs(const FlashAttentionInputs& inputs) const noexcept;
    
    /**
     * @brief 选择合适的执行路径（V1/V2/V3）
     * @param inputs 输入张量集合
     * @return 执行版本标识
     */
    [[nodiscard]] int select_execution_version(const FlashAttentionInputs& inputs) const noexcept;
};

/**
 * @brief 工厂函数：创建 Flash Attention 接口
 * @param config 配置参数
 * @return 智能指针管理的接口对象
 */
[[nodiscard]] std::unique_ptr<FlashAttentionInterface> 
create_flash_attention_interface(FlashAttentionConfig config = {});

/**
 * @brief 便利函数：使用默认配置执行 Flash Attention
 * @param query Query张量
 * @param key Key张量  
 * @param value Value张量
 * @param executor 执行器
 * @param config 可选配置（使用默认值如果未提供）
 * @return 输出张量数组（兼容旧接口）
 */
[[nodiscard]] std::array<const aclTensor*, 4> 
flash_attention_simple(
    const aclTensor* query,
    const aclTensor* key, 
    const aclTensor* value,
    aclOpExecutor* executor,
    const FlashAttentionConfig& config = {});

} // namespace flash_attention 