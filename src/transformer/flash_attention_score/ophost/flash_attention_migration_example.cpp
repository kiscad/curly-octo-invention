/**
 * Copyright (c) 2023-2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file flash_attention_migration_example.cpp
 * @brief Flash Attention 现代化重构示例和迁移指南
 * 
 * 本文件展示了如何从旧的 Flash Attention 接口迁移到新的现代化接口，
 * 以及如何使用新接口的各种特性。
 */

#include "flash_attention_score.h"
#include "flash_attention_interface.h"
#include "flash_attention_tiling_modern.h"
#include <iostream>
#include <cassert>
#include <cmath>
#include <stdexcept>

namespace flash_attention::examples {

/**
 * @brief 示例1：基本的接口迁移
 * 
 * 展示如何将传统的多参数接口调用转换为现代化的结构化调用。
 */
class BasicMigrationExample {
public:
    /**
     * @brief 旧接口调用方式（已废弃）
     */
    void old_interface_example(
        const aclTensor* query, const aclTensor* key, const aclTensor* value,
        aclOpExecutor* executor) {
        
        // 旧方式：大量参数，容易出错
        auto result = l0op::FlashAttentionScore(
            query, key, value,
            nullptr,        // realShiftOptional
            nullptr,        // dropMaskOptional  
            nullptr,        // paddingMaskOptional
            nullptr,        // attenMaskOptional
            nullptr,        // prefixOptional
            nullptr,        // actualSeqQLenOptional
            nullptr,        // actualSeqKvLenOptional
            nullptr,        // qStartIdxOptional
            nullptr,        // kvStartIdxOptional
            nullptr,        // dScaleQOptional
            nullptr,        // dScaleKOptional
            nullptr,        // dScaleVOptional
            nullptr,        // queryRopeOptional
            nullptr,        // keyRopeOptional
            1.0,            // scaleValue
            1.0,            // keepProb
            0,              // preTokens
            0,              // nextTokens
            8,              // headNum
            "BSND",         // inputLayout
            0,              // innerPrecise
            0,              // sparseMode
            0,              // pseType
            0,              // seed
            0,              // offset
            0,              // outDtype
            executor
        );
    }
    
    /**
     * @brief 新接口调用方式（推荐）
     */
    void new_interface_example(
        const aclTensor* query, const aclTensor* key, const aclTensor* value,
        aclOpExecutor* executor) {
        
        // 新方式：结构化配置，类型安全，易于维护
        FlashAttentionConfig config;
        config.scale_value = 1.0;
        config.keep_prob = 1.0;
        config.head_num = 8;
        config.input_layout = InputLayout::BSND;
        config.sparse_mode = SparseMode::NO_MASK;
        
        // 简化的接口调用
        auto result = l0op::FlashAttentionScoreModern(query, key, value, executor, config);
    }
    
    /**
     * @brief 使用现代化特性的高级示例
     */
    void advanced_interface_example(
        const aclTensor* query, const aclTensor* key, const aclTensor* value,
        aclOpExecutor* executor) {
        
        // 1. 创建配置 - 使用现代C++特性
        FlashAttentionConfig config{
            .scale_value = 1.0 / std::sqrt(64.0),  // 结构化初始化
            .keep_prob = 0.9,
            .head_num = 8,
            .input_layout = InputLayout::BSND,
            .sparse_mode = SparseMode::LEFT_UP_CAUSAL,
            .pse_type = PositionEncodingType::OUTER_MUL_ADD,
            .seed = 42  // 使用 std::optional
        };
        
        // 验证配置
        assert(config.is_valid());
        
        // 2. 创建输入张量集合
        FlashAttentionInputs inputs;
        inputs.query = TensorWrapper(query, false);  // RAII 管理
        inputs.key = TensorWrapper(key, false);
        inputs.value = TensorWrapper(value, false);
        
        // 可选参数使用 std::optional
        // inputs.attention_mask = some_mask_tensor; // 如果需要的话
        
        // 3. 使用高级接口
        auto outputs = l0op::FlashAttentionScoreAdvanced(inputs, executor, config);
        
        // 4. 使用结构化绑定获取结果 (C++17特性)
        if (auto [max_out, sum_out, softmax_out, attention_out] = outputs.to_array(); 
            attention_out != nullptr) {
            std::cout << "Flash Attention 执行成功!" << std::endl;
        }
    }
};

/**
 * @brief 示例2：使用新的分块系统
 */
class TilingSystemExample {
public:
    void demonstrate_modern_tiling() {
        // 1. 定义张量维度
        TensorDimensions dims{
            .batch_size = 2,
            .seq_len_q = 512,
            .seq_len_k = 512,
            .seq_len_v = 512,
            .num_heads = 8,
            .head_dim = 64,
            .head_dim_k = 64,
            .head_dim_v = 64
        };
        
        // 验证维度一致性
        assert(dims.is_consistent());
        
        // 2. 创建优化的分块配置
        tiling::TilingConfig tiling_config(dims);
        
        // 验证分块配置
        assert(tiling_config.validate());
        
        // 3. 获取分块信息
        const auto& block_sizes = tiling_config.block_sizes();
        std::cout << "序列分块大小: Q=" << block_sizes.seq_block_q 
                  << ", K=" << block_sizes.seq_block_k 
                  << ", 维度=" << block_sizes.dim_block << std::endl;
        
        // 4. 使用分块配置进行内存管理
        // tiling::TilingMemoryManager<float> memory_manager(tiling_config);
        // auto* attention_buffer = memory_manager.get_buffer(
        //     tiling::TilingMemoryManager<float>::BufferType::ATTENTION_SCORES);
    }
};

/**
 * @brief 示例3：错误处理和验证
 */
class ErrorHandlingExample {
public:
    void demonstrate_error_handling() {
        // 1. 配置验证
        FlashAttentionConfig invalid_config{
            .scale_value = -1.0,  // 无效值
            .keep_prob = 1.5,     // 无效范围
            .head_num = 0         // 无效值
        };
        
        // 验证会失败
        if (!invalid_config.is_valid()) {
            std::cout << "配置验证失败，使用默认配置" << std::endl;
            invalid_config = FlashAttentionConfig{};  // 使用默认值
        }
        
        // 2. 输入验证
        FlashAttentionInputs inputs;
        // inputs 没有设置必需张量
        
        if (!inputs.validate_required_tensors()) {
            std::cout << "输入张量验证失败！" << std::endl;
            return;
        }
        
        // 3. 维度一致性检查
        TensorDimensions dims{
            .batch_size = 2,
            .seq_len_q = 512,
            .seq_len_k = 256,  // 不同的序列长度
            .seq_len_v = 256,
            .num_heads = 8,
            .head_dim = 64,
            .head_dim_k = 64,
            .head_dim_v = 64
        };
        
        if (dims.is_consistent()) {
            std::cout << "维度检查通过" << std::endl;
        }
    }
};

/**
 * @brief 示例4：性能优化技巧
 */
class PerformanceOptimizationExample {
public:
    void demonstrate_performance_optimizations() {
        // 1. 使用编译时常量
        constexpr int64_t OPTIMAL_BLOCK_SIZE = constants::HIGH_PERF_BLOCK_SIZE;
        constexpr size_t ALIGNMENT = constants::PAD_ALIGN_128;
        
        // 2. 使用 constexpr 函数进行编译时计算
        constexpr auto aligned_size = align_up(1000, ALIGNMENT);
        static_assert(aligned_size % ALIGNMENT == 0, "对齐计算错误");
        
        // 3. 使用模板和泛型编程
        TensorDimensions dims{.batch_size = 1, .seq_len_q = 512, .seq_len_k = 512, 
                             .seq_len_v = 512, .num_heads = 8, .head_dim = 64,
                             .head_dim_k = 64, .head_dim_v = 64};
        
        // 使用结构化绑定 (C++17)
        auto [seq_q, seq_k, seq_v] = dims.qkv_dims();
        
        // 4. 内存预分配和重用
        // 在实际应用中，可以预分配内存池
        FlashAttentionConfig config_template{
            .scale_value = 1.0,
            .keep_prob = 1.0,
            .head_num = 8,
            .input_layout = InputLayout::BSND
        };
        
        // 5. 使用移动语义避免拷贝
        auto optimized_config = std::move(config_template);
    }
};

/**
 * @brief 示例5：与旧代码的兼容性
 */
class BackwardCompatibilityExample {
public:
    /**
     * @brief 将旧接口包装为新接口
     */
    std::array<const aclTensor*, 4> legacy_wrapper(
        const aclTensor* query, const aclTensor* key, const aclTensor* value,
        double scale_value, double keep_prob, int64_t head_num,
        const char* input_layout, aclOpExecutor* executor) {
        
        // 使用迁移工具函数
        auto config = migration::create_config_from_legacy_params(
            scale_value, keep_prob, 0, 0, head_num, input_layout, 0, 0, 0);
        
        auto inputs = migration::create_inputs_from_legacy_params(
            query, key, value);
        
        // 调用新接口
        auto outputs = l0op::FlashAttentionScoreAdvanced(inputs, executor, config);
        return outputs.to_array();
    }
    
    /**
     * @brief 逐步迁移策略
     */
    void gradual_migration_example() {
        // 阶段1：继续使用旧接口，但添加新的类型检查
        // 阶段2：使用新接口的简化版本
        // 阶段3：完全使用新的现代化接口
        // 阶段4：利用高级特性（分块、性能优化等）
        
        std::cout << "建议的迁移路径：" << std::endl;
        std::cout << "1. 使用 FlashAttentionScoreModern() 替代原始接口" << std::endl;
        std::cout << "2. 逐步采用结构化配置" << std::endl;
        std::cout << "3. 使用 FlashAttentionInterface 类进行高级控制" << std::endl;
        std::cout << "4. 启用性能优化和分块策略" << std::endl;
    }
};

/**
 * @brief 完整的使用示例
 */
void complete_usage_example(
    const aclTensor* query, const aclTensor* key, const aclTensor* value,
    aclOpExecutor* executor) {
    
    try {
        // 1. 创建并验证配置
        FlashAttentionConfig config{
            .scale_value = 1.0 / std::sqrt(64.0),
            .keep_prob = 0.9,
            .head_num = 8,
            .input_layout = InputLayout::BSND,
            .sparse_mode = SparseMode::NO_MASK,
            .pse_type = PositionEncodingType::OUTER_MUL_ADD
        };
        
        if (!config.is_valid()) {
            throw std::invalid_argument("无效的配置参数");
        }
        
        // 2. 创建现代化接口实例
        auto interface = create_flash_attention_interface(config);
        
        // 3. 准备输入
        FlashAttentionInputs inputs;
        inputs.query = TensorWrapper(query, false);
        inputs.key = TensorWrapper(key, false);
        inputs.value = TensorWrapper(value, false);
        
        if (!inputs.validate_required_tensors()) {
            throw std::invalid_argument("输入张量验证失败");
        }
        
        // 4. 创建执行上下文
        ExecutionContext context(executor);
        if (!context.valid()) {
            throw std::runtime_error("无效的执行上下文");
        }
        
        // 5. 执行计算
        auto outputs = interface->execute(inputs, context);
        
        // 6. 验证输出
        if (!outputs.validate_outputs()) {
            throw std::runtime_error("输出验证失败");
        }
        
        // 7. 获取结果
        auto result_array = outputs.to_array();
        std::cout << "Flash Attention 执行成功!" << std::endl;
        
    } catch (const std::exception& e) {
        std::cerr << "Flash Attention 执行失败: " << e.what() << std::endl;
    }
}

} // namespace flash_attention::examples

/**
 * @brief 迁移检查清单
 * 
 * 在迁移到新接口时，请确保以下各项：
 * 
 * ✅ 代码风格统一性
 * - 使用 snake_case 命名变量和函数
 * - 使用 PascalCase 命名类和枚举
 * - 使用一致的注释风格（Doxygen格式）
 * 
 * ✅ 现代C++17特性使用
 * - [[nodiscard]] 属性用于重要返回值
 * - constexpr 用于编译时计算
 * - std::optional 用于可选参数
 * - enum class 用于强类型枚举
 * - 结构化绑定用于多返回值
 * - auto 类型推导适当使用
 * 
 * ✅ 内存和资源安全
 * - RAII 模式管理资源
 * - 智能指针替代原始指针（在适当场合）
 * - 避免内存泄漏和悬空指针
 * 
 * ✅ 接口设计改进
 * - 参数数量合理（建议少于5个）
 * - 使用结构体封装相关参数
 * - 提供默认值和验证
 * 
 * ✅ 错误处理
 * - 异常安全保证
 * - 输入验证
 * - 有意义的错误消息
 * 
 * ✅ 文档和可维护性
 * - 完整的API文档
 * - 使用示例
 * - 迁移指南
 */ 