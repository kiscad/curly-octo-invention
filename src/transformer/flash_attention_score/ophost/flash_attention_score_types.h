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

#include <cstdint>
#include <optional>
#include <string_view>
#include <array>
#include <memory>

namespace flash_attention {

/**
 * @brief 强类型枚举：输入布局类型
 * 
 * 定义了Flash Attention支持的各种输入张量布局格式，
 * 每种布局对应不同的维度排列和语义。
 */
enum class InputLayout : uint8_t {
    BSND = 0,  ///< Batch, Sequence, Num_heads, Dimension
    SBH  = 1,  ///< Sequence, Batch, Head_size
    BNSD = 2,  ///< Batch, Num_heads, Sequence, Dimension  
    BSH  = 3,  ///< Batch, Sequence, Head_size
    TND  = 4   ///< Token, Num_heads, Dimension
};

/**
 * @brief 强类型枚举：位置编码类型
 * 
 * 定义了不同的位置编码计算方式，影响注意力分数的计算。
 */
enum class PositionEncodingType : uint8_t {
    OUTER_MUL_ADD      = 0,  ///< 外部乘加模式 (v2 默认)
    OUTER_ADD_MUL      = 1,  ///< 外部加乘模式 (v1 当前使用)
    INNER_MUL_ADD      = 2,  ///< 内部乘加模式
    INNER_MUL_ADD_SQRT = 3,  ///< 内部乘加开方模式
    INVALID            = 4   ///< 无效类型
};

/**
 * @brief 强类型枚举：稀疏注意力模式
 * 
 * 定义了各种注意力掩码模式，用于实现不同的稀疏注意力机制。
 */
enum class SparseMode : uint8_t {
    NO_MASK              = 0,  ///< 无掩码（全注意力）
    ALL_MASK            = 1,  ///< 全掩码
    LEFT_UP_CAUSAL      = 2,  ///< 左上因果掩码
    RIGHT_DOWN_CAUSAL   = 3,  ///< 右下因果掩码  
    BAND                = 4,  ///< 带状掩码
    PREFIX              = 5,  ///< 前缀掩码
    PREFIX_COMPRESS     = 6,  ///< 前缀压缩掩码
    RIGHT_DOWN_CAUSAL_BAND = 7,  ///< 右下因果带状掩码
    BAND_LEFT_UP_CAUSAL = 8   ///< 带状左上因果掩码
};

/**
 * @brief 强类型枚举：注意力掩码形状类型
 */
enum class AttentionMaskShape : uint8_t {
    B_N2_G_S1_S2 = 0,  ///< [Batch, N2, Group, S1, S2]
    B_1_1_S1_S2  = 1,  ///< [Batch, 1, 1, S1, S2]
    ONE_1_1_S1_S2 = 2,  ///< [1, 1, 1, S1, S2]
    ONE_1_1_T_T   = 99  ///< [1, 1, 1, T, T] (TND特殊情况)
};

/**
 * @brief Flash Attention 算法配置参数
 * 
 * 封装了所有算法执行所需的配置参数，使用现代C++特性提供类型安全和默认值。
 */
struct FlashAttentionConfig {
    // 基本参数
    double scale_value = 1.0;          ///< 注意力分数缩放因子
    double keep_prob = 1.0;            ///< Dropout保留概率
    int64_t pre_tokens = 0;            ///< 前置token数量
    int64_t next_tokens = 0;           ///< 后续token数量  
    int64_t head_num = 1;              ///< 注意力头数量
    
    // 布局和类型
    InputLayout input_layout = InputLayout::BSND;
    PositionEncodingType pse_type = PositionEncodingType::OUTER_MUL_ADD;
    SparseMode sparse_mode = SparseMode::NO_MASK;
    
    // 精度和优化
    int64_t inner_precise = 0;         ///< 内部精度模式
    int64_t output_dtype = 0;          ///< 输出数据类型
    std::optional<int64_t> seed;       ///< 随机种子（可选）
    std::optional<int64_t> offset;     ///< 偏移量（可选）
    
    /**
     * @brief 验证配置参数的有效性
     * @return 如果配置有效返回true，否则返回false
     */
    [[nodiscard]] bool is_valid() const noexcept {
        return head_num > 0 && 
               keep_prob >= 0.0 && keep_prob <= 1.0 &&
               scale_value > 0.0;
    }
    
    /**
     * @brief 获取输入布局的字符串表示
     * @return 布局类型的字符串视图
     */
    [[nodiscard]] constexpr std::string_view layout_string() const noexcept {
        switch (input_layout) {
            case InputLayout::BSND: return "BSND";
            case InputLayout::SBH:  return "SBH";
            case InputLayout::BNSD: return "BNSD";
            case InputLayout::BSH:  return "BSH";
            case InputLayout::TND:  return "TND";
            default: return "UNKNOWN";
        }
    }
};

/**
 * @brief 张量维度信息
 * 
 * 使用结构化绑定友好的设计，提供清晰的维度语义。
 */
struct TensorDimensions {
    int64_t batch_size = 0;      ///< 批次大小
    int64_t seq_len_q = 0;       ///< Query序列长度
    int64_t seq_len_k = 0;       ///< Key序列长度  
    int64_t seq_len_v = 0;       ///< Value序列长度
    int64_t num_heads = 0;       ///< 注意力头数
    int64_t head_dim = 0;        ///< 每个头的维度
    int64_t head_dim_k = 0;      ///< Key头维度
    int64_t head_dim_v = 0;      ///< Value头维度
    
    /**
     * @brief 检查维度的一致性
     * @return 如果维度一致返回true
     */
    [[nodiscard]] bool is_consistent() const noexcept {
        return batch_size > 0 && 
               seq_len_q > 0 && seq_len_k > 0 && seq_len_v > 0 &&
               num_heads > 0 && 
               head_dim > 0 && head_dim_k > 0 && head_dim_v > 0;
    }
    
    /**
     * @brief 使用结构化绑定获取QKV维度
     * @return QKV维度的tuple
     */
    [[nodiscard]] auto qkv_dims() const noexcept {
        return std::make_tuple(seq_len_q, seq_len_k, seq_len_v);
    }
};

/**
 * @brief 编译时常量定义
 */
namespace constants {
    constexpr int64_t FRACTAL_NUM = 16L;
    constexpr int64_t BYTE_BLOCK = 32;
    constexpr int64_t PAD_ALIGN_128 = 128;
    constexpr int64_t MAX_HEAD_DIM = 768;
    constexpr size_t MAX_CORES = 48;
    
    // 性能相关常量
    constexpr int64_t HIGH_PERF_BLOCK_SIZE = 128L;
    constexpr int64_t HIGH_PERF_BUFFER_NUM = 6L;
    constexpr size_t WORK_SPACE_RESERVE_SIZE = 16 * 1024 * 1024;
}

/**
 * @brief 内存对齐工具函数
 * @param size 需要对齐的大小
 * @param alignment 对齐边界  
 * @return 对齐后的大小
 */
[[nodiscard]] constexpr int64_t align_up(int64_t size, int64_t alignment) noexcept {
    return ((size + alignment - 1) / alignment) * alignment;
}

/**
 * @brief 检查是否为2的幂
 * @param value 待检查的值
 * @return 如果是2的幂返回true
 */
[[nodiscard]] constexpr bool is_power_of_two(int64_t value) noexcept {
    return value > 0 && (value & (value - 1)) == 0;
}

} // namespace flash_attention 