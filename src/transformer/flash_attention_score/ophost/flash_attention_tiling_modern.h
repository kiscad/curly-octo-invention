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
#include <vector>
#include <memory>
#include <algorithm>

namespace flash_attention::tiling {

/**
 * @brief 现代化的分块配置类
 */
class TilingConfig {
public:
    struct BlockSizes {
        int64_t seq_block_q = 128;    
        int64_t seq_block_k = 128;    
        int64_t dim_block = 64;       
        
        [[nodiscard]] constexpr bool is_valid() const noexcept {
            return seq_block_q > 0 && seq_block_k > 0 && dim_block > 0;
        }
    };
    
    explicit TilingConfig(const TensorDimensions& dims);
    
    [[nodiscard]] const BlockSizes& block_sizes() const noexcept { 
        return block_sizes_; 
    }
    
    [[nodiscard]] bool validate() const noexcept;

private:
    TensorDimensions dims_;
    BlockSizes block_sizes_;
    
    void calculate_optimal_tiling();
};

} // namespace flash_attention::tiling 