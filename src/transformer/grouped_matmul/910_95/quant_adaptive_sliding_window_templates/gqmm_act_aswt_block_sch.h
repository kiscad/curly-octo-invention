/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gqmm_act_aswt_block_sch.h
 * \brief
 */
#ifndef GQMM_ACT_ASWT_BLOCK_SCH_H
#define GQMM_ACT_ASWT_BLOCK_SCH_H
#include "include/matmul/block/block_scheduler_utils.h"
#include "include/matmul/block/block_scheduler_policy.h"
#include "quant_block_sch.h"
#include "../../grouped_matmul_utils.h"

namespace Act {
namespace Gemm {
namespace Block {

template <class ProblemShape_, class L1TileShape_, class L0TileShape_, bool TransA_, bool TransB_>
class QuantGmmAswtBlockSchedulerBuildIn {
public:
    static constexpr uint64_t WINDOW_LEN = 4UL;
    using BlockShape = Shape<int64_t, int64_t, int64_t, int64_t>;
    using BlockCoord = Coord<int64_t, int64_t, int64_t, int64_t>;
    using ProblemShape = ProblemShape_;
    using BlockType = GroupedMatmul::QuantASWBlockSch;
    using TilingTypeGMMQuantParams = GMMQuantParams;
    using TilingTypeGMMArrayAddr = TILING_TYPE;

    struct Params {
        const TilingTypeGMMQuantParams *gmmBaseParamsIn;
        const TCubeTiling *gmmTilingDataIn;
        const TilingTypeGMMArrayAddr *gmmArrayAddrIn;
    };

public:
    BlockType block;

public:
    __aicore__ inline QuantGmmAswtBlockSchedulerBuildIn()
    {
    }

    __aicore__ inline void Init(const Params &params, uint32_t blockIdx)
    {
        block.Init(params.gmmTilingDataIn, blockIdx);
    }
    __aicore__ inline int64_t GetTileNum()
    {
    }

    __aicore__ inline BlockShape GetBlockShape(int64_t tileIdx)
    {
    }

    __aicore__ inline BlockCoord GetBlockCoord(int tileIdx)
    {
    }
};

template <class ProblemShape_, class L1TileShape_, class L0TileShape_, bool TransA_, bool TransB_>
struct BlockSchedulerSelector<ProblemShape_, L1TileShape_, L0TileShape_, Act::Gemm::GroupedMatmulPerTileAswtScheduler,
                              TransA_, TransB_> {
    using SchedulerOp = QuantGmmAswtBlockSchedulerBuildIn<ProblemShape_, L1TileShape_, L0TileShape_, TransA_, TransB_>;
};

} // namespace Block
} // namespace Gemm
} // namespace Act
#endif