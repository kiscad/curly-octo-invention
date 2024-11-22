/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fag_data_common.h
 * \brief
 */

#ifndef FAG_DATA_COMMON_KERNEL_H_
#define FAG_DATA_COMMON_KERNEL_H_

namespace matmul {
using namespace AscendC;

enum class STemplateType {
    Aligned512 = 512,
    NotAligned,
};

enum class DTemplateType {
    NotAligned72 = 72,
    Aligned80 = 80,
    NotAligned88 = 88,
    Aligned96 = 96,
    Aligned128 = 128,
    Aligned160 = 160,
    Aligned192 = 192,
    Aligned256 = 256,
    Aligned512 = 512,
    NotAligned,
};

constexpr uint32_t NUM_10 = 10;
constexpr uint32_t NUM_128 = 128;
constexpr uint32_t NUM_256 = 256;
constexpr uint32_t NUM_512 = 512;

// mm-dyv/qk
constexpr uint8_t MM_DYV_INDEX = 0;
constexpr uint8_t MM_QK_INDEX = 1;
// mm-dq/k/v
constexpr uint8_t MM_DQ_INDEX = 2;
constexpr uint8_t MM_DK0_INDEX = 3;
constexpr uint8_t MM_DV_INDEX = 4;
constexpr uint8_t MM_DK1_INDEX = 5;

constexpr uint32_t TOTAL_L1_BUF_NUMS = 4; // 写死4块
// queue index
constexpr uint32_t BUF_0 = 0;
constexpr uint32_t BUF_1 = 1;
constexpr uint32_t BUF_2 = 2;

// 8字节以下不会影响通信开销，且需要4字节对齐
struct FagFlagData {
    uint8_t mmIdx;
    uint8_t pingPongIdx;
    uint8_t reserve[2];
};

// 定义L1 buffer全局管理结构体
struct GlobalTscmArray {
    __aicore__ inline GlobalTscmArray() {};
    TQue<TPosition::A1, 1> localQue;
    TBuffAddr srcAddr;
    int32_t cacheSize{0}; // 表示已缓存base块的个数
    int32_t bufferSize{0};
};

__BLOCK_LOCAL__ __inline__ GlobalTscmArray *tscmGlobal;

template <typename T, const STemplateType S1TEMPLATETYPE = STemplateType::NotAligned,
          const STemplateType S2TEMPLATETYPE = STemplateType::NotAligned,
          const DTemplateType DTEMPLATETYPE = DTemplateType::NotAligned>
__aicore__ inline void InitTscmBuffer(TPipe *tPipe, GlobalTscmArray *tscmGlobal) {
    if (g_coreType == AIC) {
        // Tiling中需要保证分块不能超过L1 buffer的总大小
        if constexpr (S1TEMPLATETYPE == STemplateType::Aligned512 && S2TEMPLATETYPE == STemplateType::Aligned512) {
            if constexpr (DTEMPLATETYPE == DTemplateType::NotAligned72 || DTEMPLATETYPE == DTemplateType::Aligned80 ||
                          DTEMPLATETYPE == DTemplateType::NotAligned88 || DTEMPLATETYPE == DTemplateType::Aligned96 ||
                          DTEMPLATETYPE == DTemplateType::Aligned128) {
                tPipe->InitBuffer(tscmGlobal[BUF_0].localQue, 1, NUM_512 * NUM_128 * sizeof(T));
                tPipe->InitBuffer(tscmGlobal[BUF_1].localQue, 1, NUM_512 * NUM_128 * sizeof(T));
                tPipe->InitBuffer(tscmGlobal[BUF_2].localQue, 1, NUM_512 * NUM_256 * sizeof(T));
            }
            if constexpr (DTEMPLATETYPE == DTemplateType::Aligned192) {
                tPipe->InitBuffer(tscmGlobal[BUF_0].localQue, 1, NUM_512 * NUM_256 * sizeof(T));
                tPipe->InitBuffer(tscmGlobal[BUF_1].localQue, 1, NUM_512 * NUM_256 * sizeof(T));
            }
        }
    }
}

template <typename IMPL, class INPUT_TYPE, const auto &MM_CFG>
class FagContext {
    using SrcT = typename INPUT_TYPE::TRANS_T;

public:
    __aicore__ inline FagContext() {}
    __aicore__ inline void Init() {}
    int32_t mmIdx{0};

    int32_t tscmIndexA = BUF_2;
    LocalTensor<SrcT> CurrentTensorA;
    int32_t baseBlockSizeA{0};
    bool needAllocA{true};
    bool needFreeA{true};
    bool isFirstBaseBlockA{true};
    bool isLastBaseBlockA{false};
    int32_t maxCacheSizePartA{0};

    int32_t tscmIndexB = BUF_2;
    LocalTensor<SrcT> CurrentTensorB;
    int32_t baseBlockSizeB{0};
    bool needAllocB{true};
    bool needFreeB{true};
    bool isFirstBaseBlockB{true};
    bool isLastBaseBlockB{false};
};

}
#endif // FAG_DATA_COMMON_KERNEL_H_
