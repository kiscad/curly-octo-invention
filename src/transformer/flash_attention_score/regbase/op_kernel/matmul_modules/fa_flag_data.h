/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fa_flag_data.h
 * \brief
 */

#ifndef FA_FLAG_DATA_H_
#define FA_FLAG_DATA_H_

#include "lib/matmul_intf.h"

namespace AscendC {
namespace Impl {
namespace Detail {
struct FAFlagData {
    uint64_t curNextAddrOffset : 40;  // 当前与下次搬运的地址偏移
    uint64_t offsetSign : 1;  // 下次搬运地址是否比当前地址大. 比当前大的为1，否则是0
    uint64_t reuseLeft : 1;  // 是否复用左矩阵
    uint64_t reuseRight : 1;  // 是否复用右矩阵
    uint64_t copyCurrent : 1;  // 在不复用的前提下，是否搬运当前轮次的MTE2
    uint64_t copyNext : 1;  // 在不复用的前提下，是否搬运下一次的MTE2
    uint64_t leftBufIdx : 2;  // 左矩阵的index
    uint64_t rightBufIdx : 3;  // 右矩阵的index
    uint64_t nextMOrN : 9;  // 下一次预取的M或者N
    // m方向是否有additional数据，sameAB模式下TailM只能为偶数，所以当实际M为奇数的时候(TailM = 实际M + 1)，我们要通过这个字段来还原实际M的值
    uint64_t mOrNAdditionalSize : 5;
};

static constexpr AscendC::TQueConfig TSCM_CONFIG = {.nd2nz = false,
    .nz2nd = false,
    .scmBlockGroup = true,
    .bufferLen = 0,
    .bufferNumber = 1,
    .consumerSize = 0,
    .consumer = {},
    .enableStaticEvtId = true};

// L1 global variable
struct GlobalTscmArray {
    __aicore__ inline GlobalTscmArray () {};
#ifndef __CCE_KT_TEST__
    AscendC::TSCM<AscendC::TPosition::GM, 1, &TSCM_CONFIG> localQue[8];
#else
    AscendC::TSCM<TPosition::GM, 1, 0x4> localQue[8];
#endif
};
__BLOCK_LOCAL__ __inline__ GlobalTscmArray* tscmGlobal;
}
}
}

#endif // FA_FLAG_DATA_H_
