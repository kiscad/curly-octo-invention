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
 * \file fa_copy_cube_in.h
 * \brief
 */
#ifndef FA_COPY_CUBE_IN_H
#define FA_COPY_CUBE_IN_H

#include "../../fa_flag_data.h"

namespace AscendC {
namespace Impl {
namespace Detail {
template<typename IMPL, class INPUT_TYPE, const auto &MM_CFG>
class FACopyCubeIn : public DataCopyWrapper<IMPL, MM_CFG, INPUT_TYPE> {
    MATMUL_USE_MODULE_ON(CubeInBuffer, INPUT_TYPE::TAG);
    MATMUL_USE_MODULE_ON(CopyCubeInParams, INPUT_TYPE::TAG);
    MATMUL_USE_MODULE(MatmulUserDefineInfo);
    MATMUL_USE_MODULE_ON(MatmulTensorInfo, INPUT_TYPE::TAG);
    using TransT = typename INPUT_TYPE::TRANS_T;
    using SrcT = typename INPUT_TYPE::T;

public:
    inline __aicore__ FACopyCubeIn() = default;
    inline __aicore__ ~FACopyCubeIn() = default;

    __aicore__ inline void Init() {
        totalRow_ = MATMUL_MODULE(CopyCubeInParams)->GetTotalRow();
        totalCol_ = MATMUL_MODULE(CopyCubeInParams)->GetTotalCol();
        baseHeight_ = MATMUL_MODULE(CopyCubeInParams)->GetBaseHeight();
        baseWidth_ = MATMUL_MODULE(CopyCubeInParams)->GetBaseWidth();
        orgHeight_ = MATMUL_MODULE(CopyCubeInParams)->GetOrgHeight();
        orgWidth_ = MATMUL_MODULE(CopyCubeInParams)->GetOrgWidth();
    }

    __aicore__ inline void SetInput(const LocalTensor<SrcT>& localMatrix, bool isTranspose) {
        srcAddr_ = localMatrix.address_;
        if constexpr (INPUT_TYPE::isTrans) {
            isTranspose_ = isTranspose;
            if (isTranspose) {
                SetOriShape(orgWidth_, orgHeight_);
                SetBaseShape(baseWidth_, baseHeight_);
            }
        }
    }

    __aicore__ inline void SetInput(const GlobalTensor<SrcT>& globalMatrix, bool isTranspose) {
        MATMUL_MODULE(MatmulTensorInfo)->template SetGlobalTensor<false>(globalMatrix, isTranspose);
        srcGlobalAddr_ = globalMatrix.address_;
        if constexpr (INPUT_TYPE::isTrans) {
            isTranspose_ = isTranspose;
            if (isTranspose) {
                SetOriShape(orgWidth_, orgHeight_);
                SetBaseShape(baseWidth_, baseHeight_);
            }
        }
    }

    __aicore__ inline LocalTensor<TransT>
    LoadData(int curRow, int curCol, int tileHeight, int tileWidth, int batchNum = 1) {
        FAFlagData tscmData = MATMUL_PARAM_VAR.dataPtr_;
        uint8_t countIdx = 0;
        if constexpr (INPUT_TYPE::TAG == InputTypeTag::A) {
            countIdx = tscmData.leftBufIdx;
        } 
        if constexpr (INPUT_TYPE::TAG == InputTypeTag::B) {
            countIdx = tscmData.rightBufIdx;
        }

        LocalTensor<TransT> l1;
        if constexpr (INPUT_TYPE::isTrans) {
            if (isTranspose_) {
                tileHeight = tileHeight ^ tileWidth;
                tileWidth = tileHeight ^ tileWidth;
                tileHeight = tileHeight ^ tileWidth;
            }
        }
        if constexpr (!PhyPosIsL1(INPUT_TYPE::pos)) {
            l1 = MATMUL_MODULE(CubeInBuffer)->AllocTensor(countIdx);
            Nd2NzParams intriParams;
            intriParams.ndNum = 1;
            intriParams.nValue = tileHeight;
            intriParams.dValue = tileWidth;
            intriParams.srcNdMatrixStride = 0;

            intriParams.dstNzC0Stride = baseHeight_;
            intriParams.dstNzNStride = 1;
            intriParams.dstNzMatrixStride = 0;

            intriParams.srcDValue = orgWidth_;
            GlobalTensor<TransT> globalM;
            globalM.SetGlobalBuffer(srcGlobalAddr_);
            DataCopy(l1, globalM, intriParams);
            tscmGlobal->localQue[countIdx].EnQue(l1);
            tscmGlobal->localQue[countIdx].DeQue();
        } else {
            l1.SetAddr(srcAddr_);
        }
        return l1;
    }

    __aicore__ inline void Destroy() {
        if constexpr (!PhyPosIsL1(INPUT_TYPE::pos)) {
            MATMUL_MODULE(CubeInBuffer)->Destroy();
        }
    }

private:
    TBuffAddr srcAddr_;
    __gm__ SrcT* srcGlobalAddr_;

    int32_t totalRow_;
    int32_t totalCol_;
    int32_t baseHeight_;
    int32_t baseWidth_;
    int32_t orgHeight_;
    int32_t orgWidth_;
    bool isTranspose_{false};

    __aicore__ inline void SetOriShape(int32_t orgHeight, int32_t orgWidth) {
        orgHeight_ = orgHeight;
        orgWidth_ = orgWidth;
    }

    __aicore__ inline void SetBaseShape(int32_t baseHeight, int32_t baseWidth) {
        baseHeight_ = baseHeight;
        baseWidth_ = baseWidth;
    }
};
}
}
}

#endif // FA_COPY_CUBE_IN_H