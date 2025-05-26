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
 * \file util_regbase.h
 * \brief
 */

#ifndef FLASH_ATTENTION_UTIL_REGBASE_H
#define FLASH_ATTENTION_UTIL_REGBASE_H

#include "../util.h"

using AscendC::TQue;
using AscendC::QuePosition;

namespace regbaseutil {
constexpr static uint16_t regBytes = 256;
enum class VselrIndexEnum {GT_64_AND_LTE_128_INDEX = 0, GT_0_AND_LTE_64_INDEX = 1};
enum class DTemplateType {
    Aligned16 = 16,
    Aligned32 = 32,
    Aligned48 = 48,
    Aligned64 = 64,
    Aligned80 = 80,
    Aligned96 = 96,
    Aligned128 = 128,
    Aligned160 = 160,
    Aligned192 = 192,
    Aligned256 = 256,
    Aligned512 = 512,
    NotAligned,
};

enum class S1TemplateType {
    Aligned16 = 16,
    Aligned64 = 64,
    Aligned128 = 128,
    Aligned256 = 256,
    NotAligned,
};

enum class S2TemplateType {
    Aligned16 = 16,
    Aligned32 = 32,
    Aligned64 = 64,
    Aligned128 = 128,
    Aligned256 = 256,
    NotAligned,
};

struct RunInfo {
    int64_t s2StartIdx; // s2的起始位置，sparse场景下可能不是0
    int64_t s2EndIdx;
    int64_t s2LoopCount; // s2循环当前的循环index
    int64_t s2LoopLimit;
    int64_t s1oIdx = 0; // s1轴的index
    int64_t boIdx = 0; // b轴的index
    int64_t n2oIdx = 0; // n2轴的index
    int64_t goIdx = 0; // g轴的index
    int32_t s1RealSize;
    int32_t s1RealSizeAlign32;
    int32_t halfS1RealSize; // vector侧实际的s1基本块大小，如果Cube基本块=128，那么halfS1RealSize=64
    int32_t firstHalfS1RealSize; // 当s1RealSize不是2的整数倍时，v0比v1少计算一行，计算subblock偏移的时候需要使用v0的s1 size
    int32_t s2RealSize; // s2方向基本块的真实长度
    int64_t s2AlignedSize; // s2方向基本块对齐到16之后的长度
    int32_t vec2S1BaseSize; // vector2侧开循环之后，经过切分的S1大小，例如把64切分成两份32。
    int32_t vec2S1RealSize; // vector2侧开循环之后，经过切分的S1的尾块大小，例如把63切分成两份32和31，第二份的实际大小是31。
    int64_t vecCoreOffset; // vec核基于cube核起始处s1方向偏移

    int64_t taskId;
    int64_t multiCoreInnerIdx = 0;

    int64_t qCoreOffset;
    int64_t outOffset;
    int64_t s1SizeAcc; // 对于非TND场景 = boIdx * pseInfo.s2Size; TND场景等于前面boIdx个batch的s2之和（每个batch的s2不同）
    int64_t s2SizeAcc; // 对于非TND场景 = boIdx * pseInfo.s2Size; TND场景等于前面boIdx个batch的s2之和（每个batch的s2不同）
    int64_t s1SizeThisBatch; // 非TND场景=总s1Size, Tnd场景下当前batch对应的s1
    int64_t s2SizeThisBatch; // 非TND场景=总s2Size, Tnd场景下当前batch对应的s2
    int64_t b1SSOffset; // 非TND = boIdx * s1 * s2; TND = 前面boIdx个batch的s1*S2之和。
    int64_t b1SSOffsetAlign; // TND场景s2 16对齐之后，前面batch的s1*s2之和
    int64_t deScaleQOffset; // Q的反量化scale内容在Gm中的偏移 原始shape为 [B, N2, G, Ceil(S1, 128), 1]
    int64_t deScaleKvOffset; // KV的反量化scale内容在Gm中的偏移 原始shape为 [B, N2, 1, Ceil(S2, 128), 1]
    float descaleQK = 1.0f; // deScaleQValue * deScaleKValue
    float deSCaleVValue;
    uint8_t taskIdMod2;
    uint8_t taskIdMod3;
    uint8_t multiCoreIdxMod2 = 0;
    uint8_t multiCoreIdxMod3 = 0;
};

struct ConstInfo {
    /* 全局的基本块信息 */
    uint32_t s1BaseSize;
    uint32_t s2BaseSize;
    int64_t dSize;
    int64_t dSizeV;
    int64_t gSize; // g轴的大小
    int64_t n2Size;
    int64_t s1Size; // s1总大小
    int64_t s2Size; // s2总大小
    int64_t s1BlockCnt;
    int64_t s2BlockCnt;
    int64_t attenMaskS2Size; // attention mask的s2的总大小，TND场景下，且format=attenMaskTT的时候等于所有batch中的最大的s2
    // 轴的乘积
    int64_t gS1o;
    int64_t n2GS1o;
    int64_t s1D;
    int64_t gS1D;
    int64_t n2GS1D;
    int64_t s2D;
    int64_t n2S2D;
    int64_t s1Dv;
    int64_t gS1Dv;
    int64_t n2GS1Dv;
    int64_t s2Dv;
    int64_t n2S2Dv;
    int64_t s1S2;
    int64_t gS1S2;
    int64_t gS1;
    int64_t n2GS1;
    int64_t gD;
    int64_t n2D;
    int64_t bN2D;
    int64_t gDv;
    int64_t n2Dv;
    int64_t bN2Dv;
    int64_t n2G;
    int64_t n2GD;
    int64_t bN2GD;
    int64_t n2GDv;
    int64_t bN2GDv;
    int64_t gS2;

    int64_t s2BaseN2D;
    int64_t s2BaseBN2D;
    int64_t s1BaseN2GD;
    int64_t s1BaseBN2GD;
    int64_t s1BaseD;
    int64_t s2BaseD;
    int64_t s2BaseN2Dv;
    int64_t s2BaseBN2Dv;
    int64_t s1BaseN2GDv;
    int64_t s1BaseBN2GDv;
    int64_t s1BaseDv;
    int64_t s2BaseDv;
    int64_t s1OuterSize;

    // matmul跳读参数
    int64_t mm1Ka;
    int64_t mm1Kb;
    int64_t mm2Kb;
    // dq 或者attentionOut的Stride
    int64_t attentionOutStride;

    uint32_t subBlockIdx;
    uint32_t layoutType;
};
}

#endif // FLASH_ATTENTION_UTIL_REGBASE_H
