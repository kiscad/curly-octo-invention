/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file flash_attention_score_grad_tiling_s1s2_gs1_bn2s2.h
 * \brief
 */

#pragma once

#include "flash_attention_score_grad_tiling_common.h"
#include "tiling/tiling_base.h"
#include "flash_attention_score_grad_tiling_s1s2_gs1_bn2s2_def.h"

namespace optiling {

enum class GroupAxisEnum {
    DEFAULT = 0,
    GS1 = 1,
    NONE = 9,
};
constexpr uint32_t MAX_D_64 = 64;
constexpr uint32_t MAX_D_128 = 128;
constexpr uint32_t MAX_D_256 = 256;
constexpr uint32_t MAX_D_512 = 512;

std::map<uint32_t, std::pair<uint32_t, uint32_t>> CUBE_CORE_GROUP = {
    {48, std::make_pair(6, 4)}, {40, std::make_pair(5, 3)}}; // map<coreNum, std::pair<vg1Nums, vg2Nums>>

std::map<int64_t, std::pair<uint32_t, uint32_t>> CV_INNER_PAIR = {
    {MAX_D_64, std::make_pair(128, 512)},
    {MAX_D_128, std::make_pair(256, 256)},
    {MAX_D_256, std::make_pair(512, 128)},
    {MAX_D_512, std::make_pair(1024, 64)},
}; // map<maxD, std::pair<s1CVInner, s2CVInner>>

constexpr uint32_t VG2_GROUP_NUM = 8;
constexpr uint32_t ARRAY_LENGTH = 3;

struct FuzzyDetBaseInfoParams { // 频繁使用的基础参数
    uint32_t coreNum;
    int64_t aicNum;
    uint64_t ubSize;
    uint64_t l1Size;
    uint64_t l0aSize;
    uint64_t l0cSize;

    int64_t b;
    int64_t s1;
    int64_t s1Align;
    int64_t s1Outer;
    uint32_t s1Inner;
    uint32_t s1CvInner;
    uint32_t s1Tail;
    uint32_t s1CvTail;
    int64_t n1;
    int64_t n2;
    int64_t s2;
    int64_t s2Align;
    int64_t s2Outer;
    uint32_t s2CvInner;
    uint32_t s2Inner;
    uint32_t s2Tail;
    uint32_t s2CvTail;
    uint32_t dInner;
    int64_t g;
    int64_t d;
    uint32_t sfmgdOuter;
    uint32_t sfmgdInner;
    uint32_t sfmgdTail;
    int64_t sfmgNormalAxisSize = 0;
    int64_t t1 = 0;
    int64_t t2 = 0;
    int64_t sumS1S2Product = 0;

    uint32_t queryType;
    uint32_t pseOptional;
    int64_t pseType = PSE_OUTER_ADD_MUL_TYPE;
    int64_t pseAlibiBaseS1 = 0;
    int64_t pseAlibiBaseS2 = 0;
    int64_t qStartIdx = 0;
    int64_t kvStartIdx = 0;
    uint32_t pseShapeType = 0;
    uint32_t pseDtype = 0;
    uint32_t attenMaskOptional;
    uint32_t attenMaskShapeType = 0;
    uint32_t attenMaskDtype = 0;
    uint32_t attenMaskCompressMode;
    int64_t attenMaskS1Size = 0;
    int64_t attenMaskS2Size = 0;
    uint32_t dropoutIsDivisibleBy8 = 0;
    uint32_t layoutType;
    float scaleValue;
    float keepProb;
    int64_t bandIdx;

    uint32_t dataTypeSize;
    uint32_t dataBlockNum;
    uint32_t calTypeSize;
    uint32_t calBlockNum;
    uint32_t blockNum;
    int64_t s1Token;
    int64_t s2Token;

    int64_t qSize;
    int64_t kvSize;
    int64_t qSizeAlign;
    int64_t kvSizeAlign;
    int64_t dropMaskSize;

    int64_t blockStarts[VG2_GROUP_NUM];
    uint32_t sparseMode;
    std::vector<int64_t> prefixN;

    std::vector<int64_t> actualSeqQlen;
    std::vector<int64_t> actualSeqKvlen;

    bool isSparse;
    bool isBf16;
    bool mm1IsNZOut;
    bool mm2IsNZOut;

    bool needClearDkDv = false;

    int64_t maxLoopInVg2;
    uint32_t vg1Nums;
    uint32_t vg2Nums;
};

class FlashAttentionScoreGradTilingS1s2Gs1Bn2s2 : public TilingBaseClass {
public:
    explicit FlashAttentionScoreGradTilingS1s2Gs1Bn2s2(gert::TilingContext *context_) : TilingBaseClass(context_)
    {
    }
    ~FlashAttentionScoreGradTilingS1s2Gs1Bn2s2()
    {
    }
    FlashAttentionScoreGradTilingDataS1s2Gs1Bn2s2 tilingData;

protected:
    bool IsCapable() override;
    ge::graphStatus GetPlatformInfo() override;
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus DoOpTiling() override;
    ge::graphStatus DoLibApiTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

    ge::graphStatus DoSplit();
    void DoSparse();
    bool CheckFuzzyArgsLegal();
    void FuzzyForBestSplit();
    void SetMatmulTilingBufferInfo(TCubeTiling &mmTiling);
    ge::graphStatus GetSparseBlockInfo();
    void DoPreTiling();
    void DoClearDkDvTiling();
    void DoPreSfmgTiling();
    virtual void SetQKVStartIdx();
    ge::graphStatus CheckAttenMaskShape();
    ge::graphStatus ProcessDropInfo(const char *inputLayout);
    ge::graphStatus ProcessPseInfo(const char *inputLayout);
    ge::graphStatus ProcessSparseModeInfo();
    ge::graphStatus ProcessTokensInfo();
    ge::graphStatus SaveToTilingData();
    ge::graphStatus GetSparsePrefixBlockInfo();
    ge::graphStatus GetSparseUnpadBlockInfo();
    int64_t FindBandIdx();
    void FillBlockInfo(std::vector<std::vector<std::vector<int64_t>>> &calculatedBlockInfo,
                       std::vector<std::vector<int64_t>> &totalBlockInfo);

    void CalcSparseVg2Info(const int64_t blockOuter, int64_t validBlocksInVg2[VG2_GROUP_NUM]);
    bool CheckPrefixNExist(const int64_t bIdx, const int64_t prefixN,
                           std::vector<std::vector<std::pair<int64_t, int64_t>>> &S2ValidIdx);
    void GetParseGS1S2OuterInfo(int64_t (*parseInfo)[ARRAY_LENGTH]);
    bool SetSparseParams();
    void GetCommS1S2OuterInfo(const int64_t prefixN, std::vector<std::pair<int64_t, int64_t>> &S2ValidIdx);
    void PrintShapeInfo();
    ge::graphStatus GetBaseShapeInfo();

private:
    FuzzyDetBaseInfoParams fBaseParams;
};

} // namespace optiling
