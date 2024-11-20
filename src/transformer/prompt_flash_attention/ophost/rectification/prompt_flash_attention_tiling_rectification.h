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
 * \file prompt_flash_attention_tiling.h
 * \brief
 */
#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_PROMPTFLASHATTENTION_RECTIFICATION_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_PROMPTFLASHATTENTION_RECTIFICATION_H
#include <cstdint>
#include <vector>
#include <queue>
#include "exe_graph/runtime/tiling_context.h"
#include "tiling/data_copy_transpose_tiling_def.h"
#include "tiling/data_copy_transpose_tiling.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "error/ops_error.h"
#include "register/op_def_registry.h"
#ifdef ASCENDC_OP_TEST
#define PFA_EXTERN_C extern "C"
#else
#define PFA_EXTERN_C
#endif

namespace optiling {

#ifdef PFA_SRC
enum class InputLayout {
    SH,
    BSH,
    BNSD,
    NSD,
    BSND,
    BNSD_BSND,
    NONE,
};

enum class TilingMod {
    CVSAME = 0,
    CVDIFF,
};

struct PFAShapeInfo {
    uint32_t b;
    uint32_t n;
    uint32_t s;
    uint32_t d;
    uint32_t h;
};
#endif
struct PromptFlashAttentionCompileInfo {
    uint32_t aivNum;
    uint32_t aicNum;
    uint64_t ubSize;
    uint64_t l1Size;
    uint64_t l0CSize;
    uint64_t l0ASize;
    uint64_t l0BSize;
    size_t defaultSysWorkspaceSize;
    platform_ascendc::SocVersion socShortName;
};
#ifdef PFA_SRC
struct ContextParamsForPFATiling {
    const gert::Tensor *pseShift = nullptr;
    const gert::Tensor *attentionMask = nullptr;
    const gert::Tensor *actualSeqenceLengthQ = nullptr;
    const gert::Tensor *actualSeqenceLengthKV = nullptr;
    const gert::Tensor *antiquantScale = nullptr;
    const gert::Tensor *antiquantOffset = nullptr;
    const gert::Tensor *queryPaddingSize = nullptr;
    const gert::Tensor *kvPaddingSize = nullptr;
    const gert::Tensor *blockTable = nullptr;
    const gert::Tensor *keySharedPrefix = nullptr;
    const gert::Tensor *valueSharedPrefix = nullptr;
    const gert::Tensor *actualSharedPrefixLen = nullptr;

    const gert::Tensor *KeyAntiquantScale = nullptr;
    const gert::Tensor *valueAntiquantScale = nullptr;
    const gert::Tensor *KeyAntiquantOffset = nullptr;
    const gert::Tensor *valueAntiquantOffset = nullptr;

    ge::DataType inputDataType = ge::DataType::DT_FLOAT16;
    ge::DataType kDataType = ge::DataType::DT_FLOAT16;
    ge::DataType vDataType = ge::DataType::DT_FLOAT16;
    ge::DataType pseShiftDataType = ge::DataType::DT_FLOAT16;
    ge::DataType maskDataType = ge::DataType::DT_FLOAT16;
    ge::DataType blockTableType = ge::DataType::DT_FLOAT16;
    ge::DataType outputDataType = ge::DataType::DT_FLOAT16;
    const char *opName = nullptr;
    const gert::StorageShape *queryInputShape = nullptr;
    const gert::StorageShape *keyInputShape = nullptr;
    const gert::StorageShape *valueInputShape = nullptr;
    const gert::StorageShape *pseShiftShape = nullptr;
    const gert::StorageShape *attentionMaskShape = nullptr;
    const gert::StorageShape *deqScale1Shape = nullptr;
    const gert::StorageShape *scale1Shape = nullptr;
    const gert::StorageShape *deqScale2Shape = nullptr;
    const gert::StorageShape *scale2Shape = nullptr;
    const gert::StorageShape *offset2Shape = nullptr;
    const gert::StorageShape *antiquantScaleShape = nullptr;
    const gert::StorageShape *antiquantOffsetShape = nullptr;
    const gert::StorageShape *blockTableShape = nullptr;
    const gert::StorageShape *outputShape = nullptr;
    const gert::StorageShape *lseoutputShape = nullptr;

    const gert::StorageShape *KeyAntiquantScaleShape = nullptr;
    const gert::StorageShape *valueAntiquantScaleShape = nullptr;
    const gert::StorageShape *KeyAntiquantOffsetShape = nullptr;
    const gert::StorageShape *valueAntiquantOffsetShape = nullptr;
    ge::DataType KeyAntiquantScaleType = ge::DataType::DT_FLOAT16;
    ge::DataType valueAntiquantScaleType = ge::DataType::DT_FLOAT16;
    ge::DataType KeyAntiquantOffsetType = ge::DataType::DT_FLOAT16;
    ge::DataType valueAntiquantOffsetType = ge::DataType::DT_FLOAT16;

    const int64_t *innerPrecisePtr = nullptr;
    const int32_t *headsNumber = nullptr;
    const int32_t *sparseMode = nullptr;
    const int64_t *preToken = nullptr;
    const int64_t *nextToken = nullptr;
    const float *scaleValue = nullptr;
    const int32_t *blockSize = nullptr;
    const char *layout = nullptr;
    const int32_t *numKeyValueHeads = nullptr;
    size_t *workspaceSize = nullptr;
    const PromptFlashAttentionCompileInfo *compileInfoPtr = nullptr;
    ge::DataType deqScaleType = ge::DataType::DT_FLOAT16;
    ge::DataType deqScale2Type = ge::DataType::DT_FLOAT16;
    ge::DataType quantScale2Type = ge::DataType::DT_FLOAT16;
    ge::DataType quantOffset2Type = ge::DataType::DT_FLOAT16;
    uint32_t isKvContinuous = 0;
    std::vector<const gert::StorageShape *> kTensorList = {nullptr};
    std::vector<const gert::StorageShape *> vTensorList = {nullptr};
    uint32_t maxKVs = 0;
    uint32_t fromFused = 0;
    uint32_t emptyTensor = 0;
    uint32_t isBSNDOut = 0;
    const bool *softmaxLseFlag = nullptr;
    bool isSoftMaxLseEnable = false;
    uint32_t fromTilingSink = 0; // Flag indicating whether it is the step to enter the workspace calculation from tiling sinking
    bool hasKeyAntiquantScale = 0;
    bool hasValueAntiquantScale = 0;
    const int64_t *keyAntiquantMode = nullptr;
    const int64_t *valueAntiquantMode = nullptr;
    bool hasKeyAntiquantOffset = 0;
};

BEGIN_TILING_DATA_DEF(PromptAttentionBaseParams)
  TILING_DATA_FIELD_DEF(uint32_t, batchSize);
  TILING_DATA_FIELD_DEF(uint32_t, headNumSize);
  TILING_DATA_FIELD_DEF(uint32_t, seqSize);
  TILING_DATA_FIELD_DEF(uint32_t, headSize);
  TILING_DATA_FIELD_DEF(float, scaleValue);
  TILING_DATA_FIELD_DEF(int32_t, preTokens);
  TILING_DATA_FIELD_DEF(int32_t, nextTokens);
  TILING_DATA_FIELD_DEF(int32_t, blockSize);
  TILING_DATA_FIELD_DEF(int32_t, blockTableDim2);
  TILING_DATA_FIELD_DEF(int32_t, PABlockNumSum);
  TILING_DATA_FIELD_DEF(uint32_t, dimNumOfseq);
  TILING_DATA_FIELD_DEF(uint32_t, typeByteNum);
  TILING_DATA_FIELD_DEF(uint32_t, seqInnerSize);
  TILING_DATA_FIELD_DEF(uint32_t, prefixSeqInnerSize);
  TILING_DATA_FIELD_DEF(uint32_t, usePseShift);
  TILING_DATA_FIELD_DEF(uint32_t, useMask);
  TILING_DATA_FIELD_DEF(uint32_t, headNumRatio);
  TILING_DATA_FIELD_DEF(uint32_t, attenMaskElemType);
  TILING_DATA_FIELD_DEF(uint32_t, pseShiftTypeByteNum);
  TILING_DATA_FIELD_DEF(uint32_t, pseMaskMaxSize);
  TILING_DATA_FIELD_DEF(uint32_t, maskTypeByteNum);
  TILING_DATA_FIELD_DEF(uint32_t, outputTypeByteNum);
  TILING_DATA_FIELD_DEF(uint32_t, softmaxTypeByteNum);
  TILING_DATA_FIELD_DEF(uint32_t, sparseMode);
  TILING_DATA_FIELD_DEF(uint32_t, alignedHeadSize);
  TILING_DATA_FIELD_DEF(uint32_t, splitS2);
  TILING_DATA_FIELD_DEF(uint32_t, splitD);
  TILING_DATA_FIELD_DEF(uint32_t, layoutType);
  TILING_DATA_FIELD_DEF(uint32_t, PAlayoutType);
  TILING_DATA_FIELD_DEF(uint32_t, pseShiftS1Size);
  TILING_DATA_FIELD_DEF(uint32_t, pseShiftS2Size);
  TILING_DATA_FIELD_DEF(uint32_t, maskKVsSize);
  TILING_DATA_FIELD_DEF(uint32_t, maskQsSize);
  TILING_DATA_FIELD_DEF(uint32_t, isLayoutSH);
  TILING_DATA_FIELD_DEF(uint32_t, isActualSeqLengthsNull);
  TILING_DATA_FIELD_DEF(uint32_t, isActualSeqLengthsKVNull);
  TILING_DATA_FIELD_DEF(uint32_t, actualSeqLengthsSize);
  TILING_DATA_FIELD_DEF(uint32_t, actualSeqLengthsKVSize);
  TILING_DATA_FIELD_DEF(uint32_t, deqScaleFlag);
  TILING_DATA_FIELD_DEF(uint32_t, deqScale2Flag);
  TILING_DATA_FIELD_DEF(uint32_t, isAntiPerchannel);
  TILING_DATA_FIELD_DEF(uint32_t, isRowInvalid);
  TILING_DATA_FIELD_DEF(uint32_t, softmaxOuterSize);
  TILING_DATA_FIELD_DEF(uint32_t, isQuant2Perchannel);
  TILING_DATA_FIELD_DEF(uint32_t, isQuant2BF16);
  TILING_DATA_FIELD_DEF(uint32_t, isKvContinuous);
  TILING_DATA_FIELD_DEF(uint32_t, fromFused);
  TILING_DATA_FIELD_DEF(uint32_t, isBSNDOut);
  TILING_DATA_FIELD_DEF(uint32_t, isSoftMaxLseEnable);
  TILING_DATA_FIELD_DEF(uint32_t, isActualSharedPrefixLenNull);
  TILING_DATA_FIELD_DEF(uint32_t, isQHasLeftPadding);
  TILING_DATA_FIELD_DEF(uint32_t, isKVHasLeftPadding);
  TILING_DATA_FIELD_DEF(int64_t, keyAntiquantMode);
  TILING_DATA_FIELD_DEF(int64_t, valueAntiquantMode);
  TILING_DATA_FIELD_DEF(uint32_t, hasKeyAntiquantOffset);
  TILING_DATA_FIELD_DEF(uint32_t, isMsd);
  TILING_DATA_FIELD_DEF(uint32_t, isQuant2FP16);

END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(PromptAttentionBaseParamsOp, PromptAttentionBaseParams)

BEGIN_TILING_DATA_DEF(PromptAttentionSeqParams)
  // Temporary reuse
  TILING_DATA_FIELD_DEF_ARR(uint32_t, 50, CoreHeadNumTail);       // coreNStart
  TILING_DATA_FIELD_DEF_ARR(uint32_t, 50, actualS1);              // coreNEnd
  TILING_DATA_FIELD_DEF_ARR(uint32_t, 50, actualCoreNums);        // coreSidStart
  TILING_DATA_FIELD_DEF_ARR(uint32_t, 50, singleCoreHeadNumSize); // coreSidEnd
  TILING_DATA_FIELD_DEF_ARR(uint32_t, 50, coreSeqPosStart);
  TILING_DATA_FIELD_DEF_ARR(uint32_t, 50, coreSeqPosEnd);

END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(PromptAttentionSeqParamsOp, PromptAttentionSeqParams)

BEGIN_TILING_DATA_DEF(PromptAttentionSingleCoreParams)
  TILING_DATA_FIELD_DEF(uint32_t, singleProcessSInnerSize);
  TILING_DATA_FIELD_DEF(uint32_t, singleProcessSOuterSize);
  TILING_DATA_FIELD_DEF(uint32_t, multiSmaxsInnerLoopTimes);
  TILING_DATA_FIELD_DEF(uint32_t, actualCoreNums);
  TILING_DATA_FIELD_DEF(uint32_t, pseShiftBatch);
  TILING_DATA_FIELD_DEF(uint32_t, attenMaskBatch);
  TILING_DATA_FIELD_DEF(uint32_t, kvAntiquantSInnerSize);

END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(PromptAttentionSingleCoreParamsOp, PromptAttentionSingleCoreParams)

BEGIN_TILING_DATA_DEF(PromptAttentionSingleCoreTensorSize)
  TILING_DATA_FIELD_DEF(uint32_t, mmResUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, pseShiftUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, attenMaskUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, maskSize);
  TILING_DATA_FIELD_DEF(uint32_t, softmaxMaxSize);
  TILING_DATA_FIELD_DEF(uint32_t, softmaxSumSize);
  TILING_DATA_FIELD_DEF(uint32_t, softmaxExpSize);
  TILING_DATA_FIELD_DEF(uint32_t, softmaxValueSize);
  TILING_DATA_FIELD_DEF(uint32_t, spmTmpSize);
  TILING_DATA_FIELD_DEF(uint32_t, scmTmpSize);
  TILING_DATA_FIELD_DEF(uint32_t, bmm2ResUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, tmpMMResBmm2PreUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, tmpSoftmaxBmm2UbSize);
  TILING_DATA_FIELD_DEF(uint32_t, selectSpaceUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, tmpSoftMaxV2Size);
  TILING_DATA_FIELD_DEF(uint32_t, mm1TmpUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, mm2TmpUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, kvAntiquantUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, bmm2ResUbMsdSize);
  TILING_DATA_FIELD_DEF(uint32_t, tempBmm2QueueMsdSize);
  TILING_DATA_FIELD_DEF(uint32_t, msdInQueueSize);
  TILING_DATA_FIELD_DEF(uint32_t, msdQRowSumBuffSize);
  TILING_DATA_FIELD_DEF(uint32_t, msdAMaxTmpBuffSize);
  TILING_DATA_FIELD_DEF(uint32_t, msdAMaxResBuffSize);
  TILING_DATA_FIELD_DEF(uint32_t, msdSoftmaxResAmaxBuffSize);
  TILING_DATA_FIELD_DEF(uint32_t, msdSoftmaxRowSumScaleBuffSize);
  TILING_DATA_FIELD_DEF(uint32_t, msdScaleBuffSize);
  TILING_DATA_FIELD_DEF(uint32_t, msdOffsetBuffSize);
  TILING_DATA_FIELD_DEF(uint32_t, msdTmpMm1BuffSize);
  TILING_DATA_FIELD_DEF(uint32_t, msdTmpMm2BuffSize);
  TILING_DATA_FIELD_DEF(uint32_t, msdOutQueueSize);
  TILING_DATA_FIELD_DEF(uint32_t, msdComputeLines);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(PromptAttentionSingleCoreTensorSizeOp, PromptAttentionSingleCoreTensorSize)

BEGIN_TILING_DATA_DEF(PromptAttentionInitOutputParams)
  TILING_DATA_FIELD_DEF(uint32_t, singleCoreSize);
  TILING_DATA_FIELD_DEF(int64_t, totalOutputSize);
  TILING_DATA_FIELD_DEF(int64_t, totalSoftMaxLseOutputSize);
  TILING_DATA_FIELD_DEF(uint32_t, needInit);
  TILING_DATA_FIELD_DEF(uint32_t, isOneN);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(PromptAttentionInitOutputParamsOp, PromptAttentionInitOutputParams)

BEGIN_TILING_DATA_DEF(PromptFlashAttentionTilingData)
  TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, bmm1TilingDataRect);
  TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, bmm2TilingDataRect);

  TILING_DATA_FIELD_DEF_STRUCT(PromptAttentionBaseParams, promptAttentionBaseParams);
  TILING_DATA_FIELD_DEF_STRUCT(PromptAttentionSeqParams, promptAttentionSeqParams);
  TILING_DATA_FIELD_DEF_STRUCT(PromptAttentionSingleCoreParams, promptAttentionSingleCoreParams);
  TILING_DATA_FIELD_DEF_STRUCT(PromptAttentionSingleCoreTensorSize, promptAttentionTensorSizeRect);
  TILING_DATA_FIELD_DEF_STRUCT(PromptAttentionInitOutputParams, promptAttentionInitOutputParams);

  TILING_DATA_FIELD_DEF_STRUCT(SoftMaxTiling, softmaxTilingDataRect);
  TILING_DATA_FIELD_DEF_STRUCT(SoftMaxTiling, softmaxFlashTilingDataRect);
  TILING_DATA_FIELD_DEF_STRUCT(CopyTransposeTiling, transposeTilingDataRect);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(PromptFlashAttention, PromptFlashAttentionTilingData)


class PromptFlashAttentionTiling {
public:
    PromptFlashAttentionTiling(fe::PlatFormInfos* platFormInfo): ascendcPlatform(platFormInfo) {}
    ge::graphStatus RunBigKernelTilingWithParams(ContextParamsForPFATiling& contextKeyParams,
        uint64_t& tilingKey, uint32_t& blockDimToBeSet, PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus PromptFlashAttentionSetTilingData(gert::TilingContext* context,
        PromptFlashAttentionTilingData& tilingData);
    bool CheckNonEmptyShapeExceptions(ContextParamsForPFATiling& contextKeyParams, const gert::StorageShape* shape,
        const std::string &sName);
protected:
    void ConvertContextToQuantParams(gert::TilingContext* context, ContextParamsForPFATiling& contextKeyParams);
    void PromptFlashAttentionInitOutputSplit(int64_t totalSize, PromptFlashAttentionTilingData &tilingData);
    void SetEmptyTensor(ContextParamsForPFATiling& contextKeyParams, uint64_t& tilingKey,
        uint32_t& blockDimToBeSet, PromptFlashAttentionTilingData& tilingData);
    bool CheckIODataType(ContextParamsForPFATiling& contextKeyParams);
    bool SetInputLayout(const char* layout);
    bool GetAndCheckShape(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& shapeInfo,
        const gert::StorageShape* shape, const std::string& sName);
    bool SetShape(ContextParamsForPFATiling& contextKeyParams, const gert::StorageShape* shape,
        int64_t& b, int64_t& n, int64_t& s, int64_t& d, int64_t& h);
    bool CheckQueryOutParamsConsistency(ContextParamsForPFATiling& contextKeyParams,
        const gert::StorageShape* queryShape, const gert::StorageShape* outShape);
    void GetTilingDataParams(PFAShapeInfo& queryShapeInfo, uint32_t sKV, PromptFlashAttentionTilingData& tilingData);
    void ComputeSplitSeqOneN(uint32_t actualSeqLength, uint32_t actualSeqLengthKV, uint32_t curCoreNum, uint32_t sOuterSize,
        uint32_t& coreIndex, int64_t nextTokensLeftUp, int64_t preTokensLeftUp, int64_t outerBlockNums,
        uint32_t* coreSOuterIndexEnd, uint32_t* coreSOuterIndexStart);
    bool CheckKVDataType(ContextParamsForPFATiling& contextKeyParams);
    bool CheckKeyValueParamsConsistency(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& keyShapeInfo,
        PFAShapeInfo& valueShapeInfo, const gert::StorageShape* keyShape, const gert::StorageShape* valueShape);
    bool SetAndCheckHeadNumRatio(ContextParamsForPFATiling& contextKeyParams, PromptFlashAttentionTilingData& tilingData);
    bool CheckInputDimAndHeadNum(ContextParamsForPFATiling& contextKeyParams, const uint32_t nQ, const uint32_t nKV);
    bool CheckPostQuantShape(const ContextParamsForPFATiling& contextKeyParams, uint32_t quantD,
        const gert::StorageShape* quantOffset2Shape, const ge::DataType quantScale2Type, int64_t quantScale2ShapeSize,
        uint32_t h) const;
    bool CheckPostQuantParams(const ContextParamsForPFATiling& contextKeyParams, uint32_t h, uint32_t n) const;
    bool CheckAntiquantScale(ContextParamsForPFATiling& contextKeyParams, const gert::StorageShape* antiquantScaleShape,
        const uint32_t n, const uint32_t d, const uint32_t h);
    bool CheckAntiquantOffset(ContextParamsForPFATiling& contextKeyParams, const gert::StorageShape* antiquantOffsetShape,
        const uint32_t n, const uint32_t d, const uint32_t h);
    bool CheckAntiquantParamsShape(ContextParamsForPFATiling& contextKeyParams, const uint32_t n, const uint32_t d,
        const uint32_t h, PromptFlashAttentionTilingData& tilingData);
    bool GetAndCheckPrefixShape(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        PFAShapeInfo& prefixShapeInfo, const gert::StorageShape* queryShape, PromptFlashAttentionTilingData& tilingData);
    bool CheckKeyValuePrefixConsistency(ContextParamsForPFATiling& contextKeyParams, const gert::StorageShape* keyShape);
    bool CheckActSharedPrefix(ContextParamsForPFATiling& contextKeyParams, const uint32_t sPrefix, const uint32_t sKV);
    bool CheckPAKeyShape(ContextParamsForPFATiling& contextKeyParams, int64_t& keyDim1, PFAShapeInfo& queryShapeInfo,
        const int32_t* blockSize, int64_t blockNumValid, int32_t headNumRatio);
    bool CheckBlockTableShape(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        const int32_t* blockSize, const gert::StorageShape* blockTableShape, PromptFlashAttentionTilingData& tilingData);
    bool CheckMaskShape(ContextParamsForPFATiling& contextKeyParams, const int32_t* sparseMode, int64_t& attenMaskBatch,
        int64_t& attenMaskS1, int64_t& attenMaskS2, bool& checkMask, const uint32_t sQ, const uint32_t sK,
        const uint32_t batchSize);
    void SetSparseModeData(ContextParamsForPFATiling& contextKeyParams, const gert::StorageShape* attenMaskShape,
        PromptFlashAttentionTilingData& tilingData, const int32_t* sparseMode, const int64_t* preTokens,
        const int64_t* nextTokens);
    bool CheckMaskShapeCrossSparse(ContextParamsForPFATiling& contextKeyParams, const int32_t* sparseMode,
        const uint32_t sQ, const uint32_t sK, const uint32_t batchSize);
    void SetTilingDataAttribute(ContextParamsForPFATiling& contextKeyParams, PromptFlashAttentionTilingData& tilingData);
    void SetTilingData(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        PromptFlashAttentionTilingData &tilingData);
    void InferTilingMod(const ContextParamsForPFATiling& contextKeyParams, std::vector<int64_t>& actualSeqLengths,
        std::vector<int64_t>& actualSeqLengthsKV, uint32_t actualSeqArrayLen, uint32_t d, uint32_t seqInnerSize,
        int32_t sparseModeVal);
    int64_t GetSInnerBlockNums(int64_t sInnerIndexStart, int64_t sInnerIndexEnd, int64_t innerBlockNums);
    int64_t GetCutBlockNums(int64_t blockSeqLengthKV, int64_t blockSeqLength, int64_t sInner, int64_t sOuter, int64_t token);
    int64_t GetCalcBlockNumsOneHead(uint32_t actualSeqLength, uint32_t actualSeqLengthKV, uint32_t sOuterSize,
        int64_t preTokensLeftUp, int64_t nextTokensLeftUp, bool isAttenMaskUsed);
    void PromptFlashAttentionSplitNBSeq(PromptFlashAttentionTilingData& tilingData,
        std::vector<int64_t>& actualSeqLengths, std::vector<int64_t>& actualSeqLengthsKV, bool isAttenMaskUsed);
    bool EnableSplitSeqOneN(PromptFlashAttentionTilingData& tilingData, const ContextParamsForPFATiling& contextKeyParams);
    void InferSplitCoreMode(PromptFlashAttentionTilingData& tilingData, std::vector<int64_t>& actualSeqLengths,
        std::vector<int64_t>& actualSeqLengthsKV);
    void InferConstantization(PromptFlashAttentionTilingData& tilingData, std::vector<int64_t>& actualSeqLengths,
        std::vector<int64_t>& actualSeqLengthsKV);
    void GetRectangleFactor(uint32_t seqFactorThreshold, std::queue<uint32_t>& sQueue, int32_t threshold = 16);
    void AdjustBasicBlock(PromptFlashAttentionTilingData& tilingData, uint32_t& sOuterFactor);
    void PromptFlashAttentionSetTensorSize(PromptFlashAttentionTilingData& tilingData,
        PromptAttentionSingleCoreTensorSize& tensorSize, uint32_t sOuterFactor, uint32_t sInnerFactor);
    bool PromptFlashAttentionCheckArgsLegal(PromptFlashAttentionTilingData& tilingData, int64_t ubSize, int64_t l1Size,
        int64_t l0CSize, uint32_t typeByteSize, uint32_t& sOuterFactor, uint32_t sInnerFactor, bool& updateDiv,
        uint32_t maskTypeSize, uint32_t dSplitFactor);
    bool AdjustCVTiling(uint32_t d, uint32_t n, int64_t middleActualSeqLengths, int64_t ubSize, int64_t l1Size,
        int64_t l0CSize, uint32_t maskElemSize, uint32_t& sOuterFactor, uint32_t& sInnerFactor,
        PromptFlashAttentionTilingData& tilingData);
    bool AdjustCVTilingCVDiff(int64_t ubSize, int64_t l1Size, int64_t l0CSize, uint32_t maskElemSize,
        uint32_t& sOuterFactor, uint32_t& sInnerFactor, uint32_t& softmaxSOuterFactor,
        PromptFlashAttentionTilingData& tilingData);
    void GetMatMulType(matmul_tiling::DataType &mmInputType, matmul_tiling::DataType &mmOutputType);
    bool EnableMTE2BmmPipe(PromptFlashAttentionTilingData& tilingData, matmul_tiling::MatmulApiTiling& bmm,
        TCubeTiling& bmmTilingData, uint32_t sOuterFactor, uint32_t sInnerFactor);
    void EnableBmmDoubleBuffer(TCubeTiling& bmmTilingData);
    bool PromptFlashAttentionCheckBmm1(PromptFlashAttentionTilingData& tilingData, TCubeTiling& bmm1TilingData,
        int64_t l1SizeRemain, int64_t l0CSize, uint32_t sOuterFactor, uint32_t sInnerFactor, bool allGM=false,
        bool autoBaseMNK=false);
    bool PromptFlashAttentionCVDiffSetTensorSize(PromptFlashAttentionTilingData& tilingData,
        PromptAttentionSingleCoreTensorSize& tensorSize, uint32_t sOuterFactor, uint32_t sInnerFactor,
        uint32_t softmaxSOuterFactor);
    bool FindOptimalTilingSouter(PromptFlashAttentionTilingData& tilingData, uint32_t& sOuterFactor,
        uint32_t &sInnerFactor, uint32_t &softmaxSOuterFactor, int64_t ubSize, uint32_t typeByteSize,
        uint32_t maskTypeSize);
    bool FindOptimalTilingBasicBLock(PromptFlashAttentionTilingData& tilingData, uint32_t& sOuterFactor,
        uint32_t &sInnerFactor, uint32_t &softmaxSOuterFactor, int64_t ubSize, uint32_t typeByteSize,
        uint32_t maskTypeSize);
    bool PromptFlashAttentionCheckBmm2(PromptFlashAttentionTilingData& tilingData, TCubeTiling& bmm2TilingData,
        int64_t l1SizeRemain, int64_t l0CSize, uint32_t sOuterFactor, uint32_t sInnerFactor, uint32_t dSplitFactor,
        bool allGM=false, bool autoBaseMNK=false);
    bool PromptFlashAttentionComputeCVDiffParams(PromptFlashAttentionTilingData& tilingData, int64_t ubSize,
        int64_t l1Size, int64_t l0CSize, uint32_t typeByteSize, uint32_t& sOuterFactor, uint32_t &sInnerFactor,
        uint32_t maskTypeSize, uint32_t &softmaxSOuterFactor);
    void GetPreNextTokensLeftUp(PromptFlashAttentionTilingData& tilingData, uint32_t actualSeqLength,
        uint32_t actualSeqLengthKV, int64_t& preTokensLeftUp, int64_t& nextTokensLeftUp);
    void UpdateTilingKeyMatmulCfg(uint64_t& tilingKey);
    void UpdateTilingKeyDSizeConst(PromptFlashAttentionTilingData &tilingData, uint64_t& tilingKey);
    void UpdateTilingKeySInnerConst(PromptFlashAttentionTilingData &tilingData, uint64_t& tilingKey);
    void UpdateTilingKeySOuterConst(PromptFlashAttentionTilingData &tilingData, uint64_t& tilingKey);
    void PromptFlashAttentionSplitSeqOneN(PromptFlashAttentionTilingData& tilingData, bool isVectorCore);
    void SplitNSNewParamsCompute(PromptAttentionBaseParams* baseParams, PromptAttentionSingleCoreParams* singleCoreParams,
        std::vector<uint32_t>& sInnerLoopTimes, std::vector<uint32_t>& sOuterBlockNums, int64_t& totalBlockWight,
        int64_t& nextTokensPerBatch, std::vector<int64_t>& actualSeqLengths, std::vector<int64_t>& actualSeqLengthsKV);
    void PromptFlashAttentionSplitNSNew(ContextParamsForPFATiling& contextKeyParams,
        PromptFlashAttentionTilingData& tilingData, std::vector<int64_t>& actualSeqLengths,
        std::vector<int64_t>& actualSeqLengthsKV);
    uint32_t promptGcd(uint32_t a, uint32_t b);
    void PromptFlashAttentionSplitNS(ContextParamsForPFATiling& contextKeyParams, PromptFlashAttentionTilingData& tilingData,
        std::vector<int64_t>& actualSeqLengths);
    void PromptFlashAttentionInitSoftmaxLseOutputSplit(int64_t totalSize, PromptFlashAttentionTilingData &tilingData);
    void UpdateTilingKeyFlag(ContextParamsForPFATiling& contextKeyParams, uint64_t& tilingKey);
    bool TilingGetTilingKeyAttentionAscendC(uint64_t& tilingKey, ContextParamsForPFATiling& contextKeyParams,
        PromptFlashAttentionTilingData &tilingData);
    bool PromptFlashAttentionApiTiling(PromptFlashAttentionTilingData& tilingData, uint32_t typeSize);
    size_t GetPFAWorkSpaceSize(PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus ConvertContextToPFAParams(gert::TilingContext* context, ContextParamsForPFATiling& contextKeyParams);
    ge::graphStatus SetPlatMemoryInfo(ContextParamsForPFATiling& contextKeyParams);
    ge::graphStatus SetAttributeInfo(ContextParamsForPFATiling& contextKeyParams);
    ge::graphStatus CheckEmptyTensor(ContextParamsForPFATiling& contextKeyParams, PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus CheckIO(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo);
    ge::graphStatus CheckKV(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& keyShapeInfo,
        PFAShapeInfo& valueShapeInfo);
    ge::graphStatus CheckQueryAndKey(ContextParamsForPFATiling& contextKeyParams,
        PFAShapeInfo& queryShapeInfo, PFAShapeInfo& keyShapeInfo, PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus CheckQuant(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        PFAShapeInfo& keyShapeInfo, PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus CheckPrefix(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        PFAShapeInfo& keyShapeInfo, PFAShapeInfo& valueShapeInfo, PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus CheckActSeqLen(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        PFAShapeInfo& keyShapeInfo, PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus CheckPATypeAndShape(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus CheckPseShiftTypeAndShape(ContextParamsForPFATiling& contextKeyParams, uint32_t b, uint32_t n,
        uint32_t s1, uint32_t s2);
    ge::graphStatus CheckInnerPrecise(ContextParamsForPFATiling& contextKeyParams, uint32_t d,
        PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus CheckMaskTypeAndShape(ContextParamsForPFATiling& contextKeyParams,
        PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus CheckSparseMode(ContextParamsForPFATiling& contextKeyParams, uint32_t s,
        PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus CheckPACrossover(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        PFAShapeInfo& keyShapeInfo, PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus CheckMaskCrossover(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus CheckMultiFeatureCrossover(ContextParamsForPFATiling& contextKeyParams,
        PFAShapeInfo& queryShapeInfo, std::vector<int64_t> actualSeqLengths, std::vector<int64_t> actualSeqLengthsKV,
        PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus AdjustTilingData(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus ComputeTilingData(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        uint32_t sKV, std::vector<int64_t> actualSeqLengths, std::vector<int64_t> actualSeqLengthsKV,
        PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus ComputeTilingKey(uint64_t& tilingKey, ContextParamsForPFATiling& contextKeyParams,
        uint32_t& blockDimToBeSet, PromptFlashAttentionTilingData& tilingData);
    protected:
        ContextParamsForPFATiling* contextKeyParamsPtr = nullptr;
        int64_t ubSizeRemain = 1;
        bool isSOuterNoTail = true;
        bool isSInnerNoTail = true;
        bool isDNoTail = true;
        bool enableTensorList = false;
        bool enableLeftPadding = false;
        bool enableActSeqLen = false;
        bool enableActSeqLenKV = false;
        bool enableKVAntiquant = false;
        bool enablePseShift = false;
        bool enableMask = false;
        bool enableQuantBF16 = false;
        bool enableMatmulNorm = false;
        bool enablePA = false;
        bool enableSplitSeqOneN = false;
        bool isDefaultSparseMode = false;
        bool isKVHasPrefix = false;
        bool isBandMode = false;
        bool useNewTiling = true;
        bool useBalanceTiling = true;
        InputLayout inputLayout = InputLayout::BSH;
        ge::DataType inputType{ge::DT_FLOAT16};
        ge::DataType outputType{ge::DT_FLOAT16};
        ge::DataType pseShiftElemType{ge::DT_FLOAT16};
        uint32_t dataTypeSize = FLOAT32SIZE;
        uint32_t outputDataTypeSize = FLOAT32SIZE;
        uint32_t maskElemSize = FLOAT32SIZE;
        uint32_t coreNum = 0;
        uint32_t aivNum = 0;
        uint32_t aicNum = 0;
        uint32_t typeByteNum = 0;
        uint32_t outputTypeByteNum = 0;
        uint32_t softmaxTypeByteNum = 0;
        uint32_t pseShiftTypeByteNum = 0;
        uint32_t pseShiftElemSize = 0;
        uint32_t pseMaskMaxSize = 0;
        int64_t pseShiftBatch = 0;
        int64_t pseShiftS1 = 0;
        int64_t pseShiftS2 = 0;
        int64_t actSeqLenDims = 0;
        int64_t actSeqLenKVDims = 0;
        int64_t middleActualSeqLengths = 0;
        uint32_t actualSharedPrefixLen = 0;
        uint32_t needInit = 0U;
        uint32_t usePseShift = 0;
        uint32_t S2 = 0; // In the PA scenario, there is no S2 axis. Use the change amount to normalize the S2 length in both PA and non PA scenarios
        int32_t blockTableDim2 = 1;
        int32_t PABlockNumSum = 1;
        uint32_t maskTypeByteNum = 0;
        uint32_t maxQuerySeq = 0;
        int64_t apiTmpSize = 1;
        uint32_t softmaxDataTypeNZ_ = FLOAT32SIZE;
        uint32_t softmaxDataTypeSize = FLOAT32SIZE; // BF16 calculates through FP32
        platform_ascendc::SocVersion curShortSocName;
        uint32_t dataTypeSize_ = 4;
        uint32_t layoutType = 0;
        uint32_t PAlayoutType = 0;
        int32_t sparsePreTokens = 0;
        int32_t sparseNextTokens = 0;
        int32_t sparseModeVal = 0;
        platform_ascendc::PlatformAscendC ascendcPlatform;
        TilingMod tilingMod = TilingMod::CVSAME;
        SplitCoreMode splitCoreMode = SplitCoreMode::SPLIT_NBS_VECTOR;
        bool isConstantization = false;
        uint32_t splitD = 0;
        uint32_t splitS2 = 1; // It can only be 0 when the D axis is split
        uint32_t innerPrecise = HIGH_PERFORMANCE;
        uint32_t sOuterFactorTiling = 0;
        uint32_t softmaxSInnerFactorTiling = 0;
        uint32_t softmaxSOuterFactorTiling = 0;
        size_t defaultSysWorkspaceSize = 0;
        matmul_tiling::PlatformInfo ascendPlatformInfo;
    };
    // end of class PromptFlashAttention
#endif
  PFA_EXTERN_C ge::graphStatus TilingPromptFlashAttentionRectification(gert::TilingContext* context);
}

#endif  // AIR_CXX_RUNTIME_V2_OP_IMPL_PROMPTFLASHATTENTION_H_
