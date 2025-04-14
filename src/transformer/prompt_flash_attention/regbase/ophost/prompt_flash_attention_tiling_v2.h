/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file prompt_flash_attention_tiling_v2.h
 * \brief
 */
#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_PROMPTFLASHATTENTION_V2_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_PROMPTFLASHATTENTION_V2_H_
#include <cstdint>
#include <vector>
#include <queue>
#include <string>
#include "exe_graph/runtime/tiling_context.h"
#include "tiling/data_copy_transpose_tiling_def.h"
#include "tiling/data_copy_transpose_tiling.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "error/ops_error.h"
#include "register/op_def_registry.h"
#include "../../ophost/prompt_flash_attention_tiling.h"

namespace optiling {

struct PFAShapeInfo {
    uint32_t b = 0;
    uint32_t n = 0;
    uint32_t s = 0;
    uint32_t d = 0;
    uint32_t h = 0;
};

std::string GetPfaDataTypeStr(ge::DataType type);
class PromptFlashAttentionTilingV2 {
public:
    platform_ascendc::PlatformAscendC ascendcPlatform;
    PromptFlashAttentionTilingV2(fe::PlatFormInfos* platFormInfo): ascendcPlatform(platFormInfo) {}
    ge::graphStatus RunBigKernelTilingWithParams(ContextParamsForPFATiling& contextKeyParams,
        uint64_t& tilingKey, uint32_t& blockDimToBeSet, PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus PromptFlashAttentionSetTilingData(gert::TilingContext* context,
        PromptFlashAttentionTilingData& tilingData);
    bool CheckNonEmptyShapeExceptions(const ContextParamsForPFATiling& contextKeyParams, const gert::StorageShape* shape,
        const std::string &sName) const;
#ifndef ASCEND_OPTILING_UT
protected:
    void PromptFlashAttentionInitOutputSplit(int64_t totalSize, PromptFlashAttentionTilingData &tilingData);
    void SetEmptyTensor(ContextParamsForPFATiling& contextKeyParams, uint64_t& tilingKey, uint32_t& blockDimToBeSet,
        PromptFlashAttentionTilingData& tilingData);
    bool CheckIODataType(ContextParamsForPFATiling& contextKeyParams);
    bool SetInputLayout(const char* layout);
    bool GetAndCheckShape(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& shapeInfo,
        const gert::StorageShape* shape, const std::string& sName) const;
    bool GetAndCheckRopeShape(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& shapeInfo,
        PFAShapeInfo& ropeShapeInfo, const gert::StorageShape* shape, const std::string& sName,
        const std::string& rName) const;
    bool SetShape(ContextParamsForPFATiling& contextKeyParams, const gert::StorageShape* shape,
        const std::string inputName, int64_t& b, int64_t& n, int64_t& s, int64_t& d, int64_t& h) const;
    bool CheckQueryOutParamsConsistency(ContextParamsForPFATiling& contextKeyParams,
        const gert::StorageShape* queryShape, const gert::StorageShape* outShape);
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
        PFAShapeInfo& prefixShapeInfo, const gert::StorageShape* queryShape,
        PromptFlashAttentionTilingData& tilingData) const;
    bool CheckKeyValuePrefixConsistency(ContextParamsForPFATiling& contextKeyParams, const gert::StorageShape* keyShape);
    bool CheckActSharedPrefix(ContextParamsForPFATiling& contextKeyParams, const uint32_t sPrefix, const uint32_t sKV);
    bool CheckPAKeyValueShape(ContextParamsForPFATiling& contextKeyParams, int64_t& keyDim1, PFAShapeInfo& queryShapeInfo,
        const gert::StorageShape* keyShape, const gert::StorageShape* valueShape, const size_t keyDim, const int32_t* blockSize,
        int64_t blockNumValid, int32_t headNumRatio);
    bool CheckPACacheShape(ContextParamsForPFATiling& contextKeyParams, const size_t keyDim, PFAShapeInfo& shapeInfo,
        const gert::StorageShape* shape, const int32_t* blockSize, int64_t blockNumValid, int32_t headNumRatio, const std::string& sName);
    bool CheckBlockTableShape(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo, PFAShapeInfo& queryRopeShapeInfo,
        const int32_t* blockSize, const gert::StorageShape* blockTableShape, PromptFlashAttentionTilingData& tilingData);
    bool CheckMaskShape(ContextParamsForPFATiling& contextKeyParams, const int32_t* sparseMode, int64_t& attenMaskBatch,
        int64_t& attenMaskS1, int64_t& attenMaskS2, bool& checkMask, const uint32_t sQ, const uint32_t sK,
        const uint32_t batchSize, std::string& strMaskShape);
    void SetSparseModeData(ContextParamsForPFATiling& contextKeyParams, const gert::StorageShape* attenMaskShape,
        PromptFlashAttentionTilingData& tilingData, const int32_t* sparseMode, const int64_t* preTokens,
        const int64_t* nextTokens);
    bool CheckMaskShapeCrossSparse(ContextParamsForPFATiling& contextKeyParams, const int32_t* sparseMode,
        const uint32_t sQ, const uint32_t sK, const uint32_t batchSize);
    bool CheckIO(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo, PFAShapeInfo& valueShapeInfo);
    bool CheckKV(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& keyShapeInfo, PFAShapeInfo& valueShapeInfo);
    bool CheckQueryAndKey(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo, 
        PFAShapeInfo& keyShapeInfo, PromptFlashAttentionTilingData& tilingData);
    bool CheckRope(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        PFAShapeInfo& keyShapeInfo, PFAShapeInfo& queryRopeShapeInfo);
    bool CheckQuant(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        PFAShapeInfo& keyShapeInfo, PromptFlashAttentionTilingData& tilingData);
    bool CheckPrefix(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo, PFAShapeInfo& keyShapeInfo, 
        PFAShapeInfo& valueShapeInfo, PromptFlashAttentionTilingData& tilingData);
    bool CheckActSeq(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo, PFAShapeInfo& keyShapeInfo);
    bool CheckActSeqLen(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        PFAShapeInfo& keyShapeInfo, PromptFlashAttentionTilingData& tilingData);
    bool CheckPATypeAndShape(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        PFAShapeInfo& queryRopeShapeInfo, PromptFlashAttentionTilingData& tilingData);
    bool CheckPseShiftTypeAndShape(ContextParamsForPFATiling& contextKeyParams, uint32_t b, uint32_t n,
        uint32_t s1, uint32_t s2);
    bool CheckInnerPrecise(ContextParamsForPFATiling& contextKeyParams, PromptFlashAttentionTilingData& tilingData);
    bool CheckMaskTypeAndShape(ContextParamsForPFATiling& contextKeyParams, PromptFlashAttentionTilingData& tilingData);
    bool CheckSparseMode(ContextParamsForPFATiling& contextKeyParams, uint32_t s, PromptFlashAttentionTilingData& tilingData);
    bool CheckPACrossover(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        PFAShapeInfo& keyShapeInfo, PromptFlashAttentionTilingData& tilingData);
    bool CheckMaskCrossover(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo, 
        PromptFlashAttentionTilingData& tilingData);
    bool CheckTNDLayoutCrossover(ContextParamsForPFATiling& contextKeyParams);
    bool ParseActualSeqLengths(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo, 
        std::vector<int64_t>& actualSeqLengths, std::vector<int64_t>& actualSeqLengthsKV);
    bool CheckMultiFeatureCrossover(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo, 
        std::vector<int64_t>& actualSeqLengths, std::vector<int64_t>& actualSeqLengthsKV, PromptFlashAttentionTilingData& tilingData);
    void SetTilingDataAttribute(ContextParamsForPFATiling& contextKeyParams, PromptFlashAttentionTilingData& tilingData);
    void GetEnableDN(ContextParamsForPFATiling& contextKeyParams, PromptFlashAttentionTilingData& tilingData,
        PFAShapeInfo& queryShapeInfo, PFAShapeInfo& valueShapeInfo, std::vector<int64_t>& actualSeqLengths,
        std::vector<int64_t>& actualSeqLengthsKV);
    void SetTilingData(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        PFAShapeInfo& queryRopeShapeInfo, PFAShapeInfo& valueShapeInfo, PromptFlashAttentionTilingData &tilingData);
    void InferTilingMod(const ContextParamsForPFATiling& contextKeyParams, std::vector<int64_t>& actualSeqLengths,
        std::vector<int64_t>& actualSeqLengthsKV, uint32_t actualSeqArrayLen, uint32_t d, uint32_t seqInnerSize,
        int32_t sparseModeVal);
    int64_t GetSInnerBlockNums(int64_t sInnerIndexStart, int64_t sInnerIndexEnd, int64_t innerBlockNums);
    int64_t GetCutBlockNums(int64_t blockSeqLengthKV, int64_t blockSeqLength, int64_t sInner, int64_t sOuter, int64_t token);
    void FixParamWithRowInvalid(int64_t& actualSeqLength, int64_t actualSeqLengthKV, int64_t& preTokensLeftUp,
        int64_t& nextTokensLeftUp) const;
    int64_t GetCalcBlockNumsOneHead(int64_t actualSeqLength, int64_t actualSeqLengthKV, uint32_t sOuterSize,
        uint32_t sInnerSize, int64_t preTokensLeftUp, int64_t nextTokensLeftUp, bool isAttenMaskUsed);
    void ComputeSplitNBSeq(PromptFlashAttentionTilingData& tilingData, uint32_t batchSize, const size_t tilingElementArrayLen,
        std::vector<int64_t>& actualSeqLengths, std::vector<int64_t>& actualSeqLengthsKV, uint32_t sOuterSize,
        uint32_t sInnerSize, double coreWightTarget, uint32_t& curCore);
    void PromptFlashAttentionSplitNBSeq(PromptFlashAttentionTilingData& tilingData, std::vector<int64_t>& actualSeqLengths,
        std::vector<int64_t>& actualSeqLengthsKV, bool isAttenMaskUsed);
    void InferSplitCoreMode();
    void InferConstantization();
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
    void GetPreNextTokensLeftUp(PromptFlashAttentionTilingData& tilingData, int64_t actualSeqLength, 
        int64_t actualSeqLengthKV, int64_t& preTokensLeftUp, int64_t& nextTokensLeftUp);
    void UpdateTilingKeyMatmulCfg(uint64_t& tilingKey);
    void UpdateTilingKeyMaskCfg(PromptFlashAttentionTilingData& tilingData, uint64_t& tilingKey);
    void UpdateTilingKeyPseCfg(PromptFlashAttentionTilingData& tilingData, uint64_t& tilingKey);
    void UpdateTilingKeyDSizeConst(PromptFlashAttentionTilingData &tilingData, uint64_t& tilingKey);
    void UpdateTilingKeyValueDSizeConst(PromptFlashAttentionTilingData &tilingData, uint64_t& tilingKey) const;
    void UpdateTilingKeySInnerConst(PromptFlashAttentionTilingData &tilingData, uint64_t& tilingKey);
    void UpdateTilingKeySOuterConst(PromptFlashAttentionTilingData &tilingData, uint64_t& tilingKey);
    void PromptFlashAttentionInitSoftmaxLseOutputSplit(int64_t totalSize, PromptFlashAttentionTilingData &tilingData);
    void UpdateTilingKeyFlag(ContextParamsForPFATiling& contextKeyParams, uint64_t& tilingKey);
    bool TilingGetTilingKeyAttentionAscendC(uint64_t& tilingKey, ContextParamsForPFATiling& contextKeyParams,
        PromptFlashAttentionTilingData &tilingData);
    bool PromptFlashAttentionApiTiling(PromptFlashAttentionTilingData& tilingData, uint32_t typeSize);
    size_t GetPFAWorkSpaceSize(PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus SetPlatMemoryInfo(ContextParamsForPFATiling& contextKeyParams);
    ge::graphStatus SetAttributeInfo(ContextParamsForPFATiling& contextKeyParams);
    ge::graphStatus CheckTensorInvalid(const ContextParamsForPFATiling& contextKeyParams) const;
    ge::graphStatus CheckSingleAttribute(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo, 
        PFAShapeInfo& keyShapeInfo, PFAShapeInfo& valueShapeInfo, PFAShapeInfo& queryRopeShapeInfo, PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus CheckCrossoverAttribute(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo, 
        PFAShapeInfo& keyShapeInfo, std::vector<int64_t>& actualSeqLengths, std::vector<int64_t>& actualSeqLengthsKV, 
        PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus AdjustTilingData(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        PromptFlashAttentionTilingData& tilingData);
    ge::graphStatus ComputeTilingData(ContextParamsForPFATiling& contextKeyParams, PFAShapeInfo& queryShapeInfo,
        uint32_t sKV, std::vector<int64_t>& actualSeqLengths, std::vector<int64_t>& actualSeqLengthsKV,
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
    bool enableIFAMLA = false;
    bool enableIFA = false;
    bool enablePFAMLA = false;
    bool enableDN = false;
    uint32_t gSize = 1;
    InputLayout inputLayout = InputLayout::BSH;
    ge::DataType inputType{ge::DT_FLOAT16};
    ge::DataType outputType{ge::DT_FLOAT16};
    ge::DataType pseShiftElemType{ge::DT_FLOAT16};
    uint32_t dataTypeSize = FLOAT32SIZE;
    uint32_t outputDataTypeSize = FLOAT32SIZE;
    uint32_t maskElemSize = FLOAT32SIZE;
    int32_t ifaBlockSizeBase = 32;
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
    int64_t actualSharedPrefixLen = 0;
    uint32_t needInit = 0U;
    uint32_t usePseShift = 0;
    // There is no S2 axis for PA. Use the change amount to normalize the S2 length in both PA and non PA scenarios
    uint32_t S2 = 0;
    int32_t blockTableDim2 = 1;
    int32_t paBlockNumSum = 1;
    uint32_t maskTypeByteNum = 0;
    uint32_t maxQuerySeq = 0;
    int64_t apiTmpSize = 1;
    uint32_t softmaxDataTypeNZ_ = FLOAT32SIZE;
    uint32_t softmaxDataTypeSize = FLOAT32SIZE; // BF16 calculates through FP32
    platform_ascendc::SocVersion curShortSocName;
    uint32_t dataTypeSize_ = 4;
    uint32_t layoutType = 0;
    uint32_t paLayoutType = 0;
    int64_t sparsePreTokens = 0;
    int64_t sparseNextTokens = 0;
    int32_t sparseModeVal = 0;
    SplitCoreMode splitCoreMode = SplitCoreMode::SPLIT_NBS_VECTOR;
    bool isConstantization = false;
    uint32_t splitD = 0;
    uint32_t splitS2 = 1; // It can only be 0 when the D axis is split
    int32_t innerPrecise = HIGH_PERFORMANCE;
    uint32_t sOuterFactorTiling = 0;
    uint32_t softmaxSInnerFactorTiling = 0;
    uint32_t softmaxSOuterFactorTiling = 0;
    size_t defaultSysWorkspaceSize = 0;
    matmul_tiling::PlatformInfo ascendPlatformInfo;
#endif
};
}

#endif  // AIR_CXX_RUNTIME_V2_OP_IMPL_PROMPTFLASHATTENTION_V2_H_
