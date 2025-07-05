/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License. 
 */

/*!
 * \file kernel_mla_prolog_vec_s1_cub_s2.h
 * \brief
 */

#ifndef KERNEL_MLA_PROLOG_VEC_S1_CUB_S2_H
#define KERNEL_MLA_PROLOG_VEC_S1_CUB_S2_H

#include "mla_prolog_comm.h"
#include "service_matmul.h"
#include "service_rms_norm.h"
#include "service_gather_sin_cos.h"
#include "service_rotary_position_embedding.h"
#include "service_scatter_cache.h"
#include "service_dequant.h"
#include "service_dynamic_quant.h"

namespace MlaProlog {

constexpr int qCCoreNum = 8; // 算力分组方案QC占用8核
constexpr int qRCoreNum = 4; // 算力分组方案QR占用4核

template <typename T>
__aicore__ inline T Align(T num, T rnd)
{
    return (((rnd) == 0) ? 0 : (((num) + (rnd)-1) / (rnd) * (rnd)));
}

constexpr auto GetMmCfgNorm(int sm, int sn, int sk, int bm, int bn, int bk) {
    auto CFG = CFG_NORM;
    CFG.singleCoreM = sm;
    CFG.singleCoreN = sn;
    CFG.singleCoreK = sk;
    CFG.basicM = bm;
    CFG.basicN = bn;
    CFG.basicK = bk;
    CFG.enUnitFlag = false;

    CFG.enableSetBias = false;
    CFG.enableQuantVector = false;
    CFG.enableSetDefineData = false;
    return CFG; 
}

constexpr auto GetMmCfgMdl(int sm, int sn, int sk, int bm, int bn, int bk) {
    auto CFG = CFG_MDL;
    CFG.singleCoreM = sm;
    CFG.singleCoreN = sn;
    CFG.singleCoreK = sk;
    CFG.basicM = bm;
    CFG.basicN = bn;
    CFG.basicK = bk;
    CFG.enUnitFlag = false;
    CFG.baseMN = 1;

    CFG.enableSetBias = false;
    CFG.enableQuantVector = false;
    CFG.enableSetDefineData = false;
    return CFG;
}

constexpr auto GetMmCfgMdlUniflag(int sm, int sn, int sk, int bm, int bn, int bk) {
    auto CFG = CFG_MDL;
    CFG.singleCoreM = sm;
    CFG.singleCoreN = sn;
    CFG.singleCoreK = sk;
    CFG.basicM = bm;
    CFG.basicN = bn;
    CFG.basicK = bk;
    CFG.enUnitFlag = true;

    CFG.enableSetBias = false;
    CFG.enableQuantVector = false;
    CFG.enableSetDefineData = false;
    return CFG;
}

constexpr static auto GetMMCqCkvKrTiling(const MatmulApiStaticTiling& mmTiling) {
    auto tiling = mmTiling;
    tiling.stepM = 1;   // 1: step 1
    tiling.stepN = 1;   // 1: step 1
    tiling.stepKa = 4;  // 4: step 4
    tiling.stepKb = 4;  // 4: step 4
    tiling.depthA1 = 8;  // 8: depth 8
    tiling.depthB1 = 8;  // 8: depth 8
    return tiling;
}

constexpr static auto GetMMQcQrTiling(const MatmulApiStaticTiling& mmTiling) {
    auto tiling = mmTiling;
    tiling.stepM = 1;   // 1: step 1
    tiling.stepN = 1;   // 1: step 1
    tiling.stepKa = 24;   // 24: step 24
    tiling.stepKb = 4;   // 4: step 4
    tiling.depthA1 = 24;    // 24: depth 24
    tiling.depthB1 = 8;   //8: depth 8
    return tiling;
}

constexpr static auto GetMMQnTiling(const MatmulApiStaticTiling& mmTiling) {
    auto tiling = mmTiling;
    tiling.stepM = 1;   // 1: step 1
    tiling.stepN = 2;   // 2: step 2
    tiling.stepKa = 1;   // 1: step 1
    tiling.stepKb = 1;   // 1: step 1
    tiling.depthA1 = 1;   //1: depth 1
    tiling.depthB1 = 4;   //4: depth 4
    return tiling;
}

template<typename T>
constexpr static auto GetCfgCqCkvKr() {
    constexpr int64_t singleCoreM = 128;
    constexpr int64_t singleCoreN = 128;
    constexpr int64_t singleCoreK = 7168;
    constexpr int64_t basicM = 128;
    constexpr int64_t basicN = 128;
    constexpr int64_t basicKInt8 = 256; // 256: 128KB / (128 max baseN * 4 stepK * sizeof(type))
    constexpr int64_t basicKFloat16 = 128; // 128: 128KB / (128 max baseN * 4 stepK * sizeof(type))

    if constexpr (sizeof(T) == sizeof(int8_t)) {
        return GetMmCfgMdl(singleCoreM, singleCoreN, singleCoreK, basicM, basicN, basicKInt8);
    } else {
        return GetMmCfgMdl(singleCoreM, singleCoreN, singleCoreK, basicM, basicN, basicKFloat16);
    }
}

template <typename MLAPT>
class MlaPrologVecS1CubS2 {
public:
    __aicore__ inline MlaPrologVecS1CubS2(TPipe* pipe, const MlaPrologTilingData* __restrict tilingData,
                                          const MlaPrologBaseParams* __restrict baseParams)
        : pipe_(pipe), tilingData_(tilingData), baseParams_(baseParams) {}

    __aicore__ inline void Init(__gm__ uint8_t *tokenX, __gm__ uint8_t *weightDq, __gm__ uint8_t *weightUqQr,
                                __gm__ uint8_t *weightUk, __gm__ uint8_t *weightDkvKr,
                                __gm__ uint8_t *rmsnormGammaCq, __gm__ uint8_t *rmsnormGammaCkv,
                                __gm__ uint8_t *ropeSin, __gm__ uint8_t *ropeCos,
                                __gm__ uint8_t *cacheIndex, __gm__ uint8_t *kvCache, __gm__ uint8_t *krCache,
                                __gm__ uint8_t *dequantScaleX, __gm__ uint8_t *dequantScaleWDq,
                                __gm__ uint8_t *deqScaleQcQrW, __gm__ uint8_t * dequantScaleWDkvkr,
                                __gm__ uint8_t *quantScaleCkv, __gm__ uint8_t *quantScaleCkr,__gm__ uint8_t *smoothScaleCq,
                                __gm__ uint8_t *queryOut, __gm__ uint8_t *queryRopeOut, __gm__ uint8_t *dequantScaleQNopeOut, __gm__ uint8_t *workspace);
    __aicore__ inline void Process();

private:
    __aicore__ inline void MMParamInit();
    __aicore__ inline void UpdateStepBatchParams(int64_t curStepBatchSize);
    __aicore__ inline void MatmulCq(int64_t tokenXOffset, int64_t weightDqOffset, int64_t cqResOffset);
    __aicore__ inline void MatmulCkvKr(int64_t tokenXOffset, int64_t weightDkvKrOffset, int64_t ckvKrResOffset);
    __aicore__ inline void MatmulQcQr(int64_t weightUqQrOffset,int64_t qcQrResOffset);
    __aicore__ inline void MatmulQc(int64_t weightUqQrOffset,int64_t qcQrResOffset);
    __aicore__ inline void MatmulQr(int64_t weightUqQrOffset,int64_t qcQrResOffset);
    __aicore__ inline void MatmulQcQrWightPreload(int64_t weightUqQrOffset);
    __aicore__ inline void MatmulQnWightPreload(int64_t weightUkOffset, int64_t mmQnLoopTime);
    __aicore__ inline void MatmulQn(int64_t qcOffset, int64_t weightUkOffset, int64_t qnResOffset, int64_t mmQnLoopTime, bool needQnDynamicQuant);
    __aicore__ inline void GetSinCos(int64_t tokenIndex, int64_t curVecToken, int64_t batchOffset, int64_t curStepBatchSize);
    __aicore__ inline void RmsNormCq(int64_t tokenIndex, int64_t rmsNormCqOffset, int64_t curVecToken, int64_t curBlockTokenOffset);
    __aicore__ inline void RmsNormRopeScatterCkvKr(int64_t tokenIndex, int64_t rmsNormCkvOffset, int64_t ropeKrOffset, int64_t curVecToken);
    __aicore__ inline void RopeQr(int64_t ropeQrOffset, int64_t ropeQrResOffset, int64_t curVecToken);
    __aicore__ inline void RopeQrSplitN(int64_t ropeQrOffset, int64_t ropeQrResOffset);
    __aicore__ inline void RopeQrPostProcess(int64_t batchOffset, int64_t curStepBatchSize, int64_t numHeadOffset, int64_t mmQnLoopTime);
    __aicore__ inline void MatlulQnDynamicQuant(int64_t batchOffset, int64_t curStepBatchSize, int64_t numHeadOffset, int64_t mmQnLoopTime);
    __aicore__ inline void MatmulQnPreDequant(int64_t mmQnPreDequantOffset, int64_t mmQnPreDequantResOffset, int64_t curVecToken);
    // 低时延算力分组场景
    __aicore__ inline void MatmulQnPreDequantSplitN(int64_t mmQnPreDequantOffset, int64_t mmQnPreDequantResOffset, int64_t qcQrScaleOffset);
    // 高吞吐dequant优化场景
    __aicore__ inline void MatmulQnPreDequantSplitN(int64_t mmQnPreDequantOffset, int64_t mmQnPreDequantResOffset);
    __aicore__ inline void ComputeAiVOffset(int64_t &curVecToken, int64_t &curBlockTokenOffset, int64_t &rmsNormCqOffset, int64_t &rmsNormCkvOffset, 
                                        int64_t &ropeKrOffset, int64_t &mmQnPreDequantOffset, int64_t &mmQnPreDequantResOffset, int64_t &ropeQrOffset, 
                                        int64_t &ropeQrResOffset, int64_t batchOffset);
    __aicore__ inline void MatmulQnPreDequantAndRopeQrSplintN(int64_t mmQnPreDequantOffset, int64_t mmQnPreDequantResOffset,
                                                            int64_t ropeQrOffset, int64_t ropeQrResOffset, bool needQnDynamicQuant);
    __aicore__ inline void MatmulQnDynamicQuantAndRopeProcess(int64_t batchOffset, int64_t curStepBatchSize, int64_t numHeadOffset, int64_t mmQnLoopTime);

public:
    using mmInputType = typename MLAPT::mmInputType;
    using mmQcQrInputType = typename MLAPT::mmQcQrInputType;
    using mmQnInputType = typename MLAPT::mmQnInputType;
    using mmCqOutputType = typename MLAPT::mmCqOutputType;
    using mmCkvKrOutputType = typename MLAPT::mmCkvKrOutputType;
    using mmQcQrOutputType = typename MLAPT::mmQcQrOutputType;
    using mmQnOutputType = typename MLAPT::mmQnOutputType;
    using rmsNormGammaType = typename MLAPT::rmsNormGammaType;
    using rmsNormComputType = typename MLAPT::rmsNormComputType;
    using rmsNormCqOutputType = typename MLAPT::rmsNormCqOutputType;
    using rmsNormCkvOutputType = typename MLAPT::rmsNormCkvOutputType;
    using ropeSinCosType = typename MLAPT::ropeSinCosType;
    using ropeComputType = typename MLAPT::ropeComputType;
    using ropeOutputType = typename MLAPT::ropeOutputType;
    using kvCacheType = typename MLAPT::kvCacheType;
    using krCacheType = typename MLAPT::krCacheType;
    using dequantScaleQNopeType = typename MLAPT::dequantScaleQNopeType;

#ifdef USE_MM_API_MLAP
    typedef MatmulType<TPosition::A1, CubeFormat::NZ, mmInputType, true> aCqCkvKrType;
    typedef MatmulType<TPosition::B1, CubeFormat::NZ, mmInputType, true> bCqCkvKrType;
    typedef MatmulType<TPosition::GM, CubeFormat::ND, mmCqOutputType> cCqCkvKrType;
    typedef MatmulType<TPosition::GM, CubeFormat::ND, mmInputType> biasCqCkvKrType;
    // singleM\K 不能同时等于baseM/K，进入L0缓存分支，当前调用写法支持不了（一些flag无法置位，这里single值配置不会影响其他mm计算）
    constexpr static auto CFGCqCkvKr = GetCfgCqCkvKr<mmInputType>();
    constexpr static auto mmCqCkvKrTiling = GetMatmulApiTiling<aCqCkvKrType, bCqCkvKrType, cCqCkvKrType, biasCqCkvKrType>(CFGCqCkvKr);
    constexpr static auto mmCqCkvKrTilingUpdate = GetMMCqCkvKrTiling(mmCqCkvKrTiling);
    using mmCqCkvKrType = MatmulImpl<aCqCkvKrType, bCqCkvKrType, cCqCkvKrType, biasCqCkvKrType, mmCqCkvKrTilingUpdate>;

    typedef MatmulType<TPosition::A1, CubeFormat::NZ, mmQcQrInputType, true> aQcQrType;
    typedef MatmulType<TPosition::B1, CubeFormat::NZ, mmQcQrInputType, true> bQcQrType;
    typedef MatmulType<TPosition::GM, CubeFormat::ND, mmQcQrOutputType> cQcQrType;
    typedef MatmulType<TPosition::GM, CubeFormat::ND, mmQcQrInputType> biasQcQrType;
    constexpr static auto CFGQcQr = GetMmCfgMdl(128, 1536, 1536, 128, 256, 128);
    constexpr static auto mmQcQrTiling = GetMatmulApiTiling<aQcQrType, bQcQrType, cQcQrType, biasQcQrType>(CFGQcQr);
    constexpr static auto mmQcQrTilingUpdate = GetMMQcQrTiling(mmQcQrTiling);
    using mmQcQrType = MatmulImpl<aQcQrType, bQcQrType, cQcQrType, biasQcQrType, mmQcQrTilingUpdate>;

    typedef MatmulType<TPosition::A1, CubeFormat::NZ, mmQnInputType, true> aQnType;
    typedef MatmulType<TPosition::B1, CubeFormat::NZ, mmQnInputType, true> bQnType;
    typedef MatmulType<TPosition::GM, CubeFormat::ND, mmQnOutputType> cQnType;
    typedef MatmulType<TPosition::GM, CubeFormat::ND, mmQnInputType> biasQnType;
    constexpr static auto CFGQn = GetMmCfgMdlUniflag(128, 512, 128, 128, 128, 128);
    constexpr static auto mmQnTiling = GetMatmulApiTiling<aQnType, bQnType, cQnType, biasQnType>(CFGQn);
    constexpr static auto mmQnTilingUpdate = GetMMQnTiling(mmQnTiling);
    using mmQnType = MatmulImpl<aQnType, bQnType, cQnType, biasQnType, mmQnTilingUpdate>;

    mmCqCkvKrType mmCqCkvKr_;
    mmQcQrType mmQcQr_;
    mmQnType mmQn_;
#else
    MMBufParams<mmInputType, float> mmBuf_{};
#endif

    MMParams mmCqParam_;
    MMParams mmCkvKrParam_;
    MMParams mmQcQrParam_;
    MMParams mmQnParam_;

private:
    TPipe* pipe_;
    const MlaPrologTilingData* __restrict tilingData_;
    const MlaPrologBaseParams* __restrict baseParams_;
    uint32_t blockIdx_ = 0U;
    uint32_t cubeBlockIdx_ = 0U; // AIV上使用AIC的blockIdx
    int64_t vectorRow_ = 1;
    int64_t curVectorBlockNum_;
    int64_t vectorCoreNum_;
    uint32_t curStepVecFrontToken_;
    uint32_t curStepVecFrontListNum_;
    uint32_t curStepVecBackToken_;
    uint32_t curVecTokenMax_;
    bool enableSmoothScalesCq_;

    template <bool EnableDequantOpt, bool enableGroupComputeOpt, typename Enable = void>
    struct DequantTool {};

    template <bool EnableDequantOpt, bool enableGroupComputeOpt>
    struct DequantTool<EnableDequantOpt, enableGroupComputeOpt, std::enable_if_t<EnableDequantOpt || enableGroupComputeOpt>> {
        GlobalTensor<float> deQuantScaleCqGm_;
        TBuf<TPosition::VECCALC> deQuantScaleCqBuffer_;  // 用于临时存储每一行的Scale，以及汇总最终每一行的Scale参数
        LocalTensor<float> deQuantScaleCqLocal_;
        __aicore__ inline DequantTool() {}
    };

    // 算子分组开关
    DequantTool<MLAPT::enableDequantOpt, MLAPT::enableGroupComputeOpt> dequantTool_;

    // GM
    GlobalTensor<mmInputType> tokenXGm_;
    GlobalTensor<mmInputType> weightDqGm_;
    GlobalTensor<mmQcQrInputType> weightUqQrGm_;
    GlobalTensor<mmQnInputType> weightUkGm_;
    GlobalTensor<mmInputType> weightDkvKrGm_;
    GlobalTensor<rmsNormGammaType> rmsnormGammaCqGm_;
    GlobalTensor<rmsNormGammaType> rmsnormGammaCkvGm_;
    GlobalTensor<ropeSinCosType> ropeSinGm_;
    GlobalTensor<ropeSinCosType> ropeCosGm_;
    GlobalTensor<int64_t> cacheIndexGm_;
    GlobalTensor<kvCacheType> kvCacheGm_;
    GlobalTensor<krCacheType> krCacheGm_;
    GlobalTensor<ropeOutputType> qrOutGm_;

    GlobalTensor<float> dequantScaleXGm_;
    GlobalTensor<float> dequantScaleWDqGm_;
    GlobalTensor<float> dequantScaleWDkvkrGm_;
    GlobalTensor<float> smoothScaleCqGm_;
    GlobalTensor<float> deqScaleQcQrW_; // per-channel反量化参数
    GlobalTensor<float> quantScaleCkvGm_;
    GlobalTensor<float> quantScaleCkrGm_;

    GlobalTensor<rmsNormCqOutputType> rmsNormCqResGm_;
    GlobalTensor<mmCqOutputType> mmCqResGm_;
    GlobalTensor<mmCkvKrOutputType> mmCkvKrResGm_;
    GlobalTensor<mmQcQrOutputType> mmQcQrResGm_;
    GlobalTensor<mmQnInputType> mmQcQrResDequantGm_;
    GlobalTensor<mmQnOutputType> mmQnResGm_;
    GlobalTensor<dequantScaleQNopeType> dequantScaleQNopeGm_;
    GlobalTensor<kvCacheType> queryOutGm_;

    float deQuantScaleCq_[8] = {0};  // aiv为2时，每个vector处理token数的最大值

    // UB
    TQue<QuePosition::VECOUT, 1> rmsNormCqOutQueue_;
    TQue<QuePosition::VECOUT, 1> ropeQrOutQueue_;
    TQue<QuePosition::VECOUT, 1> scatterOutputQueue_;

    TBuf<TPosition::VECCALC> sincosBuffer_;
    TBuf<TPosition::VECCALC> shareBuffer_;

    LocalTensor<ropeComputType> cosLocal_;
    LocalTensor<ropeComputType> sinLocal_;
#ifdef USE_MM_API_MLAP
    TBuf<TPosition::A1> aBufL1_;
    TBuf<TPosition::B1> bBufL1_;
    LocalTensor<mmInputType> aL1Tensor_;
    LocalTensor<mmInputType> bL1Tensor_;
    MMBufParams bufParam_;
#else
    TBuf<TPosition::A1> aBufL1_;
    TBuf<TPosition::A1> bBufL1_;
    TBuf<TPosition::A2> tmpBufL0A_;
    TBuf<TPosition::B2> tmpBufL0B_;
    TBuf<TPosition::CO1> tmpBufL0C_;
#endif
};

template<typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::Init(__gm__ uint8_t *tokenX, __gm__ uint8_t *weightDq,
                                                        __gm__ uint8_t *weightUqQr, __gm__ uint8_t *weightUk,
                                                        __gm__ uint8_t *weightDkvKr, __gm__ uint8_t *rmsnormGammaCq,
                                                        __gm__ uint8_t *rmsnormGammaCkv, __gm__ uint8_t *ropeSin,
                                                        __gm__ uint8_t *ropeCos, __gm__ uint8_t *cacheIndex,
                                                        __gm__ uint8_t *kvCache, __gm__ uint8_t *krCache,
                                                        __gm__ uint8_t *dequantScaleX, __gm__ uint8_t *dequantScaleWDq,
                                                        __gm__ uint8_t *deqScaleQcQrW, __gm__ uint8_t *dequantScaleWDkvkr,
                                                        __gm__ uint8_t *quantScaleCkv, __gm__ uint8_t *quantScaleCkr,
                                                        __gm__ uint8_t *smoothScaleCq, __gm__ uint8_t *queryOut,
                                                        __gm__ uint8_t *queryRopeOut, __gm__ uint8_t *dequantScaleQNopeOut,
                                                        __gm__ uint8_t *workspace) {

    blockIdx_ = GetBlockIdx(); // cube:0-23  vec:0-47
    if ASCEND_IS_AIV {
        cubeBlockIdx_ = blockIdx_ >> 1;
    } else {
        cubeBlockIdx_ = blockIdx_;
    }
    curVectorBlockNum_ = int64_t(baseParams_->stepBatchSize);
    vectorCoreNum_ = int64_t(baseParams_->vectorBlockNum); // aivNum 48
    curVecTokenMax_ = (curVectorBlockNum_ + vectorCoreNum_ - 1) / vectorCoreNum_;
    enableSmoothScalesCq_ = smoothScaleCq == nullptr ? false : true;

    MMParamInit();

    // GM
    tokenXGm_.SetGlobalBuffer((__gm__ mmInputType *)tokenX);
    weightDqGm_.SetGlobalBuffer((__gm__ mmInputType *)weightDq);   // NZ
    weightUqQrGm_.SetGlobalBuffer((__gm__ mmQcQrInputType *)weightUqQr);   // NZ
    weightUkGm_.SetGlobalBuffer((__gm__ mmQnInputType *)weightUk);
    weightDkvKrGm_.SetGlobalBuffer((__gm__ mmInputType *)weightDkvKr);  // NZ
    rmsnormGammaCqGm_.SetGlobalBuffer((__gm__ rmsNormGammaType *)rmsnormGammaCq);
    rmsnormGammaCkvGm_.SetGlobalBuffer((__gm__ rmsNormGammaType *)rmsnormGammaCkv);
    ropeSinGm_.SetGlobalBuffer((__gm__ ropeSinCosType *)ropeSin);
    ropeCosGm_.SetGlobalBuffer((__gm__ ropeSinCosType *)ropeCos);
    cacheIndexGm_.SetGlobalBuffer((__gm__ int64_t *)cacheIndex);
    kvCacheGm_.SetGlobalBuffer((__gm__ kvCacheType *)kvCache);
    krCacheGm_.SetGlobalBuffer((__gm__ krCacheType *)krCache);
    qrOutGm_.SetGlobalBuffer((__gm__ ropeOutputType *)queryRopeOut);
    if constexpr (std::is_same<mmInputType, int8_t>::value) {
        dequantScaleXGm_.SetGlobalBuffer((__gm__ float *)dequantScaleX);
        dequantScaleWDqGm_.SetGlobalBuffer((__gm__ float *)dequantScaleWDq);
        dequantScaleWDkvkrGm_.SetGlobalBuffer((__gm__ float *)dequantScaleWDkvkr);
    }
    if constexpr (std::is_same<mmQcQrInputType, int8_t>::value) {
        smoothScaleCqGm_.SetGlobalBuffer((__gm__ float *)smoothScaleCq);
        deqScaleQcQrW_.SetGlobalBuffer((__gm__ float *)deqScaleQcQrW);
        quantScaleCkvGm_.SetGlobalBuffer((__gm__ float *)quantScaleCkv);
        quantScaleCkrGm_.SetGlobalBuffer((__gm__ float *)quantScaleCkr);
    }
    // workspace
    int64_t workspaceOffset = 0;
    if constexpr (MLAPT::enableGroupComputeOpt || MLAPT::enableDequantOpt) {
        dequantTool_.deQuantScaleCqGm_.SetGlobalBuffer((__gm__ float *)(workspace + workspaceOffset));
        workspaceOffset += baseParams_->stepBatchSize * ALIGN_BLOCK_SIZE;
    }

    // MlaProlog 修改workspace支持int32出
    mmCqResGm_.SetGlobalBuffer((__gm__ mmCqOutputType *)(workspace + workspaceOffset));         // bf16   32 * 1536
    if constexpr (!std::is_same<rmsNormCqOutputType, mmCqOutputType>::value) {
        workspaceOffset += int64_t(baseParams_->stepBatchSize) * int64_t(baseParams_->headSizeCq) * sizeof(mmCqOutputType);
    }
    rmsNormCqResGm_.SetGlobalBuffer(
        (__gm__ rmsNormCqOutputType *)(workspace + workspaceOffset));
    workspaceOffset += int64_t(baseParams_->stepBatchSize) * int64_t(baseParams_->headSizeCq) * sizeof(rmsNormCqOutputType);
    mmCkvKrResGm_.SetGlobalBuffer((__gm__ mmCkvKrOutputType *)(workspace + workspaceOffset));

    workspaceOffset += int64_t(baseParams_->stepBatchSize) *
                       int64_t(baseParams_->headSizeCkv + baseParams_->dimHeadRope) *
                       sizeof(mmCkvKrOutputType);
    mmQcQrResGm_.SetGlobalBuffer((__gm__ mmQcQrOutputType *)(workspace + workspaceOffset));     // bf16   32 * 32 * (128+64)
    if constexpr (std::is_same<mmQcQrInputType, int8_t>::value) {
        workspaceOffset += int64_t(baseParams_->stepBatchSize) *
                           int64_t(baseParams_->headSizeQc + baseParams_->headSizeQr) * sizeof(mmQcQrOutputType);
    }
    mmQcQrResDequantGm_.SetGlobalBuffer((__gm__ mmQnInputType *)(workspace + workspaceOffset));

    if constexpr (std::is_same<mmInputType, int8_t>::value && std::is_same<kvCacheType, int8_t>::value) {
        workspaceOffset += int64_t(baseParams_->stepBatchSize) * int64_t(baseParams_->numHeadSize) *
                           int64_t(baseParams_->dimHeadSizeQc) * sizeof(mmQnInputType);
        mmQnResGm_.SetGlobalBuffer((__gm__ mmQnOutputType *)(workspace + workspaceOffset));
        dequantScaleQNopeGm_.SetGlobalBuffer((__gm__ dequantScaleQNopeType *)dequantScaleQNopeOut);
        queryOutGm_.SetGlobalBuffer((__gm__ kvCacheType *)queryOut);
    } else {
        mmQnResGm_.SetGlobalBuffer((__gm__ mmQnOutputType *)queryOut);
    }

    if ASCEND_IS_AIV {
        pipe_->InitBuffer(rmsNormCqOutQueue_, 1,
            vectorRow_ * baseParams_->headSizeCq * sizeof(rmsNormCqOutputType));   // [1, 1536] bf16
        pipe_->InitBuffer(scatterOutputQueue_, 1,
            vectorRow_ * baseParams_->headSizeCkv * sizeof(kvCacheType)); // [1, 512] bf16
        
        if constexpr (MLAPT::enableDequantOpt) {
            // 在ropeQr进行切N处理后，会复用shareBuffer的内存，不需要额外申请
            // 开启开关后会按照head切分rope qr，此时需要加载一半batchsize数量的sin和cos值
            // 需要2倍的空间分别存储sin和cos
            pipe_->InitBuffer(sincosBuffer_, 2 * baseParams_->dimHeadRope * sizeof(ropeComputType) * ((baseParams_->stepBatchSize + 1) / 2));
        } else {
            pipe_->InitBuffer(ropeQrOutQueue_, 1, baseParams_->headSizeQr * sizeof(ropeOutputType)); // [128, 64] bf16
            // 需要2倍的空间分别存储sin和cos
            pipe_->InitBuffer(sincosBuffer_, 2 * baseParams_->dimHeadRope * sizeof(ropeComputType) * curVecTokenMax_); // [2, 64] float
        }

        if constexpr (MLAPT::enableDequantOpt || MLAPT::enableGroupComputeOpt) {
            pipe_->InitBuffer(dequantTool_.deQuantScaleCqBuffer_, baseParams_->stepBatchSize * ALIGN_BLOCK_SIZE);
            dequantTool_.deQuantScaleCqLocal_ = dequantTool_.deQuantScaleCqBuffer_.template Get<float>();
        }

        if constexpr (MLAPT::enableDequantOpt) {
            cosLocal_ = sincosBuffer_.Get<ropeComputType>();
            sinLocal_ = cosLocal_[baseParams_->dimHeadRope * ((baseParams_->stepBatchSize + 1) / 2)];
        } else {
            cosLocal_ = sincosBuffer_.Get<ropeComputType>();
            sinLocal_ = cosLocal_[baseParams_->dimHeadRope * curVecTokenMax_];
        }
        // 由于shareBuffer属于各个vector操作临时申请内存的区域内存使用不固定，建议shareBuffer始终放在最后，防止写入shareBuffer越界导致前面固定申请的UB内存被踩。
        pipe_->InitBuffer(shareBuffer_, baseParams_->ubBufferSize); // 除 sincos 外的 sharebuffer 共享，不会同时使用
    } else {
#ifdef USE_MM_API_MLAP
        pipe_->InitBuffer(aBufL1_, L1_A_SIZE * 2);
        pipe_->InitBuffer(bBufL1_, L1_B_SIZE * 2);
        mmCqCkvKr_.SetSubBlockIdx(0);
        mmCqCkvKr_.Init(&tilingData_->bmm1TilingData, pipe_);
        mmQcQr_.SetSubBlockIdx(0);
        mmQcQr_.Init(&tilingData_->bmm3TilingData, pipe_);
        mmQn_.SetSubBlockIdx(0);
        mmQn_.Init(&tilingData_->bmm4TilingData, pipe_);

        SetFlag<HardEvent::MTE1_MTE2>(A_EVENT0);
        SetFlag<HardEvent::MTE1_MTE2>(A_EVENT1);
        SetFlag<HardEvent::MTE1_MTE2>(B_EVENT0);
        SetFlag<HardEvent::MTE1_MTE2>(B_EVENT1);
        aL1Tensor_ = aBufL1_.Get<mmInputType>();
        bL1Tensor_ = bBufL1_.Get<mmInputType>();
        bufParam_.aL1BufAddr = aBufL1_.GetBufferAddr(aL1Tensor_.GetBufferHandle());
        bufParam_.bL1BufAddr = bBufL1_.GetBufferAddr(bL1Tensor_.GetBufferHandle());;
#else
        pipe_->InitBuffer(aBufL1_, L1_A_SIZE * 2);
        pipe_->InitBuffer(bBufL1_, L1_B_SIZE * 2);
        pipe_->InitBuffer(tmpBufL0A_, L0A_PP_SIZE * 2); // 64K
        pipe_->InitBuffer(tmpBufL0B_, L0B_PP_SIZE * 2); // 64K
        pipe_->InitBuffer(tmpBufL0C_, L0C_PP_SIZE * 2); // 128K
        SetFlag<HardEvent::MTE1_MTE2>(A_EVENT0);
        SetFlag<HardEvent::MTE1_MTE2>(A_EVENT1);
        SetFlag<HardEvent::MTE1_MTE2>(B_EVENT0);
        SetFlag<HardEvent::MTE1_MTE2>(B_EVENT1);

        SetFlag<HardEvent::M_MTE1>(L0A_EVENT0);
        SetFlag<HardEvent::M_MTE1>(L0A_EVENT1);
        SetFlag<HardEvent::M_MTE1>(L0B_EVENT0);
        SetFlag<HardEvent::M_MTE1>(L0B_EVENT1);

        SetFlag<HardEvent::FIX_M>(L0C_EVENT0);
        SetFlag<HardEvent::FIX_M>(L0C_EVENT1);

        mmBuf_.aL1Tensor = aBufL1_.Get<mmInputType>();
        mmBuf_.bL1Tensor = bBufL1_.Get<mmInputType>();
        mmBuf_.aL0TensorPingPong = tmpBufL0A_.Get<mmInputType>();
        mmBuf_.bL0TensorPingPong = tmpBufL0B_.Get<mmInputType>();
        mmBuf_.cL0TensorPingPong = tmpBufL0C_.Get<float>();
#endif
    }
}

template<typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MMParamInit() {
#ifndef USE_MM_API_MLAP
    mmBuf_.aL1BufIter = 0;
    mmBuf_.bL1BufIter = 0;
    mmBuf_.aL0BufIter = 0;
    mmBuf_.bL0BufIter = 0;
    mmBuf_.cL0BufIter = 0;

    mmCqParam_.kL1SplitSize = 512;
    mmCqParam_.kSplitSize = 256;

    mmCkvKrParam_.kL1SplitSize = 512;
    mmCkvKrParam_.kSplitSize = 256;

    if constexpr (std::is_same<mmQcQrInputType, int8_t>::value) {
        mmQcQrParam_.kL1SplitSize = 512;
        mmQcQrParam_.kSplitSize = 128;
    } else {
        mmQcQrParam_.kL1SplitSize = 256;
        mmQcQrParam_.kSplitSize = 64;
    }

    mmQnParam_.nSplitSize = 128;
#endif
    mmCqParam_.m = baseParams_->stepBatchSize; // 32
    if (cubeBlockIdx_ == baseParams_->mm1BlockNum - 1) {
        mmCqParam_.n = baseParams_->headSizeCq - baseParams_->mm1SingleCoreN * cubeBlockIdx_;
    } else {
        mmCqParam_.n = baseParams_->mm1SingleCoreN; // 1536 / 24 = 64
    }
    mmCqParam_.k = baseParams_->headSizeX; // 7168
    mmCqParam_.needSetOrgShape = 1;
    mmCqParam_.orgM = mmCqParam_.m;
    mmCqParam_.orgN = mmCqParam_.n;
    mmCqParam_.orgKa = mmCqParam_.k;
    mmCqParam_.orgKb = mmCqParam_.k;
    mmCqParam_.orgKc = baseParams_->headSizeCq;  // 1536
    mmCqParam_.orgM = mmCqParam_.m;
    mmCqParam_.baseK = (sizeof(mmInputType) == sizeof(int8_t)) ? 256 : 128; // 128KB / (128 max baseN * 4 stepK * sizeof(type))
    mmCqParam_.baseN = 128;
    mmCqParam_.stepK = 4;

    mmCkvKrParam_.m = baseParams_->stepBatchSize; // 32
    if (cubeBlockIdx_ == baseParams_->mm2BlockNum - 1) {
        mmCkvKrParam_.n = baseParams_->headSizeCkv + baseParams_->headSizeKr - baseParams_->mm2SingleCoreN * cubeBlockIdx_;
    } else {
        mmCkvKrParam_.n = baseParams_->mm2SingleCoreN;
    }
    mmCkvKrParam_.k = baseParams_->headSizeX; // 7168
    mmCkvKrParam_.needSetOrgShape = 1;
    mmCkvKrParam_.orgM = mmCkvKrParam_.m;
    mmCkvKrParam_.orgN = mmCkvKrParam_.n;
    mmCkvKrParam_.orgKa = mmCkvKrParam_.k;
    mmCkvKrParam_.orgKb = mmCkvKrParam_.k;
    mmCkvKrParam_.orgKc = (baseParams_->headSizeCkv + baseParams_->dimHeadRope);  // 576
    mmCkvKrParam_.baseK = (sizeof(mmInputType) == sizeof(int8_t)) ? 256 : 128; // 128KB / (128 max baseN * 4 stepK * sizeof(type))
    mmCkvKrParam_.baseN = 128;
    mmCkvKrParam_.stepK = 4;

    mmQcQrParam_.m = baseParams_->stepBatchSize; // 32
    if constexpr (MLAPT::enableGroupComputeOpt) {
        // 算力分组仅考虑G8 Qc Qr(8+4核), n固定128, 这里不处理尾核
        mmQcQrParam_.n = baseParams_->mm3SingleCoreN;
    } else {
        if (cubeBlockIdx_ == baseParams_->mm3BlockNum - 1) {
            mmQcQrParam_.n = baseParams_->headSizeQc + baseParams_->headSizeQr - baseParams_->mm3SingleCoreN * cubeBlockIdx_;
        } else {
            mmQcQrParam_.n = baseParams_->mm3SingleCoreN;
        }
    }

    mmQcQrParam_.k = baseParams_->headSizeCq; // 1536
    mmQcQrParam_.needSetOrgShape = 1;
    mmQcQrParam_.orgM = mmQcQrParam_.m;
    mmQcQrParam_.orgN = mmQcQrParam_.n;
    mmQcQrParam_.orgKa = mmQcQrParam_.k;
    mmQcQrParam_.orgKb = mmQcQrParam_.k;
    mmQcQrParam_.orgKc = (baseParams_->headSizeQc + baseParams_->headSizeQr); // (128 * 32 + 64 * 32)
    mmQcQrParam_.baseK = (sizeof(mmQcQrInputType) == sizeof(int8_t)) ? 128 : 64;
    if constexpr (MLAPT::enableGroupComputeOpt) {
        mmQcQrParam_.baseN = 128;
    } else {
        mmQcQrParam_.baseN = 256;
    }
    mmQcQrParam_.stepK = 4;

    mmQnParam_.m = baseParams_->stepBatchSize; // 32
    mmQnParam_.n = baseParams_->headSizeCkv; // 512
    mmQnParam_.k = baseParams_->dimHeadSizeQc; // 128, 这里numHeadSize被分核，matmul设置里不体现
    mmQnParam_.needSetOrgShape = 1;
    mmQnParam_.orgM = mmQnParam_.m;
    mmQnParam_.orgN = mmQnParam_.n;
    if constexpr (std::is_same<mmQcQrOutputType, int32_t>::value) {
        mmQnParam_.orgKa = baseParams_->headSizeQc;
    } else {
        mmQnParam_.orgKa = baseParams_->headSizeQc + baseParams_->headSizeQr;
    }
    mmQnParam_.orgKb = baseParams_->dimHeadSizeQc;
    mmQnParam_.orgKc = baseParams_->headSizeCkv * baseParams_->numHeadSize;
}

template<typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::UpdateStepBatchParams(int64_t curStepBatchSize) {
    mmCqParam_.m = curStepBatchSize;
    mmCkvKrParam_.m = curStepBatchSize;
    mmQcQrParam_.m = curStepBatchSize;
    mmQnParam_.m = curStepBatchSize;
    curVectorBlockNum_ = curStepBatchSize;
}

// MlaProg算子计算流程
// token_x ──> MatmulCq ──> RmsNorm(Cq) ──> MatmulQcQr ──> MatmulQn ──> query_out
//        │                                           └──> Rope(Qr) ──> query_rope_out
//        └──> MatmulCkvKr ──> RmsNorm(Ckv) ──> Scatter(Ckv) ──> kv_cache_out
//                        └──> Rope(Kr) ──> Scatter(Kr) ──> kr_cache_out
template<typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::Process() {

    // AIC的offset参数
    int64_t weightDqOffset = int64_t(baseParams_->headSizeX) *
                             baseParams_->mm1SingleCoreN * blockIdx_;  // 7168 * 64 * idx
    int64_t cqResOffset = baseParams_->mm1SingleCoreN * blockIdx_;  // 64 * idx

    int64_t weightDkvKrOffset = int64_t(baseParams_->headSizeX) *
                                baseParams_->mm2SingleCoreN * blockIdx_;  // 7168 * (512 + 64) / 9 * idx = 7168 * 64 * idx
    int64_t ckvKrResOffset = baseParams_->mm2SingleCoreN * blockIdx_;  //  (512 + 64) / 9 * idx  = 64 * idx

    int64_t weightUqQrOffset = 0;
    int64_t weightUqOffset = 0;
    int64_t weightQrOffset = 0;
    int64_t qcQrResOffset = 0;
    int64_t qCResOffset = 0;
    int64_t qRResOffset = 0;
    int64_t qcResOffsetSplitN = 0;
    int64_t qcScaleOffsetSplitN = 0;
    if constexpr (MLAPT::enableGroupComputeOpt) {
        weightUqOffset = int64_t(baseParams_->headSizeCq) *
                               (baseParams_->dimHeadSizeQc + baseParams_->dimHeadRope) * blockIdx_;  // 1536 * (32 * 128 + 32 * 64) / 24 * idx = 1536 * 256 * idx
        weightQrOffset = int64_t(baseParams_->headSizeCq) *
                               (baseParams_->dimHeadSizeQc + baseParams_->dimHeadRope) * 2 * (blockIdx_ - qCCoreNum) +
                               int64_t(baseParams_->headSizeCq) * baseParams_->dimHeadSizeQc;  
        qCResOffset = baseParams_->dimHeadSizeQc * blockIdx_;
        qRResOffset = baseParams_->stepBatchSize * baseParams_->dimHeadSizeQc * qCCoreNum +
                      baseParams_->dimHeadRope * 2 * (blockIdx_ - qCCoreNum); // m=baseParams_->stepBatchSize
        qcResOffsetSplitN = (baseParams_->headSizeQc) / qCCoreNum * (blockIdx_ / 2); // (8 * 128) / 8 * (aivIdx / 2)
        qcScaleOffsetSplitN = (baseParams_->headSizeQc + baseParams_->headSizeQr) / qCCoreNum * (blockIdx_ / 2);
    } else {
        weightUqQrOffset = int64_t(baseParams_->headSizeCq) *
                               baseParams_->mm3SingleCoreN * blockIdx_;  // 1536 * (32 * 128 + 32 * 64) / 24 * idx = 1536 * 256 * idx
        qcQrResOffset = baseParams_->mm3SingleCoreN * blockIdx_;  // (32 * 128 + 32 * 64) / 24 * idx = 256 * idx
    }

    int64_t qcOffset;
    int64_t weightUkOffset;
    int64_t qnResOffset;   // BS, N, Dq
    int64_t numHeadOffset;
    int64_t mmQnLoopTime;
    if (cubeBlockIdx_ == baseParams_->mm4BlockNum - 1) {
        mmQnLoopTime = baseParams_->numHeadSize - baseParams_->mm4SingleCoreBatch * cubeBlockIdx_;
    } else {
        mmQnLoopTime = baseParams_->mm4SingleCoreBatch;
    }
    numHeadOffset = cubeBlockIdx_ * baseParams_->mm4SingleCoreBatch;
    if (cubeBlockIdx_ < baseParams_->mm4BlockNum) {
        if constexpr (std::is_same<mmQcQrOutputType, int32_t>::value) {
            qcOffset = int64_t(baseParams_->dimHeadSizeQc) * numHeadOffset; // 128 * idx
        } else {
            qcOffset = int64_t(baseParams_->dimHeadSizeQc + baseParams_->dimHeadRope) * numHeadOffset; // (128 + 64) * idx
        }
        weightUkOffset = int64_t(baseParams_->dimHeadSizeQc) * int64_t(baseParams_->headSizeCkv) * numHeadOffset;   // (128 * 512) * idx
        qnResOffset = int64_t(baseParams_->headSizeCkv) * numHeadOffset;
    }

    // AIV的offset参数
    int64_t curVecToken = blockIdx_ < curStepVecFrontListNum_ ? curStepVecFrontToken_ : curStepVecBackToken_;
    int64_t curBlockTokenOffset = blockIdx_ < curStepVecFrontListNum_ ? blockIdx_ * curVecToken : blockIdx_ * curVecToken + curStepVecFrontListNum_;

    int64_t rmsNormCqOffset;
    int64_t rmsNormCkvOffset;
    int64_t ropeKrOffset;
    int64_t mmQnPreDequantOffset;
    int64_t mmQnPreDequantResOffset;
    int64_t ropeQrOffset;
    int64_t ropeQrResOffset;
    int64_t ropeQrSplitNOffset;
    int64_t ropeQrResSplitNOffset;
    constexpr bool needQnDynamicQuant = std::is_same<mmInputType, int8_t>::value && std::is_same<kvCacheType, int8_t>::value;

    ComputeAiVOffset(curVecToken, curBlockTokenOffset, rmsNormCqOffset, rmsNormCkvOffset, ropeKrOffset, mmQnPreDequantOffset,
                     mmQnPreDequantResOffset, ropeQrOffset, ropeQrResOffset, 0);
    if constexpr (MLAPT::enableDequantOpt) {
        mmQnPreDequantOffset = baseParams_->mm3SingleCoreN * cubeBlockIdx_; //qcQrResOffset
        mmQnPreDequantResOffset = baseParams_->mm3SingleCoreN / (baseParams_->dimHeadSizeQc +
            baseParams_->dimHeadRope) * baseParams_->dimHeadSizeQc * cubeBlockIdx_;
        ropeQrOffset = baseParams_->mm3SingleCoreN * cubeBlockIdx_ + baseParams_->dimHeadSizeQc;
        ropeQrResOffset = (baseParams_->mm3SingleCoreN / (baseParams_->dimHeadSizeQc +
            baseParams_->dimHeadRope)) * baseParams_->dimHeadRope * cubeBlockIdx_;
    }

    int64_t bsSize = int64_t(baseParams_->tokenSize);
    if constexpr (MLAPT::enableGroupComputeOpt) {
        mmQnPreDequantOffset = qcResOffsetSplitN;
        mmQnPreDequantResOffset = qcResOffsetSplitN;
        ropeQrSplitNOffset = baseParams_->headSizeQc + (blockIdx_ - qCCoreNum * 2) * baseParams_->dimHeadRope;
        ropeQrResSplitNOffset = (blockIdx_ - qCCoreNum * 2) * baseParams_->dimHeadRope;
    }

    // 需要考虑BS合轴的尾块情况
    for (int64_t batchOffset = 0; batchOffset < bsSize; batchOffset += baseParams_->stepBatchSize) {
        int64_t curStepBatchSize = bsSize - batchOffset;
        if (curStepBatchSize < baseParams_->stepBatchSize) {
            UpdateStepBatchParams(curStepBatchSize); // 320 - 256
            if ((curStepBatchSize) != baseParams_->stepBatchSize) {
                ComputeAiVOffset(curVecToken, curBlockTokenOffset, rmsNormCqOffset, rmsNormCkvOffset, ropeKrOffset, mmQnPreDequantOffset, 
                    mmQnPreDequantResOffset, ropeQrOffset, ropeQrResOffset, batchOffset);
            }
        } else {
            curStepBatchSize = baseParams_->stepBatchSize;
        }
        if ASCEND_IS_AIC {
            int64_t tokenXOffset = batchOffset * baseParams_->headSizeX;
            MatmulCq(tokenXOffset, weightDqOffset, cqResOffset);
            CrossCoreSetFlag<0x2, PIPE_FIX>(0x6);
            MatmulCkvKr(tokenXOffset, weightDkvKrOffset, ckvKrResOffset);
            CrossCoreSetFlag<0x2, PIPE_FIX>(0x7);

            // wait RmsNormCq
            // MatmulQcQr依赖RmsNormCq的输出，需要插入CV核间同步
            CrossCoreWaitFlag(0x6);
            if constexpr (MLAPT::enableGroupComputeOpt) {
                MatmulQc(weightUqOffset, qCResOffset);
                CrossCoreSetFlag<0x2, PIPE_FIX>(0x8);
                MatmulQr(weightQrOffset, qRResOffset);
                MatmulQnWightPreload(weightUkOffset, mmQnLoopTime);
                CrossCoreSetFlag<0x2, PIPE_FIX>(0x5);
                if constexpr (std::is_same<mmQcQrInputType, int8_t>::value) {
                    // CV 核间同步， wait all mmQnPreDequant at vec
                    CrossCoreWaitFlag(0x6);
                } else {
                    // wait all of MatmulQcQr at diff cube
                    // 由于 MatmulQn 和 MatmulQcQr的分核策略不一样，MatmulQn又依赖MatmulQcQr的输出
                    // 需要等所有cube核上的MatmulQcQr执行完后才能启动MatmulQn
                    CrossCoreSetFlag<0x0, PIPE_FIX>(0x9);
                    CrossCoreWaitFlag(0x9);
                }
            } else {
                MatmulQcQr(weightUqQrOffset, qcQrResOffset);
                MatmulQnWightPreload(weightUkOffset, mmQnLoopTime);
                if constexpr (MLAPT::enableDequantOpt) { 
                } else if constexpr (std::is_same<mmQcQrInputType, int8_t>::value) {
                    // CV 核间同步， wait all mmQnPreDequant at vec
                    CrossCoreSetFlag<0x2, PIPE_FIX>(0x8);
                    CrossCoreWaitFlag(0x6);
                } else {
                    CrossCoreSetFlag<0x2, PIPE_FIX>(0x8);
                    // wait all of MatmulQcQr at diff cube
                    // 由于 MatmulQn 和 MatmulQcQr的分核策略不一样，MatmulQn又依赖MatmulQcQr的输出
                    // 需要等所有cube核上的MatmulQcQr执行完后才能启动MatmulQn
                    CrossCoreSetFlag<0x0, PIPE_FIX>(0x9);
                    CrossCoreWaitFlag(0x9);
                }
            }
            MatmulQn(qcOffset, weightUkOffset, qnResOffset, mmQnLoopTime, needQnDynamicQuant);

            if constexpr (std::is_same<mmInputType, int8_t>::value && std::is_same<kvCacheType, int8_t>::value) {
                if constexpr (!MLAPT::enableDequantOpt) {
                    CrossCoreSetFlag<0x2, PIPE_FIX>(0xA);
                }
            } else {
                // MatmulQn的结果直接输出到 queryOut, qnOffset需要按Batch轴偏移
                qnResOffset += int64_t(baseParams_->stepBatchSize) * int64_t(baseParams_->headSizeCkv) *
                            int64_t(baseParams_->numHeadSize);
            }
        }
        if ASCEND_IS_AIV {
            int64_t tokenIndex = batchOffset + curBlockTokenOffset;
            GetSinCos(tokenIndex, curVecToken, batchOffset, curStepBatchSize);

            // wait MatmulCq
            CrossCoreWaitFlag(0x6);
            // wait all vector
            CrossCoreSetFlag<0x0, PIPE_MTE3>(0x9);
            CrossCoreWaitFlag(0x9);
            RmsNormCq(tokenIndex, rmsNormCqOffset, curVecToken, curBlockTokenOffset);
            // wait all cube
            // 由于RmsNormCq和MatmulQcQr的分核策略不一样，需要等所有vector上的RmsNormCq执行完成后才能启动MatmulQcQr
            // 需要所有vector核上的RmsNormCq执行完成后，才发起MatmulQcQr的执行
            CrossCoreSetFlag<0x0, PIPE_MTE3>(0x9);
            CrossCoreWaitFlag(0x9);

            // 聚合全部scale结果
            if constexpr (MLAPT::enableDequantOpt || MLAPT::enableGroupComputeOpt) {
                DataCopy(dequantTool_.deQuantScaleCqLocal_, dequantTool_.deQuantScaleCqGm_, ALIGN_BLOCK_SIZE / sizeof(float) * baseParams_->stepBatchSize);
            }

            // 保障MatmulQcQr等RmsNormCq
            CrossCoreSetFlag<0x2, PIPE_MTE3>(0x6);

            // wait MatmulCkvKr
            CrossCoreWaitFlag(0x7);
            // wait all vector
            CrossCoreSetFlag<0x0, PIPE_MTE3>(0x9);
            CrossCoreWaitFlag(0x9);
            RmsNormRopeScatterCkvKr(tokenIndex, rmsNormCkvOffset, ropeKrOffset, curVecToken);

            // 特定分支处理方法
            if constexpr (MLAPT::enableGroupComputeOpt) {
                // wait MatmulQc
                CrossCoreWaitFlag(0x8);
                // wait MatmulQc
                MatmulQnPreDequantSplitN(mmQnPreDequantOffset, mmQnPreDequantResOffset, qcScaleOffsetSplitN);
                // 确保MatmulQn等MatmulQnPreDequant
                CrossCoreSetFlag<0x2, PIPE_MTE3>(0x6);
                // wait MatmulQr
                CrossCoreWaitFlag(0x5);
                RopeQrSplitN(ropeQrSplitNOffset, ropeQrResSplitNOffset);
            } else {
                if constexpr (MLAPT::enableDequantOpt) {
                    MatmulQnPreDequantAndRopeQrSplintN(mmQnPreDequantOffset, mmQnPreDequantResOffset,
                        ropeQrOffset, ropeQrResOffset, needQnDynamicQuant);
                } else if constexpr (std::is_same<mmQcQrInputType, int8_t>::value) {
                    // wait MatmulQcQr
                    CrossCoreWaitFlag(0x8);
                    // wait all vector
                    CrossCoreSetFlag<0x0, PIPE_MTE3>(0x9);
                    CrossCoreWaitFlag(0x9);
                    MatmulQnPreDequant(mmQnPreDequantOffset, mmQnPreDequantResOffset, curVecToken);
                    // 确保所有vector 核上的 MatmulQnPreDequant 执行完，再启动MatmulQn
                    // wait all vector
                    CrossCoreSetFlag<0x0, PIPE_MTE3>(0x9);
                    CrossCoreWaitFlag(0x9);
                    // 确保 MatmulQn等MatmulQnPreDequant
                    CrossCoreSetFlag<0x2, PIPE_MTE3>(0x6);
                    RopeQr(ropeQrOffset, ropeQrResOffset, curVecToken);
                } else {
                    // wait MatmulQcQr
                    CrossCoreWaitFlag(0x8);
                    // wait all vector
                    CrossCoreSetFlag<0x0, PIPE_MTE3>(0x9);
                    CrossCoreWaitFlag(0x9);
                    RopeQr(ropeQrOffset, ropeQrResOffset, curVecToken);
                }

                if constexpr (needQnDynamicQuant) {
                    if constexpr (MLAPT::enableDequantOpt) {
                        MatmulQnDynamicQuantAndRopeProcess(batchOffset, curStepBatchSize, numHeadOffset, mmQnLoopTime);
                    } else {
                        CrossCoreSetFlag<0x0, PIPE_MTE3>(0x09);
                        // wait MatmulQn
                        CrossCoreWaitFlag(0xA);
                        MatlulQnDynamicQuant(batchOffset, curStepBatchSize, numHeadOffset, mmQnLoopTime);
                        // wait RopeQr DataCopy to Gm
                        CrossCoreWaitFlag(0x09);
                        RopeQrPostProcess(batchOffset, curStepBatchSize, numHeadOffset, mmQnLoopTime);
                    }
                }
                ropeQrResOffset += int64_t(baseParams_->stepBatchSize) * int64_t(baseParams_->headSizeQr);
            }
        }
    }
    if ASCEND_IS_AIC {
#ifdef USE_MM_API_MLAP
        WaitFlag<HardEvent::MTE1_MTE2>(A_EVENT0);
        WaitFlag<HardEvent::MTE1_MTE2>(A_EVENT1);
        WaitFlag<HardEvent::MTE1_MTE2>(B_EVENT0);
        WaitFlag<HardEvent::MTE1_MTE2>(B_EVENT1);
#else
        WaitFlag<HardEvent::MTE1_MTE2>(A_EVENT0);
        WaitFlag<HardEvent::MTE1_MTE2>(A_EVENT1);
        WaitFlag<HardEvent::MTE1_MTE2>(B_EVENT0);
        WaitFlag<HardEvent::MTE1_MTE2>(B_EVENT1);

        WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0);
        WaitFlag<HardEvent::M_MTE1>(L0A_EVENT1);
        WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0);
        WaitFlag<HardEvent::M_MTE1>(L0B_EVENT1);

        WaitFlag<HardEvent::FIX_M>(L0C_EVENT0);
        WaitFlag<HardEvent::FIX_M>(L0C_EVENT1);
#endif
    }
}

template<typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::ComputeAiVOffset(int64_t &curVecToken, int64_t &curBlockTokenOffset,
        int64_t &rmsNormCqOffset, int64_t &rmsNormCkvOffset, int64_t &ropeKrOffset, int64_t &mmQnPreDequantOffset,
        int64_t &mmQnPreDequantResOffset, int64_t &ropeQrOffset, int64_t &ropeQrResOffset, int64_t batchOffset) {
    curStepVecBackToken_ = curVectorBlockNum_ / uint32_t(vectorCoreNum_);
    curStepVecFrontListNum_ = curVectorBlockNum_ % uint32_t(vectorCoreNum_);
    curStepVecFrontToken_ = curStepVecFrontListNum_ == 0 ? curStepVecBackToken_ : curStepVecBackToken_ + 1;

    curVecToken = blockIdx_ < curStepVecFrontListNum_ ? curStepVecFrontToken_ : curStepVecBackToken_;
    curBlockTokenOffset = blockIdx_ < curStepVecFrontListNum_ ? blockIdx_ * curVecToken : blockIdx_ * curVecToken + curStepVecFrontListNum_;
    rmsNormCqOffset = baseParams_->headSizeCq * curBlockTokenOffset;  //  1536 * idx
    rmsNormCkvOffset = (baseParams_->headSizeCkv + baseParams_->dimHeadRope) * curBlockTokenOffset;  // (512 + 64) * idx
    ropeKrOffset = baseParams_->headSizeCkv + (baseParams_->headSizeCkv + baseParams_->dimHeadRope) * curBlockTokenOffset;  // 512 + (512 + 64) * idx
    if constexpr (!MLAPT::enableDequantOpt) {
        mmQnPreDequantOffset = (baseParams_->headSizeQc + baseParams_->headSizeQr) * curBlockTokenOffset;
        mmQnPreDequantResOffset = baseParams_->headSizeQc * curBlockTokenOffset;
        ropeQrOffset = baseParams_->dimHeadSizeQc + int64_t(baseParams_->numHeadSize) *
                        int64_t(baseParams_->dimHeadSizeQc + baseParams_->dimHeadRope) * curBlockTokenOffset; // 128 + 32 * (128 + 64) * idx
        ropeQrResOffset = int64_t(baseParams_->headSizeQr) * (curBlockTokenOffset + batchOffset); //32 * 64 * idx;    // 按BS合轴切分step
    }
}

// Mlaprolog 支持int8进int32出, 参考MatmulQcQr
template<typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulCq(int64_t tokenXOffset, int64_t weightDqOffset,
                                                            int64_t cqResOffset) {
    if (blockIdx_ >= baseParams_->mm1BlockNum) {
        return;
    }
    // MatmulCq ──> RmsNorm(Cq)
    // [32, 7168] * [7168, 1536] = [32, 1536]
#ifdef USE_MM_API_MLAP
    MatmulImplNormal<mmInputType, mmCqOutputType, mmCqCkvKrType>(mmCqCkvKr_, tokenXGm_[tokenXOffset],
           weightDqGm_[weightDqOffset], mmCqResGm_[cqResOffset], mmCqParam_, &bufParam_, blockIdx_);
#else
    KKMatmul<mmInputType, mmCqOutputType>(tokenXGm_[tokenXOffset],
           weightDqGm_[weightDqOffset], mmCqResGm_[cqResOffset], mmCqParam_, &mmBuf_);
#endif
}

template<typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulCkvKr(int64_t tokenXOffset, int64_t weightDkvKrOffset,
                                                               int64_t ckvKrResOffset) {
    if constexpr (MLAPT::emptyMode == EMPTY_TENSOR_MODE::EMPTY_CACHE) {
        return;
    }
    if (blockIdx_ >= baseParams_->mm2BlockNum) {
        return;
    }
    // MatmulCkvKr ──> RmsNorm(Ckv)
    //            └──> Rope(Kr)
    // [32, 7168] * [7168, 512+64] = [32, 576]
#ifdef USE_MM_API_MLAP
    MatmulImplNormal<mmInputType, mmCkvKrOutputType, mmCqCkvKrType>(mmCqCkvKr_, tokenXGm_[tokenXOffset],
        weightDkvKrGm_[weightDkvKrOffset], mmCkvKrResGm_[ckvKrResOffset], mmCkvKrParam_, &bufParam_);
#else
    KKMatmul<mmInputType, mmCkvKrOutputType>(tokenXGm_[tokenXOffset],
        weightDkvKrGm_[weightDkvKrOffset], mmCkvKrResGm_[ckvKrResOffset], mmCkvKrParam_, &mmBuf_);
#endif
}

template<typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulQcQrWightPreload(int64_t weightUqQrOffset) {
    if (blockIdx_ >= baseParams_->mm3BlockNum) {
        return;
    }
    QcQrWeightPreload<rmsNormCqOutputType, mmQcQrOutputType, mmQcQrType>(weightUqQrGm_[weightUqQrOffset], mmQcQrParam_, &bufParam_);
}

template<typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulQcQr(int64_t weightUqQrOffset, int64_t qcQrResOffset) {
    if (blockIdx_ >= baseParams_->mm3BlockNum) {
        return;
    }
    // RmsNorm(Cq) ──> MatmulQcQr ──> MatmulQn
    //                           └──> Rope(Qr)
    // [32, 1536] * [1536, 32*(128+64)] = [32, 32*192]
#ifdef USE_MM_API_MLAP
    constexpr uint32_t mSize = (sizeof(mmQcQrInputType) == sizeof(int8_t)) ? 64 : 32;
    bool isAFullLoad = (mmQcQrParam_.m <= mSize) ? true : false;
    if (isAFullLoad) {
        MatmulImplQcQr<rmsNormCqOutputType, mmQcQrOutputType, mmQcQrType, MLAPT::enableDequantOpt>(mmQcQr_, rmsNormCqResGm_, // 复用mmCqResGm_ workspace
            weightUqQrGm_[weightUqQrOffset], mmQcQrResGm_[qcQrResOffset], mmQcQrParam_, &bufParam_);
    } else {
        MatmulImplNormalQcQr<rmsNormCqOutputType, mmQcQrOutputType, mmQcQrType, MLAPT::enableDequantOpt>(mmQcQr_, rmsNormCqResGm_, // 复用mmCqResGm_ workspace
            weightUqQrGm_[weightUqQrOffset], mmQcQrResGm_[qcQrResOffset], mmQcQrParam_, &bufParam_);
    }
#else
    if constexpr (std::is_same<mmQcQrInputType, int8_t>::value) {
        KKMatmulQuant<rmsNormCqOutputType, mmQcQrOutputType>(rmsNormCqResGm_, // 复用rmsNormCqResGm_ workspace
            weightUqQrGm_[weightUqQrOffset], mmQcQrResGm_[qcQrResOffset], mmQcQrParam_, &mmBuf_);
    } else {
        KKMatmul<rmsNormCqOutputType, mmQcQrOutputType>(rmsNormCqResGm_, // 复用rmsNormCqResGm_ workspace
            weightUqQrGm_[weightUqQrOffset], mmQcQrResGm_[qcQrResOffset], mmQcQrParam_, &mmBuf_);
    }
#endif
}

// 用于enableGroupComputeOpt场景
template<typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulQc(int64_t weightUqQrOffset, int64_t qcQrResOffset) {
    if (blockIdx_ >= qCCoreNum) {
        return;
    }
    // RmsNorm(Cq) ──> MatmulQcQr ──> MatmulQn
    //                           └──> Rope(Qr)
    // [32, 1536] * [1536, 32*(128+64)] = [32, 32*192]
#ifdef USE_MM_API_MLAP
    constexpr uint32_t mSize = (sizeof(mmQcQrInputType) == sizeof(int8_t)) ? 64 : 32;
    bool isAFullLoad = (mmQcQrParam_.m <= mSize) ? true : false;
    if (isAFullLoad) {
        MatmulImplAFullLoad<rmsNormCqOutputType, mmQcQrOutputType, mmQcQrType>(mmQcQr_, rmsNormCqResGm_, // 复用mmCqResGm_ workspace
            weightUqQrGm_[weightUqQrOffset], mmQcQrResGm_[qcQrResOffset], mmQcQrParam_, &bufParam_); 
    } else {
        MatmulImplNormal<rmsNormCqOutputType, mmQcQrOutputType, mmQcQrType>(mmQcQr_, rmsNormCqResGm_, // 复用mmCqResGm_ workspace
            weightUqQrGm_[weightUqQrOffset], mmQcQrResGm_[qcQrResOffset], mmQcQrParam_, &bufParam_);
    }
#else
    if constexpr (std::is_same<mmQcQrInputType, int8_t>::value) {
        KKMatmulQuant<rmsNormCqOutputType, mmQcQrOutputType>(rmsNormCqResGm_, // 复用rmsNormCqResGm_ workspace
            weightUqQrGm_[weightUqQrOffset], mmQcQrResGm_[qcQrResOffset], mmQcQrParam_, &mmBuf_);
        } else {
            KKMatmul<rmsNormCqOutputType, mmQcQrOutputType>(rmsNormCqResGm_, // 复用rmsNormCqResGm_ workspace
                weightUqQrGm_[weightUqQrOffset], mmQcQrResGm_[qcQrResOffset], mmQcQrParam_, &mmBuf_);
        }
#endif
}

// 用于enableGroupComputeOpt场景
template<typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulQr(int64_t weightUqQrOffset, int64_t qcQrResOffset) {
    if (blockIdx_ < qCCoreNum || blockIdx_ >= qCCoreNum + qRCoreNum) {
        return;
    }
    // RmsNorm(Cq) ──> MatmulQcQr ──> MatmulQn
    //                           └──> Rope(Qr)
    // [32, 1536] * [1536, 32*(128+64)] = [32, 32*192]
#ifdef USE_MM_API_MLAP
    constexpr uint32_t mSize = (sizeof(mmQcQrInputType) == sizeof(int8_t)) ? 64 : 32;
    bool isAFullLoad = (mmQcQrParam_.m <= mSize) ? true : false;
    if (isAFullLoad) {
        MatmulImplAFullLoad<rmsNormCqOutputType, mmQcQrOutputType, mmQcQrType, false>(mmQcQr_, rmsNormCqResGm_, // 复用mmCqResGm_ workspace
            weightUqQrGm_[weightUqQrOffset], mmQcQrResGm_[qcQrResOffset], mmQcQrParam_, &bufParam_); 
    } else {
        MatmulImplNormal<rmsNormCqOutputType, mmQcQrOutputType, mmQcQrType>(mmQcQr_, rmsNormCqResGm_, // 复用mmCqResGm_ workspace
            weightUqQrGm_[weightUqQrOffset], mmQcQrResGm_[qcQrResOffset], mmQcQrParam_, &bufParam_);
    }
#else
    if constexpr (std::is_same<mmQcQrInputType, int8_t>::value) {
        KKMatmulQuant<rmsNormCqOutputType, mmQcQrOutputType>(rmsNormCqResGm_, // 复用rmsNormCqResGm_ workspace
            weightUqQrGm_[weightUqQrOffset], mmQcQrResGm_[qcQrResOffset], mmQcQrParam_, &mmBuf_);
    } else {
        KKMatmul<rmsNormCqOutputType, mmQcQrOutputType>(rmsNormCqResGm_, // 复用rmsNormCqResGm_ workspace
            weightUqQrGm_[weightUqQrOffset], mmQcQrResGm_[qcQrResOffset], mmQcQrParam_, &mmBuf_);
    }
#endif
}

template<typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulQnWightPreload(int64_t weightUkOffset, int64_t subLoopTimes) {
    if constexpr (MLAPT::enableGroupComputeOpt) {
        if (blockIdx_ >= qCCoreNum) {
            return;
        }
    } else {
        if (blockIdx_ >= baseParams_->mm4BlockNum) {
            return;
        }
    }
    int64_t weightOffset = weightUkOffset;
    for (int32_t i = 0; i < subLoopTimes; ++i) {
        if (i < 2) { // preload pingpong
            QnWeightPreload<mmQnInputType, mmQnOutputType, mmQnType>(weightUkGm_[weightOffset], mmQnParam_, &bufParam_);
            weightOffset += int64_t(baseParams_->dimHeadSizeQc) * int64_t(baseParams_->headSizeCkv);
        }
    }
    if (subLoopTimes == 1) {
        bufParam_.bL1BufIter--;
    }
}

template<typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulQn(int64_t qcOffset, int64_t weightUkOffset,
                                                            int64_t qnResOffset, int64_t subLoopTimes,
                                                            bool needQnDynamicQuant) {
    if constexpr (MLAPT::enableGroupComputeOpt) {
        if (blockIdx_ >= qCCoreNum) {
            return;
        }
    } else {
        if (blockIdx_ >= baseParams_->mm4BlockNum) {
            return;
        }
    }
    // MatmulQcQr ──> MatmulQn ──> query_out
    // [32, 128] * [128, 512] = [32, 512]
    // [32, 2, 128] * [2, 128, 512] = [32, 2, 512]
    for (int64_t i = 0; i < subLoopTimes; i++) {
        if constexpr (MLAPT::enableDequantOpt) {
            CrossCoreWaitFlag(FINISH_QC_DEQUANT_EVENT);
        }
#ifdef USE_MM_API_MLAP
        if (i < 2) {
            MatmulImplQn<mmQnInputType, mmQnOutputType, mmQnType>(mmQn_, mmQcQrResDequantGm_[qcOffset], // 复用workspace
                weightUkGm_[weightUkOffset], mmQnResGm_[qnResOffset], mmQnParam_, &bufParam_);
        } else {
            MatmulImplABFullLoad<mmQnInputType, mmQnOutputType, mmQnType>(mmQn_, mmQcQrResDequantGm_[qcOffset], // 复用workspace
                weightUkGm_[weightUkOffset], mmQnResGm_[qnResOffset], mmQnParam_, &bufParam_);
        }
#else
        NMatmul<mmQnInputType, mmQnOutputType>(mmQcQrResDequantGm_[qcOffset], // 复用workspace
            weightUkGm_[weightUkOffset], mmQnResGm_[qnResOffset], mmQnParam_, &mmBuf_);
#endif
        if constexpr (std::is_same<mmQcQrOutputType, int32_t>::value) {
            qcOffset += int64_t(baseParams_->dimHeadSizeQc);
        } else {
            qcOffset += int64_t(baseParams_->dimHeadSizeQc + baseParams_->dimHeadRope);
        }
        weightUkOffset += int64_t(baseParams_->dimHeadSizeQc) * int64_t(baseParams_->headSizeCkv);
        qnResOffset += baseParams_->headSizeCkv;

        if constexpr (MLAPT::enableDequantOpt) {
            if (needQnDynamicQuant) {
                CrossCoreSetFlag<0x2, PIPE_FIX>(FINISH_MM4_SPLIT_N_EVENT);
            }
        }
    }
}

template<typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::GetSinCos(int64_t tokenIndex, int64_t curVecToken, int64_t batchOffset, int64_t curStepBatchSize) {
    LocalTensor<uint8_t> shareTmpUb = shareBuffer_.Get<uint8_t>();
    if constexpr (MLAPT::enableDequantOpt) {
        // 如果是切N场景，mm3的每个C核都会做rope
        if (cubeBlockIdx_ >= baseParams_->mm3BlockNum) {
            return;
        }
        // 如果curStepBatchSize是偶数，则两个核平分；如果curStepBatchSize是奇数，则奇数核比偶数核多分一个
        // >> 1 是将curStepBatchSize分到每个vec核上；
        uint32_t subBlockIdx_ = blockIdx_ & 1u;
        int64_t offset = (curStepBatchSize / 2) * subBlockIdx_ + batchOffset;
        GatherSinCos<ropeSinCosType, ropeComputType>(ropeCosGm_, ropeSinGm_, offset, (curStepBatchSize + 1) / 2,
                    shareTmpUb, vectorRow_, baseParams_->dimHeadRope, cosLocal_, sinLocal_);
    } else {
        if (blockIdx_ >= curVectorBlockNum_) {
            return;
        }
        // [1, 64]
        GatherSinCos<ropeSinCosType, ropeComputType>(ropeCosGm_, ropeSinGm_, tokenIndex, curVecToken,
                    shareTmpUb, vectorRow_, baseParams_->dimHeadRope, cosLocal_, sinLocal_);
    }
}

template<typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::RmsNormCq(int64_t tokenIndex, int64_t rmsNormCqOffset, int64_t curVecToken,
                                                             int64_t curBlockTokenOffset) {
    if (blockIdx_ >= curVectorBlockNum_) {
        return;
    }
    LocalTensor<uint8_t> shareTmpUb = shareBuffer_.Get<uint8_t>();
    for (int64_t curVecTokenIdx = 0; curVecTokenIdx < curVecToken; curVecTokenIdx++) {
        // MatmulCq ──> RmsNorm(Cq) ──> MatmulQcQr
        LocalTensor<rmsNormCqOutputType> outputLocal = rmsNormCqOutQueue_.AllocTensor<rmsNormCqOutputType>();
        // [1, 1536]
        float dequantScale2;
        if constexpr (std::is_same<mmCqOutputType, int32_t>::value) {
            dequantScale2 = dequantScaleXGm_.GetValue(tokenIndex);
        } else {
            dequantScale2 = 1.0f;
        }
        if constexpr (std::is_same<rmsNormCqOutputType, int8_t>::value) {
            RmsNormWithPostQuant<mmCqOutputType, rmsNormGammaType, rmsNormComputType, float, rmsNormCqOutputType>(
                mmCqResGm_[rmsNormCqOffset], rmsnormGammaCqGm_, dequantScaleWDqGm_, baseParams_->reciprocalCq,
                baseParams_->epsilonCq, dequantScale2, 1.0, vectorRow_, baseParams_->headSizeCq,
                shareTmpUb, outputLocal, smoothScaleCqGm_, quantScaleCkvGm_, deQuantScaleCq_[curVecTokenIdx], true, enableSmoothScalesCq_);
        } else {
            RmsNorm<mmCqOutputType, rmsNormGammaType, rmsNormComputType, rmsNormCqOutputType>(
                mmCqResGm_[rmsNormCqOffset], rmsnormGammaCqGm_, dequantScaleWDqGm_, baseParams_->reciprocalCq,
                baseParams_->epsilonCq, dequantScale2, 0, vectorRow_, baseParams_->headSizeCq,
                shareTmpUb, outputLocal);
        }

        rmsNormCqOutQueue_.EnQue(outputLocal);
        outputLocal = rmsNormCqOutQueue_.DeQue<rmsNormCqOutputType>();
        // RmsNorm(Cq)的结果拷进mmCqResGm_中，用于MatmulQcQr的A矩阵
        DataCopy(rmsNormCqResGm_[rmsNormCqOffset], outputLocal, baseParams_->headSizeCq);
        rmsNormCqOutQueue_.FreeTensor(outputLocal);
        rmsNormCqOffset += baseParams_->headSizeCq;
        tokenIndex++;
    }
    if constexpr (MLAPT::enableDequantOpt || MLAPT::enableGroupComputeOpt) {
        constexpr int32_t blockLen = ALIGN_BLOCK_SIZE / sizeof(float);
        for (int64_t curVecTokenIdx = 0; curVecTokenIdx < curVecToken; curVecTokenIdx++) {
            uint64_t scaleOffset = curVecTokenIdx * blockLen;
            float scaleValue = deQuantScaleCq_[curVecTokenIdx];
            SetFlag<HardEvent::S_V>(EVENT_ID1);
            WaitFlag<HardEvent::S_V>(EVENT_ID1);
            Duplicate(dequantTool_.deQuantScaleCqLocal_[scaleOffset], scaleValue, blockLen);
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(dequantTool_.deQuantScaleCqGm_[(curBlockTokenOffset) * blockLen],
                 dequantTool_.deQuantScaleCqLocal_, blockLen * curVecToken);
    }
}

template<typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::RmsNormRopeScatterCkvKr(int64_t tokenIndex, 
                                                                           int64_t rmsNormCkvOffset,
                                                                           int64_t ropeKrOffset,
                                                                           int64_t curVecToken) {
    if (blockIdx_ >= curVectorBlockNum_) {
        return;
    }

    LocalTensor<ropeComputType> cosLocalCkvKr = shareBuffer_.Get<ropeComputType>();
    LocalTensor<ropeComputType> sinLocalCkvKr = cosLocalCkvKr[baseParams_->dimHeadRope * curVecToken];
    LocalTensor<uint8_t> shareTmpUb = sinLocalCkvKr[baseParams_->dimHeadRope * curVecToken].template ReinterpretCast<uint8_t>();
    if constexpr (MLAPT::enableDequantOpt) {
        GatherSinCos<ropeSinCosType, ropeComputType>(ropeCosGm_, ropeSinGm_, tokenIndex, curVecToken,
                    shareTmpUb, vectorRow_, baseParams_->dimHeadRope, cosLocalCkvKr, sinLocalCkvKr);
    }
    if constexpr (MLAPT::emptyMode == EMPTY_TENSOR_MODE::EMPTY_CACHE) {
        return;
    }

    for (int64_t curVecTokenIdx = 0; curVecTokenIdx < curVecToken; curVecTokenIdx++) {
        LocalTensor<rmsNormCkvOutputType> outputLocal = scatterOutputQueue_.AllocTensor<rmsNormCkvOutputType>();
        // RmsNorm(Ckv)
        // MatmulCkvKr ──> RmsNorm(Ckv) ──> Scatter(Ckv) 由于当前只处理1行数据，不需要stride
        LocalTensor<uint8_t> rmsNormShareTmpUb = shareTmpUb;
        float dequantScale2;
        if constexpr (std::is_same<mmCqOutputType, int32_t>::value) {
            dequantScale2 = dequantScaleXGm_.GetValue(tokenIndex);
        } else {
            dequantScale2 = 1.0f;
        }
        if constexpr (std::is_same<rmsNormCkvOutputType, int8_t>::value) {
            // bf16, bf16, float, bf16, int8
            RmsNormWithPostQuant<mmCkvKrOutputType, rmsNormGammaType, rmsNormComputType, ropeSinCosType, kvCacheType>(
                mmCkvKrResGm_[rmsNormCkvOffset], rmsnormGammaCkvGm_, dequantScaleWDkvkrGm_, baseParams_->reciprocalCkv,
                baseParams_->epsilonCkv, dequantScale2, 1.0, vectorRow_, baseParams_->headSizeCkv,
                rmsNormShareTmpUb, outputLocal, smoothScaleCqGm_, quantScaleCkvGm_, deQuantScaleCq_[curVecTokenIdx], false, enableSmoothScalesCq_);
        } else {
            RmsNorm<mmCkvKrOutputType, rmsNormGammaType, rmsNormComputType, rmsNormCkvOutputType>(
                mmCkvKrResGm_[rmsNormCkvOffset], rmsnormGammaCkvGm_, dequantScaleWDkvkrGm_, baseParams_->reciprocalCkv,
                baseParams_->epsilonCkv, dequantScale2, 0, vectorRow_, baseParams_->headSizeCkv,
                rmsNormShareTmpUb, outputLocal);
        }

        scatterOutputQueue_.EnQue(outputLocal);
        outputLocal = scatterOutputQueue_.DeQue<kvCacheType>();

        // Scatter(Ckv)
        // RmsNorm(Ckv) ──> Scatter(Ckv) ──> kv_cache_out
        if constexpr (MLAPT::cacheMode == CACHE_MODE_BNSD) {  // 非PA
            int64_t batchIndex = 0;   // TODO：需要明确非PA场景中 cache_index的含义
            int64_t tokenIndexPerBatch = 0;
            int64_t cacheLength = 0;
            ScatterCache<kvCacheType>(outputLocal, kvCacheGm_, cacheLength,
                batchIndex, tokenIndexPerBatch, vectorRow_, baseParams_->headSizeCkv);
        } else {  // PA场景， CACHE_MODE_PA_NZ 判断是否为NZ
            int64_t paTokenIndex = cacheIndexGm_(tokenIndex);
            ScatterCache<kvCacheType, (MLAPT::cacheMode == CACHE_MODE_PA_NZ)>(outputLocal,
                kvCacheGm_, baseParams_->blockSize, paTokenIndex, vectorRow_, baseParams_->headSizeCkv);
        }
        scatterOutputQueue_.FreeTensor(outputLocal);

        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        LocalTensor<krCacheType> outputKrLocal = scatterOutputQueue_.AllocTensor<krCacheType>();
        // Rope(Kr)
        // MatmulCkvKr ──> Rope(Ckv) ──> Scatter(Kr) 
        LocalTensor<uint8_t> ropeShareTmpUb = shareTmpUb;
        int64_t stride = baseParams_->headSizeCkv + baseParams_->headSizeKr; // 512 + 64

        LocalTensor<ropeComputType> cosLocal;
        LocalTensor<ropeComputType> sinLocal;
        if constexpr (MLAPT::enableDequantOpt) {
            cosLocal = cosLocalCkvKr[baseParams_->dimHeadRope * curVecTokenIdx];
            sinLocal = sinLocalCkvKr[baseParams_->dimHeadRope * curVecTokenIdx];
        } else {
            cosLocal = cosLocal_[baseParams_->dimHeadRope * curVecTokenIdx];
            sinLocal = sinLocal_[baseParams_->dimHeadRope * curVecTokenIdx];
        }

        if constexpr (std::is_same<mmCkvKrOutputType, int32_t>::value && std::is_same<krCacheType, bfloat16_t>::value) {
            LocalTensor<uint8_t> sharedBuf = ropeShareTmpUb.ReinterpretCast<uint8_t>()[baseParams_->dimHeadRope * sizeof(ropeSinCosType)];
            RotaryPosEmb<mmCkvKrOutputType, ropeComputType, ropeSinCosType>(
                mmCkvKrResGm_[ropeKrOffset], cosLocal, sinLocal, 
                stride, stride, vectorRow_, baseParams_->dimHeadRope,
                sharedBuf, outputKrLocal, dequantScaleWDkvkrGm_[baseParams_->headSizeCkv], dequantScale2);
        } else if constexpr (std::is_same<krCacheType, int8_t>::value) {
            LocalTensor<ropeSinCosType> tmpOut = ropeShareTmpUb.ReinterpretCast<ropeSinCosType>();
            LocalTensor<uint8_t> sharedBuf = ropeShareTmpUb.ReinterpretCast<uint8_t>()[baseParams_->dimHeadRope * sizeof(ropeSinCosType)];
            RotaryPosEmb<mmCkvKrOutputType, ropeComputType, ropeSinCosType>(
                mmCkvKrResGm_[ropeKrOffset], cosLocal, sinLocal, 
                stride, stride, vectorRow_, baseParams_->dimHeadRope, sharedBuf, tmpOut, deqScaleQcQrW_, deQuantScaleCq_[curVecTokenIdx]);
            RopePostQuantPerChannel(tmpOut, quantScaleCkrGm_, stride, vectorRow_, baseParams_->dimHeadRope,
                                    sharedBuf, outputKrLocal);
        } else {
            RotaryPosEmb<mmCkvKrOutputType, ropeComputType, krCacheType>(mmCkvKrResGm_[ropeKrOffset],
                cosLocal, sinLocal, stride, stride, vectorRow_, 
                baseParams_->dimHeadRope, ropeShareTmpUb, outputKrLocal);
        }

        scatterOutputQueue_.EnQue(outputKrLocal);
        outputKrLocal = scatterOutputQueue_.DeQue<krCacheType>();
        // scatter(Kr)
        // Rope(Kr) ──> Scatter(Kr) ──> kr_cache_out
        if constexpr (MLAPT::cacheMode == CACHE_MODE_BNSD) {  // 非PA
            int64_t batchIndex = 0;   // TODO：需要明确非PA场景中 cache_index的含义
            int64_t tokenIndexPerBatch = 0;
            int64_t cacheLength = 0;
            ScatterCache<krCacheType>(outputKrLocal, krCacheGm_, cacheLength,
                batchIndex, tokenIndexPerBatch, vectorRow_, baseParams_->dimHeadRope);
        } else {  // PA场景， CACHE_MODE_PA_NZ 判断是否为NZ
            int64_t paTokenIndex = cacheIndexGm_(tokenIndex);
            ScatterCache<krCacheType, (MLAPT::cacheMode == CACHE_MODE_PA_NZ)>(outputKrLocal,
                krCacheGm_, baseParams_->blockSize, paTokenIndex, vectorRow_, baseParams_->dimHeadRope);
        }
        scatterOutputQueue_.FreeTensor(outputKrLocal);

        tokenIndex += 1;
        rmsNormCkvOffset += baseParams_->headSizeCkv + baseParams_->dimHeadRope;
        ropeKrOffset += baseParams_->headSizeCkv + baseParams_->dimHeadRope;
    }
}

template<typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::RopeQr(int64_t ropeQrOffset, int64_t ropeQrResOffset, int64_t curVecToken) {
    if (blockIdx_ >= curVectorBlockNum_) {
        return;
    }
    for (int64_t curVecTokenIdx = 0; curVecTokenIdx < curVecToken; curVecTokenIdx++) {
        // MatmulQcQr ──> Rope(Qr) ──> query_rope_out
        LocalTensor<uint8_t> ropeShareTmpUb = shareBuffer_.Get<uint8_t>();
        LocalTensor<ropeOutputType> outputLocal = ropeQrOutQueue_.AllocTensor<ropeOutputType>();
        int64_t stride = baseParams_->dimHeadRope + baseParams_->dimHeadSizeQc;
        if constexpr (std::is_same<mmQcQrInputType, int8_t>::value) {
            RotaryPosEmb<mmQcQrOutputType, ropeComputType, ropeOutputType>(mmQcQrResGm_[ropeQrOffset],
                cosLocal_[baseParams_->dimHeadRope * curVecTokenIdx], sinLocal_[baseParams_->dimHeadRope * curVecTokenIdx], stride, stride, baseParams_->numHeadSize,
                baseParams_->dimHeadRope, ropeShareTmpUb, outputLocal, deqScaleQcQrW_[baseParams_->dimHeadSizeQc], deQuantScaleCq_[curVecTokenIdx]);
        } else {
            RotaryPosEmb<mmQcQrOutputType, ropeComputType, ropeOutputType>(mmQcQrResGm_[ropeQrOffset],
                cosLocal_[baseParams_->dimHeadRope * curVecTokenIdx], sinLocal_[baseParams_->dimHeadRope * curVecTokenIdx], stride, stride, baseParams_->numHeadSize,
                baseParams_->dimHeadRope, ropeShareTmpUb, outputLocal);
        }

        ropeQrOutQueue_.EnQue(outputLocal);
        outputLocal = ropeQrOutQueue_.DeQue<ropeOutputType>();
        // [32, 64]
        DataCopy(qrOutGm_[ropeQrResOffset], outputLocal, baseParams_->headSizeQr);
        ropeQrOutQueue_.FreeTensor(outputLocal);

        ropeQrOffset += int64_t(baseParams_->numHeadSize) * 
                            int64_t(baseParams_->dimHeadSizeQc + baseParams_->dimHeadRope);
        ropeQrResOffset += int64_t(baseParams_->headSizeQr);
    }
}

// 用于enableGroupComputeOpt场景
template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::RopeQrSplitN(int64_t ropeQrOffset, int64_t ropeQrResOffset) {
    if (blockIdx_ < qCCoreNum * 2 || blockIdx_ >= (qCCoreNum + qRCoreNum) * 2) {
        return;
    }

    uint32_t row = baseParams_->numHeadSize / qCCoreNum;
    uint32_t col = baseParams_->dimHeadRope;
    int64_t stride = col;
    int64_t strideScale = baseParams_->dimHeadRope + baseParams_->dimHeadSizeQc;
    int64_t deqScaleOffset = baseParams_->dimHeadSizeQc + row * (baseParams_->dimHeadSizeQc + baseParams_->dimHeadRope) * (blockIdx_ - qCCoreNum * 2);

    for (int64_t curVecTokenIdx = 0; curVecTokenIdx < curVectorBlockNum_; curVecTokenIdx++) {
        LocalTensor<uint8_t> ropeShareTmpUb = shareBuffer_.Get<uint8_t>();
        LocalTensor<ropeOutputType> outputLocal = ropeQrOutQueue_.AllocTensor<ropeOutputType>();

        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        // sharetmp共用，待V算完再执行MTE2搬运规避风险
        GatherSinCos<ropeSinCosType, ropeComputType>(ropeCosGm_, ropeSinGm_, curVecTokenIdx * baseParams_->dimHeadRope, 1,
            ropeShareTmpUb, vectorRow_, baseParams_->dimHeadRope, cosLocal_, sinLocal_);
        
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        
        RotaryPosEmb<mmQcQrOutputType, ropeComputType, ropeOutputType>(mmQcQrResGm_[ropeQrOffset],
            cosLocal_[baseParams_->dimHeadRope * curVecTokenIdx], sinLocal_[baseParams_->dimHeadRope * curVecTokenIdx], stride, strideScale,
            row, col, ropeShareTmpUb, outputLocal, deqScaleQcQrW_[deqScaleOffset], dequantTool_.deQuantScaleCqLocal_.GetValue(0));
        ropeQrOutQueue_.EnQue(outputLocal);
        outputLocal = ropeQrOutQueue_.DeQue<ropeOutputType>();
        // [32, 64]
        DataCopy(qrOutGm_[ropeQrResOffset], outputLocal, row * col);
        ropeQrOutQueue_.FreeTensor(outputLocal);
        ropeQrOffset += int64_t(baseParams_->numHeadSize) * baseParams_->dimHeadRope;
        ropeQrResOffset += int64_t(baseParams_->headSizeQr);
    }
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulQnPreDequantAndRopeQrSplintN(
    int64_t mmQnPreDequantOffset, int64_t mmQnPreDequantResOffset, int64_t ropeQrOffset, int64_t ropeQrResOffset,
        bool needQnDynamicQuant)
{
    if (cubeBlockIdx_ >= baseParams_->mm3BlockNum) {
        return;
    }
    // mmQcQr一个C核算stepBatchSize * singleN，每两个V核做对应C核输出的Qc部分的dequant
    // singleN一定整除(dimHeadSizeQc + dimHeadSizeQc)，保证dequant能找到dimHeadSizeQc部分的起始位置
    uint32_t subBlockIdx_ = blockIdx_ % 2;
    uint32_t srcStride = baseParams_->headSizeQc + baseParams_->headSizeQr - baseParams_->dimHeadSizeQc / 2;
    uint32_t dstStride = baseParams_->headSizeQc - baseParams_->dimHeadSizeQc / 2;
    LocalTensor<uint8_t> shareTmpUb = shareBuffer_.Get<uint8_t>();
    // DequantSplitN参数
    GlobalTensor<mmQcQrOutputType> inputGm = mmQcQrResGm_[mmQnPreDequantOffset];
    GlobalTensor<float> scale1Gm = deqScaleQcQrW_[mmQnPreDequantOffset];
    LocalTensor<float> scale2Local = dequantTool_.deQuantScaleCqLocal_;
    uint32_t row = mmQcQrParam_.m;
    uint32_t colCube = mmQcQrParam_.baseN;
    uint32_t colQc = baseParams_->dimHeadSizeQc;
    uint32_t colQr = baseParams_->dimHeadRope;
    uint32_t oriCol = mmQcQrParam_.n;
    GlobalTensor<mmQnInputType> outputGm = mmQcQrResDequantGm_[mmQnPreDequantResOffset];

    uint32_t colQcSingle = colQc >> 1;
    uint32_t count = row * colQcSingle;
    constexpr uint64_t blockAlign = (ALIGN_BLOCK_SIZE / sizeof(float));
    uint8_t blockNumPerRowEachLoop = colQcSingle / blockAlign;
    LocalTensor<mmQcQrOutputType> inputLocal = shareTmpUb.ReinterpretCast<mmQcQrOutputType>();
    // 可以和inputLocal共享内存地址，减少UB使用
    LocalTensor<float> computeLocal = shareTmpUb.ReinterpretCast<float>();
    LocalTensor<float> scaleLocal =  inputLocal[count + blockAlign].template ReinterpretCast<float>();
    // outputLocal比scaleLocal占用UB少，且不会同时使用，故可以复用UB内存
    LocalTensor<mmQnInputType> outputLocal = scaleLocal.template ReinterpretCast<mmQnInputType>();

    DataCopyParams inputCopyParams {
        static_cast<uint16_t>(row),
        static_cast<uint16_t>(colQcSingle * sizeof(mmQcQrOutputType) / ALIGN_BLOCK_SIZE),
        static_cast<uint16_t>(srcStride * sizeof(mmQcQrOutputType) / ALIGN_BLOCK_SIZE),
        0};
    DataCopyParams outputCopyParams {
        static_cast<uint16_t>(row),
        static_cast<uint16_t>(colQcSingle * sizeof(mmQnInputType) / ALIGN_BLOCK_SIZE),
        0,
        static_cast<uint16_t>(dstStride * sizeof(mmQnInputType) / ALIGN_BLOCK_SIZE)};

    uint32_t colOffsetCube = 0;
    uint32_t colOffsetVec = 0;
    uint32_t inputOffset = subBlockIdx_ * colQcSingle;
    uint32_t outputOffset = inputOffset;

    // RopeQrSplitN参数
    GlobalTensor<mmQcQrOutputType> inputGmRope = mmQcQrResGm_[ropeQrOffset];
    GlobalTensor<float> deqScaleRope = deqScaleQcQrW_[ropeQrOffset];
    GlobalTensor<ropeOutputType> outputGmRope = qrOutGm_[ropeQrResOffset];
    LocalTensor<ropeOutputType> outputLocalRope = shareTmpUb.ReinterpretCast<ropeOutputType>();

    // 如果curStepBatchSize是偶数，则两个核平分；如果curStepBatchSize是奇数，则奇数核比偶数核多分一个
    uint32_t ropeDstStride = baseParams_->headSizeQr - colQr;
    uint32_t ropeCnt = (mmQcQrParam_.m + subBlockIdx_) >> 1;
    uint32_t ropeCntDown= mmQcQrParam_.m >> 1; // 向下取整，处理奇数核的偏移
    int64_t ropeStride = int64_t(baseParams_->numHeadSize) * int64_t(colQc + colQr);
    uint32_t inputOffsetRope = ropeCntDown * subBlockIdx_ * ropeStride;
    uint32_t outputOffsetRope = ropeCntDown * subBlockIdx_ * baseParams_->headSizeQr;
    uint32_t deqScaleOffset =0;
    uint32_t colOffsetRope = 0;
    uint32_t deQuantScaleCqOffset = ropeCntDown * subBlockIdx_ * blockAlign;

    DataCopyParams outputRopeParams {
        static_cast<uint16_t>(ropeCnt),
        static_cast<uint16_t>(colQr * sizeof(ropeOutputType) / ALIGN_BLOCK_SIZE),
        0,
        static_cast<uint16_t>(ropeDstStride * sizeof(ropeOutputType) / ALIGN_BLOCK_SIZE)};

    // cube一次处理row*colCube，对应的两个vec一次处理row*colQc，两vec之间切colQc
    // 等cube生产足够数据了以后，vec开始消费
    while (colOffsetCube < oriCol) {    // 循环CeilDiv(oriCol, colCube)次
        colOffsetCube += colCube;
        if (colOffsetCube > oriCol) {   // 当oriCol不被colCube整除时，mm最后一个base块需要刷新col end
            colOffsetCube = oriCol;
        }
        CrossCoreWaitFlag(FINISH_MM3_SPLIT_N_EVENT);
        // DequantSplitN
        while (colOffsetVec + colQc <= colOffsetCube) {   // 循环singleNumHeadSize次
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            DataCopy(inputLocal, inputGm[inputOffset], inputCopyParams);
            DataCopy(scaleLocal, scale1Gm[inputOffset], colQc >> 1);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            // cast
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Cast(computeLocal, inputLocal, RoundMode::CAST_RINT, count);
            PipeBarrier<PIPE_V>();
            // 类型C为float每次最多操作64个，colQc = 128，一个核处理64
            Mul<float, true>(computeLocal, computeLocal, scaleLocal, colQc >> 1, row,
                {1, 1, 1, blockNumPerRowEachLoop, blockNumPerRowEachLoop, 0});
            PipeBarrier<PIPE_V>();
            Mul<float, true>(computeLocal, computeLocal, scale2Local, colQc >> 1, row,
                {1, 1, 0, blockNumPerRowEachLoop, blockNumPerRowEachLoop, 1});
            PipeBarrier<PIPE_V>();
            // cast
            Cast(outputLocal, computeLocal, RoundMode::CAST_RINT, count);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
            // copy out
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
            DataCopy(outputGm[outputOffset], outputLocal, outputCopyParams);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(FINISH_QC_DEQUANT_EVENT);
            colOffsetVec += (colQc + colQr);
            inputOffset += (colQc + colQr);
            outputOffset += colQc;
        }
        // RopeQrSplitN
        while ((colOffsetRope + colQc + colQr) <= colOffsetCube) {
            LocalTensor<uint8_t> ropeShareTmpUb = outputLocalRope[ropeCnt * colQr].template ReinterpretCast<uint8_t>();
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);

            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);

            RotaryPosEmbPerHead<mmQcQrOutputType, ropeComputType, ropeOutputType>(inputGmRope[inputOffsetRope],
                cosLocal_, sinLocal_, ropeStride, ropeStride, ropeCnt,
                colQr, ropeShareTmpUb, outputLocalRope, deqScaleRope[deqScaleOffset],
                dequantTool_.deQuantScaleCqLocal_[deQuantScaleCqOffset]);

            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);

            DataCopy(outputGmRope[outputOffsetRope], outputLocalRope, outputRopeParams);

            colOffsetRope += (colQc + colQr);
            inputOffsetRope += (colQc + colQr);
            deqScaleOffset += (colQc + colQr);
            outputOffsetRope += colQr;
        }
    }
}

// 用于高吞吐dequant切N场景
template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulQnPreDequantSplitN(int64_t mmQnPreDequantOffset,
                                                                            int64_t mmQnPreDequantResOffset)
{
    if (cubeBlockIdx_ >= baseParams_->mm3BlockNum) {
        return;
    }
    // mmQcQr一个C核算stepBatchSize * singleN，每两个V核做对应C核输出的Qc部分的dequant
    // singleN一定整除 (dimHeadSizeQc + dimHeadSizeQc)，保证dequant能找到dimHeadSizeQc部分的起始位置
    uint32_t subBlockIdx_ = blockIdx_ % 2;
    uint32_t srcStride = baseParams_->headSizeQc + baseParams_->headSizeQr - baseParams_->dimHeadSizeQc / 2;
    uint32_t dstStride = baseParams_->headSizeQc - baseParams_->dimHeadSizeQc / 2;
    LocalTensor<uint8_t> shareTmpUb = shareBuffer_.Get<uint8_t>();
    DequantSplitN(mmQcQrResGm_[mmQnPreDequantOffset], deqScaleQcQrW_[mmQnPreDequantOffset],
        dequantTool_.deQuantScaleCqLocal_, mmQcQrParam_.m, mmQcQrParam_.baseN,
        baseParams_->dimHeadSizeQc, baseParams_->dimHeadRope, mmQcQrParam_.n, srcStride, dstStride,
        mmQcQrResDequantGm_[mmQnPreDequantResOffset], shareTmpUb, subBlockIdx_);
}

// 用于算力切分dequant切N场景
template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulQnPreDequantSplitN(int64_t mmQnPreDequantOffset,
                                                                            int64_t mmQnPreDequantResOffset,
                                                                            int64_t qcQrScaleOffset)
{
    if (blockIdx_ >= qCCoreNum * 2) {
        return;
    }
    uint32_t subBlockIdx_ = blockIdx_ % 2;
    uint32_t oriCol = (baseParams_->headSizeQc) / qCCoreNum;
    uint32_t curCol = (baseParams_->headSizeQc) / (qCCoreNum * 2);
    uint32_t srcStride = baseParams_->headSizeQc - curCol;
    uint32_t dstStride = baseParams_->headSizeQc - curCol;
    LocalTensor<uint8_t> shareTmpUb = shareBuffer_.Get<uint8_t>();
    DequantSplitN(mmQcQrResGm_[mmQnPreDequantOffset], deqScaleQcQrW_[qcQrScaleOffset], dequantTool_.deQuantScaleCqLocal_.GetValue(0), mmQcQrParam_.m, 
            curCol, oriCol, srcStride, dstStride, mmQcQrResDequantGm_[mmQnPreDequantResOffset], shareTmpUb, subBlockIdx_);
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulQnPreDequant(int64_t mmQnPreDequantOffset,
                                                                      int64_t mmQnPreDequantResOffset,
                                                                      int64_t curVecToken)
{
    if (blockIdx_ >= curVectorBlockNum_) {
        return;
    }
    for (int64_t curVecTokenIdx = 0; curVecTokenIdx < curVecToken; curVecTokenIdx++) {
        LocalTensor<uint8_t> shareTmpUb = shareBuffer_.Get<uint8_t>();
        Dequant(mmQcQrResGm_[mmQnPreDequantOffset], deqScaleQcQrW_, deQuantScaleCq_[curVecTokenIdx], baseParams_->stepNumHeadDequant,
            baseParams_->dimHeadSizeQc, baseParams_->numHeadSize, baseParams_->dimHeadRope,
            mmQcQrResDequantGm_[mmQnPreDequantResOffset], shareTmpUb);
        mmQnPreDequantOffset += baseParams_->headSizeQc + baseParams_->headSizeQr;
        mmQnPreDequantResOffset += baseParams_->headSizeQc;
    }
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatlulQnDynamicQuant(int64_t batchOffset, int64_t curStepBatchSize,
                                                                          int64_t numHeadOffset, int64_t mmQnLoopTime)
{
    // mmQn按照N分核，此处vec的处理也按照N分核，没有任务的核直接返回
    if (blockIdx_ >= baseParams_->mm4BlockNum * 2) {
        return;
    }
    // 如果curStepBatchSize是偶数，则两个核平分；如果curStepBatchSize是奇数，则奇数核比偶数核多分一个
    // >> 1 是将curStepBatchSize分到每个vec核上；
    int64_t curStepBatchSizeVec = (curStepBatchSize + (blockIdx_ & 1)) >> 1;
    if (curStepBatchSizeVec == 0) {
        return;
    }
    // 由于两个vec核分curStepBatchSize，各处理curStepBatchSize/2，blockIdx_ & 1 表示是否为第二个vec核
    int64_t dynamicQuantQueryOffset = (blockIdx_ & 1) * (curStepBatchSize >> 1) * int64_t(baseParams_->numHeadSize) * int64_t(baseParams_->headSizeCkv) +
        numHeadOffset * int64_t(baseParams_->headSizeCkv);
    int64_t dynamicQuantQueryResOffset = batchOffset * int64_t(baseParams_->numHeadSize) * int64_t(baseParams_->headSizeCkv) +
        (blockIdx_ & 1) * (curStepBatchSize >> 1) * int64_t(baseParams_->numHeadSize) * int64_t(baseParams_->headSizeCkv) +
        numHeadOffset * int64_t(baseParams_->headSizeCkv);
    int64_t scaleQueryNopeOffset = batchOffset * int64_t(baseParams_->numHeadSize) + 
        (blockIdx_ & 1) * (curStepBatchSize >> 1) * int64_t(baseParams_->numHeadSize) + numHeadOffset;
    int64_t queryOutStride = baseParams_->numHeadSize * baseParams_->headSizeCkv;

    LocalTensor<uint8_t> shareTmpUb = shareBuffer_.Get<uint8_t>();
    for (int64_t loopIdx = 0; loopIdx < mmQnLoopTime; loopIdx++) {
        DynamicQuantPerhead(mmQnResGm_[dynamicQuantQueryOffset], 
                            curStepBatchSizeVec,
                            baseParams_->headSizeCkv, 
                            shareTmpUb, 
                            dequantScaleQNopeGm_[scaleQueryNopeOffset],
                            queryOutGm_[dynamicQuantQueryResOffset],
                            baseParams_->numHeadSize,
                            queryOutStride);
 
        dynamicQuantQueryOffset += baseParams_->headSizeCkv;
        scaleQueryNopeOffset += 1;
        dynamicQuantQueryResOffset += baseParams_->headSizeCkv;
    }
}

// output = input * quantScaleCkv / dequantScaleQn
// where input.shape = [BS, N, D], quantScaleCkv = [1, 1], dequantScaleQn = [BS, N, 1]
// Supported quant mode: quantScaleCkv in per-tensor, dequantScaleQn in per-token-head
template<typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::RopeQrPostProcess(int64_t batchOffset,
                                                                       int64_t curStepBatchSize,
                                                                       int64_t numHeadOffset,
                                                                       int64_t mmQnLoopTime)
{
    // mmQn按照N分核，此处vec的处理也按照N分核，没有任务的核直接返回
    if (blockIdx_ >= baseParams_->mm4BlockNum * 2) {
        return;
    }
    // 如果curStepBatchSize是偶数，则两个核平分；如果curStepBatchSize是奇数，则奇数核比偶数核多分一个
    // >> 1 是将curStepBatchSize分到每个vec核上；
    int64_t curStepBatchSizeVec = (curStepBatchSize + (blockIdx_ & 1u)) >> 1; // V0 gets (curStepBatchSize / 2), V1 gets ((curStepBatchSize + 1) / 2)
    if (curStepBatchSizeVec == 0) {
        return;
    }
    // 由于两个vec核分curStepBatchSize，各处理curStepBatchSize/2，blockIdx_ & 1 表示是否为第二个vec核
    int64_t dequantScaleQNopeOffset = batchOffset * int64_t(baseParams_->numHeadSize) + 
                            (blockIdx_ & 1u) * (curStepBatchSize >> 1u) * int64_t(baseParams_->numHeadSize) + numHeadOffset;
    int64_t qrPostProcessResOffset = batchOffset * int64_t(baseParams_->headSizeQr) +
                                    (blockIdx_ & 1u) * (curStepBatchSize >> 1u) * int64_t(baseParams_->headSizeQr) +
                                    numHeadOffset * int64_t(baseParams_->dimHeadRope);
    int64_t qrOutputStride = baseParams_->numHeadSize * baseParams_->dimHeadRope;

    float quantScaleCkv = quantScaleCkvGm_.GetValue(0);
    
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

    // per-head循环
    LocalTensor<uint8_t> shareTmpUb = shareBuffer_.Get<uint8_t>();
    for (int64_t loopIdx = 0; loopIdx < mmQnLoopTime; loopIdx++) {
        RotaryPostProcess<ropeOutputType, ropeComputType>(qrOutGm_[qrPostProcessResOffset],
            dequantScaleQNopeGm_[dequantScaleQNopeOffset], shareTmpUb, quantScaleCkv, curStepBatchSizeVec,
            baseParams_->dimHeadRope, qrOutGm_[qrPostProcessResOffset], qrOutputStride, baseParams_->numHeadSize);

        qrPostProcessResOffset += baseParams_->dimHeadRope;
        dequantScaleQNopeOffset += 1;
    }
}

template <typename MLAPT>
__aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulQnDynamicQuantAndRopeProcess(int64_t batchOffset,
                                                                                        int64_t curStepBatchSize,
                                                                                        int64_t numHeadOffset,
                                                                                        int64_t mmQnLoopTime)
{
    if (blockIdx_ >= baseParams_->mm4BlockNum * 2) {
        return;
    }

    constexpr uint32_t EVENT_V_MTE2_0 = EVENT_ID0;
    constexpr uint32_t EVENT_V_MTE2_1 = EVENT_ID3;
    constexpr uint32_t EVENT_MTE3_V_0 = EVENT_ID0;
    constexpr uint32_t EVENT_MTE3_V_1 = EVENT_ID3;
    // 等待前面的Qr部分完成
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_V_MTE2_0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_V_MTE2_0);

    // 如果curStepBatchSize是偶数，则两个核平分；如果curStepBatchSize是奇数，则奇数核比偶数核多分一个
    // >> 1 是将curStepBatchSize分到每个vec核上；
    int64_t curStepBatchSizeVec = (curStepBatchSize + (blockIdx_ & 1u)) >> 1;
    if (curStepBatchSizeVec == 0) {
        return;
    }
    // 由于两个vec核分curStepBatchSize，各处理curStepBatchSize/2，blockIdx_ & 1 表示是否为第二个vec核
    int64_t dynamicQuantQueryOffset = (blockIdx_ & 1u) * (curStepBatchSize >> 1) * int64_t(baseParams_->numHeadSize) * int64_t(baseParams_->headSizeCkv) +
        numHeadOffset * int64_t(baseParams_->headSizeCkv);
    int64_t dynamicQuantQueryResOffset = batchOffset * int64_t(baseParams_->numHeadSize) * int64_t(baseParams_->headSizeCkv) +
        (blockIdx_ & 1u) * (curStepBatchSize >> 1) * int64_t(baseParams_->numHeadSize) * int64_t(baseParams_->headSizeCkv) +
        numHeadOffset * int64_t(baseParams_->headSizeCkv);
    int64_t scaleQueryNopeOffset = batchOffset * int64_t(baseParams_->numHeadSize) + 
        (blockIdx_ & 1u) * (curStepBatchSize >> 1) * int64_t(baseParams_->numHeadSize) + numHeadOffset;
    int64_t queryOutStride = baseParams_->numHeadSize * baseParams_->headSizeCkv;

    int64_t dequantScaleQNopeOffset = batchOffset * int64_t(baseParams_->numHeadSize) + 
                            (blockIdx_ & 1u) * (curStepBatchSize >> 1) * int64_t(baseParams_->numHeadSize) + numHeadOffset;
    int64_t qrPostProcessResOffset = batchOffset * int64_t(baseParams_->headSizeQr) +
                                    (blockIdx_ & 1u) * (curStepBatchSize >> 1) * int64_t(baseParams_->headSizeQr) +
                                    numHeadOffset * int64_t(baseParams_->dimHeadRope);
    int64_t qrOutputStride = baseParams_->numHeadSize * baseParams_->dimHeadRope;

    LocalTensor<uint8_t> shareTmpUb = shareBuffer_.Get<uint8_t>();

    float quantScaleCkv = quantScaleCkvGm_.GetValue(0);
    
    // Dynamic Quant
    SetFlag<HardEvent::MTE3_V>(EVENT_MTE3_V_1);
    SetFlag<HardEvent::V_MTE2>(EVENT_V_MTE2_0);

    // Rope Post Process
    SetFlag<HardEvent::V_MTE2>(EVENT_V_MTE2_1);

    // per-head循环
    for (int64_t loopIdx = 0; loopIdx < mmQnLoopTime; loopIdx++) {
        CrossCoreWaitFlag(FINISH_MM4_SPLIT_N_EVENT);
        DynamicQuantWithRopePostProcess(mmQnResGm_[dynamicQuantQueryOffset], 
                            curStepBatchSizeVec,
                            baseParams_->headSizeCkv, 
                            shareTmpUb, 
                            dequantScaleQNopeGm_[scaleQueryNopeOffset],
                            queryOutGm_[dynamicQuantQueryResOffset],
                            baseParams_->numHeadSize,
                            queryOutStride,
                            // Rope Post Process
                            qrOutGm_[qrPostProcessResOffset],
                            quantScaleCkv, baseParams_->dimHeadRope,
                            qrOutGm_[qrPostProcessResOffset], qrOutputStride);

        dynamicQuantQueryOffset += baseParams_->headSizeCkv;
        scaleQueryNopeOffset += 1;
        dynamicQuantQueryResOffset += baseParams_->headSizeCkv;
        qrPostProcessResOffset += baseParams_->dimHeadRope;
    }
    // Rope Post Process
    WaitFlag<HardEvent::V_MTE2>(EVENT_V_MTE2_1);
    // Dynamic Quant
    WaitFlag<HardEvent::V_MTE2>(EVENT_V_MTE2_0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_MTE3_V_1);
}

} // namespace MlaProlog

#endif // MLA_PROLOG_VEC_S1_CUB_S2_H