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
 //#include "service_quant_matmul.h"
 #include "service_rms_norm.h"
 #include "service_gather_sin_cos.h"
 #include "service_rotary_position_embedding.h"
 #include "service_scatter_cache.h"
 
 namespace MlaProlog {
 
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
                                 __gm__ uint8_t *dequantScaleCq, __gm__ uint8_t *dequantScaleQcQr,
                                 __gm__ uint8_t *dequantScaleCkvKr, __gm__ uint8_t *quantScaleCq,
                                 __gm__ uint8_t *queryOut, __gm__ uint8_t *queryRopeOut, __gm__ uint8_t *workspace);
     __aicore__ inline void Process();
     __aicore__ inline void MMParamInit();
     __aicore__ inline void UpdateStepBatchParams(int64_t curStepBatchSize);
 private:
 
     __aicore__ inline void MatmulCq(int64_t tokenXOffset, int64_t weightDqOffset, int64_t cqResOffset);
     __aicore__ inline void MatmulCkvKr(int64_t tokenXOffset, int64_t weightDkvKrOffset, int64_t ckvKrResOffset);
     __aicore__ inline void MatmulQcQr(int64_t weightUqQrOffset,int64_t qcQrResOffset);
     __aicore__ inline void MatmulQn(int64_t qcOffset, int64_t weightUkOffset, int64_t qnResOffset, int64_t mmQnLoopTime);
     __aicore__ inline void GetSinCos(int64_t tokenIndex);
     __aicore__ inline void RmsNormCq(int64_t rmsNormCqOffset);
     __aicore__ inline void RmsNormRopeScatterCkvKr(int64_t tokenIndex, int64_t rmsNormCkvOffset, int64_t ropeKrOffset);
     __aicore__ inline void RopeQr(int64_t ropeQrOffset, int64_t ropeQrResOffset);
     
 public:
     using mmInputType = typename MLAPT::mmInputType;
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
     using cacheType = typename MLAPT::cacheType;
 
 #ifdef USE_MM_API_MLAP
     typedef MatmulType<TPosition::GM, CubeFormat::ND, mmInputType, true> aCqCkvKrType;
     typedef MatmulType<TPosition::GM, CubeFormat::NZ, mmInputType, true> bCqCkvKrType;
     typedef MatmulType<TPosition::GM, CubeFormat::ND, mmCqOutputType> cCqCkvKrType;
     typedef MatmulType<TPosition::GM, CubeFormat::ND, mmInputType> biasCqCkvKrType;
     using mmCqCkvKrType = MatmulImpl<aCqCkvKrType, bCqCkvKrType, cCqCkvKrType, biasCqCkvKrType>; // 各个matmul需要调整配置
 
     typedef MatmulType<TPosition::GM, CubeFormat::ND, mmInputType, true> aQcQrType;
     typedef MatmulType<TPosition::GM, CubeFormat::NZ, mmInputType, true> bQcQrType;
     typedef MatmulType<TPosition::GM, CubeFormat::ND, mmQcQrOutputType> cQcQrType;
     typedef MatmulType<TPosition::GM, CubeFormat::ND, mmInputType> biasQcQrType;
     using mmQcQrType = MatmulImpl<aQcQrType, bQcQrType, cQcQrType, biasQcQrType>;
 
     typedef MatmulType<TPosition::GM, CubeFormat::ND, mmInputType, true> aQnType;
     typedef MatmulType<TPosition::GM, CubeFormat::ND, mmInputType, true> bQnType;
     typedef MatmulType<TPosition::GM, CubeFormat::ND, mmQnOutputType> cQnType;
     typedef MatmulType<TPosition::GM, CubeFormat::ND, mmInputType> biasQnType;
     using mmQnType = MatmulImpl<aQnType, bQnType, cQnType, biasQnType>;
 
     mmCqCkvKrType mmCqCkvKr_;
     mmQcQrType mmQcQr_;
     mmQnType mmQn_;
 
     MMParams mmCqParam_;
     MMParams mmCkvKrParam_;
     MMParams mmQcQrParam_;
     MMParams mmQnParam_;
 #endif    
 
 private:
     TPipe* pipe_;
     const MlaPrologTilingData* __restrict tilingData_;
     const MlaPrologBaseParams* __restrict baseParams_;
     uint32_t blockIdx_ = 0U;
     int64_t vectorRow_ = 1;
     int64_t curVectorBlockNum_;
 
     // GM
     GlobalTensor<mmInputType> tokenXGm_;
     GlobalTensor<mmInputType> weightDqGm_;
     GlobalTensor<mmInputType> weightUqQrGm_;
     GlobalTensor<mmInputType> weightUkGm_;
     GlobalTensor<mmInputType> weightDkvKrGm_;
     GlobalTensor<rmsNormGammaType> rmsnormGammaCqGm_;
     GlobalTensor<rmsNormGammaType> rmsnormGammaCkvGm_;
     GlobalTensor<ropeSinCosType> ropeSinGm_;
     GlobalTensor<ropeSinCosType> ropeCosGm_;
     GlobalTensor<int64_t> cacheIndexGm_;
     GlobalTensor<cacheType> kvCacheGm_;
     GlobalTensor<cacheType> krCacheGm_;
     GlobalTensor<ropeOutputType> qrOutGm_;
 
     GlobalTensor<mmCqOutputType> mmCqResGm_;
     GlobalTensor<mmCkvKrOutputType> mmCkvKrResGm_;
     GlobalTensor<mmQcQrOutputType> mmQcQrResGm_;
     GlobalTensor<mmQnOutputType> mmQnResGm_;  // 直接输出到outGm
     
 
     // UB
     TQue<QuePosition::VECOUT, 1> rmsNormCqOutQueue_;
     TQue<QuePosition::VECOUT, 1> ropeQrOutQueue_;
     TQue<QuePosition::VECOUT, 1> scatterOutputQueue_;   
 
     TBuf<TPosition::VECCALC> sincosBuffer_;
 
     TBuf<TPosition::VECCALC> gatherShareBuffer_;
     TBuf<TPosition::VECCALC> rmsNormCqShareBuffer_;
     TBuf<TPosition::VECCALC> rmsNormCkvShareBuffer_;
     TBuf<TPosition::VECCALC> ropeKrShareBuffer_;
     TBuf<TPosition::VECCALC> ropeQrShareBuffer_;
 
     LocalTensor<ropeComputType> cosLocal_;
     LocalTensor<ropeComputType> sinLocal_;    
 };
 
 template<typename MLAPT>
 __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::Init(__gm__ uint8_t *tokenX, __gm__ uint8_t *weightDq,
                                                         __gm__ uint8_t *weightUqQr, __gm__ uint8_t *weightUk,
                                                         __gm__ uint8_t *weightDkvKr, __gm__ uint8_t *rmsnormGammaCq,
                                                         __gm__ uint8_t *rmsnormGammaCkv, __gm__ uint8_t *ropeSin,
                                                         __gm__ uint8_t *ropeCos, __gm__ uint8_t *cacheIndex,
                                                         __gm__ uint8_t *kvCache, __gm__ uint8_t *krCache,
                                                         __gm__ uint8_t *dequantScaleCq,
                                                         __gm__ uint8_t *dequantScaleQcQr,
                                                         __gm__ uint8_t *dequantScaleCkvKr,
                                                         __gm__ uint8_t *quantScaleCq, __gm__ uint8_t *queryOut,
                                                         __gm__ uint8_t *queryRopeOut, __gm__ uint8_t *workspace) {
 #ifdef USE_MM_API_MLAP
     if ASCEND_IS_AIC {
         mmCqCkvKr_.SetSubBlockIdx(0);
         mmCqCkvKr_.Init(&tilingData_->bmm1TilingData, pipe_); // 待改成bmm12TilingData，mm1 mm2 共用
         mmQcQr_.SetSubBlockIdx(0);
         mmQcQr_.Init(&tilingData_->bmm3TilingData, pipe_);
         mmQn_.SetSubBlockIdx(0);
         mmQn_.Init(&tilingData_->bmm4TilingData, pipe_);
     }
 #endif
 
     blockIdx_ = GetBlockIdx(); // cube:0-23  vec:0-47
     curVectorBlockNum_ = int64_t(baseParams_->vectorBlockNum);
 
     MMParamInit();
 
     // GM
     tokenXGm_.SetGlobalBuffer((__gm__ mmInputType *)tokenX);
     weightDqGm_.SetGlobalBuffer((__gm__ mmInputType *)weightDq);   // NZ
     weightUqQrGm_.SetGlobalBuffer((__gm__ mmInputType *)weightUqQr);   // NZ
     weightUkGm_.SetGlobalBuffer((__gm__ mmInputType *)weightUk);
     weightDkvKrGm_.SetGlobalBuffer((__gm__ mmInputType *)weightDkvKr);  // NZ
     rmsnormGammaCqGm_.SetGlobalBuffer((__gm__ rmsNormGammaType *)rmsnormGammaCq);
     rmsnormGammaCkvGm_.SetGlobalBuffer((__gm__ rmsNormGammaType *)rmsnormGammaCkv);
     ropeSinGm_.SetGlobalBuffer((__gm__ ropeSinCosType *)ropeSin);
     ropeCosGm_.SetGlobalBuffer((__gm__ ropeSinCosType *)ropeCos);
     cacheIndexGm_.SetGlobalBuffer((__gm__ int64_t *)cacheIndex);
     kvCacheGm_.SetGlobalBuffer((__gm__ cacheType *)kvCache);
     krCacheGm_.SetGlobalBuffer((__gm__ cacheType *)krCache);
     mmQnResGm_.SetGlobalBuffer((__gm__ mmQnOutputType *)queryOut);
     qrOutGm_.SetGlobalBuffer((__gm__ ropeOutputType *)queryRopeOut);
     // workspace
     int64_t workspaceOffset = 0;
     mmCqResGm_.SetGlobalBuffer((__gm__ mmCqOutputType *)workspace);         // bf16   32 * 1536
     workspaceOffset += int64_t(baseParams_->stepBatchSize) * int64_t(baseParams_->headSizeCq) * sizeof(mmCqOutputType);
     mmCkvKrResGm_.SetGlobalBuffer((__gm__ mmCkvKrOutputType *)(workspace + workspaceOffset));   // bf16   32 * (512+64)
     workspaceOffset += int64_t(baseParams_->stepBatchSize) *
                        int64_t(baseParams_->headSizeCkv + baseParams_->dimHeadRope) *
                        sizeof(mmCkvKrOutputType);
     mmQcQrResGm_.SetGlobalBuffer((__gm__ mmQcQrOutputType *)(workspace + workspaceOffset));     // bf16   32 * 32 * (128+64)
 
     if ASCEND_IS_AIV {
         pipe_->InitBuffer(rmsNormCqOutQueue_, 1, 
             vectorRow_ * baseParams_->headSizeCq * sizeof(rmsNormCqOutputType));   // [1, 1536] bf16
         pipe_->InitBuffer(ropeQrOutQueue_, 1,
             baseParams_->headSizeQr * sizeof(ropeOutputType)); // [32, 64] bf16
         pipe_->InitBuffer(scatterOutputQueue_, 1,
                 vectorRow_ * baseParams_->headSizeCkv * sizeof(rmsNormCkvOutputType)); // [1, 512] bf16
 
         pipe_->InitBuffer(sincosBuffer_, 2 * baseParams_->dimHeadRope * sizeof(ropeComputType)); // [2, 64] float
 
         pipe_->InitBuffer(gatherShareBuffer_, 2 * baseParams_->dimHeadRope * sizeof(ropeSinCosType));  // [2, 64] bf16
         pipe_->InitBuffer(rmsNormCqShareBuffer_, 24 * 1024);
         pipe_->InitBuffer(rmsNormCkvShareBuffer_, 8 * 1024);
         pipe_->InitBuffer(ropeKrShareBuffer_, 8 * 1024);
         pipe_->InitBuffer(ropeQrShareBuffer_,
             (baseParams_->numHeadSize * baseParams_->dimHeadRope) *
             (3 * sizeof(ropeComputType) + sizeof(mmCkvKrOutputType))
         );
 
         cosLocal_ = sincosBuffer_.Get<ropeComputType>();
         sinLocal_ = cosLocal_[baseParams_->dimHeadRope];
     }
 }
 
 template<typename MLAPT>
 __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MMParamInit() {
     mmCqParam_.m = baseParams_->stepBatchSize; // 32
     mmCqParam_.n = baseParams_->headSizeCq / baseParams_->mm1BlockNum; // 1536 / 24  = 64
     mmCqParam_.k = baseParams_->headSizeX; // 7168
     mmCqParam_.needSetOrgShape = 1;
     mmCqParam_.orgM = mmCqParam_.m;
     mmCqParam_.orgN = mmCqParam_.n;
     mmCqParam_.orgKa = mmCqParam_.k;
     mmCqParam_.orgKb = mmCqParam_.k;
     mmCqParam_.orgKc = baseParams_->headSizeCq;  // 1536
 
     mmCkvKrParam_.m = baseParams_->stepBatchSize; // 32
     mmCkvKrParam_.n = (baseParams_->headSizeCkv + baseParams_->dimHeadRope) / baseParams_->mm2BlockNum; // 576 / 9  = 64
     mmCkvKrParam_.k = baseParams_->headSizeX; // 7168
     mmCkvKrParam_.needSetOrgShape = 1;
     mmCkvKrParam_.orgM = mmCkvKrParam_.m;
     mmCkvKrParam_.orgN = mmCkvKrParam_.n;
     mmCkvKrParam_.orgKa = mmCkvKrParam_.k;
     mmCkvKrParam_.orgKb = mmCkvKrParam_.k;
     mmCkvKrParam_.orgKc = (baseParams_->headSizeCkv + baseParams_->dimHeadRope);  // 576
 
     mmQcQrParam_.m = baseParams_->stepBatchSize; // 32
     mmQcQrParam_.n = (baseParams_->headSizeQc + baseParams_->headSizeQr) / baseParams_->mm3BlockNum; // (128 * 32 + 64 * 32) / 24  = 256
     mmQcQrParam_.k = baseParams_->headSizeCq; // 1536
     mmQcQrParam_.needSetOrgShape = 1;
     mmQcQrParam_.orgM = mmQcQrParam_.m;
     mmQcQrParam_.orgN = mmQcQrParam_.n;
     mmQcQrParam_.orgKa = mmQcQrParam_.k;
     mmQcQrParam_.orgKb = mmQcQrParam_.k;
     mmQcQrParam_.orgKc = (baseParams_->headSizeQc + baseParams_->headSizeQr); // (128 * 32 + 64 * 32)
 
     mmQnParam_.m = baseParams_->stepBatchSize; // 32
     mmQnParam_.n = baseParams_->headSizeCkv; // 512
     mmQnParam_.k = baseParams_->dimHeadSizeQc; // 128, 这里numHeadSize被分核，matmul设置里不体现
     mmQnParam_.needSetOrgShape = 1;
     mmQnParam_.orgM = mmQnParam_.m;
     mmQnParam_.orgN = mmQnParam_.n;
     mmQnParam_.orgKa = baseParams_->headSizeQc + baseParams_->headSizeQr;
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
                              int64_t(baseParams_->headSizeCq) /
                              baseParams_->mm1BlockNum * blockIdx_;  // 7168 * 64 * idx
     int64_t cqResOffset = int64_t(baseParams_->headSizeCq) / baseParams_->mm1BlockNum * blockIdx_;  // 64 * idx
 
     int64_t weightDkvKrOffset = int64_t(baseParams_->headSizeX) *
                                 int64_t(baseParams_->headSizeCkv + baseParams_->dimHeadRope) /
                                 baseParams_->mm2BlockNum * blockIdx_;  // 7168 * (512 + 64) / 9 * idx = 7168 * 64 * idx
     int64_t ckvKrResOffset = int64_t(baseParams_->headSizeCkv + baseParams_->dimHeadRope) /
                              baseParams_->mm2BlockNum * blockIdx_;  //  (512 + 64) / 9 * idx  = 64 * idx
 
     int64_t weightUqQrOffset = int64_t(baseParams_->headSizeCq) *
                                int64_t(baseParams_->headSizeQc + baseParams_->headSizeQr) /
                                baseParams_->mm3BlockNum * blockIdx_;  // 1536 * (32 * 128 + 32 * 64) / 24 * idx = 1536 * 256 * idx
     int64_t qcQrResOffset = int64_t(baseParams_->headSizeQc + baseParams_->headSizeQr) /
                             baseParams_->mm3BlockNum * blockIdx_;  // (32 * 128 + 32 * 64) / 24 * idx = 256 * idx
 
     int64_t qcOffset;
     int64_t weightUkOffset;
     int64_t qnResOffset;   // BS, N, Dq
     int64_t mmQnLoopTime;
     if (blockIdx_ < 16) {
         mmQnLoopTime = int64_t(baseParams_->numHeadSize / 32U);
         int64_t numHeadOffset = blockIdx_ * mmQnLoopTime;
         qcOffset = int64_t(baseParams_->dimHeadSizeQc + baseParams_->dimHeadRope) * numHeadOffset;  // (128 + 64) * idx
         weightUkOffset = int64_t(baseParams_->dimHeadSizeQc) * int64_t(baseParams_->headSizeCkv) * numHeadOffset;   // (128 * 512) * idx
         qnResOffset = int64_t(baseParams_->headSizeCkv) * numHeadOffset;
     } else {
         mmQnLoopTime = int64_t(baseParams_->numHeadSize / 32U) * 2;
         int64_t numHeadOffset = (blockIdx_ - 8) * mmQnLoopTime;
         qcOffset = int64_t(baseParams_->dimHeadSizeQc + baseParams_->dimHeadRope) * numHeadOffset;  // (128 + 64) * idx
         weightUkOffset = int64_t(baseParams_->dimHeadSizeQc) * int64_t(baseParams_->headSizeCkv) * numHeadOffset;   // (128 * 512) * idx
         qnResOffset = int64_t(baseParams_->headSizeCkv) * numHeadOffset;
     }
 
     // AIV的offset参数
     int64_t rmsNormCqOffset = baseParams_->headSizeCq * blockIdx_;  //  1536 * idx
     int64_t rmsNormCkvOffset = (baseParams_->headSizeCkv + baseParams_->dimHeadRope) * blockIdx_;  // (512 + 64) * idx
     int64_t ropeKrOffset = baseParams_->headSizeCkv + (baseParams_->headSizeCkv + baseParams_->dimHeadRope) * blockIdx_;  // 512 + (512 + 64) * idx
     int64_t ropeQrOffset = baseParams_->dimHeadSizeQc + int64_t(baseParams_->numHeadSize) *
                            int64_t(baseParams_->dimHeadSizeQc + baseParams_->dimHeadRope) * blockIdx_; // 128 + 32 * (128 + 64) * idx
     int64_t ropeQrResOffset = int64_t(baseParams_->headSizeQr) * blockIdx_; // 32 * 64 * idx;
     // 按BS合轴切分step
     int64_t bsSize = int64_t(baseParams_->batchSize) * int64_t(baseParams_->seq1Size);
     // 需要考虑BS合轴的尾块情况
     for (int64_t batchOffset = 0; batchOffset < bsSize; batchOffset += baseParams_->stepBatchSize) {
         if (bsSize - batchOffset < baseParams_->stepBatchSize) {
             UpdateStepBatchParams(bsSize - batchOffset);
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
             MatmulQcQr(weightUqQrOffset, qcQrResOffset);
             CrossCoreSetFlag<0x2, PIPE_FIX>(0x8);
 
             // wait all of MatmulQcQr at diff cube
             // 由于 MatmulQn 和 MatmulQcQr的分核策略不一样，MatmulQn又依赖MatmulQcQr的输出
             // 需要等所有cube核上的MatmulQcQr执行完后才能启动MatmulQn
             CrossCoreSetFlag<0x0, PIPE_FIX>(0x9);
             CrossCoreWaitFlag(0x9);
             MatmulQn(qcOffset, weightUkOffset, qnResOffset, mmQnLoopTime);
             // MatmulQn的结果直接输出到 queryOut, qnOffset需要按Batch轴偏移
             qnResOffset += int64_t(baseParams_->stepBatchSize) * int64_t(baseParams_->headSizeCkv) *
                            int64_t(baseParams_->numHeadSize);
         }
         if ASCEND_IS_AIV {
             int64_t tokenIndex = batchOffset + blockIdx_;
             GetSinCos(tokenIndex);
 
             // wait MatmulCq
             CrossCoreWaitFlag(0x6);
             // wait all vector
             CrossCoreSetFlag<0x0, PIPE_MTE3>(0x9);
             CrossCoreWaitFlag(0x9);
             RmsNormCq(rmsNormCqOffset);
             // wait all cube
             // 由于RmsNormCq和MatmulQcQr的分核策略不一样，需要等所有vector上的RmsNormCq执行完成后才能启动MatmulQcQr
             // 需要所有vector核上的RmsNormCq执行完成后，才发起MatmulQcQr的执行
             CrossCoreSetFlag<0x0, PIPE_MTE3>(0x9);
             CrossCoreWaitFlag(0x9);
             // 保障MatmulQcQr等RmsNormCq
             CrossCoreSetFlag<0x2, PIPE_MTE3>(0x6);
 
             // wait MatmulCkvKr
             CrossCoreWaitFlag(0x7);
             // wait all vector
             CrossCoreSetFlag<0x0, PIPE_MTE3>(0x9);
             CrossCoreWaitFlag(0x9);
             RmsNormRopeScatterCkvKr(tokenIndex, rmsNormCkvOffset, ropeKrOffset);
 
             // wait MatmulQcQr
             CrossCoreWaitFlag(0x8);
             // wait all vector
             CrossCoreSetFlag<0x0, PIPE_MTE3>(0x9);
             CrossCoreWaitFlag(0x9);
             RopeQr(ropeQrOffset, ropeQrResOffset);
             ropeQrResOffset += int64_t(baseParams_->stepBatchSize) * int64_t(baseParams_->headSizeQr);
         }
     }
 }
 
 template<typename MLAPT>
 __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulCq(int64_t tokenXOffset, int64_t weightDqOffset,
                                                             int64_t cqResOffset) {
     if (blockIdx_ >= baseParams_->mm1BlockNum) {
         return;
     }
     // MatmulCq ──> RmsNorm(Cq)
     // [32, 7168] * [7168, 1536] = [32, 1536]
     Matmul<mmInputType, mmCqOutputType, mmCqCkvKrType>(mmCqCkvKr_, tokenXGm_[tokenXOffset],
            weightDqGm_[weightDqOffset], mmCqResGm_[cqResOffset], mmCqParam_);
 }
 
 template<typename MLAPT>
 __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulCkvKr(int64_t tokenXOffset, int64_t weightDkvKrOffset,
                                                                int64_t ckvKrResOffset) {
     if (blockIdx_ >= baseParams_->mm2BlockNum) {
         return;
     }
     // MatmulCkvKr ──> RmsNorm(Ckv)
     //            └──> Rope(Kr)
     // [32, 7168] * [7168, 512+64] = [32, 576]
     Matmul<mmInputType, mmCkvKrOutputType, mmCqCkvKrType>(mmCqCkvKr_, tokenXGm_[tokenXOffset],
         weightDkvKrGm_[weightDkvKrOffset], mmCkvKrResGm_[ckvKrResOffset], mmCkvKrParam_);
 }
 
 template<typename MLAPT>
 __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulQcQr(int64_t weightUqQrOffset, int64_t qcQrResOffset) {
     if (blockIdx_ >= baseParams_->mm3BlockNum) {
         return;
     }
     // RmsNorm(Cq) ──> MatmulQcQr ──> MatmulQn
     //                           └──> Rope(Qr)
     // [32, 1536] * [1536, 32*(128+64)] = [32, 32*192]
     Matmul<rmsNormCqOutputType, mmQcQrOutputType, mmQcQrType>(mmQcQr_, mmCqResGm_, // 复用mmCqResGm_ workspace
         weightUqQrGm_[weightUqQrOffset], mmQcQrResGm_[qcQrResOffset], mmQcQrParam_);
 }
 
 template<typename MLAPT>
 __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::MatmulQn(int64_t qcOffset, int64_t weightUkOffset,
                                                             int64_t qnResOffset, int64_t subLoopTimes) {
     if (blockIdx_ >= baseParams_->mm4BlockNum) {
         return;
     }
     // int64_t subLoopTimes = (blockIdx_ < 16) ? 1 : 2;
     // MatmulQcQr ──> MatmulQn ──> query_out
     // [32, 128] * [128, 512] = [32, 512]
     // [32, 2, 128] * [2, 128, 512] = [32, 2, 512]
     for (int64_t i = 0; i < subLoopTimes; i++) {
         Matmul<mmQcQrOutputType, mmQnOutputType, mmQnType>(mmQn_, mmQcQrResGm_[qcOffset], // 复用workspace
             weightUkGm_[weightUkOffset], mmQnResGm_[qnResOffset], mmQnParam_);
         qcOffset += int64_t(baseParams_->dimHeadSizeQc + baseParams_->dimHeadRope);
         weightUkOffset += int64_t(baseParams_->dimHeadSizeQc) * int64_t(baseParams_->headSizeCkv);
         qnResOffset += baseParams_->headSizeCkv;  
     }
 
 }
 
 template<typename MLAPT>
 __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::GetSinCos(int64_t tokenIndex) {
     if (blockIdx_ >= curVectorBlockNum_) {
         return;
     }
     LocalTensor<uint8_t> shareTmpUb = gatherShareBuffer_.Get<uint8_t>();
     // [1, 64]
     GatherSinCos<ropeSinCosType, ropeComputType>(ropeCosGm_, ropeSinGm_, tokenIndex,
                  shareTmpUb, vectorRow_, baseParams_->dimHeadRope, cosLocal_, sinLocal_);
 }
 
 template<typename MLAPT>
 __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::RmsNormCq(int64_t rmsNormCqOffset) {
     if (blockIdx_ >= curVectorBlockNum_) {
         return;
     }
     // MatmulCq ──> RmsNorm(Cq) ──> MatmulQcQr
     float quantScale = 0;
     LocalTensor<uint8_t> shareTmpUb = rmsNormCqShareBuffer_.Get<uint8_t>();
     LocalTensor<rmsNormCqOutputType> outputLocal = rmsNormCqOutQueue_.AllocTensor<rmsNormCqOutputType>();
     // [1, 1536]
     RmsNorm<mmCqOutputType, rmsNormGammaType, rmsNormComputType, rmsNormCqOutputType>(
         mmCqResGm_[rmsNormCqOffset], rmsnormGammaCqGm_, baseParams_->reciprocalCq, baseParams_->epsilonCq, quantScale,
         vectorRow_, baseParams_->headSizeCq, shareTmpUb, outputLocal);
 
     rmsNormCqOutQueue_.EnQue(outputLocal);
     outputLocal = rmsNormCqOutQueue_.DeQue<rmsNormCqOutputType>();
     // RmsNorm(Cq)的结果拷进mmCqResGm_中，用于MatmulQcQr的A矩阵
     DataCopy(mmCqResGm_[rmsNormCqOffset], outputLocal, baseParams_->headSizeCq);
     rmsNormCqOutQueue_.FreeTensor(outputLocal);
 }
 
 template<typename MLAPT>
 __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::RmsNormRopeScatterCkvKr(int64_t tokenIndex, 
                                                                            int64_t rmsNormCkvOffset,
                                                                            int64_t ropeKrOffset) {
     if (blockIdx_ >= curVectorBlockNum_) {
         return;
     }
 
     LocalTensor<rmsNormCkvOutputType> outputLocal = scatterOutputQueue_.AllocTensor<rmsNormCkvOutputType>();
     // RmsNorm(Ckv)
     // MatmulCkvKr ──> RmsNorm(Ckv) ──> Scatter(Ckv) 由于当前只处理1行数据，不需要stride
     float quantScale = 0;
     LocalTensor<uint8_t> rmsNormShareTmpUb = rmsNormCkvShareBuffer_.Get<uint8_t>();
     RmsNorm<mmCkvKrOutputType, rmsNormGammaType, rmsNormComputType, cacheType>(
         mmCkvKrResGm_[rmsNormCkvOffset], rmsnormGammaCkvGm_, baseParams_->reciprocalCkv, baseParams_->epsilonCkv,
         quantScale, vectorRow_, baseParams_->headSizeCkv, rmsNormShareTmpUb, outputLocal);
 
     scatterOutputQueue_.EnQue(outputLocal);
     outputLocal = scatterOutputQueue_.DeQue<rmsNormCkvOutputType>();
     // Scatter(Ckv)
     // RmsNorm(Ckv) ──> Scatter(Ckv) ──> kv_cache_out
     if constexpr (MLAPT::cacheMode == CACHE_MODE_BNSD) {  // 非PA
         int64_t batchIndex = 0;   // TODO：需要明确非PA场景中 cache_index的含义
         int64_t tokenIndexPerBatch = 0;
         int64_t cacheLength = 0;
         ScatterCache<cacheType>(outputLocal, kvCacheGm_, cacheLength,
             batchIndex, tokenIndexPerBatch, vectorRow_, baseParams_->headSizeCkv);
     } else {  // PA场景， CACHE_MODE_PA_NZ 判断是否为NZ
         int64_t paTokenIndex = cacheIndexGm_(tokenIndex);
         ScatterCache<cacheType, (MLAPT::cacheMode == CACHE_MODE_PA_NZ)>(outputLocal,
             kvCacheGm_, baseParams_->blockSize, paTokenIndex, vectorRow_, baseParams_->headSizeCkv);
     }
     scatterOutputQueue_.FreeTensor(outputLocal);
 
     outputLocal = scatterOutputQueue_.AllocTensor<rmsNormCkvOutputType>();
     // Rope(Kr)
     // MatmulCkvKr ──> Rope(Ckv) ──> Scatter(Kr) 
     LocalTensor<uint8_t> ropeShareTmpUb = ropeKrShareBuffer_.Get<uint8_t>();
     int64_t stride = baseParams_->headSizeCkv + baseParams_->headSizeKr; // 512 + 64
     RotaryPosEmb<mmCkvKrOutputType, ropeComputType, cacheType>(mmCkvKrResGm_[ropeKrOffset],
         cosLocal_, sinLocal_, stride, vectorRow_, baseParams_->dimHeadRope, ropeShareTmpUb, outputLocal);
 
     scatterOutputQueue_.EnQue(outputLocal);
     outputLocal = scatterOutputQueue_.DeQue<rmsNormCkvOutputType>();
     // scatter(Kr)
     // Rope(Kr) ──> Scatter(Kr) ──> kr_cache_out
     if constexpr (MLAPT::cacheMode == CACHE_MODE_BNSD) {  // 非PA
         int64_t batchIndex = 0;   // TODO：需要明确非PA场景中 cache_index的含义
         int64_t tokenIndexPerBatch = 0;
         int64_t cacheLength = 0;
         ScatterCache<cacheType>(outputLocal, krCacheGm_, cacheLength,
             batchIndex, tokenIndexPerBatch, vectorRow_, baseParams_->dimHeadRope);
     } else {  // PA场景， CACHE_MODE_PA_NZ 判断是否为NZ
         int64_t paTokenIndex = cacheIndexGm_(tokenIndex);
         ScatterCache<cacheType, (MLAPT::cacheMode == CACHE_MODE_PA_NZ)>(outputLocal,
             krCacheGm_, baseParams_->blockSize, paTokenIndex, vectorRow_, baseParams_->dimHeadRope);
     }
     scatterOutputQueue_.FreeTensor(outputLocal);
 }
 
 template<typename MLAPT>
 __aicore__ inline void MlaPrologVecS1CubS2<MLAPT>::RopeQr(int64_t ropeQrOffset, int64_t ropeQrResOffset) {
     if (blockIdx_ >= curVectorBlockNum_) {
         return;
     }
     // MatmulQcQr ──> Rope(Qr) ──> query_rope_out
     LocalTensor<uint8_t> ropeShareTmpUb = ropeQrShareBuffer_.Get<uint8_t>();
     LocalTensor<ropeOutputType> outputLocal = ropeQrOutQueue_.AllocTensor<ropeOutputType>();
     int64_t stride = baseParams_->dimHeadRope + baseParams_->dimHeadSizeQc;
     RotaryPosEmb<mmQcQrOutputType, ropeComputType, ropeOutputType>(mmQcQrResGm_[ropeQrOffset],
         cosLocal_, sinLocal_, stride, baseParams_->numHeadSize, baseParams_->dimHeadRope,
         ropeShareTmpUb, outputLocal);
 
     ropeQrOutQueue_.EnQue(outputLocal);
     outputLocal = ropeQrOutQueue_.DeQue<ropeOutputType>();
     // [32, 64]
     DataCopy(qrOutGm_[ropeQrResOffset], outputLocal, baseParams_->headSizeQr);
     ropeQrOutQueue_.FreeTensor(outputLocal);
 }
 
 } // namespace MlaProlog
 
 #endif // MLA_PROLOG_VEC_S1_CUB_S2_H