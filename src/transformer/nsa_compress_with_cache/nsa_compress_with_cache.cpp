/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"

namespace NsaCompressWithCacheBase {
constexpr uint32_t BROADCAST_DIM_NUM_1 = 1;
constexpr uint32_t BROADCAST_DIM_SIZE_2 = 2;
constexpr uint32_t MAX_BATCH_SIZE = 2048;
constexpr uint32_t FP32_NUM_PER_UB_BLOCK = 8;
constexpr uint32_t FP32_NUM_PER_UB_REPEAT = 64;
constexpr uint32_t FP16_NUM_PER_UB_BLOCK = 16;

template <typename T>
class KernelNsaCompressWithCacheBase {
public:
    __aicore__ inline KernelNsaCompressWithCacheBase()
    {
    }

protected:
    __aicore__ inline void InitBase(GM_ADDR kv_cache, GM_ADDR weight, GM_ADDR slot_mapping, GM_ADDR compress_kv_cache,
                                    GM_ADDR act_seq_len, GM_ADDR block_table,
                                    const NsaCompressWithCacheTilingData *__restrict tilingData)
    {
        this->tilingData = tilingData;
        this->blockIdx = AscendC::GetBlockIdx();
        this->repeatNum = this->tilingData->repeatNumList[this->blockIdx];
        this->coreStartHeadIdx = this->tilingData->coreStartHeadIdxList[this->blockIdx];

        this->kvCacheGm.SetGlobalBuffer((__gm__ T *)kv_cache, this->tilingData->kvCacheSize);
        this->weightGm.SetGlobalBuffer((__gm__ T *)weight, this->tilingData->weightSize);
        this->slotMappingGm.SetGlobalBuffer((__gm__ int32_t *)slot_mapping, this->tilingData->batchSize);
        this->compressKvCacheGm.SetGlobalBuffer((__gm__ T *)compress_kv_cache, this->tilingData->compressKvCacheSize);
        this->actSeqLenGm.SetGlobalBuffer((__gm__ int64_t *)act_seq_len, this->tilingData->batchSize);
        this->blockTableGm.SetGlobalBuffer((__gm__ int32_t *)block_table, this->tilingData->blockTableSize);

        this->pipe.InitBuffer(this->inQueue, 1, this->tilingData->kvCacheSizePerCore * sizeof(T));
        this->pipe.InitBuffer(this->outQueue, 1, this->tilingData->compressKvCacheSizePerCore * sizeof(T));
        this->pipe.InitBuffer(this->kvCalcBuf, this->tilingData->kvCacheSizePerCore * sizeof(float));
    }

    __aicore__ inline void InitActSeqLen()
    {
        uint32_t idx = 0;
        for (uint32_t i = 0; i < tilingData->batchSize; i++) {
            int64_t curSeqLen = actSeqLenGm.GetValue(i);
            if (curSeqLen >= tilingData->compressBlockSize &&
                (curSeqLen - tilingData->compressBlockSize) % tilingData->compressStride == 0) {
                compressBatchIdxList[idx] = i;
                idx += 1;
            }
        }
    }

    __aicore__ inline void InitWeight()
    {
        AscendC::LocalTensor<T> weightLocal = inQueue.AllocTensor<T>();
        AscendC::DataCopy(weightLocal, weightGm, tilingData->weightSize);
        inQueue.EnQue<T>(weightLocal);
        weightLocal = inQueue.DeQue<T>();

        AscendC::LocalTensor<float> castWeightCalcLocal = castWeightBuf.template Get<float>();
        AscendC::Cast(castWeightCalcLocal, weightLocal, AscendC::RoundMode::CAST_NONE, tilingData->weightSize);
        pipe_barrier(PIPE_ALL);
        inQueue.FreeTensor(weightLocal);
    }

    __aicore__ inline void processActSeqLen(uint32_t batchIdx)
    {
        int64_t seqLen = actSeqLenGm.GetValue(batchIdx);
        uint32_t seqLenStartidx = seqLen - tilingData->compressBlockSize;
        // 需要取下标为[seqLenStartidx, seqLen)这一段的值
        firstPageIdx = seqLenStartidx / tilingData->pageBlockSize;
        firstPageOffset = seqLenStartidx - firstPageIdx * tilingData->pageBlockSize;
        firstPageTokenNum = tilingData->pageBlockSize - firstPageOffset;
        firstPageOffset = firstPageOffset * tilingData->headNum * tilingData->headDim;

        lastPageIdx = (seqLen - 1) / tilingData->pageBlockSize;
        lastPageTokenNum = seqLen - lastPageIdx * tilingData->pageBlockSize;
        if (lastPageTokenNum > tilingData->compressBlockSize) {
            lastPageOffset =
                (lastPageTokenNum - tilingData->compressBlockSize) * tilingData->headNum * tilingData->headDim;
            lastPageTokenNum = tilingData->compressBlockSize;
        } else {
            lastPageOffset = 0;
        }
        pageNum = lastPageIdx - firstPageIdx + 1;
    }

    __aicore__ inline void InitOffset(uint32_t idx)
    {
        uint32_t totalHeadIdx = coreStartHeadIdx + idx * tilingData->headsNumPerCore;
        uint32_t compressBatchIdx = totalHeadIdx / tilingData->headNum;
        headIdx = totalHeadIdx - compressBatchIdx * tilingData->headNum;
        batchIdx = compressBatchIdxList[compressBatchIdx];
        processActSeqLen(batchIdx);
        int32_t slotMappingIdx = slotMappingGm.GetValue(batchIdx);
        outputOffset = slotMappingIdx * tilingData->headDim * tilingData->headNum + headIdx * tilingData->headDim;
    }

    __aicore__ inline void CopyKvCache()
    {
        AscendC::LocalTensor<T> kvCacheLocal = inQueue.AllocTensor<T>();
        uint32_t curTokenIdx = 0;
        int32_t curBlockPageIdx = 0;
        uint32_t curLocalOffset = 0;
        uint64_t curGMOffset = 0;

        AscendC::DataCopyParams repeatParams;
        repeatParams.blockLen = tilingData->headDim * tilingData->headsNumPerCore / FP16_NUM_PER_UB_BLOCK;
        repeatParams.srcStride = tilingData->headDim * tilingData->headsNumPerCore *
                                 (tilingData->coresNumPerCompress - 1) / FP16_NUM_PER_UB_BLOCK;
        repeatParams.dstStride = 0;

        pageBlockUnitOffset = tilingData->pageBlockSize * tilingData->headNum * tilingData->headDim;
        // first处理，需要pageNum大于1
        if (pageNum > 1) {
            curBlockPageIdx = blockTableGm.GetValue(batchIdx * tilingData->pageNumPerBatch + firstPageIdx);
            curGMOffset = curBlockPageIdx * pageBlockUnitOffset + firstPageOffset + headIdx * tilingData->headDim;
            repeatParams.blockCount = firstPageTokenNum;
            AscendC::DataCopy(kvCacheLocal, kvCacheGm[curGMOffset], repeatParams);
            curTokenIdx += firstPageTokenNum;
        }
        // 中间page处理，将整个page搬运进来
        for (uint32_t curPageIdx = firstPageIdx + 1; curPageIdx < lastPageIdx; curPageIdx++) {
            curBlockPageIdx = blockTableGm.GetValue(batchIdx * tilingData->pageNumPerBatch + curPageIdx);
            curGMOffset = curBlockPageIdx * pageBlockUnitOffset + headIdx * tilingData->headDim;
            curLocalOffset = curTokenIdx * tilingData->headsNumPerCore * tilingData->headDim;
            repeatParams.blockCount = pageBlockSize;
            AscendC::DataCopy(kvCacheLocal[curLocalOffset], kvCacheGm[curGMOffset], repeatParams);
            curTokenIdx += firstPageTokenNum;
        }
        // last处理
        curBlockPageIdx = blockTableGm.GetValue(batchIdx * tilingData->pageNumPerBatch + lastPageIdx);
        curGMOffset = curBlockPageIdx * pageBlockUnitOffset + lastPageOffset + headIdx * tilingData->headDim;
        curLocalOffset = curTokenIdx * tilingData->headsNumPerCore * tilingData->headDim;
        repeatParams.blockCount = lastPageTokenNum;
        AscendC::DataCopy(kvCacheLocal[curLocalOffset], kvCacheGm[curGMOffset], repeatParams);
        inQueue.EnQue(kvCacheLocal);
    }

    __aicore__ inline void ReduceBlock(AscendC::LocalTensor<float> tensor, uint32_t reduceSize,
                                       uint32_t alignReduceSize)
    {
        // align step: align reduce size to power of two, such as 15->8, 16->8
        uint32_t addVectorNum = reduceSize - alignReduceSize;
        AscendC::Add(tensor, tensor, tensor[alignReduceSize * tilingData->compressKvCacheSizePerCore],
                     addVectorNum * tilingData->compressKvCacheSizePerCore);
        pipe_barrier(PIPE_V);
        // reduce step: reduce compressBlockSize to 1
        while (alignReduceSize > 1) {
            alignReduceSize = alignReduceSize >> 1;
            AscendC::Add(tensor, tensor, tensor[alignReduceSize * tilingData->compressKvCacheSizePerCore],
                         alignReduceSize * tilingData->compressKvCacheSizePerCore);
            pipe_barrier(PIPE_V);
        }
    }

    __aicore__ inline void Compute()
    {
        AscendC::LocalTensor<T> kvCacheLocal = inQueue.DeQue<T>();
        // cast fp16 to fp32
        AscendC::LocalTensor<float> castKvCacheLocal = kvCalcBuf.template Get<float>();
        AscendC::Cast(castKvCacheLocal, kvCacheLocal, AscendC::RoundMode::CAST_NONE, tilingData->kvCacheSizePerCore);
        pipe_barrier(PIPE_V);
        inQueue.FreeTensor(kvCacheLocal);

        AscendC::LocalTensor<float> broadcastWeightLocal = broadcastWeightBuf.template Get<float>();

        // elem-wise mul & reduce
        AscendC::Mul(castKvCacheLocal, castKvCacheLocal, broadcastWeightLocal, tilingData->kvCacheSizePerCore);
        pipe_barrier(PIPE_V);
        ReduceBlock(castKvCacheLocal, tilingData->compressBlockSize, tilingData->alignReduceSize);

        // cast fp32 to fp16
        AscendC::LocalTensor<T> compressKvCacheLocal = outQueue.AllocTensor<T>();
        AscendC::Cast(compressKvCacheLocal, castKvCacheLocal, AscendC::RoundMode::CAST_RINT,
                      tilingData->compressKvCacheSizePerCore);
        pipe_barrier(PIPE_V);
        outQueue.EnQue<T>(compressKvCacheLocal);
    }
    __aicore__ inline void CopyOut()
    {
        AscendC::LocalTensor<T> compressKvCacheLocal = outQueue.DeQue<T>();
        AscendC::DataCopy(compressKvCacheGm[outputOffset], compressKvCacheLocal,
                          tilingData->compressKvCacheSizePerCore);
        outQueue.FreeTensor(compressKvCacheLocal);
    }

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueue;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQueue;
    AscendC::GlobalTensor<T> kvCacheGm;
    AscendC::GlobalTensor<T> weightGm;
    AscendC::GlobalTensor<T> compressKvCacheGm;
    AscendC::GlobalTensor<int32_t> blockTableGm;
    AscendC::GlobalTensor<int64_t> actSeqLenGm;
    AscendC::GlobalTensor<int32_t> slotMappingGm;

    AscendC::TBuf<AscendC::TPosition::VECCALC> kvCalcBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> castWeightBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> broadcastWeightBuf;

    uint32_t broadcastWeightOffset;
    uint32_t broadcastWeightLen;
    uint32_t castWeightOffset;
    uint32_t castWeightLen;
    uint32_t firstBroadcastWeightLen;
    uint32_t firstBroadcastWeightOffset;
    uint32_t tileWeightLen;
    uint32_t tileWeighttOffset;

    uint32_t blockIdx;
    uint32_t batchIdx;
    uint32_t headIdx;
    uint32_t coreStartHeadIdx;
    uint32_t coreBatchStartIdx;
    uint32_t repeatNum;
    uint32_t pageNum;
    uint32_t firstPageIdx;
    uint32_t firstPageTokenNum;
    uint32_t firstPageOffset;
    uint32_t lastPageIdx;
    uint32_t lastPageTokenNum;
    uint32_t lastPageOffset;
    uint32_t pageBlockUnitOffset;
    uint32_t pageBlockSize;
    uint32_t compressBatchSize;
    uint32_t outputOffset;
    uint32_t compressBatchIdxList[MAX_BATCH_SIZE];
    const NsaCompressWithCacheTilingData *__restrict tilingData;
}; // namespace NsaCompressWithCacheBasetemplate<typenameT>class KernelNsaCompressWithCacheBase

template <typename T>
class KernelNsaCompressWithCacheDoubleBroadcast : public KernelNsaCompressWithCacheBase<T> {
public:
    __aicore__ inline KernelNsaCompressWithCacheDoubleBroadcast()
    {
    }
    __aicore__ inline void Init(GM_ADDR kv_cache, GM_ADDR weight, GM_ADDR slot_mapping, GM_ADDR compress_kv_cache,
                                GM_ADDR act_seq_len, GM_ADDR block_table,
                                const NsaCompressWithCacheTilingData *__restrict tilingData)
    {
        this->InitBase(kv_cache, weight, slot_mapping, compress_kv_cache, act_seq_len, block_table, tilingData);

        this->castWeightLen = this->tilingData->weightSize;
        this->broadcastWeightLen = this->tilingData->weightSizePerCore;

        this->firstBroadCastSize = FP32_NUM_PER_UB_BLOCK / this->tilingData->headsNumPerCore;
        this->weightShape[0] = this->tilingData->weightSize;
        this->weightShape[1] = 1;
        this->firstBroadCastWeightShape[0] = this->tilingData->weightSize;
        this->firstBroadCastWeightShape[1] = this->firstBroadCastSize;

        this->tiledweightShape[0] =
            this->tilingData->compressBlockSize * this->tilingData->headsNumPerCore * this->firstBroadCastSize;
        this->tiledweightShape[1] = 1;
        this->finalBroadCastWeightShape[0] = tiledweightShape[0];
        this->finalBroadCastWeightShape[1] = this->tilingData->headDim / this->firstBroadCastSize;

        this->firstBroadcastWeightLen = this->tilingData->weightSize * this->firstBroadCastSize;
        this->tileWeightLen =
            this->tilingData->compressBlockSize * this->tilingData->headsNumPerCore * this->firstBroadCastSize;

        this->pipe.InitBuffer(this->castWeightBuf, (this->castWeightLen) * sizeof(float));
        this->pipe.InitBuffer(this->firstBroadCastWeightBuf, (this->firstBroadcastWeightLen) * sizeof(float));
        this->pipe.InitBuffer(this->tileWeightBuf, (this->tileWeightLen) * sizeof(float));
        this->pipe.InitBuffer(this->broadcastWeightBuf, (this->broadcastWeightLen) * sizeof(float));

        this->InitActSeqLen();
    }
    __aicore__ inline void Process()
    {
        this->InitWeight();
        for (uint32_t idx = 0; idx < this->repeatNum; idx++) {
            this->InitOffset(idx);
            this->CopyKvCache();
            InitWeightDoubleBroadCast();
            this->Compute();
            this->CopyOut();
        }
    }

protected:
    __aicore__ inline void InitWeightDoubleBroadCast()
    {
        // 取全量weight
        AscendC::LocalTensor<float> castWeightCalcLocal = this->castWeightBuf.template Get<float>();
        // 第一次广播
        AscendC::LocalTensor<float> firstBroadcastWeightLocal = this->firstBroadCastWeightBuf.template Get<float>();
        AscendC::LocalTensor<uint8_t> tempLocal = this->broadcastWeightBuf.template Get<uint8_t>();
        AscendC::BroadCast<float, BROADCAST_DIM_SIZE_2, BROADCAST_DIM_NUM_1>(
            firstBroadcastWeightLocal, castWeightCalcLocal, this->firstBroadCastWeightShape, this->weightShape,
            tempLocal);
        pipe_barrier(PIPE_V);
        // 跳读数据，切分headNum
        AscendC::LocalTensor<float> tileWeightCalcLocal = tileWeightBuf.template Get<float>();
        AscendC::Copy(tileWeightCalcLocal, firstBroadcastWeightLocal[this->headIdx * this->firstBroadCastSize],
                      FP32_NUM_PER_UB_REPEAT, this->tilingData->compressBlockSize / FP32_NUM_PER_UB_BLOCK,
                      {1, static_cast<uint16_t>(this->tilingData->coresNumPerCompress),
                       static_cast<uint16_t>(FP32_NUM_PER_UB_BLOCK),
                       static_cast<uint16_t>(FP32_NUM_PER_UB_BLOCK * this->tilingData->coresNumPerCompress)});
        pipe_barrier(PIPE_V);
        // 二次广播
        AscendC::LocalTensor<float> broadcastWeightLocal = this->broadcastWeightBuf.template Get<float>();
        AscendC::BroadCast<float, BROADCAST_DIM_SIZE_2, BROADCAST_DIM_NUM_1>(
            broadcastWeightLocal, tileWeightCalcLocal, this->finalBroadCastWeightShape, this->tiledweightShape);
        pipe_barrier(PIPE_V);
    }

    uint32_t firstBroadCastSize;
    uint32_t weightShape[BROADCAST_DIM_SIZE_2];
    uint32_t firstBroadCastWeightShape[BROADCAST_DIM_SIZE_2];
    uint32_t tiledweightShape[BROADCAST_DIM_SIZE_2];
    uint32_t finalBroadCastWeightShape[BROADCAST_DIM_SIZE_2];
    AscendC::TBuf<AscendC::TPosition::VECCALC> firstBroadCastWeightBuf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tileWeightBuf;
};

template <typename T>
class KernelNsaCompressWithCacheTileBroadcast : public KernelNsaCompressWithCacheBase<T> {
public:
    __aicore__ inline KernelNsaCompressWithCacheTileBroadcast()
    {
    }
    __aicore__ inline void Init(GM_ADDR kv_cache, GM_ADDR weight, GM_ADDR slot_mapping, GM_ADDR compress_kv_cache,
                                GM_ADDR act_seq_len, GM_ADDR block_table,
                                const NsaCompressWithCacheTilingData *__restrict tilingData)
    {
        this->InitBase(kv_cache, weight, slot_mapping, compress_kv_cache, act_seq_len, block_table, tilingData);

        this->tiledweightShape[0] = this->tilingData->compressBlockSize * this->tilingData->headsNumPerCore;
        this->tiledweightShape[1] = 1;
        this->finalBroadCastWeightShape[0] = this->tiledweightShape[0];
        this->finalBroadCastWeightShape[1] = this->tilingData->headDim;

        this->tileWeightLen = this->tiledweightShape[0];
        this->pipe.InitBuffer(this->castWeightBuf, this->tilingData->weightSize * sizeof(float));
        this->pipe.InitBuffer(this->tileWeightBuf, this->tileWeightLen * sizeof(float));
        this->pipe.InitBuffer(this->broadcastWeightBuf, this->tilingData->weightSizePerCore * sizeof(float));

        this->InitActSeqLen();
    }
    __aicore__ inline void Process()
    {
        this->InitWeight();
        for (uint32_t idx = 0; idx < this->repeatNum; idx++) {
            this->InitOffset(idx);
            this->CopyKvCache();
            InitWeightTileBroadCast();
            this->Compute();
            this->CopyOut();
        }
    }

protected:
    __aicore__ inline void InitWeightTileBroadCast()
    {
        // 取全量weight
        AscendC::LocalTensor<float> castWeightCalcLocal = this->castWeightBuf.template Get<float>();
        // 跳读数据，切分headNum
        AscendC::LocalTensor<float> tileWeightCalcLocal = this->tileWeightBuf.template Get<float>();
        AscendC::Copy(tileWeightCalcLocal, castWeightCalcLocal[this->headIdx], FP32_NUM_PER_UB_REPEAT,
                      this->tilingData->compressBlockSize / FP32_NUM_PER_UB_BLOCK,
                      {1, static_cast<uint16_t>(this->tilingData->coresNumPerCompress),
                       static_cast<uint16_t>(FP32_NUM_PER_UB_BLOCK),
                       static_cast<uint16_t>(FP32_NUM_PER_UB_BLOCK * this->tilingData->coresNumPerCompress)});
        pipe_barrier(PIPE_V);
        // 二次广播
        AscendC::LocalTensor<float> broadcastWeightLocal = this->broadcastWeightBuf.template Get<float>();
        AscendC::BroadCast<float, BROADCAST_DIM_SIZE_2, BROADCAST_DIM_NUM_1>(
            broadcastWeightLocal, tileWeightCalcLocal, this->finalBroadCastWeightShape, this->tiledweightShape);
        pipe_barrier(PIPE_V);
    }

    uint32_t tiledweightShape[BROADCAST_DIM_SIZE_2];
    uint32_t finalBroadCastWeightShape[BROADCAST_DIM_SIZE_2];
    AscendC::TBuf<AscendC::TPosition::VECCALC> tileWeightBuf;
};

template <typename T>
class KernelNsaCompressWithCacheFullBroadcast : public KernelNsaCompressWithCacheBase<T> {
public:
    __aicore__ inline KernelNsaCompressWithCacheFullBroadcast()
    {
    }
    __aicore__ inline void Init(GM_ADDR kv_cache, GM_ADDR weight, GM_ADDR slot_mapping, GM_ADDR compress_kv_cache,
                                GM_ADDR act_seq_len, GM_ADDR block_table,
                                const NsaCompressWithCacheTilingData *__restrict tilingData)
    {
        this->InitBase(kv_cache, weight, slot_mapping, compress_kv_cache, act_seq_len, block_table, tilingData);

        this->weightShape[0] = this->tilingData->compressBlockSize * this->tilingData->headsNumPerCore;
        this->weightShape[1] = 1;
        this->BroadCastWeightShape[0] = this->weightShape[0];
        this->BroadCastWeightShape[1] = this->tilingData->headDim;

        this->tileWeightLen = this->weightShape[0];

        this->pipe.InitBuffer(this->castWeightBuf, this->tileWeightLen * sizeof(float));
        this->pipe.InitBuffer(this->broadcastWeightBuf, this->tilingData->weightSizePerCore * sizeof(float));

        this->InitActSeqLen();
    }
    __aicore__ inline void Process()
    {
        this->InitWeight();
        for (uint32_t idx = 0; idx < this->repeatNum; idx++) {
            this->InitOffset(idx);
            this->CopyKvCache();
            InitWeightFullBroadCast();
            this->Compute();
            this->CopyOut();
        }
    }

protected:
    __aicore__ inline void InitWeightFullBroadCast()
    {
        AscendC::LocalTensor<float> castWeightCalcLocal = this->castWeightBuf.template Get<float>();
        AscendC::LocalTensor<float> broadcastWeightLocal = this->broadcastWeightBuf.template Get<float>();
        AscendC::BroadCast<float, BROADCAST_DIM_SIZE_2, BROADCAST_DIM_NUM_1>(
            broadcastWeightLocal, castWeightCalcLocal, this->BroadCastWeightShape, this->weightShape);
        pipe_barrier(PIPE_V);
    }

    uint32_t weightShape[BROADCAST_DIM_SIZE_2];
    uint32_t BroadCastWeightShape[BROADCAST_DIM_SIZE_2];
};
} // namespace NsaCompressWithCacheBase

extern "C" __global__ __aicore__ void nsa_compress_with_cache(GM_ADDR input, GM_ADDR weight, GM_ADDR slotMapping,
                                                              GM_ADDR output_cache, GM_ADDR act_seq_len,
                                                              GM_ADDR block_table, GM_ADDR output_cache_ref,
                                                              GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    if (tiling_data.isEmpty) {
        return;
    }
    if (TILING_KEY_IS(0)) {
        NsaCompressWithCacheBase::KernelNsaCompressWithCacheDoubleBroadcast<bfloat16_t> op;
        op.Init(input, weight, slotMapping, output_cache_ref, act_seq_len, block_table, &tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        NsaCompressWithCacheBase::KernelNsaCompressWithCacheDoubleBroadcast<half> op;
        op.Init(input, weight, slotMapping, output_cache_ref, act_seq_len, block_table, &tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(2)) {
        NsaCompressWithCacheBase::KernelNsaCompressWithCacheTileBroadcast<bfloat16_t> op;
        op.Init(input, weight, slotMapping, output_cache_ref, act_seq_len, block_table, &tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(3)) {
        NsaCompressWithCacheBase::KernelNsaCompressWithCacheTileBroadcast<half> op;
        op.Init(input, weight, slotMapping, output_cache_ref, act_seq_len, block_table, &tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(4)) {
        NsaCompressWithCacheBase::KernelNsaCompressWithCacheFullBroadcast<bfloat16_t> op;
        op.Init(input, weight, slotMapping, output_cache_ref, act_seq_len, block_table, &tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(5)) {
        NsaCompressWithCacheBase::KernelNsaCompressWithCacheFullBroadcast<half> op;
        op.Init(input, weight, slotMapping, output_cache_ref, act_seq_len, block_table, &tiling_data);
        op.Process();
    }
}