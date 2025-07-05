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
 * \file mla_prolog_comm.h
 * \brief
 */

#ifndef MLA_PROLOG_COMM_H
#define MLA_PROLOG_COMM_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"

using namespace AscendC;

#define USE_MM_API_MLAP

template <typename T>
__aicore__ inline T CeilDivT(T num1, T num2)
{
    return (num2 == 0) ? 0 : (num1 + num2 - 1) / num2;
}

enum CACHE_MODE {
    CACHE_MODE_BNSD = 0,
    CACHE_MODE_PA_BSND = 1,
    CACHE_MODE_PA_NZ = 2,
    CACHE_MODE_PA_BS = 3,
};

enum class EMPTY_TENSOR_MODE:std::uint8_t {
    NON_EMPTY = 0,
    EMPTY_CACHE = 1,
    EMPTY_QUERY = 2
};

constexpr uint64_t BYTE_BLOCK = 32UL;
constexpr uint8_t ALIGN_BLOCK_SIZE = 32; // 32B对齐
constexpr uint32_t BLOCK_CUBE_SIZE = 16; // L1上m轴16对齐
constexpr uint32_t REPEAT_BLOCK_BYTE = 256;
constexpr uint32_t REPEAT_STRIDE_UP_BOUND = 256;  // repeat stride 不能超过256
constexpr uint32_t FP32_BLOCK_ELEMENT_NUM = ALIGN_BLOCK_SIZE / sizeof(float);
constexpr uint32_t FP16_BLOCK_ELEMENT_NUM = ALIGN_BLOCK_SIZE / sizeof(half);
constexpr uint32_t FP32_REPEAT_ELEMENT_NUM = REPEAT_BLOCK_BYTE / sizeof(float);

#ifdef ENABLE_DUMP_DATA
#define DO_DUMP_DATA(srcTensor, id, len) AscendC::DumpTensor(srcTensor, id, len)
#else
#define DO_DUMP_DATA(srcTensor, id, len)
#endif

// mte2 <> mte1
#define A_EVENT0 EVENT_ID4
#define A_EVENT1 EVENT_ID5
#define B_EVENT0 EVENT_ID6
#define B_EVENT1 EVENT_ID7

// m <> mte1
#define L0A_EVENT0 EVENT_ID3
#define L0A_EVENT1 EVENT_ID4
#define L0B_EVENT0 EVENT_ID5
#define L0B_EVENT1 EVENT_ID6

// fix <> m
#define L0C_EVENT0 EVENT_ID3
#define L0C_EVENT1 EVENT_ID4

#define L1_A_SIZE   (128 * 1024) // 512 / 4
#define L1_B_SIZE   (128 * 1024) // 512 / 4
#define L0A_PP_SIZE   (32 * 1024)
#define L0B_PP_SIZE   (32 * 1024)
#define L0C_PP_SIZE   (64 * 1024)

#define L1_A_SIZE   (128 * 1024) // Ping buffer size
#define L1_B_SIZE   (128 * 1024)

#define FINISH_MM3_SPLIT_N_EVENT 0X4
#define FINISH_QC_DEQUANT_EVENT 0X5
#define FINISH_MM4_SPLIT_N_EVENT 0XA

template <typename T>
__aicore__ inline void RowMuls(LocalTensor<T> dstUb, LocalTensor<T> src0Ub, LocalTensor<T> src1Ub,
                               uint32_t dealRowCount, uint32_t columnCount, uint32_t actualColumnCount)
{
    // muls by row, 每行的元素乘以相同的元素
    // dstUb[i, (j * 8) : (j * 8 + 7)] = src0Ub[i, (j * 8) : (j * 8 + 7)] * src1Ub[i, 0 : 7]
    // src0Ub:[dealRowCount, columnCount] src1Ub:[dealRowCount, FP32_BLOCK_ELEMENT_NUM] dstUb:[dealRowCount,
    // columnCount]
    // dealRowCount is repeat times, must be less 256
    uint32_t repeatElementNum = FP32_REPEAT_ELEMENT_NUM;
    uint32_t blockElementNum = FP32_BLOCK_ELEMENT_NUM;

    if constexpr (std::is_same<T, half>::value) {
        // 此限制由于每个repeat至多连续读取256B数据
        repeatElementNum = FP32_REPEAT_ELEMENT_NUM * 2; // 256/4 * 2=128
        blockElementNum = FP32_BLOCK_ELEMENT_NUM * 2; // 32/4 * 2 = 16
    }

    // 每次只能连续读取256B的数据进行计算，故每次只能处理256B/sizeof(dType)=
    // 列方向分dLoop次，每次处理8列数据
    uint32_t dLoop = actualColumnCount / repeatElementNum;
    uint32_t dRemain = actualColumnCount % repeatElementNum;
    // REPEAT_STRIDE_UP_BOUND=256， 此限制由于src0RepStride数据类型为uint8之多256个datablock间距
    if (columnCount < REPEAT_STRIDE_UP_BOUND * blockElementNum) {
        BinaryRepeatParams repeatParams;
        repeatParams.src0BlkStride = 1;
        repeatParams.src1BlkStride = 0;
        repeatParams.dstBlkStride = 1;
        repeatParams.src0RepStride = columnCount / blockElementNum;
        repeatParams.src1RepStride = 1;
        repeatParams.dstRepStride = columnCount / blockElementNum;

        // 如果以列为repeat所处理的次数小于行处理次数，则以列方式处理。反之则以行进行repeat处理
        if (dLoop <= dealRowCount) {
            uint32_t offset = 0;
            for (uint32_t i = 0; i < dLoop; i++) {
                Mul(dstUb[offset], src0Ub[offset], src1Ub, repeatElementNum, dealRowCount, repeatParams);
                offset += repeatElementNum;
            }
        } else {
            BinaryRepeatParams columnRepeatParams;
            columnRepeatParams.src0BlkStride = 1;
            columnRepeatParams.src1BlkStride = 0;
            columnRepeatParams.dstBlkStride = 1;
            columnRepeatParams.src0RepStride = 8; // 列方向上两次repeat起始地址间隔dtypeMask=64个元素，即8个block
            columnRepeatParams.src1RepStride = 0;
            columnRepeatParams.dstRepStride = 8; // 列方向上两次repeat起始地址间隔dtypeMask=64个元素，即8个block
            for (uint32_t i = 0; i < dealRowCount; i++) {
                Mul(dstUb[i * columnCount], src0Ub[i * columnCount], src1Ub[i * blockElementNum], repeatElementNum,
                    dLoop, columnRepeatParams);
            }
        }

        // 最后一次完成[dealRowCount, dRemain] * [dealRowCount, blockElementNum] 只计算有效部分
        if (dRemain > 0) {
            Mul(dstUb[dLoop * repeatElementNum], src0Ub[dLoop * repeatElementNum], src1Ub, dRemain, dealRowCount,
                repeatParams);
        }
    } else {
        BinaryRepeatParams repeatParams;
        repeatParams.src0RepStride = 8; // 每个repeat为256B数据，正好8个datablock
        repeatParams.src0BlkStride = 1;
        repeatParams.src1RepStride = 0;
        repeatParams.src1BlkStride = 0;
        repeatParams.dstRepStride = 8;
        repeatParams.dstBlkStride = 1;
        // 每次计算一行，共计算dealRowCount行
        for (uint32_t i = 0; i < dealRowCount; i++) {
            // 计算一行中的dLoop个repeat, 每个repeat计算256/block_size 个data_block
            Mul(dstUb[i * columnCount], src0Ub[i * columnCount], src1Ub[i * blockElementNum],
                repeatElementNum, dLoop, repeatParams);
            //  计算一行中的尾块
            if (dRemain > 0) {
                Mul(dstUb[i * columnCount + dLoop * repeatElementNum], src0Ub[i * columnCount + dLoop * repeatElementNum],
                    src1Ub[i * blockElementNum], dRemain, 1, repeatParams);
            }
        }
    }
}


__aicore__ inline void RowMax(LocalTensor<float> &dstUb, LocalTensor<float> &srcUb, uint32_t dealRowCount,
                              uint32_t columnCount, uint32_t actualColumnCount)
{
    // max by row, 按行求最大值
    // dstUb[i] = max(srcUb[i, :])
    // src0Ub:[dealRowCount, columnCount] dstUb:[1, dealRowCount]
    uint32_t dtypeMask = FP32_REPEAT_ELEMENT_NUM;
    uint32_t blockCount = actualColumnCount / dtypeMask;
    uint32_t remain = actualColumnCount % dtypeMask;

    BinaryRepeatParams repeatParamsMax;
    repeatParamsMax.src0BlkStride = 1;
    repeatParamsMax.src1BlkStride = 1;
    repeatParamsMax.dstBlkStride = 1;
    repeatParamsMax.src0RepStride = columnCount / FP32_BLOCK_ELEMENT_NUM;
    repeatParamsMax.src1RepStride = columnCount / FP32_BLOCK_ELEMENT_NUM;
    repeatParamsMax.dstRepStride = columnCount / FP32_BLOCK_ELEMENT_NUM;
    if (blockCount > 0 && remain > 0) {
        Max(srcUb, srcUb, srcUb[blockCount * dtypeMask], remain, dealRowCount, repeatParamsMax);
        pipe_barrier(PIPE_V);
    }

    for (uint32_t loopCount = blockCount / 2; loopCount > 0; loopCount = blockCount / 2) { // 2: 每次处理2个block
        blockCount = (blockCount + 1) / 2; // 2: 每次处理2个block
        for (uint32_t j = 0; j < loopCount; j++) {
            Max(srcUb[j * dtypeMask], srcUb[j * dtypeMask], srcUb[(j + blockCount) * dtypeMask], dtypeMask,
                dealRowCount, repeatParamsMax);
        }
        pipe_barrier(PIPE_V);
    }

    WholeReduceMax(dstUb, srcUb, (actualColumnCount < dtypeMask) ? actualColumnCount : dtypeMask, dealRowCount, 1, 1,
                   columnCount / FP32_BLOCK_ELEMENT_NUM, ReduceOrder::ORDER_ONLY_VALUE);
}

/*
                                非量化                半量化              半量化+kv量化         全量化(kv非量化)        全量化(kv量化)
  mmInputType                 bfloat16_t            bfloat16_t            bfloat16_t              int8_t                int8_t
  mmQcQrInputType             bfloat16_t              int8_t                int8_t                int8_t                int8_t
  mmQnInputType               bfloat16_t            bfloat16_t            bfloat16_t            bfloat16_t            bfloat16_t
  mmCqOutputType              bfloat16_t            bfloat16_t            bfloat16_t              int32_t               int32_t
  mmCkvKrOutputType           bfloat16_t            bfloat16_t            bfloat16_t              int32_t               int32_t
  mmQcQrOutputType            bfloat16_t              int32_t               int32_t               int32_t               int32_t
  mmQnOutputType              bfloat16_t            bfloat16_t            bfloat16_t            bfloat16_t            bfloat16_t
  rmsNormGammaType            bfloat16_t            bfloat16_t            bfloat16_t            bfloat16_t            bfloat16_t
  rmsNormComputType             float                 float                 float                 float                 float
  rmsNormCqOutputType         bfloat16_t              int8_t                int8_t                int8_t                int8_t
  rmsNormCkvOutputType        bfloat16_t            bfloat16_t              int8_t              bfloat16_t              int8_t
  ropeSinCosType              bfloat16_t            bfloat16_t            bfloat16_t            bfloat16_t            bfloat16_t
  ropeComputType                float                 float                 float                 float                 float
  ropeOutputType              bfloat16_t            bfloat16_t            bfloat16_t            bfloat16_t            bfloat16_t
  kvCacheType                 bfloat16_t            bfloat16_t              int8_t              bfloat16_t              int8_t
  krCacheType                 bfloat16_t            bfloat16_t              int8_t              bfloat16_t            bfloat16_t
  dequantScaleQNopeType         float                 float                 float                 float                 float
  cacheMode               BNSD/PA_BSND/PA_NZ    BNSD/PA_BSND/PA_NZ    BNSD/PA_BSND/PA_NZ    BNSD/PA_BSND/PA_NZ    BNSD/PA_BSND/PA_NZ
  enableDequantOpt              false               true/false           true/false             true/false           true/false
  enableGroupDequantOpt         false               true/false           true/false               false                false
*/
template <typename X_T, typename W_T, typename C_T, CACHE_MODE C_M, bool ENABLE_DEQUANT_OPT,
          bool ENABLE_GROUP_COMPUTE_OPT, EMPTY_TENSOR_MODE EMPTY_MODE, typename... Args>
struct MLAPType {
    using mmInputType = bfloat16_t;           // tokenX的类型与weight的类型一致
    using mmQcQrInputType = bfloat16_t;
    using mmQnInputType = bfloat16_t;         // matmul计算Qn的输入类型
    using mmCqOutputType = bfloat16_t;        // matmul计算Cq的输出类型
    using mmCkvKrOutputType = bfloat16_t;     // matmul计算CkvKr的输出类型
    using mmQcQrOutputType = bfloat16_t;      // matmul计算QcQr的输出类型
    using mmQnOutputType = bfloat16_t;        // matmul计算Qn的输出类型
    using rmsNormGammaType = bfloat16_t;      // gamma的输入类型
    using rmsNormComputType = float;
    using rmsNormCqOutputType = bfloat16_t;
    using rmsNormCkvOutputType = bfloat16_t;
    using ropeSinCosType = bfloat16_t;        // sin cos的输入类型
    using ropeComputType = float;
    using ropeOutputType = bfloat16_t;
    using kvCacheType = bfloat16_t;           // kvcache的类型
    using krCacheType = bfloat16_t;           // krcache的类型
    using dequantScaleQNopeType = float;      // dequantScaleQNope的类型
    static constexpr CACHE_MODE cacheMode = C_M;
    static constexpr bool enableDequantOpt = ENABLE_DEQUANT_OPT;
    static constexpr bool enableGroupComputeOpt = ENABLE_GROUP_COMPUTE_OPT;
    static constexpr EMPTY_TENSOR_MODE emptyMode = EMPTY_MODE;
};

template <CACHE_MODE C_M, bool ENABLE_DEQUANT_OPT, bool ENABLE_GROUP_COMPUTE_OPT, EMPTY_TENSOR_MODE EMPTY_MODE, typename... Args>
struct MLAPType<bfloat16_t, int8_t, bfloat16_t, C_M, ENABLE_DEQUANT_OPT, ENABLE_GROUP_COMPUTE_OPT, EMPTY_MODE, Args...> {
    using mmInputType = bfloat16_t;           // tokenX的类型与weight的类型一致
    using mmQcQrInputType = int8_t;
    using mmQnInputType = bfloat16_t;         // matmul计算Qn的输入类型，量化场景与mmInputType不一致
    using mmCqOutputType = bfloat16_t;        // matmul计算Cq的输出类型
    using mmCkvKrOutputType = bfloat16_t;     // matmul计算CkvKr的输出类型
    using mmQcQrOutputType = int32_t;         // matmul计算QcQr的输出类型
    using mmQnOutputType = bfloat16_t;        // matmul计算Qn的输出类型
    using rmsNormGammaType = bfloat16_t;      // gamma的输入类型
    using rmsNormComputType = float;
    using rmsNormCqOutputType = int8_t;       // 支持量化
    using rmsNormCkvOutputType = bfloat16_t;  // 这里有量化和不量化两种
    using ropeSinCosType = bfloat16_t;        // sin cos的输入类型
    using ropeComputType = float;   
    using ropeOutputType = bfloat16_t;        // 量化和不量化两种
    using kvCacheType = bfloat16_t;           // kvcache的类型
    using krCacheType = bfloat16_t;           // krcache的类型
    using dequantScaleQNopeType = float;      // dequantScaleQNope的类型
    static constexpr CACHE_MODE cacheMode = C_M;
    static constexpr bool enableDequantOpt = ENABLE_DEQUANT_OPT;
    static constexpr bool enableGroupComputeOpt = ENABLE_GROUP_COMPUTE_OPT;
    static constexpr EMPTY_TENSOR_MODE emptyMode = EMPTY_MODE;
};

template <CACHE_MODE C_M, bool ENABLE_DEQUANT_OPT, bool ENABLE_GROUP_COMPUTE_OPT, EMPTY_TENSOR_MODE EMPTY_MODE, typename... Args>
struct MLAPType<bfloat16_t, int8_t, int8_t, C_M, ENABLE_DEQUANT_OPT, ENABLE_GROUP_COMPUTE_OPT, EMPTY_MODE, Args...> {
    using mmInputType = bfloat16_t;         // tokenX的类型与weight的类型一致
    using mmQcQrInputType = int8_t;
    using mmQnInputType = bfloat16_t;       // matmul计算Qn的输入类型，量化场景与mmInputType不一致
    using mmCqOutputType = bfloat16_t;      // matmul计算Cq的输出类型
    using mmCkvKrOutputType = bfloat16_t;   // matmul计算CkvKr的输出类型
    using mmQcQrOutputType = int32_t;       // matmul计算QcQr的输出类型
    using mmQnOutputType = bfloat16_t;      // matmul计算Qn的输出类型
    using rmsNormGammaType = bfloat16_t;    // gamma的输入类型
    using rmsNormComputType = float;
    using rmsNormCqOutputType = int8_t;     // 支持量化
    using rmsNormCkvOutputType = int8_t;    // 这里有量化和不量化两种
    using ropeSinCosType = bfloat16_t;      // sin cos的输入类型
    using ropeComputType = float;
    using ropeOutputType = bfloat16_t;      // 量化和不量化两种
    using kvCacheType = int8_t;             // kvcache的类型
    using krCacheType = int8_t;             // krcache的类型
    using dequantScaleQNopeType = float;    // dequantScaleQNope的类型
    static constexpr CACHE_MODE cacheMode = C_M;
    static constexpr bool enableDequantOpt = ENABLE_DEQUANT_OPT;
    static constexpr bool enableGroupComputeOpt = ENABLE_GROUP_COMPUTE_OPT;
    static constexpr EMPTY_TENSOR_MODE emptyMode = EMPTY_MODE;
};

template <CACHE_MODE C_M, bool ENABLE_DEQUANT_OPT, bool ENABLE_GROUP_COMPUTE_OPT, EMPTY_TENSOR_MODE EMPTY_MODE, typename... Args>
struct MLAPType<int8_t, int8_t, bfloat16_t, C_M, ENABLE_DEQUANT_OPT, ENABLE_GROUP_COMPUTE_OPT, EMPTY_MODE, Args...> {
    using mmInputType = int8_t;               // tokenX的类型与weight的类型一致
    using mmQcQrInputType = int8_t;
    using mmQnInputType = bfloat16_t;         // matmul计算Qn的输入类型，量化场景与mmInputType不一致
    using mmCqOutputType = int32_t;           // matmul计算Cq的输出类型
    using mmCkvKrOutputType = int32_t;        // matmul计算CkvKr的输出类型
    using mmQcQrOutputType = int32_t;         // matmul计算QcQr的输出类型
    using mmQnOutputType = bfloat16_t;        // matmul计算Qn的输出类型
    using rmsNormGammaType = bfloat16_t;      // gamma的输入类型
    using rmsNormComputType = float;
    using rmsNormCqOutputType = int8_t;       // 支持量化
    using rmsNormCkvOutputType = bfloat16_t;  // 这里有量化和不量化两种
    using ropeSinCosType = bfloat16_t;        // sin cos的输入类型
    using ropeComputType = float;
    using ropeOutputType = bfloat16_t;        // 量化和不量化两种
    using kvCacheType = bfloat16_t;           // kvcache的类型
    using krCacheType = bfloat16_t;           // krcache的类型
    using dequantScaleQNopeType = float;      // dequantScaleQNope的类型
    static constexpr CACHE_MODE cacheMode = C_M;
    static constexpr bool enableDequantOpt = ENABLE_DEQUANT_OPT;
    static constexpr bool enableGroupComputeOpt = ENABLE_GROUP_COMPUTE_OPT;
    static constexpr EMPTY_TENSOR_MODE emptyMode = EMPTY_MODE;
};

template <CACHE_MODE C_M, bool ENABLE_DEQUANT_OPT, bool ENABLE_GROUP_COMPUTE_OPT, EMPTY_TENSOR_MODE EMPTY_MODE, typename... Args>
struct MLAPType<int8_t, int8_t, int8_t, C_M, ENABLE_DEQUANT_OPT, ENABLE_GROUP_COMPUTE_OPT, EMPTY_MODE, Args...> {
    using mmInputType = int8_t;               // tokenX的类型与weight的类型一致
    using mmQcQrInputType = int8_t;
    using mmQnInputType = bfloat16_t;         // matmul计算Qn的输入类型，量化场景与mmInputType不一致
    using mmCqOutputType = int32_t;           // matmul计算Cq的输出类型
    using mmCkvKrOutputType = int32_t;        // matmul计算CkvKr的输出类型
    using mmQcQrOutputType = int32_t;         // matmul计算QcQr的输出类型
    using mmQnOutputType = bfloat16_t;        // matmul计算Qn的输出类型
    using rmsNormGammaType = bfloat16_t;      // gamma的输入类型
    using rmsNormComputType = float;
    using rmsNormCqOutputType = int8_t;       // 支持量化
    using rmsNormCkvOutputType = int8_t;      // 这里有量化和不量化两种
    using ropeSinCosType = bfloat16_t;        // sin cos的输入类型
    using ropeComputType = float;
    using ropeOutputType = bfloat16_t;        // 量化和不量化两种
    using kvCacheType = int8_t;               // kvcache的类型
    using krCacheType = bfloat16_t;           // krcache的类型
    using dequantScaleQNopeType = float;      // dequantScaleQNope的类型
    static constexpr CACHE_MODE cacheMode = C_M;
    static constexpr bool enableDequantOpt = ENABLE_DEQUANT_OPT;
    static constexpr bool enableGroupComputeOpt = ENABLE_GROUP_COMPUTE_OPT;
    static constexpr EMPTY_TENSOR_MODE emptyMode = EMPTY_MODE;
};
#ifdef USE_MM_API_MLAP

using MMParams = struct MMParams {
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t orgM;
  uint32_t orgN;
  uint32_t orgKa;
  uint32_t orgKb;
  uint32_t orgKc;
  uint32_t baseM;
  uint32_t baseN;
  uint32_t baseK;
  uint32_t stepK;
  uint32_t needSetOrgShape;
};

struct MMBufParams {
  uint32_t aL1BufIter = 0;
  uint32_t bL1BufIter = 0;
  TBuffAddr aL1BufAddr;
  TBuffAddr bL1BufAddr;
};

constexpr MatmulConfig CFG_MDL_EXCEED_INIT{.doNorm = false,
                                           .doBasicBlock = false,
                                           .doMultiDataLoad = true,
                                           .basicM = 0,
                                           .basicN = 0,
                                           .basicK = 0,
                                           .intrinsicsCheck = true,
                                           .isNBatch = false,
                                           .enVecND2NZ = false,
                                           .doSpecialBasicBlock = false,
                                           .doMTE2Preload = false,
                                           .singleCoreM = 0,
                                           .singleCoreN = 0,
                                           .singleCoreK = 0,
                                           .stepM = 0,
                                           .stepN = 0,
                                           .baseMN = 0,
                                           .singleCoreMN = 0,
                                           .enUnitFlag = false,
                                           .isPerTensor = false,
                                           .hasAntiQuantOffset = false,
                                           .doIBShareNorm = false,
                                           .doSpecialMDL = false,
                                           .enableInit = false,
                                           .batchMode = BatchMode::NONE,
                                           .enableEnd = false,
                                           .enableGetTensorC = false,
                                           .enableSetOrgShape = true,
                                           .enableSetBias = false,
                                           .enableSetTail = true,
                                           .enableQuantVector = false,
                                           .enableSetDefineData = true,
                                           .iterateMode = IterateMode::ITERATE_MODE_ALL};
#else

using MMParams = struct MMParams {
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t orgM;
  uint32_t orgN;
  uint32_t orgKa;
  uint32_t orgKb;
  uint32_t orgKc;
  uint32_t baseM;
  uint32_t baseN;
  uint32_t baseK;
  uint32_t stepK;
  uint32_t needSetOrgShape;
  uint32_t kL1SplitSize;
  uint32_t kSplitSize;
  uint32_t nSplitSize;
};

template<typename I, typename O>
struct MMBufParams {
  uint32_t aL1BufIter = 0;
  uint32_t bL1BufIter = 0;
  uint32_t aL0BufIter = 0;
  uint32_t bL0BufIter = 0;
  uint32_t cL0BufIter = 0;
  LocalTensor<I> aL1Tensor;
  LocalTensor<I> bL1Tensor;
  LocalTensor<I> aL0TensorPingPong;
  LocalTensor<I> bL0TensorPingPong;
  LocalTensor<O> cL0TensorPingPong;
};
#endif
#endif
