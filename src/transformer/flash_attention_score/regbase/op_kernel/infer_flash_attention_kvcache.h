/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file infer_flash_attention_kvcache.h
 * \brief
 */
#ifndef FA_PROMPT_FLASH_ATTENTION_KVCACHE_H
#define FA_PROMPT_FLASH_ATTENTION_KVCACHE_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "infer_flash_attention_comm.h"
#include "infer_flash_attention_sparse.h"

using namespace matmul;

TEMPLATE_INTF
__aicore__ inline void InitQueryLeftPaddingSize(RunParam<isInfer>& runParam, const ConstInfo<isInfer>& constInfo, int64_t actualSeqLengthPerBatch)
{
    if (!constInfo.isQHasLeftPadding) {
        runParam.queryLeftPaddingSize = 0;
    } else {
        int64_t qLeftPaddingSize = constInfo.s1Size - actualSeqLengthPerBatch - constInfo.queryRightPaddingSize;
        runParam.queryLeftPaddingSize = qLeftPaddingSize > 0 ? qLeftPaddingSize : 0;
    }
}

TEMPLATE_INTF
__aicore__ inline void InitKVLeftPaddingSize(RunParam<isInfer>& runParam, const ConstInfo<isInfer>& constInfo, int64_t actualSeqLengthKVPerBatch)
{
    if (!constInfo.isKVHasLeftPadding) {
        runParam.kvLeftPaddingSize = 0;
    } else {
        int64_t kvLeftPaddingSize = constInfo.s2Size - actualSeqLengthKVPerBatch - constInfo.kvRightPaddingSize;
        runParam.kvLeftPaddingSize = kvLeftPaddingSize > 0 ? kvLeftPaddingSize : 0;
    }
}

TEMPLATE_INTF
__aicore__ inline void GetSingleCoreParam(RunParam<isInfer>& runParam, const ConstInfo<isInfer> &constInfo, int32_t sIdx,
    GlobalTensor<INPUT_T>& keyGm, GlobalTensor<int64_t>& actualSeqLengthsGm,
    GlobalTensor<int64_t>& actualSeqLengthsKVGm)
{
    // TensorList场景获取不同batch的KvSeq长度
    if (constInfo.isKvContinuous == 0) {
        ListTensorDesc keyListTensorDesc((__gm__ void*)keyGm.GetPhyAddr());
        AscendC::TensorDesc<__gm__ uint8_t> kvTensorDesc;
        uint64_t dimInfo[4];
        kvTensorDesc.SetShapeAddr(&dimInfo[0]);
        keyListTensorDesc.GetDesc(kvTensorDesc, sIdx);
        if constexpr (layout == LayOutTypeEnum::LAYOUT_BNSD) {
            runParam.s2InCurrentBatch = kvTensorDesc.GetShape(2);
        } else {
            runParam.s2InCurrentBatch = kvTensorDesc.GetShape(1);
        }
    }

    int64_t actualSeqLengthPerBatch = 0;
    int64_t actualSeqLengthKVPerBatch = 0;
    int64_t actualSeqMin = 1;
    int64_t actualSeqKVMin = 1;
    if (constInfo.isActualLenDimsNull) {
        actualSeqLengthPerBatch = constInfo.s1Size;
        if constexpr (IFA_MLA) {
            runParam.actualSeqLengthOfMlaPerBatch = actualSeqLengthPerBatch / constInfo.gSize;
        }
    } else {
        if constexpr (IFA_MLA && layout == LayOutTypeEnum::LAYOUT_BSH) {
            runParam.actualSeqLengthOfMlaPerBatch = ((constInfo.actualSeqLenSize == actualSeqMin) ?
                actualSeqLengthsGm.GetValue(0) : actualSeqLengthsGm.GetValue(sIdx));
            actualSeqLengthPerBatch = runParam.actualSeqLengthOfMlaPerBatch * constInfo.gSize;
        } else if constexpr (IFA_MLA && layout == LayOutTypeEnum::LAYOUT_TND) {
            runParam.actualSeqLengthOfMlaPerBatch = ((sIdx == 0) ? actualSeqLengthsGm.GetValue(0) :
                actualSeqLengthsGm.GetValue(sIdx) - actualSeqLengthsGm.GetValue(sIdx - 1));
            actualSeqLengthPerBatch = runParam.actualSeqLengthOfMlaPerBatch * constInfo.gSize;
        } else if constexpr (IFA_MLA && layout == LayOutTypeEnum::LAYOUT_BNSD) {
            actualSeqLengthPerBatch = constInfo.s1Size;
            runParam.actualSeqLengthOfMlaPerBatch = (constInfo.actualSeqLenSize == actualSeqMin) ?
                actualSeqLengthsGm.GetValue(0) : actualSeqLengthsGm.GetValue(sIdx);
        } else if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
            actualSeqLengthPerBatch = (sIdx == 0) ? actualSeqLengthsGm.GetValue(0) :
                actualSeqLengthsGm.GetValue(sIdx) - actualSeqLengthsGm.GetValue(sIdx - 1);
        } else {
            actualSeqLengthPerBatch = (constInfo.actualSeqLenSize == actualSeqMin) ? actualSeqLengthsGm.GetValue(0) :
                actualSeqLengthsGm.GetValue(sIdx);
        }
    }
    if (constInfo.isActualLenDimsKVNull) {
        actualSeqLengthKVPerBatch = (constInfo.isKvContinuous == 1) ? constInfo.s2Size :
            runParam.s2InCurrentBatch;
    } else {
        if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
            actualSeqLengthKVPerBatch = actualSeqLengthsKVGm.GetValue(sIdx);
            if ((sIdx > 0) && !isPa) {
                actualSeqLengthKVPerBatch -= actualSeqLengthsKVGm.GetValue(sIdx - 1);
            }
        } else {
            actualSeqLengthKVPerBatch = (constInfo.actualSeqLenKVSize == actualSeqKVMin) ? 
                actualSeqLengthsKVGm.GetValue(0) : actualSeqLengthsKVGm.GetValue(sIdx);
        }
    }

    InitQueryLeftPaddingSize<TEMPLATE_INTF_ARGS>(runParam, constInfo, actualSeqLengthPerBatch);
    InitKVLeftPaddingSize<TEMPLATE_INTF_ARGS>(runParam, constInfo, actualSeqLengthKVPerBatch);

    runParam.actualSeqLengthPerBatch = actualSeqLengthPerBatch;
    runParam.actualSeqLengthKVPerBatch = actualSeqLengthKVPerBatch;
    GetSparseParam<TEMPLATE_INTF_ARGS>(runParam, constInfo);

    if (constInfo.isKvContinuous == 1) {
        runParam.actualSeqLengthPerBatch = 
            (runParam.actualSeqLengthPerBatch > runParam.actualSeqLengthKVPerBatch + runParam.preTokensPerBatch) ?
            runParam.actualSeqLengthKVPerBatch + runParam.preTokensPerBatch : runParam.actualSeqLengthPerBatch;
    } else {
        runParam.actualSeqLengthPerBatch = ((int64_t)runParam.actualSeqLengthPerBatch >
            runParam.s2InCurrentBatch + (int64_t)runParam.preTokensPerBatch) ?
            runParam.s2InCurrentBatch + runParam.preTokensPerBatch : runParam.actualSeqLengthPerBatch;
    }

    // 计算S1的尾块大小，非对齐
    runParam.actualSeqLengthPerBatch = (runParam.nextTokensPerBatch >= 0) ? runParam.actualSeqLengthPerBatch :
        (runParam.actualSeqLengthPerBatch + runParam.nextTokensPerBatch);

    runParam.singleProcessCubeSOuterSizeTail =
        (runParam.actualSeqLengthPerBatch % (uint32_t)s1TemplateType != 0) ?
        runParam.actualSeqLengthPerBatch % (uint32_t)s1TemplateType :
        (uint32_t)s1TemplateType;

    // 计算S2的尾块大小，非对齐
    runParam.unalignSInner = (runParam.actualSeqLengthKVPerBatch % constInfo.s2BaseSize != 0) ?
        runParam.actualSeqLengthKVPerBatch % constInfo.s2BaseSize :
        constInfo.s2BaseSize;
    // s2方向尾块长度，按64对齐
    runParam.singleProcessSInnerSizeTail = (runParam.unalignSInner + 64 - 1) / 64 * 64;

    // 计算S2的切块个数，用于判断是否为尾块
    runParam.maxInnerLoopTimes = (runParam.actualSeqLengthKVPerBatch + constInfo.s2BaseSize - 1) /
        constInfo.s2BaseSize;

    // s2方向尾块长度，按mask数据类型对齐(maskTypeByteNum)
    runParam.maskInnerTailAlign = (runParam.unalignSInner + 32 - 1) / 32 * 32; // 32：mask数据类型对齐32Byte
    // s2方向尾块时，mask的pad大小
    runParam.padSize = runParam.maskInnerTailAlign - runParam.unalignSInner;

    if (constInfo.pseShiftTypeByteNum != 0) {
        // s2方向尾块长度，按pse数据类型对齐(pseShiftTypeByteNum)
        runParam.pseShiftInnerTailAlign = (runParam.unalignSInner + 16 - 1) / 16 * 16; // 16: pse数据类型对齐16Byte
        // s2方向尾块时，mask的pad大小                                        
        runParam.pseShiftPadSize = runParam.pseShiftInnerTailAlign - runParam.unalignSInner;
    }

    if constexpr (layout == LayOutTypeEnum::LAYOUT_BSH) {
        runParam.qBOffset = sIdx * constInfo.s1Size * constInfo.n2GD + runParam.queryLeftPaddingSize * constInfo.n2GD;
    } else if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        runParam.qBOffset = (sIdx == 0) ? 0 : actualSeqLengthsGm.GetValue(sIdx - 1) * constInfo.n2GD;
        if constexpr (IFA_MLA) {
            runParam.qBOffset *= constInfo.gSize;
        }
    } else {
        runParam.qBOffset = sIdx * constInfo.s1Size * constInfo.n2GD + runParam.queryLeftPaddingSize * constInfo.dSize;
    }
    if constexpr (IFA_MLA) {
        if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
            runParam.qRopeBOffset = (sIdx == 0) ? 0 : actualSeqLengthsGm.GetValue(sIdx - 1) * constInfo.n1RopeD;
            runParam.qRopeBOffset *= constInfo.gSize;
        } else {
            runParam.qRopeBOffset = sIdx * constInfo.s1Size * constInfo.n1RopeD;
        }
    }

    // PageAttention时mm需要使用
    runParam.taskBatch = sIdx;
}

TEMPLATE_INTF
__aicore__ inline void GetKeyCoreOffsetParam(RunParam<isInfer>& runParam, const ConstInfo<isInfer> &constInfo, int32_t sIdx, GlobalTensor<int64_t>& actualSeqLengthsKVGm)
{
    uint64_t keyInnerOffsetSize = 0;
    if constexpr (layout == LayOutTypeEnum::LAYOUT_BSH) {
        if (constInfo.isKvContinuous == 1) {
            // 这是从KV的GM 到 每一个batch的开始地址 所需要的偏移量，即每一个batch需要偏移前面一整个batch的长度
            keyInnerOffsetSize = sIdx * constInfo.s2Size * constInfo.n2D / constInfo.headNumRatio +
                runParam.kvLeftPaddingSize * constInfo.n2D / constInfo.headNumRatio;
        } else {
            //KV tensorlist场景下，我们能直接将KV的GM设置成当前batch的开始地址，所以偏移量总是0
            keyInnerOffsetSize = 0;
        }
        runParam.keyCoreOffset = keyInnerOffsetSize + runParam.n2oIdx /
            constInfo.headNumRatio * constInfo.dSize;
    } else if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        if (!isPa) {
            keyInnerOffsetSize = (sIdx == 0) ? 0 : actualSeqLengthsKVGm.GetValue(sIdx - 1) * constInfo.n2D / constInfo.headNumRatio;
        } else {
            keyInnerOffsetSize = sIdx * constInfo.s2Size * constInfo.n2D / constInfo.headNumRatio;
        }
        runParam.keyCoreOffset = keyInnerOffsetSize + runParam.n2oIdx /
            constInfo.headNumRatio * constInfo.dSize;
    } else {
        uint64_t headStrideK = 0;
        if (constInfo.isKvContinuous == 1) {
            headStrideK = constInfo.dSize * constInfo.s2Size;
            keyInnerOffsetSize = sIdx * constInfo.n2Size / constInfo.headNumRatio * headStrideK +
                runParam.kvLeftPaddingSize * constInfo.dSize;
        } else {
            headStrideK = constInfo.dSize * runParam.s2InCurrentBatch;
            keyInnerOffsetSize = 0;
        }
        runParam.keyCoreOffset = keyInnerOffsetSize + runParam.n2oIdx /
            constInfo.headNumRatio * headStrideK;
    }
}

TEMPLATE_INTF
__aicore__ inline void GetValueCoreOffsetParam(RunParam<isInfer>& runParam, const ConstInfo<isInfer> &constInfo, int32_t sIdx, GlobalTensor<int64_t>& actualSeqLengthsKVGm)
{
    uint64_t valueInnerOffsetSize = 0;
    if constexpr (layout == LayOutTypeEnum::LAYOUT_BSH) {
        if (constInfo.isKvContinuous == 1) {
            // 这是从KV的GM 到 每一个batch的开始地址 所需要的偏移量，即每一个batch需要偏移前面一整个batch的长度
            valueInnerOffsetSize = sIdx * constInfo.s2Size * constInfo.n2Dv / constInfo.headNumRatio +
                runParam.kvLeftPaddingSize * constInfo.n2Dv / constInfo.headNumRatio;
        } else {
            //KV tensorlist场景下，我们能直接将KV的GM设置成当前batch的开始地址，所以偏移量总是0
            valueInnerOffsetSize = 0;
        }
        runParam.valueCoreOffset = valueInnerOffsetSize + runParam.n2oIdx /
            constInfo.headNumRatio * constInfo.dSizeV;
    } else if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        if constexpr (isPa) {
            valueInnerOffsetSize = (sIdx == 0) ? 0 : actualSeqLengthsKVGm.GetValue(sIdx - 1) * constInfo.n2Dv / constInfo.headNumRatio;
        } else {
            valueInnerOffsetSize = sIdx * constInfo.s2Size * constInfo.n2Dv / constInfo.headNumRatio;
        }
        runParam.valueCoreOffset = valueInnerOffsetSize + runParam.n2oIdx /
            constInfo.headNumRatio * constInfo.dSizeV;
    } else {
        uint64_t headStrideV = 0;
        if (constInfo.isKvContinuous == 1) {
            headStrideV = constInfo.dSizeV * constInfo.s2Size;
            valueInnerOffsetSize = sIdx * constInfo.n2Size / constInfo.headNumRatio * headStrideV +
                runParam.kvLeftPaddingSize * constInfo.dSizeV;
        } else {
            headStrideV = constInfo.dSizeV * runParam.s2InCurrentBatch;
            valueInnerOffsetSize = 0;
        }
        runParam.valueCoreOffset = valueInnerOffsetSize + runParam.n2oIdx /
            constInfo.headNumRatio * headStrideV;
    }
    if (constInfo.dSize != constInfo.dSizeV) {
        GetKeyCoreOffsetParam<TEMPLATE_INTF_ARGS>(runParam, constInfo, sIdx, actualSeqLengthsKVGm);
    } else {
        runParam.keyCoreOffset = runParam.valueCoreOffset;
    }
}

TEMPLATE_INTF
__aicore__ inline void GetKeyRopeCoreOffsetParam(RunParam<isInfer>& runParam, const ConstInfo<isInfer> &constInfo, int32_t sIdx, GlobalTensor<int64_t>& actualSeqLengthsKVGm)
{
    uint64_t kRopeInnerOffsetSize = 0;
    if constexpr (layout == LayOutTypeEnum::LAYOUT_BSH) {
        kRopeInnerOffsetSize = sIdx * constInfo.s2Size * constInfo.n2RopeD / constInfo.headNumRatio;
        runParam.kRopeNBGOffset = kRopeInnerOffsetSize + runParam.n2oIdx /
            constInfo.headNumRatio * constInfo.ropeDSize;
    } else if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        if constexpr (isPa) {
            kRopeInnerOffsetSize = (sIdx == 0)? 0 : actualSeqLengthsKVGm.GetValue(sIdx - 1) * constInfo.n2RopeD / constInfo.headNumRatio;
        } else {
            kRopeInnerOffsetSize = sIdx * constInfo.s2Size * constInfo.n2RopeD / constInfo.headNumRatio;
        }
        runParam.kRopeNBGOffset = kRopeInnerOffsetSize + runParam.n2oIdx /
            constInfo.headNumRatio * constInfo.ropeDSize;
    } else {
        uint64_t headStrideKV = 0;
        headStrideKV = constInfo.ropeDSize * constInfo.s2Size;
        kRopeInnerOffsetSize = sIdx * constInfo.n2Size * headStrideKV;
        runParam.kRopeNBGOffset = kRopeInnerOffsetSize + runParam.n2oIdx /
            constInfo.headNumRatio * headStrideKV;
    }
}

TEMPLATE_INTF
__aicore__ inline void ComputeParamBatch(RunParam<isInfer>& runParam, const ConstInfo<isInfer> &constInfo, 
    GlobalTensor<INPUT_T>& keyGm, GlobalTensor<int64_t>& actualSeqLengthsGm,
    GlobalTensor<int64_t>& actualSeqLengthsKVGm)
{
    GetSingleCoreParam<TEMPLATE_INTF_ARGS>(runParam, constInfo, runParam.boIdx, keyGm, actualSeqLengthsGm, actualSeqLengthsKVGm);
    GetValueCoreOffsetParam<TEMPLATE_INTF_ARGS>(runParam, constInfo, runParam.boIdx, actualSeqLengthsKVGm);
    if constexpr (IFA_MLA) {
        GetKeyRopeCoreOffsetParam<TEMPLATE_INTF_ARGS>(runParam, constInfo, runParam.boIdx, actualSeqLengthsKVGm);
    }
}

TEMPLATE_INTF
__aicore__ inline void ComputeS1LoopInfo(RunParam<isInfer>& runParam, const ConstInfo<isInfer> &constInfo, bool lastBN, 
    const FlashAttentionScoreSimplifiedTilingData *__restrict tilingData)
{
    int32_t sOuterSize = static_cast<uint32_t>(s1TemplateType);
    runParam.sOuterBlockNum = (runParam.actualSeqLengthPerBatch + sOuterSize - 1) / sOuterSize;
    // 不是最后一个bn，赋值souterBlockNum
    if (tilingData->multiCoreParamsRegbase.bnStartIdx[constInfo.aicIdx + 1] / constInfo.n2Size != runParam.boIdx || 
        tilingData->multiCoreParamsRegbase.bnStartIdx[constInfo.aicIdx + 1] % constInfo.n2Size != runParam.n2oIdx) {
        runParam.s1LoopEnd = runParam.sOuterBlockNum;
    } else { // 最后一个bn，从数组下一个元素取值
        runParam.s1LoopEnd = tilingData->multiCoreParamsRegbase.sparseStartIdx[constInfo.aicIdx + 1];
    }
}

TEMPLATE_INTF
__aicore__ inline void ComputeSouterParam(RunParam<isInfer>& runParam, const ConstInfo<isInfer> &constInfo,
    uint32_t sOuterLoopIdx)
{
    int64_t cubeSOuterOffset = sOuterLoopIdx * (uint32_t)s1TemplateType;
    cubeSOuterOffset += (runParam.nextTokensPerBatch < 0) ? -runParam.nextTokensPerBatch : 0;
    if (sOuterLoopIdx == runParam.sOuterBlockNum - 1) {
        runParam.s1RealSize = runParam.singleProcessCubeSOuterSizeTail;
    } else {
        runParam.s1RealSize = (uint32_t)s1TemplateType;
    }
    if constexpr (useDn) { 
        runParam.s1RealSizeAlilgn32 = ((runParam.s1RealSize + 31) >> 5 << 5) / 2;
        runParam.halfS1RealSize = runParam.s1RealSize <= 16 ? runParam.s1RealSize : runParam.s1RealSizeAlign32 / 2;
    } else {
        runParam.halfS1RealSize = (runParam.s1RealSize + 1) >> 1;
    }
    runParam.firstHalfS1RealSize = runParam.halfS1RealSize;
    if (constInfo.subBlockIdx == 1) {
        runParam.halfS1RealSize = runParam.s1RealSize - runParam.halfS1RealSize;
        runParam.sOuterOffset = cubeSOuterOffset + runParam.firstHalfS1RealSize;
    } else {
        runParam.sOuterOffset = cubeSOuterOffset;
    }
    runParam.cubeSOuterOffset = cubeSOuterOffset;
}

TEMPLATE_INTF
__aicore__ inline void LoopSOuterOffsetInit(RunParam<isInfer>& runParam, const ConstInfo<isInfer> &constInfo, int32_t sIdx, GlobalTensor<int64_t>& actualSeqLengthsGm)
{
    if constexpr (hasAtten) {
        CalAttenMasktCoreOffset<TEMPLATE_INTF_ARGS>(runParam, constInfo, sIdx, runParam.sOuterOffset);
    }
    if constexpr (pseMode != PseTypeEnum::PSE_NONE_TYPE) {
        CalPseShiftCoreOffset<TEMPLATE_INTF_ARGS>(runParam, constInfo, sIdx, runParam.sOuterOffset);
    }
    if constexpr (IFA_MLA) {
        if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
            int64_t actualSeqOfTND = (sIdx == 0) ? actualSeqLengthsGm.GetValue(0) :
                actualSeqLengthsGm.GetValue(sIdx) - actualSeqLengthsGm.GetValue(sIdx - 1);
            actualSeqOfTND *= constInfo.gSize;
            runParam.tensorQOffset = runParam.qBOffset + runParam.n2oIdx * constInfo.dSize *
                actualSeqOfTND + runParam.cubeSOuterOffset * constInfo.dSize;
            runParam.qRopeNBGOffset = runParam.qRopeBOffset + runParam.n2oIdx * constInfo.ropeDSize *
                actualSeqOfTND + runParam.cubeSOuterOffset * constInfo.ropeDSize;
        } else {
            runParam.tensorQOffset = runParam.qBOffset + runParam.n2oIdx * constInfo.dSize *
                constInfo.s1Size + runParam.cubeSOuterOffset * constInfo.dSize; // IFA MLA场景, BSH与BNSD一致
            runParam.qRopeNBGOffset = runParam.qRopeBOffset + runParam.n2oIdx * constInfo.ropeDSize *
                constInfo.s1Size + runParam.cubeSOuterOffset * constInfo.ropeDSize;
        }
    } else {
        if (constInfo.isGqa) {
            runParam.tensorQOffset = runParam.qBOffset + runParam.n2oIdx * constInfo.dSize *
                constInfo.s1Size + runParam.cubeSOuterOffset * constInfo.dSize;
        } else {
            if constexpr (layout == LayOutTypeEnum::LAYOUT_BSH || layout == LayOutTypeEnum::LAYOUT_TND) {
                runParam.tensorQOffset = runParam.qBOffset + runParam.cubeSOuterOffset * constInfo.n2GD +
                    runParam.n2oIdx * constInfo.dSize;
            } else {
                runParam.tensorQOffset = runParam.qBOffset + runParam.n2oIdx * constInfo.dSize *
                    constInfo.s1Size + runParam.cubeSOuterOffset * constInfo.dSize;
            }
        }
    }

    int64_t attentionOutSeqOffset;
    if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        attentionOutSeqOffset = (sIdx == 0)? 0 : actualSeqLengthsGm.GetValue(sIdx - 1) * constInfo.n2GDv;
        if constexpr (IFA_MLA) {
            attentionOutSeqOffset *= constInfo.gSize;
        }
    } else {
        attentionOutSeqOffset = sIdx * constInfo.s1Size * constInfo.n2GDv;
    }
    if constexpr (IFA_MLA) {
        if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
            int64_t actualSeqOfTND = (sIdx == 0) ? actualSeqLengthsGm.GetValue(0) :
                actualSeqLengthsGm.GetValue(sIdx) - actualSeqLengthsGm.GetValue(sIdx - 1);
            actualSeqOfTND *= constInfo.gSize;
            runParam.attentionOutOffset = attentionOutSeqOffset + runParam.n2oIdx * constInfo.dSizeV *
                actualSeqOfTND + runParam.sOuterOffset * constInfo.dSizeV;
        } else {
            runParam.attentionOutOffset = attentionOutSeqOffset + runParam.n2oIdx * constInfo.dSizeV *
                constInfo.s1Size + runParam.sOuterOffset * constInfo.dSizeV;
        }
    } else {
        if (constInfo.isGqa) {
            runParam.attentionOutOffset = attentionOutSeqOffset + runParam.n2oIdx * constInfo.dSizeV *
                constInfo.s1Size + runParam.sOuterOffset * constInfo.dSizeV;
        } else {
            if (constInfo.isBSNDOut == 1 || layout == LayOutTypeEnum::LAYOUT_BSH || layout == LayOutTypeEnum::LAYOUT_TND) {
                int64_t multiSeqOffsetBeforeCopyout = attentionOutSeqOffset + runParam.queryLeftPaddingSize * constInfo.n2GDv;
                runParam.attentionOutOffset = multiSeqOffsetBeforeCopyout + runParam.sOuterOffset * constInfo.n2GDv +
                    runParam.n2oIdx * constInfo.dSizeV;
            } else {
                runParam.attentionOutOffset = attentionOutSeqOffset + runParam.n2oIdx * constInfo.dSizeV *
                    constInfo.s1Size + runParam.sOuterOffset * constInfo.dSizeV +
                    runParam.queryLeftPaddingSize * constInfo.dSizeV;
            }
        }
    }

    if constexpr (layout == LayOutTypeEnum::LAYOUT_TND) {
        int64_t totalSOfTND = (sIdx == 0) ? 0 : actualSeqLengthsGm.GetValue(sIdx - 1);
        runParam.softmaxLseOffset = totalSOfTND * constInfo.n2Size + runParam.sOuterOffset * constInfo.n2Size +
            runParam.n2oIdx + runParam.queryLeftPaddingSize;
        if constexpr (IFA_MLA) {
            runParam.softmaxLseOffset *= constInfo.gSize;
        }
    } else {
        runParam.softmaxLseOffset = sIdx * constInfo.s1Size * constInfo.n2Size + runParam.n2oIdx *
            constInfo.s1Size + runParam.sOuterOffset + runParam.queryLeftPaddingSize;
    }
}

TEMPLATE_INTF
__aicore__ inline bool ComputeParamS1(RunParam<isInfer>& runParam, const ConstInfo<isInfer> &constInfo,
    uint32_t sOuterLoopIdx, GlobalTensor<int64_t>& actualSeqLengthsGm)
{
    bool s1NeedCalc = true;
    // 后续的函数依赖 sOuterOffset
    ComputeSouterParam<TEMPLATE_INTF_ARGS>(runParam, constInfo, sOuterLoopIdx);

    // 使用转换后的左上角的pretoken nexttoken
    if (runParam.nextTokensPerBatch < 0 && runParam.sOuterOffset < ((runParam.nextTokensPerBatch * (-1)) /
        runParam.halfS1RealSize * runParam.halfS1RealSize)) {
        s1NeedCalc = false;
        return s1NeedCalc;
    }

    LoopSOuterOffsetInit<TEMPLATE_INTF_ARGS>(runParam, constInfo, runParam.boIdx, actualSeqLengthsGm);
    return s1NeedCalc;
}

TEMPLATE_INTF
__aicore__ inline int64_t ClipSInnerTokenCube(int64_t sInnerToken, int64_t minValue, int64_t maxValue)
{
    sInnerToken = sInnerToken > minValue ? sInnerToken : minValue;
    sInnerToken = sInnerToken < maxValue ? sInnerToken : maxValue;
    return sInnerToken;
}

TEMPLATE_INTF
__aicore__ inline bool ComputeS2LoopInfo(RunParam<isInfer>& runParam, const ConstInfo<isInfer> &constInfo)
{
    bool s2NeedCalc = true;
    runParam.s2LineStartIdx = ClipSInnerTokenCube<TEMPLATE_INTF_ARGS>(runParam.cubeSOuterOffset - runParam.preTokensPerBatch,
        0, runParam.actualSeqLengthKVPerBatch);
    runParam.s2LineEndIdx = ClipSInnerTokenCube<TEMPLATE_INTF_ARGS>(runParam.cubeSOuterOffset + runParam.nextTokensPerBatch +
        runParam.s1RealSize, 0, runParam.actualSeqLengthKVPerBatch);

    runParam.s2LoopStartIdx = runParam.s2LineStartIdx / (int32_t)constInfo.s2BaseSize;
    runParam.s2LoopEndIdx = (runParam.s2LineEndIdx + (int32_t)constInfo.s2BaseSize - 1) /
        (int32_t)constInfo.s2BaseSize;

    if (runParam.s2LoopStartIdx <= 0) {
        runParam.s2LoopStartIdx = 0;
    }
    if (runParam.s2LoopEndIdx > runParam.maxInnerLoopTimes) {
        runParam.s2LoopEndIdx = runParam.maxInnerLoopTimes;
    }
    if (runParam.s2LoopEndIdx - runParam.s2LoopStartIdx <= 0) {
        s2NeedCalc = false;
        return s2NeedCalc;
    }
    return s2NeedCalc;
}

TEMPLATE_INTF
__aicore__ inline void ComputeOffset(RunInfo<isInfer> &runInfo, RunParam<isInfer>& runParam,
    const ConstInfo<isInfer> &constInfo, uint32_t sInnerLoopIdx)
{
    int64_t sInnerOffsetDataSize = sInnerLoopIdx * constInfo.s2BaseSize;
    if constexpr (pseMode != PseTypeEnum::PSE_NONE_TYPE) {
        runInfo.pseShiftOffset = ComputePseShiftOffset<TEMPLATE_INTF_ARGS>(runParam, sInnerOffsetDataSize);
    } else {
        runInfo.pseShiftOffset = 0;
    }
    
    runInfo.attenMaskOffset = 0;
    runInfo.attenMaskOffsetPre = 0;

    if constexpr (layout == LayOutTypeEnum::LAYOUT_BSH || layout == LayOutTypeEnum::LAYOUT_TND) {
        runInfo.valueOffset = runParam.valueCoreOffset + sInnerOffsetDataSize * constInfo.n2Dv / constInfo.headNumRatio;
        if (constInfo.dSize != constInfo.dSizeV) {
            runInfo.tensorBOffset = runParam.keyCoreOffset + sInnerOffsetDataSize * constInfo.n2D / constInfo.headNumRatio;
        } else {
            runInfo.tensorBOffset = runInfo.valueOffset;
        }
        if constexpr (IFA_MLA) {
            runInfo.kRopeOffset = runParam.kRopeNBGOffset + sInnerOffsetDataSize * constInfo.n2RopeD / constInfo.headNumRatio;
        }
    } else {
        runInfo.valueOffset = runParam.valueCoreOffset + sInnerOffsetDataSize * constInfo.dSizeV;
        if (constInfo.dSize != constInfo.dSizeV) {
            runInfo.tensorBOffset = runParam.keyCoreOffset + sInnerOffsetDataSize * constInfo.dSize;
        } else {
            runInfo.tensorBOffset = runInfo.valueOffset;
        }
        if constexpr (IFA_MLA) {
            runInfo.kRopeOffset = runParam.kRopeNBGOffset + sInnerOffsetDataSize * constInfo.ropeDSize;
        }
    }

    runInfo.sInnerOffsetDataSize = sInnerOffsetDataSize;
}

TEMPLATE_INTF
__aicore__ inline void ComputeParamS2(RunInfo<isInfer> &runInfo, RunParam<isInfer>& runParam,
    const ConstInfo<isInfer> &constInfo, uint32_t sInnerLoopIdx)
{
    runInfo.isFirstInnerIter = (sInnerLoopIdx == runParam.startIndex);
    runInfo.isSecondInnerIter = (sInnerLoopIdx == (runParam.startIndex + 1));
    runInfo.isLastInnerIter = (sInnerLoopIdx == runParam.endIndex - 1);

    // 是否为S2全载 isS2Load
    if (runParam.maxInnerLoopTimes == 1) {
        runInfo.isInnerTail = true;
    } else {
        runInfo.isInnerTail = (sInnerLoopIdx == runParam.maxInnerLoopTimes - 1);
    }
    if (runInfo.isInnerTail) {
        runInfo.mm1SingleCoreN = runParam.singleProcessSInnerSizeTail;
        runInfo.singleProcessSInnerSizeNow = runParam.singleProcessSInnerSizeTail;
        runInfo.singleProcessSInnerBmmTail = runParam.unalignSInner;
        runInfo.maskCopyInCol = runParam.maskInnerTailAlign;
        runInfo.pseShiftCopyInCol = runParam.pseShiftInnerTailAlign;
    } else {
        runInfo.mm1SingleCoreN = constInfo.s2BaseSize;
        runInfo.singleProcessSInnerSizeNow = constInfo.s2BaseSize;
        runInfo.singleProcessSInnerBmmTail = constInfo.s2BaseSize;
        runInfo.maskCopyInCol = constInfo.s2BaseSize;
        runInfo.pseShiftCopyInCol = constInfo.s2BaseSize;
    }

    ComputeOffset<TEMPLATE_INTF_ARGS>(runInfo, runParam, constInfo, sInnerLoopIdx);
}

TEMPLATE_INTF
__aicore__ inline void InitTaskParamByRun(RunInfo<isInfer> &runInfo, RunParam<isInfer>& runParam)
{
    runInfo.tensorQOffset = runParam.tensorQOffset;
    runInfo.qRopeOffset = runParam.qRopeNBGOffset;
    runInfo.taskBatch = runParam.taskBatch;
    runInfo.n2oIdx = runParam.n2oIdx;
    runInfo.halfS1RealSize = runParam.halfS1RealSize;
    runInfo.padSize = runParam.padSize;
    runInfo.pseShiftPadSize = runParam.pseShiftPadSize;
    runInfo.preTokensPerBatch = runParam.preTokensPerBatch;
    runInfo.nextTokensPerBatch = runParam.nextTokensPerBatch;
    runInfo.nextTokensOfMlaPerBatch = runParam.nextTokensOfMlaPerBatch;
    runInfo.actualSeqLengthPerBatch = runParam.actualSeqLengthPerBatch;
    runInfo.actualSeqLengthOfMlaPerBatch = runParam.actualSeqLengthOfMlaPerBatch;
    runInfo.actualSeqLengthKVPerBatch = runParam.actualSeqLengthKVPerBatch;
    runInfo.sOuterOffset = runParam.sOuterOffset;
    runInfo.attentionOutOffset = runParam.attentionOutOffset;
    runInfo.softmaxLseOffset = runParam.softmaxLseOffset;
}

TEMPLATE_INTF
__aicore__ inline void IterateAllPreProcess(RunParam<isInfer>& runParam, const ConstInfo<isInfer> &constInfo,
    GlobalTensor<INPUT_T>& keyValueGm, GlobalTensor<INPUT_T>& tempKeyValueGm)
{
    if (constInfo.isKvContinuous != 0) {
        return;
    }
    ListTensorDesc keyValueListTensorDesc((__gm__ void*)keyValueGm.GetPhyAddr());
    __gm__ uint8_t* tempKeyValueGmPtr =
        (__gm__ uint8_t*)keyValueListTensorDesc.GetDataPtr<__gm__ uint8_t>(runParam.taskBatch);
    tempKeyValueGm.SetGlobalBuffer((__gm__ INPUT_T*)tempKeyValueGmPtr);
}

#endif  // FA_PROMPT_FLASH_ATTENTION_KVCACHE_H