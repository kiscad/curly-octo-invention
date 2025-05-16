# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================


########################################################################################################################
# 调用编译方法, 生成对应编译目标
########################################################################################################################

set(_NSA_SELECT_ATTENTION_INFER_TilingSourcesExt
        ${OPS_ADV_DIR}/src/transformer/nsa_select_attention_infer/ophost/nsa_select_attention_infer_tiling.cc
        ${OPS_ADV_DIR}/src/transformer/nsa_select_attention_infer/ophost/nsa_select_attention_infer_tiling_check.cc
        ${OPS_ADV_DIR}/src/transformer/nsa_select_attention_infer/ophost/nsa_select_attention_infer_tiling_register.cc
)

set(_NSA_SELECT_ATTENTION_INFER_KernelTilingDataDefH
        ${OPS_ADV_DIR}/src/utils/inc/tiling/data_copy_transpose_tiling_def.h
        ${CMAKE_SOURCE_DIR}/src/transformer/nsa_select_attention_infer/ophost/nsa_select_attention_infer_tiling.h
)

set(_NsaSelectedAttention_TilingPrivateIncludesExt
        ${CMAKE_SOURCE_DIR}/src/transformer/nsa_select_attention_infer/ophost/
)

set(_NSA_SELECT_ATTENTION_INFER_TargetPrivateLinkLibrariesExt
        ops_utils_tiling_headers
)
set(_NSA_SELECT_ATTENTION_INFER_CompileDefintions
        ORIG_DTYPE_QUERY=float16
        ORIG_DTYPE_KEY=float16
        ORIG_DTYPE_ATTENTION_OUT=float16
)
aux_source_directory(${CMAKE_SOURCE_DIR}/src/transformer/nsa_select_attention_infer _NSA_SELECT_ATTENTION_INFER_KernelSourcesExt)
OpsTest_Level2_AddOp(
        SUB_SYSTEM                              transformer
        BRIEF                                   NsaSelectAttentionInfer
        SNAKE                                   nsa_select_attention_infer
        TILING_SOURCES_EXT                      ${_NSA_SELECT_ATTENTION_INFER_TilingSourcesExt}
        TILING_PRIVATE_INCLUDES_EXT             ${_NsaSelectedAttention_TilingPrivateIncludesExt}
        KERNEL_SOURCES_EXT                      ${_NSA_SELECT_ATTENTION_INFER_KernelSourcesExt}
        KERNEL_TILING_DATA_DEF_H                ${_NSA_SELECT_ATTENTION_INFER_KernelTilingDataDefH}
        UTEST_COMMON_PRIVATE_LINK_LIBRARIES_EXT ${_NSA_SELECT_ATTENTION_INFER_TargetPrivateLinkLibrariesExt}
)
