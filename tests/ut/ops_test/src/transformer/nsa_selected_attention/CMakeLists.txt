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
set(_NsaSelectedAttention_OpProtoSourcesExt
        ${CMAKE_SOURCE_DIR}/src/transformer/nsa_selected_attention/ophost/nsa_selected_attention_proto.cpp
)

set(_NsaSelectedAttention_TilingSourcesExt
        ${OPS_ADV_DIR}/src/transformer/nsa_selected_attention/ophost/nsa_selected_attention_tiling.cpp
        ${OPS_ADV_DIR}/src/transformer/nsa_selected_attention/ophost/nsa_selected_attention_tiling_general.cpp
)

set(_NsaSelectedAttention_KernelTilingDataDefH
        ${CMAKE_SOURCE_DIR}/src/transformer/nsa_selected_attention/ophost/nsa_selected_attention_tiling.h
)

set(_NsaSelectedAttention_TilingPrivateIncludesExt
        ${CMAKE_SOURCE_DIR}/src/transformer/nsa_selected_attention/ophost
)

set(_NsaSelectedAttention_TargetPrivateLinkLibrariesExt
        ops_utils_tiling_headers
)
aux_source_directory(${CMAKE_SOURCE_DIR}/src/transformer/nsa_selected_attention _NsaSelectedAttention_KernelSourcesExt)

OpsTest_Level2_AddOp(
        SUB_SYSTEM                              transformer
        BRIEF                                   NsaSelectedAttention
        SNAKE                                   nsa_selected_attention
        PROTO_SOURCES_EXT                       ${_NsaSelectedAttention_OpProtoSourcesExt}
        TILING_SOURCES_EXT                      ${_NsaSelectedAttention_TilingSourcesExt}
        TILING_PRIVATE_INCLUDES_EXT             ${_NsaSelectedAttention_TilingPrivateIncludesExt}
        KERNEL_SOURCES_EXT                      ${_NsaSelectedAttention_KernelSourcesExt}
        KERNEL_TILING_DATA_DEF_H                ${_NsaSelectedAttention_KernelTilingDataDefH}
        UTEST_COMMON_PRIVATE_LINK_LIBRARIES_EXT ${_NsaSelectedAttention_TargetPrivateLinkLibrariesExt}
)
