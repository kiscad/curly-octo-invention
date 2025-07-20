# Copyright (c) 2024 Huawei Technologies Co., Ltd.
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

set(_mla_prolog_v2_TilingSourcesExt
        ${OPS_ADV_DIR}/src/transformer/mla_prolog/ophost/mla_prolog_tiling.cc
        ${OPS_ADV_DIR}/src/transformer/mla_prolog/ophost/mla_prolog_tiling_register.cc
        ${OPS_ADV_DIR}/src/transformer/mla_prolog_v2/ophost/mla_prolog_v2_tiling_register.cc
)

set(_mla_prolog_v2_KernelTilingDataDefH
        ${OPS_ADV_DIR}/src/utils/inc/tiling/data_copy_transpose_tiling_def.h
        ${CMAKE_SOURCE_DIR}/src/transformer/mla_prolog/ophost/mla_prolog_tiling.h
)

set(_mla_prolog_v2_TargetPrivateLinkLibrariesExt
        ops_utils_tiling_headers
        ${UTest_NamePrefix}_OpTiling
        error_manager
)
aux_source_directory(${CMAKE_SOURCE_DIR}/src/transformer/mla_prolog_v2 _mla_prolog_v2_KernelSourcesExt)

OpsTest_Level2_AddOp(
        SUB_SYSTEM                              transformer
        BRIEF                                   MlaPrologV2
        SNAKE                                   mla_prolog_v2
        KERNEL_TILING_DATA_DEF_H                ${_mla_prolog_v2_KernelTilingDataDefH}
        KERNEL_SOURCES_EXT                      ${_mla_prolog_v2_KernelSourcesExt}
        TILING_SOURCES_EXT                      ${_mla_prolog_v2_TilingSourcesExt}
        TILING_PRIVATE_INCLUDES_EXT             ${CMAKE_SOURCE_DIR}/src/transformer/mla_prolog/ophost/
        UTEST_COMMON_PRIVATE_LINK_LIBRARIES_EXT ${_mla_prolog_v2_TargetPrivateLinkLibrariesExt}
)
