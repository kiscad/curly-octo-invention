# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

add_ops_compile_options(
        OP_NAME MlaPrologV2
        OPTIONS --cce-auto-sync=off
                -Wno-deprecated-declarations
                -Werror
)

add_ops_compile_options(
        OP_NAME MlaPrologV2
        COMPUTE_UNIT ascend310p1
        OPTIONS -mllvm
                -cce-aicore-jump-expand=true
)

set(mla_prolog_v2_depends transformer/mla_prolog 
    PARENT_SCOPE)

target_sources(op_host_aclnnInner PRIVATE
    mla_prolog_v2_def.cpp
)

target_sources(opapi PRIVATE
    aclnn_mla_prolog_v2.cpp
    aclnn_mla_prolog_v2_weight_nz.cpp
)

target_sources(optiling PRIVATE
    ../../mla_prolog/ophost/mla_prolog_tiling.cc
    mla_prolog_v2_tiling_register.cc
    fallback_mla_prolog_v2.cpp
)

if (NOT BUILD_OPEN_PROJECT)
    target_sources(opmaster_ct PRIVATE
        ../../mla_prolog/ophost/mla_prolog_tiling.cc
    )
endif ()

target_sources(opsproto PRIVATE
    mla_prolog_v2_proto.cpp
)

target_include_directories(optiling PRIVATE
    ../../mla_prolog/ophost
    ${CMAKE_CURRENT_SOURCE_DIR}
)

install(
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/aclnn_mla_prolog_v2.h
    FILES ${CMAKE_CURRENT_SOURCE_DIR}/aclnn_mla_prolog_v2_weight_nz.h
    DESTINATION ${ACLNN_INC_INSTALL_DIR} OPTIONAL
)