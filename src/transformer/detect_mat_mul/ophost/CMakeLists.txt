# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

add_ops_compile_options(
        OP_NAME DetectMatMul
        OPTIONS --cce-auto-sync=off
                -Wno-deprecated-declarations
                -Werror
)

target_sources(op_host_aclnnInner PRIVATE
        detect_mat_mul.cpp
)

target_sources(opapi PRIVATE
        matmul_stress_detect.cpp
        aclnn_detect_matmul.cpp
)
if (NOT BUILD_OPEN_PROJECT)
    target_sources(aclnn_ops_train PRIVATE
                matmul_stress_detect.cpp
                aclnn_detect_matmul.cpp
    )

    target_sources(aclnn_ops_infer PRIVATE
                matmul_stress_detect.cpp
                aclnn_detect_matmul.cpp
    )
    target_sources(opapi_detect PRIVATE
                aclnn_detect_matmul.cpp
                matmul_stress_detect.cpp
                cube_util.cpp
                matmul_util.cpp
    )
endif ()

target_sources(optiling PRIVATE
        matmul_stress_detect_base_tiling.cc
        matmul_stress_detect_l2_cache.cc
        matmul_stress_detect_tiling.cc
)

target_include_directories(optiling PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../../detect_mat_mul/ophost
)

target_sources(opsproto PRIVATE
        detect_mat_mul_proto.cpp
)

install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/aclnn_detect_matmul.h
        DESTINATION ${ACLNN_INC_INSTALL_DIR} OPTIONAL
)
