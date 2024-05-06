# Copyright (c) 2024 Huawei Technologies Co., Ltd.
#
# ascendc_ops is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
# http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# ============================================================================

add_library(ops_utils_tiling_headers INTERFACE)

target_include_directories(ops_utils_tiling_headers INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
    $<BUILD_INTERFACE:${ASCEND_CANN_PACKAGE_PATH}/include>
    $<BUILD_INTERFACE:${ASCEND_CANN_PACKAGE_PATH}/include/experiment/slog>
    $<BUILD_INTERFACE:${ASCEND_CANN_PACKAGE_PATH}/include/experiment/metadef>
    $<INSTALL_INTERFACE:include/ops/utils>
)

target_compile_definitions(ops_utils_tiling_headers INTERFACE
    OPS_UTILS_LOG_SUB_MOD_NAME="OP_TILING"
)

add_library(ops_utils_proto_headers INTERFACE)

target_include_directories(ops_utils_proto_headers INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
    $<BUILD_INTERFACE:${ASCEND_CANN_PACKAGE_PATH}/include/experiment/slog>
    $<BUILD_INTERFACE:${ASCEND_CANN_PACKAGE_PATH}/include/experiment/metadef>
    $<INSTALL_INTERFACE:include/ops/utils>
)

target_compile_definitions(ops_utils_proto_headers INTERFACE
    OPS_UTILS_LOG_SUB_MOD_NAME="OP_PROTO"
)

if(NOT BUILD_OPEN_PROJECT)
    install_package(
        PACKAGE ops
        TARGETS ops_utils_tiling_headers ops_utils_proto_headers
        DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/inc/
        DESTINATION include/ops/utils
    )
endif()
