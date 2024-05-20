# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

if (NOT PREPARE_BUILD AND ENABLE_OPS_KERNEL)
    if (TILING_KEY)
        string(REPLACE ";" "::" EP_TILING_KEY "${TILING_KEY}")
    else()
        set(EP_TILING_KEY FALSE)
    endif ()

    string(REPLACE ";" "::" EP_ASCEND_COMPUTE_UNIT "${ASCEND_COMPUTE_UNIT}")

    execute_process(COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/cmake/scripts/prepare.sh
                            -s ${CMAKE_CURRENT_SOURCE_DIR}
                            -b ${CMAKE_CURRENT_BINARY_DIR}/prepare_build
                            -p ${ASCEND_CANN_PACKAGE_PATH}
                            --autogen-dir ${ASCEND_AUTOGEN_DIR}
                            --build-open-project ${BUILD_OPEN_PROJECT}
                            --binary-out-dir ${ASCEND_BINARY_OUT_DIR}
                            --impl-out-dir ${ASCEND_IMPL_OUT_DIR}
                            --op-build-tool ${OP_BUILD_TOOL}
                            --ascend-cmake-dir ${ASCEND_CMAKE_DIR}
                            --tiling-key ${EP_TILING_KEY}
                            --check-compatiable ${CHECK_COMPATIABLE}
                            --ascend-compute_unit ${EP_ASCEND_COMPUTE_UNIT}
                            --op_debug_config ${OP_DEBUG_CONFIG}
        RESULT_VARIABLE result
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE PREPARE_BUILD_OUTPUT_VARIABLE)
    if (result)
        message(FATAL_ERROR "Error: ops prepare build failed.")
    endif ()
endif ()
