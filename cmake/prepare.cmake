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

if(NOT PREPARE_BUILD AND ENABLE_OPS_KERNEL)
    if(TILING_KEY)
        string(REPLACE ";" "::" EP_TILING_KEY "${TILING_KEY}")
    else()
        set(EP_TILING_KEY FALSE)
    endif()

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
        RESULT_VARIABLE result
        OUTPUT_STRIP_TRAILING_WHITESPACE
        OUTPUT_VARIABLE PREPARE_BUILD_OUTPUT_VARIABLE)
    if (result)
        message(FATAL_ERROR "Error: ops prepare build failed.")
    endif()
endif()
