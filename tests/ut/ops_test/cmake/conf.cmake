# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

find_package(GTest CONFIG)
if (NOT ${GTest_FOUND})
    if (EXISTS "${ASCEND_CANN_PACKAGE_PATH}/opensdk/opensdk/gtest")
        list(APPEND CMAKE_PREFIX_PATH ${ASCEND_CANN_PACKAGE_PATH}/opensdk/opensdk/gtest)
        find_package(GTest CONFIG)
    endif ()
endif ()
if (NOT ${GTest_FOUND})
    message(FATAL_ERROR "Can't find any googletest.")
endif ()
message(STATUS "Use googletest from ${GTest_DIR}")

list(APPEND CMAKE_PREFIX_PATH ${ASCEND_CANN_PACKAGE_PATH}/toolkit/tools/tikicpulib/lib/cmake)
find_package(tikicpulib REQUIRED)

########################################################################################################################
# 环境检查
########################################################################################################################

# ASAN 场景随编译执行用例场景下, 将相关检查在编译前执行, 避免出现编译完成后又无法执行的情况, 影响使用体验.
if (ENABLE_ASAN)
    # libasan.so
    execute_process(COMMAND ${CMAKE_C_COMPILER} --print-file-name=libasan.so
                    RESULT_VARIABLE _RST
                    OUTPUT_VARIABLE ASAN_SHARED_PATH)
    if (_RST)
        message(FATAL_ERROR "Can't get libasan.so path with ${CMAKE_C_COMPILER}")
    endif ()
    get_filename_component(ASAN_SHARED_PATH "${ASAN_SHARED_PATH}" DIRECTORY)
    get_filename_component(ASAN_SHARED_PATH "${ASAN_SHARED_PATH}/libasan.so" REALPATH)
    if (NOT EXISTS ${ASAN_SHARED_PATH})
        message(FATAL_ERROR "ASAN_SHARED_PATH=${ASAN_SHARED_PATH} not exist.")
    endif ()
    # libstdc++.so
    execute_process(COMMAND ${CMAKE_C_COMPILER} --print-file-name=libstdc++.so
                    RESULT_VARIABLE _RST
                    OUTPUT_VARIABLE STDC_SHARED_PATH)
    if (_RST)
        message(FATAL_ERROR "Can't get libstdc++.so path with ${CMAKE_C_COMPILER}")
    endif ()
    get_filename_component(STDC_SHARED_PATH "${STDC_SHARED_PATH}" DIRECTORY)
    get_filename_component(STDC_SHARED_PATH "${STDC_SHARED_PATH}/libstdc++.so" REALPATH)
    if (NOT EXISTS ${STDC_SHARED_PATH})
        message(FATAL_ERROR "STDC_SHARED_PATH=${STDC_SHARED_PATH} not exist.")
    endif ()
endif ()
