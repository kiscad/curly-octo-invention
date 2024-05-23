# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

########################################################################################################################
# 预定义可链接库
########################################################################################################################

# 严格检查源码实现的编译选项
set(_Target intf_utest_strict_compile_options)
add_library(${_Target} INTERFACE)
target_compile_options(${_Target} INTERFACE -Wall -Werror -fno-common -fno-strict-aliasing)

# Utest 场景公共配置
set(_Target intf_utest_pub)
add_library(${_Target} INTERFACE)
target_compile_definitions(${_Target} INTERFACE
        _GLIBCXX_USE_CXX11_ABI=0    # 必须设置, 以保证与其他依赖库兼容
        ASCENDC_OP_TEST
        ASCENDC_OP_TEST_UT
        $<$<CONFIG:Release>:CFG_BUILD_NDEBUG>
        $<$<CONFIG:Debug>:CFG_BUILD_DEBUG>
        $<$<BOOL:${BUILD_OPEN_PROJECT}>:BUILD_OPEN_PROJECT>
)
target_compile_options(${_Target} INTERFACE
        -Wall
        -fPIC
        $<IF:$<VERSION_GREATER:${CMAKE_C_COMPILER_VERSION},4.8.5>,-fstack-protector-strong,-fstack-protector-all>
        -g
        $<$<BOOL:${ENABLE_GCOV}>:--coverage -fprofile-arcs -ftest-coverage>
        $<$<BOOL:${ENABLE_ASAN}>:-fsanitize=address -fsanitize-recover=address,all -fno-omit-frame-pointer>
)
target_link_directories(${_Target} INTERFACE
        ${ASCEND_CANN_PACKAGE_PATH}/lib64
        ${ASCEND_CANN_PACKAGE_PATH}/runtime/lib64
        ${ASCEND_CANN_PACKAGE_PATH}/runtime/lib64/stub
)
target_link_libraries(${_Target} INTERFACE
        $<$<BOOL:${ENABLE_GCOV}>:gcov>
        pthread
)
target_link_options(${_Target} INTERFACE
        $<$<BOOL:${ENABLE_GCOV}>:-fprofile-arcs -ftest-coverage>
        $<$<BOOL:${ENABLE_ASAN}>:-fsanitize=address>
)
