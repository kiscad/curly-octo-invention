# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

# UTest 场景, 编译 Target 名称公共前缀
set(UTest_NamePrefix UTest)

# UTest 场景, 公共配置
add_library(intf_pub_utest INTERFACE)
target_compile_definitions(intf_pub_utest
        INTERFACE
            $<$<COMPILE_LANGUAGE:CXX>:_GLIBCXX_USE_CXX11_ABI=0>    # 必须设置, 以保证与 CANN 包内其他依赖库兼容
            ASCENDC_OP_TEST
            ASCENDC_OP_TEST_UT
            $<$<CONFIG:Release>:CFG_BUILD_NDEBUG>
            $<$<CONFIG:Debug>:CFG_BUILD_DEBUG>
)
target_compile_options(intf_pub_utest
        INTERFACE
            -fPIC
            $<IF:$<VERSION_GREATER:${CMAKE_C_COMPILER_VERSION},4.8.5>,-fstack-protector-strong,-fstack-protector-all>
            -g
            $<$<BOOL:${ENABLE_GCOV}>:--coverage -fprofile-arcs -ftest-coverage>
            $<$<BOOL:${ENABLE_ASAN}>:-fsanitize=address -fsanitize-address-use-after-scope -fsanitize=leak>
            $<$<BOOL:${ENABLE_UBSAN}>:-fsanitize=undefined -fsanitize=integer-divide-by-zero -fsanitize=signed-integer-overflow -fsanitize=float-divide-by-zero -fsanitize=float-cast-overflow -fno-sanitize=alignment>
            $<$<BOOL:${ENABLE_ASAN} OR ${ENABLE_UBSAN}>:-fno-omit-frame-pointer -fsanitize-recover=all>
            -Wall -fno-common -fno-strict-aliasing
            -Wundef -Wcast-qual -Wpointer-arith -Wdate-time
            -Wfloat-equal -Wformat=2 -Wshadow
            -Wsign-compare -Wunused-macros -Wvla -Wdisabled-optimization -Wempty-body -Wignored-qualifiers
            $<$<CXX_COMPILER_ID:GNU>:-Wimplicit-fallthrough=3> -Wtype-limits -Wshift-negative-value -Wswitch-default
            -Wframe-larger-than=33554432    # 33554432=32768 * 1024, 兼容 ASAN场景对栈的额外消耗
            -Woverloaded-virtual
            -Wnon-virtual-dtor $<$<CXX_COMPILER_ID:GNU>:-Wshift-overflow=2> -Wshift-count-overflow
            -Wwrite-strings -Wmissing-format-attribute -Wformat-nonliteral
            -Wdelete-non-virtual-dtor $<$<CXX_COMPILER_ID:GNU>:-Wduplicated-cond>
            $<$<CXX_COMPILER_ID:GNU>:-Wtrampolines>
            $<$<CXX_COMPILER_ID:GNU>:-Wsized-deallocation>
            $<$<CXX_COMPILER_ID:GNU>:-Wlogical-op>
            $<$<CXX_COMPILER_ID:GNU>:-Wsuggest-attribute=format>
            $<$<COMPILE_LANGUAGE:C>:-Wnested-externs>
            $<$<CXX_COMPILER_ID:GNU>:-Wduplicated-branches>
            -Wmissing-include-dirs
            $<$<CXX_COMPILER_ID:GNU>:-Wformat-signedness>
            $<$<CXX_COMPILER_ID:GNU>:-Wreturn-local-addr> -Wextra
            -Wredundant-decls -Wfloat-conversion
            $<$<CXX_COMPILER_ID:Clang>:-Wno-tautological-unsigned-enum-zero-compare>
            -Werror
)
target_include_directories(intf_pub_utest
        INTERFACE
            ${ASCEND_CANN_PACKAGE_PATH}/include
            ${ASCEND_CANN_PACKAGE_PATH}/include/external
            ${ASCEND_CANN_PACKAGE_PATH}/include/experiment
            ${ASCEND_CANN_PACKAGE_PATH}/include/experiment/platform
            ${ASCEND_CANN_PACKAGE_PATH}/include/experiment/metadef
            ${ASCEND_CANN_PACKAGE_PATH}/include/experiment/runtime
            ${ASCEND_CANN_PACKAGE_PATH}/include/experiment/msprof
)
target_link_directories(intf_pub_utest
        INTERFACE
            ${ASCEND_CANN_PACKAGE_PATH}/lib64
            ${ASCEND_CANN_PACKAGE_PATH}/runtime/lib64
            ${ASCEND_CANN_PACKAGE_PATH}/runtime/lib64/stub
)
target_link_libraries(intf_pub_utest
        INTERFACE
            $<$<BOOL:${ENABLE_GCOV}>:gcov>
            pthread
)
target_link_options(intf_pub_utest
        INTERFACE
            $<$<BOOL:${ENABLE_GCOV}>:-fprofile-arcs -ftest-coverage>
            $<$<BOOL:${ENABLE_ASAN}>:-fsanitize=address>
            $<$<BOOL:${ENABLE_UBSAN}>:-fsanitize=undefined>
)
