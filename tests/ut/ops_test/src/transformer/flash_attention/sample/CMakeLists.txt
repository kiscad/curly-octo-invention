# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

set(_Target ${OpsTestUt_NamePrefix}_Fa_Sample)
aux_source_directory(src _Sources)
list(APPEND _Sources aclnn_fa_level2_base.cpp ${OPS_TEST_DIR}/stubs/tiling/tiling_templates_registry.cpp)

add_executable(${_Target})
target_sources(${_Target} PRIVATE ${_Sources})
target_include_directories(${_Target} PRIVATE
        inc
        ${ASCEND_CANN_PACKAGE_PATH}/include
)
target_link_directories(${_Target} PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(${_Target} PRIVATE
        ascendcl nnopbase c_sec
        opapi  # -lopapi
        intf_strict_compile_options
        $<BUILD_INTERFACE:ops_utils_tiling_headers>
        $<BUILD_INTERFACE:intf_utest_pub_asan>
        ${OpsTestUt_NamePrefix}_Utils
        ${OpsTestUt_NamePrefix}_Fa_Common
)
