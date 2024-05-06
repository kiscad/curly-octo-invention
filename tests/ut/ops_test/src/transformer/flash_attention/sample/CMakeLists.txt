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
