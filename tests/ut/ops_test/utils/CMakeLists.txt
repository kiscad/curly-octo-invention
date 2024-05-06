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

file(GLOB_RECURSE _Sources src "*.cc" "*.cpp")
set(_PublicInclude
        inc
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/include/experiment
        ${ASCEND_CANN_PACKAGE_PATH}/include/experiment/metadef
)
set(_PrivateInclude src)
set(_PublicLinkLibraries register graph_base ascendalog)
set(_PrivateLinkLibraries $<BUILD_INTERFACE:intf_strict_compile_options> dl tikicpulib::${ASCEND_PRODUCT_TYPE})

# OpsTestUt_Utils
set(_Target ${OpsTestUt_NamePrefix}_Utils)
add_library(${_Target} SHARED)
target_sources(${_Target} PRIVATE ${_Sources})
target_include_directories(${_Target} PUBLIC ${_PublicInclude})
target_include_directories(${_Target} PRIVATE ${_PrivateInclude})
target_compile_definitions(${_Target} PUBLIC LOG_CPP PROCESS_LOG)
target_link_libraries(${_Target} PUBLIC ${_PublicLinkLibraries} $<BUILD_INTERFACE:intf_utest_pub_asan>)
target_link_libraries(${_Target} PRIVATE ${_PrivateLinkLibraries})
target_compile_options(${_Target} PUBLIC $<$<COMPILE_LANGUAGE:CXX>:-std=gnu++1z>)
