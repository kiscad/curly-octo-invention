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

set(_Target ${OpsTestUt_NamePrefix}_Stubs)
add_library(${_Target} SHARED)
target_sources(${_Target} PRIVATE platform_infos_def.cpp)
target_link_libraries(${_Target} PRIVATE $<BUILD_INTERFACE:intf_utest_pub_asan> ${OpsTestUt_NamePrefix}_Utils)
