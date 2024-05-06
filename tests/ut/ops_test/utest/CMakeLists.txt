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

# 此处不能直接 link GTest::gtest, 在多算子场景下 GTest 存在 double free
get_target_property(_GTEST_INC GTest::gtest INTERFACE_INCLUDE_DIRECTORIES)

set(_Target ${OpsTestUt_NamePrefix}_Utest)
add_library(${_Target} INTERFACE)
target_include_directories(${_Target} INTERFACE inc ${_GTEST_INC})
