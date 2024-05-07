# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

########################################################################################################################
# 预定义变量
########################################################################################################################

# 产品类型
set(ASCEND_PRODUCT_TYPE ascend910B1)

# 目标公共前缀
set(OpsTestUt_NamePrefix AsdcOpTestUt)     # Operator Test Unit Test

# 路径配置
get_filename_component(OPS_TEST_DIR "${CMAKE_CURRENT_SOURCE_DIR}" REALPATH)

########################################################################################################################
# 算子编译流程
########################################################################################################################

# 编译配置
include(cmake/conf.cmake)

# 编译函数
include(cmake/intf.cmake)
include(cmake/func.cmake)

# 执行编译
add_subdirectory(src)
add_subdirectory(utils)
add_subdirectory(utest)
add_subdirectory(stubs)


########################################################################################################################
# 框架公共处理
#    添加/修改算子 UT/Launch 时, 以下代码一般不需修改;
########################################################################################################################
OpsTestUt_AddLaunch()
