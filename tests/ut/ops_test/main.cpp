/**
 * Copyright (c) 2023-2024 Huawei Technologies Co., Ltd.
 *
 * ascendc_ops is licensed under Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *
 * http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See the Mulan PSL v2 for more details.
 */

/*!
 * \file main.cpp
 * \brief 本文件作为 GTest 用例 main 桩文件, 一般不需修改任何内容.
 */

#include <gtest/gtest.h>
#include "tests/utils/platform.h"

using Platform = ascendc::op::test::utils::Platform;

int main(int argc, char **argv)
{
    /**
     * 加载 Tiling.so
     * 注意必须加载 liboptiling.so, 因为 liboptiling.so 加载时框架才会执行算子处理函数注册.
     */
    Platform platform;
    Platform::SetGlobalPlatform(&platform);
    if (!platform.InitArgsInfo(argc, argv)) {
        return 1;
    }
    if (!platform.LoadTilingSo("libAsdcOpTestUt_Tiling.so")) {
        return 2;
    }

    testing::InitGoogleTest(&argc, argv);
    int ret = RUN_ALL_TESTS();

    (void)platform.UnLoadTilingSo();
    return ret;
}
