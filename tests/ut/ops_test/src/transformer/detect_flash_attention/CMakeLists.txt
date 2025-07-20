# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

########################################################################################################################
# 调用编译方法, 生成对应编译目标
########################################################################################################################

# 用于压测(Detect)专用 DetectFAS/DetectFAG
# 下文使用 DetectFAS 代指压测专用正向FAS, DetectFAG 代指压测专用反向FAG, DetectFA 前缀开头指压测专用正反向FA

# DetectFAS/DetectFAG 算子的 Kernel 均包含较多的 TilingKey, 在编译态、执行态均区分是否只执行 DetectFAS/DetectFAG, 以便提高编译执行效率;
# Host 侧各 Target 暂不区分 DetectFAS/DetectFAG 以便于用例实现.
set(_TESTS_UT_OPS_TEST_DETECT_FAS OFF)  # 对应 detect_flash_attention_score 算子
set(_TESTS_UT_OPS_TEST_DETECT_FAG OFF)  # 对应 detect_flash_attention_score_grad 算子
if ("ALL" IN_LIST TESTS_UT_OPS_TEST OR "all" IN_LIST TESTS_UT_OPS_TEST OR "detect_flash_attention" IN_LIST TESTS_UT_OPS_TEST)
    set(_TESTS_UT_OPS_TEST_DETECT_FAS ON)
    set(_TESTS_UT_OPS_TEST_DETECT_FAG ON)
endif ()
if ("detect_flash_attention_score" IN_LIST TESTS_UT_OPS_TEST)
    set(_TESTS_UT_OPS_TEST_DETECT_FAS ON)
endif ()
if ("detect_flash_attention_score_grad" IN_LIST TESTS_UT_OPS_TEST)
    set(_TESTS_UT_OPS_TEST_DETECT_FAG ON)
endif ()

set(_DETECT_FA_OpApiSourcesExt
        # DetectFAS
        ${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score/ophost/detect_flash_attention_score.cpp
        ${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score/ophost/aclnn_detect_flash_attention_score.cpp
        # DetectFAG
        ${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score_grad/ophost/detect_flash_attention_score_grad.cpp
        ${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score_grad/ophost/aclnn_detect_flash_attention_score_grad.cpp
)

set(_DETECT_FA_OpProtoSourcesExt
        # DetectFAS
        ${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score/ophost/detect_flash_attention_score_proto.cpp
        # DetectFAG
        ${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score_grad/ophost/detect_flash_attention_score_grad_proto.cpp
)

set(_DETECT_FA_OpTilingSourcesExt)
file(GLOB _Src1 "${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score/ophost/detect_flash_attention_score_tiling*.cc")
file(GLOB _Src2 "${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score/ophost/detect_flash_attention_score_tiling*.cpp")
file(GLOB _Src3 "${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score_grad/ophost/detect_flash_attention_score_grad_tiling*.cc")
file(GLOB _Src4 "${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score_grad/ophost/detect_flash_attention_score_grad_tiling*.cpp")
list(APPEND _DETECT_FA_OpTilingSourcesExt ${_Src1} ${_Src2} ${_Src3} ${_Src4})

set(_DETECT_FA_OpTilingPrivateIncludesExt
        ${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score_grad/ophost
)

file(GLOB _DETECT_FAG_OpKernelTilingDataDefH_def "${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score_grad/ophost/detect_flash_attention_score_grad_tiling*_def.h")
set(_DETECT_FA_OpKernelTilingDataDefH
        # 公共
        ${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score_grad/ophost/detect_flash_attention_tiling_data_copy_transpose_def.h
        # DetectFAS
        ${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score/ophost/detect_flash_attention_score_tiling.h
        # DetectFAG
        ${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score_grad/ophost/detect_flash_attention_score_grad_tiling.h
        ${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score_grad/ophost/detect_flash_attention_score_grad_tiling_common.h
        ${_DETECT_FAG_OpKernelTilingDataDefH_def}
)

set(_DETECT_FA_OpKernelSourcesExt)

set(_DETECT_FA_OpKernelPrivateIncludesExt
        ${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score
)

set(_DETECT_FA_OpKernelPrivateCompileDefinitionsExt
        KernelCtrlParam detect_flash_attention_score,detect_flash_attention_score_grad fp16 ORIG_DTYPE_QUERY=DT_FLOAT16 DTYPE_DQ=half
        KernelCtrlParam detect_flash_attention_score,detect_flash_attention_score_grad bf16 ORIG_DTYPE_QUERY=DT_BF16    DTYPE_DQ=bfloat16_t
        KernelCtrlParam detect_flash_attention_score,detect_flash_attention_score_grad fp32 ORIG_DTYPE_QUERY=DT_FLOAT   DTYPE_DQ=float
)

set(_DETECT_FA_UTestCommonPrivateIncludeExt
        ${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score/ophost/
        ${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score_grad/ophost/
)
set(_DETECT_FA_UTestCommonPrivateLinkLibrariesExt
        ops_utils_tiling_headers        # 用于 DetectFAG 指定模板优先级相关实现
        ${UTest_NamePrefix}_OpTiling    # 用于 DetectFAG 指定模板优先级相关实现
        error_manager                   # 用于 DetectFAG 指定模板优先级相关实现
)

set(_DETECT_FA_UTestSourcesExtForce)
file(GLOB_RECURSE _Src1 "${CMAKE_CURRENT_SOURCE_DIR}/utest/ts_fa/*.cc")
file(GLOB_RECURSE _Src2 "${CMAKE_CURRENT_SOURCE_DIR}/utest/ts_fa/*.cpp")
list(APPEND _DETECT_FA_UTestSourcesExtForce ${_Src1} ${_Src2})

set(_DETECT_FA_UTestAclnnSourcesExtForce)
file(GLOB_RECURSE _Src1 "${CMAKE_CURRENT_SOURCE_DIR}/utest_aclnn/ts_fa/*.cc")
file(GLOB_RECURSE _Src2 "${CMAKE_CURRENT_SOURCE_DIR}/utest_aclnn/ts_fa/*.cpp")
list(APPEND _DETECT_FA_UTestAclnnSourcesExtForce ${_Src1} ${_Src2})

set(_DETECT_FA_UTestCompileDefinitions)

if (_TESTS_UT_OPS_TEST_DETECT_FAS)
    list(APPEND _DETECT_FA_OpKernelSourcesExt
            ${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score/detect_flash_attention_score.cpp
    )

    file(GLOB_RECURSE _Src1 "${CMAKE_CURRENT_SOURCE_DIR}/utest/ts_fas/*.cc")
    file(GLOB_RECURSE _Src2 "${CMAKE_CURRENT_SOURCE_DIR}/utest/ts_fas/*.cpp")
    list(APPEND _DETECT_FA_UTestSourcesExtForce ${_Src1} ${_Src2})

    file(GLOB_RECURSE _Src1 "${CMAKE_CURRENT_SOURCE_DIR}/utest_aclnn/ts_fas/*.cc")
    file(GLOB_RECURSE _Src2 "${CMAKE_CURRENT_SOURCE_DIR}/utest_aclnn/ts_fas/*.cpp")
    list(APPEND _DETECT_FA_UTestAclnnSourcesExtForce ${_Src1} ${_Src2})

    list(APPEND _DETECT_FA_UTestCompileDefinitions TESTS_UT_OPS_TEST_FAS)
endif ()

if (_TESTS_UT_OPS_TEST_DETECT_FAG)
    list(APPEND _DETECT_FA_OpKernelSourcesExt
            ${OPS_ADV_DIR}/src/transformer/detect_flash_attention_score_grad/detect_flash_attention_score_grad.cpp
    )

    file(GLOB_RECURSE _Src1 "${CMAKE_CURRENT_SOURCE_DIR}/utest/ts_fag/*.cc")
    file(GLOB_RECURSE _Src2 "${CMAKE_CURRENT_SOURCE_DIR}/utest/ts_fag/*.cpp")
    list(APPEND _DETECT_FA_UTestSourcesExtForce ${_Src1} ${_Src2})

    file(GLOB_RECURSE _Src1 "${CMAKE_CURRENT_SOURCE_DIR}/utest_aclnn/ts_fag/*.cc")
    file(GLOB_RECURSE _Src2 "${CMAKE_CURRENT_SOURCE_DIR}/utest_aclnn/ts_fag/*.cpp")
    list(APPEND _DETECT_FA_UTestAclnnSourcesExtForce ${_Src1} ${_Src2})

    list(APPEND _DETECT_FA_UTestCompileDefinitions TESTS_UT_OPS_TEST_FAG)
endif ()

OpsTest_Level2_AddOp(
        SUB_SYSTEM                                transformer
        BRIEF                                     DetectFa
        SNAKE                                     detect_flash_attention
        OPAPI_SOURCES_EXT                         ${_DETECT_FA_OpApiSourcesExt}
        PROTO_SOURCES_EXT                         ${_DETECT_FA_OpProtoSourcesExt}
        TILING_SOURCES_EXT                        ${_DETECT_FA_OpTilingSourcesExt}
        TILING_PRIVATE_INCLUDES_EXT               ${_DETECT_FA_OpTilingPrivateIncludesExt}
        KERNEL_SOURCES_EXT                        ${_DETECT_FA_OpKernelSourcesExt}
        KERNEL_TILING_DATA_DEF_H                  ${_DETECT_FA_OpKernelTilingDataDefH}
        KERNEL_PRIVATE_INCLUDES_EXT               ${_DETECT_FA_OpKernelPrivateIncludesExt}
        KERNEL_PRIVATE_COMPILE_DEFINITIONS_EXT    ${_DETECT_FA_OpKernelPrivateCompileDefinitionsExt}
        UTEST_COMMON_PRIVATE_INCLUDES_EXT         ${_DETECT_FA_UTestCommonPrivateIncludeExt}
        UTEST_COMMON_PRIVATE_LINK_LIBRARIES_EXT   ${_DETECT_FA_UTestCommonPrivateLinkLibrariesExt}
        UTEST_COMMON_PRIVATE_COMPILE_DEFINITIONS  ${_DETECT_FA_UTestCompileDefinitions}
        UTEST_SOURCES_EXT                         ${_DETECT_FA_UTestSourcesExtForce}
        UTEST_SOURCES_EXT_FORCE                   ON
        UTEST_PRIVATE_COMPILE_DEFINITIONS         ${_DETECT_FA_UTestCompileDefinitions}
        UTEST_ACLNN_SOURCES_EXT                   ${_DETECT_FA_UTestAclnnSourcesExtForce}
        UTEST_ACLNN_SOURCES_EXT_FORCE             ON
        UTEST_ACLNN_PRIVATE_COMPILE_DEFINITIONS   ${_DETECT_FA_UTestCompileDefinitions}
)
