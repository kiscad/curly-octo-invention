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

# FA/FAG 算子的 Kernel 均包含较多的 TilingKey, 在编译态、执行态均区分是否只执行FA/FAG, 以便提高编译执行效率;
# Host 侧各 Target 暂不区分 FA/FAG 以便于用例实现.
set(_TESTS_UT_OPS_TEST_FAS OFF)  # 对应 flash_attention_score 算子
set(_TESTS_UT_OPS_TEST_FAG OFF)  # 对应 flash_attention_score_grad 算子
if ("ALL" IN_LIST TESTS_UT_OPS_TEST OR "all" IN_LIST TESTS_UT_OPS_TEST OR "flash_attention" IN_LIST TESTS_UT_OPS_TEST)
    set(_TESTS_UT_OPS_TEST_FAS ON)
    set(_TESTS_UT_OPS_TEST_FAG ON)
endif ()
if ("flash_attention_score" IN_LIST TESTS_UT_OPS_TEST)
    set(_TESTS_UT_OPS_TEST_FAS ON)
endif ()
if ("flash_attention_score_grad" IN_LIST TESTS_UT_OPS_TEST)
    set(_TESTS_UT_OPS_TEST_FAG ON)
endif ()

set(_FA_OpApiSourcesExt
        # FAS
        ${OPS_ADV_DIR}/src/transformer/flash_attention_score/ophost/flash_attention_score.cpp
        ${OPS_ADV_DIR}/src/transformer/flash_attention_score/ophost/aclnn_flash_attention_score.cpp
        # FAG
        ${OPS_ADV_DIR}/src/transformer/flash_attention_score_grad/ophost/flash_attention_score_grad.cpp
        ${OPS_ADV_DIR}/src/transformer/flash_attention_score_grad/ophost/aclnn_flash_attention_score_grad.cpp
)

set(_FA_OpProtoSourcesExt
        # FAS
        ${OPS_ADV_DIR}/src/transformer/flash_attention_score/ophost/flash_attention_score_proto.cpp
        # FAG
        ${OPS_ADV_DIR}/src/transformer/flash_attention_score_grad/ophost/flash_attention_score_grad_proto.cpp
)

set(_FA_OpTilingSourcesExt)
file(GLOB _Src1 "${OPS_ADV_DIR}/src/transformer/flash_attention_score/ophost/flash_attention_score_tiling*.cc")
file(GLOB _Src2 "${OPS_ADV_DIR}/src/transformer/flash_attention_score/ophost/flash_attention_score_tiling*.cpp")
file(GLOB _Src3 "${OPS_ADV_DIR}/src/transformer/flash_attention_score_grad/ophost/flash_attention_score_grad_tiling*.cc")
file(GLOB _Src4 "${OPS_ADV_DIR}/src/transformer/flash_attention_score_grad/ophost/flash_attention_score_grad_tiling*.cpp")
list(APPEND _FA_OpTilingSourcesExt ${_Src1} ${_Src2} ${_Src3} ${_Src4})

set(_FA_OpTilingPrivateIncludesExt
        ${OPS_ADV_DIR}/src/transformer/flash_attention_score/regbase/op_kernel
        ${OPS_ADV_DIR}/src/transformer/flash_attention_score_grad/regbase/op_kernel
)

file(GLOB _FAG_OpKernelTilingDataDefH_def "${OPS_ADV_DIR}/src/transformer/flash_attention_score_grad/ophost/flash_attention_score_grad_tiling*_def.h")
set(_FA_OpKernelTilingDataDefH
        # 公共
        ${OPS_ADV_DIR}/src/utils/inc/tiling/data_copy_transpose_tiling_def.h
        # FAS
        ${OPS_ADV_DIR}/src/transformer/flash_attention_score/ophost/flash_attention_score_tiling.h
        # FAG
        ${OPS_ADV_DIR}/src/transformer/flash_attention_score_grad/ophost/flash_attention_score_grad_tiling.h
        ${OPS_ADV_DIR}/src/transformer/flash_attention_score_grad/ophost/flash_attention_score_grad_tiling_common.h
        ${_FAG_OpKernelTilingDataDefH_def}
)

set(_FA_OpKernelSourcesExt)

set(_FA_OpKernelPrivateIncludesExt
        ${OPS_ADV_DIR}/src/utils/inc/kernel
)

set(_FA_OpKernelPrivateCompileDefinitionsExt
        KernelCtrlParam flash_attention_score,flash_attention_score_grad fp16 ORIG_DTYPE_QUERY=DT_FLOAT16 DTYPE_DQ=half       KFC_L1_RESERVER_SIZE=0
        KernelCtrlParam flash_attention_score,flash_attention_score_grad bf16 ORIG_DTYPE_QUERY=DT_BF16    DTYPE_DQ=bfloat16_t KFC_L1_RESERVER_SIZE=0
        KernelCtrlParam flash_attention_score,flash_attention_score_grad fp32 ORIG_DTYPE_QUERY=DT_FLOAT   DTYPE_DQ=float      KFC_L1_RESERVER_SIZE=0
)
set(_FA_UTestCommonPrivateIncludeExt
        ${OPS_ADV_DIR}/src/transformer/flash_attention_score/ophost
        ${OPS_ADV_DIR}/src/transformer/flash_attention_score_grad/ophost
)
set(_FA_UTestCommonPrivateLinkLibrariesExt
        ops_utils_tiling_headers        # 用于 FAG 指定模板优先级相关实现
        ${UTest_NamePrefix}_OpTiling    # 用于 FAG 指定模板优先级相关实现
        error_manager                   # 用于 FAG 指定模板优先级相关实现
)

set(_FA_UTestSourcesExtForce)
file(GLOB_RECURSE _Src1 "${CMAKE_CURRENT_SOURCE_DIR}/utest/ts_fa/*.cc")
file(GLOB_RECURSE _Src2 "${CMAKE_CURRENT_SOURCE_DIR}/utest/ts_fa/*.cpp")
list(APPEND _FA_UTestSourcesExtForce ${_Src1} ${_Src2})

set(_FA_UTestAclnnSourcesExtForce)
file(GLOB_RECURSE _Src1 "${CMAKE_CURRENT_SOURCE_DIR}/utest_aclnn/ts_fa/*.cc")
file(GLOB_RECURSE _Src2 "${CMAKE_CURRENT_SOURCE_DIR}/utest_aclnn/ts_fa/*.cpp")
list(APPEND _FA_UTestAclnnSourcesExtForce ${_Src1} ${_Src2})

set(_FA_UTestCompileDefinitions)

if (_TESTS_UT_OPS_TEST_FAS)
    list(APPEND _FA_OpKernelSourcesExt
            ${OPS_ADV_DIR}/src/transformer/flash_attention_score/flash_attention_score.cpp
    )

    file(GLOB_RECURSE _Src1 "${CMAKE_CURRENT_SOURCE_DIR}/utest/ts_fas/*.cc")
    file(GLOB_RECURSE _Src2 "${CMAKE_CURRENT_SOURCE_DIR}/utest/ts_fas/*.cpp")
    list(APPEND _FA_UTestSourcesExtForce ${_Src1} ${_Src2})

    file(GLOB_RECURSE _Src1 "${CMAKE_CURRENT_SOURCE_DIR}/utest_aclnn/ts_fas/*.cc")
    file(GLOB_RECURSE _Src2 "${CMAKE_CURRENT_SOURCE_DIR}/utest_aclnn/ts_fas/*.cpp")
    list(APPEND _FA_UTestAclnnSourcesExtForce ${_Src1} ${_Src2})

    list(APPEND _FA_UTestCompileDefinitions TESTS_UT_OPS_TEST_FAS)
endif ()

if (_TESTS_UT_OPS_TEST_FAG)
    list(APPEND _FA_OpKernelSourcesExt
            ${OPS_ADV_DIR}/src/transformer/flash_attention_score_grad/flash_attention_score_grad.cpp
    )

    file(GLOB_RECURSE _Src1 "${CMAKE_CURRENT_SOURCE_DIR}/utest/ts_fag/*.cc")
    file(GLOB_RECURSE _Src2 "${CMAKE_CURRENT_SOURCE_DIR}/utest/ts_fag/*.cpp")
    list(APPEND _FA_UTestSourcesExtForce ${_Src1} ${_Src2})

    file(GLOB_RECURSE _Src1 "${CMAKE_CURRENT_SOURCE_DIR}/utest_aclnn/ts_fag/*.cc")
    file(GLOB_RECURSE _Src2 "${CMAKE_CURRENT_SOURCE_DIR}/utest_aclnn/ts_fag/*.cpp")
    list(APPEND _FA_UTestAclnnSourcesExtForce ${_Src1} ${_Src2})

    list(APPEND _FA_UTestCompileDefinitions TESTS_UT_OPS_TEST_FAG)
endif ()

OpsTest_Level2_AddOp(
        SUB_SYSTEM                                transformer
        BRIEF                                     Fa
        SNAKE                                     flash_attention
        OPAPI_SOURCES_EXT                         ${_FA_OpApiSourcesExt}
        PROTO_SOURCES_EXT                         ${_FA_OpProtoSourcesExt}
        TILING_SOURCES_EXT                        ${_FA_OpTilingSourcesExt}
        TILING_PRIVATE_INCLUDES_EXT               ${_FA_OpTilingPrivateIncludesExt}
        KERNEL_SOURCES_EXT                        ${_FA_OpKernelSourcesExt}
        KERNEL_TILING_DATA_DEF_H                  ${_FA_OpKernelTilingDataDefH}
        KERNEL_PRIVATE_INCLUDES_EXT               ${_FA_OpKernelPrivateIncludesExt}
        KERNEL_PRIVATE_COMPILE_DEFINITIONS_EXT    ${_FA_OpKernelPrivateCompileDefinitionsExt}
        UTEST_COMMON_PRIVATE_INCLUDES_EXT         ${_FA_UTestCommonPrivateIncludeExt}
        UTEST_COMMON_PRIVATE_LINK_LIBRARIES_EXT   ${_FA_UTestCommonPrivateLinkLibrariesExt}
        UTEST_COMMON_PRIVATE_COMPILE_DEFINITIONS  ${_FA_UTestCompileDefinitions}
        UTEST_SOURCES_EXT                         ${_FA_UTestSourcesExtForce}
        UTEST_SOURCES_EXT_FORCE                   ON
        UTEST_PRIVATE_COMPILE_DEFINITIONS         ${_FA_UTestCompileDefinitions}
        UTEST_ACLNN_SOURCES_EXT                   ${_FA_UTestAclnnSourcesExtForce}
        UTEST_ACLNN_SOURCES_EXT_FORCE             ON
        UTEST_ACLNN_PRIVATE_COMPILE_DEFINITIONS   ${_FA_UTestCompileDefinitions}
)
