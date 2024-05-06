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

add_executable(test_flash_attention_score_grad
        test_flash_attention_score_grad.cpp
        )

target_compile_options(test_flash_attention_score_grad PRIVATE
        -std=c++11
        )

target_link_libraries(test_flash_attention_score_grad PRIVATE
        $<BUILD_INTERFACE:intf_pub>
        -lopapi
        -lascendcl
        -lnnopbase
        )

add_execute_example(
        TARGET_NAME test_flash_attention_score_grad
        SCRIPT ${EXAMPLES_TRANSFORMER_SCRIPTS}/run_fa_case.sh
        TEST_CASE fag_case
)

add_executable(test_flash_attention_unpadding_score_grad
        test_flash_attention_unpadding_score_grad.cpp
        )

target_compile_options(test_flash_attention_unpadding_score_grad PRIVATE
        -std=c++11
        )

target_link_libraries(test_flash_attention_unpadding_score_grad PRIVATE
        $<BUILD_INTERFACE:intf_pub>
        -lopapi
        -lascendcl
        -lnnopbase
        )

add_execute_example(
        TARGET_NAME test_flash_attention_unpadding_score_grad
        SCRIPT ${EXAMPLES_TRANSFORMER_SCRIPTS}/run_fa_case.sh
        TEST_CASE fag_varlen_case
)

install(TARGETS test_flash_attention_score_grad test_flash_attention_unpadding_score_grad
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib
        RUNTIME DESTINATION bin
        OPTIONAL
        )