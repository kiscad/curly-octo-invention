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

add_ops_compile_options(
        OP_NAME FlashAttentionScore
        OPTIONS --cce-auto-sync=off
)

target_sources(op_host_aclnnInner PRIVATE
        flash_attention_score_def.cpp
)

target_sources(opapi PRIVATE
        flash_attention_score.cpp
        aclnn_flash_attention_score.cpp
)
if (NOT BUILD_OPEN_PROJECT)
    target_sources(aclnn_ops_train PRIVATE
            flash_attention_score.cpp
            aclnn_flash_attention_score.cpp
    )

    target_sources(aclnn_ops_infer PRIVATE
            flash_attention_score.cpp
            aclnn_flash_attention_score.cpp
    )
endif ()

target_sources(optiling PRIVATE
        flash_attention_score_tiling.cpp
        flash_attention_score_tiling_common.cpp
        flash_attention_score_tiling_general.cpp
)

target_include_directories(optiling PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../../flash_attention_score_grad/ophost
)

target_sources(opsproto PRIVATE
        flash_attention_score_proto.cpp
)

install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/aclnn_flash_attention_score.h
        DESTINATION ${ACLNN_INC_INSTALL_DIR} OPTIONAL
)
