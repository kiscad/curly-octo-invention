# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

add_ops_compile_options(
        OP_NAME NsaCompressAttentionInfer
        OPTIONS --cce-auto-sync=off
                -Wno-deprecated-declarations
                -Werror
                -fpermissive
)

target_sources(op_host_aclnnExc PRIVATE
        nsa_compress_attention_infer_def.cpp
)

target_sources(opapi PRIVATE
        aclnn_nsa_compress_attention_infer.cpp
        nsa_compress_attention_infer.cpp
)

if (NOT BUILD_OPEN_PROJECT)
    target_sources(aclnn_ops_train PRIVATE
        aclnn_nsa_compress_attention_infer.cpp
        nsa_compress_attention_infer.cpp
    )

    target_sources(aclnn_ops_infer PRIVATE
        aclnn_nsa_compress_attention_infer.cpp
        nsa_compress_attention_infer.cpp
    )
endif ()

target_sources(optiling PRIVATE
        nsa_compress_attention_infer_tiling.cpp
)

target_sources(opsproto PRIVATE
        nsa_compress_attention_infer_proto.cpp
)

file(GLOB _NsaCompressAttentionInfer_Aclnn_header "${CMAKE_CURRENT_SOURCE_DIR}/aclnn_*.h")

install(FILES ${_NsaCompressAttentionInfer_Aclnn_header}
        DESTINATION ${ACLNN_INC_INSTALL_DIR} OPTIONAL
)