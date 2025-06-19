# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

set(flash_attention_score_alias flash_attention)
set(flash_attention_score_grad_alias flash_attention)
set(detect_flash_attention_score_alias detect_flash_attention)
set(detect_flash_attention_score_grad_alias detect_flash_attention)
set(mla_prolog_alias mla_prolog)
set(mla_prolog_v2_alias mla_prolog_v2)
set(nsa_compress_with_cache_alias nsa_compress_with_cache)

set(_CLANG_NOT_SUPPORTED_OP_LIST
        ffn
        grouped_matmul
        grouped_matmul_swiglu_quant
        incre_flash_attention
        prompt_flash_attention
        fused_infer_attention_score
        detect_flash_attention
        mla_prolog
        mla_prolog_v2
)

OpsTestUt_AddSubdirectory(CLANG_NOT_SUPPORTED_OP_LIST ${_CLANG_NOT_SUPPORTED_OP_LIST})
