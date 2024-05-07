#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2024 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

import numpy as np
import sys

case_name = sys.argv[1]
if case_name == 'test_flash_attention_score' or case_name == 'test_flash_attention_varLen_score':
    softmaxMax = np.fromfile('softmaxMax.bin', dtype=np.float32)
    print('softmaxMax: ', softmaxMax)

    softmaxSum = np.fromfile('softmaxSum.bin', dtype=np.float32)
    print('softmaxSum: ', softmaxSum)

    attentionOut = np.fromfile('attentionOut.bin', dtype=np.float16)
    print('attentionOut: ', attentionOut)

else:
    dq = np.fromfile('dq.bin', dtype=np.float16)
    print('dq: ', dq)

    dk = np.fromfile('dk.bin', dtype=np.float16)
    print('dk: ', dk)

    dv = np.fromfile('dv.bin', dtype=np.float16)
    print('dv: ', dv)
