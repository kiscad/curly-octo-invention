#!/usr/bin/env python3
# coding: utf-8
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