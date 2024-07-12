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

if __name__ == '__main__':
    case_name = sys.argv[1]
    print_head = "====================== Show sample " + case_name + " result start ================="
    y = "no output"
    if case_name == 'test_ffn':
        y = np.fromfile("ffn_output_y.bin", dtype=np.float16)
    elif case_name == 'test_ffn_v2':
        y = np.fromfile("ffn_v2_output_y.bin", dtype=np.float16)
    elif case_name == 'test_ffn_v3':
        y = np.fromfile("ffn_v3_output_y.bin", dtype=np.float16)
    else:
        raise RuntimeError(f"Invalid case name:", case_name)
    print(f"{case_name} output: ", y)
