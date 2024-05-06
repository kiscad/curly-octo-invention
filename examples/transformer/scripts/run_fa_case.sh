#!/bin/bash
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

CURRENT_DIR=$(dirname $(readlink -f ${BASH_SOURCE[0]}))

# 根据cmake传进来的算子名参数 区分是fa的还是fag的
case_name=$1
test_program=$2

echo "=========================================== Run $case_name ===================================="
echo "=========================================== Generate input data ======================================"
python3 ${CURRENT_DIR}/fa_generate_data.py $case_name

echo "=========================================== Excute ${test_program} sample start ================="
# execute test program
${test_program}
if [ $? -ne 0 ];then
    echo "Error: Excute ${test_program} failed."
    exit 1
fi
echo "=========================================== Excute ${test_program} sample end ==================="

echo "=========================================== Show sample result start ================================="
python3 ${CURRENT_DIR}/fa_print_result.py $case_name
echo "=========================================== Show sample result end ==================================="
rm -rf *.bin
echo "=========================================== Run $case_name success =============================="
exit 0
