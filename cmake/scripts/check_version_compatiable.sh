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

set -e

ASCEND_CANN_PACKAGE_PATH=$1
PACKAGE_NAME=$2
CURRENT_VERSION_INFO_FILE=$3
CANN_VERSION_INFO_FILE=${ASCEND_CANN_PACKAGE_PATH}/${PACKAGE_NAME}/version.info

function main()
{
    if [ ! -f "${CURRENT_VERSION_INFO_FILE}" ];then
        echo "Error: ${CURRENT_VERSION_INFO_FILE} does not exist."
        exit 1
    fi

    if [ ! -f "${CANN_VERSION_INFO_FILE}" ];then
        echo "Error: ${CANN_VERSION_INFO_FILE} does not exist, please check whether the cann package is installed."
        exit 1
    fi

    cann_version=$(grep -w "Version"  ${CANN_VERSION_INFO_FILE} | cut -d"=" -f2)
    local_version=$(grep -w "Version"  ${CURRENT_VERSION_INFO_FILE} | cut -d"=" -f2)

    _cann_version=$(echo ${cann_version} | cut -d'.' -f1-4)
    _local_version=$(echo ${local_version} | cut -d'.' -f1-4)

    if [ "$_cann_version" != "$_local_version" ]; then
        echo "Error: The version number of the current code is ${local_version}, and the version number of the cann package used is ${cann_version}. Please install version ${local_version} of the cann package."
        exit 1
    fi

    echo "${cann_version}"
}

main
