/**
 * Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_ffn_v3.cpp
 * \brief
 */

#include <string>
#include <vector>
#include <sys/stat.h>
#include "ffn_utils.h"
#include "acl/acl.h"
#include "aclnnop/aclnn_ffn.h"
#include "aclnnop/aclnn_ffn_v3.h"


namespace ffn_example {
std::vector<int64_t> yShape;

int PrepareFloat16Tensor(const std::string &testCase, const std::string &currentPath, FFNParams &params,
                         FFNDevAddr &addrs)
{
    int64_t bs = 64;
    int64_t h = 1024;
    int64_t n = 2048;

    std::vector<int64_t> xShape = {bs, h};
    std::string xFilePath = currentPath + testCase + "_x.bin";
    auto ret = CreateAclTensor(xFilePath, xShape, &addrs.x, aclDataType::ACL_FLOAT16, &params.x);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Prepare Tensor x failed\n"); return ret);

    std::vector<int64_t> weight1Shape = {h, n};
    std::string wegiht1FilePath = currentPath + testCase + "_weight1.bin";
    ret = CreateAclTensor(wegiht1FilePath, weight1Shape, &addrs.weight1, aclDataType::ACL_FLOAT16, &params.weight1);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Prepare Tensor weight1 failed\n"); return ret);

    std::vector<int64_t> weight2Shape = {n, h};
    std::string weight2FilePath = currentPath + testCase + "_weight2.bin";
    ret = CreateAclTensor(weight2FilePath, weight2Shape, &addrs.weight2, aclDataType::ACL_FLOAT16, &params.weight2);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Prepare Tensor weight2 failed\n"); return ret);

    std::vector<int64_t> bias1Shape = {n};
    std::string bias1FilePath = currentPath + testCase + "_bias1.bin";
    ret = CreateAclTensor(bias1FilePath, bias1Shape, &addrs.bias1, aclDataType::ACL_FLOAT16, &params.bias1);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Prepare Tensor bias1 failed\n"); return ret);

    yShape = {bs, h};
    std::vector<int16_t> yData(bs * h, 0);
    ret = CreateAclTensor(yData, yShape, &addrs.y, aclDataType::ACL_FLOAT16, &params.y);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Prepare Tensor y failed\n"); return ret);
    return ACL_SUCCESS;
}

int PrepareQuantTensor(const std::string &testCase, const std::string &currentPath, FFNParams &params,
                       FFNDevAddr &addrs)
{
    int64_t bs = 64;
    int64_t h = 1024;
    int64_t n = 2048;
    int64_t expertNum = 4;
    std::vector<int64_t> xShape = {bs, h};
    std::string xFilePath = currentPath + testCase + "_x.bin";
    auto ret = CreateAclTensor(xFilePath, xShape, &addrs.x, aclDataType::ACL_INT8, &params.x);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Prepare Tensor x failed\n"); return ret);

    std::vector<int64_t> weight1Shape = {expertNum, h, n};
    std::string wegiht1FilePath = currentPath + testCase + "_weight1.bin";
    ret = CreateAclTensor(wegiht1FilePath, weight1Shape, &addrs.weight1, aclDataType::ACL_INT8, &params.weight1);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Prepare Tensor weight1 failed\n"); return ret);

    std::vector<int64_t> weight2Shape = {expertNum, n, h};
    std::string weight2FilePath = currentPath + testCase + "_weight2.bin";
    ret = CreateAclTensor(weight2FilePath, weight2Shape, &addrs.weight2, aclDataType::ACL_INT8, &params.weight2);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Prepare Tensor weight2 failed\n"); return ret);

    std::vector<int64_t> expertShape = {expertNum};
    std::vector<int64_t> expertToken{16, 32, 48, 64}; // tokensIndexFlag is true
    ret = CreateAclTensor(expertToken, expertShape, &addrs.expertTokens, aclDataType::ACL_INT64,
                          &params.expertTokensTensor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Prepare Tensor expertTokens failed\n"); return ret);

    std::vector<int64_t> bias1Shape = {expertNum, n};
    std::string bias1FilePath = currentPath + testCase + "_bias1.bin";
    ret = CreateAclTensor(bias1FilePath, bias1Shape, &addrs.bias1, aclDataType::ACL_INT32, &params.bias1);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Prepare Tensor bias1 failed\n"); return ret);

    std::vector<int64_t> scaleShape = {expertNum};
    std::string scaleFilePath = currentPath + testCase + "_scale.bin";
    ret = CreateAclTensor(scaleFilePath, scaleShape, &addrs.scale, aclDataType::ACL_FLOAT, &params.scale);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Prepare Tensor scale failed\n"); return ret);

    std::vector<int64_t> offsetShape = {expertNum};
    std::string offsetFilePath = currentPath + testCase + "_offset.bin";
    ret = CreateAclTensor(offsetFilePath, offsetShape, &addrs.offset, aclDataType::ACL_FLOAT, &params.offset);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Prepare Tensor offset failed\n"); return ret);

    std::vector<int64_t> deqScale1Shape = {expertNum, n};
    std::string deqScale1FilePath = currentPath + testCase + "_deq_scale1.bin";
    ret =
        CreateAclTensor(deqScale1FilePath, deqScale1Shape, &addrs.deqScale1, aclDataType::ACL_FLOAT, &params.deqScale1);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Prepare Tensor deqScale1 failed\n"); return ret);

    std::vector<int64_t> deqScale2Shape = {expertNum, h};
    std::string deqScale2FilePath = currentPath + testCase + "_deq_scale2.bin";
    ret =
        CreateAclTensor(deqScale2FilePath, deqScale2Shape, &addrs.deqScale2, aclDataType::ACL_FLOAT, &params.deqScale2);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Prepare Tensor deqScale2 failed\n"); return ret);

    yShape = {bs, h};
    std::vector<int16_t> yData(bs * h, 0);
    ret = CreateAclTensor(yData, yShape, &addrs.y, aclDataType::ACL_FLOAT16, &params.y);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Prepare Tensor y failed\n"); return ret);
    return ACL_SUCCESS;
}
} // namespace ffn_example
using namespace ffn_example;

int main(int argc, char **argv)
{
    if (argv == nullptr || argc < 2) { // 2: exeFile and testCase
        LOG_PRINT("Number of nput parameter error, except >= 2 but got %d inputs.\n", argc);
        return 0;
    }

    std::string exeFile(argv[0]);
    std::string currentPath = std::string(exeFile.substr(0, exeFile.rfind('/')) + "/");
    std::string testCase(argv[1]);
    bool quantCase = testCase.find("quant_token_index_flag") != std::string::npos;
    // 1. （固定写法）device/context/stream初始化，参考AscendCL对外接口列表
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtContext context;
    aclrtStream stream;
    auto ret = Init(deviceId, &context, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    // 如果需要修改shape值，需要同步修改../scripts/ffn_generate_data.py中 test_ffn_v3 分支下生成
    // 对应的shape值，并重新gen data，再执行
    const char *activation = "relu";
    int64_t innerPrecise = 1;
    bool tokensIndexFlag = false;
    FFNParams params;
    FFNDevAddr addrs;
    if (quantCase) {
        ret = PrepareQuantTensor(testCase, currentPath, params, addrs);
        tokensIndexFlag = true;
    } else {
        ret = PrepareFloat16Tensor(testCase, currentPath, params, addrs);
        innerPrecise = 0;
    }
    CHECK_RET(ret == ACL_SUCCESS, FreeResource(params, addrs, deviceId, &context, &stream); return ret);

    uint64_t workspaceSize = 0;
    // 3. 调用CANN算子库API，需要修改为具体的Api名称
    aclOpExecutor *executor;
    // 调用aclnnFFNV3第一段接口
    ret = aclnnFFNV3GetWorkspaceSize(params.x, params.weight1, params.weight2, params.expertTokensTensor, params.bias1,
                                     params.bias2, params.scale, params.offset, params.deqScale1, params.deqScale2,
                                     params.antiquantScale1, params.antiquantScale2, params.antiquantOffset1,
                                     params.antiquantOffset2, activation, innerPrecise, tokensIndexFlag, params.y,
                                     &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFFNV3GetWorkspaceSize failed. ERROR: %d\n", ret);
              FreeResource(params, addrs, deviceId, &context, &stream); return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&addrs.workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
                  FreeResource(params, addrs, deviceId, &context, &stream); return ret);
    }

    // 调用aclnnFFNV3第二段接口
    ret = aclnnFFNV3(addrs.workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFFNV3 failed. ERROR: %d\n", ret);
              FreeResource(params, addrs, deviceId, &context, &stream); return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret);
              FreeResource(params, addrs, deviceId, &context, &stream); return ret);

    std::string outFile = testCase + "_y.bin";
    SaveOutResult<float>(outFile, yShape, &addrs.y);

    // 6. 释放aclTensor，需要根据具体API的接口定义修改; 释放device资源
    FreeResource(params, addrs, deviceId, &context, &stream);

    return 0;
}
