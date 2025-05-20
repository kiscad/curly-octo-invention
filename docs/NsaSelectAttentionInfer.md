声明：本文使用[Creative Commons License version 4.0](https://creativecommons.org/licenses/by/4.0/legalcode)许可协议，转载、引用或修改等操作请遵循此许可协议。

# NsaSelectAttentionInfer

## 支持的产品型号

- Atlas A2 训练系列产品/Atlas 800I A2 推理产品/A200I A2 Box 异构组件
- Atlas A3 训练系列产品/Atlas A3 推理系列产品

产品形态详细说明请参见[昇腾产品形态说明](https://www.hiascend.com/document/redirect/CannCommunityProductForm)。


## 功能说明

-   **算子功能**：Native Sparse Attention推理过程中，Selected Attention的计算。

-   **计算公式**：

    self-attention（自注意力）利用输入样本自身的关系构建了一种注意力模型。其原理是假设有一个长度为$n$的输入样本序列$x$，$x$的每个元素都是一个$d$维向量，可以将每个$d$维向量看作一个token embedding，将这样一条序列经过3个权重矩阵变换得到3个维度为$n*d$的矩阵。

    Selected Attention的计算由topK索引取数与attention计算融合而成，外加paged attention取kvCache。首先，通过$topkIndices$索引从$key$中取出$key_topk$，从$value$中取出$value\_topk$，计算self_attention公式如下：

    $$ 
      Attention(query,key,value)=Softmax(\frac{query · key\_topk^T}{\sqrt{d}})value\_topk
    $$
    其中$query$和$key_topk^T$的乘积代表输入$x$的注意力，为避免该值变得过大，通常除以$d$的开根号进行缩放，并对每行进行softmax归一化，与$value\_topk$相乘后得到一个$n*d$的矩阵。


## 算子执行接口

每个算子分为[两段式接口](common/两段式接口.md)，必须先调用“aclnnNsaSelectAttentionInferGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnNsaSelectAttentionInfer”接口执行计算。

* `aclnnStatus aclnnNsaSelectAttentionInferGetWorkspaceSize(const aclTensor *query, const aclTensor *key, const aclTensor *value, const aclTensor *topkIndices, const aclTensor *attenMaskOptional, const aclTensor *blockTableOptional, const aclIntArray *actualQSeqLenOptional, const aclIntArray *actualKvSeqLenOptional, char *layoutOptional, int64_t numHeads, int64_t numKeyValueHeads, int64_t selectBlockSize, int64_t selectBlockCount, int64_t pageBlockSize, double scaleValue, int64_t sparseMode, aclTensor *output, uint64_t *workspaceSize,aclOpExecutor **executor)`
* `aclnnStatus aclnnNsaSelectAttentionInfer(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)`

**说明**：

- 算子执行接口对外屏蔽了算子内部实现逻辑以及不同代际NPU的差异，且开发者无需编译算子，实现了算子的精简调用。
- 若开发者不使用算子执行接口的调用算子，也可以定义基于Ascend IR的算子描述文件，通过ATC工具编译获得算子om文件，然后加载模型文件执行算子，详细调用方法可参见《应用开发指南》的[单算子调用 > 单算子模型执行](https://hiascend.com/document/redirect/CannCommunityCppOpcall)章节。

### aclnnNsaSelectAttentionInferGetWorkspaceSize

- **参数说明：**
  - query（aclTensor \*，计算输入）：Device侧的aclTensor，attention结构的Query输入，[数据格式](common/数据格式.md)支持ND，数据类型支持FLOAT16、BFLOAT16，支持输入的维度是3/4维，不支持[非连续的Tensor](common/非连续的Tensor.md)。  

  - key（aclTensor \*，计算输入）：Device侧的aclTensor，attention结构的Key输入，[数据格式](common/数据格式.md)支持ND，数据类型支持FLOAT16、BFLOAT16，支持输入的维度是3/4维，不支持[非连续的Tensor](common/非连续的Tensor.md)。

  - value（aclTensor \*，计算输入）：Device侧的aclTensor，attention结构的Value输入，[数据格式](common/数据格式.md)支持ND，数据类型支持FLOAT16、BFLOAT16，支持输入的维度是3/4维，不支持[非连续的Tensor](common/非连续的Tensor.md)。

  - topkIndices （aclTensor \*，计算输入）：Device侧的aclTensor， NSA里的topK索引，[数据格式](common/数据格式.md)支持ND，数据类型支持INT32，支持输入的维度是3维，不支持[非连续的Tensor](common/非连续的Tensor.md)。

  - attenMask（aclTensor \*，计算输入）：Device侧的aclTensor，可选参数，表示attention掩码矩阵，[数据格式](common/数据格式.md)支持ND，如不使用该功能时可传入nullptr。**预留参数，暂未使用**。 

  - blockTableOptional（aclTensor \*，计算输入）：Device侧的aclTensor，可选参数，表示paged attention中KV存储使用的block映射表，数据类型支持INT32，支持输入的维度是2维，[数据格式](common/数据格式.md)支持ND，不支持[非连续的Tensor](common/非连续的Tensor.md)，当前算子只支持paged attention，该参数必须传入。
  
  - actualQSeqLenOptional（aclIntArray \*，计算输入）：Host侧的aclIntArray，可选参数，表示query的S轴实际长度，[数据格式](common/数据格式.md)支持ND，数据类型支持INT64，如不使用该功能时可传入nullptr。**预留参数，暂未使用**。

  - actualSelKvSeqLenOptional（aclIntArray \*，计算输入）：Host侧的aclIntArray，可选参数，表示经过压缩后的key和value的S轴实际长度，也即该算子处理的key和value的S轴实际长度，[数据格式](common/数据格式.md)支持ND，数据类型支持INT64，由于该算子当前只支持paged attention，因此该参数必须传入。
  
  - inputLayoutOptional（char \*，计算输入）：Host侧的字符指针，用于标识输入query、key、value的数据排布格式，当前支持BSH/BSND，当不传入该参数时，默认为“BSND”，分别对应query、key、value 3/4维。

    **说明：** 
    query的数据排布格式中，B即Batch，S即Seq-Length，N（Head-Num）表示多头数、D（Head-Dim）表示隐藏层最小的单元尺寸，且满足D=H/N。key和value的数据排布格式当前（paged attention）支持（blocknum, blocksize, H），（blocknum, blocksize, N, D），H（Head-Size）表示隐藏层的大小，H = N * D。
  
  - numHeads（int64\_t，计算输入 ）：Host侧的int64\_t，代表head个数，数据类型支持INT64。

  - numKeyValueHeads（int64\_t，计算输入 ）：Host侧的int64\_t，代表kvHead个数，数据类型支持INT64。

  - selectBlockSize（int64\_t，计算输入 ）：Host侧的int64\_t，代表select阶段的block大小，在计算importance score时使用，数据类型支持INT64。

  - selectBlockCount（int64\_t，计算输入 ）：Host侧的int64\_t，代表topK阶段需要保留的block数量，数据类型支持INT64。

  - pageBlockSize（int64\_t，计算输入 ）：Host侧的int64\_t，代表paged attention的block大小，在kv cache取数时使用，数据类型支持INT64。

  - scaleValue（double，计算输入）：Host侧的double，公式中d开根号的倒数，代表缩放系数，作为计算流中Muls的scalar值，数据类型支持DOUBLE。

  - sparseMode（int64\_t，计算输入）：Host侧的int64\_t，表示sparse的模式，控制有attentionMask输入时的稀疏计算。数据类型支持INT64，**预留参数，暂未使用**。

  - output（aclTensor \*，计算输出）：Device侧的aclTensor，attention的输出，[数据格式](common/数据格式.md)支持ND。数据类型支持FLOAT16、BFLOAT16。
  
  - workspaceSize（uint64\_t \*，出参）：返回用户需要在Device侧申请的workspace大小。

  - executor（aclOpExecutor \*\*，出参）：返回op执行器，包含了算子计算流程。

- **返回值：**

  返回aclnnStatus状态码，具体参见[aclnn返回码](common/aclnn返回码.md)。

  ```
  第一段接口完成入参校验，出现以下场景时报错：
  - 返回161001（ACLNN_ERR_PARAM_NULLPTR）：如果传入参数是必选输入，输出或者必选属性，且是空指针，则返回161001。
  - 返回161002（ACLNN_ERR_PARAM_INVALID）：query、key、value、topkIndices、attenMask、blockTableOptional、actualQSeqLenOptional、actualSelKvSeqLenOptional、output的数据类型和数据格式不在支持的范围内。
  - 返回361001（ACLNN_ERR_RUNTIME_ERROR）：API内存调用npu runtime的接口异常。
  ```

### aclnnNsaSelectAttentionInfer

-   **参数说明：**
    -   workspace（void\*，入参）：在Device侧申请的workspace内存地址。
    -   workspaceSize（uint64\_t，入参）：在Device侧申请的workspace大小，由第一段接口aclnnNsaSelectAttentionInferGetWorkspaceSize获取。
    -   executor（aclOpExecutor\*，入参）：op执行器，包含了算子计算流程。
    -   stream（aclrtStream，入参）：指定执行任务的AscendCL stream流。

-   **返回值：**

    返回aclnnStatus状态码，具体参见[aclnn返回码](common/aclnn返回码.md)。

## 约束说明

- 参数query中的N和numHeads值相等，key、value的N和numKeyValueHeads值相等，并且numHeads是numKeyValueHeads的倍数关系。
- 参数query中的D和key的D(H/numKeyValueHeads)值相等，value的D(H/numKeyValueHeads)和output的D值相等。
- query，key，value输入，功能使用限制如下：
  -   支持B轴小于等于3072；
  -   支持query的N轴与key/value的N轴（H/D）小于等于128；
  -   支持query的N轴与key/value的N轴（H/D）的比值（即GQA中的group大小）小于等于128，且能够被128整除；
  -   支持query与Key的D轴小于等于192；
  -   支持value的D轴小于等于128；
  -   支持query与Key的D轴大于等于value的D轴；
  -   支持query与Key的blockSize小于等于128且被16整除；
  -   仅支持query的S轴等于1。
  -   仅支持paged attention。
  -   仅支持key/value的S轴小于等于8192。
  -   仅支持selectBlockSize、pageBlockSize取值为16的整数倍。
  -   selectBlockCount上限满足selectBlockCount * selectBlockSize <= MaxKvSeqlen，MaxKvSeqlen = Max(actualSelKvSeqLenOptional)。

## 算子原型

```c++
REG_OP(NsaSelectAttentionInfer)
    .INPUT(query, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(key, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(value, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(topk_indices, TensorType({DT_INT32}))
    .OPTIONAL_INPUT(attentionMaskOptional, TensorType({DT_BOOL, DT_UINT8}))  
    .OPTIONAL_INPUT(blockTableOptional, TensorType({DT_INT32}))
    .OPTIONAL_INPUT(actualQSeqLenOptional, TensorType({DT_INT64}))  
    .OPTIONAL_INPUT(actualKvSeqLenOptional, TensorType({DT_INT64}))  
    .OPTIONAL_INPUT(topkMaskOptional, TensorType({DT_BOOL}))  
    .OPTIONAL_INPUT(actualKvSeqLenOptional, TensorType({DT_INT64}))
    .OUTPUT(output, TensorType({DT_FLOAT16, DT_BF16})) 
    .ATTR(layoutOptional, Str)   
    .ATTR(numHeads, Int, 1)  
    .ATTR(numKeyValueHeads, Int, 0)  
    .ATTR(selectBlockSize, Int, 0)
    .ATTR(selectBlockCount, Int, 0)
    .ATTR(pageBlockSize, Int, 0) 
    .ATTR(scaleValue, Float, 1.0)   
    .ATTR(sparseMode, Int, 0)  
    .OP_END_FACTORY_REG(NsaSelectAttentionInfer)
```
参数解释请参见**算子执行接口**。

## 调用示例

- PyTorch框架调用

  如果通过PyTorch单算子方式调用该融合算子，则需要参考PyTorch融合算子[torch_npu.npu_nsa_select_attention_infer](https://hiascend.com/document/redirect/PyTorchAPI)；如果用户定制了该融合算子，则需要参考《Ascend C算子开发》手册[适配PyTorch框架](https://hiascend.com/document/redirect/CannCommunityAscendCInvorkOnNetwork)。

- aclnn单算子调用方式

  通过aclnn单算子调用示例代码如下（以Atlas A2 训练系列产品/Atlas 800I A2 推理产品为例），仅供参考，具体编译和执行过程请参考[编译与运行样例](common/编译与运行样例.md)。

```c++
#include <iostream>
#include <cstdio>
#include <string>
#include <vector>
#include <fstream>
#include <sys/stat.h>
#include "acl/acl.h"
#include "aclnnop/aclnn_nsa_select_attention_infer.h"

#define CHECK_RET(cond, return_expr)                                                                                   \
    do {                                                                                                               \
        if (!(cond)) {                                                                                                 \
            return_expr;                                                                                               \
        }                                                                                                              \
    } while (0)

#define LOG_PRINT(message, ...)                                                                                        \
    do {                                                                                                               \
        printf(message, ##__VA_ARGS__);                                                                                \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

template <typename T> void SaveOutResult(std::string &fileName, std::vector<int64_t> &shape, void **deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<T> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), *deviceAddr,
                          size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    std::ofstream file(fileName, std::ios::binary);
    // 保存文件
    file.write(static_cast<char *>((void *)resultData.data()), size * sizeof(T));
    file.close();
}

int Init(int32_t deviceId, aclrtContext *context, aclrtStream *stream)
{
    // 固定写法，AscendCL初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); aclFinalize(); return ret);
    ret = aclrtCreateContext(context, deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateContext failed. ERROR: %d\n", ret); aclrtResetDevice(deviceId);
                                  aclFinalize(); return ret);
    ret = aclrtSetCurrentContext(*context);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetCurrentContext failed. ERROR: %d\n", ret);
                                  aclrtDestroyContext(context); aclrtResetDevice(deviceId); aclFinalize(); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret);
                                  aclrtDestroyContext(context); aclrtResetDevice(deviceId); aclFinalize(); return ret);
    return 0;
}

int ReadBinFileNNop(std::string &filePath, void *buffer, size_t bufferSize)
{
    struct stat sBuf;
    int fileStatus = stat(filePath.data(), &sBuf);
    CHECK_RET(fileStatus == ACL_SUCCESS, LOG_PRINT("Failed to get file %s\n", filePath.c_str()); return -1);

    std::ifstream file;
    file.open(filePath, std::ios::binary);
    CHECK_RET(file.is_open(), LOG_PRINT("Open file failed.\n"); return -1);

    file.seekg(0, file.end);
    uint64_t binFileBufferLen = file.tellg();
    CHECK_RET(binFileBufferLen > 0, std::cout << "File size is 0.\n"; file.close(); return -1);

    file.seekg(0, file.beg);
    file.read(static_cast<char *>(buffer), binFileBufferLen);
    file.close();
    return ACL_SUCCESS;
}

template <typename T>
int CreateAclTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape, void **deviceAddr,
                    aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int CreateAclTensor(std::string &filePath, const std::vector<int64_t> &shape, int typeSize, void **deviceAddr,
                    aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * typeSize;
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);

    // 调用aclrtMallocHost申请host侧内存
    void *binBufferHost = nullptr;
    ret = aclrtMallocHost(&binBufferHost, size);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMallocHost failed. ERROR: %d\n", ret); return ret);

    // 读取文件
    ret = ReadBinFileNNop(filePath, binBufferHost, size);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("ReadBinFileNNop failed. ERROR: %d\n", ret);
                                  (void)aclrtFreeHost(binBufferHost); return ret);

    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, binBufferHost, size, ACL_MEMCPY_HOST_TO_DEVICE);
    (void)aclrtFreeHost(binBufferHost);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // 计算连续tensor的strides
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // 调用aclCreateTensor接口创建aclTensor
    *tensor = aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND,
                              shape.data(), shape.size(), *deviceAddr);
    return 0;
}

void FreeResource(aclTensor *q, aclTensor *k, aclTensor *v, aclTensor *topKIndices, aclTensor *blockTableOptional,
    aclTensor *attentionOut,  void *qDeviceAddr, void *kDeviceAddr, void *vDeviceAddr, void *attentionOutDeviceAddr,
    void *topKIndicesDeviceAddr, void *blockTableDeviceAddr, uint64_t workspaceSize, void *workspaceAddr,
    int32_t deviceId, aclrtContext *context, aclrtStream *stream)
{
  // 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
  if (q != nullptr) {
      aclDestroyTensor(q);
  }
  if (k != nullptr) {
      aclDestroyTensor(k);
  }
  if (v != nullptr) {
      aclDestroyTensor(v);
  }
  if (attentionOut != nullptr) {
      aclDestroyTensor(attentionOut);
  }
  if (topKIndices != nullptr) {
      aclDestroyTensor(topKIndices);
  }
  if (blockTableOptional != nullptr) {
      aclDestroyTensor(blockTableOptional);
  }

  // 释放device资源
  if (qDeviceAddr != nullptr) {
      aclrtFree(qDeviceAddr);
  }
  if (kDeviceAddr != nullptr) {
      aclrtFree(kDeviceAddr);
  }
  if (vDeviceAddr != nullptr) {
      aclrtFree(vDeviceAddr);
  }
  if (attentionOutDeviceAddr != nullptr) {
      aclrtFree(attentionOutDeviceAddr);
  }
  if (topKIndicesDeviceAddr != nullptr) {
      aclrtFree(topKIndicesDeviceAddr);
  }
  if (blockTableDeviceAddr != nullptr) {
      aclrtFree(blockTableDeviceAddr);
  }
  if (workspaceSize > 0) {
      aclrtFree(workspaceAddr);
  }
  if (stream != nullptr) {
      aclrtDestroyStream(stream);
  }
  if (context != nullptr) {
      aclrtDestroyContext(context);
  }
  aclrtResetDevice(deviceId);
  aclFinalize();
}

int main(int argc, char **argv)
{
    // 1. （固定写法）device/context/stream初始化，参考AscendCL对外接口列表
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtContext context;
    aclrtStream stream;
    auto ret = Init(deviceId, &context, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // 2. 构造输入与输出，需要根据API的接口自定义构造
    // 如果需要修改shape值，需要同步修改../scripts/fa_generate_data.py中 test_nsa_select_attention_infer 分支下生成
    // query、key、value对应的shape值，并重新gen data，再执行
    int64_t batch = 1;
    int64_t s1 = 1;
    int64_t s2 = 256;
    int64_t d1 = 192;
    int64_t d2 = 128;
    int64_t g = 1;
    int64_t n2 = 1;
    int64_t blockSize = 128;
    int64_t selectBlockSize = 128;
    int64_t selectBlockCount = 2;
    int64_t numBlocks = 2;
    int64_t blockTableLength = 2;
    std::vector<int64_t> qShape = {batch, s1, n2 * g, d1};
    std::vector<int64_t> kShape = {numBlocks, blockSize, n2, d1};
    std::vector<int64_t> vShape = {numBlocks, blockSize, n2, d2};
    std::vector<int64_t> topKIndicesShape = {batch, n2, selectBlockCount};
    std::vector<int64_t> blockTableShape = {batch, blockTableLength};
    std::vector<int64_t> attentionOutShape = {batch, s1, n2 * g, d2};

    
    double scaleValue = 1.0;
    int64_t sparseMod = 0;
    char layOut[] = "BSND";

    void *qDeviceAddr = nullptr;
    void *kDeviceAddr = nullptr;
    void *vDeviceAddr = nullptr;
    void *topKIndicesDeviceAddr = nullptr;
    void *blockTableDeviceAddr = nullptr;
    void *attentionOutDeviceAddr = nullptr;

    aclTensor *q = nullptr;
    aclTensor *k = nullptr;
    aclTensor *v = nullptr;
    aclTensor *topKIndices = nullptr;
    aclTensor *attenMaskOptional = nullptr;
    aclTensor *blockTableOptional = nullptr;
    aclTensor *attentionOut = nullptr;

    std::vector<int64_t> actualSeqQLenVec = {1};
    std::vector<int64_t> actualSeqKvLenVec = {256};
    aclIntArray *actualSeqQLenOptional = aclCreateIntArray(actualSeqQLenVec.data(), actualSeqQLenVec.size());
    aclIntArray *actualSeqKvLenOptional = aclCreateIntArray(actualSeqKvLenVec.data(), actualSeqKvLenVec.size());//!!!这里得注意要改actualSeqKvLenVec是tensor还是intarray

    std::vector<uint16_t> attentionOutHostData(GetShapeSize(attentionOutShape), 0.0);

    uint64_t workspaceSize = 0;
    void *workspaceAddr = nullptr;

    if (argv == nullptr || argv[0] == nullptr) {
        LOG_PRINT("Environment error, Argv=%p, Argv[0]=%p", argv, argv == nullptr ? nullptr : argv[0]);
        return 0;
    }
    std::string exeFile(argv[0]);
    std::string currentPath = std::string(exeFile.substr(0, exeFile.rfind('/')) + "/");
    std::string qFilePath = currentPath + "query.bin";
    ret = CreateAclTensor(qFilePath, qShape, sizeof(uint16_t), &qDeviceAddr, aclDataType::ACL_FLOAT16, &q);
    CHECK_RET(ret == ACL_SUCCESS,
              FreeResource(q, k, v, topKIndices, blockTableOptional, attentionOut, qDeviceAddr, kDeviceAddr, vDeviceAddr,
                  attentionOutDeviceAddr, topKIndicesDeviceAddr, blockTableDeviceAddr, workspaceSize, workspaceAddr,
                  deviceId, &context, &stream);
              return ret);

    std::string kFilePath = currentPath + "key.bin";
    ret = CreateAclTensor(kFilePath, kShape, sizeof(uint16_t), &kDeviceAddr, aclDataType::ACL_FLOAT16, &k);
    CHECK_RET(ret == ACL_SUCCESS,
              FreeResource(q, k, v, topKIndices, blockTableOptional, attentionOut, qDeviceAddr, kDeviceAddr, vDeviceAddr,
                  attentionOutDeviceAddr, topKIndicesDeviceAddr, blockTableDeviceAddr, workspaceSize, workspaceAddr,
                  deviceId, &context, &stream);
              return ret);

    std::string vFilePath = currentPath + "value.bin";
    ret = CreateAclTensor(vFilePath, vShape, sizeof(uint16_t), &vDeviceAddr, aclDataType::ACL_FLOAT16, &v);
    CHECK_RET(ret == ACL_SUCCESS,
              FreeResource(q, k, v, topKIndices, blockTableOptional, attentionOut, qDeviceAddr, kDeviceAddr, vDeviceAddr,
                  attentionOutDeviceAddr, topKIndicesDeviceAddr, blockTableDeviceAddr, workspaceSize, workspaceAddr,
                  deviceId, &context, &stream);
              return ret);

    std::string topKIndicesFilePath = currentPath + "topk_index.bin";
    ret = CreateAclTensor(topKIndicesFilePath, topKIndicesShape, sizeof(int32_t), &topKIndicesDeviceAddr, aclDataType::ACL_INT32, &topKIndices);
    CHECK_RET(ret == ACL_SUCCESS,
              FreeResource(q, k, v, topKIndices, blockTableOptional, attentionOut, qDeviceAddr, kDeviceAddr, vDeviceAddr,
                  attentionOutDeviceAddr, topKIndicesDeviceAddr, blockTableDeviceAddr, workspaceSize, workspaceAddr,
                  deviceId, &context, &stream);
              return ret);

    std::string blockTableFilePath = currentPath + "block_table.bin";
    ret = CreateAclTensor(blockTableFilePath, blockTableShape, sizeof(int32_t), &blockTableDeviceAddr, aclDataType::ACL_INT32, &blockTableOptional);
    CHECK_RET(ret == ACL_SUCCESS,
              FreeResource(q, k, v, topKIndices, blockTableOptional, attentionOut, qDeviceAddr, kDeviceAddr, vDeviceAddr,
                  attentionOutDeviceAddr, topKIndicesDeviceAddr, blockTableDeviceAddr, workspaceSize, workspaceAddr,
                  deviceId, &context, &stream);
              return ret);

    ret = CreateAclTensor(attentionOutHostData, attentionOutShape, &attentionOutDeviceAddr, aclDataType::ACL_FLOAT16,
                          &attentionOut);
    CHECK_RET(ret == ACL_SUCCESS,
              FreeResource(q, k, v, topKIndices, blockTableOptional, attentionOut, qDeviceAddr, kDeviceAddr, vDeviceAddr,
                  attentionOutDeviceAddr, topKIndicesDeviceAddr, blockTableDeviceAddr, workspaceSize, workspaceAddr,
                  deviceId, &context, &stream);
              return ret);

    // 3. 调用CANN算子库API，需要修改为具体的Api名称
    aclOpExecutor *executor;

    // 调用aclnnNsaSelectedAttention第一段接口
    ret = aclnnNsaSelectAttentionInferGetWorkspaceSize(
        q, k, v, topKIndices, attenMaskOptional, blockTableOptional, actualSeqQLenOptional, actualSeqKvLenOptional, layOut, n2*g, n2,
        selectBlockSize, selectBlockCount, blockSize, scaleValue, sparseMod, attentionOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnNsaSelectAttentionInferGetWorkspaceSize failed. ERROR: %d\n", ret);
              FreeResource(q, k, v, topKIndices, blockTableOptional, attentionOut, qDeviceAddr, kDeviceAddr, vDeviceAddr,
                  attentionOutDeviceAddr, topKIndicesDeviceAddr, blockTableDeviceAddr, workspaceSize, workspaceAddr,
                  deviceId, &context, &stream);
              return ret);

    // 根据第一段接口计算出的workspaceSize申请device内存
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret);
              FreeResource(q, k, v, topKIndices, blockTableOptional, attentionOut, qDeviceAddr, kDeviceAddr, vDeviceAddr,
                  attentionOutDeviceAddr, topKIndicesDeviceAddr, blockTableDeviceAddr, workspaceSize, workspaceAddr,
                  deviceId, &context, &stream);
              return ret);
    }

    // 调用aclnnNsaSelectedAttention第二段接口
    ret = aclnnNsaSelectAttentionInfer(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnNsaSelectAttentionInfer failed. ERROR: %d\n", ret);
              FreeResource(q, k, v, topKIndices, blockTableOptional, attentionOut, qDeviceAddr, kDeviceAddr, vDeviceAddr,
                  attentionOutDeviceAddr, topKIndicesDeviceAddr, blockTableDeviceAddr, workspaceSize, workspaceAddr,
                  deviceId, &context, &stream);
              return ret);

    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnNsaSelectAttentionInfer failed. ERROR: %d\n", ret);
              FreeResource(q, k, v, topKIndices, blockTableOptional, attentionOut, qDeviceAddr, kDeviceAddr, vDeviceAddr,
                  attentionOutDeviceAddr, topKIndicesDeviceAddr, blockTableDeviceAddr, workspaceSize, workspaceAddr,
                  deviceId, &context, &stream);
              return ret);

    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    std::string attentionOutFileName = "attention_out.bin";
    SaveOutResult<short>(attentionOutFileName, attentionOutShape, &attentionOutDeviceAddr);

    // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改; 释放device资源
    FreeResource(q, k, v, topKIndices, blockTableOptional, attentionOut, qDeviceAddr, kDeviceAddr, vDeviceAddr,
                attentionOutDeviceAddr, topKIndicesDeviceAddr, blockTableDeviceAddr, workspaceSize, workspaceAddr,
                deviceId, &context, &stream);

    return 0;
}
```