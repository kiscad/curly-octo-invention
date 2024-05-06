声明：本文使用[Creative Commons License version 4.0](https://creativecommons.org/licenses/by/4.0/legalcode)许可协议，转载、引用或修改等操作请遵循此许可协议。

# FlashAttentionScore

## 支持的芯片型号

Atlas A2 训练系列产品

## 功能描述

-   算子功能：训练场景下，使用FlashAttention算法实现self-attention（自注意力）的计算。
-   计算公式：

    注意力的正向计算公式如下：

    $$
    Attention(Q,K,V)=Dropout(Softmax(Mask(\frac{QK^T+pse}{\sqrt{d}})))V
    $$

## 实现原理

图1 训练计算流程图

![FA图](./fig/FlashAttentionScore.png)

算子实现按照计算流一步步执行，输入的shape一定是TND格式，其中T是Batch和Seqlen合轴紧密排列的数据（每个batch的SeqLenQ和SeqLenKV），外层循环会依照当前的batchIdx，从输入中获取当前的SeqLen的大小，对这一个batch进行上面的计算, N表示head_num, D表示query、key、value的维度。实现过程中存在一个刷新流程，具体如下：

1. BMM1的输出结果的shape是[B, N, Sq, Skv]，其中Sq是输入Query的sequence length，Skv是Key和Value的sequence length。

2. 计算时会对Skv轴（Skv是Key和Value 的sequence length，下同）进行切分做Vector计算以及BMM2计算，由于Skv轴是FlashSoftmax计算和BMM2计算的的Reduce轴，切分Reduce轴涉及到数据的刷新和累加，具体如下：

    1. 保存每一次的BMM2的结果，其中第一次循环直接保存，后续循环需要处理Mul和Add操作。
    2. 每次FlashSoftMax计算只对切分后的SkvSplit（SkvSplit是针对Skv轴进行切分之后的序列长度的简称）进行操作，并从第二次循环开始记录Exp，其中 i 表示循环变量，从0开始：

        $$
            Exp = e^{max_{i - 1} - max_{i}}
        $$

    3. 从i = 1开始，将上一次的BMM2的结果和Exp相乘，相乘完的结果和本次的BMM2的结果相加并保存为attention_out(last time)。
    4. 最后一次循环将结果保存到输出内存attention_out(Final)上。

如下代码示例给出小算子和FlashAttentionScore融合算子的对应关系，小算子没有上述刷新动作：

```cpp
// 小算子调用示例
int main(const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *realShiftOptional, const aclTensor *dropMaskOptional, const aclTensor *paddingMaskOptional, const aclTensor *attenMaskOptional, const aclIntArray *prefixOptional, double scaleValueOptional, double keepProbOptional, int64_t preTockensOptional, int64_t nextTockensOptional, int64_t headNum, char *inputLayout, int64_t innerPreciseOptional, int64_t sparseModeOptional, const aclTensor *softmaxMaxOut, const aclTensor *softmaxSumOut, const aclTensor *softmaxOutOut, const aclTensor *attentionOutOut) {
    aclTensor* res; // malloc for res
    aclOpExecutor* executor;
    uint64_t workspaceSize = 0;
    aclnnMatmulGetWorkspaceSize(q, k, res,..., &workspaceSize, executor);
    aclnnMatmul(workspaceAddr, workspaceSize, executor, stream);
    if (realShiftOptional != nullptr && realShiftOptional->GetDimNum() != 0) {
      aclnnAddGetWorkspaceSize(res, realShiftOptional, res, &workspaceSize, executor);
        aclnnAdd(workspaceAddr, workspaceSize, executor, stream);
    }
    aclnnMulsGetWorkspaceSize(res, scaleValue, res, &workspaceSize, executor);  
    aclnnMuls(res, scaleValue, res, &workspaceSize, executor);       
    
  if (attenMaskOptional != nullptr && attenMaskOptional->GetDimNum() != 0) {
        aclTensor* attenMaskNew;
        aclnnMulsGetWorkspaceSize(attenMaskOptional, (-40000.0), attenMaskNew, &workspaceSize, executor);  
        aclnnMuls(workspaceAddr, workspaceSize, executor, stream);
        
        aclnnAddGetWorkspaceSize(res, attenMaskNew, res, &workspaceSize, executor);
        aclnnAdd(workspaceAddr, workspaceSize, executor, stream);
    }
    
    aclnnSoftmaxGetWorkspaceSize(res, 0, res, softmaxMaxOut, softmaxSumOut,..., &workspaceSize, executor);
    aclnnSoftmax(workspaceAddr, workspaceSize, executor, stream);
    
    if (dropMaskOptional != nullptr && dropMaskOptional->GetDimNum()) {
        aclnnDropoutWorkspaceSize(res, dropMaskOptional, keepProbOptional,...,  &workspaceSize, executor);
        aclnnDropout(workspaceAddr, workspaceSize, executor, stream);
    }
   
    aclnnMatmulGetWorkspaceSize(res, v, attentionOutOut,..., &workspaceSize, executor);
    aclnnMatmul(workspaceAddr, workspaceSize, executor, stream);
    return 0;
}
    
// FA融合算子调用示例
# 其中N是head num, pre_tockens、next_tockens、prefix、sparse_mode、inner_precise都是可选参数，具体含义见算子执行接口
int main(const aclTensor *q, const aclTensor *k, const aclTensor *v, const aclTensor *realShiftOptional, const aclTensor *dropMaskOptional, const aclTensor *paddingMaskOptional, const aclTensor *attenMaskOptional, const aclIntArray *prefixOptional, double scaleValueOptional, double keepProbOptional, int64_t preTockensOptional, int64_t nextTockensOptional, int64_t headNum, char *inputLayout, int64_t innerPreciseOptional, int64_t sparseModeOptional, const aclTensor *softmaxMaxOut, const aclTensor *softmaxSumOut, const aclTensor *softmaxOutOut, const aclTensor *attentionOutOut) {
    aclOpExecutor* executor;
    uint64_t workspaceSize = 0;
    aclnnStatus aclnnFlashAttentionScoreGetWorkspaceSize(q, k, v, realShiftOptional, dropMaskOptional, paddingMaskOptional, attenMaskOptional, prefixOptional, scaleValueOptional, keepProbOptional, preTockensOptional, nextTockensOptional, headNum, inputLayout, innerPreciseOptional, sparseModeOptional, softmaxMaxOut, softmaxSumOut, softmaxOutOut, attentionOutOut, uint64_t workspaceSize, executor);
    aclnnFlashAttentionScore(workspace, workspaceSize, executor, stream);
    return 0;
}
```


## 算子执行接口

每个算子分为[两段式接口](common/两段式接口.md)，必须先调用“aclnnFlashAttentionScoreGetWorkspaceSize”接口获取计算所需workspace大小以及包含了算子计算流程的执行器，再调用“aclnnFlashAttentionScore”接口执行计算。

* `aclnnStatus aclnnFlashAttentionScoreGetWorkspaceSize(const aclTensor *query, const aclTensor *key, const aclTensor *value, const aclTensor *realShiftOptional, const aclTensor *dropMaskOptional, const aclTensor *paddingMaskOptional, const aclTensor *attenMaskOptional, const aclIntArray *prefixOptional, double scaleValueOptional, double keepProbOptional, int64_t preTockensOptional, int64_t nextTockensOptional, int64_t headNum, char *inputLayout, int64_t innerPreciseOptional, int64_t sparseModeOptional, const aclTensor *softmaxMaxOut, const aclTensor *softmaxSumOut, const aclTensor *softmaxOutOut, const aclTensor *attentionOutOut, uint64_t *workspaceSize, aclOpExecutor **executor)`
* `aclnnStatus aclnnFlashAttentionScore(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, const aclrtStream stream)`

**说明**：

- 算子执行接口对外屏蔽了算子内部实现逻辑以及不同代际NPU的差异，且开发者无需编译算子，实现了算子的精简调用。
- 若开发者不使用算子执行接口的调用算子，也可以定义基于Ascend IR的算子描述文件，通过ATC工具编译获得算子om文件，然后加载模型文件执行算子，详细调用方法可参见《应用开发指南》的[单算子调用 > 单算子模型执行](https://hiascend.com/document/redirect/CannCommunityCppOpcall)章节。

### aclnnFlashAttentionScoreGetWorkspaceSize

- **参数说明：**

  - query（aclTensor\*，计算输入）：Device侧的aclTensor，公式中的输入Q，数据类型支持FLOAT16、BFLOAT16，数据类型与key/value的数据类型一致，[数据格式](common/数据格式.md)支持ND；综合约束请见**约束与限制**。

  - key（aclTensor\*，计算输入）：Device侧的aclTensor，公式中的输入K，数据类型支持FLOAT16、BFLOAT16，数据类型与query/value的数据类型一致，[数据格式](common/数据格式.md)支持ND；综合约束请见**约束与限制**。

  - value（aclTensor\*，计算输入）：Device侧的aclTensor，公式中的输入V，数据类型支持FLOAT16、BFLOAT16，数据类型与query/key的数据类型一致，[数据格式](common/数据格式.md)支持ND；综合约束请见**约束与限制**。

  - realShiftOptional（aclTensor\*，计算输入）：Device侧的aclTensor，公式中的输入pse，可选参数。数据类型支持FLOAT16、BFLOAT16。数据类型与query的数据类型一致。[数据格式](common/数据格式.md)支持ND，输入shape类型需为\[B,N,S,S\]、\[B,N,1,S\]、\[1,N,S,S\]。如果Sq大于1024、每个batch的Sq与Skv等长且是sparseModeOptional为0、2、3的下三角掩码场景，可使能alibi位置编码压缩，此时只需要输入原始PSE最后1024行进行内存优化，即alibi_compress = ori_pse\[:, :, -1024:, :\]，参数每个batch不相同时，输入BNHSkv(H=1024)，每个batch相同时，输入1NHSkv(H=1024)。后续章节如无特殊说明，S表示query或key、value的sequence length，Sq表示query的sequence length，Skv表示key、value的sequence length，SS表示Sq*Skv。

  - dropMaskOptional（aclTensor\*，计算输入）：Device侧的aclTensor，公式中的dropout，可选参数。数据类型支持UINT8（标识8个1bit BOOL），[数据格式](common/数据格式.md)支持ND。

  - paddingMaskOptional（aclTensor\*，计算输入）：**预留参数，暂未使用**。

  - attenMaskOptional（aclTensor\*，计算输入）：Device侧的aclTensor，公式中的mask，可选参数。数据类型支持BOOL、UINT8。[数据格式](common/数据格式.md)支持ND，输入shape类型需为\[B,N,S,S\]、\[B,1,S,S\]、\[1,1,S,S\]、\[S,S\]。varlen场景只支持SS格式，SS分别是maxSq和maxSkv。综合约束请见**约束与限制**。

  - prefixOptional（aclIntArray\*，计算输入）：Host侧的aclIntArray，可选参数，数据类型支持INT64，代表prefix稀疏计算场景每个Batch的N值，[数据格式](common/数据格式.md)支持ND；综合约束请见**约束与限制**。

  - scaleValueOptional（double，计算输入）：Host侧的double，公式中d开根号的倒数，数据类型支持DOUBLE，代表缩放系数，作为计算流中Muls的scalar值。

  - keepProbOptional（double，计算输入）：Host侧的double，数据类型支持DOUBLE，代表dropMaskOptional中1的比例。

  - preTockensOptional（int64\_t，计算输入）：Host侧的int64_t，数据类型支持INT64，用于稀疏计算 ，表示slides window的左边界；综合约束请见**约束与限制**。

  - nextTockensOptional（int64\_t，计算输入）：Host侧的int64_t，数据类型支持INT64，用于稀疏计算，表示slides window的右边界；综合约束请见**约束与限制**。

  - headNum（int64\_t，计算输入）：Host侧的int64_t，数据类型支持INT64，代表单卡的head个数。综合约束请见**约束与限制**。

  - inputLayout（string\*，计算输入）：Host侧的string，数据类型支持String，代表输入query、key、value的数据排布格式，支持BSH、SBH、BSND、BNSD。

    **说明：** 
    query、key、value数据排布格式支持从多种维度解读，其中B（Batch）表示输入样本批量大小、S（Seq-Length）表示输入样本序列长度、H（Head-Size）表示隐藏层的大小、N（Head-Num）表示多头数、D（Head-Dim）表示隐藏层最小的单元尺寸，且满足D=H/N。

  - innerPreciseOptional（int64_t，计算输入）：Host侧的int64_t。数据类型支持INT64，用于提升精度，默认配置为0即可。

    **说明：** 
    当前0、1为保留配置值，当计算过程中存在整行mask进而导致精度有损失时，可以尝试将该参数配置为2以提升精度，但是该配置会导致性能下降。
    如果算子可判断出存在无效行场景，会自动使能无效行计算，例如sparse_mode为3，Sq > Skv场景。

  - sparseModeOptional（int64\_t，计算输入）：Host侧的int64_t，数据类型支持INT64，用户不特意指定时可传入默认值0，支持配置值为0、1、2、3、4、5、6。当整网的atten_mask都相同且shape小于2048\*2048时，建议使用defaultMask模式，来减少内存使用量；综合约束请见**约束与限制**。

    - sparseModeOptional为0时，代表defaultMask模式，如果attenMaskOptional未传入则不做mask操作，忽略preTockensOptional和nextTockensOptional；如果传入，则需要传入完整的attenMaskOptional矩阵，表示preTockensOptional和nextTockensOptional之间的部分需要计算。
    - sparseModeOptional为1时，代表allMask，即传入完整的attenMaskOptional矩阵。
    - sparseModeOptional为2时，代表leftUpCausal模式的mask，对应以左上顶点为划分的下三角场景，需要传入shape为\[2048, 2048\]的下三角attenMaskOptional矩阵。
    - sparseModeOptional为3时，代表rightDownCausal模式的mask，对应以右下顶点为划分的下三角场景，需要传入shape为\[2048, 2048\]的下三角attenMaskOptional矩阵。
    - sparseModeOptional为4时，代表band场景，即计算preTockensOptional和nextTockensOptional之间的部分，需要传入shape为\[2048, 2048\]的下三角attenMaskOptional矩阵。
    - sparseModeOptional为5时，代表prefix非压缩场景，即在rightDownCasual的基础上，左侧加上一个长为S1，宽为N的矩阵，N的值由新增的输入prefix获取，且每个Batch轴的N值可以不一样。该场景下，attenMask的shape类型不支持\[1,1,S,S\]、\[S,S\]。
    - sparseModeOptional为6时，代表prefix压缩场景，需要传入shape为\[3072, 2048\]的attenMaskOptional矩阵；分为两部分：\[2048, 2048\]的下三角矩阵；\[1024, 2048\]的矩阵，左半部分全0，右半部分全1。
    - sparseModeOptional为7、8时，分别代表rightDownCausal\_Band、band\_LeftUpCausal场景，**均暂不支持**。

    **说明：**
    sparse\_mode配置为1、2、3、5、6时，用户配置的preTockensOptional、nextTockensOptional不会生效；sparse\_mode配置为0、4时，须保证attenmask与preTockensOptional、nextTockensOptional的范围一致。当Sq>Skv时，prefix的N值取值范围\[0, Skv\]，当Sq<=Skv时，prefix的N值取值范围\[Skv-Sq, Skv\]。

  - softmaxMaxOut（aclTensor\*，计算输出）：Device侧的aclTensor。数据类型支持FLOAT，数据格式](common/数据格式.md)支持ND。

  - softmaxSumOut（aclTensor\*，计算输出）：Device侧的aclTensor。数据类型支持FLOAT，[数据格式](common/数据格式.md)支持ND。

  - softmaxOutOut（aclTensor\*，计算输出）：**预留参数，暂未使用**。

  - attentionOutOut（aclTensor\*，计算输出）：Device侧的aclTensor，数据类型支持FLOAT16、BFLOAT16，数据类型query的数据类型一致。[数据格式](common/数据格式.md)支持ND。

  - workspaceSize（uint64\_t\*，出参）：返回需要在Device侧申请的workspace大小。

  - executor（aclOpExecutor\*\*，出参）：返回op执行器，包含了算子计算流程。

- **返回值：**

  返回aclnnStatus状态码，具体参见[aclnn返回码](common/aclnn返回码.md)。

  ```
  第一段接口完成入参校验，若出现以下错误码，则对应原因为：
  - 返回161001（ACLNN_ERR_PARAM_NULLPTR）：如果传入参数是必选输入，输出或者必选属性，且是空指针，则返回161001。
  - 返回161002（ACLNN_ERR_PARAM_INVALID）：query、key、value、realShiftOptional、dropMaskOptional、paddingMaskOptional、attenMaskOptional、softmaxMaxOut、softmaxSumOut、softmaxOutOut、attentionOutOut的数据类型和数据格式不在支持的范围内。
  ```

### aclnnFlashAttentionScore

- **参数说明：**

  -   workspace（void\*，入参）：在Device侧申请的workspace内存起址。
  -   workspaceSize（uint64\_t，入参）：在Device侧申请的workspace大小，由第一段接口aclnnFlashAttentionScoreGetWorkspaceSize获取。
  -   executor（aclOpExecutor\*，入参）：op执行器，包含了算子计算流程。
  -   stream（aclrtStream，入参）：指定执行任务的AscendCL stream流。

-   **返回值：**

    返回aclnnStatus状态码，具体参见[aclnn返回码](common/aclnn返回码.md)。

## 约束与限制

- 该接口与PyTorch配合使用时，需要保证CANN相关包与PyTorch相关包的版本匹配。
- 输入query、key、value的B：batchsize必须相等。
- 输入query、key、value的input_layout必须一致。
- 输入key/value的shape必须一致。 
- 关于数据shape的约束，以inputLayout的BSND、BNSD为例（BSH、SBH下H=N\*D），其中：
    - B：取值范围为1\~2M。
    - N：取值范围为1\~256。
    - S：取值范围为1\~1M。
    - D：取值范围为1\~512。
- prefix稀疏计算场景B不大于32。
- band场景，preTockensOptional和nextTockensOptional之间必须要有交集。

## 算子原型

```c++
REG_OP(FlashAttentionScore)
    .INPUT(query, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(key, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(value, TensorType({DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(real_shift, TensorType({DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(drop_mask, TensorType({DT_UINT8}))
    .OPTIONAL_INPUT(padding_mask, TensorType({DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(atten_mask, TensorType({DT_BOOL, DT_UINT8}))
    .OPTIONAL_INPUT(prefix, TensorType({DT_INT64}))
    .OPTIONAL_INPUT(actual_seq_qlen, TensorType({DT_INT64}))
    .OPTIONAL_INPUT(actual_seq_kvlen, TensorType({DT_INT64}))
    .OUTPUT(softmax_max, TensorType({DT_FLOAT32}))
    .OUTPUT(softmax_sum, TensorType({DT_FLOAT32}))
    .OUTPUT(softmax_out, TensorType({DT_FLOAT16, DT_BF16}))
    .OUTPUT(attention_out, TensorType({DT_FLOAT16, DT_BF16}))
    .ATTR(scale_value, Float, 1.0)
    .ATTR(keep_prob, Float, 1.0)
    .ATTR(pre_tockens, Int, 2147483647)
    .ATTR(next_tockens, Int, 2147483647)
    .REQUIRED_ATTR(head_num, Int)
    .REQUIRED_ATTR(input_layout, String)
    .ATTR(inner_precise, Int, 0)
    .ATTR(sparse_mode, Int, 0)
    .OP_END_FACTORY_REG(FlashAttentionScore)
```

参数解释请参见**算子执行接口**。

## 调用示例

该融合算子有两种调用方式：通过PyTorch框架在网络模型中调用，通过aclnn单算子进行调用：

- PyTorch框架调用

  - 如果通过PyTorch单算子方式调用该融合算子，则需要参考PyTorch融合算子[torch_npu.npu_fusion_attention](https://www.hiascend.com/document/detail/zh/Pytorch/60RC1/apiref/apilist/ptaoplist_000139.html)；如果用户定制了该融合算子，则需要参考《Ascend C算子开发》手册[适配PyTorch框架](https://hiascend.com/document/redirect/CannCommunityAscendCInvorkOnNetwork)。
  - 如果通过PyTorch图模式调用该融合算子，需要用户参见《TorchAir 图模式使用指南》的[新增自定义算子并入图](https://www.hiascend.com/document/detail/zh/Pytorch/60RC1/modthirdparty/torchairuseguide/torchair_0031.html)章节。

- aclnn单算子调用方式

  通过aclnn单算子调用示例如下：

  ```c++
  #include <iostream>
  #include <vector>
  #include "acl/acl.h"
  #include "aclnnop/aclnn_flash_attention_score.h"
  
  #define CHECK_RET(cond, return_expr) \
    do {                               \
      if (!(cond)) {                   \
        return_expr;                   \
      }                                \
    } while (0)
  
  #define LOG_PRINT(message, ...)     \
    do {                              \
      printf(message, ##__VA_ARGS__); \
    } while (0)
  
  int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shapeSize = 1;
    for (auto i : shape) {
      shapeSize *= i;
    }
    return shapeSize;
  }
  
  void PrintOutResult(std::vector<int64_t> &shape, void** deviceAddr) {
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]),
                           *deviceAddr, size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    for (int64_t i = 0; i < size; i++) {
      LOG_PRINT("mean result[%ld] is: %f\n", i, resultData[i]);
    }
  }
  
  int Init(int32_t deviceId, aclrtContext* context, aclrtStream* stream) {
    // 固定写法，AscendCL初始化
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateContext(context, deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateContext failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetCurrentContext(*context);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetCurrentContext failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
  }
  
  template <typename T>
  int CreateAclTensor(const std::vector<T>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                      aclDataType dataType, aclTensor** tensor) {
    auto size = GetShapeSize(shape) * sizeof(T);
    // 调用aclrtMalloc申请device侧内存
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // 调用aclrtMemcpy将host侧数据拷贝到device侧内存上
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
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
  
  int main() {
    // 1. （固定写法）device/context/stream初始化，参考AscendCL对外接口列表
    // 根据自己的实际device填写deviceId
    int32_t deviceId = 0;
    aclrtContext context;
    aclrtStream stream;
    auto ret = Init(deviceId, &context, &stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);
  
    // 2. 构造输入与输出，需要根据API的接口自定义构造
    std::vector<int64_t> qShape = {256, 1, 128};
    std::vector<int64_t> kShape = {256, 1, 128};
    std::vector<int64_t> vShape = {256, 1, 128};
    std::vector<int64_t> attenmaskShape = {256, 256};
  
    std::vector<int64_t> attentionOutShape = {256, 1, 128};
    std::vector<int64_t> softmaxMaxShape = {1, 1, 256, 8};
    std::vector<int64_t> softmaxSumShape = {1, 1, 256, 8};
  
    void* qDeviceAddr = nullptr;
    void* kDeviceAddr = nullptr;
    void* vDeviceAddr = nullptr;
    void* attenmaskDeviceAddr = nullptr;
    void* attentionOutDeviceAddr = nullptr;
    void* softmaxMaxDeviceAddr = nullptr;
    void* softmaxSumDeviceAddr = nullptr;
  
    aclTensor* q = nullptr;
    aclTensor* k = nullptr;
    aclTensor* v = nullptr;
    aclTensor* pse = nullptr;
    aclTensor* dropMask = nullptr;
    aclTensor* padding = nullptr;
    aclTensor* attenmask = nullptr;
    aclTensor* attentionOut = nullptr;
    aclTensor* softmaxMax = nullptr;
    aclTensor* softmaxSum = nullptr;
    aclTensor* softmaxOut = nullptr;
  
    std::vector<short> qHostData(32768, 1);
    std::vector<short> kHostData(32768, 1);
    std::vector<short> vHostData(32768, 1);
    std::vector<uint8_t> attenmaskHostData(65536, 0);
    std::vector<short> attentionOutHostData(32768, 0);
    std::vector<float> softmaxMaxHostData(2048, 3.0);
    std::vector<float> softmaxSumHostData(2048, 3.0);
  
  
    ret = CreateAclTensor(qHostData, qShape, &qDeviceAddr, aclDataType::ACL_FLOAT16, &q);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(kHostData, kShape, &kDeviceAddr, aclDataType::ACL_FLOAT16, &k);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(vHostData, vShape, &vDeviceAddr, aclDataType::ACL_FLOAT16, &v);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(attenmaskHostData, attenmaskShape, &attenmaskDeviceAddr, aclDataType::ACL_UINT8, &attenmask);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(attentionOutHostData, attentionOutShape, &attentionOutDeviceAddr, aclDataType::ACL_FLOAT16, &attentionOut);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(softmaxMaxHostData, softmaxMaxShape, &softmaxMaxDeviceAddr, aclDataType::ACL_FLOAT, &softmaxMax);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = CreateAclTensor(softmaxSumHostData, softmaxSumShape, &softmaxSumDeviceAddr, aclDataType::ACL_FLOAT, &softmaxSum);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
  
    std::vector<int64_t> prefixOp = {0};
    aclIntArray *prefix = aclCreateIntArray(prefixOp.data(), 1);
    double scaleValue = 0.088388;
    double keepProb = 1;
    int64_t preTockens = 65536;
    int64_t nextTockens = 65536;
    int64_t headNum = 1;
    int64_t innerPrecise = 0;
    int64_t sparseMod = 0;
  
    char layOut[5] = {'S', 'B', 'H', 0};
  
    // 3. 调用CANN算子库API，需要修改为具体的Api名称
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor;
  
    // 调用aclnnFlashAttentionScore第一段接口
    ret = aclnnFlashAttentionScoreGetWorkspaceSize(
              q, k, v, pse, dropMask, padding, attenmask, prefix, scaleValue,
              keepProb, preTockens, nextTockens, headNum, layOut, innerPrecise,
              sparseMod, softmaxMax, softmaxSum, softmaxOut, attentionOut, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFlashAttentionScoreGetWorkspaceSize failed. ERROR: %d\n", ret); return ret);
  
    // 根据第一段接口计算出的workspaceSize申请device内存
    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
      ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
      CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
  
    // 调用aclnnFlashAttentionScore第二段接口
    ret = aclnnFlashAttentionScore(workspaceAddr, workspaceSize, executor, stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclnnFlashAttentionScore failed. ERROR: %d\n", ret); return ret);
  
    // 4. （固定写法）同步等待任务执行结束
    ret = aclrtSynchronizeStream(stream);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", ret); return ret);
  
    // 5. 获取输出的值，将device侧内存上的结果拷贝至host侧，需要根据具体API的接口定义修改
    PrintOutResult(attentionOutShape, &attentionOutDeviceAddr);
    PrintOutResult(softmaxMaxShape, &softmaxMaxDeviceAddr);
    PrintOutResult(softmaxSumShape, &softmaxSumDeviceAddr);
  
    // 6. 释放aclTensor和aclScalar，需要根据具体API的接口定义修改
    aclDestroyTensor(q);
    aclDestroyTensor(k);
    aclDestroyTensor(v);
    aclDestroyTensor(attenmask);
    aclDestroyTensor(attentionOut);
    aclDestroyTensor(softmaxMax);
    aclDestroyTensor(softmaxSum);
  
    // 7. 释放device资源
    aclrtFree(qDeviceAddr);
    aclrtFree(kDeviceAddr);
    aclrtFree(vDeviceAddr);
    aclrtFree(attenmaskDeviceAddr);
    aclrtFree(attentionOutDeviceAddr);
    aclrtFree(softmaxMaxDeviceAddr);
    aclrtFree(softmaxSumDeviceAddr);
    if (workspaceSize > 0) {
      aclrtFree(workspaceAddr);
    }
    aclrtDestroyStream(stream);
    aclrtDestroyContext(context);
    aclrtResetDevice(deviceId);
    aclFinalize();
  
    return 0;
  }
  
  ```
