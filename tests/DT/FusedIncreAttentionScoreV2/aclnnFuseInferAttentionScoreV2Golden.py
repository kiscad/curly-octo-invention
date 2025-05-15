import numpy as np
import math
import torch

from atk.configs.dataset_config import InputDataset

def softmax(a):
    # data = a.numpy()
    row_max = np.max(a, axis=-1, keepdims=True)
    data = a - row_max
    exp_data = np.exp(data.astype(np.float32))
    row_sum = np.sum(exp_data, axis=-1, keepdims=True)
    soft_res = exp_data / row_sum
    return soft_res

def flash_attention(query, key, value):

    is_float16 = query.dtype == np.float16
    qk = np.matmul(query.astype(np.float32), np.transpose(key, (0, 2, 1)))
    p = softmax(qk)
    if is_float16 : p = p.astype(np.float16)
    pv = np.matmul(p.astype(np.float32), value)
    if is_float16 : pv = pv.astype(np.float16)
    return pv

def compute(
    query, #(batch, num_heads, query_seq, head_dim)
    key, #(batch, num_key_value_heads, key_value_seq, head_dim)
    value, #(batch, num_key_value_heads, key_value_seq, head_dim)
    num_heads = 1, input_layout = "BNSD"):
    # 获取输入输出相关shape参数
    batch = query.shape[0]
    if(input_layout == "BNSD"):
        query_seq = query.shape[2]
        key_value_seq = key.shape[2]
        head_dim = query.shape[3]
        num_key_value_heads = key.shape[1]
    elif(input_layout == "BSND"):
        query_seq = query.shape[1]
        key_value_seq = key.shape[1]
        head_dim = query.shape[3]
        num_key_value_heads = key.shape[2]
    elif(input_layout == "BSH"):
        query_seq = query.shape[1]
        key_value_seq = key.shape[1]
        head_dim = query.shape[2] // num_heads
        num_key_value_heads = key.shape[2] // head_dim
    else:
        return

    # 将输入整理为 BNSD 的数据排布格式
    if(input_layout=="BSH"):
        query = query.reshape(batch, query_seq, num_heads, head_dim)
        key = key.reshape(batch, key_value_seq, num_key_value_heads, head_dim)
        value = value.reshape(batch, key_value_seq, num_key_value_heads, head_dim)
    if(input_layout=="BSH" or input_layout=="BSND"):
        query_bnsd = np.transpose(query, (0, 2, 1, 3))
        key_bnsd = np.transpose(key, (0, 2, 1, 3))
        value_bnsd = np.transpose(value, (0, 2, 1, 3))
    else:
        query_bnsd = query
        key_bnsd = key
        value_bnsd = value
    
    output = np.zeros(shape=(batch, num_heads, query_seq, head_dim), dtype=query.dtype)

    for b in range(batch):
        temp_query = query_bnsd[b, :, :, : ]
        temp_key = key_bnsd[b, :, :, :]
        temp_value =  value_bnsd[b, :, :, :]
        temp_output = flash_attention(temp_query, temp_key, temp_value)
        np.copyto(output[b, :, :, :], temp_output)

    if(input_layout=="BSH" or input_layout=="BSND"):
        output = np.transpose(output, (0, 2, 1, 3))
    if(input_layout=="BSH"):
        output = output.reshape(batch, query_seq, num_heads * head_dim)

    return torch.from_numpy(output)


def aclnn_op_func_ifa_cpu(input_data : InputDataset):
    input_dtype = input_data.kwargs["query"].dtype
    if(input_dtype == torch.bfloat16):
        query = input_data.kwargs["query"].to(dtype=torch.float32).numpy()
        key = input_data.kwargs["key"][0].to(dtype=torch.float32).numpy()
        value = input_data.kwargs["value"][0].to(dtype=torch.float32).numpy()
    else:
        query = input_data.kwargs["query"].numpy()
        key = input_data.kwargs["key"][0].numpy()
        value = input_data.kwargs["value"][0].numpy()
    numHeads = input_data.kwargs["numHeads"]
    input_layout = input_data.kwargs["inputLayout"]
    return compute(query, key, value, num_heads=numHeads, input_layout=input_layout).to(dtype=input_dtype)
    # return input_data.kwargs["query"]

def aclnn_op_func_pfa_cpu(input_data : InputDataset):
    input_dtype = input_data.kwargs["query"].dtype
    if(input_dtype == torch.bfloat16):
        query = input_data.kwargs["query"].to(dtype=torch.float32).numpy()
        key = input_data.kwargs["key"].to(dtype=torch.float32).numpy()
        value = input_data.kwargs["value"].to(dtype=torch.float32).numpy()
    else:
        query = input_data.kwargs["query"].numpy()
        key = input_data.kwargs["key"].numpy()
        value = input_data.kwargs["value"].numpy()
    numHeads = input_data.kwargs["numHeads"]
    input_layout = input_data.kwargs["inputLayout"]
    
    return compute(query, key, value, num_heads=numHeads, input_layout=input_layout).to(dtype=input_dtype)
