#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.dataset.base_dataset import OpsDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
try:
    from atk.tasks.api_execute.data_generation import *
except Exception as import_error:
    raise f"function api import error message: {import_error}"
import sys
import numpy as np
from dataclasses import dataclass
import torch
import logging
import math

@register("pyaclnn_aclnn_nsa_select_attention_infer")
class PyaclnnNsaSelectAttentionInferApi(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        query = input_data.kwargs["query"]
        key = input_data.kwargs["key"]
        value = input_data.kwargs["value"]
        topkIndices = input_data.kwargs["topkIndices"]
        attenMask = input_data.kwargs["attenMask"]
        blockTableOptional = input_data.kwargs["blockTableOptional"]
        # 数组 int64
        actualQSeqLenOptional = input_data.kwargs["actualQSeqLenOptional"]
        actualSelKvSeqLenOptional = input_data.kwargs["actualSelKvSeqLenOptional"]
        # char 字符 默认BSND BSH 4/3
        inputLayoutOptional = input_data.kwargs["inputLayoutOptional"]
        # int64
        numHeads = input_data.kwargs["numHeads"]
        numKeyValueHeads = input_data.kwargs["numKeyValueHeads"]
        selectBlockSize = input_data.kwargs["selectBlockSize"]
        selectBlockCount = input_data.kwargs["selectBlockCount"]
        pageBlockSize = input_data.kwargs["pageBlockSize"]
        # double
        scaleValue = input_data.kwargs["scaleValue"]
        # int64
        sparseMode = input_data.kwargs["sparseMode"]
        #print("--------------------")
        #print("3333333333333333333333333")
        input_args = []  # 算子的入参列表
        output_packages = []  # 算子的出参数据包列表
        for i, arg in enumerate(input_data.args):
            data = self.backend.convert_input_data(arg, index=i)
            input_args.extend(data)
        #print("44444444444444444444444")
        for name, kwarg in input_data.kwargs.items():
            data = self.backend.convert_input_data(kwarg, name=name)
            input_args.extend(data)

        for index, output_data in enumerate(self.task_result.output_info_list):
            output = self.backend.convert_output_data(output_data, index)
            output_packages.extend(output)
        input_args.extend(output_packages)
        #print("555555555555555555555555")
        # 将tensor重新to到npu上，防止流同步失败
        query = self.acl_tensor_to_torch(input_args[0]).to("npu")
        input_args[0] = self.torch_tensor_to_acl(query)
        key = self.acl_tensor_to_torch(input_args[1]).to("npu")
        input_args[1] = self.torch_tensor_to_acl(key)
        value = self.acl_tensor_to_torch(input_args[2]).to("npu")
        input_args[2] = self.torch_tensor_to_acl(value)
        topkIndices = self.acl_tensor_to_torch(input_args[3]).to("npu")
        input_args[3] = self.torch_tensor_to_acl(topkIndices)
        attenMask = self.acl_tensor_to_torch(input_args[4]).to("npu")
        input_args[4] = self.torch_tensor_to_acl(attenMask)
        blockTableOptional = self.acl_tensor_to_torch(input_args[5]).to("npu")
        input_args[5] = self.torch_tensor_to_acl(blockTableOptional)

        # 构造输入为空指针 当前仅支持nullptr
        from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr
        input_args[4] = TensorPtr()
        #print("input_args", input_args)
        #print("output_packages", output_packages)
        return input_args, output_packages

    def after_call(self, output_packages):
        #print("进入aftercall")
        output = []
        for output_pack in output_packages:
            output.append(self.acl_tensor_to_torch(output_pack))
        #print(f"aclnn输出：{output}")
        return output

    # 默认调用，可省略
    def __call__(self):
        """算子调用逻辑"""
        # 默认调用方式示例
        #print("开始执行算子")
        self.backend.aclnn_x_get_workspace_size()
        #print("第一段执行完成")
        self.backend.aclnn_x()
        #print("第二段执行完成")

    def get_cpp_func_signature_type(self):
        return "aclnnStatus aclnnNsaSelectedAttentionInferGetWorkspaceSize(const aclTensor *query,const aclTensor *key,const aclTensor *value,const aclTensor *topkIndices,const aclTensor *attenMaskOptional,const aclTensor *blockTableOptional,const aclIntArray *actualQSeqLenOptional,const aclIntArray *actualKvSeqLenOptional,char *layoutOptional,int64_t numHeads,int64_t numKeyValueHeads,int64_t selectBlockSize,int64_t selectBlockCount,int64_t pageBlockSize,double scaleValue,int64_t sparseMode,aclTensor *output,uint64_t *workspaceSize,aclOpExecutor **executor)"

class TestPagedMLAttention():
    @dataclass
    class AttentionInputs:
        query: any
        key_cache: any
        value_cache: any
        block_tables: any
        q_seqlen_list: any
        k_seqlen_list: any
        global_mask: any
        selected_block_size: any

    @dataclass
    class GenDataParams:
        q_seqlen_list: list
        k_seqlen_list: list
        num_heads: int
        kv_heads: int
        head_size: int
        head_size_v: int
        num_blocks: int
        block_size: int
        selected_block_size: int
        dtype: any
        input_layout: str
        q_input_value: any
        k_input_value: any
        v_input_value: any
        # scaleValue: any

    @classmethod
    def check_attr(cls, batch: int, q_seqlen: int, kv_seqlen: int, num_blocks: int, block_size: int):
        if batch * kv_seqlen > num_blocks * block_size:
            logging("[ERROR] the number of K and V tokens is too big to fit in the paged cache.")
            sys.exit()

        if block_size > 128:
            logging("[ERROR] blockSize > 128 is not supported.")
            sys.exit()

        if q_seqlen > 4:
            logging("[ERROR] q_seqlen > 4 is not supported.")
            sys.exit()

    @classmethod
    def group_matmul(cls, head, kv_head, A, B):
        group_num = head // kv_head
        score = None
        for i in range(kv_head):
            group_score = torch.matmul(A[i * group_num: (i + 1) * group_num, :, :].to(torch.float32),
                                       B[i: (i + 1), :, :].to(torch.float32))
            if score is None:
                score = group_score
            else:
                score = torch.cat((score, group_score), 0)
        return score

    @classmethod
    def softmax_numpy(cls, sim):
        sim = sim.to(torch.float32).cpu().numpy()

        row_max = np.max(sim, axis=-1, keepdims=True)
        sim_sub = sim - row_max
        sim_sub = np.exp(sim_sub)
        row_sum = np.sum(sim_sub, axis=-1, keepdims=True)
        soft_res = sim_sub / row_sum
        return soft_res

    def _t_broadcastKV_sigle(self, numHeads, numKeyValueHeads, kv_tensor):
        factor = numHeads // numKeyValueHeads
        kv_shape = kv_tensor.shape
        B = kv_shape[0]
        S = kv_shape[2]
        D = kv_shape[3]
        kv_res = torch.zeros((B, numHeads, S, D), dtype=kv_tensor.dtype)
        for i in range(numHeads):
            j = i // factor
            kv_res[:, i:i + 1, :, :] = kv_tensor[:, j:j + 1, :, :]
        return kv_res, kv_res.shape

    def calcu_attention(self, q_part, k_part, v_part, scale, q_dtype):
        k_part = torch.permute(k_part, (0, 1, 3, 2))
        sim_high = torch.matmul(q_part.to(torch.float32), k_part.to(torch.float32))

        sim_high = sim_high * scale
        sim = sim_high.to(q_part.dtype)

        p_high = self.softmax_numpy(sim_high)
        p = self.softmax_numpy(sim)

        p = torch.from_numpy(p).to(q_part.dtype)
        p_high = torch.from_numpy(p_high).to(torch.float32)

        out_high = torch.matmul(p_high.to(torch.float32), v_part.to(torch.float32))
        out = torch.matmul(p.to(torch.float32), v_part.to(torch.float32))
        out = out.to(q_dtype)
        return out_high.reshape([1, out_high.shape[1] * out_high.shape[2], 1, out_high.shape[-1]]), out.reshape(
            [1, out.shape[1] * out.shape[2], 1, out.shape[-1]])

    def calc_data(self, gen_data_params: GenDataParams):
        num_heads = gen_data_params.num_heads
        num_blocks = gen_data_params.num_blocks
        num_key_value_heads = gen_data_params.kv_heads
        batch = len(gen_data_params.q_seqlen_list)
        batch = gen_data_params.q_input_value.shape[0]


        headDim = head_size_qk = gen_data_params.head_size
        headDimV = head_size_vo = gen_data_params.head_size_v
        num_tokens = np.array(gen_data_params.q_seqlen_list).sum()
        batch_size = len(gen_data_params.q_seqlen_list)
        batch_size = gen_data_params.q_input_value.shape[0]
        numHeads = gen_data_params.num_heads
        numKeyValueHeads = gen_data_params.kv_heads
        selected_block_size = gen_data_params.selected_block_size
        actual_kv_seq_lengths = gen_data_params.k_seqlen_list

        input_layout = gen_data_params.input_layout
        block_size = gen_data_params.block_size

        #  BSH
        q = gen_data_params.q_input_value
        k = gen_data_params.k_input_value
        v = gen_data_params.v_input_value
        q_tensor = q
        k_tensor = k
        v_tensor = v
        if input_layout == 'BSH':
            q = q.view(batch, 1, numHeads, headDim)
            k = k.view(num_blocks, block_size, numKeyValueHeads, headDim)
            v = v.view(num_blocks, block_size, numKeyValueHeads, headDimV)

        #print("q_tensor.shape", q_tensor.shape)
        #print("k_tensor.shape", k_tensor.shape)
        #print("v_tensor.shape", v_tensor.shape)
        max_k_seqlen = max(actual_kv_seq_lengths)
        #print("actual_kv_seq_lengths", actual_kv_seq_lengths)
        #print("max_k_seqlen", max_k_seqlen)
        selected_block_count = math.ceil(max_k_seqlen / selected_block_size)

        topk_indices_shape = [batch_size, numKeyValueHeads, selected_block_count]

        topk_indices = np.random.uniform(-1, -1, topk_indices_shape).astype(np.int32)

        max_num_blocks_per_seq = math.ceil(max_k_seqlen / block_size)
        block_table_shape = [batch_size, max_num_blocks_per_seq]
        blockNum = block_table_shape[0] * block_table_shape[1]

        blockNumPerBlock = []
        block_num_min = 0
        for batch_index in range(batch):
            act_seqlen = actual_kv_seq_lengths[batch_index]
            blockNumPerBlock.append(math.ceil(act_seqlen / block_size))
            block_num_min += math.ceil(act_seqlen / block_size)
        if block_num_min > blockNum:
            print(f"[ERROR]Wrong input k_cache_shape: get blockNum = {blockNum}, but expect blockNum > {block_num_min}")
            exit(1)
        block_idx_list = np.arange(0, blockNum, 1)  # old
        block_idx_list = np.random.permutation(block_idx_list).astype(np.int32)
        block_idx = 0
        block_table = [-1] * block_table_shape[1]
        block_table = np.tile(block_table, (block_table_shape[0], 1)).astype(np.int32)
        block_table_batch_idx = 0
        for idx in blockNumPerBlock:
            for j in range(idx):
                block_table[block_table_batch_idx][j] = (block_idx_list[block_idx])
                block_idx += 1
            block_table_batch_idx += 1

        max_act_seqlen = -1
        act_seqlen_topk_list = []
        for batch_idx in range(batch):
            act_seqlen = actual_kv_seq_lengths[batch_idx]
            max_act_seqlen = max(act_seqlen, max_act_seqlen)
            # 计算当前batch的有效块数
            valid_blocks_max = math.ceil(act_seqlen / gen_data_params.selected_block_size)
            act_seqlen_tail = act_seqlen - (valid_blocks_max - 1) * gen_data_params.selected_block_size
            if valid_blocks_max == 1:
                valid_blocks_topk = np.random.randint(1, 2)
            else:
                valid_blocks_topk = np.random.randint(1, valid_blocks_max)
            act_seqlen_topk = valid_blocks_topk * gen_data_params.selected_block_size if (
                        valid_blocks_topk < valid_blocks_max) else max_act_seqlen

            block_indices = torch.randperm(valid_blocks_max).numpy().astype(np.int32)  # old
            for topk_idx in range(valid_blocks_topk):
                if block_indices[topk_idx] == (valid_blocks_max - 1):
                    act_seqlen_topk = (valid_blocks_topk - 1) * selected_block_size + act_seqlen_tail
                    break

            act_seqlen_topk_list.append(act_seqlen_topk)
            for numHeads_idx in range(gen_data_params.kv_heads):
                topk_indices[batch_idx, numHeads_idx, :valid_blocks_topk] = block_indices[0:valid_blocks_topk]
                for vaild_idx in range(valid_blocks_topk, selected_block_count):
                    topk_indices[batch_idx, numHeads_idx, vaild_idx] = -1
        k_cache = torch.zeros([batch, max_act_seqlen, numKeyValueHeads, headDim], dtype=gen_data_params.dtype)
        v_cache = torch.zeros([batch, max_act_seqlen, numKeyValueHeads, headDimV], dtype=gen_data_params.dtype)
        for batch_idx in range(batch):
            act_seqlen = actual_kv_seq_lengths[batch_idx]
            act_seqlen_topk = act_seqlen_topk_list[batch_idx]
            block_table_cur = block_table[batch_idx]


            for numHeadsIdx in range(numKeyValueHeads):
                idIntopKRecord = -1
                x = 0
                currentTopDeal = -1
                topKIdOffset = 0
                nCopyRowCount = 128
                nActCopyRowCount = 128
                copyRowTimes = math.ceil(act_seqlen_topk / nCopyRowCount)
                for_loop_break = False
                for copyRowIdx in range(copyRowTimes):
                    if for_loop_break:
                        break
                    copyFinishRowCnt = 0
                    curSeqIdx = 128 * copyRowIdx
                    if copyRowIdx == copyRowTimes - 1:
                        nActCopyRowCount = act_seqlen_topk - nCopyRowCount * (copyRowTimes - 1)
                    while (copyFinishRowCnt < nActCopyRowCount):
                        if x == currentTopDeal:
                            topKIdOffset += 1
                        idIntopk = topk_indices[batch_idx, numHeadsIdx, topKIdOffset]
                        if idIntopk == -1:
                            for_loop_break = True
                            break
                        else:
                            if (idIntopKRecord != idIntopk):
                                x = 0  # 当前topk已经处理的数据
                                idIntopKRecord = idIntopk
                                global_start = idIntopk * selected_block_size
                                global_end = act_seqlen if (global_start + selected_block_size > act_seqlen) else (
                                            global_start + selected_block_size)
                                currentTopDeal = global_end - global_start  # 当前topk能过处理的数据
                            global_start = idIntopk * selected_block_size
                            global_end = act_seqlen if (global_start + selected_block_size > act_seqlen) else (
                                        global_start + selected_block_size)
                            global_start += x
                            start_offset = global_start % block_size
                            start_block_idx = global_start // block_size
                            end_block_idx = (global_end - 1) // block_size

                            reaminRowCnt = start_offset

                            copyRowCnt = global_end - global_start if (start_block_idx == end_block_idx) else (
                                        block_size - reaminRowCnt)
                            if (copyFinishRowCnt + copyRowCnt > nActCopyRowCount):
                                copyRowCnt = nActCopyRowCount - copyFinishRowCnt

                            block_idx = block_table_cur[start_block_idx]
                            #print("k.shape", k.shape, "block_idx", block_idx, "start_offset", start_offset, "copyRowCnt", copyRowCnt ,"numHeadsIdx", numHeadsIdx)

                            k_cache[batch_idx, curSeqIdx: curSeqIdx + copyRowCnt, numHeadsIdx, :] = k[block_idx,
                                                                                                    start_offset: (
                                                                                                                start_offset + copyRowCnt),
                                                                                                    numHeadsIdx, :]
                            v_cache[batch_idx, curSeqIdx: curSeqIdx + copyRowCnt, numHeadsIdx, :] = v[block_idx,
                                                                                                    start_offset: (
                                                                                                                start_offset + copyRowCnt),
                                                                                                    numHeadsIdx, :]
                            copyFinishRowCnt += copyRowCnt
                            x += copyRowCnt
                            curSeqIdx += copyRowCnt

        shape_out = [batch, numHeads, 1, v.shape[-1]]
        ref_output = torch.zeros(shape_out, dtype=gen_data_params.dtype)
        true_out = torch.zeros(shape_out, dtype=torch.float32)
        q = torch.permute(q, (0, 2, 1, 3))
        k_cache = torch.permute(k_cache, (0, 2, 1, 3))
        v_cache = torch.permute(v_cache, (0, 2, 1, 3))

        k_cache, k_bnsd_shape = self._t_broadcastKV_sigle(numHeads, numKeyValueHeads, k_cache)
        v_cache, v_bnsd_shape = self._t_broadcastKV_sigle(numHeads, numKeyValueHeads, v_cache)

        scale_value = 1.0 / (192 ** 0.5)
        # scale_value = gen_data_params.scaleValue
        for batch_index in range(batch):
            act_seqlen = act_seqlen_topk_list[batch_index]
            out_high, out = self.calcu_attention(q[batch_index:(batch_index + 1), :, :, :],
                                                 k_cache[batch_index:(batch_index + 1), :, 0:act_seqlen, :],
                                                 v_cache[batch_index:(batch_index + 1), :, 0:act_seqlen, :],
                                                 scale_value, gen_data_params.dtype)
            ref_output[batch_index:(batch_index + 1), :, :, :] = out
            true_out[batch_index:(batch_index + 1), :, :, :] = out_high
        attention_out = ref_output.reshape(batch, 1, numHeads, headDimV).to(gen_data_params.dtype)
        attention_out_true = true_out.reshape(batch, 1, numHeads, v.shape[-1])
        if input_layout == 'BSH':
            attention_out = attention_out.reshape(batch, 1, numHeads * headDimV).to(gen_data_params.dtype)
            attention_out_true = attention_out_true.reshape(batch, 1, numHeads * v.shape[-1])
        return (
            q_tensor,
            k_tensor,
            v_tensor,
            torch.from_numpy(block_table.astype(np.int32)),
            #np.array(gen_data_params.k_seqlen_list).astype(np.int64),  # [512]
            gen_data_params.k_seqlen_list,
            torch.from_numpy(topk_indices.astype(np.int32)),
            attention_out,
            attention_out_true,
            scale_value,
            numHeads,
            numKeyValueHeads,
            selected_block_size,
            selected_block_count,
            block_size)

@register("function_aclnn_nsa_select_attention_infer")
class FunctionNsaSelectAttentionInferApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(FunctionNsaSelectAttentionInferApi, self).__init__(task_result)
        OpsDataset.seed_everything()
        self.data = 1

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        # tensor bf16 fp16
        query = input_data.kwargs["query"]
        query_dtype = query.dtype
        key = input_data.kwargs["key"]
        value = input_data.kwargs["value"]
        topkIndices = input_data.kwargs["topkIndices"]
        attenMask = input_data.kwargs["attenMask"]
        blockTableOptional = input_data.kwargs["blockTableOptional"]
        # 数组 int64
        actualQSeqLenOptional = input_data.kwargs["actualQSeqLenOptional"]
        actualSelKvSeqLenOptional = input_data.kwargs["actualSelKvSeqLenOptional"]
        # char 字符 默认BSND BSH 4/3
        inputLayoutOptional = input_data.kwargs["inputLayoutOptional"]
        # int64
        numHeads = input_data.kwargs["numHeads"]
        numKeyValueHeads = input_data.kwargs["numKeyValueHeads"]
        selectBlockSize = input_data.kwargs["selectBlockSize"]
        selectBlockCount = input_data.kwargs["selectBlockCount"]
        pageBlockSize = input_data.kwargs["pageBlockSize"]
        # double
        scaleValue = input_data.kwargs["scaleValue"]
        # int64
        sparseMode = input_data.kwargs["sparseMode"]

        batch = query.shape[0]
        kv_seqlen = actualSelKvSeqLenOptional[0]
        block_size = pageBlockSize
        kv_heads = numKeyValueHeads
        g_size = numHeads // numKeyValueHeads
        selected_block_size = selectBlockSize

        q_input_value = query.cpu()
        k_input_value = key.cpu()
        v_input_value = value.cpu()
        # print("batch: ", batch)
        # print("kv_seqlen: ", kv_seqlen)
        # print("block_size: ", block_size)
        # print("kv_heads: ", kv_heads)
        # print("g_size: ", g_size)
        # print("selected_block_size: ", selected_block_size)
        # print("str_dtype: ", query_dtype)
        dtype = query_dtype

        q_seqlen = 1
        num_head = kv_heads * g_size  # 64
        num_blocks = batch * ((kv_seqlen + block_size - 1) // block_size)  # 640
        max_kv_seqlen = kv_seqlen
        if inputLayoutOptional == "BSND":
            embedding_size = query.shape[-1]
            embedding_size_v = value.shape[-1]  #
        else:
            embedding_size = query.shape[-1] // numHeads
            embedding_size_v = value.shape[-1] // numKeyValueHeads

        layout = inputLayoutOptional
        q_seqlen_list = [q_seqlen] * batch
        # kv_seqlen_list为实际泛化的值
        #kv_seqlen_list = actualSelKvSeqLenOptional
        # kv_seqlen_list为相同的值，只泛化了一个值
        kv_seqlen_list = [kv_seqlen] * batch
        testObj = TestPagedMLAttention()
        testObj.check_attr(batch, q_seqlen, kv_seqlen, num_blocks, block_size)
        gen_data_params = testObj.GenDataParams(q_seqlen_list, kv_seqlen_list, num_head,
                                                kv_heads, embedding_size, embedding_size_v,
                                                num_blocks, block_size, selected_block_size,
                                                dtype, layout, q_input_value, k_input_value, v_input_value)
        query_tensor, key_tensor, value_tensor, block_table, kv_seqlen_out, topk_indices, atten_out_golden, atten_out_high_golden, scale, num_heads, num_key_value_heads, selected_block_size, selected_block_count, block_size = testObj.calc_data(
            gen_data_params)

        # print("atten_out_golden", atten_out_golden, atten_out_golden.dtype)
        # print("atten_out_high_golden", atten_out_high_golden, atten_out_high_golden.dtype)

        # return atten_out_high_golden.to(query_dtype)
        return atten_out_golden.to(query_dtype)

    def init_by_input_data(self, input_data: InputDataset):

        if self.device == "pyaclnn":
            # print("进入pyaclnn")
            # tensor bf16 fp16
            query = input_data.kwargs["query"]
            query_dtype = query.dtype
            key = input_data.kwargs["key"]
            value = input_data.kwargs["value"]
            topkIndices = input_data.kwargs["topkIndices"]
            attenMask = input_data.kwargs["attenMask"]
            blockTableOptional = input_data.kwargs["blockTableOptional"]
            # 数组 int64
            actualQSeqLenOptional = input_data.kwargs["actualQSeqLenOptional"]
            actualSelKvSeqLenOptional = input_data.kwargs["actualSelKvSeqLenOptional"]
            # char 字符 默认BSND BSH 4/3
            inputLayoutOptional = input_data.kwargs["inputLayoutOptional"]
            # int64
            numHeads = input_data.kwargs["numHeads"]
            numKeyValueHeads = input_data.kwargs["numKeyValueHeads"]
            selectBlockSize = input_data.kwargs["selectBlockSize"]
            selectBlockCount = input_data.kwargs["selectBlockCount"]
            pageBlockSize = input_data.kwargs["pageBlockSize"]
            # double
            scaleValue = input_data.kwargs["scaleValue"]
            # int64
            sparseMode = input_data.kwargs["sparseMode"]

            batch = query.shape[0]
            kv_seqlen = actualSelKvSeqLenOptional[0]
            block_size = pageBlockSize
            kv_heads = numKeyValueHeads
            g_size = numHeads // numKeyValueHeads
            selected_block_size = selectBlockSize

            q_input_value = query.cpu()
            k_input_value = key.cpu()
            v_input_value = value.cpu()
            # print("batch: ", batch)
            # print("kv_seqlen: ", kv_seqlen)
            # print("block_size: ", block_size)
            # print("kv_heads: ", kv_heads)
            # print("g_size: ", g_size)
            # print("selected_block_size: ", selected_block_size)
            # print("str_dtype: ", query_dtype)
            dtype = query_dtype

            q_seqlen = 1
            num_head = kv_heads * g_size  # 64
            num_blocks = batch * ((kv_seqlen + block_size - 1) // block_size)  # 640
            # print("num_blocks", num_blocks)
            # print("k_shape", key.shape)
            max_kv_seqlen = kv_seqlen
            if inputLayoutOptional == "BSND":
                embedding_size = query.shape[-1]
                embedding_size_v = value.shape[-1]  #
            else:
                embedding_size = query.shape[-1] // numHeads
                embedding_size_v = value.shape[-1] // numKeyValueHeads
            layout = inputLayoutOptional
            q_seqlen_list = [q_seqlen] * batch
            # kv_seqlen_list为实际泛化的值
            #kv_seqlen_list = actualSelKvSeqLenOptional
            # kv_seqlen_list为相同的值，只泛化了一个值
            kv_seqlen_list = [kv_seqlen] * batch
            testObj = TestPagedMLAttention()
            testObj.check_attr(batch, q_seqlen, kv_seqlen, num_blocks, block_size)
            gen_data_params = testObj.GenDataParams(q_seqlen_list, kv_seqlen_list, num_head,
                                                    kv_heads, embedding_size, embedding_size_v,
                                                    num_blocks, block_size, selected_block_size,
                                                    dtype, layout, q_input_value, k_input_value, v_input_value)
            # print("gen_data_params", gen_data_params.__dict__)
            query_tensor, key_tensor, value_tensor, block_table, kv_seqlen_out, topk_indices, atten_out_golden, atten_out_high_golden, scale, num_heads, num_key_value_heads, selected_block_size, selected_block_count, block_size = testObj.calc_data(
                gen_data_params)
            actual_seq_q_len = kv_seqlen_list
            actual_sel_seq_kv_len = kv_seqlen_list
            input_data.kwargs["query"] = query_tensor.npu()
            input_data.kwargs["key"] = key_tensor.npu()
            input_data.kwargs["value"] = value_tensor.npu()
            input_data.kwargs["topkIndices"] = topk_indices.npu()
            # input_data.kwargs["attenMask"] = attenMask.npu()
            input_data.kwargs["blockTableOptional"] = block_table.npu()

            input_data.kwargs["actualQSeqLenOptional"] = actual_seq_q_len
            #kv_seqlen_out = kv_seqlen_out.tolist()
            input_data.kwargs["actualSelKvSeqLenOptional"] = kv_seqlen_out

            # input_data.kwargs["inputLayoutOptional"] = inputLayoutOptional

            input_data.kwargs["numHeads"] = num_heads
            input_data.kwargs["numKeyValueHeads"] = num_key_value_heads
            input_data.kwargs["selectBlockSize"] = selected_block_size
            input_data.kwargs["selectBlockCount"] = selected_block_count
            input_data.kwargs["pageBlockSize"] = block_size
            input_data.kwargs["scaleValue"] = scale
            # input_data.kwargs["sparseMode"] = sparseMode
