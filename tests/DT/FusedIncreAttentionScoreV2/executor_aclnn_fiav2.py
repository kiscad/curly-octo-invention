# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
import torch
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
import logging
import numpy as np
import aclnnFuseInferAttentionScoreV2Golden as fia_v2

@register("executor_fused_infer_attention_score_v2")
class fusedInferAttentionScoreApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(fusedInferAttentionScoreApi, self).__init__(task_result)
    
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        output = fia_v2.aclnn_op_func_ifa_cpu(input_data)
        logging.info(f"golden output :{output}")
        return output

@register("executor_aclnn_fused_infer_attention_score_v2")
class aclnnFusedInferAttentionScoreApi(AclnnBaseApi):
    def __init__(self, task_result: TaskResult, backend):
        super(aclnnFusedInferAttentionScoreApi, self).__init__(task_result, backend)
    
    def init_by_input_data(self, input_data: InputDataset):
        input_args = []  # 算子的入参列表
        input_args, output_packages = super().init_by_input_data(input_data)
        output_packages = []  # 算子的出参数据包列表
        input_args.pop()
        output_packages.append(input_args[-2])
        return input_args, output_packages

    def __call__(self):
        self.backend.aclnn_x_get_workspace_size()
        self.backend.aclnn_x()

    def after_call(self, input_args, output_packages):
        output = []
        for output_pack in output_packages:
            logging.info(f"output_pack aclnn output : {output_pack}")
            output.append(self.acl_tensor_to_torch(output_pack))
            logging.info(f"aclnn output : {output}") 
        return output