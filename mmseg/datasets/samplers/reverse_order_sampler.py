from mmengine.registry import DATA_SAMPLERS
import numpy as np
import mmcv
import torch
from torch.utils.data import Sampler
from typing import Iterator, Optional, Sized

@DATA_SAMPLERS.register_module()
class ReverseOrderSampler(Sampler):
    """按原始文件顺序的逆序生成索引"""
    
    def __init__(self, dataset, seed=None):  # 参数名必须为dataset
        super().__init__(dataset)
        self.dataset = dataset
        self.num_samples = len(dataset)  # 使用dataset而非data_source
        self.seed = seed
    
    def __iter__(self):
        # 生成逆序索引 [n-1, n-2, ..., 0]
        return iter(torch.arange(self.num_samples-1, -1, -1).tolist())
    
    def __len__(self):
        return self.num_samples