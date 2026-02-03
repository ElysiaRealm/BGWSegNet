# from mmengine.registry import DATA_SAMPLERS
# import numpy as np
# import mmcv
# import torch
# from torch.utils.data import Sampler
# from typing import Iterator, Optional, Sized

# @DATA_SAMPLERS.register_module()
# class CropAwareSampler(Sampler):
#     def __init__(self, dataset, crop_class=2, boost_factor=2, shuffle=True, seed=None):
#         self.dataset = dataset
#         self.crop_class = crop_class
#         self.boost_factor = boost_factor
#         self.shuffle = shuffle
#         self.seed = seed
        
#         # 构建索引库
#         self.crop_indices = []
#         self.non_crop_indices = []
        
#         # 使用新的数据加载接口
#         for idx in range(len(dataset)):
#             # 获取数据信息
#             data_info = dataset.get_data_info(idx)
#             # 直接加载分割图
#             seg_map = mmcv.imread(
#                 data_info['seg_map_path'], 
#                 flag='unchanged',
#                 backend='pillow'
#             )
            
#             # 判断是否包含作物类别
#             if self.crop_class in np.unique(seg_map):
#                 self.crop_indices.append(idx)
#             else:
#                 self.non_crop_indices.append(idx)
        
#         # 初始化随机数生成器
#         self.rng = np.random.RandomState(seed)
#         if self.shuffle:
#             self.rng.shuffle(self.crop_indices)
#             self.rng.shuffle(self.non_crop_indices)
        
#         # 当前遍历位置
#         self.crop_pos = 0
#         self.non_crop_pos = 0
    
#     def __iter__(self) -> Iterator[int]:
#         # 初始化计数器
#         samples_yielded = 0
#         total_samples = len(self.dataset)
        
#         while samples_yielded < total_samples:
#             if np.random.rand() < 0.7 and len(self.crop_indices) > 0:
#                 if self.shuffle:
#                     # 如果已经遍历完所有crop样本，重新打乱
#                     if self.crop_idx >= len(self.crop_indices):
#                         np.random.shuffle(self.crop_indices)
#                         self.crop_idx = 0
#                     idx = self.crop_indices[self.crop_idx]
#                     self.crop_idx += 1
#                 else:
#                     idx = np.random.choice(self.crop_indices)
#             else:
#                 if self.shuffle:
#                     # 如果已经遍历完所有non-crop样本，重新打乱
#                     if self.non_crop_idx >= len(self.non_crop_indices):
#                         np.random.shuffle(self.non_crop_indices)
#                         self.non_crop_idx = 0
#                     idx = self.non_crop_indices[self.non_crop_idx]
#                     self.non_crop_idx += 1
#                 else:
#                     idx = np.random.choice(self.non_crop_indices)
            
#             samples_yielded += 1
#             yield idx
    
#     def __len__(self):
#         # 返回一个epoch中的样本数量
#         return len(self.dataset)

from mmengine.registry import DATA_SAMPLERS
import numpy as np
import mmcv
import torch
from torch.utils.data import Sampler
from typing import Iterator, Optional, Sized

@DATA_SAMPLERS.register_module()
class CropAwareSampler(Sampler):
    def __init__(self, dataset, crop_class=2, boost_factor=10, shuffle=True, seed=None):
        self.dataset = dataset
        self.boost_factor = boost_factor
        self.shuffle = shuffle
        self.seed = seed
        
        # 构建Crop样本索引库
        self.crop_indices = []
        self.non_crop_indices = []
        for idx in range(len(dataset)):
            ann = dataset.get_data_info(idx)
            seg_map = mmcv.imread(ann['seg_map_path'], 'unchanged')
            if (seg_map == crop_class).any():
                self.crop_indices.append(idx)
            else:
                self.non_crop_indices.append(idx)
        
        # 确保至少有一个样本
        if len(self.crop_indices) == 0 and len(self.non_crop_indices) == 0:
            raise ValueError('No valid samples found in the dataset')
        
        # 计算采样概率
        self.base_prob = 1 / len(dataset)
        self.boosted_prob = self.boost_factor / (len(dataset) + (self.boost_factor-1)*len(self.crop_indices))
        
        # 如果启用shuffle，预先打乱索引
        if self.shuffle:
            if len(self.crop_indices) > 0:
                np.random.shuffle(self.crop_indices)
            if len(self.non_crop_indices) > 0:
                np.random.shuffle(self.non_crop_indices)
            self.crop_idx = 0
            self.non_crop_idx = 0
    
    def __iter__(self) -> Iterator[int]:
        # 初始化计数器
        samples_yielded = 0
        total_samples = len(self.dataset)
        
        while samples_yielded < total_samples:
            # 如果没有crop样本，直接从non_crop样本中采样
            if len(self.crop_indices) == 0:
                if self.shuffle:
                    if self.non_crop_idx >= len(self.non_crop_indices):
                        np.random.shuffle(self.non_crop_indices)
                        self.non_crop_idx = 0
                    idx = self.non_crop_indices[self.non_crop_idx]
                    self.non_crop_idx += 1
                else:
                    idx = np.random.choice(self.non_crop_indices)
            # 如果没有non_crop样本，直接从crop样本中采样
            elif len(self.non_crop_indices) == 0:
                if self.shuffle:
                    if self.crop_idx >= len(self.crop_indices):
                        np.random.shuffle(self.crop_indices)
                        self.crop_idx = 0
                    idx = self.crop_indices[self.crop_idx]
                    self.crop_idx += 1
                else:
                    idx = np.random.choice(self.crop_indices)
            # 如果两种样本都有，按概率采样
            else:
                if np.random.rand() < 0.7 and len(self.crop_indices) > 0:
                    if self.shuffle:
                        if self.crop_idx >= len(self.crop_indices):
                            np.random.shuffle(self.crop_indices)
                            self.crop_idx = 0
                        idx = self.crop_indices[self.crop_idx]
                        self.crop_idx += 1
                    else:
                        idx = np.random.choice(self.crop_indices)
                else:
                    if self.shuffle:
                        if self.non_crop_idx >= len(self.non_crop_indices):
                            np.random.shuffle(self.non_crop_indices)
                            self.non_crop_idx = 0
                        idx = self.non_crop_indices[self.non_crop_idx]
                        self.non_crop_idx += 1
                    else:
                        idx = np.random.choice(self.non_crop_indices)
            
            samples_yielded += 1
            yield idx
    
    def __len__(self) -> int:
        return len(self.dataset)