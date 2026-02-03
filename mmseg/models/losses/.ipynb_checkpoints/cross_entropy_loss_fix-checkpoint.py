# Copyright (c) OpenMMLab. All rights reserved.
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmseg.registry import MODELS
from .utils import get_class_weight, weight_reduce_loss

def reduce_mean(tensor):
    """从多个GPU获取张量的平均值"""
    if not torch.distributed.is_initialized():
        return tensor
    tensor = tensor.clone()
    torch.distributed.all_reduce(tensor.div_(torch.distributed.get_world_size()))
    return tensor

def preprocess_labels(label, num_classes, ignore_index):
    """预处理标签，处理忽略值和超出范围的标签值"""
    # 创建忽略掩码
    ignore_mask = (label == ignore_index)
    
    # 创建有效范围掩码 (0到num_classes-1)
    valid_mask = (label >= 0) & (label < num_classes)
    
    # 处理超出范围的标签值 - 设为背景0
    invalid_mask = ~valid_mask & ~ignore_mask
    if invalid_mask.any():
        print(f"警告: 发现 {invalid_mask.sum()} 个无效标签值(范围:0-{num_classes-1})")
        print(f"无效值范围: {label[invalid_mask].min().item()} - {label[invalid_mask].max().item()}")
        label[invalid_mask] = 0  # 设为背景0
    
    return label, ignore_mask

def cross_entropy(pred,
                  label,
                  weight=None,
                  class_weight=None,
                  reduction='mean',
                  avg_factor=None,
                  ignore_index=-100,
                  avg_non_ignore=False):
    """交叉熵损失函数"""
    # 1. 确保标签和预测在同一设备上
    if label.device != pred.device:
        label = label.to(pred.device)
    
    # 2. 获取实际类别数
    num_classes = pred.shape[1] if pred.dim() == 4 else pred.shape[-1]
    
    # 3. 预处理标签数据
    label, ignore_mask = preprocess_labels(label, num_classes, ignore_index)
    
    # 4. 标签值范围检查 - 仅检查非忽略区域
    if not ignore_mask.all():  # 如果有非忽略区域
        # 提取实际用于训练的标签
        train_labels = label[~ignore_mask]
        
        if train_labels.numel() > 0:
            min_val = train_labels.min().item()
            max_val = train_labels.max().item()
            
            # 检查标签范围是否在0到num_classes-1之间
            if min_val < 0 or max_val >= num_classes:
                # 计算标签统计
                unique, counts = torch.unique(label, return_counts=True)
                stats = '\n'.join([f"{val}: {count}" for val, count in zip(unique, counts)])
                
                raise RuntimeError(
                    f"发现无效标签值! 有效范围应为0-{num_classes-1}, "
                    f"实际最小值={min_val}, 最大值={max_val}\n"
                    f"标签统计:\n{stats}"
                )
    
    # class_weight 是每个类别的手动缩放权重
    # 如果是给定的，必须是大小为C的张量
    loss = F.cross_entropy(
        pred,
        label,
        weight=class_weight,
        reduction='none',
        ignore_index=ignore_index)

    # 应用权重并进行归约
    # 仅对非忽略元素的平均损失
    # PyTorch官方的cross_entropy仅对非忽略元素平均损失
    # 参考: https://github.com/pytorch/pytorch/blob/56b43f4fec1f76953f15a627694d4bba34588969/torch/nn/functional.py#L2660
    if (avg_factor is None) and reduction == 'mean':
        if class_weight is None:
            if avg_non_ignore:
                avg_factor = (~ignore_mask).sum().item()
            else:
                avg_factor = label.numel()

        else:
            # 平均因子应考虑类别权重
            label_weights = torch.stack([class_weight[cls] for cls in label]).to(device=class_weight.device)

            if avg_non_ignore:
                label_weights[ignore_mask] = 0
            avg_factor = label_weights.sum()

    if weight is not None:
        weight = weight.float()
    loss = weight_reduce_loss(
        loss, weight=weight, reduction=reduction, avg_factor=avg_factor)

    return loss

# 其余函数保持不变...

@MODELS.register_module()
class CrossEntropyLossFix(nn.Module):
    """交叉熵损失模块"""
    
    def __init__(self,
                 use_sigmoid=False,
                 use_mask=False,
                 reduction='mean',
                 class_weight=None,
                 loss_weight=1.0,
                 loss_name='loss_ce',
                 avg_non_ignore=False):
        super().__init__()
        assert (use_sigmoid is False) or (use_mask is False)
        self.use_sigmoid = use_sigmoid
        self.use_mask = use_mask
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.class_weight = get_class_weight(class_weight)
        self.avg_non_ignore = avg_non_ignore
        if not self.avg_non_ignore and self.reduction == 'mean':
            warnings.warn(
                '默认的``avg_non_ignore``是False，如果你希望忽略某些标签并仅对非忽略标签平均损失，'
                '这与PyTorch官方的交叉熵一致，请设置``avg_non_ignore=True``。')

        if self.use_sigmoid:
            self.cls_criterion = binary_cross_entropy
        elif self.use_mask:
            self.cls_criterion = mask_cross_entropy
        else:
            self.cls_criterion = cross_entropy
        self._loss_name = loss_name

    def extra_repr(self):
        """额外的表示"""
        s = f'avg_non_ignore={self.avg_non_ignore}'
        return s

    def forward(self,
                cls_score,
                label,
                weight=None,
                avg_factor=None,
                reduction_override=None,
                ignore_index=-100,
                **kwargs):
        """前向函数"""
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (reduction_override if reduction_override else self.reduction)
        if self.class_weight is not None:
            class_weight = cls_score.new_tensor(self.class_weight)
        else:
            class_weight = None
            
        # 对于BCE损失，label < 0是无效的
        loss_cls = self.loss_weight * self.cls_criterion(
            cls_score,
            label,
            weight,
            class_weight=class_weight,
            reduction=reduction,
            avg_factor=avg_factor,
            avg_non_ignore=self.avg_non_ignore,
            ignore_index=ignore_index,
            **kwargs)
        return loss_cls

    @property
    def loss_name(self):
        """损失名称"""
        return self._loss_name