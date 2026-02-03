# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from mmseg.registry import MODELS
# from mmseg.models.losses.utils import weight_reduce_loss
# from .dice_loss import DiceLoss
# from .cross_entropy_loss import CrossEntropyLoss

# @MODELS.register_module()
# class CompoundLoss(nn.Module):
#     """混合损失函数：λ * Dice Loss + (1-λ) * CrossEntropy Loss"""

#     def __init__(self,
#                  num_classes=3,
#                  smooth=1e-5,
#                  reduction='mean',
#                  class_weight=None,
#                  loss_weight=1.0,
#                  lambda_dice=0.8):
#         super().__init__()
#         self.num_classes = num_classes
#         self.smooth = smooth
#         self.reduction = reduction
#         self.class_weight = class_weight
#         self.loss_weight = loss_weight
#         self.lambda_dice = lambda_dice  # λ参数
#         self.ce_loss = CrossEntropyLoss(
#             use_sigmoid=False, 
#             class_weight=class_weight,
#             reduction=reduction,
#             loss_weight=1.0
#         )
#         self.dice_loss = DiceLoss(
#             smooth=smooth,
#             ignore_index=None,
#             reduction=reduction,
#             class_weight=class_weight,
#             loss_weight=1.0,
#             avg_non_ignore=False
#         )

#     def forward(self, cls_score, label, weight=None, **kwargs):
#         """损失函数计算"""
#         # 处理分类分数和目标标签
#         if cls_score.shape[1] == 1:
#             cls_score = cls_score[:, 0]  # 二分类任务
#         else:
#             cls_score = cls_score.permute(0, 2, 3, 1).contiguous()  # (B, H, W, C)
        
#         # 交叉熵损失
#         ce_loss = self.ce_loss(cls_score, label)
        
#         # Dice损失
#         dice_loss = self.dice_loss(cls_score, label)
        
#         # 复合损失：λ * Dice + (1-λ) * CrossEntropy
#         compound_loss = self.lambda_dice * dice_loss + (1 - self.lambda_dice) * ce_loss
        
#         # 应用总权重
#         return compound_loss * self.loss_weight

import torch
import torch.nn as nn
from mmseg.registry import MODELS
from mmseg.models.losses import DiceLoss, CrossEntropyLoss
from mmseg.models.losses.utils import weighted_loss

# @MODELS.register_module()
# class CompoundLoss(nn.Module):
#     """混合损失函数：λ * Dice Loss + (1-λ) * CrossEntropy Loss"""

#     def __init__(self,
#                  num_classes=3,
#                  use_sigmoid=False,
#                  class_weight=None,
#                  reduction='mean',
#                  loss_weight=1.0,
#                  lambda_dice=0.8,
#                  eps=1e-7):  # 使用MMSegmentation的标准参数名
#         super().__init__()
#         self.num_classes = num_classes
#         self.reduction = reduction
#         self.class_weight = class_weight
#         self.loss_weight = loss_weight
#         self.lambda_dice = lambda_dice
#         self.eps = eps
        
#         # 使用MMSegmentation的标准损失类
#         self.ce_loss = CrossEntropyLoss(
#             use_sigmoid=use_sigmoid, 
#             class_weight=class_weight,
#             reduction=reduction,
#             loss_weight=1.0
#         )
#         self.dice_loss = DiceLoss(
#             use_sigmoid=use_sigmoid,
#             class_weight=class_weight,
#             reduction=reduction,
#             loss_weight=1.0,
#             eps=eps  # 使用正确的参数名
#         )

#     def forward(self, cls_score, label, weight=None, avg_factor=None, reduction_override=None, **kwargs):
#         # 计算交叉熵损失
#         ce_loss = self.ce_loss(cls_score, label, weight, **kwargs)
        
#         # 计算Dice损失
#         dice_loss = self.dice_loss(cls_score, label, weight, **kwargs)
        
#         # 复合损失：λ * Dice + (1-λ) * CrossEntropy
#         compound_loss = self.lambda_dice * dice_loss + (1 - self.lambda_dice) * ce_loss
        
#         # 应用总权重
#         return compound_loss * self.loss_weight

# import torch
# import torch.nn as nn
# from mmseg.registry import MODELS
# from mmseg.models.losses import DiceLoss, CrossEntropyLoss
# from mmseg.models.losses.utils import weight_reduce_loss

# @MODELS.register_module()
# class CompoundLoss(nn.Module):
#     """混合损失函数：λ * Dice Loss + (1-λ) * CrossEntropy Loss"""

#     def __init__(self,
#                  num_classes=3,
#                  use_sigmoid=False,
#                  reduction='mean',
#                  loss_weight=1.0,
#                  lambda_dice=0.8):
#         super().__init__()
#         self.num_classes = num_classes
#         self.reduction = reduction
#         self.loss_weight = loss_weight
#         self.lambda_dice = lambda_dice
        
#         # 使用MMSegmentation的标准损失类
#         self.ce_loss = CrossEntropyLoss(
#             use_sigmoid=use_sigmoid, 
#             reduction=reduction,
#             loss_weight=1.0
#         )
#         self.dice_loss = DiceLoss(
#             use_sigmoid=use_sigmoid,
#             reduction=reduction,
#             loss_weight=1.0
#         )

#     def forward(self, cls_score, label, weight=None, avg_factor=None, reduction_override=None, **kwargs):
#         # 计算交叉熵损失
#         ce_loss = self.ce_loss(cls_score, label, weight, avg_factor, reduction_override, **kwargs)
        
#         # 计算Dice损失
#         dice_loss = self.dice_loss(cls_score, label, weight, avg_factor, reduction_override, **kwargs)
        
#         # 复合损失：λ * Dice + (1-λ) * CrossEntropy
#         compound_loss = self.lambda_dice * dice_loss + (1 - self.lambda_dice) * ce_loss
        
#         # 应用总权重
#         return compound_loss * self.loss_weight

import torch
import torch.nn as nn
from mmseg.registry import MODELS
from mmseg.models.losses import DiceLoss, CrossEntropyLoss
from mmengine.model import BaseModule

@MODELS.register_module()
class CompoundLoss(BaseModule):  # 继承BaseModule满足框架要求
    """混合损失函数：λ * Dice Loss + (1-λ) * CrossEntropy Loss"""
    
    def __init__(self,
                 use_sigmoid=False,
                 reduction='mean',
                 loss_weight=1.0,
                 lambda_dice=0.8,
                 loss_name='loss_compound',  # 添加必需的loss_name属性
                 **kwargs):
        super().__init__()
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.lambda_dice = lambda_dice
        self.loss_name = loss_name  # 设置loss_name属性
        
        # 使用MMSegmentation的标准损失类
        self.ce_loss = CrossEntropyLoss(
            use_sigmoid=use_sigmoid, 
            reduction=reduction,
            loss_weight=1.0
        )
        self.dice_loss = DiceLoss(
            use_sigmoid=use_sigmoid,
            reduction=reduction,
            loss_weight=1.0
        )

    def forward(self, cls_score, label, weight=None, avg_factor=None, 
                reduction_override=None, **kwargs):
        # 计算交叉熵损失
        ce_loss = self.ce_loss(cls_score, label, weight, avg_factor, 
                               reduction_override, **kwargs)
        
        # 计算Dice损失
        dice_loss = self.dice_loss(cls_score, label, weight, avg_factor, 
                                  reduction_override, **kwargs)
        
        # 复合损失：λ * Dice + (1-λ) * CrossEntropy
        compound_loss = self.lambda_dice * dice_loss + (1 - self.lambda_dice) * ce_loss
        
        # 应用总权重
        return compound_loss * self.loss_weight

# import torch
# import torch.nn as nn
# from mmseg.registry import MODELS
# from mmseg.models.losses import CrossEntropyLoss
# from mmseg.models.losses.utils import weight_reduce_loss

# @MODELS.register_module()
# class CompoundLoss(nn.Module):
#     """MMSegmentation兼容的复合损失函数：λ * Dice Loss + (1-λ) * CrossEntropy Loss"""
    
#     def __init__(self,
#                  use_sigmoid=False,
#                  reduction='mean',
#                  loss_weight=1.0,
#                  lambda_dice=0.8,
#                  class_weight=None,  # 使用MMSegmentation标准参数名
#                  loss_name='loss_compound'):  # 添加loss_name属性
#         super().__init__()
#         self.use_sigmoid = use_sigmoid
#         self.reduction = reduction
#         self.loss_weight = loss_weight
#         self.lambda_dice = lambda_dice
#         self.class_weight = class_weight
#         self.loss_name = loss_name  # 必需属性
        
#         # 使用MMSegmentation的标准交叉熵损失
#         self.ce_loss = CrossEntropyLoss(
#             use_sigmoid=use_sigmoid,
#             reduction='none',  # 需要原始损失值应用权重
#             loss_weight=1.0,
#             class_weight=class_weight  # 正确传递class_weight
#         )

#     def dice_loss(self, pred, target, weight=None):
#         """Dice损失函数实现"""
#         smooth = 1e-5
#         pred = pred.softmax(dim=1)
        
#         # 创建one-hot编码的目标
#         target_onehot = torch.zeros_like(pred)
#         target_onehot.scatter_(1, target.unsqueeze(1), 1)
        
#         intersection = (pred * target_onehot).sum(dim=(2, 3))
#         union = pred.sum(dim=(2, 3)) + target_onehot.sum(dim=(2, 3)) + smooth
        
#         dice_per_class = 1 - (2 * intersection) / union
        
#         # 应用类别权重
#         if self.class_weight is not None:
#             class_weights = torch.tensor(self.class_weight).to(pred.device)
#             weighted_dice = (dice_per_class * class_weights.view(1, -1)).sum(dim=1) / class_weights.sum()
#         else:
#             weighted_dice = dice_per_class.mean(dim=1)
        
#         return weighted_dice.mean()

#     def forward(self, cls_score, label, weight=None, avg_factor=None, reduction_override=None, **kwargs):
#         # 计算交叉熵损失
#         ce_loss = self.ce_loss(cls_score, label, weight, avg_factor, reduction_override, **kwargs)
        
#         # 计算Dice损失
#         dice_loss = self.dice_loss(cls_score, label, weight)
        
#         # 复合损失：λ * Dice + (1-λ) * CrossEntropy
#         compound_loss = self.lambda_dice * dice_loss + (1 - self.lambda_dice) * ce_loss
        
#         # 应用总权重
#         return compound_loss * self.loss_weight

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmseg.registry import MODELS
from mmseg.models.losses import DiceLoss, CrossEntropyLoss

@MODELS.register_module()
class StableCompoundLoss(nn.Module):
    """数值稳定的复合损失函数"""
    
    def __init__(self,
                 num_classes=3,
                 lambda_dice=0.8,
                 loss_weight=1.0,
                 class_weights=[0.2, 3.0, 2.0],  # 土壤,杂草,作物
                 eps=1e-7,
                 loss_name='loss_compound'):
        super().__init__()
        self.num_classes = num_classes
        self.lambda_dice = lambda_dice
        self.loss_weight = loss_weight
        self.class_weights = torch.tensor(class_weights)
        self.eps = eps
        self.loss_name = loss_name
        
        # 基础损失函数
        self.ce_loss = CrossEntropyLoss(reduction='none')
        self.dice_loss = DiceLoss(reduction='none')

    def forward(self, pred, target, weight=None, avg_factor=None, reduction_override=None):
        # 确保预测值数值稳定
        pred = torch.clamp(pred, min=-10, max=10)
        
        # 计算交叉熵损失
        ce_loss = self.ce_loss(pred, target)
        
        # 计算Dice损失
        dice_loss = self.dice_loss(pred, target)
        
        # 应用类别权重
        if self.class_weights is not None:
            weights = self.class_weights.to(target.device)
            weight_map = weights[target.long()]
            ce_loss = ce_loss * weight_map
            dice_loss = dice_loss * weight_map
        
        # 复合损失
        compound_loss = self.lambda_dice * dice_loss.mean() + (1 - self.lambda_dice) * ce_loss.mean()
        
        return compound_loss

