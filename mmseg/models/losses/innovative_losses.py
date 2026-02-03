# Copyright (c) OpenMMLab. All rights reserved.
# Innovative Loss Functions for Semantic Segmentation

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Union, Optional
import numpy as np

from mmseg.registry import MODELS
from .utils import weight_reduce_loss


@MODELS.register_module()
class BoundaryAwareLoss(nn.Module):
    """边界感知损失函数
    
    结合语义分割损失和边界检测损失，提高边界分割精度
    
    Args:
        semantic_loss_weight (float): 语义损失权重. Defaults to 1.0.
        boundary_loss_weight (float): 边界损失权重. Defaults to 0.5.
        boundary_kernel_size (int): 边界检测卷积核大小. Defaults to 3.
        reduction (str): 损失缩减方式. Defaults to 'mean'.
        loss_name (str): 损失名称. Defaults to 'loss_boundary_aware'.
    """
    
    def __init__(self,
                 semantic_loss_weight=1.0,
                 boundary_loss_weight=0.5,
                 boundary_kernel_size=3,
                 reduction='mean',
                 loss_name='loss_boundary_aware',
                 loss_weight=1.0):
        super().__init__()
        self.semantic_loss_weight = semantic_loss_weight
        self.boundary_loss_weight = boundary_loss_weight
        self.reduction = reduction
        self._loss_name = loss_name
        self.loss_weight = loss_weight
        
        # 边界检测卷积核 (Sobel算子)
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32)
        
        self.register_buffer('sobel_x', sobel_x.view(1, 1, 3, 3))
        self.register_buffer('sobel_y', sobel_y.view(1, 1, 3, 3))
        
    def extract_boundaries(self, mask):
        """提取边界信息（数值稳定版本）"""
        # 转换为浮点型
        mask = mask.float()
        
        # 应用Sobel算子
        grad_x = F.conv2d(mask, self.sobel_x, padding=1)
        grad_y = F.conv2d(mask, self.sobel_y, padding=1)
        
        # 计算梯度幅值（添加小常数避免数值不稳定）
        boundary = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        
        # 检查NaN和Inf
        if torch.isnan(boundary).any() or torch.isinf(boundary).any():
            boundary = torch.zeros_like(boundary)
            
        return boundary
    
    def forward(self, pred, target, **kwargs):
        """前向传播
        
        Args:
            pred (torch.Tensor): 预测结果 (N, C, H, W)
            target (torch.Tensor): 真实标签 (N, H, W)
        """
        # 语义分割损失 (使用交叉熵)
        semantic_loss = F.cross_entropy(pred, target, reduction=self.reduction)
        
        # 获取预测的类别概率
        pred_prob = F.softmax(pred, dim=1)
        pred_mask = torch.argmax(pred_prob, dim=1, keepdim=True).float()
        target_mask = target.unsqueeze(1).float()
        
        # 提取边界
        pred_boundary = self.extract_boundaries(pred_mask)
        target_boundary = self.extract_boundaries(target_mask)
        
        # 边界损失 (使用MSE)
        boundary_loss = F.mse_loss(pred_boundary, target_boundary, reduction=self.reduction)
        
        # 总损失
        total_loss = (self.semantic_loss_weight * semantic_loss + 
                     self.boundary_loss_weight * boundary_loss)
        
        final_loss = total_loss * self.loss_weight
        
        # 最终NaN检查
        if torch.isnan(final_loss) or torch.isinf(final_loss):
            final_loss = semantic_loss  # 回退到基础损失
            
        return final_loss
    
    def get_base_loss(self, pred, target):
        """
        计算基础损失（数值稳定版本）
        """
        # 检查输入有效性
        if torch.isnan(pred).any() or torch.isinf(pred).any():
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
            
        # 过滤无效标签
        valid_mask = (target >= 0) & (target < pred.size(1))
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
            
        # 计算交叉熵损失
        loss = F.cross_entropy(pred, target, reduction=self.reduction, ignore_index=-1)
        
        # 检查NaN和Inf
        if torch.isnan(loss) or torch.isinf(loss):
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
            
        return loss
    
    @property
    def loss_name(self):
        return self._loss_name


@MODELS.register_module()
class AdaptiveWeightedLoss(nn.Module):
    """自适应权重损失函数
    
    根据类别难度和样本分布动态调整损失权重
    
    Args:
        base_loss (str): 基础损失类型 ('ce', 'focal', 'dice'). Defaults to 'ce'.
        alpha (float): 权重调整强度. Defaults to 0.25.
        beta (float): 难度调整参数. Defaults to 0.75.
        gamma (float): Focal loss gamma参数. Defaults to 2.0.
        reduction (str): 损失缩减方式. Defaults to 'mean'.
        loss_name (str): 损失名称. Defaults to 'loss_adaptive_weighted'.
    """
    
    def __init__(self,
                 base_loss='ce',
                 alpha=0.25,
                 beta=0.75,
                 gamma=2.0,
                 reduction='mean',
                 loss_name='loss_adaptive_weighted',
                 loss_weight=1.0):
        super().__init__()
        self.base_loss = base_loss
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.reduction = reduction
        self._loss_name = loss_name
        self.loss_weight = loss_weight
        
        # 类别频率统计（用于动态权重计算）
        self.register_buffer('class_counts', torch.zeros(1))
        self.register_buffer('total_samples', torch.zeros(1))
        
    def update_class_stats(self, target, num_classes):
        """更新类别统计信息"""
        if self.class_counts.size(0) != num_classes:
            self.class_counts = torch.zeros(num_classes, device=target.device)
            
        # 统计当前batch的类别分布
        for c in range(num_classes):
            count = (target == c).sum().float()
            self.class_counts[c] = self.class_counts[c] * 0.99 + count * 0.01
            
        self.total_samples = self.total_samples * 0.99 + target.numel() * 0.01
        
    def compute_adaptive_weights(self, pred, target):
        """计算自适应权重（数值稳定版本）"""
        num_classes = pred.size(1)
        self.update_class_stats(target, num_classes)
        
        # 计算类别频率（添加更大的稳定常数）
        class_freq = self.class_counts / (self.total_samples + 1e-6)
        class_freq = torch.clamp(class_freq, min=1e-6, max=1.0)
        
        # 计算预测置信度
        pred_prob = F.softmax(pred, dim=1)
        confidence = torch.max(pred_prob, dim=1)[0]
        confidence = torch.clamp(confidence, min=1e-6, max=1.0 - 1e-6)
        
        # 计算难度权重（低置信度 = 高难度）
        difficulty_weight = (1 - confidence) ** self.beta
        difficulty_weight = torch.clamp(difficulty_weight, min=1e-6, max=10.0)
        
        # 计算类别平衡权重
        balance_weight = (1 / (class_freq + 1e-6)) ** self.alpha
        balance_weight = torch.clamp(balance_weight, min=1e-6, max=100.0)
        balance_weight = balance_weight[target]
        
        # 组合权重
        adaptive_weight = difficulty_weight * balance_weight
        adaptive_weight = torch.clamp(adaptive_weight, min=1e-6, max=100.0)
        
        # 检查NaN和Inf
        if torch.isnan(adaptive_weight).any() or torch.isinf(adaptive_weight).any():
            adaptive_weight = torch.ones_like(adaptive_weight)
            
        return adaptive_weight
        
    def forward(self, pred, target, **kwargs):
        """前向传播"""
        # 计算自适应权重
        adaptive_weight = self.compute_adaptive_weights(pred, target)
        
        if self.base_loss == 'ce':
            loss = F.cross_entropy(pred, target, reduction='none')
        elif self.base_loss == 'focal':
            ce_loss = F.cross_entropy(pred, target, reduction='none')
            pred_prob = F.softmax(pred, dim=1)
            pt = pred_prob.gather(1, target.unsqueeze(1)).squeeze(1)
            focal_weight = (1 - pt) ** self.gamma
            loss = focal_weight * ce_loss
        elif self.base_loss == 'dice':
            # 简化的Dice损失实现（数值稳定版本）
            pred_prob = F.softmax(pred, dim=1)
            target_onehot = F.one_hot(target, num_classes=pred.size(1)).permute(0, 3, 1, 2).float()
            intersection = (pred_prob * target_onehot).sum(dim=(2, 3))
            union = pred_prob.sum(dim=(2, 3)) + target_onehot.sum(dim=(2, 3))
            dice = (2 * intersection + 1e-6) / (union + 1e-6)
            dice = torch.clamp(dice, min=0.0, max=1.0)
            loss = (1 - dice).mean(dim=1)
            loss = torch.clamp(loss, min=0.0, max=1.0)
        else:
            raise ValueError(f"Unsupported base loss: {self.base_loss}")
            
        # 应用自适应权重
        weighted_loss = loss * adaptive_weight
        
        if self.reduction == 'mean':
            final_loss = weighted_loss.mean() * self.loss_weight
        elif self.reduction == 'sum':
            final_loss = weighted_loss.sum() * self.loss_weight
        else:
            final_loss = weighted_loss * self.loss_weight
            
        # 最终NaN检查
        if torch.isnan(final_loss).any() or torch.isinf(final_loss).any():
            final_loss = F.cross_entropy(pred, target, reduction=self.reduction) * self.loss_weight
            
        return final_loss
    
    @property
    def loss_name(self):
        return self._loss_name


@MODELS.register_module()
class MultiScaleConsistencyLoss(nn.Module):
    """多尺度一致性损失函数
    
    确保不同尺度下的预测结果保持一致性
    
    Args:
        scales (list): 多尺度因子列表. Defaults to [0.5, 1.0, 2.0].
        consistency_weight (float): 一致性损失权重. Defaults to 0.3.
        base_loss_weight (float): 基础损失权重. Defaults to 1.0.
        reduction (str): 损失缩减方式. Defaults to 'mean'.
        loss_name (str): 损失名称. Defaults to 'loss_multiscale_consistency'.
    """
    
    def __init__(self,
                 scales=[0.5, 1.0, 2.0],
                 consistency_weight=0.3,
                 base_loss_weight=1.0,
                 reduction='mean',
                 loss_name='loss_multiscale_consistency',
                 loss_weight=1.0):
        super().__init__()
        self.scales = scales
        self.consistency_weight = consistency_weight
        self.base_loss_weight = base_loss_weight
        self.reduction = reduction
        self._loss_name = loss_name
        self.loss_weight = loss_weight
        
    def get_base_loss(self, pred, target):
        """计算基础损失（数值稳定版本）
        
        Args:
            pred (torch.Tensor): 预测结果 (N, C, H, W)
            target (torch.Tensor): 真实标签 (N, H, W)
        """
        # 检查输入有效性
        if pred.numel() == 0 or target.numel() == 0:
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        
        # 过滤无效标签
        valid_mask = (target >= 0) & (target < pred.size(1))
        if not valid_mask.any():
            return torch.tensor(0.0, device=pred.device, requires_grad=True)
        
        # 使用交叉熵损失
        loss = F.cross_entropy(pred, target, ignore_index=-1, reduction=self.reduction)
        
        # NaN/Inf检查
        if torch.isnan(loss) or torch.isinf(loss):
            loss = torch.tensor(0.0, device=pred.device, requires_grad=True)
        
        return loss
    
    def forward(self, pred, target, **kwargs):
        """前向传播（内存优化版本）
        
        Args:
            pred (torch.Tensor): 预测结果 (N, C, H, W)
            target (torch.Tensor): 真实标签 (N, H, W)
        """
        # 基础损失（原始尺度）- 数值稳定版本
        base_loss = self.get_base_loss(pred, target)
        
        # 限制尺度数量以节省内存
        memory_efficient_scales = [s for s in self.scales if s in [0.5, 1.0, 1.5]][:3]  # 最多使用3个尺度
        
        # 多尺度一致性损失
        consistency_loss = 0
        original_size = pred.shape[2:]
        
        # 获取原始尺度的预测概率（只计算一次）
        with torch.no_grad():
            pred_prob_original = F.softmax(pred, dim=1)
        
        valid_scales = 0
        
        for scale in memory_efficient_scales:
            if scale == 1.0:
                continue
                
            # 限制最大尺寸以避免内存溢出
            scaled_size = [int(original_size[0] * scale), int(original_size[1] * scale)]
            max_size = 512
            if scaled_size[0] > max_size or scaled_size[1] > max_size:
                scale_factor = min(max_size / scaled_size[0], max_size / scaled_size[1])
                scaled_size = [int(scaled_size[0] * scale_factor), int(scaled_size[1] * scale_factor)]
            
            try:
                # 下采样预测
                pred_scaled = F.interpolate(pred, size=scaled_size, mode='bilinear', align_corners=True)
                
                # 获取缩放后的预测概率
                pred_prob_scaled = F.softmax(pred_scaled, dim=1)
                
                # 将缩放后的预测上采样回原始尺寸
                pred_prob_upsampled = F.interpolate(pred_prob_scaled, size=original_size, mode='bilinear', align_corners=True)
                
                # 计算一致性损失（使用更稳定的MSE而不是KL散度）
                mse_loss = F.mse_loss(pred_prob_upsampled, pred_prob_original)
                consistency_loss += mse_loss
                valid_scales += 1
                
                # 清理中间变量以释放内存
                del pred_scaled, pred_prob_scaled, pred_prob_upsampled
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                
            except RuntimeError as e:
                # 如果内存不足，跳过当前尺度
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
                    continue
                else:
                    raise e
            
        # 平均一致性损失
        if valid_scales > 0:
            consistency_loss = consistency_loss / valid_scales
        else:
            consistency_loss = torch.tensor(0.0, device=pred.device)
        
        # 检查一致性损失的数值稳定性
        if torch.isnan(consistency_loss) or torch.isinf(consistency_loss):
            consistency_loss = torch.tensor(0.0, device=pred.device)
        
        # 总损失
        total_loss = (self.base_loss_weight * base_loss + 
                     self.consistency_weight * consistency_loss)
        
        final_loss = total_loss * self.loss_weight
        
        # 最终数值稳定性检查
        if torch.isnan(final_loss) or torch.isinf(final_loss):
            final_loss = base_loss * self.loss_weight
        
        return final_loss
    
    @property
    def loss_name(self):
        return self._loss_name


@MODELS.register_module()
class ContrastiveBoundaryLoss(nn.Module):
    """对比边界损失函数
    
    使用对比学习思想增强边界区域的特征表示
    
    Args:
        temperature (float): 对比学习温度参数. Defaults to 0.1.
        boundary_width (int): 边界区域宽度. Defaults to 3.
        contrastive_weight (float): 对比损失权重. Defaults to 0.4.
        base_loss_weight (float): 基础损失权重. Defaults to 1.0.
        reduction (str): 损失缩减方式. Defaults to 'mean'.
        loss_name (str): 损失名称. Defaults to 'loss_contrastive_boundary'.
    """
    
    def __init__(self,
                 temperature=0.1,
                 boundary_width=3,
                 contrastive_weight=0.4,
                 base_loss_weight=1.0,
                 reduction='mean',
                 loss_name='loss_contrastive_boundary',
                 loss_weight=1.0):
        super().__init__()
        self.temperature = temperature
        self.boundary_width = boundary_width
        self.contrastive_weight = contrastive_weight
        self.base_loss_weight = base_loss_weight
        self.reduction = reduction
        self._loss_name = loss_name
        self.loss_weight = loss_weight
        
    def extract_boundary_mask(self, target):
        """提取边界掩码（数值稳定版本）"""
        # 使用形态学操作提取边界
        kernel = torch.ones(1, 1, self.boundary_width, self.boundary_width, device=target.device)
        kernel_sum = kernel.sum()
        
        # 膨胀操作
        target_float = target.unsqueeze(1).float()
        dilated = F.conv2d(target_float, kernel, padding=self.boundary_width//2)
        dilated = (dilated > 1e-6).float()
        
        # 腐蚀操作
        eroded = F.conv2d(target_float, kernel, padding=self.boundary_width//2)
        eroded = (torch.abs(eroded - kernel_sum) < 1e-6).float()
        
        # 边界 = 膨胀 - 腐蚀
        boundary_mask = (dilated - eroded).squeeze(1)
        boundary_mask = torch.clamp(boundary_mask, min=0.0, max=1.0)
        
        return boundary_mask > 0.5
        
    def compute_contrastive_loss(self, features, target, boundary_mask):
        """计算对比损失（内存优化版本）"""
        B, C, H, W = features.shape
        
        # 限制处理的边界像素数量以节省内存
        max_boundary_pixels = 512  # 限制最多处理的边界像素数
        
        contrastive_loss = 0.0
        valid_batches = 0
        
        for b in range(B):
            # 获取当前batch的边界像素
            boundary_mask_b = boundary_mask[b]  # [H, W]
            boundary_indices = torch.where(boundary_mask_b.view(-1) > 0)[0]
            
            if len(boundary_indices) == 0:
                continue
                
            # 如果边界像素太多，随机采样以节省内存
            if len(boundary_indices) > max_boundary_pixels:
                perm = torch.randperm(len(boundary_indices), device=boundary_indices.device)
                boundary_indices = boundary_indices[perm[:max_boundary_pixels]]
            
            # 获取边界像素的特征和标签
            features_b = features[b].view(C, -1).t()  # [HW, C]
            target_b = target[b].view(-1)  # [HW]
            
            boundary_features = features_b[boundary_indices]  # [N_boundary, C]
            boundary_labels = target_b[boundary_indices]  # [N_boundary]
            
            N = boundary_features.shape[0]
            if N < 2:  # 需要至少2个边界像素才能计算对比损失
                continue
                
            # 归一化特征
            boundary_features = F.normalize(boundary_features, dim=1)
                
            # 分块计算相似度矩阵以节省内存
            chunk_size = min(128, N)  # 每次处理的像素数
            batch_contrastive_loss = 0.0
            valid_chunks = 0
            
            for i in range(0, N, chunk_size):
                end_i = min(i + chunk_size, N)
                chunk_features = boundary_features[i:end_i]  # [chunk_size, C]
                chunk_labels = boundary_labels[i:end_i]  # [chunk_size]
                
                # 计算当前chunk与所有边界像素的相似度
                similarity = torch.mm(chunk_features, boundary_features.t()) / self.temperature  # [chunk_size, N]
                
                # 创建正样本掩码
                labels_eq = chunk_labels.unsqueeze(1) == boundary_labels.unsqueeze(0)  # [chunk_size, N]
                
                # 移除自己与自己的相似度
                self_mask = torch.zeros_like(labels_eq, dtype=torch.bool)
                for j in range(len(chunk_labels)):
                    if i + j < N:
                        self_mask[j, i + j] = True
                
                positive_mask = labels_eq.float() * (~self_mask).float()
                negative_mask = (~self_mask).float()
                
                # 计算对比损失
                exp_sim = torch.exp(similarity)
                
                # 正样本的概率
                positive_exp = exp_sim * positive_mask
                positive_sum = positive_exp.sum(dim=1, keepdim=True)
                
                # 所有样本的概率（除了自己）
                all_exp = exp_sim * negative_mask
                all_sum = all_exp.sum(dim=1, keepdim=True)
                
                # 避免除零和数值不稳定
                positive_sum = torch.clamp(positive_sum, min=1e-6)
                all_sum = torch.clamp(all_sum, min=1e-6)
                
                # 只对有正样本的像素计算损失
                valid_mask = positive_sum.squeeze() > 1e-6
                if valid_mask.sum() > 0:
                    ratio = positive_sum[valid_mask] / all_sum[valid_mask]
                    ratio = torch.clamp(ratio, min=1e-6, max=1.0 - 1e-6)
                    chunk_loss = -torch.log(ratio).mean()
                    
                    # 检查NaN和Inf
                    if not (torch.isnan(chunk_loss) or torch.isinf(chunk_loss)):
                        batch_contrastive_loss += chunk_loss
                        valid_chunks += 1
                    
            if valid_chunks > 0:
                contrastive_loss += batch_contrastive_loss / valid_chunks
                valid_batches += 1
            
        return contrastive_loss / valid_batches if valid_batches > 0 else torch.tensor(0.0, device=features.device)
        
    def forward(self, pred, target, features=None, **kwargs):
        """前向传播
        
        Args:
            pred (torch.Tensor): 预测结果 (N, C, H, W)
            target (torch.Tensor): 真实标签 (N, H, W)
            features (torch.Tensor, optional): 特征图 (N, C, H, W)
        """
        # 基础损失
        base_loss = F.cross_entropy(pred, target, reduction=self.reduction)
        
        # 如果没有提供特征图，使用预测结果作为特征
        if features is None:
            features = pred
            
        # 提取边界掩码
        boundary_mask = self.extract_boundary_mask(target)
        
        # 计算对比损失
        contrastive_loss = self.compute_contrastive_loss(features, target, boundary_mask)
        
        # 总损失
        total_loss = (self.base_loss_weight * base_loss + 
                     self.contrastive_weight * contrastive_loss)
        
        final_loss = total_loss * self.loss_weight
        
        # 最终NaN检查
        if torch.isnan(final_loss) or torch.isinf(final_loss):
            final_loss = base_loss * self.loss_weight
        
        return final_loss
    
    @property
    def loss_name(self):
        return self._loss_name
