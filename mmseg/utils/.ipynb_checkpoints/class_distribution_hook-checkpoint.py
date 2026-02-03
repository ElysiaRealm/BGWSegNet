import torch
import numpy as np
from mmengine.registry import HOOKS
from mmengine.hooks import Hook
from mmengine.logging import MMLogger

@HOOKS.register_module()
class ClassDistributionHook(Hook):
    """训练过程中统计每个batch的类别分布钩子"""
    
    def __init__(self, num_classes, interval=1):
        """
        初始化钩子
        
        参数:
            num_classes (int): 类别数量
            interval (int): 统计间隔（每隔多少batch统计一次）
        """
        self.num_classes = num_classes
        self.interval = interval
        self.logger = MMLogger.get_current_instance()
        
    def before_run(self, runner):
        """训练开始前初始化统计变量"""
        self.class_counts = np.zeros(self.num_classes, dtype=np.int64)
        self.total_pixels = 0
        self.batch_count = 0
        
    def after_train_iter(self, runner, batch_idx, data_batch, outputs):
        """在每个训练迭代后统计类别分布"""
        # 获取当前batch的标签
        labels = data_batch['data_samples'][0].gt_sem_seg.data
        
        # 统计每个类别的像素数量
        batch_counts = np.zeros(self.num_classes, dtype=np.int64)
        for i in range(self.num_classes):
            batch_counts[i] = torch.sum(labels == i).item()
        
        # 更新全局统计
        self.class_counts += batch_counts
        self.total_pixels += labels.numel()
        self.batch_count += 1
        
        # 每隔interval个batch输出一次统计信息
        if self.batch_count % self.interval == 0:
            self._log_distribution(batch_counts)
    
    def after_train_epoch(self, runner):
        """每个epoch结束后输出全局统计"""
        self.logger.info(f"Epoch {runner.epoch} 全局类别分布:")
        for i, count in enumerate(self.class_counts):
            percentage = count / self.total_pixels * 100
            self.logger.info(f"  类别 {i}: {count} 像素 ({percentage:.2f}%)")
        
        # 重置统计
        self.class_counts = np.zeros(self.num_classes, dtype=np.int64)
        self.total_pixels = 0
        self.batch_count = 0
    
    def _log_distribution(self, batch_counts):
        """输出当前batch的类别分布"""
        total = sum(batch_counts)
        if total == 0:
            return
            
        # 构建分布信息字符串
        dist_info = " | ".join(
            [f"类别 {i}: {count} ({count/total*100:.1f}%)" 
             for i, count in enumerate(batch_counts) if count > 0]
        )
        
        self.logger.info(f"Batch {self.batch_count} 类别分布: {dist_info}")