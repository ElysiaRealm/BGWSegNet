# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule

from mmseg.registry import MODELS
from mmseg.models.decode_heads.decode_head import BaseDecodeHead
from mmseg.utils import OptConfigType


@MODELS.register_module()
class PiDiNetHead(BaseDecodeHead):
    """
    PiDiNet decoder head.
    This decoder head is the implementation of PiDiNet for semantic segmentation.
    
    Args:
        in_channels (list[int]): Number of input channels per scale.
        channels (int): Number of channels for the output feature map.
        num_classes (int): Number of classes.
        norm_cfg (dict): Config dict for normalization layer. Default: dict(type='BN').
        act_cfg (dict): Config dict for activation layer. Default: dict(type='ReLU').
        align_corners (bool): align_corners argument of F.interpolate. Default: False.
        loss_decode (dict): Config of loss type. Default: dict(type='CrossEntropyLoss').
        init_cfg (dict): Config dict for initialization. Default: None.
    """
    
    def __init__(self,
                 in_channels,
                 channels,
                 num_classes,
                 norm_cfg=dict(type='BN'),
                 act_cfg=dict(type='ReLU'),
                 align_corners=False,
                 loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
                 init_cfg=None,
                 **kwargs):
        super(PiDiNetHead, self).__init__(
            in_channels=sum(in_channels),  # 将所有尺度的通道数相加
            channels=channels,
            num_classes=num_classes,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            align_corners=align_corners,
            loss_decode=loss_decode,
            init_cfg=init_cfg,
            **kwargs)
        
        # 保存原始的in_channels列表
        self.in_channels_list = in_channels
        self.align_corners = align_corners
        
        # 为每个尺度创建卷积模块
        self.scale_convs = nn.ModuleList()
        for in_channel in in_channels:
            self.scale_convs.append(
                ConvModule(
                    in_channel,
                    channels,
                    kernel_size=3,
                    padding=1,
                    norm_cfg=norm_cfg,
                    act_cfg=act_cfg))
        
        # 融合模块
        self.fusion_conv = ConvModule(
            channels * len(in_channels),
            channels,
            kernel_size=1,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg)
    
    def forward(self, inputs):
        """
        Forward function.
        
        Args:
            inputs (list[Tensor]): List of multi-level features, each with
                shape (N, C_i, H_i, W_i), where C_i is the number of channels
                at level i.
                
        Returns:
            Tensor: The output segmentation map with shape (N, num_classes, H, W).
        """
        print(f"Decode head inputs: {[x.shape for x in inputs]}")
        # 确保输入是列表或元组
        assert isinstance(inputs, (list, tuple))
        assert len(inputs) == len(self.in_channels_list)
        
        # 获取输出尺寸（使用最小尺度特征图的尺寸）
        x = inputs[0]
        output_size = x.size()[2:]
        
        # 处理每个尺度的特征
        feats = []
        for i, x in enumerate(inputs):
            # 应用卷积
            feat = self.scale_convs[i](x)
            # 上采样到相同尺寸
            if i > 0:
                feat = F.interpolate(
                    feat,
                    size=output_size,
                    mode='bilinear',
                    align_corners=self.align_corners)
            feats.append(feat)
        
        # 拼接所有特征
        feats = torch.cat(feats, dim=1)
        
        # 融合特征
        output = self.fusion_conv(feats)
        
        # 分类器
        output = self.cls_seg(output)
        
        return output