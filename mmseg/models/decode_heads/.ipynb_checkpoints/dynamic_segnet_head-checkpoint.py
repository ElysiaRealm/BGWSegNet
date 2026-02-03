# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
from mmcv.cnn import ConvModule

from mmseg.registry import MODELS
from ..utils import DynamicConv
from .decode_head import BaseDecodeHead


@MODELS.register_module()
class DynamicSegNetHead(BaseDecodeHead):
    """The head for DynamicSegNet with dynamic convolution.

    This head is the implementation of
    `SegNet: A Deep Convolutional Encoder-Decoder Architecture for Image
    Segmentation <https://arxiv.org/abs/1511.00561>`_ with dynamic convolution.

    Args:
        num_kernels (int): Number of dynamic kernels. Default: 4.
        temperature (float): Temperature coefficient for dynamic convolution.
            Default: 31.
    """

    def __init__(self, num_kernels=4, temperature=31, **kwargs):
        super().__init__(**kwargs)
        self.num_kernels = num_kernels
        self.temperature = temperature
        self._init_layers()

    def _init_layers(self):
        """Initialize layers of the dynamic segnet head."""
        # 使用动态卷积替代普通卷积
        self.dynamic_conv = DynamicConv(
            in_channels=self.in_channels,
            out_channels=self.channels,
            kernel_size=3,
            stride=1,
            padding=1,
            num_kernels=self.num_kernels,
            temperature=self.temperature,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg)
            
        # 分类器
        self.conv_seg = nn.Conv2d(self.channels, self.num_classes, kernel_size=1)

    def forward(self, inputs):
        """Forward function for dynamic segnet head.

        Args:
            inputs (list[Tensor]): List of multi-level img features.

        Returns:
            Tensor: The output of dynamic segnet head.
        """
        # 使用最后一个特征图作为输入
        x = inputs[-1]
        
        # 应用动态卷积
        x = self.dynamic_conv(x)
        
        # 分类
        output = self.cls_seg(x)
        
        return output