# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule


class DynamicConv(BaseModule):
    """Dynamic Convolution Module.

    This module is a implementation of dynamic convolution, which generates
    convolutional kernels depending on the input. It's introduced in:
    `Dynamic Convolution: Attention over Convolution Kernels
    <https://arxiv.org/abs/1912.03458>`_

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        kernel_size (int): Size of the convolving kernel. Default: 3.
        stride (int): Stride of the convolution. Default: 1.
        padding (int): Zero-padding added to both sides of the input.
            Default: 1.
        dilation (int): Spacing between kernel elements. Default: 1.
        groups (int): Number of blocked connections from input channels to
            output channels. Default: 1.
        bias (bool): If True, adds a learnable bias to the output.
            Default: True.
        num_kernels (int): Number of dynamic kernels. Default: 4.
        temperature (float): Temperature coefficient that controls the
            softmax of attention. Default: 31.
        conv_cfg (dict | None): Config dict for convolution layer.
            Default: None.
        norm_cfg (dict | None): Config dict for normalization layer.
            Default: None.
        act_cfg (dict | None): Config dict for activation layer.
            Default: dict(type='ReLU').
        init_cfg (dict | list[dict] | None): Initialization config dict.
            Default: None.
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 stride=1,
                 padding=1,
                 dilation=1,
                 groups=1,
                 bias=True,
                 num_kernels=4,
                 temperature=31,
                 conv_cfg=None,
                 norm_cfg=None,
                 act_cfg=dict(type='ReLU'),
                 init_cfg=None):
        super().__init__(init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias
        self.num_kernels = num_kernels
        self.temperature = temperature
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        
        # 创建多个静态卷积核
        self.convs = nn.ModuleList([
            ConvModule(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=bias,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=act_cfg) for _ in range(num_kernels)
        ])
        
        # 注意力机制，用于生成卷积核的权重
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, num_kernels, kernel_size=1, bias=False),
            nn.BatchNorm2d(num_kernels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        """Forward function."""
        # 生成注意力权重
        attention = self.attention(x)
        batch_size, _, height, width = x.size()
        
        # 应用温度系数并进行softmax
        attention = attention.view(batch_size, self.num_kernels, -1)
        attention = F.softmax(attention / self.temperature, dim=1)
        attention = attention.view(batch_size, self.num_kernels, 1, 1, 1)
        
        # 应用每个卷积核并根据注意力权重进行加权
        out = 0
        for i, conv in enumerate(self.convs):
            out += conv(x) * attention[:, i]
            
        return out