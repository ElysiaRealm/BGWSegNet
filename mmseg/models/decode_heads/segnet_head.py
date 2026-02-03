# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
from mmcv.cnn import ConvModule

from mmseg.registry import MODELS
from .decode_head import BaseDecodeHead


@MODELS.register_module()
class SegNetHead(BaseDecodeHead):
    """The head for SegNet.

    This head is the implementation of
    `SegNet: <https://arxiv.org/abs/1511.00561>`_.

    Args:
        in_channels (int): Number of input channels.
        kernel_size (int): Size of the convolving kernel. Default: 3.
        concat_input (bool): Whether to concatenate the input and output of
            convolutions before classification layer. Default: True.
        dilation (int): The dilation rate for convolution. Default: 1.
        conv_cfg (dict | None): Config of conv layers. Default: None.
        norm_cfg (dict | None): Config of norm layers. Default: dict(type='BN').
        act_cfg (dict): Config of activation layers.
            Default: dict(type='ReLU').
    """

    def __init__(self,
                 in_channels,
                 kernel_size=3,
                 concat_input=True,
                 dilation=1,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 act_cfg=dict(type='ReLU'),
                 **kwargs):
        assert kernel_size > 1 and dilation > 0 and isinstance(dilation, int)
        self.kernel_size = kernel_size
        self.concat_input = concat_input
        self.dilation = dilation
        super().__init__(
            in_channels,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            **kwargs)
        # 显式调用初始化方法
        self._init_layers()  # <-- 添加这行

    def _init_layers(self):
        """Initialize layers of the head."""
        self.convs = nn.Sequential(
            ConvModule(
                self.in_channels,
                self.channels,
                kernel_size=self.kernel_size,
                padding=self.kernel_size // 2,
                dilation=self.dilation,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg),
            ConvModule(
                self.channels,
                self.channels,
                kernel_size=self.kernel_size,
                padding=self.kernel_size // 2,
                dilation=self.dilation,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg))
        if self.concat_input:
            self.conv_cat = ConvModule(
                self.in_channels + self.channels,
                self.channels,
                kernel_size=self.kernel_size,
                padding=self.kernel_size // 2,
                dilation=self.dilation,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg)
        self.conv_seg = nn.Conv2d(self.channels, self.num_classes, kernel_size=1)

    def forward(self, inputs):
        """Forward function."""
        x = self._transform_inputs(inputs)
        output = self.convs(x)
        if self.concat_input:
            output = self.conv_cat(torch.cat([x, output], dim=1))
        output = self.conv_seg(output)
        return output