# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule

from mmseg.registry import MODELS
from ..utils import resize
from .decode_head import BaseDecodeHead


class PDC(nn.Module):
    """Pixel Difference Convolution module used in PDNet.

    Args:
        kernel_size (int): Kernel size for pixel difference convolution.
        in_channels (int): Input channels.
        channels (int): Output channels.
        conv_cfg (dict | None): Config of conv layers.
        norm_cfg (dict | None): Config of norm layers.
        act_cfg (dict): Config of activation layers.
    """

    def __init__(self, kernel_size, in_channels, channels, conv_cfg, norm_cfg,
                 act_cfg):
        super().__init__()
        self.kernel_size = kernel_size
        self.in_channels = in_channels
        self.channels = channels
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        
        # 标准卷积用于处理输入特征
        self.conv = ConvModule(
            self.in_channels,
            self.channels,
            kernel_size=self.kernel_size,
            padding=self.kernel_size // 2,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg)
        
        # 用于处理像素差异的卷积
        self.diff_conv = ConvModule(
            self.in_channels,
            self.channels,
            kernel_size=self.kernel_size,
            padding=self.kernel_size // 2,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg)
        
        # 融合卷积和差异特征的卷积
        self.fusion_conv = ConvModule(
            self.channels * 2,
            self.channels,
            kernel_size=1,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg)

    def forward(self, x):
        """Forward function."""
        # 标准卷积处理
        conv_feat = self.conv(x)
        
        # 计算像素差异
        # 这里使用一个简化的方法来模拟像素差异
        # 在实际实现中，可能需要更复杂的差异计算
        batch_size, channels, height, width = x.size()
        # 创建一个偏移版本的特征图（向右偏移一个像素）
        x_shifted = F.pad(x, (0, 0, 1, 0))[:, :, :-1, :]
        # 计算差异
        diff = x - x_shifted
        # 使用差异卷积处理差异特征
        diff_feat = self.diff_conv(diff)
        
        # 融合标准卷积特征和差异特征
        output = torch.cat([conv_feat, diff_feat], dim=1)
        output = self.fusion_conv(output)
        
        return output


@MODELS.register_module()
class PDNetHead(BaseDecodeHead):
    """Pixel Difference Network for Semantic Segmentation.

    This head is the implementation of PDNet, which uses pixel difference
    convolution to capture detailed intrinsic patterns.

    Args:
        pdc_kernel_sizes (tuple[int]): Kernel sizes for PDC modules.
    """

    def __init__(self, pdc_kernel_sizes=(3, 5, 7), **kwargs):
        super().__init__(**kwargs)
        assert isinstance(pdc_kernel_sizes, (list, tuple))
        self.pdc_kernel_sizes = pdc_kernel_sizes

        # 关键修复：确保每个PDC模块输出之和等于总通道数
        self.pdc_channels = self.channels // len(self.pdc_kernel_sizes)
        remaining_channels = self.channels - self.pdc_channels * (len(self.pdc_kernel_sizes) - 1)
        
        # 创建多个不同核大小的PDC模块
        # pdc_modules = []
        # for kernel_size in self.pdc_kernel_sizes:
        #     pdc_modules.append(
        #         PDC(kernel_size,
        #             self.in_channels,
        #             self.channels // len(self.pdc_kernel_sizes),
        #             conv_cfg=self.conv_cfg,
        #             norm_cfg=self.norm_cfg,
        #             act_cfg=self.act_cfg))
        # self.pdc_modules = nn.ModuleList(pdc_modules)
        pdc_modules = []
        for i, kernel_size in enumerate(self.pdc_kernel_sizes):
            # 最后一个模块使用剩余的所有通道
            ch = remaining_channels if i == len(self.pdc_kernel_sizes) - 1 else self.pdc_channels
            pdc_modules.append(
                PDC(kernel_size,
                    self.in_channels,
                    ch,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg))
        self.pdc_modules = nn.ModuleList(pdc_modules)
        
        # 瓶颈层，用于融合多个PDC模块的输出
        self.bottleneck = ConvModule(
            self.channels,
            self.channels,
            3,
            padding=1,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg)

    def forward(self, inputs):
        """Forward function."""
        x = self._transform_inputs(inputs)
        
        # 处理每个PDC模块并连接它们的输出
        pdc_outs = []
        for pdc_module in self.pdc_modules:
            pdc_outs.append(pdc_module(x))
        
        # 连接所有PDC模块的输出
        pdc_outs = torch.cat(pdc_outs, dim=1)
        
        # 通过瓶颈层处理
        output = self.bottleneck(pdc_outs)
        
        # 分类
        output = self.cls_seg(output)
        
        return output