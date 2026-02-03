# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule

from mmseg.registry import MODELS
from ..utils import resize
from .decode_head import BaseDecodeHead


class CDC(nn.Module):
    """Central Difference Convolution module used in CDCNet.

    Args:
        kernel_size (int): Kernel size for central difference convolution.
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
        
        # 中心差异卷积用于处理差异特征
        self.diff_conv = ConvModule(
            self.in_channels,
            self.channels,
            kernel_size=self.kernel_size,
            padding=self.kernel_size // 2,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg)
        
        # 融合卷积用于融合标准特征和差异特征
        self.fusion_conv = ConvModule(
            self.channels * 2,
            self.channels,
            kernel_size=1,
            padding=0,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg)

    def forward(self, x):
        """Forward function."""
        # 标准卷积处理
        conv_feat = self.conv(x)
        
        # 计算中心差异
        batch_size, channels, height, width = x.size()
        
        # 创建中心差异特征图 - 8个方向的差异
        # 水平方向差异
        x_h_left = F.pad(x, (1, 0, 0, 0))[:, :, :, :-1]
        x_h_right = F.pad(x, (0, 1, 0, 0))[:, :, :, 1:]
        x_h_diff = (x_h_right - x) + (x - x_h_left)
        
        # 垂直方向差异
        x_v_top = F.pad(x, (0, 0, 1, 0))[:, :, :-1, :]
        x_v_bottom = F.pad(x, (0, 0, 0, 1))[:, :, 1:, :]
        x_v_diff = (x_v_bottom - x) + (x - x_v_top)
        
        # 对角线方向差异 - 左上到右下
        x_d1_topleft = F.pad(x, (1, 0, 1, 0))[:, :, :-1, :-1]
        x_d1_bottomright = F.pad(x, (0, 1, 0, 1))[:, :, 1:, 1:]
        x_d1_diff = (x_d1_bottomright - x) + (x - x_d1_topleft)
        
        # 对角线方向差异 - 右上到左下
        x_d2_topright = F.pad(x, (0, 1, 1, 0))[:, :, :-1, 1:]
        x_d2_bottomleft = F.pad(x, (1, 0, 0, 1))[:, :, 1:, :-1]
        x_d2_diff = (x_d2_bottomleft - x) + (x - x_d2_topright)
        
        # 组合所有方向的差异
        diff = x_h_diff + x_v_diff + x_d1_diff + x_d2_diff
        
        # 使用差异卷积处理差异特征
        diff_feat = self.diff_conv(diff)
        
        # 融合标准卷积特征和差异特征
        fused_feat = torch.cat([conv_feat, diff_feat], dim=1)
        output = self.fusion_conv(fused_feat)
        
        return output


@MODELS.register_module()
class CDCNetHead(BaseDecodeHead):
    """Central Difference Convolutional Network for Semantic Segmentation.

    This head uses central difference convolution to enhance the model's ability
    to capture fine-grained details and edge information.

    Args:
        cdc_kernel_sizes (tuple[int]): Kernel sizes for CDC modules.
        multi_scale_fusion (bool): Whether to use multi-scale feature fusion.
    """

    def __init__(self, cdc_kernel_sizes=(3, 5, 7), multi_scale_fusion=True, **kwargs):
        super().__init__(**kwargs)
        assert isinstance(cdc_kernel_sizes, (list, tuple))
        self.cdc_kernel_sizes = cdc_kernel_sizes
        self.multi_scale_fusion = multi_scale_fusion
        
        # 计算每个CDC模块的通道数，确保总和为self.channels
        num_modules = len(self.cdc_kernel_sizes)
        base_channels = self.channels // num_modules
        remainder = self.channels % num_modules
        
        # 创建多个不同核大小的CDC模块
        cdc_modules = []
        for i, kernel_size in enumerate(self.cdc_kernel_sizes):
            # 为最后一个模块分配额外的通道以确保总和为self.channels
            out_channels = base_channels + (1 if i < remainder else 0)
            cdc_modules.append(
                CDC(kernel_size,
                    self.in_channels,
                    out_channels,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg))
        self.cdc_modules = nn.ModuleList(cdc_modules)
        
        # 如果使用多尺度特征融合，创建额外的卷积层
        if self.multi_scale_fusion:
            self.scale_convs = nn.ModuleList()
            for i in range(len(self.cdc_kernel_sizes)):
                self.scale_convs.append(
                    ConvModule(
                        base_channels + (1 if i < remainder else 0),
                        base_channels + (1 if i < remainder else 0),
                        3,
                        padding=1,
                        conv_cfg=self.conv_cfg,
                        norm_cfg=self.norm_cfg,
                        act_cfg=self.act_cfg))
        
        # 瓶颈层用于处理连接后的特征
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
        
        # 处理每个CDC模块
        cdc_outs = []
        for i, cdc_module in enumerate(self.cdc_modules):
            feat = cdc_module(x)
            if self.multi_scale_fusion:
                # 应用额外的卷积处理以增强多尺度特征
                feat = self.scale_convs[i](feat)
            cdc_outs.append(feat)
        
        # 连接所有CDC模块的输出
        cdc_outs = torch.cat(cdc_outs, dim=1)
        
        # 确保通道数匹配
        if cdc_outs.size(1) != self.channels:
            cdc_outs = ConvModule(
                cdc_outs.size(1),
                self.channels,
                1,
                padding=0,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg)(cdc_outs)
        
        # 通过瓶颈层处理
        output = self.bottleneck(cdc_outs)
        
        # 分类
        output = self.cls_seg(output)
        
        return output