# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule, Scale
from torch import Tensor

from mmseg.registry import MODELS
from mmseg.utils import SampleList, add_prefix
from ..utils import SelfAttentionBlock as _SelfAttentionBlock
from .decode_head import BaseDecodeHead


class CDC(nn.Module):
    """Central Difference Convolution module used in DCDNet.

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
        # 创建中心差异特征图
        # 水平方向差异
        x_h_left = F.pad(x, (1, 0, 0, 0))[:, :, :, :-1]
        x_h_right = F.pad(x, (0, 1, 0, 0))[:, :, :, 1:]
        x_h_diff = (x_h_right - x) + (x - x_h_left)
        
        # 垂直方向差异
        x_v_top = F.pad(x, (0, 0, 1, 0))[:, :, :-1, :]
        x_v_bottom = F.pad(x, (0, 0, 0, 1))[:, :, 1:, :]
        x_v_diff = (x_v_bottom - x) + (x - x_v_top)
        
        # 组合水平和垂直差异
        diff = x_h_diff + x_v_diff
        
        # 使用差异卷积处理差异特征
        diff_feat = self.diff_conv(diff)
        
        # 融合标准卷积特征和差异特征
        fused_feat = torch.cat([conv_feat, diff_feat], dim=1)
        output = self.fusion_conv(fused_feat)
        
        return output


class PAM(_SelfAttentionBlock):
    """Position Attention Module (PAM)

    Args:
        in_channels (int): Input channels of key/query feature.
        channels (int): Output channels of key/query transform.
    """

    def __init__(self, in_channels, channels):
        super().__init__(
            key_in_channels=in_channels,
            query_in_channels=in_channels,
            channels=channels,
            out_channels=in_channels,
            share_key_query=False,
            query_downsample=None,
            key_downsample=None,
            key_query_num_convs=1,
            key_query_norm=False,
            value_out_num_convs=1,
            value_out_norm=False,
            matmul_norm=False,
            with_out=False,
            conv_cfg=None,
            norm_cfg=None,
            act_cfg=None)

        self.gamma = Scale(0)

    def forward(self, x):
        """Forward function."""
        out = super().forward(x, x)

        out = self.gamma(out) + x
        return out


class CAM(nn.Module):
    """Channel Attention Module (CAM)"""

    def __init__(self):
        super().__init__()
        self.gamma = Scale(0)

    def forward(self, x):
        """Forward function."""
        batch_size, channels, height, width = x.size()
        proj_query = x.view(batch_size, channels, -1)
        proj_key = x.view(batch_size, channels, -1).permute(0, 2, 1)
        energy = torch.bmm(proj_query, proj_key)
        energy_new = torch.max(
            energy, -1, keepdim=True)[0].expand_as(energy) - energy
        attention = F.softmax(energy_new, dim=-1)
        proj_value = x.view(batch_size, channels, -1)

        out = torch.bmm(attention, proj_value)
        out = out.view(batch_size, channels, height, width)

        out = self.gamma(out) + x
        return out


@MODELS.register_module()
class DCDNetHead(BaseDecodeHead):
    """Dual-Cross Central Difference Network for Semantic Segmentation.

    This head combines central difference convolution with dual attention mechanism.

    Args:
        cdc_kernel_sizes (tuple[int]): Kernel sizes for CDC modules.
        pam_channels (int): The channels of Position Attention Module(PAM).
    """

    def __init__(self, cdc_kernel_sizes=(3, 5, 7), pam_channels=64, **kwargs):
        super().__init__(**kwargs)
        assert isinstance(cdc_kernel_sizes, (list, tuple))
        self.cdc_kernel_sizes = cdc_kernel_sizes
        self.pam_channels = pam_channels
        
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
        
        # 瓶颈层用于处理连接后的特征
        self.bottleneck = ConvModule(
            self.channels,
            self.channels,
            kernel_size=3,
            padding=1,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg)
        
        # 位置注意力模块
        self.pam = PAM(self.channels, self.pam_channels)
        
        # 通道注意力模块
        self.cam = CAM()
        
        # 融合卷积
        self.fusion_conv = ConvModule(
            self.channels * 2,
            self.channels,
            kernel_size=1,
            padding=0,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg)

    def forward(self, inputs):
        """Forward function."""
        x = self._transform_inputs(inputs)
        
        # 处理每个CDC模块并连接它们的输出
        cdc_outs = []
        for cdc_module in self.cdc_modules:
            cdc_outs.append(cdc_module(x))
        
        # 连接所有CDC模块的输出
        cdc_outs = torch.cat(cdc_outs, dim=1)
        
        # 确保通道数匹配
        if cdc_outs.size(1) != self.channels:
            cdc_outs = ConvModule(
                cdc_outs.size(1),
                self.channels,
                kernel_size=1,
                padding=0,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg)(cdc_outs)
        
        # 通过瓶颈层处理
        feat = self.bottleneck(cdc_outs)
        
        # 应用位置注意力
        pam_feat = self.pam(feat)
        
        # 应用通道注意力
        cam_feat = self.cam(feat)
        
        # 融合两种注意力特征
        fused_feat = torch.cat([pam_feat, cam_feat], dim=1)
        output = self.fusion_conv(fused_feat)
        
        # 最终分类
        output = self.cls_seg(output)
        
        return output