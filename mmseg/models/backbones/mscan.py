# Copyright (c) OpenMMLab. All rights reserved.
# Originally from https://github.com/visual-attention-network/segnext
# Licensed under the Apache License, Version 2.0 (the "License")
import math
import warnings

import torch
import torch.nn as nn
from mmcv.cnn import build_activation_layer, build_norm_layer
from mmcv.cnn.bricks import DropPath
from mmengine.model import BaseModule
from mmengine.model.weight_init import (constant_init, normal_init,
                                        trunc_normal_init)

from mmseg.registry import MODELS

from mmcv.cnn import build_conv_layer, build_norm_layer
from mmengine.model import constant_init, normal_init
# 在已有导入后面添加
import torch.nn.functional as F
from einops import rearrange, einsum
import numpy as np

# export PYTHONPATH=/hy-tmp/mmsegmentation:$PYTHONPATH
# export PYTHONPATH=/Users/sheng/Desktop/train_log/mmsegmentation:$PYTHONPATH
class Mlp(BaseModule):
    """Multi Layer Perceptron (MLP) Module.

    Args:
        in_features (int): The dimension of input features.
        hidden_features (int): The dimension of hidden features.
            Defaults: None.
        out_features (int): The dimension of output features.
            Defaults: None.
        act_cfg (dict): Config dict for activation layer in block.
            Default: dict(type='GELU').
        drop (float): The number of dropout rate in MLP block.
            Defaults: 0.0.
    """

    def __init__(self,
                 in_features,
                 hidden_features=None,
                 out_features=None,
                 act_cfg=dict(type='GELU'),
                 drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Conv2d(in_features, hidden_features, 1)
        self.dwconv = nn.Conv2d(
            hidden_features,
            hidden_features,
            3,
            1,
            1,
            bias=True,
            groups=hidden_features)
        self.act = build_activation_layer(act_cfg)
        self.fc2 = nn.Conv2d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        """Forward function."""

        x = self.fc1(x)

        x = self.dwconv(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)

        return x


class StemConv(BaseModule):
    """Stem Block at the beginning of Semantic Branch.

    Args:
        in_channels (int): The dimension of input channels.
        out_channels (int): The dimension of output channels.
        act_cfg (dict): Config dict for activation layer in block.
            Default: dict(type='GELU').
        norm_cfg (dict): Config dict for normalization layer.
            Defaults: dict(type='SyncBN', requires_grad=True).
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='SyncBN', requires_grad=True)):
        super().__init__()

        self.proj = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels // 2,
                kernel_size=(3, 3),
                stride=(2, 2),
                padding=(1, 1)),
            build_norm_layer(norm_cfg, out_channels // 2)[1],
            build_activation_layer(act_cfg),
            nn.Conv2d(
                out_channels // 2,
                out_channels,
                kernel_size=(3, 3),
                stride=(2, 2),
                padding=(1, 1)),
            build_norm_layer(norm_cfg, out_channels)[1],
        )

    def forward(self, x):
        """Forward function."""

        x = self.proj(x)
        _, _, H, W = x.size()
        x = x.flatten(2).transpose(1, 2)
        return x, H, W


class MSCAAttention(BaseModule):
    """Attention Module in Multi-Scale Convolutional Attention Module (MSCA).

    Args:
        channels (int): The dimension of channels.
        kernel_sizes (list): The size of attention
            kernel. Defaults: [5, [1, 7], [1, 11], [1, 21]].
        paddings (list): The number of
            corresponding padding value in attention module.
            Defaults: [2, [0, 3], [0, 5], [0, 10]].
    """

    def __init__(self,
                 channels,
                 kernel_sizes=[5, [1, 7], [1, 11], [1, 21]],
                 paddings=[2, [0, 3], [0, 5], [0, 10]]):
        super().__init__()
        self.conv0 = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_sizes[0],
            padding=paddings[0],
            groups=channels)

        for i, (kernel_size,
                padding) in enumerate(zip(kernel_sizes[1:], paddings[1:])):
            kernel_size_ = [kernel_size, kernel_size[::-1]]
            padding_ = [padding, padding[::-1]]
            conv_name = [f'conv{i}_1', f'conv{i}_2']
            for i_kernel, i_pad, i_conv in zip(kernel_size_, padding_,
                                               conv_name):
                self.add_module(
                    i_conv,
                    nn.Conv2d(
                        channels,
                        channels,
                        tuple(i_kernel),
                        padding=i_pad,
                        groups=channels))
        self.conv3 = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        """Forward function."""

        u = x.clone()

        attn = self.conv0(x)

        # Multi-Scale Feature extraction
        attn_0 = self.conv0_1(attn)
        attn_0 = self.conv0_2(attn_0)

        attn_1 = self.conv1_1(attn)
        attn_1 = self.conv1_2(attn_1)

        attn_2 = self.conv2_1(attn)
        attn_2 = self.conv2_2(attn_2)

        # 原始代码
        attn = attn + attn_0 + attn_1 + attn_2

        # Channel Mixing
        attn = self.conv3(attn)

        # Convolutional Attention
        x = attn * u

        return x


class MSCAPDCAttention(BaseModule):
    """Multi-Scale Convolutional Attention Module with Pixel Difference Convolution.
    It replaces the original depth-wise strip convolutions with three PDC branches
    with kernel sizes 7, 11, and 21.

    Args:
        channels (int): The dimension of channels.
        kernel_sizes (list): The size of PDC kernels for each branch.
            Defaults: [7, 11, 21].
        paddings (list): The number of corresponding padding value.
            Defaults: [3, 5, 10].
    """

    def __init__(self,
                 channels,
                 kernel_sizes=[7, 11, 21],
                 paddings=[3, 5, 10]):
        super().__init__()
        
        # 初始化三个PDC分支
        for i, (kernel_size, padding) in enumerate(zip(kernel_sizes, paddings)):
            # 标准卷积
            self.add_module(
                f'pdc_conv{i}',
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=kernel_size,
                    padding=padding,
                    groups=channels))
            
            # 差分卷积
            self.add_module(
                f'pdc_diff_conv{i}',
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=kernel_size,
                    padding=padding,
                    groups=channels))

        # 最终的1×1卷积
        self.conv_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        """Forward function."""
        u = x.clone()
        
        # 存储所有分支的特征
        branch_features = []
        
        # 处理每个PDC分支
        for i in range(3):
            # 标准卷积处理
            pdc_conv = getattr(self, f'pdc_conv{i}')
            pdc_conv_feat = pdc_conv(x)
            
            # 计算像素差异
            # 创建一个偏移版本的特征图（向右偏移一个像素）
            x_shifted = F.pad(x, (0, 0, 1, 0))[:, :, :-1, :]
            # 计算差异
            diff = x - x_shifted
            # 使用差异卷积处理差异特征
            pdc_diff_conv = getattr(self, f'pdc_diff_conv{i}')
            pdc_diff_feat = pdc_diff_conv(diff)
            
            # 融合标准卷积特征和差异特征
            branch_features.append(pdc_conv_feat + pdc_diff_feat)
        
        # 融合所有分支特征
        attn = sum(branch_features)
        
        # 通道混合
        attn = self.conv_out(attn)
        
        # 卷积注意力
        x = attn * u
        
        return x



class MSCASpatialAttention(BaseModule):
    """Spatial Attention Module in Multi-Scale Convolutional Attention Module
    (MSCA).

    Args:
        in_channels (int): The dimension of channels.
        attention_kernel_sizes (list): The size of attention
            kernel. Defaults: [5, [1, 7], [1, 11], [1, 21]].
        attention_kernel_paddings (list): The number of
            corresponding padding value in attention module.
            Defaults: [2, [0, 3], [0, 5], [0, 10]].
        act_cfg (dict): Config dict for activation layer in block.
            Default: dict(type='GELU').
    """

    def __init__(self,
                 in_channels,
                 attention_kernel_sizes=[5, [1, 7], [1, 11], [1, 21]],
                 attention_kernel_paddings=[2, [0, 3], [0, 5], [0, 10]],
                 act_cfg=dict(type='GELU')):
        super().__init__()
        self.proj_1 = nn.Conv2d(in_channels, in_channels, 1)
        self.activation = build_activation_layer(act_cfg)
        self.spatial_gating_unit = MSCAAttention(in_channels,
                                                 attention_kernel_sizes,
                                                 attention_kernel_paddings)
        self.proj_2 = nn.Conv2d(in_channels, in_channels, 1)

    def forward(self, x):
        """Forward function."""

        shorcut = x.clone()
        x = self.proj_1(x)
        x = self.activation(x)
        x = self.spatial_gating_unit(x)
        x = self.proj_2(x)
        x = x + shorcut
        return x


class MSCAPDCSpatialAttention(BaseModule):
    """Spatial Attention Module with Pixel Difference Convolution.

    Args:
        in_channels (int): The dimension of channels.
        kernel_sizes (list): The size of PDC kernels for each branch.
            Defaults: [7, 11, 21].
        paddings (list): The number of corresponding padding value.
            Defaults: [3, 5, 10].
        act_cfg (dict): Config dict for activation layer in block.
            Default: dict(type='GELU').
    """

    def __init__(self,
                 in_channels,
                 kernel_sizes=[7, 11, 21],
                 paddings=[3, 5, 10],
                 act_cfg=dict(type='GELU')):
        super().__init__()
        self.proj_1 = nn.Conv2d(in_channels, in_channels, 1)
        self.activation = build_activation_layer(act_cfg)
        self.spatial_gating_unit = MSCAPDCAttention(in_channels,
                                                   kernel_sizes,
                                                   paddings)
        self.proj_2 = nn.Conv2d(in_channels, in_channels, 1)

    def forward(self, x):
        """Forward function."""

        shorcut = x.clone()
        x = self.proj_1(x)
        x = self.activation(x)
        x = self.spatial_gating_unit(x)
        x = self.proj_2(x)
        x = x + shorcut
        return x


class MSCABlock(BaseModule):
    """Basic Multi-Scale Convolutional Attention Block. It leverage the large-
    kernel attention (LKA) mechanism to build both channel and spatial
    attention. In each branch, it uses two depth-wise strip convolutions to
    approximate standard depth-wise convolutions with large kernels. The kernel
    size for each branch is set to 7, 11, and 21, respectively.

    Args:
        channels (int): The dimension of channels.
        attention_kernel_sizes (list): The size of attention
            kernel. Defaults: [5, [1, 7], [1, 11], [1, 21]].
        attention_kernel_paddings (list): The number of
            corresponding padding value in attention module.
            Defaults: [2, [0, 3], [0, 5], [0, 10]].
        mlp_ratio (float): The ratio of multiple input dimension to
            calculate hidden feature in MLP layer. Defaults: 4.0.
        drop (float): The number of dropout rate in MLP block.
            Defaults: 0.0.
        drop_path (float): The ratio of drop paths.
            Defaults: 0.0.
        act_cfg (dict): Config dict for activation layer in block.
            Default: dict(type='GELU').
        norm_cfg (dict): Config dict for normalization layer.
            Defaults: dict(type='SyncBN', requires_grad=True).
    """

    def __init__(self,
                 channels,               
                 attention_kernel_sizes=[5, [1, 7], [1, 11], [1, 21]],
                 attention_kernel_paddings=[2, [0, 3], [0, 5], [0, 10]],
                 mlp_ratio=4.,
                 drop=0.,
                 drop_path=0.,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='SyncBN', requires_grad=True)):
        super().__init__()
        self.norm1 = build_norm_layer(norm_cfg, channels)[1]
        self.attn = MSCASpatialAttention(channels, attention_kernel_sizes,
                                         attention_kernel_paddings, act_cfg)
        self.drop_path = DropPath(
            drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = build_norm_layer(norm_cfg, channels)[1]
        mlp_hidden_channels = int(channels * mlp_ratio)
        self.mlp = Mlp(
            in_features=channels,
            hidden_features=mlp_hidden_channels,
            act_cfg=act_cfg,
            drop=drop)
        layer_scale_init_value = 1e-2
        self.layer_scale_1 = nn.Parameter(
            layer_scale_init_value * torch.ones(channels), requires_grad=True)
        self.layer_scale_2 = nn.Parameter(
            layer_scale_init_value * torch.ones(channels), requires_grad=True)

    def forward(self, x, H, W):
        """Forward function."""

        B, N, C = x.shape
        x = x.permute(0, 2, 1).view(B, C, H, W)
        x = x + self.drop_path(
            self.layer_scale_1.unsqueeze(-1).unsqueeze(-1) *
            self.attn(self.norm1(x)))
        x = x + self.drop_path(
            self.layer_scale_2.unsqueeze(-1).unsqueeze(-1) *
            self.mlp(self.norm2(x)))
        x = x.view(B, C, N).permute(0, 2, 1)
        return x


class MSCAPDCBlock(BaseModule):
    """Multi-Scale Convolutional Attention Block with Pixel Difference Convolution.
    It replaces the original depth-wise strip convolutions with three PDC branches
    with kernel sizes 7, 11, and 21.

    Args:
        channels (int): The dimension of channels.
        kernel_sizes (list): The size of PDC kernels for each branch.
            Defaults: [7, 11, 21].
        paddings (list): The number of corresponding padding value.
            Defaults: [3, 5, 10].
        mlp_ratio (float): The ratio of multiple input dimension to
            calculate hidden feature in MLP layer. Defaults: 4.0.
        drop (float): The number of dropout rate in MLP block.
            Defaults: 0.0.
        drop_path (float): The ratio of drop paths.
            Defaults: 0.0.
        act_cfg (dict): Config dict for activation layer in block.
            Default: dict(type='GELU').
        norm_cfg (dict): Config dict for normalization layer.
            Defaults: dict(type='SyncBN', requires_grad=True).
    """

    def __init__(self,
                 channels,               
                 kernel_sizes=[7, 11, 21],
                 paddings=[3, 5, 10],
                 mlp_ratio=4.,
                 drop=0.,
                 drop_path=0.,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='SyncBN', requires_grad=True)):
        super().__init__()
        self.norm1 = build_norm_layer(norm_cfg, channels)[1]
        self.attn = MSCAPDCSpatialAttention(channels, kernel_sizes,
                                           paddings, act_cfg)
        self.drop_path = DropPath(
            drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = build_norm_layer(norm_cfg, channels)[1]
        mlp_hidden_channels = int(channels * mlp_ratio)
        self.mlp = Mlp(
            in_features=channels,
            hidden_features=mlp_hidden_channels,
            act_cfg=act_cfg,
            drop=drop)
        layer_scale_init_value = 1e-2
        self.layer_scale_1 = nn.Parameter(
            layer_scale_init_value * torch.ones(channels), requires_grad=True)
        self.layer_scale_2 = nn.Parameter(
            layer_scale_init_value * torch.ones(channels), requires_grad=True)

    def forward(self, x, H, W):
        """Forward function."""

        B, N, C = x.shape
        x = x.permute(0, 2, 1).view(B, C, H, W)
        x = x + self.drop_path(
            self.layer_scale_1.unsqueeze(-1).unsqueeze(-1) *
            self.attn(self.norm1(x)))
        x = x + self.drop_path(
            self.layer_scale_2.unsqueeze(-1).unsqueeze(-1) *
            self.mlp(self.norm2(x)))
        x = x.view(B, C, N).permute(0, 2, 1)
        return x


class OverlapPatchEmbed(BaseModule):
    """Image to Patch Embedding.

    Args:
        patch_size (int): The patch size.
            Defaults: 7.
        stride (int): Stride of the convolutional layer.
            Default: 4.
        in_channels (int): The number of input channels.
            Defaults: 3.
        embed_dims (int): The dimensions of embedding.
            Defaults: 768.
        norm_cfg (dict): Config dict for normalization layer.
            Defaults: dict(type='SyncBN', requires_grad=True).
    """

    def __init__(self,
                 patch_size=7,
                 stride=4,
                 in_channels=3,
                 embed_dim=768,
                 norm_cfg=dict(type='SyncBN', requires_grad=True)):
        super().__init__()

        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=patch_size // 2)
        self.norm = build_norm_layer(norm_cfg, embed_dim)[1]

    def forward(self, x):
        """Forward function."""

        x = self.proj(x)
        _, _, H, W = x.shape
        x = self.norm(x)

        x = x.flatten(2).transpose(1, 2)

        return x, H, W


@MODELS.register_module()
class MSCAN(BaseModule):
    """SegNeXt Multi-Scale Convolutional Attention Network (MCSAN) backbone.

    This backbone is the implementation of `SegNeXt: Rethinking
    Convolutional Attention Design for Semantic
    Segmentation <https://arxiv.org/abs/2209.08575>`_.
    Inspiration from https://github.com/visual-attention-network/segnext.

    Args:
        in_channels (int): The number of input channels. Defaults: 3.
        embed_dims (list[int]): Embedding dimension.
            Defaults: [64, 128, 256, 512].
        mlp_ratios (list[int]): Ratio of mlp hidden dim to embedding dim.
            Defaults: [4, 4, 4, 4].
        drop_rate (float): Dropout rate. Defaults: 0.
        drop_path_rate (float): Stochastic depth rate. Defaults: 0.
        depths (list[int]): Depths of each Swin Transformer stage.
            Default: [3, 4, 6, 3].
        num_stages (int): MSCAN stages. Default: 4.
        attention_kernel_sizes (list): Size of attention kernel in
            Attention Module (Figure 2(b) of original paper).
            Defaults: [5, [1, 7], [1, 11], [1, 21]].
        attention_kernel_paddings (list): Size of attention paddings
            in Attention Module (Figure 2(b) of original paper).
            Defaults: [2, [0, 3], [0, 5], [0, 10]].
        norm_cfg (dict): Config of norm layers.
            Defaults: dict(type='SyncBN', requires_grad=True).
        pretrained (str, optional): model pretrained path.
            Default: None.
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None.
    """

    def __init__(self,
                 in_channels=3,
                 embed_dims=[64, 128, 256, 512],
                 mlp_ratios=[4, 4, 4, 4],
                 drop_rate=0.,
                 drop_path_rate=0.,
                 depths=[3, 4, 6, 3],
                 num_stages=4,
                 # ------
                 attention_kernel_sizes=[5, [1, 7], [1, 11], [1, 21]],
                 attention_kernel_paddings=[2, [0, 3], [0, 5], [0, 10]],
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='SyncBN', requires_grad=True),
                 pretrained=None,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)

        assert not (init_cfg and pretrained), \
            'init_cfg and pretrained cannot be set at the same time'
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        elif pretrained is not None:
            raise TypeError('pretrained must be a str or None')

        self.depths = depths
        self.num_stages = num_stages
        self.embed_dims = embed_dims  # 添加embed_dims属性

        dpr = [
            x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))
        ]  # stochastic depth decay rule
        cur = 0

        for i in range(num_stages):
            if i == 0:
                patch_embed = StemConv(3, embed_dims[0], norm_cfg=norm_cfg)
            else:
                patch_embed = OverlapPatchEmbed(
                    patch_size=7 if i == 0 else 3,
                    stride=4 if i == 0 else 2,
                    in_channels=in_channels if i == 0 else embed_dims[i - 1],
                    embed_dim=embed_dims[i],
                    norm_cfg=norm_cfg)

            block = nn.ModuleList([
                MSCABlock(
                    channels=embed_dims[i],
                    attention_kernel_sizes=attention_kernel_sizes,
                    attention_kernel_paddings=attention_kernel_paddings,
                    mlp_ratio=mlp_ratios[i],
                    drop=drop_rate,
                    drop_path=dpr[cur + j],
                    act_cfg=act_cfg,
                    norm_cfg=norm_cfg) for j in range(depths[i])
            ])
            
            norm = nn.LayerNorm(embed_dims[i])
            cur += depths[i]

            setattr(self, f'patch_embed{i + 1}', patch_embed)
            setattr(self, f'block{i + 1}', block)
            setattr(self, f'norm{i + 1}', norm)

    def init_weights(self):
        """Initialize modules of MSCAN."""

        print('init cfg', self.init_cfg)
        if self.init_cfg is None:
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    trunc_normal_init(m, std=.02, bias=0.)
                elif isinstance(m, nn.LayerNorm):
                    constant_init(m, val=1.0, bias=0.)
                elif isinstance(m, nn.Conv2d):
                    fan_out = m.kernel_size[0] * m.kernel_size[
                        1] * m.out_channels
                    fan_out //= m.groups
                    normal_init(
                        m, mean=0, std=math.sqrt(2.0 / fan_out), bias=0)
        else:
            super().init_weights()

    def forward(self, x):
        """Forward function."""

        B = x.shape[0]
        outs = []

        for i in range(self.num_stages):
            patch_embed = getattr(self, f'patch_embed{i + 1}')
            block = getattr(self, f'block{i + 1}')
            norm = getattr(self, f'norm{i + 1}')
            x, H, W = patch_embed(x)
            for blk in block:
                x = blk(x, H, W)
            x = norm(x)
            x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
            outs.append(x)

        return outs

class MSCAPDCTripleContMixAttention(BaseModule):
    """Attention Module combining PDC and Triple ContMix branches for enhanced feature extraction.
    
    Args:
        channels (int): The dimension of channels.
        kernel_size (int): The size of PDC kernel.
        padding (int): The padding for PDC kernel.
        contmix_kernel_sizes (list): Kernel sizes for ContMix branches.
        contmix_groups_list (list): Groups for ContMix branches.
    """

    def __init__(self,
                 channels,
                 kernel_size=5,
                 padding=2,
                 contmix_kernel_sizes=[3, 5, 7],
                 contmix_groups_list=[2, 4, 8]):
        super().__init__()
        
        # 像素差分卷积(PDC)替代原始MSCA的深度可分离卷积
        self.pdc_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=channels)
            
        # 像素差分计算
        self.pdc_diff_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=channels)
        
        # 三个ContMix分支的参数
        self.contmix_kernel_sizes = contmix_kernel_sizes
        self.contmix_groups_list = contmix_groups_list
        
        # 为每个分支创建组件
        for i, (kernel_size, groups) in enumerate(zip(contmix_kernel_sizes, contmix_groups_list)):
            # 缩放因子
            setattr(self, f'scale_{i}', (channels // groups) ** -0.5)
            
            # 查询投影
            setattr(self, f'weight_query_{i}', nn.Sequential(
                nn.Conv2d(channels, channels//2, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels//2),
            ))
            
            # 键投影
            setattr(self, f'weight_key_{i}', nn.Sequential(
                nn.AdaptiveAvgPool2d(7),
                nn.Conv2d(channels, channels//2, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels//2),
            ))
            
            # 值投影
            setattr(self, f'weight_value_{i}', nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
            ))
            
            # 权重投影
            setattr(self, f'weight_proj_{i}', 
                    nn.Conv2d(49, kernel_size**2, kernel_size=1))
            
            # 融合投影
            setattr(self, f'fusion_proj_{i}', nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(channels),
            ))
            
            # 特征融合参数
            setattr(self, f'contmix_scale_{i}', 
                    nn.Parameter(torch.ones(1) * 0.1))
        
        # 最终的1×1卷积
        self.conv3 = nn.Conv2d(channels, channels, 1)

    def _apply_contmix_branch(self, x, branch_idx):
        """应用单个ContMix分支"""
        B, C, H, W = x.shape
        kernel_size = self.contmix_kernel_sizes[branch_idx]
        groups = self.contmix_groups_list[branch_idx]
        scale = getattr(self, f'scale_{branch_idx}')
        
        # 获取查询、键、值
        query = getattr(self, f'weight_query_{branch_idx}')(x) * scale
        key = getattr(self, f'weight_key_{branch_idx}')(x)
        value = getattr(self, f'weight_value_{branch_idx}')(x)
        
        # 重塑为适合注意力计算的形状
        query = rearrange(query, 'b (g c) h w -> b g c (h w)', g=groups)
        key = rearrange(key, 'b (g c) h w -> b g c (h w)', g=groups)
        
        # 计算亲和力矩阵
        weight = einsum(query, key, 'b g c n, b g c l -> b g n l')
        weight = rearrange(weight, 'b g n l -> b l g n').contiguous()
        
        # 生成动态卷积核
        weight = getattr(self, f'weight_proj_{branch_idx}')(weight)
        weight = rearrange(weight, 'b l g (h w) -> b g h w l', h=H, w=W)
        
        # 应用softmax归一化
        weight = torch.softmax(weight, dim=-1)
        
        # 重塑值张量
        value = rearrange(value, 'b (g c) h w -> b g c h w', g=groups)
        
        # 应用动态卷积
        pad = kernel_size // 2
        H_o = H - 2 * pad
        W_o = W - 2 * pad
        
        # 展开值张量
        v = rearrange(value, 'b g c h w -> b (g c) h w')
        v = F.unfold(v, kernel_size=kernel_size).reshape(B, -1, H_o, W_o)
        v = F.pad(v, (pad, pad, pad, pad), mode='replicate')
        v = rearrange(v, 'b (g c k) h w -> b g c h w k', 
                     g=groups, k=kernel_size**2, h=H, w=W)
        
        # 应用动态卷积
        contmix_feat = einsum(weight, v, 'b g h w k, b g c h w k -> b g h w c')
        contmix_feat = rearrange(contmix_feat, 'b g h w c -> b (g c) h w', h=H, w=W)
        contmix_feat = getattr(self, f'fusion_proj_{branch_idx}')(contmix_feat)
        
        return contmix_feat

    def forward(self, x):
        """Forward function."""
        u = x.clone()
        B, C, H, W = x.shape
        
        # 像素差分卷积(PDC)特征提取
        # 标准卷积处理
        pdc_conv_feat = self.pdc_conv(x)
        
        # 计算像素差异
        # 创建一个偏移版本的特征图（向右偏移一个像素）
        x_shifted = F.pad(x, (0, 0, 1, 0))[:, :, :-1, :]
        # 计算差异
        diff = x - x_shifted
        # 使用差异卷积处理差异特征
        pdc_diff_feat = self.pdc_diff_conv(diff)
        
        # 融合标准卷积特征和差异特征
        pdc_feat = pdc_conv_feat + pdc_diff_feat
        
        # 应用三个ContMix分支
        contmix_feat_0 = self._apply_contmix_branch(x, 0)
        contmix_feat_1 = self._apply_contmix_branch(x, 1)
        contmix_feat_2 = self._apply_contmix_branch(x, 2)
        
        # 融合所有特征
        attn = pdc_feat + \
               getattr(self, 'contmix_scale_0') * contmix_feat_0 + \
               getattr(self, 'contmix_scale_1') * contmix_feat_1 + \
               getattr(self, 'contmix_scale_2') * contmix_feat_2
        
        # 通道混合
        attn = self.conv3(attn)
        
        # 卷积注意力
        x = attn * u
        
        return x


class MSCAContMixAttention(BaseModule):
    """Attention Module combining MSCA and ContMix for enhanced feature extraction.
    
    Args:
        channels (int): The dimension of channels.
        kernel_sizes (list): The size of attention kernel.
        paddings (list): The number of corresponding padding value.
        contmix_kernel_size (int): Kernel size for ContMix branch.
        contmix_groups (int): Number of groups for ContMix branch.
    """

    def __init__(self,
                 channels,
                 kernel_sizes=[5, [1, 7], [1, 11], [1, 21]],
                 paddings=[2, [0, 3], [0, 5], [0, 10]],
                 contmix_kernel_size=5,
                 contmix_groups=4):
        super().__init__()
        # 原始MSCA的深度可分离卷积
        self.conv0 = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_sizes[0],
            padding=paddings[0],
            groups=channels)

        # 原始MSCA的多分支深度可分离条带卷积
        for i, (kernel_size,
                padding) in enumerate(zip(kernel_sizes[1:], paddings[1:])):
            kernel_size_ = [kernel_size, kernel_size[::-1]]
            padding_ = [padding, padding[::-1]]
            conv_name = [f'conv{i}_1', f'conv{i}_2']
            for i_kernel, i_pad, i_conv in zip(kernel_size_, padding_,
                                               conv_name):
                self.add_module(
                    i_conv,
                    nn.Conv2d(
                        channels,
                        channels,
                        tuple(i_kernel),
                        padding=i_pad,
                        groups=channels))
        
        # ContMix分支的实现
        self.contmix_kernel_size = contmix_kernel_size
        self.contmix_groups = contmix_groups
        self.scale = (channels // contmix_groups) ** -0.5
        
        # 查询和键的投影
        self.weight_query = nn.Sequential(
            nn.Conv2d(channels, channels//2, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels//2),
        )
        self.weight_key = nn.Sequential(
            nn.AdaptiveAvgPool2d(7),  # 使用7×7的区域中心
            nn.Conv2d(channels, channels//2, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels//2),
        )
        
        # 值的投影
        self.weight_value = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        
        # 权重投影
        self.weight_proj = nn.Conv2d(49, contmix_kernel_size**2, kernel_size=1)
        
        # 融合投影
        self.fusion_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        
        # 最终的1×1卷积（原始MSCA的第三部分）
        self.conv3 = nn.Conv2d(channels, channels, 1)
        
        # 特征融合参数
        self.contmix_scale = nn.Parameter(torch.ones(1) * 0.1)  # 初始化为较小值

    def forward(self, x):
        """Forward function."""
        u = x.clone()
        B, C, H, W = x.shape
        
        # 原始MSCA的特征提取
        attn = self.conv0(x)
        
        # 多尺度特征提取
        attn_0 = self.conv0_1(attn)
        attn_0 = self.conv0_2(attn_0)
        
        attn_1 = self.conv1_1(attn)
        attn_1 = self.conv1_2(attn_1)
        
        attn_2 = self.conv2_1(attn)
        attn_2 = self.conv2_2(attn_2)
        
        # ContMix分支的特征提取
        # 生成查询和键
        query = self.weight_query(x) * self.scale
        key = self.weight_key(x)
        value = self.weight_value(x)
        
        # 重塑为适合注意力计算的形状
        query = rearrange(query, 'b (g c) h w -> b g c (h w)', g=self.contmix_groups)
        key = rearrange(key, 'b (g c) h w -> b g c (h w)', g=self.contmix_groups)
        
        # 计算亲和力矩阵
        weight = einsum(query, key, 'b g c n, b g c l -> b g n l')
        weight = rearrange(weight, 'b g n l -> b l g n').contiguous()
        
        # 生成动态卷积核
        weight = self.weight_proj(weight)
        weight = rearrange(weight, 'b l g (h w) -> b g h w l', h=H, w=W)
        
        # 应用softmax归一化
        weight = torch.softmax(weight, dim=-1)
        
        # 重塑值张量
        value = rearrange(value, 'b (g c) h w -> b g c h w', g=self.contmix_groups)
        
        # 应用动态卷积
        pad = self.contmix_kernel_size // 2
        H_o = H - 2 * pad
        W_o = W - 2 * pad
        
        # 展开值张量
        v = rearrange(value, 'b g c h w -> b (g c) h w')
        v = F.unfold(v, kernel_size=self.contmix_kernel_size).reshape(B, -1, H_o, W_o)
        v = F.pad(v, (pad, pad, pad, pad), mode='replicate')
        v = rearrange(v, 'b (g c k) h w -> b g c h w k', 
                     g=self.contmix_groups, k=self.contmix_kernel_size**2, h=H, w=W)
        
        # 应用动态卷积
        contmix_feat = einsum(weight, v, 'b g h w k, b g c h w k -> b g h w c')
        contmix_feat = rearrange(contmix_feat, 'b g h w c -> b (g c) h w', h=H, w=W)
        contmix_feat = self.fusion_proj(contmix_feat)
        
        # 融合所有特征
        attn = attn + attn_0 + attn_1 + attn_2 + self.contmix_scale * contmix_feat
        
        # 通道混合
        attn = self.conv3(attn)
        
        # 卷积注意力
        x = attn * u
        
        return x

class MSCAContMixSpatialAttention(BaseModule):
    """Spatial Attention Module combining MSCA and ContMix.

    Args:
        in_channels (int): The dimension of channels.
        attention_kernel_sizes (list): The size of attention kernel.
        attention_kernel_paddings (list): The padding values.
        act_cfg (dict): Config dict for activation layer.
    """

    def __init__(self,
                 in_channels,
                 attention_kernel_sizes=[5, [1, 7], [1, 11], [1, 21]],
                 attention_kernel_paddings=[2, [0, 3], [0, 5], [0, 10]],
                 act_cfg=dict(type='GELU')):
        super().__init__()
        self.proj_1 = nn.Conv2d(in_channels, in_channels, 1)
        self.activation = build_activation_layer(act_cfg)
        self.spatial_gating_unit = MSCAContMixAttention(in_channels,
                                                 attention_kernel_sizes,
                                                 attention_kernel_paddings)
        self.proj_2 = nn.Conv2d(in_channels, in_channels, 1)

    def forward(self, x):
        """Forward function."""
        shorcut = x.clone()
        x = self.proj_1(x)
        x = self.activation(x)
        x = self.spatial_gating_unit(x)
        x = self.proj_2(x)
        x = x + shorcut
        return x


class MSCAPDCTripleContMixSpatialAttention(BaseModule):
    """Spatial Attention Module combining PDC and Triple ContMix.

    Args:
        in_channels (int): The dimension of channels.
        kernel_size (int): The size of PDC kernel.
        padding (int): The padding for PDC kernel.
        contmix_kernel_sizes (list): Kernel sizes for ContMix branches.
        contmix_groups_list (list): Groups for ContMix branches.
        act_cfg (dict): Config dict for activation layer.
    """

    def __init__(self,
                 in_channels,
                 kernel_size=5,
                 padding=2,
                 contmix_kernel_sizes=[3, 5, 7],
                 contmix_groups_list=[2, 4, 8],
                 act_cfg=dict(type='GELU')):
        super().__init__()
        self.proj_1 = nn.Conv2d(in_channels, in_channels, 1)
        self.activation = build_activation_layer(act_cfg)
        self.spatial_gating_unit = MSCAPDCTripleContMixAttention(
            in_channels,
            kernel_size,
            padding,
            contmix_kernel_sizes,
            contmix_groups_list)
        self.proj_2 = nn.Conv2d(in_channels, in_channels, 1)

    def forward(self, x):
        """Forward function."""
        shorcut = x.clone()
        x = self.proj_1(x)
        x = self.activation(x)
        x = self.spatial_gating_unit(x)
        x = self.proj_2(x)
        x = x + shorcut
        return x


class MSCAPDCTripleContMixBlock(BaseModule):
    """Multi-Scale Convolutional Attention Block with PDC and Triple ContMix.

    Args:
        channels (int): The dimension of channels.
        kernel_size (int): The size of PDC kernel.
        padding (int): The padding for PDC kernel.
        contmix_kernel_sizes (list): Kernel sizes for ContMix branches.
        contmix_groups_list (list): Groups for ContMix branches.
        mlp_ratio (float): The ratio for MLP layer.
        drop (float): Dropout rate.
        drop_path (float): Drop path rate.
        act_cfg (dict): Config dict for activation layer.
        norm_cfg (dict): Config dict for normalization layer.
    """

    def __init__(self,
                 channels,
                 kernel_size=5,
                 padding=2,
                 contmix_kernel_sizes=[3, 5, 7],
                 contmix_groups_list=[2, 4, 8],
                 mlp_ratio=4.,
                 drop=0.,
                 drop_path=0.,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='SyncBN', requires_grad=True)):
        super().__init__()
        self.norm1 = build_norm_layer(norm_cfg, channels)[1]
        self.attn = MSCAPDCTripleContMixSpatialAttention(
            channels, 
            kernel_size,
            padding,
            contmix_kernel_sizes,
            contmix_groups_list,
            act_cfg)
        self.drop_path = DropPath(
            drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = build_norm_layer(norm_cfg, channels)[1]
        mlp_hidden_channels = int(channels * mlp_ratio)
        self.mlp = Mlp(
            in_features=channels,
            hidden_features=mlp_hidden_channels,
            act_cfg=act_cfg,
            drop=drop)
        layer_scale_init_value = 1e-2
        self.layer_scale_1 = nn.Parameter(
            layer_scale_init_value * torch.ones(channels), requires_grad=True)
        self.layer_scale_2 = nn.Parameter(
            layer_scale_init_value * torch.ones(channels), requires_grad=True)

    def forward(self, x, H, W):
        """Forward function."""
        B, N, C = x.shape
        x = x.permute(0, 2, 1).view(B, C, H, W)
        x = x + self.drop_path(
            self.layer_scale_1.unsqueeze(-1).unsqueeze(-1) *
            self.attn(self.norm1(x)))
        x = x + self.drop_path(
            self.layer_scale_2.unsqueeze(-1).unsqueeze(-1) *
            self.mlp(self.norm2(x)))
        x = x.view(B, C, N).permute(0, 2, 1)
        return x


class MSCAContMixBlock(BaseModule):
    """Multi-Scale Convolutional Attention Block with ContMix.

    Args:
        channels (int): The dimension of channels.
        attention_kernel_sizes (list): The size of attention kernel.
        attention_kernel_paddings (list): The padding values.
        mlp_ratio (float): The ratio for MLP layer.
        drop (float): Dropout rate.
        drop_path (float): Drop path rate.
        act_cfg (dict): Config dict for activation layer.
        norm_cfg (dict): Config dict for normalization layer.
    """

    def __init__(self,
                 channels,               
                 attention_kernel_sizes=[5, [1, 7], [1, 11], [1, 21]],
                 attention_kernel_paddings=[2, [0, 3], [0, 5], [0, 10]],
                 mlp_ratio=4.,
                 drop=0.,
                 drop_path=0.,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='SyncBN', requires_grad=True)):
        super().__init__()
        self.norm1 = build_norm_layer(norm_cfg, channels)[1]
        self.attn = MSCAContMixSpatialAttention(
            channels, 
            attention_kernel_sizes,
            attention_kernel_paddings, 
            act_cfg)
        self.drop_path = DropPath(
            drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = build_norm_layer(norm_cfg, channels)[1]
        mlp_hidden_channels = int(channels * mlp_ratio)
        self.mlp = Mlp(
            in_features=channels,
            hidden_features=mlp_hidden_channels,
            act_cfg=act_cfg,
            drop=drop)
        layer_scale_init_value = 1e-2
        self.layer_scale_1 = nn.Parameter(
            layer_scale_init_value * torch.ones(channels), requires_grad=True)
        self.layer_scale_2 = nn.Parameter(
            layer_scale_init_value * torch.ones(channels), requires_grad=True)

    def forward(self, x, H, W):
        """Forward function."""
        B, N, C = x.shape
        x = x.permute(0, 2, 1).view(B, C, H, W)
        x = x + self.drop_path(
            self.layer_scale_1.unsqueeze(-1).unsqueeze(-1) *
            self.attn(self.norm1(x)))
        x = x + self.drop_path(
            self.layer_scale_2.unsqueeze(-1).unsqueeze(-1) *
            self.mlp(self.norm2(x)))
        x = x.view(B, C, N).permute(0, 2, 1)
        return x

@MODELS.register_module()
class MSCAN_ContMix(MSCAN):
    """SegNeXt Multi-Scale Convolutional Attention Network with ContMix."""
    
    def __init__(self, in_channels=3, embed_dims=[64, 128, 256, 512],
                 mlp_ratios=[4, 4, 4, 4], drop_rate=0., drop_path_rate=0.,
                 depths=[3, 4, 6, 3], num_stages=4, 
                 attention_kernel_sizes=[5, [1, 7], [1, 11], [1, 21]],
                 attention_kernel_paddings=[2, [0, 3], [0, 5], [0, 10]],
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='SyncBN', requires_grad=True),
                 **kwargs):
        self.drop_path_rate = drop_path_rate  # 确保在调用父类初始化前设置drop_path_rate
        self.drop_rate = drop_rate
        self.embed_dims = embed_dims  # 确保在调用父类初始化前设置embed_dims
        self.attention_kernel_sizes = attention_kernel_sizes  # 确保在调用父类初始化前设置attention_kernel_sizes
        self.attention_kernel_paddings = attention_kernel_paddings  # 确保在调用父类初始化前设置attention_kernel_paddings
        self.mlp_ratios = mlp_ratios  # 确保在调用父类初始化前设置mlp_ratios
        self.norm_cfg = norm_cfg  # 确保在调用父类初始化前设置norm_cfg
        super().__init__(in_channels=in_channels, embed_dims=embed_dims,
                         mlp_ratios=mlp_ratios, drop_rate=drop_rate,
                         drop_path_rate=drop_path_rate, depths=depths,
                         num_stages=num_stages, 
                         attention_kernel_sizes=attention_kernel_sizes,
                         attention_kernel_paddings=attention_kernel_paddings,
                         act_cfg=act_cfg, norm_cfg=norm_cfg,
                         **kwargs)
        # 重新初始化各个阶段的blocks，使用MSCAContMixBlock替代MSCABlock
        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, sum(self.depths))]
        for i in range(self.num_stages):
            blocks = []
            cur_block_idx = sum(self.depths[:i])
            for j in range(self.depths[i]):
                blocks.append(
                    MSCAContMixBlock(
                        channels=self.embed_dims[i],
                        attention_kernel_sizes=self.attention_kernel_sizes,
                        attention_kernel_paddings=self.attention_kernel_paddings,
                        mlp_ratio=self.mlp_ratios[i],
                        drop=self.drop_rate,
                        drop_path=dpr[cur_block_idx + j],
                        norm_cfg=self.norm_cfg))
            # 直接替换原始的block属性，而不是创建新的stages列表
            setattr(self, f'block{i + 1}', nn.ModuleList(blocks))


# 添加新的三分支MSCA模块实现

def gauss_kernel(channels=3, cuda=True):
    kernel = torch.tensor([
        [-1., 0., 1.],
        [-2., 0., 2.],
        [-1., 0., 1.]
    ], dtype=torch.float32)
    kernel = kernel.repeat(channels, 1, 1, 1)
    if cuda and torch.cuda.is_available():
        kernel = kernel.cuda()
    return kernel

def make_laplace(img, channels):
    # 使用Sobel算子作为简化的拉普拉斯算子
    kernel = gauss_kernel(channels, cuda=img.is_cuda)
    img = F.pad(img, (1, 1, 1, 1), mode='reflect')
    return F.conv2d(img, kernel, groups=channels)

class ChannelGate(nn.Module):
    def __init__(self, gate_channels, reduction_ratio=16):
        super(ChannelGate, self).__init__()
        self.gate_channels = gate_channels
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(gate_channels, gate_channels // reduction_ratio),
            nn.ReLU(),
            nn.Linear(gate_channels // reduction_ratio, gate_channels)
        )
    
    def forward(self, x):
        avg_out = self.mlp(F.avg_pool2d(x, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3))))
        max_out = self.mlp(F.max_pool2d(x, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3))))
        channel_att_sum = avg_out + max_out
        scale = torch.sigmoid(channel_att_sum).unsqueeze(2).unsqueeze(3).expand_as(x)
        return x * scale

class SpatialGate(nn.Module):
    def __init__(self):
        super(SpatialGate, self).__init__()
        kernel_size = 7
        self.spatial = nn.Conv2d(2, 1, kernel_size, stride=1, padding=(kernel_size-1) // 2)
    
    def forward(self, x):
        x_compress = torch.cat((torch.max(x,1)[0].unsqueeze(1), torch.mean(x,1).unsqueeze(1)), dim=1)
        x_out = self.spatial(x_compress)
        scale = torch.sigmoid(x_out)
        return x * scale

class CBAM(nn.Module):
    def __init__(self, gate_channels, reduction_ratio=16):
        super(CBAM, self).__init__()
        self.ChannelGate = ChannelGate(gate_channels, reduction_ratio)
        self.SpatialGate = SpatialGate()
    
    def forward(self, x):
        x_out = self.ChannelGate(x)
        x_out = self.SpatialGate(x_out)
        return x_out

class MSCATriBranchAttention(BaseModule):
    """Attention Module with three branches: EGA, ContMix, and PDC.
    
    Args:
        channels (int): The dimension of channels.
        pdc_kernel_size (int): The size of PDC kernel.
        contmix_kernel_size (int): Kernel size for ContMix branch.
        contmix_groups (int): Number of groups for ContMix branch.
    """

    def __init__(self,
                 channels,
                 pdc_kernel_size=5,
                 contmix_kernel_size=7,
                 contmix_groups=4):
        super().__init__()
        
        # 1. PDC分支 - 像素差分卷积
        self.pdc_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=pdc_kernel_size,
            padding=pdc_kernel_size//2,
            groups=channels)
            
        self.pdc_diff_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=pdc_kernel_size,
            padding=pdc_kernel_size//2,
            groups=channels)
        
        # 2. ContMix分支 - 内容混合
        self.contmix_kernel_size = contmix_kernel_size
        self.contmix_groups = contmix_groups
        self.scale = (channels // contmix_groups) ** -0.5
        
        # 查询和键的投影
        self.weight_query = nn.Sequential(
            nn.Conv2d(channels, channels//2, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels//2),
        )
        self.weight_key = nn.Sequential(
            nn.AdaptiveAvgPool2d(7),
            nn.Conv2d(channels, channels//2, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels//2),
        )
        
        # 值的投影
        self.weight_value = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        
        # 权重投影
        self.weight_proj = nn.Conv2d(49, contmix_kernel_size**2, kernel_size=1)
        
        # 融合投影
        self.fusion_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        
        # 3. EGA分支 - 边缘引导注意力
        self.edge_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 3, 1, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True))

        self.attention = nn.Sequential(
            nn.Conv2d(channels, 1, 3, 1, 1),
            nn.BatchNorm2d(1),
            nn.Sigmoid())

        self.cbam = CBAM(channels)
        
        # 分支融合参数
        self.pdc_scale = nn.Parameter(torch.ones(1) * 0.33)
        self.contmix_scale = nn.Parameter(torch.ones(1) * 0.33)
        self.ega_scale = nn.Parameter(torch.ones(1) * 0.33)
        
        # 最终的1×1卷积
        self.conv_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        """Forward function."""
        u = x.clone()
        B, C, H, W = x.shape
        
        # 1. PDC分支 - 像素差分卷积
        # 标准卷积处理
        pdc_conv_feat = self.pdc_conv(x)
        
        # 计算像素差异
        # 创建一个偏移版本的特征图（向右偏移一个像素）
        x_shifted = F.pad(x, (0, 0, 1, 0))[:, :, :-1, :]
        # 计算差异
        diff = x - x_shifted
        # 使用差异卷积处理差异特征
        pdc_diff_feat = self.pdc_diff_conv(diff)
        
        # 融合标准卷积特征和差异特征
        pdc_feat = pdc_conv_feat + pdc_diff_feat
        
        # 2. ContMix分支 - 内容混合
        # 生成查询和键
        query = self.weight_query(x) * self.scale
        key = self.weight_key(x)
        value = self.weight_value(x)
        
        # 重塑为适合注意力计算的形状
        query = rearrange(query, 'b (g c) h w -> b g c (h w)', g=self.contmix_groups)
        key = rearrange(key, 'b (g c) h w -> b g c (h w)', g=self.contmix_groups)
        
        # 计算亲和力矩阵
        weight = einsum(query, key, 'b g c n, b g c l -> b g n l')
        weight = rearrange(weight, 'b g n l -> b l g n').contiguous()
        
        # 生成动态卷积核
        weight = self.weight_proj(weight)
        weight = rearrange(weight, 'b l g (h w) -> b g h w l', h=H, w=W)
        
        # 应用softmax归一化
        weight = torch.softmax(weight, dim=-1)
        
        # 重塑值张量
        value = rearrange(value, 'b (g c) h w -> b g c h w', g=self.contmix_groups)
        
        # 应用动态卷积
        pad = self.contmix_kernel_size // 2
        H_o = H - 2 * pad
        W_o = W - 2 * pad
        
        # 展开值张量
        v = rearrange(value, 'b g c h w -> b (g c) h w')
        v = F.unfold(v, kernel_size=self.contmix_kernel_size).reshape(B, -1, H_o, W_o)
        v = F.pad(v, (pad, pad, pad, pad), mode='replicate')
        v = rearrange(v, 'b (g c k) h w -> b g c h w k', 
                     g=self.contmix_groups, k=self.contmix_kernel_size**2, h=H, w=W)
        
        # 应用动态卷积
        contmix_feat = einsum(weight, v, 'b g h w k, b g c h w k -> b g h w c')
        contmix_feat = rearrange(contmix_feat, 'b g h w c -> b (g c) h w', h=H, w=W)
        contmix_feat = self.fusion_proj(contmix_feat)
        
        # 3. EGA分支 - 边缘引导注意力
        # 生成边缘特征
        edge_feature = self.edge_conv(x)
        edge_feature = make_laplace(edge_feature, C)
        
        # 生成预测特征（使用原始特征的sigmoid作为简化）
        pred = torch.sigmoid(x.mean(dim=1, keepdim=True))
        
        # 反向注意力
        background_att = 1 - pred
        background_x = x * background_att
        
        # 边界注意力
        edge_pred = make_laplace(pred, 1)
        pred_feature = x * edge_pred
        
        # 高频特征
        input_feature = x * edge_feature
        
        # 融合特征
        fusion_feature = torch.cat([background_x, pred_feature, input_feature], dim=1)
        fusion_feature = self.fusion_conv(fusion_feature)
        
        # 注意力图
        attention_map = self.attention(fusion_feature)
        ega_feat = fusion_feature * attention_map
        ega_feat = ega_feat + x  # 残差连接
        ega_feat = self.cbam(ega_feat)  # 应用CBAM
        
        # 融合所有特征
        attn = self.pdc_scale * pdc_feat + \
               self.contmix_scale * contmix_feat + \
               self.ega_scale * ega_feat
        
        # 通道混合
        attn = self.conv_out(attn)
        
        # 卷积注意力
        x = attn * u
        
        return x

class MSCATriBranchSpatialAttention(BaseModule):
    """Spatial Attention Module with three branches: EGA, ContMix, and PDC.

    Args:
        in_channels (int): The dimension of channels.
        pdc_kernel_size (int): The size of PDC kernel.
        contmix_kernel_size (int): Kernel size for ContMix branch.
        contmix_groups (int): Number of groups for ContMix branch.
        act_cfg (dict): Config dict for activation layer.
    """

    def __init__(self,
                 in_channels,
                 pdc_kernel_size=5,
                 contmix_kernel_size=7,
                 contmix_groups=4,
                 act_cfg=dict(type='GELU')):
        super().__init__()
        self.proj_1 = nn.Conv2d(in_channels, in_channels, 1)
        self.activation = build_activation_layer(act_cfg)
        self.spatial_gating_unit = MSCATriBranchAttention(
            in_channels,
            pdc_kernel_size,
            contmix_kernel_size,
            contmix_groups)
        self.proj_2 = nn.Conv2d(in_channels, in_channels, 1)

    def forward(self, x):
        """Forward function."""
        shorcut = x.clone()
        x = self.proj_1(x)
        x = self.activation(x)
        x = self.spatial_gating_unit(x)
        x = self.proj_2(x)
        x = x + shorcut
        return x

class MSCATriBranchBlock(BaseModule):
    """Multi-Scale Convolutional Attention Block with three branches: EGA, ContMix, and PDC.

    Args:
        channels (int): The dimension of channels.
        pdc_kernel_size (int): The size of PDC kernel.
        contmix_kernel_size (int): Kernel size for ContMix branch.
        contmix_groups (int): Number of groups for ContMix branch.
        mlp_ratio (float): The ratio for MLP layer.
        drop (float): Dropout rate.
        drop_path (float): Drop path rate.
        act_cfg (dict): Config dict for activation layer.
        norm_cfg (dict): Config dict for normalization layer.
    """

    def __init__(self,
                 channels,
                 pdc_kernel_size=5,
                 contmix_kernel_size=7,
                 contmix_groups=4,
                 mlp_ratio=4.,
                 drop=0.,
                 drop_path=0.,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='SyncBN', requires_grad=True)):
        super().__init__()
        self.norm1 = build_norm_layer(norm_cfg, channels)[1]
        self.attn = MSCATriBranchSpatialAttention(
            channels, 
            pdc_kernel_size,
            contmix_kernel_size,
            contmix_groups,
            act_cfg)
        self.drop_path = DropPath(
            drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = build_norm_layer(norm_cfg, channels)[1]
        mlp_hidden_channels = int(channels * mlp_ratio)
        self.mlp = Mlp(
            in_features=channels,
            hidden_features=mlp_hidden_channels,
            act_cfg=act_cfg,
            drop=drop)
        layer_scale_init_value = 1e-2
        self.layer_scale_1 = nn.Parameter(
            layer_scale_init_value * torch.ones(channels), requires_grad=True)
        self.layer_scale_2 = nn.Parameter(
            layer_scale_init_value * torch.ones(channels), requires_grad=True)

    def forward(self, x, H, W):
        """Forward function."""
        B, N, C = x.shape
        x = x.permute(0, 2, 1).view(B, C, H, W)
        x = x + self.drop_path(
            self.layer_scale_1.unsqueeze(-1).unsqueeze(-1) *
            self.attn(self.norm1(x)))
        x = x + self.drop_path(
            self.layer_scale_2.unsqueeze(-1).unsqueeze(-1) *
            self.mlp(self.norm2(x)))
        x = x.view(B, C, N).permute(0, 2, 1)
        return x

@MODELS.register_module()
class MSCAN_TriBranch(BaseModule):
    """SegNeXt Multi-Scale Convolutional Attention Network with three branches: EGA, ContMix, and PDC."""
    
    def __init__(self, in_channels=3, embed_dims=[64, 128, 256, 512],
                 mlp_ratios=[4, 4, 4, 4], drop_rate=0., drop_path_rate=0.,
                 depths=[3, 4, 6, 3], num_stages=4, 
                 pdc_kernel_size=5,
                 contmix_kernel_size=7,
                 contmix_groups=4,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='SyncBN', requires_grad=True),
                 pretrained=None,
                 init_cfg=None,
                 **kwargs):
        super().__init__(init_cfg=init_cfg)
        
        assert not (init_cfg and pretrained), \
            'init_cfg and pretrained cannot be set at the same time'
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        elif pretrained is not None:
            raise TypeError('pretrained must be a str or None')
            
        self.depths = depths
        self.num_stages = num_stages
        self.drop_path_rate = drop_path_rate
        self.drop_rate = drop_rate
        self.embed_dims = embed_dims
        self.pdc_kernel_size = pdc_kernel_size
        self.contmix_kernel_size = contmix_kernel_size
        self.contmix_groups = contmix_groups
        
        # 计算每一层的drop path rate
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        
        # 构建每个阶段
        cur = 0
        self.out_indices = list(range(num_stages))
        
        for i in range(num_stages):
            if i == 0:
                patch_embed = StemConv(3, embed_dims[0], norm_cfg=norm_cfg)
            else:
                patch_embed = OverlapPatchEmbed(
                    patch_size=3,
                    stride=2,
                    in_channels=embed_dims[i - 1],
                    embed_dim=embed_dims[i],
                    norm_cfg=norm_cfg)
            
            block = nn.ModuleList([
                MSCATriBranchBlock(
                    channels=embed_dims[i],
                    pdc_kernel_size=pdc_kernel_size,
                    contmix_kernel_size=contmix_kernel_size,
                    contmix_groups=contmix_groups,
                    mlp_ratio=mlp_ratios[i],
                    drop=drop_rate,
                    drop_path=dpr[cur + j],
                    act_cfg=act_cfg,
                    norm_cfg=norm_cfg) for j in range(depths[i])
            ])
            
            norm = nn.LayerNorm(embed_dims[i])
            cur += depths[i]
            
            setattr(self, f'patch_embed{i + 1}', patch_embed)
            setattr(self, f'block{i + 1}', block)
            setattr(self, f'norm{i + 1}', norm)
    
    def init_weights(self):
        """Initialize the weights in backbone."""
        if self.init_cfg is None:
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    trunc_normal_init(m, std=.02, bias=0.)
                elif isinstance(m, nn.LayerNorm):
                    constant_init(m, val=1.0, bias=0.)
                elif isinstance(m, nn.Conv2d):
                    fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                    fan_out //= m.groups
                    normal_init(m, mean=0, std=math.sqrt(2.0 / fan_out), bias=0)
        else:
            super().init_weights()
    
    def forward(self, x):
        """Forward function."""
        B = x.shape[0]
        outs = []

        for i in range(self.num_stages):
            patch_embed = getattr(self, f'patch_embed{i + 1}')
            block = getattr(self, f'block{i + 1}')
            norm = getattr(self, f'norm{i + 1}')
            x, H, W = patch_embed(x)
            for blk in block:
                x = blk(x, H, W)
            x = norm(x)
            x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
            outs.append(x)

        return outs


@MODELS.register_module()
class MSCAN_PDCTripleContMix(MSCAN):
    """SegNeXt Multi-Scale Convolutional Attention Network with PDC and Triple ContMix."""
    
    def __init__(self, in_channels=3, embed_dims=[64, 128, 256, 512],
                 mlp_ratios=[4, 4, 4, 4], drop_rate=0., drop_path_rate=0.,
                 depths=[3, 4, 6, 3], num_stages=4, 
                 pdc_kernel_size=5,
                 contmix_kernel_sizes=[3, 5, 7],
                 contmix_groups_list=[2, 4, 8],
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='SyncBN', requires_grad=True),
                 **kwargs):
        self.drop_path_rate = drop_path_rate
        self.drop_rate = drop_rate
        self.embed_dims = embed_dims
        self.pdc_kernel_size = pdc_kernel_size
        self.contmix_kernel_sizes = contmix_kernel_sizes
        self.contmix_groups_list = contmix_groups_list
        self.mlp_ratios = mlp_ratios
        self.norm_cfg = norm_cfg
        
        # 为了兼容MSCAN的初始化，我们需要提供attention_kernel_sizes和attention_kernel_paddings
        attention_kernel_sizes = [5, [1, 7], [1, 11], [1, 21]]
        attention_kernel_paddings = [2, [0, 3], [0, 5], [0, 10]]
        
        super().__init__(in_channels=in_channels, embed_dims=embed_dims,
                         mlp_ratios=mlp_ratios, drop_rate=drop_rate,
                         drop_path_rate=drop_path_rate, depths=depths,
                         num_stages=num_stages, 
                         attention_kernel_sizes=attention_kernel_sizes,
                         attention_kernel_paddings=attention_kernel_paddings,
                         act_cfg=act_cfg, norm_cfg=norm_cfg,
                         **kwargs)
        
        # 重新初始化各个阶段的blocks，使用MSCAPDCTripleContMixBlock替代MSCABlock
        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, sum(self.depths))]
        padding = pdc_kernel_size // 2
        
        for i in range(self.num_stages):
            blocks = []
            cur_block_idx = sum(self.depths[:i])
            for j in range(self.depths[i]):
                blocks.append(
                    MSCAPDCTripleContMixBlock(
                        channels=self.embed_dims[i],
                        kernel_size=self.pdc_kernel_size,
                        padding=padding,
                        contmix_kernel_sizes=self.contmix_kernel_sizes,
                        contmix_groups_list=self.contmix_groups_list,
                        mlp_ratio=self.mlp_ratios[i],
                        drop=self.drop_rate,
                        drop_path=dpr[cur_block_idx + j],
                        act_cfg=act_cfg,
                        norm_cfg=self.norm_cfg))
            # 直接替换原始的block属性
            setattr(self, f'block{i + 1}', nn.ModuleList(blocks))


# 注册不同规模的MSCAN_PDCTripleContMix模型
@MODELS.register_module()
def mscan_pdc_triple_contmix_t(**kwargs):
    """MSCAN-Tiny with PDC and Triple ContMix."""
    return MSCAN_PDCTripleContMix(
        embed_dims=[32, 64, 160, 256],
        mlp_ratios=[8, 8, 4, 4],
        drop_rate=0.0,
        drop_path_rate=0.1,
        depths=[3, 3, 5, 2],
        **kwargs)


@MODELS.register_module()
def mscan_pdc_triple_contmix_s(**kwargs):
    """MSCAN-Small with PDC and Triple ContMix."""
    return MSCAN_PDCTripleContMix(
        embed_dims=[64, 128, 320, 512],
        mlp_ratios=[8, 8, 4, 4],
        drop_rate=0.0,
        drop_path_rate=0.2,
        depths=[2, 2, 4, 2],
        **kwargs)


@MODELS.register_module()
def mscan_pdc_triple_contmix_b(**kwargs):
    """MSCAN-Base with PDC and Triple ContMix."""
    return MSCAN_PDCTripleContMix(
        embed_dims=[64, 128, 320, 512],
        mlp_ratios=[8, 8, 4, 4],
        drop_rate=0.0,
        drop_path_rate=0.3,
        depths=[3, 3, 12, 3],
        **kwargs)


@MODELS.register_module()
def mscan_pdc_triple_contmix_l(**kwargs):
    """MSCAN-Large with PDC and Triple ContMix."""
    return MSCAN_PDCTripleContMix(
        embed_dims=[64, 128, 320, 512],
        mlp_ratios=[8, 8, 4, 4],
        drop_rate=0.0,
        drop_path_rate=0.3,
        depths=[3, 5, 27, 3],
        **kwargs)


@MODELS.register_module()
class MSCAN_PDC(BaseModule):
    """Multi-Scale Convolutional Attention Network with Pixel Difference Convolution.
    This variant replaces the original depth-wise strip convolutions with three PDC branches
    with kernel sizes 7, 11, and 21.

    Args:
        in_channels (int): Number of input channels. Default: 3
        embed_dims (list): Embedding dimension. Default: [64, 128, 256, 512]
        mlp_ratios (list): Ratio of mlp hidden dim to embedding dim.
            Default: [4, 4, 4, 4]
        drop_rate (float): Dropout rate. Default: 0
        drop_path_rate (float): Stochastic depth rate. Default: 0.1
        depths (list): Depths of each Swin Transformer stage.
            Default: [3, 4, 6, 3]
        num_stages (int): MSCAN stages. Default: 4
        kernel_sizes (list): PDC kernel sizes for each branch.
            Default: [7, 11, 21]
        paddings (list): PDC paddings for each branch.
            Default: [3, 5, 10]
        norm_cfg (dict): Dictionary to construct and config norm layer.
            Default: dict(type='SyncBN', requires_grad=True)
        pretrained (str, optional): model pretrained path. Default: None
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None
    """

    def __init__(self,
                 in_channels=3,
                 embed_dims=[64, 128, 256, 512],
                 mlp_ratios=[4, 4, 4, 4],
                 drop_rate=0.,
                 drop_path_rate=0.,
                 depths=[3, 4, 6, 3],
                 num_stages=4,
                 kernel_sizes=[7, 11, 21],
                 paddings=[3, 5, 10],
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='SyncBN', requires_grad=True),
                 pretrained=None,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)

        assert not (init_cfg and pretrained), \
            'init_cfg and pretrained cannot be set at the same time'
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        elif pretrained is not None:
            raise TypeError('pretrained must be a str or None')

        self.depths = depths
        self.num_stages = num_stages
        self.kernel_sizes = kernel_sizes
        self.paddings = paddings

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        dpr = [dpr[sum(depths[:i]):sum(depths[:i + 1])] for i in range(len(depths))]

        self.patch_embed = nn.ModuleList()
        self.block = nn.ModuleList()
        self.norm = nn.ModuleList()

        for i in range(num_stages):
            if i == 0:
                self.patch_embed.append(
                    StemConv(
                        in_channels, embed_dims[0], norm_cfg=norm_cfg))
            else:
                self.patch_embed.append(
                    OverlapPatchEmbed(
                        patch_size=3,
                        stride=2,
                        in_channels=embed_dims[i - 1],
                        embed_dim=embed_dims[i],
                        norm_cfg=norm_cfg))

            stage = nn.ModuleList([
                MSCAPDCBlock(
                    channels=embed_dims[i],
                    kernel_sizes=kernel_sizes,
                    paddings=paddings,
                    mlp_ratio=mlp_ratios[i],
                    drop=drop_rate,
                    drop_path=dpr[i][j],
                    act_cfg=act_cfg,
                    norm_cfg=norm_cfg) for j in range(depths[i])
            ])
            self.block.append(stage)
            self.norm.append(nn.LayerNorm(embed_dims[i]))

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def init_weights(self):
        """Initialize the weights in backbone."""
        if self.init_cfg is None:
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    trunc_normal_init(m, std=.02, bias=0.)
                elif isinstance(m, nn.LayerNorm):
                    constant_init(m, val=1.0, bias=0.)
                elif isinstance(m, nn.Conv2d):
                    fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                    fan_out //= m.groups
                    normal_init(m, mean=0, std=math.sqrt(2.0 / fan_out), bias=0)
        else:
            super().init_weights()

    def forward(self, x):
        """Forward function."""
        B = x.shape[0]
        outs = []

        for i in range(self.num_stages):
            x, H, W = self.patch_embed[i](x)
            for blk in self.block[i]:
                x = blk(x, H, W)
            x = self.norm[i](x)
            x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
            outs.append(x)

        return outs


@MODELS.register_module()
def mscan_pdc_t(**kwargs):
    """MSCAN-Tiny with PDC."""
    return MSCAN_PDC(
        embed_dims=[32, 64, 160, 256],
        mlp_ratios=[8, 8, 4, 4],
        drop_rate=0.0,
        drop_path_rate=0.1,
        depths=[3, 3, 5, 2],
        **kwargs)


@MODELS.register_module()
def mscan_pdc_s(**kwargs):
    """MSCAN-Small with PDC."""
    return MSCAN_PDC(
        embed_dims=[64, 128, 320, 512],
        mlp_ratios=[8, 8, 4, 4],
        drop_rate=0.0,
        drop_path_rate=0.2,
        depths=[2, 2, 4, 2],
        **kwargs)


@MODELS.register_module()
def mscan_pdc_b(**kwargs):
    """MSCAN-Base with PDC."""
    return MSCAN_PDC(
        embed_dims=[64, 128, 320, 512],
        mlp_ratios=[8, 8, 4, 4],
        drop_rate=0.0,
        drop_path_rate=0.3,
        depths=[3, 3, 12, 3],
        **kwargs)


@MODELS.register_module()
def mscan_pdc_l(**kwargs):
    """MSCAN-Large with PDC."""
    return MSCAN_PDC(
        embed_dims=[64, 128, 320, 512],
        mlp_ratios=[8, 8, 4, 4],
        drop_rate=0.0,
        drop_path_rate=0.3,
        depths=[3, 5, 27, 3],
        **kwargs)


def gauss_kernel(channels=3, cuda=True):
    kernel = torch.tensor([[1., 4., 6., 4., 1],
                            [4., 16., 24., 16., 4.],
                            [6., 24., 36., 24., 6.],
                            [4., 16., 24., 16., 4.],
                            [1., 4., 6., 4., 1.]])
    kernel /= 256.
    kernel = kernel.repeat(channels, 1, 1, 1)
    if cuda:
        kernel = kernel.cuda()
    return kernel

def downsample(x):
    return x[:, :, ::2, ::2]

def conv_gauss(img, kernel):
    img = F.pad(img, (2, 2, 2, 2), mode='reflect')
    out = F.conv2d(img, kernel, groups=img.shape[1])
    return out

def upsample(x, channels):
    cc = torch.cat([x, torch.zeros(x.shape[0], x.shape[1], x.shape[2], x.shape[3], device=x.device)], dim=3)
    cc = cc.view(x.shape[0], x.shape[1], x.shape[2] * 2, x.shape[3])
    cc = cc.permute(0, 1, 3, 2)
    cc = torch.cat([cc, torch.zeros(x.shape[0], x.shape[1], x.shape[3], x.shape[2] * 2, device=x.device)], dim=3)
    cc = cc.view(x.shape[0], x.shape[1], x.shape[3] * 2, x.shape[2] * 2)
    x_up = cc.permute(0, 1, 3, 2)
    return conv_gauss(x_up, 4 * gauss_kernel(channels))

def make_laplace(img, channels):
    filtered = conv_gauss(img, gauss_kernel(channels))
    down = downsample(filtered)
    up = upsample(down, channels)
    if up.shape[2] != img.shape[2] or up.shape[3] != img.shape[3]:
        up = nn.functional.interpolate(up, size=(img.shape[2], img.shape[3]))
    diff = img - up
    return diff

class ChannelGate(nn.Module):
    def __init__(self, gate_channels, reduction_ratio=16):
        super(ChannelGate, self).__init__()
        self.gate_channels = gate_channels
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(gate_channels, gate_channels // reduction_ratio),
            nn.ReLU(),
            nn.Linear(gate_channels // reduction_ratio, gate_channels)
            )
    def forward(self, x):
        avg_out = self.mlp(F.avg_pool2d(x, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3))))
        max_out = self.mlp(F.max_pool2d(x, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3))))
        channel_att_sum = avg_out + max_out

        scale = torch.sigmoid(channel_att_sum).unsqueeze(2).unsqueeze(3).expand_as(x)
        return x * scale

class SpatialGate(nn.Module):
    def __init__(self):
        super(SpatialGate, self).__init__()
        kernel_size = 7
        self.spatial = nn.Conv2d(2, 1, kernel_size, stride=1, padding=(kernel_size-1) // 2)
    def forward(self, x):
        x_compress = torch.cat((torch.max(x,1)[0].unsqueeze(1), torch.mean(x,1).unsqueeze(1)), dim=1)
        x_out = self.spatial(x_compress)
        scale = torch.sigmoid(x_out) # broadcasting
        return x * scale

class CBAM(nn.Module):
    def __init__(self, gate_channels, reduction_ratio=16):
        super(CBAM, self).__init__()
        self.ChannelGate = ChannelGate(gate_channels, reduction_ratio)
        self.SpatialGate = SpatialGate()
    def forward(self, x):
        x_out = self.ChannelGate(x)
        x_out = self.SpatialGate(x_out)
        return x_out

class EGAConnector(BaseModule):
    """EGA连接器，用于连接不同stage之间的特征。
    
    Args:
        in_channels (int): 输入通道数
        out_channels (int): 输出通道数
    """
    
    def __init__(self,
                 in_channels,
                 out_channels):
        super().__init__()
        
        # 通道调整
        self.channel_proj = None
        if in_channels != out_channels:
            self.channel_proj = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        
        # 融合卷积
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels * 3, out_channels, 3, 1, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True))

        # 注意力模块
        self.attention = nn.Sequential(
            nn.Conv2d(out_channels, 1, 3, 1, 1),
            nn.BatchNorm2d(1),
            nn.Sigmoid())

        # CBAM注意力
        self.cbam = CBAM(out_channels)
        
        # 特征融合参数
        self.ega_scale = nn.Parameter(torch.ones(1) * 0.5)  # 初始化为0.5

    def forward(self, x, edge_feature=None, pred=None):
        """Forward function."""
        B, C, H, W = x.shape
        
        # 通道调整
        if self.channel_proj is not None:
            x_proj = self.channel_proj(x)
        else:
            x_proj = x
        
        # 如果没有提供edge_feature和pred，则生成它们
        if edge_feature is None:
            edge_feature = x
        
        if pred is None:
            # 使用简单的1x1卷积生成预测
            pred_conv = nn.Conv2d(C, 1, kernel_size=1).to(x.device)
            pred = pred_conv(x)
        
        residual = x_proj
        
        # 生成sigmoid预测
        pred_sigmoid = torch.sigmoid(pred)
        
        # 反向注意力
        background_att = 1 - pred_sigmoid
        background_x = x * background_att
        
        # 边界注意力
        edge_pred = make_laplace(pred_sigmoid, 1)
        pred_feature = x * edge_pred
        
        # 高频特征
        edge_input = F.interpolate(edge_feature, size=(H, W), mode='bilinear', align_corners=True)
        input_feature = x * edge_input
        
        # 融合特征
        fusion_feature = torch.cat([background_x, pred_feature, input_feature], dim=1)
        fusion_feature = self.fusion_conv(fusion_feature)
        
        # 应用注意力
        attention_map = self.attention(fusion_feature)
        fusion_feature = fusion_feature * attention_map
        
        # 最终输出
        output = fusion_feature + residual
        output = self.cbam(output)
        
        return output


@MODELS.register_module()
class MSCAN_EGAConnect(MSCAN):
    """Multi-Scale Convolutional Attention Network with EGA connections between stages.
    
    This variant adds EGA (Edge-Guided Attention) connections between different stages of the MSCAN backbone:
    - Between stage1 and stage2 blocks
    - Between stage2 and stage3 blocks
    
    Args:
        in_channels (int): Number of input channels. Default: 3
        embed_dims (list): Embedding dimension. Default: [64, 128, 256, 512]
        mlp_ratios (list): Ratio of mlp hidden dim to embedding dim.
            Default: [4, 4, 4, 4]
        drop_rate (float): Dropout rate. Default: 0
        drop_path_rate (float): Stochastic depth rate. Default: 0.1
        depths (list): Depths of each Swin Transformer stage.
            Default: [3, 4, 6, 3]
        num_stages (int): MSCAN stages. Default: 4
        attention_kernel_sizes (list): Kernel sizes for attention.
            Default: [5, [1, 7], [1, 11], [1, 21]]
        attention_kernel_paddings (list): Paddings for attention.
            Default: [2, [0, 3], [0, 5], [0, 10]]
        norm_cfg (dict): Dictionary to construct and config norm layer.
            Default: dict(type='SyncBN', requires_grad=True)
        pretrained (str, optional): model pretrained path. Default: None
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None
    """

    def __init__(self,
                 in_channels=3,
                 embed_dims=[64, 128, 256, 512],
                 mlp_ratios=[4, 4, 4, 4],
                 drop_rate=0.,
                 drop_path_rate=0.,
                 depths=[3, 4, 6, 3],
                 num_stages=4,
                 attention_kernel_sizes=[5, [1, 7], [1, 11], [1, 21]],
                 attention_kernel_paddings=[2, [0, 3], [0, 5], [0, 10]],
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='SyncBN', requires_grad=True),
                 pretrained=None,
                 init_cfg=None):
        super().__init__(in_channels=in_channels, 
                         embed_dims=embed_dims,
                         mlp_ratios=mlp_ratios, 
                         drop_rate=drop_rate,
                         drop_path_rate=drop_path_rate, 
                         depths=depths,
                         num_stages=num_stages, 
                         attention_kernel_sizes=attention_kernel_sizes,
                         attention_kernel_paddings=attention_kernel_paddings,
                         act_cfg=act_cfg, 
                         norm_cfg=norm_cfg,
                         pretrained=pretrained,
                         init_cfg=init_cfg)
        
        # 创建预测层，用于生成边缘特征
        self.pred_layer1 = nn.Conv2d(embed_dims[0], 1, kernel_size=1)
        self.pred_layer2 = nn.Conv2d(embed_dims[1], 1, kernel_size=1)
        
        # 创建stage1到stage2的EGA连接器
        self.stage1_to_stage2_connectors = nn.ModuleList()
        for i in range(min(depths[0], depths[1])):
            self.stage1_to_stage2_connectors.append(
                EGAConnector(
                    in_channels=embed_dims[0],
                    out_channels=embed_dims[1]
                )
            )
        
        # 创建stage2到stage3的EGA连接器
        self.stage2_to_stage3_connectors = nn.ModuleList()
        for i in range(min(depths[1], depths[2])):
            self.stage2_to_stage3_connectors.append(
                EGAConnector(
                    in_channels=embed_dims[1],
                    out_channels=embed_dims[2]
                )
            )

    def forward(self, x):
        """Forward function."""
        B = x.shape[0]
        outs = []
        
        # Stage 1
        patch_embed = getattr(self, f'patch_embed1')
        block = getattr(self, f'block1')
        norm = getattr(self, f'norm1')
        x, H, W = patch_embed(x)
        
        # 保存stage1的中间特征，用于后续的EGA连接
        stage1_features = []
        for i, blk in enumerate(block):
            x = blk(x, H, W)
            if i < len(self.stage1_to_stage2_connectors):
                # 将特征转换为4D张量并保存
                feat = x.permute(0, 2, 1).reshape(B, -1, H, W)
                stage1_features.append(feat)
        
        x = norm(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(x)
        
        # 生成stage1的预测，用于EGA连接
        stage1_pred = self.pred_layer1(x)
        
        # Stage 2
        patch_embed = getattr(self, f'patch_embed2')
        block = getattr(self, f'block2')
        norm = getattr(self, f'norm2')
        x, H, W = patch_embed(x)
        
        # 保存stage2的中间特征，用于后续的EGA连接
        stage2_features = []
        for i, blk in enumerate(block):
            # 如果有对应的stage1特征，则应用EGA连接
            if i < len(self.stage1_to_stage2_connectors):
                # 将当前特征转换为4D张量
                curr_feat = x.permute(0, 2, 1).reshape(B, -1, H, W)
                # 应用EGA连接
                ega_feat = self.stage1_to_stage2_connectors[i](curr_feat, stage1_features[i], stage1_pred)
                # 转换回原始形状
                x = ega_feat.flatten(2).transpose(1, 2)
            
            x = blk(x, H, W)
            
            if i < len(self.stage2_to_stage3_connectors):
                # 将特征转换为4D张量并保存
                feat = x.permute(0, 2, 1).reshape(B, -1, H, W)
                stage2_features.append(feat)
        
        x = norm(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(x)
        
        # 生成stage2的预测，用于EGA连接
        stage2_pred = self.pred_layer2(x)
        
        # Stage 3
        patch_embed = getattr(self, f'patch_embed3')
        block = getattr(self, f'block3')
        norm = getattr(self, f'norm3')
        x, H, W = patch_embed(x)
        
        for i, blk in enumerate(block):
            # 如果有对应的stage2特征，则应用EGA连接
            if i < len(self.stage2_to_stage3_connectors):
                # 将当前特征转换为4D张量
                curr_feat = x.permute(0, 2, 1).reshape(B, -1, H, W)
                # 应用EGA连接
                ega_feat = self.stage2_to_stage3_connectors[i](curr_feat, stage2_features[i], stage2_pred)
                # 转换回原始形状
                x = ega_feat.flatten(2).transpose(1, 2)
            
            x = blk(x, H, W)
        
        x = norm(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(x)
        
        # Stage 4
        patch_embed = getattr(self, f'patch_embed4')
        block = getattr(self, f'block4')
        norm = getattr(self, f'norm4')
        x, H, W = patch_embed(x)
        
        for blk in block:
            x = blk(x, H, W)
        
        x = norm(x)
        x = x.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        outs.append(x)

        return outs


@MODELS.register_module()
def mscan_ega_connect_t(**kwargs):
    """MSCAN-Tiny with EGA connections between stages."""
    return MSCAN_EGAConnect(
        embed_dims=[32, 64, 160, 256],
        mlp_ratios=[8, 8, 4, 4],
        drop_rate=0.0,
        drop_path_rate=0.1,
        depths=[3, 3, 5, 2],
        **kwargs)


@MODELS.register_module()
def mscan_ega_connect_s(**kwargs):
    """MSCAN-Small with EGA connections between stages."""
    return MSCAN_EGAConnect(
        embed_dims=[64, 128, 320, 512],
        mlp_ratios=[8, 8, 4, 4],
        drop_rate=0.0,
        drop_path_rate=0.2,
        depths=[2, 2, 4, 2],
        **kwargs)


@MODELS.register_module()
def mscan_ega_connect_b(**kwargs):
    """MSCAN-Base with EGA connections between stages."""
    return MSCAN_EGAConnect(
        embed_dims=[64, 128, 320, 512],
        mlp_ratios=[8, 8, 4, 4],
        drop_rate=0.0,
        drop_path_rate=0.3,
        depths=[3, 3, 12, 3],
        **kwargs)


@MODELS.register_module()
def mscan_ega_connect_l(**kwargs):
    """MSCAN-Large with EGA connections between stages."""
    return MSCAN_EGAConnect(
        embed_dims=[64, 128, 320, 512],
        mlp_ratios=[8, 8, 4, 4],
        drop_rate=0.0,
        drop_path_rate=0.3,
        depths=[3, 5, 27, 3],
        **kwargs)