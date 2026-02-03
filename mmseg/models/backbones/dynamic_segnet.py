# Copyright (c) OpenMMLab. All rights reserved.
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from mmcv.cnn import ConvModule, build_activation_layer, build_norm_layer
from mmengine.model import BaseModule
from mmengine.utils.dl_utils.parrots_wrapper import _BatchNorm

from mmseg.registry import MODELS
from ..utils import DynamicConv


class DynamicSegNetEncoderBlock(nn.Module):
    """Encoder block for DynamicSegNet with dynamic convolution.

    This module consists of several dynamic convolutional layers and a max-pooling layer.
    The indices of max-pooling are saved for later unpooling in the decoder.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        num_convs (int): Number of convolutional layers. Default: 2.
        stride (int): Whether use stride convolution to downsample
            the input feature map. If stride=2, it only uses stride convolution
            in the first convolutional layer to downsample the input feature
            map. Options are 1 or 2. Default: 1.
        with_cp (bool): Use checkpoint or not. Using checkpoint will save some
            memory while slowing down the training speed. Default: False.
        conv_cfg (dict | None): Config dict for convolution layer.
            Default: None.
        norm_cfg (dict | None): Config dict for normalization layer.
            Default: dict(type='BN').
        act_cfg (dict | None): Config dict for activation layer in ConvModule.
            Default: dict(type='ReLU').
        num_kernels (int): Number of dynamic kernels. Default: 4.
        temperature (float): Temperature coefficient for dynamic convolution.
            Default: 31.
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 num_convs=2,
                 stride=1,
                 with_cp=False,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 act_cfg=dict(type='ReLU'),
                 num_kernels=4,
                 temperature=31):
        super().__init__()
        self.with_cp = with_cp
        convs = []
        for i in range(num_convs):
            if i == 0:
                # 第一个卷积层使用动态卷积
                convs.append(
                    DynamicConv(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        kernel_size=3,
                        stride=stride,
                        padding=1,
                        num_kernels=num_kernels,
                        temperature=temperature,
                        conv_cfg=conv_cfg,
                        norm_cfg=norm_cfg,
                        act_cfg=act_cfg))
            else:
                # 其余卷积层使用标准卷积
                convs.append(
                    ConvModule(
                        in_channels=out_channels,
                        out_channels=out_channels,
                        kernel_size=3,
                        stride=1,
                        padding=1,
                        conv_cfg=conv_cfg,
                        norm_cfg=norm_cfg,
                        act_cfg=act_cfg))

        self.convs = nn.Sequential(*convs)

    def forward(self, x):
        """Forward function."""

        if self.with_cp and x.requires_grad:
            out = cp.checkpoint(self.convs, x)
        else:
            out = self.convs(x)
        return out


class DynamicSegNetDecoderBlock(nn.Module):
    """Decoder block for DynamicSegNet with dynamic convolution.

    This module consists of several convolutional layers and an unpooling layer.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        num_convs (int): Number of convolutional layers. Default: 2.
        with_cp (bool): Use checkpoint or not. Using checkpoint will save some
            memory while slowing down the training speed. Default: False.
        conv_cfg (dict | None): Config dict for convolution layer.
            Default: None.
        norm_cfg (dict | None): Config dict for normalization layer.
            Default: dict(type='BN').
        act_cfg (dict | None): Config dict for activation layer in ConvModule.
            Default: dict(type='ReLU').
        num_kernels (int): Number of dynamic kernels. Default: 4.
        temperature (float): Temperature coefficient for dynamic convolution.
            Default: 31.
    """

    def __init__(self,
                 in_channels,
                 out_channels,
                 num_convs=2,
                 with_cp=False,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 act_cfg=dict(type='ReLU'),
                 num_kernels=4,
                 temperature=31):
        super().__init__()
        self.with_cp = with_cp
        convs = []
        for i in range(num_convs):
            if i == 0:
                # 第一个卷积层使用动态卷积
                convs.append(
                    DynamicConv(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        kernel_size=3,
                        stride=1,
                        padding=1,
                        num_kernels=num_kernels,
                        temperature=temperature,
                        conv_cfg=conv_cfg,
                        norm_cfg=norm_cfg,
                        act_cfg=act_cfg))
            else:
                # 其余卷积层使用标准卷积
                convs.append(
                    ConvModule(
                        in_channels=out_channels,
                        out_channels=out_channels,
                        kernel_size=3,
                        stride=1,
                        padding=1,
                        conv_cfg=conv_cfg,
                        norm_cfg=norm_cfg,
                        act_cfg=act_cfg))

        self.convs = nn.Sequential(*convs)

    def forward(self, x):
        """Forward function."""

        if self.with_cp and x.requires_grad:
            out = cp.checkpoint(self.convs, x)
        else:
            out = self.convs(x)
        return out


@MODELS.register_module()
class DynamicSegNet(BaseModule):
    """DynamicSegNet backbone.

    This backbone is an implementation of `SegNet: A Deep Convolutional
    Encoder-Decoder Architecture for Image Segmentation
    <https://arxiv.org/abs/1511.00561>`_ with dynamic convolution.

    Args:
        in_channels (int): Number of input image channels. Default: 3.
        base_channels (int): Number of base channels of each stage.
            The output channels of the first stage. Default: 64.
        num_stages (int): Number of stages in encoder, normally 5. Default: 5.
        enc_num_convs (Sequence[int]): Number of convolutional layers in the
            convolution block of the correspondence encoder stage.
            Default: (2, 2, 3, 3, 3).
        dec_num_convs (Sequence[int]): Number of convolutional layers in the
            convolution block of the correspondence decoder stage.
            Default: (3, 3, 3, 2, 2).
        with_cp (bool): Use checkpoint or not. Using checkpoint will save some
            memory while slowing down the training speed. Default: False.
        conv_cfg (dict | None): Config dict for convolution layer.
            Default: None.
        norm_cfg (dict | None): Config dict for normalization layer.
            Default: dict(type='BN').
        act_cfg (dict | None): Config dict for activation layer in ConvModule.
            Default: dict(type='ReLU').
        norm_eval (bool): Whether to set norm layers to eval mode, namely,
            freeze running stats (mean and var). Note: Effect on Batch Norm
            and its variants only. Default: False.
        num_kernels (int): Number of dynamic kernels. Default: 4.
        temperature (float): Temperature coefficient for dynamic convolution.
            Default: 31.
        pretrained (str, optional): model pretrained path. Default: None
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None
    """

    def __init__(self,
                 in_channels=3,
                 base_channels=64,
                 num_stages=5,
                 enc_num_convs=(2, 2, 3, 3, 3),
                 dec_num_convs=(3, 3, 3, 2, 2),
                 with_cp=False,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 act_cfg=dict(type='ReLU'),
                 norm_eval=False,
                 num_kernels=4,
                 temperature=31,
                 pretrained=None,
                 init_cfg=None):
        super().__init__(init_cfg)

        self.pretrained = pretrained
        assert not (init_cfg and pretrained), \
            'init_cfg and pretrained cannot be setting at the same time'
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is a deprecated, '
                          'please use "init_cfg" instead')
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        elif pretrained is None:
            if init_cfg is None:
                self.init_cfg = [
                    dict(type='Kaiming', layer='Conv2d'),
                    dict(
                        type='Constant',
                        val=1,
                        layer=['_BatchNorm', 'GroupNorm'])
                ]
        else:
            raise TypeError('pretrained must be a str or None')

        assert len(enc_num_convs) == num_stages, \
            'The length of enc_num_convs should be equal to num_stages, '\
            f'while the enc_num_convs is {enc_num_convs}, the length of '\
            f'enc_num_convs is {len(enc_num_convs)}, and the num_stages is '\
            f'{num_stages}.'
        assert len(dec_num_convs) == num_stages, \
            'The length of dec_num_convs should be equal to num_stages, '\
            f'while the dec_num_convs is {dec_num_convs}, the length of '\
            f'dec_num_convs is {len(dec_num_convs)}, and the num_stages is '\
            f'{num_stages}.'
        self.num_stages = num_stages
        self.norm_eval = norm_eval
        self.base_channels = base_channels
        self.num_kernels = num_kernels
        self.temperature = temperature

        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.max_pools = nn.ModuleList()
        self.unmax_pools = nn.ModuleList()

        # 构建编码器
        for i in range(num_stages):
            enc_conv_block = []
            if i != 0:
                enc_conv_block.append(
                    DynamicSegNetEncoderBlock(
                        in_channels=base_channels * 2**(i-1),
                        out_channels=base_channels * 2**i,
                        num_convs=enc_num_convs[i],
                        stride=1,
                        with_cp=with_cp,
                        conv_cfg=conv_cfg,
                        norm_cfg=norm_cfg,
                        act_cfg=act_cfg,
                        num_kernels=num_kernels,
                        temperature=temperature))
            else:
                enc_conv_block.append(
                    DynamicSegNetEncoderBlock(
                        in_channels=in_channels,
                        out_channels=base_channels,
                        num_convs=enc_num_convs[i],
                        stride=1,
                        with_cp=with_cp,
                        conv_cfg=conv_cfg,
                        norm_cfg=norm_cfg,
                        act_cfg=act_cfg,
                        num_kernels=num_kernels,
                        temperature=temperature))
            self.encoder.append(nn.Sequential(*enc_conv_block))
            self.max_pools.append(nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True))

        # 构建解码器
        for i in range(num_stages):
            dec_conv_block = []
            if i != num_stages - 1:
                dec_conv_block.append(
                    DynamicSegNetDecoderBlock(
                        in_channels=base_channels * 2**(num_stages-i-1),
                        out_channels=base_channels * 2**(num_stages-i-2),
                        num_convs=dec_num_convs[i],
                        with_cp=with_cp,
                        conv_cfg=conv_cfg,
                        norm_cfg=norm_cfg,
                        act_cfg=act_cfg,
                        num_kernels=num_kernels,
                        temperature=temperature))
            else:
                dec_conv_block.append(
                    DynamicSegNetDecoderBlock(
                        in_channels=base_channels,
                        out_channels=base_channels,
                        num_convs=dec_num_convs[i],
                        with_cp=with_cp,
                        conv_cfg=conv_cfg,
                        norm_cfg=norm_cfg,
                        act_cfg=act_cfg,
                        num_kernels=num_kernels,
                        temperature=temperature))
            self.decoder.append(nn.Sequential(*dec_conv_block))
            self.unmax_pools.append(nn.MaxUnpool2d(kernel_size=2, stride=2))

    def forward(self, x):
        """Forward function."""
        # 编码器前向传播
        enc_outs = []
        indices_list = []
        sizes_list = []
        for i in range(self.num_stages):
            x = self.encoder[i](x)
            sizes_list.append(x.size())
            x, indices = self.max_pools[i](x)
            indices_list.append(indices)
            enc_outs.append(x)

        # 解码器前向传播
        dec_outs = [x]
        for i in range(self.num_stages):
            x = self.unmax_pools[i](x, indices_list[self.num_stages-i-1], output_size=sizes_list[self.num_stages-i-1])
            x = self.decoder[i](x)
            dec_outs.append(x)

        return dec_outs

    def train(self, mode=True):
        """Convert the model into training mode while keep normalization layer
        freezed."""
        super().train(mode)
        if mode and self.norm_eval:
            for m in self.modules():
                # trick: eval have effect on BatchNorm only
                if isinstance(m, _BatchNorm):
                    m.eval()