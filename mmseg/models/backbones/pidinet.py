# Copyright (c) OpenMMLab. All rights reserved.
import math
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule
from mmengine.runner import CheckpointLoader
from torch import Tensor

from mmseg.registry import MODELS
from mmseg.utils import OptConfigType


class CSAM(BaseModule):
    """
    Compact Spatial Attention Module
    """
    def __init__(self, channels, init_cfg=None):
        super(CSAM, self).__init__(init_cfg)

        mid_channels = 4
        self.relu1 = nn.ReLU()
        self.conv1 = nn.Conv2d(channels, mid_channels, kernel_size=1, padding=0)
        self.conv2 = nn.Conv2d(mid_channels, 1, kernel_size=3, padding=1, bias=False)
        self.sigmoid = nn.Sigmoid()
        nn.init.constant_(self.conv1.bias, 0)

    def forward(self, x):
        y = self.relu1(x)
        y = self.conv1(y)
        y = self.conv2(y)
        y = self.sigmoid(y)

        return x * y


class CDCM(BaseModule):
    """
    Compact Dilation Convolution based Module
    """
    def __init__(self, in_channels, out_channels, init_cfg=None):
        super(CDCM, self).__init__(init_cfg)

        self.relu1 = nn.ReLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0)
        self.conv2_1 = nn.Conv2d(out_channels, out_channels, kernel_size=3, dilation=5, padding=5, bias=False)
        self.conv2_2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, dilation=7, padding=7, bias=False)
        self.conv2_3 = nn.Conv2d(out_channels, out_channels, kernel_size=3, dilation=9, padding=9, bias=False)
        self.conv2_4 = nn.Conv2d(out_channels, out_channels, kernel_size=3, dilation=11, padding=11, bias=False)
        nn.init.constant_(self.conv1.bias, 0)
        
    def forward(self, x):
        x = self.relu1(x)
        x = self.conv1(x)
        x1 = self.conv2_1(x)
        x2 = self.conv2_2(x)
        x3 = self.conv2_3(x)
        x4 = self.conv2_4(x)
        return x1 + x2 + x3 + x4


class MapReduce(BaseModule):
    """
    Reduce feature maps into a single edge map
    """
    def __init__(self, channels, init_cfg=None):
        super(MapReduce, self).__init__(init_cfg)
        self.conv = nn.Conv2d(channels, 1, kernel_size=1, padding=0)
        nn.init.constant_(self.conv.bias, 0)

    def forward(self, x):
        return self.conv(x)


class Conv2d(BaseModule):
    """
    Pixel Difference Convolutional Layer
    """
    def __init__(self, pdc, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=True, init_cfg=None):
        super(Conv2d, self).__init__(init_cfg)
        self.pdc = pdc
        if self.pdc == 'rd':
            self.conv = nn.Conv2d(in_channels*2, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        else:
            self.conv = nn.Conv2d(in_channels*4, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x):
        if self.pdc == 'rd':
            # Pixel Difference in Rectangular Distance
            x_diff_h = x[:, :, 1:, :] - x[:, :, :-1, :]
            x_diff_w = x[:, :, :, 1:] - x[:, :, :, :-1]
            x_diff_h = F.pad(x_diff_h, [0, 0, 1, 0])
            x_diff_w = F.pad(x_diff_w, [1, 0, 0, 0])
            x = torch.cat([x, x_diff_h, x_diff_w], dim=1)
        elif self.pdc == 'cd':
            # Pixel Difference in Chessboard Distance
            x_diff_h = x[:, :, 1:, :] - x[:, :, :-1, :]
            x_diff_w = x[:, :, :, 1:] - x[:, :, :, :-1]
            x_diff_h = F.pad(x_diff_h, [0, 0, 1, 0])
            x_diff_w = F.pad(x_diff_w, [1, 0, 0, 0])
            x = torch.cat([x, x_diff_h, x_diff_w], dim=1)
        elif self.pdc == 'ad':
            # Pixel Difference in Approximate Distance
            x_diff_h = x[:, :, 1:, :] - x[:, :, :-1, :]
            x_diff_w = x[:, :, :, 1:] - x[:, :, :, :-1]
            x_diff_h = F.pad(x_diff_h, [0, 0, 1, 0])
            x_diff_w = F.pad(x_diff_w, [1, 0, 0, 0])
            x = torch.cat([x, x_diff_h, x_diff_w], dim=1)
        elif self.pdc == 'rd+cd':
            # Pixel Difference in Rectangular and Chessboard Distance
            x_diff_h = x[:, :, 1:, :] - x[:, :, :-1, :]
            x_diff_w = x[:, :, :, 1:] - x[:, :, :, :-1]
            x_diff_h = F.pad(x_diff_h, [0, 0, 1, 0])
            x_diff_w = F.pad(x_diff_w, [1, 0, 0, 0])
            x = torch.cat([x, x_diff_h, x_diff_w], dim=1)
        else:
            raise ValueError('Invalid PDC type: {}'.format(self.pdc))
        return self.conv(x)


class PDCBlock(BaseModule):
    def __init__(self, pdc, inplane, ouplane, stride=1, init_cfg=None):
        super(PDCBlock, self).__init__(init_cfg)
        self.stride = stride
            
        if self.stride > 1:
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.shortcut = nn.Conv2d(inplane, ouplane, kernel_size=1, padding=0)
        self.conv1 = Conv2d(pdc, inplane, inplane, kernel_size=3, padding=1, groups=inplane, bias=False)
        self.relu2 = nn.ReLU()
        self.conv2 = nn.Conv2d(inplane, ouplane, kernel_size=1, padding=0, bias=False)

    def forward(self, x):
        if self.stride > 1:
            x = self.pool(x)
        y = self.conv1(x)
        y = self.relu2(y)
        y = self.conv2(y)
        if self.stride > 1:
            x = self.shortcut(x)
        y = y + x
        return y


class PDCBlock_converted(BaseModule):
    """
    CPDC, APDC can be converted to vanilla 3x3 convolution
    RPDC can be converted to vanilla 5x5 convolution
    """
    def __init__(self, pdc, inplane, ouplane, stride=1, init_cfg=None):
        super(PDCBlock_converted, self).__init__(init_cfg)
        self.stride = stride

        if self.stride > 1:
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.shortcut = nn.Conv2d(inplane, ouplane, kernel_size=1, padding=0)
        if pdc == 'rd':
            self.conv1 = nn.Conv2d(inplane, inplane, kernel_size=5, padding=2, groups=inplane, bias=False)
        else:
            self.conv1 = nn.Conv2d(inplane, inplane, kernel_size=3, padding=1, groups=inplane, bias=False)
        self.relu2 = nn.ReLU()
        self.conv2 = nn.Conv2d(inplane, ouplane, kernel_size=1, padding=0, bias=False)

    def forward(self, x):
        if self.stride > 1:
            x = self.pool(x)
        y = self.conv1(x)
        y = self.relu2(y)
        y = self.conv2(y)
        if self.stride > 1:
            x = self.shortcut(x)
        y = y + x
        return y


# 配置模型的PDC类型
def config_model(config):
    if config == 'carv1':
        pdcs = ['cd', 'ad', 'rd', 'rd', 'ad', 'rd', 'cd', 'cd', 'cd', 'rd', 'ad', 'ad', 'ad', 'cd', 'rd', 'ad']
    elif config == 'carv2':
        pdcs = ['cd', 'ad', 'rd', 'rd', 'ad', 'rd', 'cd', 'cd', 'cd', 'rd', 'ad', 'ad', 'ad', 'cd', 'rd', 'ad']
    elif config == 'carv3':
        pdcs = ['cd', 'ad', 'rd', 'rd', 'ad', 'rd', 'cd', 'cd', 'cd', 'rd', 'ad', 'ad', 'ad', 'cd', 'rd', 'ad']
    elif config == 'carv4':
        pdcs = ['cd', 'ad', 'rd', 'rd', 'ad', 'rd', 'cd', 'cd', 'cd', 'rd', 'ad', 'ad', 'ad', 'cd', 'rd', 'ad']
    else:
        raise ValueError('Invalid config: {}'.format(config))
    return pdcs


@MODELS.register_module()
class PiDiNet(BaseModule):
    """
    PiDiNet backbone.
    
    Args:
        in_channels (int): Number of input image channels. Default: 3.
        model_type (str): Model type, one of 't', 's', or 'l'. Default: 's'.
        dil (bool): Whether to use dilated convolutions. Default: True.
        sa (bool): Whether to use spatial attention. Default: True.
        convert (bool): Whether to convert PDC to vanilla convolution. Default: False.
        init_cfg (dict): Initialization config dict. Default: None.
    """
    def __init__(self,
                 in_channels=3,
                 model_type='s',
                 dil=True,
                 sa=True,
                 convert=False,
                 init_cfg=None):
        super(PiDiNet, self).__init__(init_cfg)
        
        # 根据model_type设置inplane参数
        if model_type == 't':
            inplane = 20
            dil_value = 8 if dil else None
        elif model_type == 's':
            inplane = 30
            dil_value = 12 if dil else None
        elif model_type == 'l':
            inplane = 60
            dil_value = 24 if dil else None
        else:
            raise ValueError(f'Invalid model_type: {model_type}, should be one of [t, s, l]')
        
        # 使用carv1配置
        pdcs = config_model('carv1')
        
        self.sa = sa
        self.dil = dil_value
        self.convert = convert

        self.fuseplanes = []

        self.inplane = inplane
        if convert:
            if pdcs[0] == 'rd':
                init_kernel_size = 5
                init_padding = 2
            else:
                init_kernel_size = 3
                init_padding = 1
            self.init_block = nn.Conv2d(in_channels, self.inplane, 
                    kernel_size=init_kernel_size, padding=init_padding, bias=False)
            block_class = PDCBlock_converted
        else:
            self.init_block = Conv2d(pdcs[0], in_channels, self.inplane, kernel_size=3, padding=1)
            block_class = PDCBlock

        self.block1_1 = block_class(pdcs[1], self.inplane, self.inplane)
        self.block1_2 = block_class(pdcs[2], self.inplane, self.inplane)
        self.block1_3 = block_class(pdcs[3], self.inplane, self.inplane)
        self.fuseplanes.append(self.inplane) # C

        inplane = self.inplane
        self.inplane = self.inplane * 2
        self.block2_1 = block_class(pdcs[4], inplane, self.inplane, stride=2)
        self.block2_2 = block_class(pdcs[5], self.inplane, self.inplane)
        self.block2_3 = block_class(pdcs[6], self.inplane, self.inplane)
        self.block2_4 = block_class(pdcs[7], self.inplane, self.inplane)
        self.fuseplanes.append(self.inplane) # 2C
        
        inplane = self.inplane
        self.inplane = self.inplane * 2
        self.block3_1 = block_class(pdcs[8], inplane, self.inplane, stride=2)
        self.block3_2 = block_class(pdcs[9], self.inplane, self.inplane)
        self.block3_3 = block_class(pdcs[10], self.inplane, self.inplane)
        self.block3_4 = block_class(pdcs[11], self.inplane, self.inplane)
        self.fuseplanes.append(self.inplane) # 4C

        self.block4_1 = block_class(pdcs[12], self.inplane, self.inplane, stride=2)
        self.block4_2 = block_class(pdcs[13], self.inplane, self.inplane)
        self.block4_3 = block_class(pdcs[14], self.inplane, self.inplane)
        self.block4_4 = block_class(pdcs[15], self.inplane, self.inplane)
        self.fuseplanes.append(self.inplane) # 4C

        self.conv_reduces = nn.ModuleList()
        if self.sa and self.dil is not None:
            self.attentions = nn.ModuleList()
            self.dilations = nn.ModuleList()
            for i in range(4):
                self.dilations.append(CDCM(self.fuseplanes[i], self.dil))
                self.attentions.append(CSAM(self.dil))
                self.conv_reduces.append(MapReduce(self.dil))
        elif self.sa:
            self.attentions = nn.ModuleList()
            for i in range(4):
                self.attentions.append(CSAM(self.fuseplanes[i]))
                self.conv_reduces.append(MapReduce(self.fuseplanes[i]))
        elif self.dil is not None:
            self.dilations = nn.ModuleList()
            for i in range(4):
                self.dilations.append(CDCM(self.fuseplanes[i], self.dil))
                self.conv_reduces.append(MapReduce(self.dil))
        else:
            for i in range(4):
                self.conv_reduces.append(MapReduce(self.fuseplanes[i]))

        # 初始化权重
        self.init_weights()

    def init_weights(self):
        """
        Initialize weights for the model.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

        if self.init_cfg is not None and self.init_cfg.get('type') == 'Pretrained':
            # 确保checkpoint路径不为None
            checkpoint_path = self.init_cfg.get('checkpoint')
            if checkpoint_path is not None and isinstance(checkpoint_path, str):
                checkpoint = CheckpointLoader.load_checkpoint(
                    checkpoint_path, map_location='cpu')
                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
                self.load_state_dict(state_dict, strict=False)

    def forward(self, x):
        """
        Forward function.
        
        Args:
            x (Tensor): Input tensor with shape (N, C, H, W).
            
        Returns:
            tuple[Tensor]: Multi-level feature maps.
        """
        x = self.init_block(x)

        x1 = self.block1_1(x)
        x1 = self.block1_2(x1)
        x1 = self.block1_3(x1)

        x2 = self.block2_1(x1)
        x2 = self.block2_2(x2)
        x2 = self.block2_3(x2)
        x2 = self.block2_4(x2)

        x3 = self.block3_1(x2)
        x3 = self.block3_2(x3)
        x3 = self.block3_3(x3)
        x3 = self.block3_4(x3)

        x4 = self.block4_1(x3)
        x4 = self.block4_2(x4)
        x4 = self.block4_3(x4)
        x4 = self.block4_4(x4)

        # 处理多尺度特征
        x_fuses = []
        if self.sa and self.dil is not None:
            for i, xi in enumerate([x1, x2, x3, x4]):
                x_fuses.append(self.attentions[i](self.dilations[i](xi)))
        elif self.sa:
            for i, xi in enumerate([x1, x2, x3, x4]):
                x_fuses.append(self.attentions[i](xi))
        elif self.dil is not None:
            for i, xi in enumerate([x1, x2, x3, x4]):
                x_fuses.append(self.dilations[i](xi))
        else:
            x_fuses = [x1, x2, x3, x4]

        print(f"PiDiNet outputs: {[f.shape for f in x_fuses]}")
        # 返回多尺度特征，用于语义分割
        return tuple(x_fuses)