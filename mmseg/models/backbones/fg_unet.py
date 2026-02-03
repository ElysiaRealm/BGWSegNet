# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule, DepthwiseSeparableConvModule
from mmengine.model import BaseModule
from mmseg.registry import MODELS


class LCA(nn.Module):
    """Localized Cross-channel Attention module."""
    
    def __init__(self, channels, reduction_ratio=16):
        super().__init__()
        self.channels = channels
        # Calculate adaptive kernel size
        k = int(abs((1 + torch.log2(torch.tensor(channels))) / 2))
        k = k if k % 2 == 1 else k + 1  # Ensure odd kernel size
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=(k-1)//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        b, c, h, w = x.size()
        y = self.avg_pool(x).view(b, 1, c)
        y = self.conv(y)
        y = self.sigmoid(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class FFA(nn.Module):
    """Fine-grained Feature Attention module based on ConvNeXt."""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        # Initial projection to handle input channel mismatch
        self.proj = None
        if in_channels != out_channels:
            self.proj = ConvModule(
                in_channels,
                out_channels,
                kernel_size=1,
                norm_cfg=dict(type='BN'),
                act_cfg=dict(type='ReLU')
            )
        
        # Depthwise convolution with kernel size 7
        self.dw_conv = ConvModule(
            out_channels,
            out_channels,  # 深度卷积输出通道数与输入相同
            kernel_size=7,
            padding=3,
            groups=out_channels,  # 关键：设置groups=out_channels实现深度卷积
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU')
        )
        
        # Localized Cross-channel Attention
        self.lca = LCA(out_channels)
        
        # Pointwise convolutions for channel adjustment
        self.pw1 = ConvModule(
            out_channels,  # 输入通道应该是深度卷积的输出通道
            out_channels,
            kernel_size=1,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU')
        )
        
        self.pw2 = ConvModule(
            out_channels,
            out_channels,
            kernel_size=1,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU')
        )
        
    def forward(self, x):
        # Project input to target channels if needed
        if self.proj is not None:
            identity = self.proj(x)
        else:
            identity = x
        
        # Apply depthwise convolution and attention
        x = self.dw_conv(identity)
        x = self.lca(x)
        x = self.pw1(x)
        x = self.pw2(x)
        
        return x + identity


class CFF(nn.Module):
    """Cross Feature Fusion module."""
    
    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        
        # Initial convolution to integrate concatenated features
        self.conv3x3 = ConvModule(
            sum(in_channels_list),
            out_channels,
            kernel_size=3,
            padding=1,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU')
        )
        
        # Multi-scale parallel branches with different dilation rates
        self.branch1 = ConvModule(
            out_channels // 4,
            out_channels // 4,
            kernel_size=3,
            padding=1,
            dilation=1,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU')
        )
        
        self.branch2 = ConvModule(
            out_channels // 4,
            out_channels // 4,
            kernel_size=3,
            padding=2,
            dilation=2,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU')
        )
        
        self.branch3 = ConvModule(
            out_channels // 4,
            out_channels // 4,
            kernel_size=3,
            padding=3,
            dilation=3,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU')
        )
        
        self.branch4 = ConvModule(
            out_channels // 4,
            out_channels // 4,
            kernel_size=3,
            padding=4,
            dilation=4,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU')
        )
        
        # Final 1x1 convolution
        self.conv1x1 = ConvModule(
            out_channels,
            out_channels,
            kernel_size=1,
            norm_cfg=dict(type='BN'),
            act_cfg=dict(type='ReLU')
        )
    
    def forward(self, fa, fs, fd):
        # Spatial alignment: resize UNet branch features to match fine-grained branch resolution
        if fs.size()[-2:] != fa.size()[-2:]:
            fs = F.interpolate(fs, size=fa.size()[-2:], mode='bilinear', align_corners=False)
        if fd.size()[-2:] != fa.size()[-2:]:
            fd = F.interpolate(fd, size=fa.size()[-2:], mode='bilinear', align_corners=False)
        
        # Debug: check channel dimensions
        # print(f"CFF input channels: fa={fa.size(1)}, fs={fs.size(1)}, fd={fd.size(1)}")
        
        # Concatenate features from fine-grained branch and UNet branch
        x = torch.cat([fa, fs, fd], dim=1)
        x = self.conv3x3(x)
        
        # Split into 4 equal parts
        b, c, h, w = x.size()
        parts = torch.chunk(x, 4, dim=1)
        
        # Process each branch with different dilation rates
        part1 = self.branch1(parts[0])
        part2 = self.branch2(parts[1] + parts[0])
        part3 = self.branch3(parts[2] + parts[1])
        part4 = self.branch4(parts[3] + parts[2])
        
        # Concatenate and apply final convolution
        out = torch.cat([part1, part2, part3, part4], dim=1)
        out = self.conv1x1(out)
        
        return out + x


@MODELS.register_module()
class FGUNet(BaseModule):
    """FG-UNet backbone with two branches: fine-grained feature branch and UNet branch."""
    
    def __init__(self,
                 in_channels=3,
                 base_channels=64,
                 num_ffa_blocks=4,
                 init_cfg=None):
        super().__init__(init_cfg)
        
        # Fine-grained feature branch (no downsampling)
        self.fine_branch = nn.Sequential(*[
            FFA(in_channels if i == 0 else base_channels, base_channels)
            for i in range(num_ffa_blocks)
        ])
        
        # UNet branch with MobileNetV3-Large encoder
        self.unet_branch = MODELS.build(dict(
            type='MobileNetV3',
            arch='large',
            out_indices=(1, 2, 3, 4),
            norm_cfg=dict(type='BN'),
            norm_eval=False
        ))
        
        # CFF modules for feature fusion
        self.cff1 = CFF([base_channels, 16, 24], base_channels)
        self.cff2 = CFF([base_channels, 24, 24], base_channels * 2)
        self.cff3 = CFF([base_channels, 24, 40], base_channels * 4)
        self.cff4 = CFF([base_channels, 40, 40], base_channels * 8)
        
        self.out_channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
    
    def forward(self, x):
        # Fine-grained branch
        fine_features = self.fine_branch(x)
        
        # UNet branch features
        unet_features = self.unet_branch(x)
        
        # Feature fusion at multiple levels
        fused_features = []
        fused_features.append(self.cff1(fine_features, unet_features[0], unet_features[1]))
        fused_features.append(self.cff2(fine_features, unet_features[1], unet_features[2]))
        fused_features.append(self.cff3(fine_features, unet_features[2], unet_features[3]))
        fused_features.append(self.cff4(fine_features, unet_features[3], unet_features[3]))
        
        return tuple(fused_features)