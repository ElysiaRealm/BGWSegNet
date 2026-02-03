# Copyright (c) OpenMMLab. All rights reserved.
import torch
import torch.nn as nn
from mmcv.cnn import ConvModule

from mmseg.registry import MODELS
from ..utils import resize
from .decode_head import BaseDecodeHead


@MODELS.register_module()
class SwinUNetHead(BaseDecodeHead):
    """Swin-UNet decode head that combines Swin Transformer features with UNet-style decoder.
    
    This head implements UNet-style upsampling and skip connections for Swin Transformer backbone.
    It processes multi-scale features from Swin Transformer and performs progressive upsampling
    with skip connections similar to the original UNet architecture.
    
    Args:
        upsample_cfg (dict): Config for upsampling layers. Default: dict(type='InterpConv').
        skip_connection (bool): Whether to use skip connections. Default: True.
    """

    def __init__(self, 
                 upsample_cfg=dict(type='InterpConv'),
                 skip_connection=True,
                 **kwargs):
        super().__init__(input_transform='multiple_select', **kwargs)
        
        self.upsample_cfg = upsample_cfg
        self.skip_connection = skip_connection
        
        # Build lateral convolutions for skip connections
        self.lateral_convs = nn.ModuleList()
        for in_channels in self.in_channels[:-1]:  # Skip the deepest feature
            lateral_conv = ConvModule(
                in_channels,
                self.channels,
                1,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg,
                inplace=False)
            self.lateral_convs.append(lateral_conv)
        
        # Build upsampling layers
        self.upsample_layers = nn.ModuleList()
        self.decode_convs = nn.ModuleList()
        
        # Start from the deepest feature
        current_channels = self.in_channels[-1]
        
        for i in range(len(self.in_channels) - 1):
            # Upsampling layer
            if self.upsample_cfg['type'] == 'InterpConv':
                upsample_layer = nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='bilinear', align_corners=self.align_corners),
                    ConvModule(
                        current_channels,
                        self.channels,
                        3,
                        padding=1,
                        conv_cfg=self.conv_cfg,
                        norm_cfg=self.norm_cfg,
                        act_cfg=self.act_cfg)
                )
            else:
                # Deconvolution upsampling
                upsample_layer = nn.ConvTranspose2d(
                    current_channels,
                    self.channels,
                    kernel_size=2,
                    stride=2)
            
            self.upsample_layers.append(upsample_layer)
            
            # Decode convolution after skip connection
            if self.skip_connection:
                decode_conv = nn.Sequential(
                    ConvModule(
                        self.channels * 2,  # Upsampled + skip connection
                        self.channels,
                        3,
                        padding=1,
                        conv_cfg=self.conv_cfg,
                        norm_cfg=self.norm_cfg,
                        act_cfg=self.act_cfg),
                    ConvModule(
                        self.channels,
                        self.channels,
                        3,
                        padding=1,
                        conv_cfg=self.conv_cfg,
                        norm_cfg=self.norm_cfg,
                        act_cfg=self.act_cfg)
                )
            else:
                decode_conv = ConvModule(
                    self.channels,
                    self.channels,
                    3,
                    padding=1,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg)
            
            self.decode_convs.append(decode_conv)
            current_channels = self.channels
        
        # Final upsampling to match input resolution
        self.final_upsample = nn.Upsample(
            scale_factor=4, mode='bilinear', align_corners=self.align_corners)

    def forward(self, inputs):
        """Forward function."""
        inputs = self._transform_inputs(inputs)
        
        # Start with the deepest feature
        x = inputs[-1]
        
        # Progressive upsampling with skip connections
        for i in range(len(self.upsample_layers)):
            # Upsample current feature
            x = self.upsample_layers[i](x)
            
            # Add skip connection if enabled
            if self.skip_connection and i < len(self.lateral_convs):
                # Get corresponding skip feature (reverse order)
                skip_idx = len(self.lateral_convs) - 1 - i
                skip_feat = self.lateral_convs[skip_idx](inputs[skip_idx])
                
                # Resize skip feature to match upsampled feature
                if skip_feat.shape[2:] != x.shape[2:]:
                    skip_feat = resize(
                        skip_feat,
                        size=x.shape[2:],
                        mode='bilinear',
                        align_corners=self.align_corners)
                
                # Concatenate upsampled and skip features
                x = torch.cat([x, skip_feat], dim=1)
            
            # Apply decode convolution
            x = self.decode_convs[i](x)
        
        # Final upsampling to match input resolution
        x = self.final_upsample(x)
        
        # Classification
        output = self.cls_seg(x)
        
        return output