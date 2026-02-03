# Copyright (c) OpenMMLab. All rights reserved.
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath
from functools import partial

from mmseg.registry import MODELS
from .encoder_decoder import EncoderDecoder


# Laplacian-related helper functions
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


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

def default_conv(in_channels, out_channels, kernel_size, stride=1, bias=True):
    return nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=kernel_size//2, bias=bias)

class BasicBlock(nn.Sequential):
    def __init__(self, conv, in_channels, out_channels, kernel_size, bias=True, bn=False, act=None):
        m = [conv(in_channels, out_channels, kernel_size, bias=bias)]
        if bn:
            m.append(nn.BatchNorm2d(out_channels))
        if act is not None:
            m.append(act)
        super(BasicBlock, self).__init__(*m)



class EdgeEnhancer(nn.Module):
    """Edge Enhancer (formerly MEEM)
    
    Args:
        in_dim (int): input channels
        hidden_dim (int): hidden channels
        norm: normalization layer
        act: activation function
    """
    def __init__(self, in_dim, hidden_dim, norm, act):
        super().__init__()
        self.in_conv = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, 1, bias=False),
            norm(hidden_dim),
            nn.Sigmoid()
        )

        self.pool = nn.AvgPool2d(3, stride=1, padding=1)

        # Single multi-scale processing
        self.mid_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 1, bias=False),
            norm(hidden_dim),
            nn.Sigmoid()
        )
        
        # Merged logic from old EdgeEnhancer
        self.edge_enhance_out_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 1, bias=False),
            norm(hidden_dim),
            nn.Sigmoid()
        )
        self.edge_enhance_pool = nn.AvgPool2d(3, stride=1, padding=1)

        self.out_conv = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, in_dim, 1, bias=False),
            norm(in_dim),
            act()
        )

    def forward(self, x):
        # Initial feature
        mid = self.in_conv(x)
        out = mid

        # One multi-scale step (t=1)
        mid = self.pool(mid)
        mid = self.mid_conv(mid)
        
        # Merged logic
        edge = self.edge_enhance_pool(mid)
        edge = mid - edge
        edge = self.edge_enhance_out_conv(edge)
        edge_feat = mid + edge

        # Concatenate features
        out = torch.cat([out, edge_feat], dim=1)

        out = self.out_conv(out)

        return out



@MODELS.register_module()
class BGWSegNet(EncoderDecoder):
    """SegNeXt with EGA connections from encoder to decoder.

    This segmentor enhances the EncoderDecoder by adding Edge-Guided Attention (EGA)
    connections between the encoder stages and the decoder. It leverages edge features
    to guide the attention mechanism, improving the model's ability to capture fine details
    and boundaries.

    Args:
        backbone (dict): Config dict for backbone.
        decode_head (dict): Config dict for decode head.
        neck (dict, optional): Config dict for neck. Defaults to None.
        auxiliary_head (dict, optional): Config dict for auxiliary head.
            Defaults to None.
        train_cfg (dict, optional): Config dict for training. Defaults to None.
        test_cfg (dict, optional): Config dict for testing. Defaults to None.
        pretrained (str, optional): Path to pre-trained model.
            Defaults to None.
        init_cfg (dict, optional): Config dict for weight initialization.
            Defaults to None.
    """

    def __init__(self,
                 backbone,
                 decode_head,
                 neck=None,
                 auxiliary_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 data_preprocessor=None,
                 pretrained=None,
                 init_cfg=None):
        super().__init__(
            backbone=backbone,
            decode_head=decode_head,
            neck=neck,
            auxiliary_head=auxiliary_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            pretrained=pretrained,
            init_cfg=init_cfg)
        
        # Create shallow edge auxiliary branches (paper: auxiliary edge prediction branches)
        self.edge_aux_branches = nn.ModuleList()
        embed_dims = []
        if hasattr(self.backbone, 'embed_dims'):
            embed_dims = self.backbone.embed_dims
            for dim in embed_dims:
                self.edge_aux_branches.append(nn.Conv2d(dim, 1, kernel_size=1))
        
        # Create EGA connectors
        self.ega_connectors = nn.ModuleList()
        
        if hasattr(self.decode_head, 'in_channels'):
            in_channels = self.decode_head.in_channels
            if isinstance(in_channels, (list, tuple)):
                for i, channel in enumerate(in_channels):
                    if embed_dims and i < len(embed_dims):
                        # Enable cross-stage connection for later stages only
                        enable_cross_stage = i > 0
                        # Determine previous stage channels
                        prev_stage_channels = in_channels[i-1] if i > 0 else None

                        # Stage strategy (paper): F1/F2 use BGM; F3/F4 use AFM
                        use_bgm = i in [0, 1]
                        use_afm = i in [2, 3]

                        self.ega_connectors.append(
                            EGAConnector(
                                in_channels=channel,
                                out_channels=channel,
                                enable_cross_stage=enable_cross_stage,
                                prev_stage_channels=prev_stage_channels,
                                use_bgm=use_bgm,
                                use_afm=use_afm
                            )
                        )
                        


    def extract_feat(self, inputs):
        """Extract features with BGM/AFM-based stage interaction."""
        # Extract features from backbone
        x = self.backbone(inputs)
        
        # Apply EGA connections if backbone is not MSCAN_EGAConnect
        if not hasattr(self.backbone, 'stage1_to_stage2_connectors'):
            # Generate shallow edge auxiliary predictions
            edge_preds = []
            for i, feat in enumerate(x):
                if len(self.edge_aux_branches) > 0 and i < len(self.edge_aux_branches):
                    edge_preds.append(self.edge_aux_branches[i](feat))
                else:
                    # If no corresponding edge branch, create a zero tensor
                    edge_preds.append(torch.zeros((feat.shape[0], 1, feat.shape[2], feat.shape[3]), device=feat.device))
            
            # Apply stage connectors (support cross-stage BGM passing)
            fused_feats = []
            prev_stage_bgm_output = None  # store previous stage BGM output
            
            for i, feat in enumerate(x):
                if len(self.ega_connectors) > 0 and i < len(self.ega_connectors):
                    # Stage processing (supports cross-stage connections)
                    edge_pred = edge_preds[i]
                    fused_feat, current_stage_bgm_output = self.ega_connectors[i](
                        feat, None, edge_pred, prev_stage_bgm_output
                    )
                    # Update prev_stage_bgm_output for next stage usage
                    prev_stage_bgm_output = current_stage_bgm_output
                    fused_feats.append(fused_feat)
                else:
                    fused_feats.append(feat)
            
            x = fused_feats
        
        # Apply neck (if any)
        if self.with_neck:
            x = self.neck(x)
            
        return x

    def encode_decode(self, inputs, batch_img_metas):
        """Encode images with backbone and decode into a semantic segmentation
        map of the same size as input."""
        # 提取特征（包含EGA连接增强）
        x = self.extract_feat(inputs)
        # 使用解码头进行预测
        seg_logits = self.decode_head.predict(x, batch_img_metas,
                                              self.test_cfg)

        return seg_logits


class BGM(nn.Module):
    """BGM (Boundary-Guide Module)
    
    Combines edge information and multi-scale enhancement, supports cross-stage connections.
    
    Args:
        in_channels (int): input channels
        enable_cross_stage (bool): whether to enable cross-stage connections
        prev_stage_channels (int, optional): previous stage channels for cross-stage connections
    """
    
    def __init__(self, in_channels, enable_cross_stage=False, prev_stage_channels=None):
        super().__init__()
        self.in_channels = in_channels
        self.enable_cross_stage = enable_cross_stage
        self.prev_stage_channels = prev_stage_channels
        
        # EdgeEnhancer module
        self.edge_enhancer = EdgeEnhancer(in_channels, in_channels // 2, nn.BatchNorm2d, nn.ReLU)
        
        # Cross-stage feature processing
        if enable_cross_stage and prev_stage_channels is not None:
            # Process previous stage output; ensure channel matching
            self.cross_stage_conv = nn.Sequential(
                nn.Conv2d(prev_stage_channels, in_channels, 3, 1, 1),  # adjust channel match
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True)
            )
            # Fusion conv (includes cross-stage features)
            self.fusion_conv = nn.Sequential(
                nn.Conv2d(in_channels * 3, in_channels, 3, 1, 1),  # 3x channels: input + edge_enhancer + cross_stage
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True))
        else:
            # Original fusion conv
            self.fusion_conv = nn.Sequential(
                nn.Conv2d(in_channels * 2, in_channels, 3, 1, 1),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True))
        
        # Downsampling layer for passing to the next stage
        self.downsample_for_next = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, 2, 1),  # stride=2 downsampling
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x, edge_feature, prev_stage_feature=None):
        """BGM forward
        
        Args:
            x (torch.Tensor): input feature (B, C, H, W)
            edge_feature (torch.Tensor): edge feature (B, C, H, W)
            prev_stage_feature (torch.Tensor, optional): previous stage BGM output
            
        Returns:
            tuple: (enhanced feature, downsampled feature for next stage)
        """
        B, C, H, W = x.shape
        
        # High-frequency extraction (paper: F_response and F_HF)
        F_response = make_laplace(edge_feature, channels=1)
        F_response = F.interpolate(F_response, size=(H, W), mode='bilinear', align_corners=True)
        F_HF = x * F_response
        
        # Edge enhancement
        edge_enhanced_feature = self.edge_enhancer(F_HF)
        
        # Feature fusion
        if self.enable_cross_stage and prev_stage_feature is not None:
            # Resize previous stage feature
            prev_feature_resized = F.interpolate(prev_stage_feature, size=(H, W), mode='bilinear', align_corners=True)
            prev_feature_processed = self.cross_stage_conv(prev_feature_resized)
            
            # Fuse three features: F_HF, edge-enhanced output, previous stage feature
            fusion_feature = torch.cat([F_HF, edge_enhanced_feature, prev_feature_processed], dim=1)
        else:
            # Fuse two features: F_HF and edge-enhanced output
            fusion_feature = torch.cat([F_HF, edge_enhanced_feature], dim=1)
        
        F_output = self.fusion_conv(fusion_feature)
        
        # Generate downsampled feature for the next stage
        next_stage_feature = self.downsample_for_next(F_output)
        
        return F_output, next_stage_feature


class EGAConnector(nn.Module):
    """EGA connector to bridge features between encoder and decoder.
    
    Configurable:
    - BGM (Boundary-Guide Module)
    - AFM (Attentive Fusion Module)
    
    Supports cross-stage passing of BGM outputs; when BGM is disabled for the current stage,
    the previous stage's BGM output is channel-matched and downsampled for propagation.
    
    Args:
        in_channels (int): input channels
        out_channels (int): output channels
        enable_cross_stage (bool): enable cross-stage connections (for BGM or passing)
        prev_stage_channels (int, optional): previous stage channels for cross-stage connections
        use_bgm (bool): whether to enable BGM
        use_afm (bool): whether to enable AFM
    """
    
    def __init__(self,
                 in_channels,
                 out_channels,
                 enable_cross_stage=False,
                 prev_stage_channels=None,
                 use_bgm=True,
                 use_afm=True):
        super().__init__()
        
        self.enable_cross_stage = enable_cross_stage
        self.use_bgm = use_bgm
        self.use_afm = use_afm
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.prev_stage_channels = prev_stage_channels
        
        # Channel projection
        self.channel_proj = None
        if in_channels != out_channels:
            self.channel_proj = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )
        
        # BGM module or minimal ops for cross-stage passing
        if self.use_bgm:
            self.bgm = BGM(
                in_channels, 
                enable_cross_stage, 
                prev_stage_channels
            )
        else:
            self.bgm = None
            # Prepare channel matching and downsampling for cross-stage passing when BGM is disabled
            if self.enable_cross_stage and self.prev_stage_channels is not None:
                self.cross_stage_proj = nn.Sequential(
                    nn.Conv2d(self.prev_stage_channels, self.in_channels, 3, 1, 1),
                    nn.BatchNorm2d(self.in_channels),
                    nn.ReLU(inplace=True)
                )
                self.downsample_for_next = nn.Sequential(
                    nn.Conv2d(self.in_channels, self.in_channels, 3, 2, 1),
                    nn.BatchNorm2d(self.in_channels),
                    nn.ReLU(inplace=True)
                )
            else:
                self.cross_stage_proj = None
                self.downsample_for_next = None
        
        # Final output projection (if needed)
        self.output_proj = None
        if in_channels != out_channels:
            self.output_proj = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            )

        # Parallel attention module (optional)
        attention_channels = out_channels if out_channels != in_channels else in_channels
        
        self.afm_attention = AFM(attention_channels) if self.use_afm else None
        
        # Feature fusion parameters
        self.ega_scale = nn.Parameter(torch.ones(1) * 0.5)  # initialize to 0.5
        self.attention_weight = nn.Parameter(torch.ones(1) * 0.3)  # attention weight

    def forward(self, x, edge_feature=None, pred=None, prev_stage_bgm_output=None):
        """Forward function.
        
        Args:
            x (torch.Tensor): input feature
            edge_feature (torch.Tensor, optional): edge feature
            pred (torch.Tensor, optional): prediction feature (compatibility)
            prev_stage_bgm_output (torch.Tensor, optional): previous stage BGM output
            
        Returns:
            tuple: (output feature, current stage output for next stage)
        """
        B, C, H, W = x.shape
        
        # Channel projection
        if self.channel_proj is not None:
            x_proj = self.channel_proj(x)
        else:
            x_proj = x
        
        # Use input as edge_feature if not provided
        if edge_feature is None:
            edge_feature = x
        
        residual = x_proj
        
        # Use BGM for edge enhancement (supports cross-stage) or only cross-stage passing
        if self.use_bgm:
            enhanced_feature, next_stage_feature = self.bgm(x, edge_feature, prev_stage_bgm_output)
        else:
            # Without BGM: use projected feature as enhanced feature
            enhanced_feature = x_proj
            # Cross-stage passing: from previous stage, with channel matching and downsampling
            if self.enable_cross_stage and prev_stage_bgm_output is not None and self.cross_stage_proj is not None:
                prev_resized = F.interpolate(prev_stage_bgm_output, size=(H, W), mode='bilinear', align_corners=True)
                prev_proj = self.cross_stage_proj(prev_resized)
                next_stage_feature = self.downsample_for_next(prev_proj) if self.downsample_for_next is not None else prev_proj
            else:
                next_stage_feature = None
        
        # Output projection (if needed)
        if self.output_proj is not None:
            enhanced_feature = self.output_proj(enhanced_feature)
        
        # Attention branch (if enabled)
        if self.use_afm:
            afm_feature = self.afm_attention(enhanced_feature)
            output = (1 - self.attention_weight) * enhanced_feature + self.attention_weight * afm_feature
        else:
            # No attention branch: use enhanced_feature directly
            output = enhanced_feature
        output = output + residual * self.ega_scale
        
        return output, next_stage_feature


class AFM(nn.Module):
    """AFM (Attentive Fusion Module), merged from CBAM and GSA_CBAM
    
    Lightweight implementation to reduce parameters and computation:
    1. Channel attention (ChannelAttention)
    2. Local depth-wise attention (LocalAttention)
    3. Efficient spatial attention (2-channel → 1 conv)
    """
    def __init__(self, gate_channels, reduction_ratio=16, num_heads=4):
        super(AFM, self).__init__()
        self.gate_channels = gate_channels
        
        # 1. Lightweight channel attention
        self.channel_attention = ChannelAttention(gate_channels, reduction_ratio)
        
        # 2. Local depth-wise attention
        self.local_attention = LocalAttention(gate_channels, kernel_size=7, dilation=1)
        
        # 3. Simplified spatial attention
        self.spatial_conv = nn.Conv2d(2, 1, 3, padding=1)
        
        # 4. Fusion weights (paper: αc, αs, αl; here αs = 1 - αc - αl)
        self.alpha_c = nn.Parameter(torch.tensor(0.5))
        self.alpha_l = nn.Parameter(torch.tensor(0.3))
        
    def forward(self, x):
        # Residual connection
        residual = x
        
        # 1. Channel attention
        F_c = self.channel_attention(x)
        
        # 2. Local attention
        F_l = self.local_attention(x)
        
        # 3. Simplified spatial attention
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        M_s = torch.sigmoid(self.spatial_conv(torch.cat([avg_out, max_out], dim=1)))
        F_s = x * M_s
        
        # 4. Adaptive fusion
        alpha_s = 1 - self.alpha_c - self.alpha_l
        output = self.alpha_c * F_c + alpha_s * F_s + self.alpha_l * F_l
        
        # Residual add
        output = output + residual
        
        return output


class ChannelAttention(nn.Module):
    """Channel attention (SENet-style)"""
    def __init__(self, gate_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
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




class LocalAttention(nn.Module):
    """
    Local attention substitute using depth-wise convolutions
    
    Source: DemystifyLocalViT (https://github.com/Atten4Vis/DemystifyLocalViT)
    Original file: models/dwnet.py
    Original class: DWBlock
    
    Modifications:
    1. Input/Output format:
       - Original accepts [B, H, W, C] and permutes internally.
       - This version directly processes [B, C, H, W], removing permute to fit mmsegmentation.
    2. Simplification:
       - Removed dynamic and inhomogeneous convolution branches, keeping standard static depthwise separable conv.
    """
    def __init__(self, embed_dim, kernel_size=7, dilation=1):
        super().__init__()
        
        # pw-linear
        self.conv0 = nn.Conv2d(embed_dim, embed_dim, 1, bias=False)
        self.bn0 = nn.BatchNorm2d(embed_dim)
        
        # dw-conv
        padding = ((kernel_size - 1) // 2) * dilation
        self.conv = nn.Conv2d(embed_dim, embed_dim, kernel_size, padding=padding, dilation=dilation, groups=embed_dim)
        self.bn = nn.BatchNorm2d(embed_dim)
        
        # pw-linear
        self.conv2 = nn.Conv2d(embed_dim, embed_dim, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(embed_dim)
        
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv0(x)
        x = self.bn0(x)
        x = self.relu(x)
        
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        return x


# EnhancedSpatialGate类已被移除，使用简化的空间注意力替代


# 删除 CBAM 类，统一使用 AFM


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

def make_laplace(img, channels=1):
    """Generate Laplacian high-frequency features
    
    Args:
        img (torch.Tensor): input tensor with shape [B, C, H, W]
        channels (int): output channels, default 1
    
    Returns:
        torch.Tensor: feature map after Laplacian filtering
    """
    B, C, H, W = img.shape
    
    # Define Laplacian kernel
    laplace_kernel = torch.tensor([
        [0, -1, 0],
        [-1, 4, -1],
        [0, -1, 0]
    ], dtype=img.dtype, device=img.device).view(1, 1, 3, 3)
    
    # Apply Laplacian filtering per-channel
    laplace_out = []
    for i in range(C):
        channel_data = img[:, i:i+1, :, :]
        filtered_channel = F.conv2d(channel_data, laplace_kernel, padding=1)
        laplace_out.append(filtered_channel)
    
    # Concatenate all channels
    laplace_out = torch.cat(laplace_out, dim=1)
    
    # Adjust output channels if needed
    if channels != C:
        # Use 1x1 conv to adjust channel count
        with torch.no_grad():
            channel_adjust = nn.Conv2d(C, channels, 1, bias=False).to(img.device)
            # Simple weight init
            nn.init.xavier_uniform_(channel_adjust.weight)
            laplace_out = channel_adjust(laplace_out)
    
    return laplace_out

def upsample(x, channels):
    cc = torch.cat([x, torch.zeros(x.shape[0], x.shape[1], x.shape[2], x.shape[3], device=x.device)], dim=3)
    cc = cc.view(x.shape[0], x.shape[1], x.shape[2] * 2, x.shape[3])
    cc = cc.permute(0, 1, 3, 2)
    cc = torch.cat([cc, torch.zeros(x.shape[0], x.shape[1], x.shape[3], x.shape[2] * 2, device=x.device)], dim=3)
    cc = cc.view(x.shape[0], x.shape[1], x.shape[3] * 2, x.shape[2] * 2)
    x_up = cc.permute(0, 1, 3, 2)
    return conv_gauss(x_up, 4 * gauss_kernel(channels))

# Old version of make_laplace has been removed; using the new implementation above
