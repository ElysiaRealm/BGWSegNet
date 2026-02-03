import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import build_norm_layer, build_activation_layer
from mmengine.model import BaseModule
from mmseg.registry import MODELS


class CEDB(BaseModule):
    """Concat Extended Downsampling Block"""
    
    def __init__(self, in_channels, out_channels, is_first=False, is_last=False):
        super().__init__()
        self.is_first = is_first
        self.is_last = is_last
        
        # Calculate internal channels
        if is_first:
            self.c1 = in_channels
        else:
            self.c1 = in_channels // 2
            
        # Depthwise convolution 1
        self.dw_conv1 = nn.Sequential(
            nn.Conv2d(self.c1, self.c1, kernel_size=3, stride=1, padding=1, groups=self.c1),
            build_norm_layer(dict(type='BN'), self.c1)[1],
            build_activation_layer(dict(type='GELU'))
        )
        
        # Depthwise convolution 2
        # Input to dw_conv2 is concatenation of x1 and x2 (both c1 channels) -> 2*c1
        self.c2 = self.c1 * 2
        self.dw_conv2 = nn.Sequential(
            nn.Conv2d(self.c2, self.c2, kernel_size=3, stride=1, padding=1, groups=self.c2),
            build_norm_layer(dict(type='BN'), self.c2)[1],
            build_activation_layer(dict(type='GELU'))
        )
        
        # Channel shuffle groups
        self.groups = 2
        
        # Dilated convolutions
        # Input to dilated convs is x_processed (c2) + x2 (c1) = 3*c1
        self.c3 = self.c2 + self.c1
        
        # Padding calculation for splitting into 4
        if self.c3 % 4 != 0:
            self.padding_channels = 4 - (self.c3 % 4)
        else:
            self.padding_channels = 0
            
        self.c3_padded = self.c3 + self.padding_channels
        self.split_size = self.c3_padded // 4
        
        self.dilation_rates = [1, 2, 5, 8]
        self.dilated_convs = nn.ModuleList()
        
        for d in self.dilation_rates:
            self.dilated_convs.append(nn.Sequential(
                nn.Conv2d(self.split_size, self.split_size, kernel_size=3, stride=1, 
                         padding=d, dilation=d, groups=self.split_size),
                build_norm_layer(dict(type='BN'), self.split_size)[1],
                build_activation_layer(dict(type='GELU'))
            ))
        
        # Final 1x1 convolution
        # Input is concatenation of 4 dilated outputs -> 4 * split_size = c3_padded
        self.final_conv = nn.Sequential(
            nn.Conv2d(self.c3_padded, out_channels, kernel_size=1, stride=1),
            build_norm_layer(dict(type='BN'), out_channels)[1],
            build_activation_layer(dict(type='GELU'))
        )
        
    def forward(self, x):
        if self.is_first:
            # For first block, replicate input instead of split
            x1 = x
            x2 = x
        else:
            # Split input along channel dimension
            channels = x.shape[1]
            x1 = x[:, :channels//2, :, :]
            x2 = x[:, channels//2:, :, :]
        
        # Downsample with max pooling and average pooling
        if not self.is_last:
            x1 = F.max_pool2d(x1, kernel_size=2, stride=2)
            x2 = F.avg_pool2d(x2, kernel_size=2, stride=2)
        
        x1 = self.dw_conv1(x1)
        x2 = self.dw_conv1(x2)
        
        # Concatenate and channel shuffle
        x_cat = torch.cat([x1, x2], dim=1)
        x_shuffled = self.custom_channel_shuffle(x_cat, self.groups)
        
        x_processed = self.dw_conv2(x_shuffled)
        x_final = torch.cat([x_processed, x2], dim=1)
        
        # Split for dilated convolutions
        if self.padding_channels > 0:
            x_final = F.pad(x_final, (0, 0, 0, 0, 0, self.padding_channels))
            
        splits = torch.split(x_final, self.split_size, dim=1)
        
        # Apply dilated convolutions
        dilated_outputs = []
        for i, conv in enumerate(self.dilated_convs):
            dilated_outputs.append(conv(splits[i]))
        
        # Concatenate and final convolution
        out = torch.cat(dilated_outputs, dim=1)
        out = self.final_conv(out)
        
        return out
    
    def custom_channel_shuffle(self, x, groups):
        """Custom channel shuffle implementation to avoid CUDA backend issues"""
        batch_size, num_channels, height, width = x.size()
        channels_per_group = num_channels // groups
        
        # Reshape to [batch_size, groups, channels_per_group, height, width]
        x = x.view(batch_size, groups, channels_per_group, height, width)
        
        # Transpose to [batch_size, channels_per_group, groups, height, width]
        x = x.transpose(1, 2).contiguous()
        
        # Reshape back to original shape
        x = x.view(batch_size, num_channels, height, width)
        
        return x


class GL_SFB(BaseModule):
    """Global-Local Semantic Fusion Block"""
    
    def __init__(self, channels):
        super().__init__()
        self.conv1d = nn.Conv1d(channels, channels, kernel_size=3, stride=1, padding=1)
        num_groups = 32 if channels % 32 == 0 else 16 if channels % 16 == 0 else 8 if channels % 8 == 0 else 4 if channels % 4 == 0 else 2 if channels % 2 == 0 else 1
        self.conv2d = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, stride=1),
            build_norm_layer(dict(type='GN', num_groups=num_groups), channels)[1]
        )
        
    def forward(self, local_feat, global_feat):
        # Channel attention
        fused = local_feat + global_feat
        gap = F.adaptive_avg_pool2d(fused, (1, 1))
        gap = gap.view(gap.size(0), gap.size(1), -1)
        
        # 1D convolution for channel attention
        attention = self.conv1d(gap)
        attention = torch.sigmoid(attention)
        attention = attention.unsqueeze(-1)
        
        # Feature fusion
        enhanced_global = torch.sigmoid(global_feat) * attention
        processed_local = self.conv2d(local_feat)
        
        out = enhanced_global + processed_local
        return out


class PITSEM(BaseModule):
    """Parallel Input Transformer Semantic Enhancement Module"""
    
    def __init__(self, channels, num_heads=8, expansion_factor=4):
        super().__init__()
        
        self.C = channels
        self.expansion_factor = expansion_factor
        self.num_heads = num_heads
        
        # Shared transformer components
        self.q_conv = nn.Sequential(
            nn.Conv2d(self.C, self.C, kernel_size=1, stride=1),
            self._get_gn(self.C)
        )
        self.k_conv = nn.Sequential(
            nn.Conv2d(self.C, self.C, kernel_size=1, stride=1),
            self._get_gn(self.C)
        )
        self.v_conv = nn.Sequential(
            nn.Conv2d(self.C, self.C * 2, kernel_size=1, stride=1),
            self._get_gn(self.C * 2)
        )
        
        # FFN components
        self.ffn_expand = nn.Sequential(
            nn.Conv2d(self.C, self.C * self.expansion_factor, kernel_size=1, stride=1),
            self._get_gn(self.C * self.expansion_factor),
            build_activation_layer(dict(type='GELU'))
        )
        self.ffn_reduce = nn.Sequential(
            nn.Conv2d(self.C * self.expansion_factor, self.C, kernel_size=1, stride=1),
            self._get_gn(self.C)
        )
        
        # Global-Local fusion blocks
        self.gl_sfb_l = GL_SFB(self.C)
        self.gl_sfb_h = GL_SFB(self.C)
        
        self.dropout = nn.Dropout2d(0.2)
    
    def _get_gn(self, num_channels):
        groups = 32
        while groups > 1 and num_channels % groups != 0:
            groups //= 2
        return build_norm_layer(dict(type='GN', num_groups=groups), num_channels)[1]
        
    def forward(self, l_input, h_input):
        B, C, H, W = l_input.shape
        
        # Query, Key, Value projections
        Q = self.q_conv(l_input).view(B, C, -1).permute(0, 2, 1)
        K = self.k_conv(h_input).view(B, C, -1).permute(0, 2, 1)
        V = self.v_conv(h_input).view(B, C * 2, -1).permute(0, 2, 1)
        
        # Attention computation
        attn = torch.matmul(Q, K.transpose(-2, -1)) / (C ** 0.5)
        attn = F.softmax(attn, dim=-1)
        attn_out = torch.matmul(attn, V)
        attn_out = attn_out.permute(0, 2, 1).view(B, C * 2, H, W)
        
        # Split attention output
        l_global = attn_out[:, :C, :, :]
        h_global = attn_out[:, C:, :, :]
        
        # Global-Local fusion
        l_fused = self.gl_sfb_l(l_input, l_global)
        h_fused = self.gl_sfb_h(h_input, h_global)
        
        # FFN
        l_out = self.ffn_expand(l_fused)
        l_out = self.dropout(l_out)
        l_out = self.ffn_reduce(l_out)
        l_out = self.dropout(l_out)
        
        h_out = self.ffn_expand(h_fused)
        h_out = self.dropout(h_out)
        h_out = self.ffn_reduce(h_out)
        h_out = self.dropout(h_out)
        
        return l_out + l_input, h_out + h_input


class FEB(BaseModule):
    """Fusion Enhancement Block"""
    
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels * 2, kernel_size=1, stride=1),
            build_norm_layer(dict(type='BN'), channels * 2)[1],
            nn.Sigmoid()
        )
        # Reduction layer to match channel dimensions
        self.reduce = nn.Conv2d(channels * 2, channels, kernel_size=1, stride=1)
        
    def forward(self, encoder_feat, global_feat):
        if encoder_feat.shape[-2:] != global_feat.shape[-2:]:
            global_feat = F.interpolate(global_feat, size=encoder_feat.shape[-2:], mode='bilinear', align_corners=False)
        concat_feat = torch.cat([encoder_feat, global_feat], dim=1)
        gate = self.conv(concat_feat)
        out = concat_feat * gate
        return self.reduce(out)


@MODELS.register_module()
class HCTUNet(BaseModule):
    """HCT-UNet backbone with CNN-Transformer hybrid architecture"""
    
    def __init__(self, 
                 in_channels=3,
                 base_channels=64,
                 num_stages=5,
                 expansion_rates=[1, 2, 4, 8, 16],
                 num_heads=8,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        
        self.num_stages = num_stages
        self.channels = [base_channels * rate for rate in expansion_rates]
        
        # Encoder: CEDB blocks
        self.encoder = nn.ModuleList()
        for i in range(num_stages):
            if i == 0:
                # First block
                self.encoder.append(CEDB(in_channels, self.channels[i], is_first=True))
            elif i == num_stages - 1:
                # Last block
                self.encoder.append(CEDB(self.channels[i-1], self.channels[i], is_last=True))
            else:
                # Middle blocks
                self.encoder.append(CEDB(self.channels[i-1], self.channels[i]))
        
        # PITSEM for semantic enhancement
        self.pitsem = PITSEM(self.channels[-1], num_heads=num_heads)
        
        # Decoder: FEB blocks
        self.decoder = nn.ModuleList()
        for i in range(num_stages - 1):
            self.decoder.append(FEB(self.channels[num_stages - 2 - i]))
        
        # Upsampling layers
        self.upsample_layers = nn.ModuleList()
        for i in range(num_stages - 1):
            in_ch = self.channels[num_stages - 1 - i]
            out_ch = self.channels[num_stages - 2 - i]
            self.upsample_layers.append(
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
            )
        
    def forward(self, x):
        # Encoder forward pass
        encoder_features = []
        current = x
        
        for i, block in enumerate(self.encoder):
            current = block(current)
            encoder_features.append(current)
        
        # PITSEM semantic enhancement
        # transformer_input should come from the last encoder stage (which has highest channels)
        transformer_input = current
        l_enhanced, h_enhanced = self.pitsem(transformer_input, transformer_input)
        # Use only one of the enhanced features to maintain correct channel dimensions
        global_feat = l_enhanced
        
        # Decoder forward pass with feature fusion
        decoder_features = []
        current = global_feat
        
        for i in range(self.num_stages - 1):
            # Upsample
            current = self.upsample_layers[i](current)
            
            # Feature fusion with FEB
            idx = self.num_stages - 2 - i
            current = self.decoder[i](encoder_features[idx], current)
            
            decoder_features.append(current)
        
        return tuple(decoder_features)
