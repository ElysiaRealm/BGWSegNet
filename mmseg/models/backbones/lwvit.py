import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import build_norm_layer
from mmengine.model import BaseModule
from mmseg.models.backbones import MixVisionTransformer
from mmseg.registry import MODELS


@MODELS.register_module()
class LWViT(BaseModule):
    """Lightweight Vision Transformer backbone for segmentation.
    
    Modified from SplitLawin to only use visible light branch.
    """
    
    def __init__(self,
                 in_channels=3,
                 embed_dims=64,
                 num_stages=4,
                 num_layers=[3, 4, 6, 3],
                 num_heads=[1, 2, 4, 8],
                 patch_sizes=[7, 3, 3, 3],
                 strides=[4, 2, 2, 2],
                 sr_ratios=[8, 4, 2, 1],
                 out_indices=(0, 1, 2, 3),
                 mlp_ratio=4,
                 qkv_bias=True,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 norm_cfg=dict(type='LN'),
                 act_cfg=dict(type='GELU'),
                 pretrained=None,
                 init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        
        # Use MiT backbone as the main backbone
        self.backbone = MixVisionTransformer(
            in_channels=in_channels,
            embed_dims=embed_dims,
            num_stages=num_stages,
            num_layers=num_layers,
            num_heads=num_heads,
            patch_sizes=patch_sizes,
            strides=strides,
            sr_ratios=sr_ratios,
            out_indices=out_indices,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            norm_cfg=norm_cfg,
            act_cfg=act_cfg,
            pretrained=pretrained
        )
        
        # Calculate output channels for decoder
        # MiT backbone outputs channels = embed_dims * num_heads for each stage
        self.channels = [embed_dims * num_heads[i] for i in range(num_stages)]
        
    def forward(self, x):
        """Forward function."""
        # Only use visible light branch (first 3 channels)
        if x.shape[1] > 3:
            x = x[:, :3, :, :]
        
        # Get features from all stages
        features = self.backbone(x)
        
        return features
    
    def train(self, mode=True):
        """Set the training mode."""
        super().train(mode)
        self.backbone.train(mode)
        return self