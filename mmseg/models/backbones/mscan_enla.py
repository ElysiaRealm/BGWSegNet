# Copyright (c) OpenMMLab. All rights reserved.
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath
from einops import rearrange, repeat
from functools import partial

from mmseg.registry import MODELS
from .encoder_decoder import EncoderDecoder


# ENLA相关辅助函数
def default(val, d):
    return val if val is not None else d

def orthogonal_matrix_chunk(cols, device=None):
    unstructured_block = torch.randn((cols, cols), device=device)
    q, r = torch.linalg.qr(unstructured_block.cpu(), mode='reduced')
    q, r = map(lambda t: t.to(device), (q, r))
    return q.t()

def gaussian_orthogonal_random_matrix(nb_rows, nb_columns, scaling=0, device=None):
    nb_full_blocks = int(nb_rows / nb_columns)

    block_list = []

    for _ in range(nb_full_blocks):
        q = orthogonal_matrix_chunk(nb_columns, device=device)
        block_list.append(q)

    remaining_rows = nb_rows - nb_full_blocks * nb_columns
    if remaining_rows > 0:
        q = orthogonal_matrix_chunk(nb_columns, device=device)
        block_list.append(q[:remaining_rows])

    final_matrix = torch.cat(block_list)

    if scaling == 0:
        multiplier = torch.randn((nb_rows, nb_columns), device=device).norm(dim=1)
    elif scaling == 1:
        multiplier = math.sqrt((float(nb_columns))) * torch.ones((nb_rows,), device=device)
    else:
        raise ValueError(f'Invalid scaling {scaling}')

    return torch.diag(multiplier) @ final_matrix

def generalized_kernel(data, *, projection_matrix, kernel_fn=nn.ReLU(), kernel_epsilon=0.001, normalize_data=True):
    b, h, *_ = data.shape

    data_normalizer = (data.shape[-1] ** -0.25) if normalize_data else 1.

    if projection_matrix is None:
        return kernel_fn(data_normalizer * data) + kernel_epsilon

    projection = repeat(projection_matrix, 'j d -> b h j d', b=b, h=h)
    projection = projection.type_as(data)

    data_dash = torch.einsum('...id,...jd->...ij', (data_normalizer * data), projection)

    data_prime = kernel_fn(data_dash) + kernel_epsilon
    return data_prime.type_as(data)

def softmax_kernel(data, *, projection_matrix, is_query, normalize_data=False, eps=1e-4, device=None):
    b, h, *_ = data.shape

    data_normalizer = (data.shape[-1] ** -0.25) if normalize_data else 1.

    ratio = (projection_matrix.shape[0] ** -0.5)

    projection = repeat(projection_matrix, 'j d -> b h j d', b=b, h=h)
    projection = projection.type_as(data)

    data_dash = torch.einsum('...id,...jd->...ij', (data_normalizer * data), projection)

    diag_data = data ** 2
    diag_data = torch.sum(diag_data, dim=-1)
    diag_data = (diag_data / 2.0) * (data_normalizer ** 2)
    diag_data = diag_data.unsqueeze(dim=-1)

    if is_query:
        data_dash = ratio * (
            torch.exp(data_dash - diag_data -
                    torch.amax(data_dash, dim=-1, keepdim=True).detach()) + eps)
    else:
        data_dash = ratio * (
            torch.exp(data_dash - diag_data - torch.amax(data_dash, dim=(-1, -2), keepdim=True).detach()) + eps)

    return data_dash.type_as(data)

def linear_attention(q, k, v):
    k_cumsum = k.sum(dim=-2)
    D_inv = 1. / torch.einsum('...nd,...d->...n', q, k_cumsum.type_as(q))
    context = torch.einsum('...nd,...ne->...de', k, v)
    out = torch.einsum('...de,...nd,...n->...ne', context, q, D_inv)
    return out

class ENLA(nn.Module):
    def __init__(self, dim_heads, nb_features=None, ortho_scaling=0, generalized_attention=False, kernel_fn=nn.ReLU(),
                 no_projection=False, attn_drop=0.):
        super().__init__()
        nb_features = default(nb_features, int(dim_heads * math.log(dim_heads)))

        self.dim_heads = dim_heads
        self.nb_features = nb_features
        self.ortho_scaling = ortho_scaling

        self.create_projection = partial(gaussian_orthogonal_random_matrix, nb_rows=self.nb_features,
                                         nb_columns=dim_heads, scaling=ortho_scaling)
        projection_matrix = self.create_projection()
        self.register_buffer('projection_matrix', projection_matrix)

        self.generalized_attention = generalized_attention
        self.kernel_fn = kernel_fn

        # if this is turned on, no projection will be used
        # queries and keys will be softmax-ed as in the original efficient attention paper
        self.no_projection = no_projection
        self.attn_drop = nn.Dropout(attn_drop)

    @torch.no_grad()
    def redraw_projection_matrix(self, device):
        projections = self.create_projection(device=device)
        self.projection_matrix.copy_(projections)
        del projections

    def forward(self, q, k, v):
        # q[b,h,n,d],b is batch ,h is multi head, n is number of batch, d is feature
        device = q.device

        if self.no_projection:
            q = q.softmax(dim=-1)
            k = k.softmax(dim=-2)

        elif self.generalized_attention:
            create_kernel = partial(generalized_kernel, kernel_fn=self.kernel_fn,
                                    projection_matrix=self.projection_matrix, device=device)
            q, k = map(create_kernel, (q, k))

        else:
            create_kernel = partial(softmax_kernel, projection_matrix=self.projection_matrix, device=device)
            q = create_kernel(q, is_query=True)
            k = create_kernel(k, is_query=False)

        attn_fn = linear_attention
        out = attn_fn(q, k, v)
        out = self.attn_drop(out)
        return out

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

class ENLTransformerBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, kernel_size=1):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.qk_scale = qk_scale
        self.conv_match1 = BasicBlock(default_conv, dim, dim, kernel_size, bias=qkv_bias, bn=False, act=None)
        self.conv_match2 = BasicBlock(default_conv, dim, dim, kernel_size, bias=qkv_bias, bn=False, act=None)
        self.conv_assembly = BasicBlock(default_conv, dim, dim, kernel_size, bias=qkv_bias, bn=False, act=None)

        self.norm1 = norm_layer(dim)
        self.attn = ENLA(dim_heads=dim, nb_features=dim, attn_drop=attn_drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        H, W = self.input_resolution
        assert H == x.shape[-2] and W == x.shape[-1], "input feature has wrong size"
        B, C, H, W = x.shape
        x = x.view(B, C, H * W).permute(0, 2, 1).contiguous()
        shortcut = x  # skip connection

        # Layer Norm
        x = self.norm1(x)
        x = x.view(B, H, W, C)
        x = x.permute(0, 3, 1, 2).contiguous()

        # ENLA
        x_embed_1 = self.conv_match1(x)
        x_embed_2 = self.conv_match2(x)
        x_assembly = self.conv_assembly(x)  # [B,C,H,W]
        if self.qk_scale is not None:
            x_embed_1 = F.normalize(x_embed_1, p=2, dim=1, eps=5e-5) * self.qk_scale
            x_embed_2 = F.normalize(x_embed_2, p=2, dim=1, eps=5e-5) * self.qk_scale
        else:
            x_embed_1 = F.normalize(x_embed_1, p=2, dim=1, eps=5e-5)
            x_embed_2 = F.normalize(x_embed_2, p=2, dim=1, eps=5e-5)
        B, C, H, W = x_embed_1.shape
        x_embed_1 = x_embed_1.permute(0, 2, 3, 1).view(B, 1, H * W, C)
        x_embed_2 = x_embed_2.permute(0, 2, 3, 1).view(B, 1, H * W, C)
        x_assembly = x_assembly.permute(0, 2, 3, 1).view(B, 1, H * W, -1)

        x = self.attn(x_embed_1, x_embed_2, x_assembly).squeeze(1)  # (B, H*W, C)
        x = x.view(B, H * W, C)

        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        x = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        return x


class DynamicConvAttention(nn.Module):
    """动态卷积注意力模块
    
    Args:
        in_channels (int): 输入通道数
        reduction (int): 通道缩减比例，默认为8
        kernel_size (int): 卷积核大小，默认为3
    """
    
    def __init__(self, in_channels, reduction=8, kernel_size=3):
        super(DynamicConvAttention, self).__init__()
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        
        # 全局平均池化
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # 动态权重生成网络
        self.weight_gen = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, kernel_size * kernel_size, 1, bias=False),
            nn.Softmax(dim=1)
        )
        
        # 输出投影
        self.out_conv = nn.Sequential(
            nn.Conv2d(in_channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        B, C, H, W = x.shape
        
        # 生成动态权重
        weights = self.avg_pool(x)  # [B, C, 1, 1]
        weights = self.weight_gen(weights)  # [B, K*K, 1, 1]
        weights = weights.view(B, self.kernel_size, self.kernel_size, 1, 1)  # [B, K, K, 1, 1]
        
        # 应用动态卷积
        # 将输入特征重塑为适合批量卷积的形式
        x_unfold = F.unfold(x, self.kernel_size, padding=self.padding)  # [B, C*K*K, H*W]
        x_unfold = x_unfold.view(B, C, self.kernel_size * self.kernel_size, H * W)  # [B, C, K*K, H*W]
        
        # 重塑权重以匹配unfold的输出
        weights_reshaped = weights.view(B, 1, self.kernel_size * self.kernel_size, 1)  # [B, 1, K*K, 1]
        
        # 应用动态权重
        out = (x_unfold * weights_reshaped).sum(dim=2)  # [B, C, H*W]
        out = out.view(B, C, H, W)  # [B, C, H, W]
        
        # 输出投影生成注意力图
        attention_map = self.out_conv(out)
        
        return attention_map


class MEEM(nn.Module):
    """Multi-scale Edge Enhancement Module (简化版本)
    
    Args:
        in_dim (int): 输入通道数
        hidden_dim (int): 隐藏层通道数
        norm: 归一化层
        act: 激活函数
    """
    def __init__(self, in_dim, hidden_dim, norm, act):
        super().__init__()
        self.in_conv = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, 1, bias=False),
            norm(hidden_dim),
            nn.Sigmoid()
        )

        self.pool = nn.AvgPool2d(3, stride=1, padding=1)

        # 只进行一次多尺度处理
        self.mid_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 1, bias=False),
            norm(hidden_dim),
            nn.Sigmoid()
        )
        self.edge_enhance = EdgeEnhancer(hidden_dim, norm, act)

        self.out_conv = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, in_dim, 1, bias=False),
            norm(in_dim),
            act()
        )

    def forward(self, x):
        # 初始特征
        mid = self.in_conv(x)
        out = mid

        # 一次多尺度处理（t=1）
        mid = self.pool(mid)
        mid = self.mid_conv(mid)
        edge_feat = self.edge_enhance(mid)

        # 拼接特征
        out = torch.cat([out, edge_feat], dim=1)

        out = self.out_conv(out)

        return out


class EdgeEnhancer(nn.Module):
    """边缘增强模块
    
    Args:
        in_dim (int): 输入通道数
        norm: 归一化层
        act: 激活函数
    """
    def __init__(self, in_dim, norm, act):
        super().__init__()
        self.out_conv = nn.Sequential(
            nn.Conv2d(in_dim, in_dim, 1, bias=False),
            norm(in_dim),
            nn.Sigmoid()
        )
        self.pool = nn.AvgPool2d(3, stride=1, padding=1)
    
    def forward(self, x):
        edge = self.pool(x)
        edge = x - edge
        edge = self.out_conv(edge)
        return x + edge


@MODELS.register_module()
class SegNeXt_EGAConnect(EncoderDecoder):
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
        
        # 创建边缘预测层
        self.edge_pred_layers = nn.ModuleList()
        embed_dims = []
        if hasattr(self.backbone, 'embed_dims'):
            embed_dims = self.backbone.embed_dims
            for dim in embed_dims:
                self.edge_pred_layers.append(nn.Conv2d(dim, 1, kernel_size=1))
        
        # 创建EGA连接器
        self.ega_connectors = nn.ModuleList()
        # 创建ENLTransformerBlock
        self.enl_transformers = nn.ModuleList()
        # 创建特征融合层
        self.feature_fusion_layers = nn.ModuleList()
        
        if hasattr(self.decode_head, 'in_channels'):
            in_channels = self.decode_head.in_channels
            if isinstance(in_channels, (list, tuple)):
                for i, channel in enumerate(in_channels):
                    if embed_dims and i < len(embed_dims):
                        self.ega_connectors.append(
                            EGAConnector(channel, channel)
                        )
                        
                        # 添加ENLTransformerBlock
                        # 计算输入分辨率（假设从高到低分辨率）
                        base_resolution = 608  # 输入图像为608x608（与phenobench.py配置一致）
                        resolution = base_resolution // (2 ** (i + 2))  # 每个阶段分辨率递减
                        self.enl_transformers.append(
                            ENLTransformerBlock(
                                dim=channel,
                                input_resolution=(resolution, resolution),
                                num_heads=8,
                                mlp_ratio=4.0,
                                qkv_bias=True,
                                drop=0.1,
                                attn_drop=0.1,
                                drop_path=0.1
                            )
                        )
                        
                        # 添加特征融合层（将EGA和ENL特征融合）
                        self.feature_fusion_layers.append(
                            nn.Sequential(
                                nn.Conv2d(channel * 2, channel, 3, 1, 1, bias=False),
                                nn.BatchNorm2d(channel),
                                nn.ReLU(inplace=True),
                                nn.Conv2d(channel, channel, 1, bias=False),
                                nn.BatchNorm2d(channel),
                                nn.Sigmoid()
                            )
                        )

    def extract_feat(self, inputs):
        """Extract features from images with EGA and ENL connections."""
        # 从骨干网络提取特征
        x = self.backbone(inputs)
        
        # 如果骨干网络不是MSCAN_EGAConnect，则应用EGA和ENL双分支连接
        if not hasattr(self.backbone, 'stage1_to_stage2_connectors'):
            # 生成边缘预测
            edge_preds = []
            for i, feat in enumerate(x):
                if len(self.edge_pred_layers) > 0 and i < len(self.edge_pred_layers):
                    edge_preds.append(self.edge_pred_layers[i](feat))
                else:
                    # 如果没有对应的边缘预测层，创建一个零张量
                    edge_preds.append(torch.zeros((feat.shape[0], 1, feat.shape[2], feat.shape[3]), device=feat.device))
            
            # 应用双分支连接：EGA分支 + ENL分支
            enhanced_feats = []
            for i, feat in enumerate(x):
                if (len(self.ega_connectors) > 0 and i < len(self.ega_connectors) and 
                    len(self.enl_transformers) > 0 and i < len(self.enl_transformers) and
                    len(self.feature_fusion_layers) > 0 and i < len(self.feature_fusion_layers)):
                    
                    # 分支1：EGA处理
                    edge_pred = edge_preds[i]
                    ega_feat = self.ega_connectors[i](feat, None, edge_pred)
                    
                    # 分支2：ENLTransformerBlock处理
                    enl_feat = self.enl_transformers[i](feat)
                    
                    # 特征融合：将EGA和ENL特征拼接后融合
                    concat_feat = torch.cat([ega_feat, enl_feat], dim=1)
                    fusion_weight = self.feature_fusion_layers[i](concat_feat)
                    
                    # 加权融合：使用注意力权重进行特征融合
                    enhanced_feat = ega_feat * fusion_weight + enl_feat * (1 - fusion_weight)
                    enhanced_feats.append(enhanced_feat)
                    
                elif len(self.ega_connectors) > 0 and i < len(self.ega_connectors):
                    # 如果只有EGA连接器，使用原始逻辑
                    edge_pred = edge_preds[i]
                    enhanced_feat = self.ega_connectors[i](feat, None, edge_pred)
                    enhanced_feats.append(enhanced_feat)
                else:
                    enhanced_feats.append(feat)
            
            x = enhanced_feats
        
        # 应用neck（如果有）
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


class EGAConnector(nn.Module):
    """EGA连接器，用于连接编码器和解码器之间的特征。
    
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
        
        # MEEM模块（简化版本）
        self.meem = MEEM(in_channels, in_channels // 2, nn.BatchNorm2d, nn.ReLU)
        
        # 融合卷积（调整输入通道数为2倍，因为现在只有input_feature和meem_feature）
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, 3, 1, 1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True))

        # 动态卷积注意力模块
        self.attention = DynamicConvAttention(out_channels)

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
        
        # 注释掉原始的边界注意力和反向注意力
        # # 反向注意力
        # background_att = 1 - pred_sigmoid
        # background_x = x * background_att
        # 
        # # 边界注意力
        # edge_pred = make_laplace(pred_sigmoid, 1)
        # pred_feature = x * edge_pred
        
        # 高频特征（保留）
        edge_input = make_laplace(edge_feature, channels=1)
        edge_input = F.interpolate(edge_input, size=(H, W), mode='bilinear', align_corners=True)
        input_feature = x * edge_input
        # edge_input = F.interpolate(edge_feature, size=(H, W), mode='bilinear', align_corners=True)
        # input_feature = x * edge_input
        
        # 使用MEEM模块替换边界注意力和反向注意力
        meem_feature = self.meem(input_feature)
        
        # 融合特征（现在只使用MEEM特征和高频特征）
        fusion_feature = torch.cat([input_feature, meem_feature], dim=1)
        fusion_feature = self.fusion_conv(fusion_feature)
        
        # 应用注意力
        attention_map = self.attention(fusion_feature)
        fusion_feature = fusion_feature * attention_map
        
        # 最终输出
        output = fusion_feature + residual
        output = self.cbam(output)
        
        return output


class CBAM(nn.Module):
    def __init__(self, gate_channels, reduction_ratio=16):
        super(CBAM, self).__init__()
        self.ChannelGate = ChannelGate(gate_channels, reduction_ratio)
        self.SpatialGate = SpatialGate()
    def forward(self, x):
        x_out = self.ChannelGate(x)
        x_out = self.SpatialGate(x_out)
        return x_out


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

def make_laplace(img, channels=3):
    """生成拉普拉斯高频特征"""
    kernel = torch.tensor([[-1., -1., -1.],
                          [-1., 8., -1.],
                          [-1., -1., -1.]], device=img.device)
    kernel = kernel.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
    
    # 对输入进行padding
    img_padded = F.pad(img, (1, 1, 1, 1), mode='reflect')
    
    # 应用拉普拉斯滤波器
    laplace = F.conv2d(img_padded, kernel, groups=channels)
    
    return laplace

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
