import torch
import torch.nn as nn
from typing import Dict

from mmcv.cnn import ConvModule
from mmseg.registry import MODELS
from mmseg.models.decode_heads.decode_head import BaseDecodeHead
from mmseg.models.utils import resize


@MODELS.register_module()
class BinaryEdgeHead(BaseDecodeHead):
    """Binary auxiliary head with edge supervision.

    Produces a 1-channel segmentation logit and a 1-channel edge logit.
    Uses FocalLoss (sigmoid) and TVLoss for segmentation, BoundaryLoss for edge.
    """

    def __init__(self,
                 num_convs: int = 2,
                 kernel_size: int = 3,
                 dilation: int = 1,
                 **kwargs):
        super().__init__(**kwargs)
        assert self.out_channels == 1, 'Use out_channels=1 for binary head.'

        convs = []
        in_ch = self.in_channels
        for i in range(num_convs):
            convs.append(
                ConvModule(
                    in_ch if i == 0 else self.channels,
                    self.channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                    dilation=dilation,
                    conv_cfg=self.conv_cfg,
                    norm_cfg=self.norm_cfg,
                    act_cfg=self.act_cfg,
                ))
        self.convs = nn.Sequential(*convs)

        self.seg_cls = nn.Conv2d(self.channels, self.out_channels, kernel_size=1)
        self.edge_cls = nn.Conv2d(self.channels, 1, kernel_size=1)

    def forward(self, inputs):
        x = self._transform_inputs(inputs)
        feat = self.convs(x)
        seg_logit = self.seg_cls(feat)
        edge_logit = self.edge_cls(feat)
        return seg_logit, edge_logit

    def _stack_batch_gt(self, batch_data_samples):
        gt_semantic_segs = [
            data_sample.gt_sem_seg.data for data_sample in batch_data_samples
        ]
        gt_sem_segs = torch.stack(gt_semantic_segs, dim=0)

        if hasattr(batch_data_samples[0], 'gt_edge_map'):
            gt_edge_segs = [
                data_sample.gt_edge_map.data for data_sample in batch_data_samples
            ]
            gt_edge_segs = torch.stack(gt_edge_segs, dim=0)
        else:
            gt_edge_segs = torch.zeros_like(gt_sem_segs)
        return gt_sem_segs, gt_edge_segs

    def loss_by_feat(self, seg_edge_logits, batch_data_samples) -> Dict:
        loss = dict()
        seg_logit, edge_logit = seg_edge_logits
        sem_label, bd_label = self._stack_batch_gt(batch_data_samples)

        seg_logit = resize(
            input=seg_logit,
            size=sem_label.shape[2:],
            mode='bilinear',
            align_corners=self.align_corners)
        edge_logit = resize(
            input=edge_logit,
            size=bd_label.shape[2:],
            mode='bilinear',
            align_corners=self.align_corners)

        sem_label = sem_label.squeeze(1)
        bd_label = bd_label.squeeze(1)

        focal_loss = self.loss_decode[0](
            seg_logit, sem_label, ignore_index=self.ignore_index)
        tv_loss = self.loss_decode[1](
            seg_logit, sem_label, ignore_index=self.ignore_index)
        bd_loss = self.loss_decode[2](edge_logit, bd_label)

        loss['loss_focal'] = focal_loss
        loss['loss_tv'] = tv_loss
        loss['loss_edge'] = bd_loss
        return loss