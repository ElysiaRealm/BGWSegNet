import torch
import torch.nn.functional as F
from mmengine.model import BaseModule

class ResizeToMatch(BaseModule):
    def __init__(self, target_key='gt_sem_seg', mode='nearest'):
        super().__init__()
        self.target_key = target_key
        self.mode = mode

    def forward(self, results):
        pred = results.pred_sem_seg.data
        target = results.get(self.target_key).data
        
        if pred.shape[-2:] != target.shape[-2:]:
            # 调整预测图尺寸以匹配标签
            pred = F.interpolate(
                pred,
                size=target.shape[-2:],
                mode=self.mode,
                align_corners=None if self.mode == 'nearest' else False
            )
            results.pred_sem_seg.data = pred
        
        return results

    def __repr__(self):
        return f'ResizeToMatch(target_key={self.target_key}, mode={self.mode})'