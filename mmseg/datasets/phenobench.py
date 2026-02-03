# mmseg/datasets/uav_hsi_crop.py
from mmseg.registry import DATASETS
from .basesegdataset import BaseSegDataset

import torch

@DATASETS.register_module()
class PhenoBench_Dataset(BaseSegDataset):
    """UAV HSI Crop Dataset with 29 categories.
    
    需要确保数据目录结构满足：
    data_root/
    ├── images
    │   ├── train
    │   └── test
    └── annotations
        ├── train
        └── test
    """

    METAINFO = dict(
        classes=(
            'Soil', 'Crop', 'Weed', 
        ),
        palette=[
            [0, 0, 0],        # NULL (背景)
            [255, 0, 0],   #  Crop
            [0, 255, 0],   # Weed
        ])

    def __init__(self,
                 img_suffix='.png',      # 按实际文件后缀修改
                 seg_map_suffix='.png',  # 按实际标注文件后缀修改
                 tile_size: int = None,
                 tile_stride: int = None,
                 **kwargs) -> None:
        self.tile_size = tile_size
        self.tile_stride = tile_stride
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            filter_cfg=dict(filter_empty_gt=True, imdecode_error='strict'),
            **kwargs)

    def load_data_list(self):
        data_list = super().load_data_list()
        if self.test_mode or self.tile_size is None or self.tile_stride is None:
            return data_list
        new_list = []
        ts = self.tile_size
        for di in data_list:
            offsets = [(0, 0), (0, ts), (ts, 0), (ts, ts)]
            for oy, ox in offsets:
                ndi = di.copy()
                ndi['tile_offset'] = (oy, ox)
                ndi['tile_crop_size'] = (ts, ts)
                new_list.append(ndi)
        return new_list
