# mmseg/datasets/uav_hsi_crop.py
from mmseg.registry import DATASETS
from .basesegdataset import BaseSegDataset
import torch

@DATASETS.register_module()
class G_Fnir_NDVI_Dataset(BaseSegDataset):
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
            'Soil', 'Weed', 'Crop', 
        ),
        palette=[
            [0, 0, 0],        # NULL (背景)
            [255, 0, 0],    # Bare soil & Weed
            [0, 255, 0],   # Chinese cabbage
        ])

    def __init__(self,
                 img_suffix='.png',      # 按实际文件后缀修改
                 seg_map_suffix='.png',  # 按实际标注文件后缀修改
                 **kwargs) -> None:
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            reduce_zero_label=False,  # 如果类别ID从0开始，设为False
            filter_cfg=dict(filter_empty_gt=True, imdecode_error='strict'),
            **kwargs)