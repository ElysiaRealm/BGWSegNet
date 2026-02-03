# mmseg/datasets/blurred_data_dataset.py
from mmseg.registry import DATASETS
from .basesegdataset import BaseSegDataset

import torch

@DATASETS.register_module()
class BlurredDataDataset(BaseSegDataset):
    """BlurredData Sliding 256x256 Dataset with 3 categories.
    
    数据集包含3个类别：背景(0)、高粱(1)、杂草(2)
    
    需要确保数据目录结构满足：
    data_root/
    ├── trainval/
    │   ├── img/
    │   └── msk/
    └── test/
        ├── img/
        └── msk/
    """

    METAINFO = dict(
        classes=(
            'background',  # 背景
            'sorghum',     # 高粱植物
            'weed',        # 杂草植物
        ),
        palette=[
            [0, 0, 0],        # 背景 (黑色)
            [0, 255, 0],      # 高粱 (绿色)
            [255, 0, 0],      # 杂草 (红色)
        ])

    def __init__(self,
                 img_suffix='.jpg',      # 图像文件后缀
                 seg_map_suffix='.png',  # 标注文件后缀
                 **kwargs) -> None:
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            filter_cfg=dict(filter_empty_gt=False, imdecode_error='strict'),  # 不过滤空标注，因为我们已经清理过数据
            **kwargs)