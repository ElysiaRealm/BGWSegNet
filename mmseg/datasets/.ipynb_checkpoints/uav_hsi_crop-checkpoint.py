# mmseg/datasets/uav_hsi_crop.py
from mmseg.registry import DATASETS
from .basesegdataset import BaseSegDataset
import torch

@DATASETS.register_module()
class UAV_HSI_Crop_Dataset(BaseSegDataset):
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
            'NULL', 'Bare soil & Weed', 'Chinese cabbage', 'Millet',
            'Leaf mustard', 'Green bean', 'Spinach', 'Bok Choy', 'Turnip',
            'Cotton', 'Corn', 'Carrot', 'Sorghum', 'Pumpkin', 'Kohlrabi',
            'Scallion', 'Sweet potato', 'Peanut', 'Sesame', 'Beans', 'Road',
            'Tobacco', 'Holly', 'Cauliflower', 'Eggplant', 'Daikon',
            'Sichuan Peppercorn', 'Mulched field', 'Tree', 'Okra'
        ),
        palette=[
            [0, 0, 0],        # NULL (背景)
            [139, 69, 19],    # Bare soil & Weed
            [60, 179, 113],   # Chinese cabbage
            [255, 165, 0],    # Millet
            [50, 205, 50],    # Leaf mustard
            [34, 139, 34],    # Green bean
            [0, 255, 0],      # Spinach
            [124, 252, 0],    # Bok Choy
            [255, 215, 0],    # Turnip
            [107, 142, 35],   # Cotton
            [255, 140, 0],    # Corn
            [255, 99, 71],    # Carrot
            [205, 92, 92],    # Sorghum
            [255, 69, 0],     # Pumpkin
            [218, 165, 32],   # Kohlrabi
            [0, 255, 127],    # Scallion
            [210, 105, 30],   # Sweet potato
            [139, 0, 0],      # Peanut
            [184, 134, 11],   # Sesame
            [85, 107, 47],    # Beans
            [128, 128, 128],  # Road
            [0, 128, 0],      # Tobacco
            [107, 142, 35],   # Holly
            [60, 179, 113],   # Cauliflower
            [138, 43, 226],   # Eggplant
            [210, 180, 140],  # Daikon
            [255, 0, 0],      # Sichuan Peppercorn
            [255, 228, 196],  # Mulched field
            [34, 139, 34],    # Tree
            [255, 105, 180]   # Okra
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
        
    # def __getitem__(self, idx):
    #     data = super().__getitem__(idx)
        
    #     # 正确访问数据
    #     img = data['inputs']  # 图像张量 [C, H, W]
    #     gt_seg = data['data_samples'].gt_sem_seg.data  # 标注张量 [1, H, W]
        
    #     # 检查 NaN 和数据类型
    #     assert not torch.isnan(img).any(), f"图像数据中存在 NaN，索引: {idx}"
    #     assert not torch.isnan(gt_seg).any(), f"标注数据中存在 NaN，索引: {idx}"
    #     assert gt_seg.dtype == torch.long, f"标注数据类型应为 long，实际是 {gt_seg.dtype}"
        
    #     return data