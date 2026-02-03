# my_config.py 的完整示例

# 2. 基础配置继承（例如数据集、模型结构等）
_base_ = [
    '../_base_/models/deeplabv3plus_r50-d8.py',
    '../_base_/datasets/uav_hsi_crop.py',
    '../_base_/schedules/schedule_80k.py',
    '../_base_/default_runtime.py'
]

# 3. 覆盖或新增配置项
crop_size = (96, 96)  # 覆盖输入尺寸
data_preprocessor = dict(size=crop_size)
model = dict(data_preprocessor=data_preprocessor)
