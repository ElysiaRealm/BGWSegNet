# my_config.py 的完整示例

# 2. 基础配置继承（例如数据集、模型结构等）
_base_ = [
    '../_base_/models/deeplabv3plus_r50-d8.py',
    '../_base_/datasets/g_fnir_ndvi.py',
    '../_base_/schedules/schedule_gfnirndvi.py',
    '../_base_/default_runtime.py'
]

# public/home/acgk1mtc2b/mmsegmentation/configs/_base_/models/deeplabv3plus_r50-d8.py

# 3. 覆盖或新增配置项
# crop_size = (704, 704)  # 覆盖输入尺寸
# data_preprocessor = dict(size=crop_size)
# model = dict(data_preprocessor=data_preprocessor)

# 模型设置
model = dict(
    decode_head=dict(
        num_classes=3,  # 3个类别
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            # class_weight=[1.0, 2.0, 5.0],
            loss_weight=1.0)))

# 数据设置
data_root = 'data/g_fnir_ndvi/'
crop_size = (704, 704)

# 训练设置
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=150, val_interval=1)