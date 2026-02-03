# 数据集设置
dataset_type = 'G_Fnir_NDVI_Dataset'
data_root = 'data/g_fnir_ndvi/'
crop_size = (704, 704)

custom_imports = dict(
    imports=['mmseg.datasets.g_fnir_ndvi', 'mmseg.datasets.samplers.crop_aware_sampler', 'mmseg.datasets.samplers.reverse_order_sampler'],
    allow_failed_imports=False)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False, imdecode_backend='pillow'),
    dict(type='RandomResize',
        # scale=(704, 704),  # scale=(1408, 1408)
        # ratio_range=(0.5, 2.0),
        # keep_ratio=False),
        scale=(1024, 752),  # 最大边不超过1024，保持长宽比
        ratio_range=(0.8, 1.2),  # 放宽比例变化范围
        keep_ratio=True,  # 关键参数，保持原始比例
        interpolation='bilinear',  # 更高精度的插值
    ),
    dict(type='RandomCrop',
        # crop_size=crop_size,
        # cat_max_ratio=0.75),
        crop_size=(960, 704),  # 匹配原始宽高比≈1.38 (1296/964≈1.344)
        cat_max_ratio=0.75,
    ),
    dict(type='RandomFlip',
        prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs')
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', reduce_zero_label=False, imdecode_backend='pillow'),
    dict(type='Resize',
        scale=(1296, 964),  # 保持原始图像尺寸
        keep_ratio=True,
        interpolation='bilinear'),
    dict(type='PackSegInputs')
]

train_dataloader = dict(
    batch_size=4,
    num_workers=2,
    persistent_workers=True,
    # sampler=dict(type='DefaultSampler', shuffle=True),
    sampler=dict(
        type='CropAwareSampler',
        crop_class=2,  # 根据你的实际类别ID调整
        boost_factor=10,
        shuffle=True  # 启用随机乱序
    ),
    # sampler=dict(type='ReverseOrderSampler'),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='images/train', 
            seg_map_path='annotations/train'),
        pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='images/test', 
            seg_map_path='annotations/test'),
        pipeline=test_pipeline))

test_dataloader = val_dataloader

val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = val_evaluator