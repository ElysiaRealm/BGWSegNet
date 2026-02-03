# # dataset settings
dataset_type = 'WeedNet_RGB_Dataset'
data_root = 'data/weedmap_b/'


base_scale = (256, 256)
crop_size = (256, 256)

custom_imports = dict(
    imports=[
        'mmseg.datasets.transforms', 
        'mmseg.datasets.weednet_rgb',
        'mmseg.models.utils.size_adjust',
        'mmseg.datasets.transforms.copy_paste',
        'mmseg.datasets.transforms.transforms'  # 确保包含此导入
    ],  # 显式导入所有 Transforms
    allow_failed_imports=False)

custom_imports = dict(
    imports=['mmseg.utils.class_distribution_hook'],  # 导入自定义钩子
    allow_failed_imports=False
)

# 在配置文件中添加钩子配置
custom_hooks = [
    dict(
        type='ClassDistributionHook',
        num_classes=3,  # 根据实际类别数设置 (0:背景, 1:作物, 2:杂草, 3:黑色区域)
        interval=1      # 每个batch都统计
    )
]

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', imdecode_backend='pillow', reduce_zero_label=False),
    dict(type='RandomResize', scale=base_scale, ratio_range=(0.5, 2.0), keep_ratio=True),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', imdecode_backend='pillow', reduce_zero_label=False),
    dict(type='Resize', scale=crop_size, keep_ratio=False),
    dict(type='PackSegInputs')
]
train_dataloader = dict(  # 训练数据加载器(dataloader)的配置
    batch_size=8,  # 每一个GPU的batch size大小
    num_workers=2,  # 为每一个GPU预读取数据的进程个数
    persistent_workers=True,  # 在一个epoch结束后关闭worker进程，可以加快训练速度
    # sampler=dict(type='InfiniteSampler', shuffle=True),  # 训练时进行随机洗牌(shuffle)
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(  # 训练数据集配置
        type=dataset_type,  # 数据集类型，详见mmseg/datassets/
        data_root=data_root,  # 数据集的根目录
        data_prefix=dict(
            img_path='train/images', seg_map_path='train/labels'),  # 训练数据的前缀
        pipeline=train_pipeline)) # 数据处理流程，它通过之前创建的train_pipeline传递。
val_dataloader = dict(
    batch_size=1,  # 每一个GPU的batch size大小
    num_workers=4,  # 为每一个GPU预读取数据的进程个数
    persistent_workers=True,  # 在一个epoch结束后关闭worker进程，可以加快训练速度
    sampler=dict(type='DefaultSampler', shuffle=False),  # 训练时不进行随机洗牌(shuffle)
    dataset=dict(  # 测试数据集配置
        type=dataset_type,  # 数据集类型，详见mmseg/datassets/
        data_root=data_root,  # 数据集的根目录
        data_prefix=dict(
            img_path='test/images', seg_map_path='test/labels'),  # 测试数据的前缀
        pipeline=test_pipeline))  # 数据处理流程，它通过之前创建的test_pipeline传递。
test_dataloader = val_dataloader
# 精度评估方法，我们在这里使用 IoUMetric 进行评估
val_evaluator = dict(
    type='IoUMetric', 
    iou_metrics=['mIoU', 'mDice', 'mFscore'],
    nan_to_num=None,
    beta=1,
    collect_device='cpu',
    prefix=None
)
test_evaluator = val_evaluator
