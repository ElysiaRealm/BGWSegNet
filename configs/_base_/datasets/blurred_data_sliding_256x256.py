# dataset settings
dataset_type = 'BlurredDataDataset'
data_root = 'data/MotionBlurred_b/'

# 图像尺寸设置
base_scale = (256, 256)  # 原始图像尺寸 (宽度, 高度)
crop_size = (256, 256)   # 裁剪尺寸

# 自定义导入（如果需要特殊功能可以取消注释）
# custom_imports = dict(
#     imports=['mmseg.datasets.blurred_data_dataset'],
#     allow_failed_imports=False
# )

# 训练数据处理流程
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', imdecode_backend='pillow', reduce_zero_label=False),
    
    # 数据增强
    # dict(
    #     type='RandomResize',
    #     scale=(256, 256),
    #     ratio_range=(0.8, 1.2),
    #     keep_ratio=True
    # ),
    # dict(
    #     type='RandomCrop',
    #     crop_size=crop_size,
    #     cat_max_ratio=0.75
    # ),
    dict(
        type='RandomFlip',
        prob=0.5
    ),
    dict(type='PhotoMetricDistortion'),
    
    # 可选的复制粘贴增强（针对小目标）
    # dict(
    #     type='CopyPaste',
    #     max_num_pasted=3,
    #     prob=0.5,
    #     selected_classes=[1, 2],  # 只复制高粱和杂草
    #     min_object_size=50,
    #     paste_scale_range=(0.8, 1.2),
    #     paste_rotation_range=(-30, 30)
    # ),
    
    dict(type='PackSegInputs')
]

# 测试数据处理流程
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', imdecode_backend='pillow', reduce_zero_label=False),
    # dict(
    #     type='Resize',
    #     scale=(256, 256),
    #     keep_ratio=True
    # ),
    # dict(
    #     type='CenterCrop',
    #     crop_size=crop_size
    # ),
    dict(type='PackSegInputs')
]

# 训练数据加载器配置
train_dataloader = dict(
    batch_size=8,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='trainval/img', 
            seg_map_path='trainval/msk'
        ),
        pipeline=train_pipeline
    )
)

# 验证数据加载器配置
val_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='test/img', 
            seg_map_path='test/msk'
        ),
        pipeline=test_pipeline
    )
)

# 测试数据加载器配置
test_dataloader = val_dataloader

# 评估器配置
val_evaluator = dict(
    type='IoUMetric', 
    iou_metrics=['mIoU', 'mDice', 'mFscore'],
    nan_to_num=None,
    beta=1,
    collect_device='cpu',
    prefix=None
)
test_evaluator = val_evaluator

# 类别信息
classes = ['background', 'sorghum', 'weed']
palette = [[0, 0, 0], [31, 119, 180], [255, 127, 14]]  # 背景(黑)、高粱(蓝)、杂草(橙)