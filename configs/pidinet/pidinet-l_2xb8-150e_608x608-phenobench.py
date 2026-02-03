_base_ = [
    '../_base_/default_runtime.py', 
    '../_base_/schedules/schedule_gfnirndvi.py',
    '../_base_/datasets/phenobench.py'
]

# 可视化配置
visualizer = dict(
    type='SegLocalVisualizer',
    vis_backends=[
        dict(type='TensorboardVisBackend'),
        dict(type='LocalVisBackend'),
    ],
    name='visualizer'
)

# 模型设置
crop_size = (608, 608)  # 与PhenoBench数据集配置一致
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=crop_size,
    test_cfg=dict(size_divisor=32))

norm_cfg = dict(type='SyncBN', requires_grad=True)
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    pretrained=None,
    backbone=dict(
        type='PiDiNet',
        in_channels=3,
        model_type='l',  # 使用大型模型
        dil=True,  # 使用膨胀卷积增大感受野
        sa=True,   # 使用空间注意力机制
        convert=True,  # 将PDC转换为普通卷积，避免通道数不匹配问题
        init_cfg=dict(type='Pretrained', checkpoint=None)),
    decode_head=dict(
        type='PiDiNetHead',
        in_channels=[24, 48, 96, 96],  # 大型模型的通道数，修正为与骨干网络输出匹配
        channels=256,
        num_classes=3,  # PhenoBench有3个类别（背景、作物、杂草）
        norm_cfg=norm_cfg,
        act_cfg=dict(type='ReLU', inplace=True),
        align_corners=True,
        loss_decode=dict(
            type='CrossEntropyLossFix',
            use_sigmoid=False,
            loss_weight=1.0,
            class_weight=[1, 2.0, 1.5],  # 降低背景权重，提高作物和杂草权重
            avg_non_ignore=True  # 只在非忽略区域平均
        )),
    # 添加辅助头以提高性能
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=96,  # 使用中间层特征，修正为与骨干网络第三层输出匹配
        channels=128,
        num_classes=3,
        norm_cfg=norm_cfg,
        act_cfg=dict(type='ReLU', inplace=True),
        align_corners=True,
        loss_decode=dict(
            type='CrossEntropyLossFix', 
            use_sigmoid=False, 
            loss_weight=0.4,
            class_weight=[1, 2.0, 1.5],  # 与主头保持一致
            avg_non_ignore=True  # 只在非忽略区域平均
        )),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

# 数据加载器设置
train_dataloader = dict(batch_size=4)  # 由于模型更大，减小batch size

# 优化器设置 - 使用AdamW优化器
optim_wrapper = dict(
    _delete_=True,  # 删除基础配置中的优化器设置
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW', 
        lr=0.00006, 
        betas=(0.9, 0.999), 
        weight_decay=0.01),
    paramwise_cfg=dict(
        custom_keys={
            'norm': dict(decay_mult=0.),
            'head': dict(lr_mult=10.)
        }))

# 自定义钩子
custom_hooks = [
    dict(
        type='ClassDistributionHook',
        num_classes=3,  # 根据实际类别数设置
        interval=1      # 每个batch都统计
    )
]

# 随机种子设置
randomness = dict(seed=304)