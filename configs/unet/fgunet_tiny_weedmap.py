_base_ = [
    '../_base_/default_runtime.py', 
    '../_base_/schedules/schedule_gfnirndvi.py',
    '../_base_/datasets/weedmap_rgb.py'
]

# 导入FG-UNet模型和相关模块
custom_imports = dict(
    imports=[
        'mmseg.models.backbones.fg_unet',
        'mmseg.utils.class_distribution_hook',
        'mmseg.datasets.transforms.set_label_map',
    ],
    allow_failed_imports=False
)

# 可视化配置
visualizer = dict(
    type='SegLocalVisualizer',
    vis_backends=[
        dict(type='TensorboardVisBackend'),
        dict(type='LocalVisBackend'),
    ],
    name='visualizer'
)

# 数据预处理配置
crop_size = (256, 256)
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=crop_size,
    test_cfg=dict(size_divisor=32))

# FG-UNet模型配置
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    pretrained=None,
    backbone=dict(
        type='FGUNet',
        in_channels=3,
        base_channels=64,
        num_ffa_blocks=4,
        # 使用MobileNetV3预训练权重作为初始化（参考PhenoBench配置）
        init_cfg=dict(type='Pretrained', checkpoint='open-mmlab://contrib/mobilenet_v3_large')
    ),
    decode_head=dict(
        type='FCNHead',
        in_channels=512,  # FGUNet输出通道数
        in_index=3,
        channels=256,
        num_convs=2,
        dropout_ratio=0.1,
        num_classes=3,  # WeedMap RGB数据集有3个类别
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss',
            use_sigmoid=False,
            # class_weight=[0.5, 1.0, 1.5],  # 暂时移除class_weight以避免索引越界
            loss_weight=1.0,
            avg_non_ignore=True
        )
    ),
    # 移除辅助头
    auxiliary_head=None,
    # 训练和测试配置
    train_cfg=dict(),
    test_cfg=dict(mode='slide', crop_size=crop_size, stride=(170, 170)))

# 优化器配置 - 使用SGD优化器（适合FG-UNet）
optimizer = dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0001)
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=optimizer,
    clip_grad=None,
    paramwise_cfg=dict(
        custom_keys={
            'pos_block': dict(decay_mult=0.),
            'norm': dict(decay_mult=0.),
            'head': dict(lr_mult=10.)
        }))

# 学习率调度器 (保持WeedMap的200 epoch设置)
param_scheduler = [
    dict(
        type='LinearLR', 
        start_factor=1e-6, 
        end_factor=1.0,
        by_epoch=True,
        begin=0, 
        end=10
    ),
    dict(
        type='PolyLR',
        power=1.0,
        eta_min=0.0,
        by_epoch=True,
        begin=10,
        end=200,
    )
]

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=200, val_interval=1)

train_dataloader = dict(batch_size=4)

default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook', 
        by_epoch=True, 
        interval=10,
        save_best='mIoU',
        rule='greater'
    ),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook')
)
