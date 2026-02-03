_base_ = [
    '../_base_/default_runtime.py', 
    '../_base_/schedules/schedule_gfnirndvi.py',
    '../_base_/datasets/weedmap_rgb.py'
]

# 导入创新损失函数模块
custom_imports = dict(
    imports=[
        'mmseg.models.losses.innovative_losses',
        'mmseg.utils.class_distribution_hook'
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

# model settings
norm_cfg = dict(type='BN', requires_grad=True)
crop_size = (256, 256)
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=crop_size)

model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    pretrained=None,
    backbone=dict(
        type='SegNet',
        in_channels=3,
        base_channels=64,
        num_stages=5,
        enc_num_convs=(2, 2, 3, 3, 3),
        dec_num_convs=(3, 3, 3, 2, 2),
        with_cp=False,
        norm_cfg=norm_cfg,
        act_cfg=dict(type='ReLU'),
        norm_eval=False),
    decode_head=dict(
        type='SegNetHead',
        in_channels=64,
        in_index=-1,
        channels=64,
        num_classes=3,
        kernel_size=3,
        concat_input=True,
        dropout_ratio=0.1,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    # SegNet通常不使用辅助头，且其结构不产生适合辅助监督的多尺度特征金字塔
    # model training and testing settings
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

# 优化器配置 (沿用 SegNeXt 的 AdamW 配置)
optimizer = dict(type='AdamW', lr=0.00006, betas=(0.9, 0.999), weight_decay=0.01)
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=optimizer,
    clip_grad=None)

# 学习率调度器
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
