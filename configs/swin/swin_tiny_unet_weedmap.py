_base_ = [
    '../_base_/default_runtime.py', 
    '../_base_/schedules/schedule_gfnirndvi.py',
    '../_base_/datasets/weedmap_rgb.py'
]

# 导入创新损失函数模块和SwinUNetHead
custom_imports = dict(
    imports=[
        'mmseg.models.losses.innovative_losses',
        'mmseg.utils.class_distribution_hook',
        'mmseg.models.decode_heads.swin_unet_head'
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

# 模型设置
checkpoint_file = 'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/swin/swin_tiny_patch4_window7_224_20220317-1cdeb081.pth'

crop_size = (256, 256)
BOUNDARY_LOSS_WEIGHT = 0.2

data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=crop_size,
    test_cfg=dict(size_divisor=32))

model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    pretrained=None,
    backbone=dict(
        type='SwinTransformer',
        pretrain_img_size=224,
        embed_dims=96,
        patch_size=4,
        window_size=7,
        mlp_ratio=4,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        strides=(4, 2, 2, 2),
        out_indices=(0, 1, 2, 3),
        qkv_bias=True,
        qk_scale=None,
        patch_norm=True,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.2,  # 保持与SegNeXt一致的正则化
        use_abs_pos_embed=False,
        act_cfg=dict(type='GELU'),
        norm_cfg=dict(type='LN', requires_grad=True),
        init_cfg=dict(type='Pretrained', checkpoint=checkpoint_file)),
    decode_head=dict(
        type='SwinUNetHead',
        in_channels=[96, 192, 384, 768],
        in_index=[0, 1, 2, 3],
        channels=256,
        dropout_ratio=0.1,
        num_classes=3,
        norm_cfg=dict(type='BN', requires_grad=True),
        align_corners=False,
        ignore_index=255,
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    # 辅助头配置 (适配Swin的通道数)
    auxiliary_head=[
        # Stage 1: Swin输出通道为96
        dict(
            type='FCNHead',
            in_channels=96,
            in_index=0,
            channels=96,
            num_convs=2,
            dropout_ratio=0.1,
            num_classes=1,
            align_corners=False,
            loss_decode=[
                dict(
                    type='LabelMapLossWrapper',
                    base_loss=dict(type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.25, loss_weight=BOUNDARY_LOSS_WEIGHT),
                    mapping={2: 1},
                    keep_others=True,
                    ignore_index=255
                ),
                dict(
                    type='LabelMapLossWrapper',
                    base_loss=dict(type='TVLoss', loss_weight=BOUNDARY_LOSS_WEIGHT, reduction='mean'),
                    mapping={2: 1},
                    keep_others=True,
                    ignore_index=255
                )
            ]
        ),
        # Stage 2: Swin输出通道为192
        dict(
            type='FCNHead',
            in_channels=192,
            in_index=1,
            channels=128,
            num_convs=2,
            dropout_ratio=0.1,
            num_classes=1,
            align_corners=False,
            loss_decode=[
                dict(
                    type='LabelMapLossWrapper',
                    base_loss=dict(type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.25, loss_weight=BOUNDARY_LOSS_WEIGHT),
                    mapping={2: 1},
                    keep_others=True,
                    ignore_index=255
                ),
                dict(
                    type='LabelMapLossWrapper',
                    base_loss=dict(type='TVLoss', loss_weight=BOUNDARY_LOSS_WEIGHT, reduction='mean'),
                    mapping={2: 1},
                    keep_others=True,
                    ignore_index=255
                )
            ]
        ),
    ],
    # model training and testing settings
    train_cfg=dict(),
    test_cfg=dict(mode='slide', crop_size=crop_size, stride=(170, 170)))

# 优化器配置
optimizer = dict(type='AdamW', lr=0.00006, betas=(0.9, 0.999), weight_decay=0.01)
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=optimizer,
    clip_grad=dict(max_norm=20.0))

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
