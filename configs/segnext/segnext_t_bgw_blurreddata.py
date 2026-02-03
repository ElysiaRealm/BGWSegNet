_base_ = [
    '../_base_/default_runtime.py', 
    '../_base_/schedules/schedule_gfnirndvi.py',
    '../_base_/datasets/blurred_data_sliding_256x256.py'
]

# Visualizer configuration
visualizer = dict(
    type='SegLocalVisualizer',
    vis_backends=[
        dict(type='TensorboardVisBackend'),
        dict(type='LocalVisBackend'),
    ],
    name='visualizer'
)

# model settings
checkpoint_file = 'https://download.openmmlab.com/mmsegmentation/v0.5/pretrain/segnext/mscan_t_20230227-119e8c9f.pth'  # noqa
ham_norm_cfg = dict(type='GN', num_groups=32, requires_grad=True)
crop_size = (256, 256)  # Image size for the BlurredData dataset

data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=crop_size,
    test_cfg=dict(size_divisor=32)
)

model = dict(
    type='SegNeXt_EGA_Connect_Base_Pro_Ablation_MDGA',  # Use SegNeXt_EGAConnect as the segmentor
    data_preprocessor=data_preprocessor,
    pretrained=None,
    backbone=dict(
        type='MSCAN',
        init_cfg=dict(type='Pretrained', checkpoint=checkpoint_file),
        embed_dims=[32, 64, 160, 256],
        mlp_ratios=[8, 8, 4, 4],
        drop_rate=0.0,
        drop_path_rate=0.1,  # Moderate regularization
        depths=[3, 3, 5, 2],
        attention_kernel_sizes=[5, [1, 7], [1, 11], [1, 21]],
        attention_kernel_paddings=[2, [0, 3], [0, 5], [0, 10]],
        act_cfg=dict(type='GELU'),
        norm_cfg=dict(type='BN', requires_grad=True)
    ),
    decode_head=dict(
        type='LightHamHead',
        in_channels=[32, 64, 160, 256],
        in_index=[0, 1, 2, 3],
        channels=256,
        ham_channels=256,
        dropout_ratio=0.1,
        num_classes=3,  # BlurredData dataset has 3 classes: background, sorghum, weed
        norm_cfg=ham_norm_cfg,
        align_corners=False,
        ignore_index=255,
        loss_decode=[
        # Main loss: boundary-aware loss - improve boundary segmentation accuracy
            dict(
                type='BoundaryAwareLoss',
                semantic_loss_weight=1.0,
                boundary_loss_weight=0.4,  # 适当降低边界权重
                boundary_kernel_size=3,
                reduction='mean',
                loss_weight=1.0
            ),
        ],
        ham_kwargs=dict(
            MD_S=1,
            MD_R=16,
            train_steps=6,
            eval_steps=7,
            inv_t=100,
            rand_init=True
        )
    ),
    # Only add FocalLoss + TVLoss (binary supervision) in decoder stages 1 and 2
    auxiliary_head=[
        dict(
            type='FCNHead',
            in_channels=32,
            in_index=0,
            channels=128,
            num_convs=2,
            dropout_ratio=0.1,
            num_classes=1,
            align_corners=False,
            loss_decode=[
                dict(
                    type='LabelMapLossWrapper',
                    base_loss=dict(type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.25, loss_weight=0.5),
                    mapping={2: 1},
                    keep_others=True,
                    ignore_index=255
                ),
                dict(
                    type='LabelMapLossWrapper',
                    base_loss=dict(type='TVLoss', loss_weight=0.2, reduction='mean'),
                    mapping={2: 1},
                    keep_others=True,
                    ignore_index=255
                )
            ]
        ),
        dict(
            type='FCNHead',
            in_channels=64,
            in_index=1,
            channels=128,
            num_convs=2,
            dropout_ratio=0.1,
            num_classes=1,
            align_corners=False,
            loss_decode=[
                dict(
                    type='LabelMapLossWrapper',
                    base_loss=dict(type='FocalLoss', use_sigmoid=True, gamma=2.0, alpha=0.25, loss_weight=0.5),
                    mapping={2: 1},
                    keep_others=True,
                    ignore_index=255
                ),
                dict(
                    type='LabelMapLossWrapper',
                    base_loss=dict(type='TVLoss', loss_weight=0.2, reduction='mean'),
                    mapping={2: 1},
                    keep_others=True,
                    ignore_index=255
                )
            ]
        )
    ],
    # Training and testing settings
    train_cfg=dict(),
    test_cfg=dict(mode='whole')
)

# Data loader settings
train_dataloader = dict(batch_size=16)

# Optimizer settings
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=dict(
        type='AdamW', 
        lr=0.00006, 
        betas=(0.9, 0.999), 
        weight_decay=0.01
    ),
    paramwise_cfg=dict(
        custom_keys={
            'pos_block': dict(decay_mult=0.),
            'norm': dict(decay_mult=0.),
            'head': dict(lr_mult=10.)
        }
    )
)

# Learning rate scheduler
param_scheduler = [
    dict(
        type='LinearLR', 
        start_factor=1e-6, 
        end_factor=1.0,
        by_epoch=True,
        begin=0, 
        end=5  # Linear warmup for first 5 epochs
    ),
    dict(
        type='PolyLR',
        power=1.0,
        eta_min=0.0,
        by_epoch=True,
        begin=5,
        end=200  # Total training epochs: 200
    )
]

# Training loop settings
train_cfg = dict(
    type='EpochBasedTrainLoop', 
    max_epochs=200, 
    val_interval=1  # Validate every epoch
)

# Validation config
val_cfg = dict(type='ValLoop')

# Test config
test_cfg = dict(type='TestLoop')

# Default hooks config
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook', 
        by_epoch=True, 
        interval=50,  # Save every 50 epochs
        save_best='mIoU',
        rule='greater'
    ),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook')
)

# Random seed
randomness = dict(seed=42)

# Work directory
work_dir = './work_dirs/segnext_tiny_blurreddata'

# Log processor config
log_processor = dict(by_epoch=True)

# Environment config
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl')
)

# Checkpoint loading
load_from = None
resume = False
