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
crop_size = (608, 608)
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
        model_type='s',
        dil=True,
        sa=True,
        convert=True,
        init_cfg=dict(type='Pretrained', checkpoint=None)),
    decode_head=dict(
        type='PiDiNetHead',
        in_channels=[12, 12, 12, 12],  # 所有特征图都是12通道
        channels=128,
        num_classes=3,
        norm_cfg=norm_cfg,
        act_cfg=dict(type='ReLU', inplace=True),
        align_corners=True,
        loss_decode=dict(
            type='CrossEntropyLossFix',
            use_sigmoid=False,
            loss_weight=1.0
        )),
    auxiliary_head=dict(
        type='FCNHead',
        in_channels=12,  # 改为12通道
        channels=64,
        num_classes=3,
        norm_cfg=norm_cfg,
        act_cfg=dict(type='ReLU', inplace=True),
        align_corners=True,
        loss_decode=dict(
            type='CrossEntropyLossFix', 
            use_sigmoid=False, 
            loss_weight=0.4
        )),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

# 数据加载器设置
train_dataloader = dict(batch_size=8)

# 优化器设置
optim_wrapper = dict(
    _delete_=True,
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
        num_classes=3,
        interval=1
    )
]

# 随机种子设置
randomness = dict(seed=304)