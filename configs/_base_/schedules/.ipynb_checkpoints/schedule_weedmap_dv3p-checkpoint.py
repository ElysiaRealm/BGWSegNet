# 训练100个epoch
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=140, val_interval=2,
                    dynamic_intervals=[  # 动态调整验证间隔
        (80, 4),   # 中期减少验证频率
        (100, 8)    # 后期最低频率
    ])
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# 优化器设置
optim_wrapper = dict(
    # type='OptimWrapper',
    type = 'AmpOptimWrapper',
    optimizer=dict(
        # type='Adam',
        type='AdamW',
        lr=1.25e-4,  # 按像素比例缩小
        betas=(0.9, 0.999),
        weight_decay=0.05
    ),
    paramwise_cfg=dict(
        norm_decay_mult=0.0,  # 归一化层不衰减
        bias_decay_mult=0.0,  # 偏置项不衰减
        custom_keys={  # 对特定层增强正则化
            'decode_head.loss_decode': dict(decay_mult=0.0),
            'backbone.layer4': dict(lr_mult=0.1)  # 深层降权
        }
    ),
    clip_grad=None)  # 添加梯度裁剪 dict(max_norm=0.01, norm_type=2)

# 学习率调度器
param_scheduler = [
    # 阶段1：线性预热（5 epochs）
    dict(
        type='LinearLR',
        start_factor=0.001,
        end_factor=1.0,
        by_epoch=True,
        begin=0,
        end=5
    ),
    # 阶段2：余弦退火（95 epochs）
    dict(
        type='CosineAnnealingLR',
        T_max=135,
        eta_min=1e-6,
        by_epoch=True,
        begin=5,
        end=140
    )
]

# 默认运行时设置
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=5),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=1),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))