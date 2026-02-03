# 训练100个epoch
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=150, val_interval=1,
    #                 dynamic_intervals=[  # 动态调整验证间隔
    #     (180, 3)  # 最后20 epoch每3 epoch验证一次
    # ]
     )
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# 优化器和学习率配置
optim_wrapper = dict(
    type='AmpOptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=1e-4,  # 降低学习率
        betas=(0.9, 0.999),
        weight_decay=0.01),
    clip_grad=dict(max_norm=0.5, norm_type=2)  # 添加梯度裁剪
)

# 学习率调度器
param_scheduler = [
    # 延长预热阶段
    dict(
        type='LinearLR',
        start_factor=0.001,
        end_factor=1.0,
        by_epoch=True,
        begin=0,
        end=10  # 延长到10个epoch
    ),
    # 更平缓的余弦退火
    dict(
        type='CosineAnnealingLR',
        T_max=140,
        eta_min=1e-6,  # 提高最小学习率
        by_epoch=True,
        begin=10,
        end=150
    ),
    # 添加稳定阶段
    dict(
        type='ConstantLR',
        factor=1.0,
        by_epoch=True,
        begin=140,
        end=150
    )
]


# 默认运行时设置
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', interval=50),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))