# 训练配置
train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=200,
    val_interval=1,  # 初始验证频率增加
    dynamic_intervals=[
        (50, 2),    # 50 epoch后降频
        (100, 4)   # 100 epoch后更低频率
    ])
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# 优化器
optim_wrapper = dict(
    type='AmpOptimWrapper',
    optimizer=dict(
        type='AdamW',
        lr=1.25e-4,
        betas=(0.9, 0.999),
        weight_decay=0.05
    ),
    paramwise_cfg=dict(
        norm_decay_mult=0.0,
        bias_decay_mult=0.0,
        custom_keys={
            'decode_head.loss_decode': dict(decay_mult=0.0),
            'backbone.layer4': dict(lr_mult=0.1)
        }
    ),
    clip_grad=dict(max_norm=35, norm_type=2)  # 启用梯度裁剪
)

# 学习率调度
param_scheduler = [
    dict(  # 10 epoch预热
        type='LinearLR',
        start_factor=0.001,
        end_factor=1.0,
        by_epoch=True,
        begin=0,
        end=10
    ),
    dict(  # 190 epoch余弦退火
        type='CosineAnnealingLR',
        T_max=190,
        eta_min=1e-6,
        by_epoch=True,
        begin=10,
        end=200
    )
]

# 运行时钩子
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=5, log_metric_by_epoch=True),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        save_best='mIoU',
        rule='greater',
        max_keep_ckpts=3),  # 只保留3个最佳模型
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook')
)
