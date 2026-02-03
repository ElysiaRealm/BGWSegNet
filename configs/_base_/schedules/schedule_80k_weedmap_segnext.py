# optimizer
# optimizer = dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0005)
# 使用AdamW优化器
optimizer = dict(
    type='AdamW', 
    lr=6e-5,  # 小分辨率需要更小的学习率
    betas=(0.9, 0.999),
    weight_decay=0.01,  # 增加正则化
)
optim_wrapper = dict(type='OptimWrapper', optimizer=optimizer, clip_grad=None, 
    paramwise_cfg=dict(
        norm_decay_mult=0.0,
        bias_decay_mult=0.0
    )                    
)

# optim_wrapper = dict(
#     _delete_=True,
#     type='OptimWrapper',
#     optimizer=dict(
#         type='AdamW', lr=0.00006, betas=(0.9, 0.999), weight_decay=0.01),
#     paramwise_cfg=dict(
#         custom_keys={
#             'pos_block': dict(decay_mult=0.),
#             'norm': dict(decay_mult=0.),
#             'head': dict(lr_mult=10.)
#         }))


# learning policy
# param_scheduler = [
#     dict(
#         type='PolyLR',
#         eta_min=1e-4,
#         power=0.9,
#         begin=0,
#         end=80000,
#         by_epoch=False)
# ]

# 渐进式学习率策略
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, begin=0, end=1000),
    dict(
        type='CosineAnnealingLR',
        T_max=39000,
        eta_min=1e-6,
        begin=1000,
        end=40000
    )
]


# training schedule for 40k
train_cfg = dict(type='IterBasedTrainLoop', max_iters=40000, val_interval=4000)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=8000),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook'))
