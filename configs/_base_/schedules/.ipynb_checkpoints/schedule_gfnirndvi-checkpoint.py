# 训练100个epoch
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=150, val_interval=1,
                    dynamic_intervals=[  # 动态调整验证间隔
        (180, 3)  # 最后20 epoch每3 epoch验证一次
    ])
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# # 优化器设置
# optim_wrapper = dict(
#     # type='OptimWrapper',
#     optimizer=dict(
#         # type='Adam',
#         type='AdamW',
#         lr=5e-4,
#         betas=(0.9, 0.999),
#         weight_decay=0.05),  # 增加weight_decay
#     paramwise_cfg=dict(
#         norm_decay_mult=0.0,  # 归一化层不衰减
#         bias_decay_mult=0.0,  # 偏置项不衰减
#         custom_keys={  # 对特定层增强正则化
#             'decode_head.loss_decode': dict(decay_mult=0.0),
#             'backbone.layer4': dict(lr_mult=0.1)  # 深层降权
#         }
#     ),
#     clip_grad=None)  # 添加梯度裁剪 dict(max_norm=0.01, norm_type=2)

# optim_wrapper = dict(
#     # type='OptimWrapper',
#     type = 'AmpOptimWrapper',
#     optimizer=dict(
#         # type='Adam',
#         type='AdamW',
#         lr=5e-4,
#         betas=(0.9, 0.999),
#         weight_decay=0.05),  # 增加weight_decay
#     paramwise_cfg=dict(
#         norm_decay_mult=0.0,  # 归一化层不衰减
#         bias_decay_mult=0.0,  # 偏置项不衰减
#         custom_keys={  # 对特定层增强正则化
#             'decode_head.loss_decode': dict(decay_mult=0.0),
#             'backbone.layer4': dict(lr_mult=0.1)  # 深层降权
#         }
#     ),
#     clip_grad=None)  # 添加梯度裁剪 dict(max_norm=0.01, norm_type=2)



# # 学习率调度器
# param_scheduler = [
#     # 阶段1：线性预热（5 epochs）
#     dict(
#         type='LinearLR',
#         start_factor=0.001,
#         end_factor=1.0,
#         by_epoch=True,
#         begin=0,
#         end=5
#     ),
#     # 阶段2：余弦退火（95 epochs）
#     dict(
#         type='CosineAnnealingLR',
#         T_max=145,
#         eta_min=1e-7,
#         by_epoch=True,
#         begin=5,
#         end=150
#     )
# ]

# # 优化器配置
# optim_wrapper = dict(
#     type='AmpOptimWrapper',  # 混合精度训练
#     optimizer=dict(
#         type='AdamW',
#         lr=5e-4,  # 初始学习率
#         betas=(0.9, 0.999),
#         weight_decay=0.05),  # 权重衰减系数
#     paramwise_cfg=dict(
#         norm_decay_mult=0.0,  # 归一化层不衰减
#         bias_decay_mult=0.0,  # 偏置项不衰减
#         custom_keys={
#             'decode_head.loss_decode': dict(decay_mult=0.0),  # 损失层不衰减
#             'backbone.layer4': dict(lr_mult=0.1)  # 深层降权
#         }
#     ),
#     # 添加梯度裁剪防止梯度爆炸
#     clip_grad=dict(max_norm=0.5, norm_type=2)  # 新增梯度裁剪
# )

# # 学习率调度器
# param_scheduler = [
#     # 阶段1：线性预热（5 epochs）
#     dict(
#         type='LinearLR',
#         start_factor=0.001,  # 初始学习率比例
#         end_factor=1.0,      # 结束学习率比例
#         by_epoch=True,
#         begin=0,
#         end=5
#     ),
#     # 阶段2：余弦退火（145 epochs）
#     dict(
#         type='CosineAnnealingLR',
#         T_max=145,          # 半周期长度
#         eta_min=1e-7,       # 最小学习率（从1e-7调整为1e-6）
#         by_epoch=True,
#         begin=5,
#         end=150
#     ),
#     # 新增阶段3：最终稳定阶段
#     dict(
#         type='ConstantLR',
#         factor=1.0,
#         by_epoch=True,
#         begin=145,
#         end=150
#     )
# ]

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