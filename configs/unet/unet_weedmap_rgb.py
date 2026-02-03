_base_ = [
    '../_base_/models/fcn_unet_s5-d16.py',
    '../_base_/datasets/weedmap_rgb.py',
    '../_base_/default_runtime.py',
    '../_base_/schedules/schedule_gfnirndvi.py'
]

# 修改输入图像大小
crop_size = (464, 352)
data_preprocessor = dict(size=crop_size)

# 修改模型配置
model = dict(
    data_preprocessor=data_preprocessor,
    # weedmap_rgb 数据集有 3 个类别：背景、作物和杂草
    decode_head=dict(num_classes=3),
    # 移除辅助头
    auxiliary_head=None,
    # 模型训练和测试设置
    train_cfg=dict(),
    test_cfg=dict(mode='whole',post_process=None,
        size_adjustment=dict(
            type='ResizeToMatch',
            target_key='gt_sem_seg',
            mode='nearest'
    ))
)

# # 修改优化器配置
# optimizer = dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0005)
# optim_wrapper = dict(type='OptimWrapper', optimizer=optimizer, clip_grad=None)

# # 修改学习率策略
# param_scheduler = [
#     dict(
#         type='PolyLR',
#         eta_min=1e-4,
#         power=0.9,
#         begin=0,
#         end=20000,
#         by_epoch=False)
# ]

# 修改训练配置
# train_dataloader = dict(batch_size=4, num_workers=4)
# val_dataloader = dict(batch_size=1, num_workers=4)
# test_dataloader = val_dataloader

# 修改训练循环配置
# train_cfg = dict(type='IterBasedTrainLoop', max_iters=20000, val_interval=2000)
# 训练设置
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=150, val_interval=1)

# # 修改检查点配置
# default_hooks = dict(
#     timer=dict(type='IterTimerHook'),
#     logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
#     param_scheduler=dict(type='ParamSchedulerHook'),
#     checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=2000),
#     sampler_seed=dict(type='DistSamplerSeedHook'),
#     visualization=dict(type='SegVisualizationHook'))

# # 修改日志配置
# vis_backends = [dict(type='LocalVisBackend')]
# visualizer = dict(
#     type='SegLocalVisualizer', vis_backends=vis_backends, name='visualizer')