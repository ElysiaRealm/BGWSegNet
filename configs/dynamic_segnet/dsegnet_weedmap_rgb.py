_base_ = [
    '../_base_/models/dynamic_segnet.py',
    '../_base_/datasets/weedmap_rgb.py',
    '../_base_/default_runtime.py',
    '../_base_/schedules/schedule_80k.py'
]

crop_size = (480, 360)
data_preprocessor = dict(size=crop_size)

model = dict(
    data_preprocessor=data_preprocessor,
    decode_head=dict(
        num_classes=3,  # 假设WeedNet数据集有2个类别：背景和杂草
    ),
    test_cfg=dict(mode='whole')
)

# train_pipeline = [
#     dict(type='LoadImageFromFile'),
#     dict(type='LoadAnnotations'),
#     dict(type='RandomResize', scale=(2048, 1024), ratio_range=(0.5, 2.0), keep_ratio=True),
#     dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
#     dict(type='RandomFlip', prob=0.5),
#     dict(type='PhotoMetricDistortion'),
#     dict(type='PackSegInputs')
# ]

# test_pipeline = [
#     dict(type='LoadImageFromFile'),
#     dict(type='Resize', scale=(2048, 1024), keep_ratio=True),
#     dict(type='LoadAnnotations'),
#     dict(type='PackSegInputs')
# ]

# train_dataloader = dict(batch_size=4, dataset=dict(pipeline=train_pipeline))
# val_dataloader = dict(batch_size=1, dataset=dict(pipeline=test_pipeline))
# test_dataloader = val_dataloader

# optimizer = dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0005)
# optim_wrapper = dict(type='OptimWrapper', optimizer=optimizer, clip_grad=None)

# param_scheduler = [
#     dict(
#         type='PolyLR',
#         eta_min=1e-4,
#         power=0.9,
#         begin=0,
#         end=40000,
#         by_epoch=False)
# ]

# train_cfg = dict(
#     type='IterBasedTrainLoop',
#     max_iters=40000,
#     val_interval=4000)

# default_hooks = dict(
#     timer=dict(type='IterTimerHook'),
#     logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
#     param_scheduler=dict(type='ParamSchedulerHook'),
#     checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=4000),
#     sampler_seed=dict(type='DistSamplerSeedHook'),
#     visualization=dict(type='SegVisualizationHook'))

# vis_backends = [
#     dict(type='LocalVisBackend'),
#     dict(type='TensorboardVisBackend')
# ]
# visualizer = dict(
#     type='SegLocalVisualizer',
#     vis_backends=vis_backends,
#     name='visualizer')