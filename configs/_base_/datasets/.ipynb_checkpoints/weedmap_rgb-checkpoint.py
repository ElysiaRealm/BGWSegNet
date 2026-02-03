# # dataset settings
dataset_type = 'WeedNet_RGB_Dataset'
data_root = 'data/weedmap_rgb_a/'


base_scale = (360, 480)  # 原始图像尺寸 (宽度, 高度)
crop_size = (360, 480)

custom_imports = dict(
    imports=[
        'mmseg.datasets.transforms', 
        'mmseg.datasets.weednet_rgb',
        'mmseg.models.utils.size_adjust',
        'mmseg.datasets.transforms.copy_paste',
        'mmseg.datasets.transforms.transforms'  # 确保包含此导入
    ],  # 显式导入所有 Transforms
    allow_failed_imports=False)

custom_imports = dict(
    imports=['mmseg.utils.class_distribution_hook'],  # 导入自定义钩子
    allow_failed_imports=False
)

# 在配置文件中添加钩子配置
custom_hooks = [
    dict(
        type='ClassDistributionHook',
        num_classes=3,  # 根据实际类别数设置
        interval=1      # 每个batch都统计
    )
]

train_pipeline = [  # 训练流程
    dict(type='LoadImageFromFile'),  # 第1个流程，从文件路径里加载图像
    # 第2个流程，对于当前图像，加载它的标注图像
    dict(type='LoadAnnotations', imdecode_backend='pillow'),

    # dict(
    #     type='CopyPaste',
    #     max_num_pasted=5,  # 减少粘贴数量
    #     apply_prob=0.7,  # 70%概率应用
    #     selected_classes=[1, 2]  # 只复制粘贴杂草(1)和作物(2)
    # ),
    dict(
        type='CopyPaste',
        max_num_pasted=5,
        prob=0.9,
        selected_classes=[1, 2],  # 只复制杂草和作物
        min_object_size=100,       # 最小对象尺寸
        paste_scale_range=(0.7, 1.3),
        paste_rotation_range=(-45, 45)
    ),
    
    # dict(type='Resize', scale=base_scale, keep_ratio=False),
    # dict(type='Resize', scale=None, keep_ratio=False),
    dict(type='RandomFlip',  # 翻转图像和其标注图像的数据增广流程
        prob=0.5),  # 翻转图像的概率
    dict(type='PhotoMetricDistortion'),  # 光学上使用一些方法扭曲当前图像和其标注图像的数据增广流程
        
    # 颜色增强
    # dict(type='RGB2Gray', prob=0.2),
# 替换原来的 RGB2Gray 调用
    # dict(
    #     type='RandomApply',
    #     transforms=[dict(type='RGB2Gray')],
    #     prob=0.2
    # ),
    # dict(type='RandomBrightnessContrast', brightness_limit=0.3, contrast_limit=0.3),
    
    dict(type='PackSegInputs')  # 打包用于语义分割的输入数据
]
test_pipeline = [
    dict(type='LoadImageFromFile'),  # 第1个流程，从文件路径里加载图像
    dict(type='LoadAnnotations', imdecode_backend='pillow', reduce_zero_label=False),
    # dict(type='Resize',  # 使用调整图像大小(resize)增强
    #     # scale=base_scale,  # 图像缩放的大小
    #     scale=None,
    #     keep_ratio=False,
    #     ),  # 在调整图像大小时是否保留长宽比
    dict(type='PackSegInputs')  # 打包用于语义分割的输入数据
]
train_dataloader = dict(  # 训练数据加载器(dataloader)的配置
    batch_size=8,  # 每一个GPU的batch size大小
    num_workers=2,  # 为每一个GPU预读取数据的进程个数
    persistent_workers=True,  # 在一个epoch结束后关闭worker进程，可以加快训练速度
    # sampler=dict(type='InfiniteSampler', shuffle=True),  # 训练时进行随机洗牌(shuffle)
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(  # 训练数据集配置
        type=dataset_type,  # 数据集类型，详见mmseg/datassets/
        data_root=data_root,  # 数据集的根目录
        data_prefix=dict(
            img_path='train/images', seg_map_path='train/labels'),  # 训练数据的前缀
        pipeline=train_pipeline)) # 数据处理流程，它通过之前创建的train_pipeline传递。
val_dataloader = dict(
    batch_size=1,  # 每一个GPU的batch size大小
    num_workers=4,  # 为每一个GPU预读取数据的进程个数
    persistent_workers=True,  # 在一个epoch结束后关闭worker进程，可以加快训练速度
    sampler=dict(type='DefaultSampler', shuffle=False),  # 训练时不进行随机洗牌(shuffle)
    dataset=dict(  # 测试数据集配置
        type=dataset_type,  # 数据集类型，详见mmseg/datassets/
        data_root=data_root,  # 数据集的根目录
        data_prefix=dict(
            img_path='test/images', seg_map_path='test/labels'),  # 测试数据的前缀
        pipeline=test_pipeline))  # 数据处理流程，它通过之前创建的test_pipeline传递。
test_dataloader = val_dataloader
# 精度评估方法，我们在这里使用 IoUMetric 进行评估
val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
test_evaluator = val_evaluator
