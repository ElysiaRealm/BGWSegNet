# model settings
norm_cfg = dict(type='SyncBN', requires_grad=True)
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    # seg_pad_val=255)
    seg_pad_val=0)  # 将255改为0（背景值）
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    
    pretrained='open-mmlab://resnet50_v1c',
    # pretrained='open-mmlab://resnet18_v1c',
    
    backbone=dict(
        type='ResNetV1c',
        
        depth=50,
        # depth=18,
        
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        
        dilations=(1, 1, 2, 4),
        strides=(1, 2, 1, 1),
        # dilations=(1, 1, 1, 1),  # 减少空洞率
        # strides=(1, 2, 2, 1),  # 减少下采样步长
        
        norm_cfg=norm_cfg,
        norm_eval=False,
        style='pytorch',
        contract_dilation=True),
    decode_head=dict(
        type='PSPHead',
        
        in_channels=2048,
        # in_channels=512,  # 关键修改：与ResNet18输出匹配
        
        in_index=3,
        
        channels=512,
        pool_scales=(1, 2, 3, 6),
        dropout_ratio=0.1,
        # channels=256,  # 减小通道数节省内存
        # pool_scales=(1, 2, 3),  # 减少最大池化比例 (原为(1,2,3,6))
        # dropout_ratio=0.3,  # 增加dropout防止小数据过拟合
        
        num_classes=3,  # 分割前景的种类数目。 通常情况下，cityscapes 为19，VOC为21，ADE20k 为150
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    auxiliary_head=dict(
        type='FCNHead',
        
        in_channels=1024,
        # in_channels=256,  # 关键修改：与ResNet18输出匹配
        
        in_index=2,
        
        channels=256,
        num_convs=1,
        concat_input=False,
        dropout_ratio=0.1,
        # channels=128,  # 减小通道数
        # num_convs=1,  # 保持原样
        # concat_input=False,
        # dropout_ratio=0.3,  # 增加dropout
        
        num_classes=3,  # 分割前景的种类数目。 通常情况下，cityscapes 为19，VOC为21，ADE20k 为150
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=0.4)),
    # model training and testing settings
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))
