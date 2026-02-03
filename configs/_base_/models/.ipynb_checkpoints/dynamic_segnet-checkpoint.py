# model settings
norm_cfg = dict(type='BN', requires_grad=True)
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=(512, 512))
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    pretrained=None,
    backbone=dict(
        type='DynamicSegNet',
        in_channels=3,
        base_channels=64,
        num_stages=5,
        enc_num_convs=(2, 2, 3, 3, 3),
        dec_num_convs=(3, 3, 3, 2, 2),
        with_cp=False,
        norm_cfg=norm_cfg,
        act_cfg=dict(type='ReLU'),
        num_kernels=4,  # 动态卷积核数量
        temperature=31,  # 动态卷积温度系数
    ),
    decode_head=dict(
        type='DynamicSegNetHead',
        in_channels=64,
        in_index=-1,
        channels=64,
        dropout_ratio=0.1,
        num_classes=3,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0),
        num_kernels=4,  # 动态卷积核数量
        temperature=31,  # 动态卷积温度系数
    ),
    # model training and testing settings
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))