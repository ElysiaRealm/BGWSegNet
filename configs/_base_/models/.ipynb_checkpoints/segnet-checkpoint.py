# model settings
# _base_ = ['../../_base_/default_runtime.py']

norm_cfg = dict(type='BN', requires_grad=True)
data_preprocessor = dict(
    type='SegDataPreProcessor',
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
    bgr_to_rgb=True,
    pad_val=0,
    seg_pad_val=255,
    size=(512, 1024))
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    pretrained=None,
    backbone=dict(
        type='SegNet',
        in_channels=3,
        base_channels=64,
        num_stages=5,
        enc_num_convs=(2, 2, 3, 3, 3),
        dec_num_convs=(3, 3, 3, 2, 2),
        with_cp=False,
        norm_cfg=norm_cfg,
        act_cfg=dict(type='ReLU'),
        norm_eval=False),
    decode_head=dict(
        type='SegNetHead',
        in_channels=64,
        in_index=-1,
        channels=64,
        num_classes=3,
        kernel_size=3,
        concat_input=True,
        dropout_ratio=0.1,
        norm_cfg=norm_cfg,
        align_corners=False,
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False, loss_weight=1.0)),
    # model training and testing settings
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))