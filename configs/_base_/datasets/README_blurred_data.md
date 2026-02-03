# BlurredData_sliding_256x256 数据集配置说明

## 概述

本配置文件为 `BlurredData_sliding_256x256` 数据集提供了完整的 MMSegmentation 配置，支持语义分割任务的训练和测试。

## 数据集信息

- **数据集名称**: BlurredData_sliding_256x256
- **图像尺寸**: 256×256 像素
- **类别数量**: 3 个类别
  - 0: background (背景)
  - 1: sorghum (高粱植物)
  - 2: weed (杂草植物)
- **数据格式**: PNG 图像

## 目录结构

```
data/BlurredData_sliding_256x256/
├── trainval/
│   ├── img/          # 训练图像 (2355 张)
│   └── msk/          # 训练标签 (2355 张)
└── test/
    ├── img/          # 测试图像 (890 张)
    └── msk/          # 测试标签 (890 张)
```

## 使用方法

### 1. 在训练配置中引用

```python
# 在你的训练配置文件中
_base_ = [
    '../_base_/datasets/blurred_data_sliding_256x256.py',
    # 其他基础配置...
]
```

### 2. 自定义配置

如果需要修改数据增强或其他参数，可以在主配置文件中覆盖：

```python
# 修改批次大小
train_dataloader = dict(
    batch_size=16,  # 覆盖默认的 batch_size=8
)

# 修改数据增强
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', imdecode_backend='pillow'),
    # 添加更多数据增强...
    dict(type='PackSegInputs')
]
```

## 配置特点

### 数据增强
- RandomResize: 随机缩放 (0.8-1.2倍)
- RandomCrop: 随机裁剪到 256×256
- RandomFlip: 随机翻转 (50% 概率)
- PhotoMetricDistortion: 光度变换

### 数据加载
- 训练批次大小: 8
- 验证批次大小: 1
- 工作进程数: 训练2个，验证4个
- 支持持久化工作进程

### 评估指标
- IoU (Intersection over Union)
- mIoU (mean Intersection over Union)

## 注意事项

1. **数据路径**: 确保数据集位于 `data/BlurredData_sliding_256x256/` 目录下
2. **类别映射**: 标签图像应为单通道灰度图，像素值对应类别ID (0, 1, 2)
3. **文件格式**: 图像和标签文件均为 PNG 格式
4. **数据质量**: 已过滤掉只包含背景的图像，保留有效样本

## 数据统计

### 训练集 (trainval)
- 总数: 2355 张图像
- 包含所有类别: 1131 张 (48.0%)
- 包含背景+高粱: 869 张 (36.9%)
- 包含背景+杂草: 355 张 (15.1%)

### 测试集 (test)
- 总数: 890 张图像
- 包含背景+杂草: 413 张 (46.4%)
- 包含所有类别: 256 张 (28.8%)
- 包含背景+高粱: 221 张 (24.8%)

## 相关文件

- 配置文件: `configs/_base_/datasets/blurred_data_sliding_256x256.py`
- 数据集类: `mmseg/datasets/blurred_data_dataset.py`
- 测试脚本: `test_blurred_data_config.py`