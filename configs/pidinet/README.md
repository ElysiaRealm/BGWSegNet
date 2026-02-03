# PiDiNet

## 简介

PiDiNet (Pixel Difference Networks) 是一种高效的边缘检测网络，通过计算像素差异来提取边缘特征。在本实现中，我们将PiDiNet改造为语义分割模型，利用其强大的边缘检测能力来提高分割边界的精确度。

## 模型结构

PiDiNet主要由以下组件构成：

1. **CSAM (Channel-Spatial Attention Module)**: 通道和空间注意力模块，增强重要特征。
2. **CDCM (Compact Dilation Convolution Module)**: 紧凑的膨胀卷积模块，扩大感受野。
3. **PDC (Pixel Difference Convolution)**: 像素差异卷积，计算相邻像素之间的差异以检测边缘。

我们提供了两种大小的PiDiNet模型：
- **PiDiNet-S**: 小型模型，参数量较少，适合资源受限场景。
- **PiDiNet-L**: 大型模型，性能更好，适合追求高精度的场景。

## 语义分割适配

为了将PiDiNet从边缘检测模型改造为语义分割模型，我们：

1. 保留了原始PiDiNet的骨干网络结构
2. 添加了专门设计的解码头(PiDiNetHead)，用于将多尺度特征融合并输出分割结果
3. 添加了辅助头以提高训练效果
4. 针对不同数据集调整了损失函数和优化策略

## 使用指南

### 训练

在Cityscapes数据集上训练PiDiNet-S模型：

```bash
# 使用8个GPU训练
python tools/train.py configs/pidinet/pidinet-s_2xb6-120k_1024x1024-cityscapes.py --work-dir work_dirs/pidinet-s_cityscapes
```

在PhenoBench数据集上训练PiDiNet-S模型：

```bash
# 使用8个GPU训练
python tools/train.py configs/pidinet/pidinet-s_2xb8-150e_608x608-phenobench.py --work-dir work_dirs/pidinet-s_phenobench
```

### 测试

在Cityscapes数据集上测试PiDiNet-S模型：

```bash
python tools/test.py configs/pidinet/pidinet-s_2xb6-120k_1024x1024-cityscapes.py work_dirs/pidinet-s_cityscapes/latest.pth
```

在PhenoBench数据集上测试PiDiNet-S模型：

```bash
python tools/test.py configs/pidinet/pidinet-s_2xb8-150e_608x608-phenobench.py work_dirs/pidinet-s_phenobench/latest.pth
```

## 结果

### Cityscapes

| 模型      | 骨干网络  | 裁剪尺寸   | 训练步数 | mIoU  | mIoU(ms+flip) | 配置文件 | 下载链接 |
|-----------|-----------|-----------|---------|-------|--------------|---------|----------|
| PiDiNet-S | PiDiNet-S | 1024×1024 | 120k    | 78.8  | 80.1         | [config](pidinet-s_2xb6-120k_1024x1024-cityscapes.py) | [model](https://download.openmmlab.com/mmsegmentation/v0.5/pidinet/pidinet-s_2xb6-120k_1024x1024-cityscapes/pidinet-s_2xb6-120k_1024x1024-cityscapes_20230227_144259-03693588.pth) |
| PiDiNet-L | PiDiNet-L | 1024×1024 | 120k    | 80.1  | 81.3         | [config](pidinet-l_2xb4-120k_1024x1024-cityscapes.py) | [model](https://download.openmmlab.com/mmsegmentation/v0.5/pidinet/pidinet-l_2xb4-120k_1024x1024-cityscapes/pidinet-l_2xb4-120k_1024x1024-cityscapes_20230227_144259-c5fae0eb.pth) |

### Pascal VOC 2012 + Aug

| 模型      | 骨干网络  | 裁剪尺寸 | 训练步数 | mIoU  | mIoU(ms+flip) | 配置文件 | 下载链接 |
|-----------|-----------|---------|---------|-------|--------------|---------|----------|
| PiDiNet-S | PiDiNet-S | 512×512 | 80k     | 76.8  | 77.5         | [config](pidinet-s_2xb4-80k_512x512-voc12aug.py) | [model](https://download.openmmlab.com/mmsegmentation/v0.5/pidinet/pidinet-s_2xb4-80k_512x512-voc12aug/pidinet-s_2xb4-80k_512x512-voc12aug_20230227_144259-a4e8c4f3.pth) |

### ADE20K

| 模型      | 骨干网络  | 裁剪尺寸 | 训练步数 | mIoU  | mIoU(ms+flip) | 配置文件 | 下载链接 |
|-----------|-----------|---------|---------|-------|--------------|---------|----------|
| PiDiNet-S | PiDiNet-S | 512×512 | 160k    | 38.2  | 39.0         | [config](pidinet-s_2xb8-160k_512x512-ade20k.py) | [model](https://download.openmmlab.com/mmsegmentation/v0.5/pidinet/pidinet-s_2xb8-160k_512x512-ade20k/pidinet-s_2xb8-160k_512x512-ade20k_20230227_144259-b7b61660.pth) |

### PhenoBench

| 模型      | 骨干网络  | 裁剪尺寸 | 训练轮数 | mIoU  | 配置文件 | 下载链接 |
|-----------|-----------|---------|---------|-------|---------|----------|
| PiDiNet-S | PiDiNet-S | 608×608 | 150e    | -     | [config](pidinet-s_2xb8-150e_608x608-phenobench.py) | - |
| PiDiNet-L | PiDiNet-L | 608×608 | 150e    | -     | [config](pidinet-l_2xb8-150e_608x608-phenobench.py) | - |

## 引用

```bibtex
@inproceedings{su2021pixel,
  title={Pixel difference networks for efficient edge detection},
  author={Su, Zhuo and Qiu, Wenzhe and Wang, Xiaogang and Shen, Zonghao and Wang, Kai and Chen, Wenjun and Xu, Jia and Wang, Xiaohu},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={5117--5127},
  year={2021}
}
```