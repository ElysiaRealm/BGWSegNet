# SegNeXt-T-TriBranch 模型配置

## 模型概述

SegNeXt-T-TriBranch 是一个基于 SegNeXt 架构的语义分割模型，它在原始 MSCA (Multi-Scale Convolutional Attention) 模块的基础上进行了创新性改进，将单一分支结构修改为三分支结构：

1. **EGA 分支**（边缘引导注意力）：利用边缘特征增强模型对物体边界的感知能力
2. **ContMix 分支**（内容混合）：通过动态卷积核生成和应用，增强特征提取的灵活性
3. **PDC 分支**（像素差分卷积）：通过计算像素差异，增强模型对细节的感知能力

这种三分支结构使模型能够同时关注边缘信息、内容特征和像素差异，从而在保持计算效率的同时提高分割精度。

## 主要特点

- **三分支注意力机制**：结合了边缘引导注意力、内容混合和像素差分卷积
- **边缘感知能力**：通过 EGA 分支增强对物体边界的识别
- **动态特征提取**：通过 ContMix 分支实现内容自适应的特征提取
- **细节保留**：通过 PDC 分支增强对细节的感知
- **可调参数**：提供了多个可调参数，如 PDC 卷积核大小、ContMix 卷积核大小和分组数

## 配置参数说明

### 骨干网络参数

- **embed_dims**: [64, 128, 256, 512] - 各阶段的嵌入维度
- **mlp_ratios**: [4, 4, 4, 4] - 各阶段的 MLP 比例
- **drop_rate**: 0.0 - Dropout 率
- **drop_path_rate**: 0.2 - DropPath 率
- **depths**: [3, 4, 6, 3] - 各阶段的 Transformer 块数量
- **pdc_kernel_size**: 5 - PDC 分支的卷积核大小
- **contmix_kernel_size**: 7 - ContMix 分支的卷积核大小
- **contmix_groups**: 4 - ContMix 分支的分组数

### 解码头参数

- **type**: 'LightHamHead' - 使用轻量级 Harmonious Attention 解码头
- **ham_channels**: 256 - Harmonious Attention 通道数
- **ham_kwargs**: dict(MD_R=16) - Harmonious Attention 参数
- **class_weight**: [1.0, 2.0, 1.5] - 各类别的权重

### 优化器参数

- **type**: 'AdamW' - 使用 AdamW 优化器
- **lr**: 0.00006 - 初始学习率
- **weight_decay**: 0.01 - 权重衰减

### 学习率策略

- **policy**: 'poly' - 多项式衰减策略
- **warmup**: 'linear' - 线性预热
- **warmup_iters**: 1500 - 预热迭代次数

## 使用方法

### 训练

```bash
# 单卡训练
python tools/train.py configs/segnext_t_tribranch.py

# 多卡训练
bash tools/dist_train.sh configs/segnext_t_tribranch.py {GPU_NUM}
```

### 测试

```bash
# 单卡测试
python tools/test.py configs/segnext_t_tribranch.py {CHECKPOINT_FILE}

# 多卡测试
bash tools/dist_test.sh configs/segnext_t_tribranch.py {CHECKPOINT_FILE} {GPU_NUM}
```

## 性能优化建议

1. **调整分支权重**：可以通过修改 `pdc_scale`、`contmix_scale` 和 `ega_scale` 参数来调整三个分支的权重，以适应不同的数据集和任务
2. **调整卷积核大小**：可以尝试不同的 `pdc_kernel_size` 和 `contmix_kernel_size` 值，以平衡性能和计算复杂度
3. **调整分组数**：可以尝试不同的 `contmix_groups` 值，以平衡特征提取能力和计算效率

## 注意事项

- 该模型相比原始 SegNeXt 模型计算量略有增加，但提供了更强的特征提取能力
- 对于边缘复杂的场景（如农业场景中的作物分割），该模型可能会有更好的表现
- 建议在训练时使用较大的批量大小，以充分利用模型的特性