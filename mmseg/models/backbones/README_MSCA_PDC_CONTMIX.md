# MSCA-PDC-ContMix: 增强的多尺度卷积注意力机制

## 简介

本实现将像素差分卷积（Pixel Difference Convolution, PDC）与内容混合（Content Mixing, ContMix）机制整合到多尺度卷积注意力（Multi-Scale Convolutional Attention, MSCA）模块中，创建了一个增强版的注意力机制。

## 主要特点

1. **多分支融合**：结合了三个互补的特征提取分支
   - 原始MSCA分支：使用多尺度深度可分离卷积提取特征
   - ContMix分支：使用动态卷积基于内容混合提取特征
   - PDC分支：使用像素差分卷积捕获边缘和纹理信息

2. **PDC分支**：
   - 计算多方向（水平、垂直、对角线）的像素差异
   - 使用专门的卷积处理差异特征
   - 通过可学习的参数控制PDC特征的贡献

3. **灵活的集成**：
   - 可以作为即插即用模块替换原始MSCA
   - 提供完整的MSCAN骨干网络实现

## 文件结构

- `mscan_attention_pdc.py`: 包含MSCAPDCContMixAttention的核心实现
- `mscan_pdc.py`: 完整的MSCAN_PDCContMix骨干网络实现
- `mscan_pdc_example.py`: 使用示例

## 使用方法

### 1. 直接使用MSCAPDCContMixAttention

```python
from mmseg.models.backbones.mscan_attention_pdc import MSCAPDCContMixAttention

# 创建注意力模块
attention = MSCAPDCContMixAttention(
    channels=64,                   # 通道数
    kernel_sizes=[5, [1, 7], [1, 11], [1, 21]],  # 注意力核大小
    paddings=[2, [0, 3], [0, 5], [0, 10]],      # 对应的填充值
    contmix_kernel_size=5,         # ContMix分支的核大小
    contmix_groups=4,              # ContMix分支的组数
    pdc_kernel_size=3              # PDC分支的核大小
)

# 应用到特征图
enhanced_features = attention(features)
```

### 2. 使用完整的MSCAN_PDCContMix骨干网络

```python
from mmseg.models.backbones.mscan_pdc import mscan_pdc_contmix_t

# 创建Tiny版本的MSCAN_PDCContMix
backbone = mscan_pdc_contmix_t(
    in_channels=3,
    pdc_kernel_size=3  # 可选参数，默认为3
)

# 前向传播
features = backbone(input_tensor)
```

## 实现细节

### MSCAPDCContMixAttention

这个模块包含三个主要分支：

1. **MSCA分支**：
   - 使用深度可分离卷积和多尺度条带卷积提取特征
   - 包含一个中心卷积和三个多尺度分支

2. **ContMix分支**：
   - 使用查询-键-值机制生成动态卷积核
   - 应用动态卷积处理特征

3. **PDC分支**：
   - 计算多方向的像素差异
   - 使用专门的卷积处理差异特征
   - 融合标准卷积特征和差异特征

最后，三个分支的特征通过可学习的权重参数进行融合，然后通过1×1卷积进行通道混合，并应用卷积注意力机制。

### MSCAN_PDCContMix

这是一个完整的骨干网络实现，它使用MSCAPDCContMixBlock替换了原始MSCAN中的MSCABlock。该网络保持了原始MSCAN的层次化设计，但在每个阶段使用我们增强的注意力模块。

## 参考

- MSCAN: 多尺度卷积注意力网络，SegNeXt的骨干网络
- PDC: 像素差分卷积，用于边缘检测和特征增强
- ContMix: 内容混合机制，用于动态特征提取