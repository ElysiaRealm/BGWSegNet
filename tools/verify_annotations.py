import os
import random
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def verify_annotations(data_root, num_samples=10):
    """验证标注文件的类别分布情况"""
    
    # 构建训练集标注路径
    anno_path = os.path.join(data_root, 'annotations', 'train')
    
    # 获取所有标注文件
    anno_files = [f for f in os.listdir(anno_path) if f.endswith('.png')]
    
    # 随机选择指定数量的样本
    selected_files = random.sample(anno_files, min(num_samples, len(anno_files)))
    
    print(f"正在分析 {len(selected_files)} 个随机样本...")
    
    for idx, file_name in enumerate(selected_files, 1):
        file_path = os.path.join(anno_path, file_name)
        
        # 读取标注文件
        mask = np.array(Image.open(file_path))
        
        # 统计不同类别的像素数量
        unique_values, counts = np.unique(mask, return_counts=True)
        total_pixels = mask.size
        
        print(f"\n样本 {idx}: {file_name}")
        print("类别分布:")
        for value, count in zip(unique_values, counts):
            percentage = (count / total_pixels) * 100
            class_name = "Soil" if value == 0 else "Weed" if value == 1 else "Crop" if value == 2 else "未知"
            print(f"- 类别 {value} ({class_name}): {count} 像素 ({percentage:.2f}%)")

if __name__ == "__main__":
    data_root = "data/g_fnir_ndvi"
    verify_annotations(data_root)