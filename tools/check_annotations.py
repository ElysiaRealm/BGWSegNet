import os
import numpy as np
import mmcv
from tqdm import tqdm
from collections import defaultdict

def count_class_pixels(ann_dir):
    """
    统计标注图片中每个类别的像素数量
    
    Args:
        ann_dir (str): 标注图片目录路径
    """
    # 用于存储每个类别的像素数量
    class_counts = defaultdict(int)
    # 用于存储每个图片的类别统计
    image_stats = []
    
    # 获取所有标注文件
    ann_files = [f for f in os.listdir(ann_dir) if f.endswith('.png')]
    
    print(f"Found {len(ann_files)} annotation files in {ann_dir}")
    
    # 遍历所有标注文件
    for ann_file in tqdm(ann_files, desc="Processing annotations"):
        ann_path = os.path.join(ann_dir, ann_file)
        # 读取标注图片
        seg_map = mmcv.imread(ann_path, flag='unchanged')
        
        # 统计当前图片中每个类别的像素数量
        unique_labels, counts = np.unique(seg_map, return_counts=True)
        img_stats = {
            'filename': ann_file,
            'classes': dict(zip(unique_labels, counts))
        }
        image_stats.append(img_stats)
        
        # 更新总计数
        for label, count in zip(unique_labels, counts):
            class_counts[label] += count
    
    # 打印总体统计信息
    print("\nOverall class distribution:")
    print("+-------+------------+------------+")
    print("| Class | Pixel Count| Percentage |")
    print("+-------+------------+------------+")
    total_pixels = sum(class_counts.values())
    for label in sorted(class_counts.keys()):
        count = class_counts[label]
        percentage = (count / total_pixels) * 100
        print(f"| {label:5d} | {count:10d} | {percentage:10.2f}% |")
    print("+-------+------------+------------+")
    
    # 打印每个图片的统计信息
    print("\nPer-image class distribution:")
    print("+------------------+-------+------------+")
    print("| Image Name       | Class | Pixel Count|")
    print("+------------------+-------+------------+")
    for img_stat in image_stats:
        filename = img_stat['filename']
        for label, count in img_stat['classes'].items():
            print(f"| {filename:16s} | {label:5d} | {count:10d} |")
    print("+------------------+-------+------------+")
    
    # 检查是否存在某些图片完全没有某个类别
    print("\nChecking for missing classes in images:")
    all_classes = set(class_counts.keys())
    for img_stat in image_stats:
        filename = img_stat['filename']
        present_classes = set(img_stat['classes'].keys())
        missing_classes = all_classes - present_classes
        if missing_classes:
            print(f"Image {filename} is missing classes: {missing_classes}")

if __name__ == '__main__':
    # 设置标注图片目录
    train_ann_dir = 'data/g_fnir_ndvi/annotations/train'
    test_ann_dir = 'data/g_fnir_ndvi/annotations/test'
    
    print("Checking training set annotations...")
    count_class_pixels(train_ann_dir)
    
    print("\nChecking test set annotations...")
    count_class_pixels(test_ann_dir)