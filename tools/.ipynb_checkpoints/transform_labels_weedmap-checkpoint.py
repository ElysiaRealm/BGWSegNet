import os
import cv2
import numpy as np

# 原始RGB标签目录
rgb_label_dir = 'data/weedmap_rgb/test/labels'  # 替换为你的实际路径

# 新单通道标签目录
index_label_dir = os.path.join(os.path.dirname(rgb_label_dir), 'labels_index')
os.makedirs(index_label_dir, exist_ok=True)

# 定义颜色到索引的映射 (基于验证输出)
color_to_index = {
    (0, 0, 0): 0,      # 背景 - 黑色
    (255, 0, 0): 1,   # 类别1 - 红色
    (0, 255, 0): 2    # 类别2 - 绿色
}

# 颜色名称，用于日志和调试
color_names = {
    (0, 0, 0): "背景(黑)",
    (255, 0, 0): "类别1(绿)",
    (0, 255, 0): "类别2(红)"
}

# 统计转换结果
class_stats = {0: 0, 1: 0, 2: 0}
pixel_counts = {0: 0, 1: 0, 2: 0}

print("开始转换标签图像...")

for img_name in os.listdir(rgb_label_dir):
    img_path = os.path.join(rgb_label_dir, img_name)
    save_path = os.path.join(index_label_dir, img_name)
    
    # 读取原始RGB标签
    img = cv2.imread(img_path)
    
    if img is None:
        print(f"无法读取图像: {img_path}")
        continue
    
    # 转换为RGB顺序（OpenCV默认是BGR）
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 创建空的单通道图像
    h, w, _ = img_rgb.shape
    index_img = np.zeros((h, w), dtype=np.uint8)
    
    # 应用颜色映射
    found_colors = set()
    for color, idx in color_to_index.items():
        # 找到所有匹配当前颜色的像素
        mask = (img_rgb[:,:,0] == color[0]) & \
               (img_rgb[:,:,1] == color[1]) & \
               (img_rgb[:,:,2] == color[2])
        index_img[mask] = idx
        
        # 统计每个类别的像素数量
        count = np.sum(mask)
        pixel_counts[idx] += count
        
        # 如果有该类像素，标记该类别存在
        if count > 0:
            found_colors.add(idx)
    
    # 统计包含的类别
    for cls in found_colors:
        class_stats[cls] += 1
    
    # 保存单通道索引图 (PNG格式，无损保存)
    cv2.imwrite(save_path, index_img)
    print(f"转换完成: {img_name} → {save_path}")

# 打印统计结果
print("\n转换结果统计:")
total_images = len(os.listdir(rgb_label_dir))
print(f"总图像数: {total_images}")
print(f"包含背景的图像数: {class_stats[0]} ({class_stats[0]/total_images:.1%})")
print(f"包含类别1(绿)的图像数: {class_stats[1]} ({class_stats[1]/total_images:.1%})")
print(f"包含类别2(红)的图像数: {class_stats[2]} ({class_stats[2]/total_images:.1%})")

print("\n像素类别分布:")
total_pixels = sum(pixel_counts.values())
for idx, count in pixel_counts.items():
    name = color_names[list(color_to_index.keys())[list(color_to_index.values()).index(idx)]]
    print(f"{name}: {count}像素 ({count/total_pixels:.1%})")

print(f"\n所有标签转换完成！保存在: {index_label_dir}")