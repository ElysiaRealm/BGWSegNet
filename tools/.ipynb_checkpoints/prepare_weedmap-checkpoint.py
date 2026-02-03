

import os
import shutil
import random
from pathlib import Path

def prepare_weedmap_dataset():
    # 设置路径
    root_dir = Path('/public/home/acgk1mtc2b/mmsegmentation')
    source_dir = root_dir / 'data' / '2018-weedMap-dataset-release' / 'weedmap' / 'Tiles' / 'RedEdge'
    target_dir = root_dir / 'data' / 'weedmap_rgb'
    
    print(f'源数据目录: {source_dir}')
    print(f'目标数据目录: {target_dir}')
    
    # 创建目标目录结构
    for split in ['train', 'test']:
        (target_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (target_dir / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # 收集所有数据
    all_samples = []
    
    # 处理RedEdge数据（000-004）
    for scene_id in range(5):  # 000-004
        scene_dir = source_dir / f'{scene_id:03d}'
        rgb_dir = scene_dir / 'tile' / 'RGB'
        gt_dir = scene_dir / 'groundtruth'
        
        if not (rgb_dir.exists() and gt_dir.exists()):
            print(f'场景 {scene_id:03d} 缺少RGB或标注目录，跳过')
            continue
        
        # 获取所有RGB图像文件
        rgb_files = sorted(rgb_dir.glob('frame*.png'))
        for rgb_path in rgb_files:
            frame_name = rgb_path.stem  # 获取不带扩展名的文件名（如'frame0000'）
            gt_path = gt_dir / f'{scene_id:03d}_{frame_name}_GroundTruth_color.png'
            
            print(f'检查场景 {scene_id:03d} 的 {frame_name}:')
            print(f'  RGB路径: {rgb_path}')
            print(f'  标注路径: {gt_path}')
            print(f'  RGB文件存在: {rgb_path.exists()}')
            print(f'  标注文件存在: {gt_path.exists()}')
            
            if rgb_path.exists() and gt_path.exists():
                all_samples.append((rgb_path, gt_path, f'rededge_{scene_id:03d}_{frame_name}'))
    
    print(f'\n找到的总样本数: {len(all_samples)}')
    
    # 随机打乱并划分数据集
    random.seed(42)  # 设置随机种子以确保可重复性
    random.shuffle(all_samples)
    
    split_idx = int(len(all_samples) * 0.8)
    train_samples = all_samples[:split_idx]
    test_samples = all_samples[split_idx:]
    
    # 复制文件到目标目录
    def copy_samples(samples, split):
        for rgb_path, gt_path, name in samples:
            # 复制RGB图像
            shutil.copy2(rgb_path, target_dir / split / 'images' / f'{name}.png')
            # 复制标注
            shutil.copy2(gt_path, target_dir / split / 'labels' / f'{name}.png')
    
    copy_samples(train_samples, 'train')
    copy_samples(test_samples, 'test')
    
    print(f'\n处理完成！')
    print(f'训练集样本数: {len(train_samples)}')
    print(f'测试集样本数: {len(test_samples)}')

if __name__ == '__main__':
    prepare_weedmap_dataset()