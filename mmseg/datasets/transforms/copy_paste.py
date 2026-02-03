# import random
# import numpy as np
# from mmengine.registry import TRANSFORMS
# from mmcv.transforms import BaseTransform

# @TRANSFORMS.register_module()
# class CopyPaste(BaseTransform):
#     """Copy-Paste augmentation for segmentation maps."""
    
#     def __init__(self, max_num_pasted=10, prob=0.5, selected_classes=None, **kwargs):
#         super().__init__()
#         self.max_num_pasted = max_num_pasted
#         self.prob = prob
#         self.selected_classes = selected_classes
#         print(f"CopyPaste 初始化: max_num_pasted={max_num_pasted}, prob={prob}")
        
#     def _get_random_objects(self, mask):
#         """Get random objects from the mask."""
#         unique_classes = np.unique(mask)
        
#         # 只选择前景类（排除背景）
#         if self.selected_classes:
#             valid_classes = [c for c in unique_classes if c in self.selected_classes and c != 0]
#         else:
#             valid_classes = [c for c in unique_classes if c != 0]
            
#         if not valid_classes:
#             return None  # 返回 None 表示没有有效的对象
        
#         selected_class = random.choice(valid_classes)
#         obj_mask = (mask == selected_class)
#         obj_indices = np.argwhere(obj_mask)
        
#         return obj_indices
    
#     def _copy_object(self, img, mask, obj_idx):
#         """Copy an object from the image and mask."""
#         y, x = obj_idx[:, 0], obj_idx[:, 1]
#         min_y, max_y = np.min(y), np.max(y)
#         min_x, max_x = np.min(x), np.max(x)
        
#         # 添加边界检查
#         min_y, max_y = max(0, min_y), min(img.shape[0], max_y)
#         min_x, max_x = max(0, min_x), min(img.shape[1], max_x)
        
#         # 计算对象大小
#         obj_h = max_y - min_y + 1
#         obj_w = max_x - min_x + 1
        
#         # 获取对象图像和掩码
#         obj_img = img[min_y:min_y+obj_h, min_x:min_x+obj_w]
#         obj_mask = mask[min_y:min_y+obj_h, min_x:min_x+obj_w]
        
#         return obj_img, obj_mask, (min_y, min_x)
    
#     def _paste_object(self, img, mask, obj_img, obj_mask, paste_pos):
#         """高效向量化粘贴方法"""
#         paste_y, paste_x = paste_pos
#         obj_h, obj_w = obj_img.shape[:2]
        
#         # 确保粘贴位置在图像范围内
#         paste_y = max(0, min(paste_y, img.shape[0] - obj_h))
#         paste_x = max(0, min(paste_x, img.shape[1] - obj_w))
        
#         # 创建目标区域切片
#         target_slice = (slice(paste_y, paste_y + obj_h), 
#                         slice(paste_x, paste_x + obj_w))
        
#         # 提取目标区域的图像和掩码
#         target_img = img[target_slice]
#         target_mask = mask[target_slice]
        
#         # 标识目标区域的背景像素
#         background_pixels = (target_mask == 0)
        
#         # 标识对象本身像素
#         object_pixels = (obj_mask != 0)
        
#         # 需要更新的像素：既是对象像素又是目标背景
#         update_mask = object_pixels & background_pixels
        
#         # 仅更新符合条件的像素
#         if np.any(update_mask):
#             target_img[update_mask] = obj_img[update_mask]
#             target_mask[update_mask] = obj_mask[update_mask]
        
#         # 将更新后的结果放回原图
#         img[target_slice] = target_img
#         mask[target_slice] = target_mask
        
#         return img, mask
    
#     def transform(self, results):
#         """Transform function for CopyPaste."""
#         if np.random.rand() > self.prob:
#             return results
            
#         img = results['img']
        
#         # 使用正确的键名
#         seg_key = 'gt_seg_map'
#         if seg_key not in results:
#             return results
            
#         mask = results[seg_key]
        
#         # 获取要粘贴的物体
#         obj_indices = self._get_random_objects(mask)
        
#         # 正确检查对象是否有效
#         if obj_indices is None or len(obj_indices) == 0:
#             return results
            
#         # 随机选择粘贴位置
#         paste_y = np.random.randint(0, img.shape[0])
#         paste_x = np.random.randint(0, img.shape[1])
        
#         # 复制物体
#         try:
#             obj_img, obj_mask, _ = self._copy_object(img, mask, obj_indices)
#         except Exception as e:
#             print(f"复制对象错误: {e}")
#             return results
        
#         # 粘贴物体
#         try:
#             img, mask = self._paste_object(img, mask, obj_img, obj_mask, (paste_y, paste_x))
#         except Exception as e:
#             print(f"粘贴对象错误: {e}")
#             return results
        
#         results['img'] = img
#         results[seg_key] = mask
#         return results
        
#     def __repr__(self):
#         return f'{self.__class__.__name__}(max_num_pasted={self.max_num_pasted}, prob={self.prob})'


import random
import cv2  # 添加OpenCV导入
import numpy as np
from mmengine.registry import TRANSFORMS
from mmcv.transforms import BaseTransform

@TRANSFORMS.register_module()
class CopyPaste(BaseTransform):
    """Copy-Paste augmentation for segmentation maps."""
    
    def __init__(self, 
                 max_num_pasted=10, 
                 prob=0.9, 
                 selected_classes=None,
                 min_object_size=50,
                 paste_scale_range=(0.8, 1.2),
                 paste_rotation_range=(-30, 30)):
        super().__init__()
        self.max_num_pasted = max_num_pasted
        self.prob = prob
        self.selected_classes = selected_classes
        self.min_object_size = min_object_size
        self.scale_range = paste_scale_range
        self.rotation_range = paste_rotation_range

        print(f"CopyPaste 初始化: max_num_pasted={max_num_pasted}, prob={prob}")
        
    def _get_random_objects(self, mask):
        """获取随机对象，添加尺寸过滤"""
        unique_classes = np.unique(mask)
        
        # 只选择前景类（排除背景）
        if self.selected_classes:
            valid_classes = [c for c in unique_classes if c in self.selected_classes and c != 0]
        else:
            valid_classes = [c for c in unique_classes if c != 0]
            
        if not valid_classes:
            return None  # 返回 None 表示没有有效的对象

        # 添加尺寸过滤
        valid_objects = []
        for cls in valid_classes:
            obj_mask = (mask == cls)
            if np.sum(obj_mask) >= self.min_object_size:  # 只选择足够大的对象
                valid_objects.append(cls)
                
        if not valid_objects:
            return None
        
        # 修正：从有效对象中选择
        selected_class = random.choice(valid_objects)
        obj_mask = (mask == selected_class)
        obj_indices = np.argwhere(obj_mask)
        
        # 返回类别标签和索引
        return selected_class, obj_indices
    
    def _copy_object(self, img, mask, obj_class, obj_idx):
        """复制对象，添加缩放和旋转"""
        y, x = obj_idx[:, 0], obj_idx[:, 1]
        min_y, max_y = np.min(y), np.max(y)
        min_x, max_x = np.min(x), np.max(x)
        
        # 添加边界检查
        min_y, max_y = max(0, min_y), min(img.shape[0], max_y)
        min_x, max_x = max(0, min_x), min(img.shape[1], max_x)
        
        # 计算对象大小
        obj_h = max_y - min_y + 1
        obj_w = max_x - min_x + 1
        
        # 获取对象图像和掩码
        obj_img = img[min_y:min_y+obj_h, min_x:min_x+obj_w].copy()
        obj_mask = (mask[min_y:min_y+obj_h, min_x:min_x+obj_w] == obj_class).astype(np.uint8)
        
        # 添加随机缩放
        scale = random.uniform(*self.scale_range)
        new_h = max(1, int(obj_h * scale))
        new_w = max(1, int(obj_w * scale))
        
        # 调整对象大小
        obj_img = cv2.resize(obj_img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        obj_mask = cv2.resize(obj_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        
        # 添加随机旋转
        angle = random.uniform(*self.rotation_range)
        M = cv2.getRotationMatrix2D((new_w/2, new_h/2), angle, 1)
        obj_img = cv2.warpAffine(obj_img, M, (new_w, new_h), flags=cv2.INTER_NEAREST)
        obj_mask = cv2.warpAffine(obj_mask, M, (new_w, new_h), flags=cv2.INTER_NEAREST)
        
        # 返回新尺寸和类别标签
        return obj_img, obj_mask, obj_class
    
    # def _paste_object(self, img, mask, obj_img, obj_mask, obj_class, paste_pos):
    #     """高效向量化粘贴方法"""
    #     paste_y, paste_x = paste_pos
    #     obj_h, obj_w = obj_img.shape[:2]
        
    #     # 确保粘贴位置在图像范围内
    #     paste_y = max(0, min(paste_y, img.shape[0] - obj_h))
    #     paste_x = max(0, min(paste_x, img.shape[1] - obj_w))
        
    #     # 创建目标区域切片
    #     target_slice = (slice(paste_y, paste_y + obj_h), 
    #                     slice(paste_x, paste_x + obj_w))
        
    #     # 提取目标区域的图像和掩码
    #     target_img = img[target_slice]
    #     target_mask = mask[target_slice]
        
    #     # 标识目标区域的背景像素
    #     background_pixels = (target_mask == 0)
        
    #     # 标识对象本身像素
    #     object_pixels = (obj_mask > 0)  # 二值掩码
        
    #     # 需要更新的像素：既是对象像素又是目标背景
    #     update_mask = object_pixels & background_pixels
        
    #     # 仅更新符合条件的像素
    #     if np.any(update_mask):
    #         target_img[update_mask] = obj_img[update_mask]
    #         target_mask[update_mask] = obj_class  # 使用原始类别标签
        
    #     # 将更新后的结果放回原图
    #     img[target_slice] = target_img
    #     mask[target_slice] = target_mask
        
    #     return img, mask

    # def _paste_object(self, img, mask, obj_img, obj_mask, obj_class, paste_pos):
    #     """高效向量化粘贴方法"""
    #     paste_y, paste_x = paste_pos
    #     # 关键修正：使用缩放旋转后的实际尺寸
    #     obj_h, obj_w = obj_img.shape[:2]
        
    #     # 确保粘贴位置在图像范围内
    #     paste_y = max(0, min(paste_y, img.shape[0] - obj_h))
    #     paste_x = max(0, min(paste_x, img.shape[1] - obj_w))
        
    #     # 创建目标区域切片
    #     target_slice = (slice(paste_y, paste_y + obj_h), 
    #                     slice(paste_x, paste_x + obj_w))
        
    #     # 提取目标区域的图像和掩码
    #     target_img = img[target_slice]
    #     target_mask = mask[target_slice]
        
    #     # 标识目标区域的背景像素
    #     background_pixels = (target_mask == 0)
        
    #     # 标识对象本身像素
    #     object_pixels = (obj_mask > 0)  # 二值掩码
        
    #     # 需要更新的像素：既是对象像素又是目标背景
    #     update_mask = object_pixels & background_pixels
        
    #     # 仅更新符合条件的像素
    #     if np.any(update_mask):
    #         target_img[update_mask] = obj_img[update_mask]
    #         target_mask[update_mask] = obj_class  # 使用原始类别标签
        
    #     # 将更新后的结果放回原图
    #     img[target_slice] = target_img
    #     mask[target_slice] = target_mask
        
    #     return img, mask

    # def _paste_object(self, img, mask, obj_img, obj_mask, obj_class, paste_pos):
    #     """高效向量化粘贴方法"""
    #     paste_y, paste_x = paste_pos
    #     # 获取源对象的实际尺寸
    #     obj_h, obj_w = obj_img.shape[:2]
        
    #     # 确保粘贴位置在图像范围内
    #     paste_y = max(0, min(paste_y, img.shape[0] - obj_h))
    #     paste_x = max(0, min(paste_x, img.shape[1] - obj_w))
        
    #     # 创建目标区域切片 - 使用源对象尺寸
    #     target_slice = (slice(paste_y, paste_y + obj_h), 
    #                     slice(paste_x, paste_x + obj_w))
        
    #     # 提取目标区域的图像和掩码
    #     target_img = img[target_slice]
    #     target_mask = mask[target_slice]

    #     # 严格尺寸检查
    #     if target_img.shape[:2] != (obj_h, obj_w):
    #         print(f"尺寸不匹配: 目标区域{target_img.shape[:2]} vs 源对象{(obj_h, obj_w)}")
    #         return img, mask  # 跳过粘贴
        
    #     # 确保目标区域与源对象尺寸一致
    #     if target_img.shape[:2] != (obj_h, obj_w):
    #         # 调整目标区域尺寸以匹配源对象
    #         target_img = cv2.resize(target_img, (obj_w, obj_h), interpolation=cv2.INTER_NEAREST)
    #         target_mask = cv2.resize(target_mask, (obj_w, obj_h), interpolation=cv2.INTER_NEAREST)
        
    #     # 标识目标区域的背景像素
    #     background_pixels = (target_mask == 0)
        
    #     # 标识对象本身像素
    #     object_pixels = (obj_mask > 0)  # 二值掩码
        
    #     # 需要更新的像素：既是对象像素又是目标背景
    #     update_mask = object_pixels & background_pixels
        
    #     # 仅更新符合条件的像素
    #     if np.any(update_mask):
    #         # 直接赋值，确保尺寸匹配
    #         target_img[update_mask] = obj_img[update_mask]
    #         target_mask[update_mask] = obj_class
        
    #     # 将更新后的结果放回原图
    #     # 如果调整了尺寸，需要先恢复原尺寸
    #     if target_img.shape[:2] != (obj_h, obj_w):
    #         # 恢复原始尺寸
    #         target_img = cv2.resize(target_img, (obj_w, obj_h), interpolation=cv2.INTER_NEAREST)
    #         target_mask = cv2.resize(target_mask, (obj_w, obj_h), interpolation=cv2.INTER_NEAREST)
        
    #     img[target_slice] = target_img
    #     mask[target_slice] = target_mask

    #     print(f"粘贴位置: ({paste_y}, {paste_x})")
    #     print(f"源对象尺寸: {obj_img.shape}")
    #     print(f"目标区域尺寸: {target_img.shape}")
    #     print(f"图像尺寸: {img.shape}")
        
    #     return img, mask

    # def _paste_object(self, img, mask, obj_img, obj_mask, obj_class, paste_pos):
    #     """高效向量化粘贴方法"""
    #     paste_y, paste_x = paste_pos
    #     obj_h, obj_w = obj_img.shape[:2]
        
    #     # 确保粘贴位置在图像范围内
    #     paste_y = max(0, min(paste_y, img.shape[0] - obj_h))
    #     paste_x = max(0, min(paste_x, img.shape[1] - obj_w))
        
    #     # 创建目标区域切片
    #     target_slice = (slice(paste_y, paste_y + obj_h), 
    #                     slice(paste_x, paste_x + obj_w))
        
    #     # 提取目标区域的图像和掩码
    #     target_img = img[target_slice]
    #     target_mask = mask[target_slice]
        
    #     # 严格尺寸检查
    #     if target_img.shape[:2] != (obj_h, obj_w):
    #         # 记录错误但不中断
    #         print(f"尺寸不匹配: 目标区域{target_img.shape[:2]} vs 源对象{(obj_h, obj_w)}")
    #         return img, mask
        
    #     # 标识目标区域的背景像素
    #     background_pixels = (target_mask == 0)
        
    #     # 标识对象本身像素
    #     object_pixels = (obj_mask > 0)
        
    #     # 需要更新的像素：既是对象像素又是目标背景
    #     update_mask = object_pixels & background_pixels
        
    #     # 仅更新符合条件的像素
    #     if np.any(update_mask):
    #         target_img[update_mask] = obj_img[update_mask]
    #         target_mask[update_mask] = obj_class
        
    #     # 将更新后的结果放回原图
    #     img[target_slice] = target_img
    #     mask[target_slice] = target_mask

    #     print(f"粘贴位置: ({paste_y}, {paste_x})")
    #     print(f"源对象尺寸: {obj_img.shape}")
    #     print(f"目标区域尺寸: {target_img.shape}")
    #     print(f"图像尺寸: {img.shape}")
        
    #     return img, mask

    # def _paste_object(self, img, mask, obj_img, obj_mask, obj_class, paste_pos):
    #     """高效向量化粘贴方法"""
    #     paste_y, paste_x = paste_pos
    #     obj_h, obj_w = obj_img.shape[:2]
        
    #     # 确保粘贴位置在图像范围内
    #     paste_y = max(0, min(paste_y, img.shape[0] - obj_h))
    #     paste_x = max(0, min(paste_x, img.shape[1] - obj_w))
        
    #     # 计算实际可粘贴区域
    #     actual_h = min(obj_h, img.shape[0] - paste_y)
    #     actual_w = min(obj_w, img.shape[1] - paste_x)
        
    #     # 裁剪源对象以适应目标区域
    #     if actual_h < obj_h or actual_w < obj_w:
    #         obj_img = obj_img[:actual_h, :actual_w]
    #         obj_mask = obj_mask[:actual_h, :actual_w]
    #         obj_h, obj_w = actual_h, actual_w
        
    #     # 创建目标区域切片
    #     target_slice = (slice(paste_y, paste_y + obj_h), 
    #                     slice(paste_x, paste_x + obj_w))
        
    #     # 提取目标区域的图像和掩码
    #     target_img = img[target_slice]
    #     target_mask = mask[target_slice]
        
    #     # 标识目标区域的背景像素
    #     background_pixels = (target_mask == 0)
        
    #     # 标识对象本身像素
    #     object_pixels = (obj_mask > 0)
        
    #     # 需要更新的像素：既是对象像素又是目标背景
    #     update_mask = object_pixels & background_pixels
        
    #     # 仅更新符合条件的像素
    #     if np.any(update_mask):
    #         target_img[update_mask] = obj_img[update_mask]
    #         target_mask[update_mask] = obj_class
        
    #     # 将更新后的结果放回原图
    #     img[target_slice] = target_img
    #     mask[target_slice] = target_mask
        
    #     return img, mask

    def _paste_object(self, img, mask, obj_img, obj_mask, obj_class, paste_pos):
        """高效向量化粘贴方法（带调试信息）"""
        paste_y, paste_x = paste_pos
        obj_h, obj_w = obj_img.shape[:2]
        
        # 打印初始信息
        # print(f"粘贴开始: 位置({paste_y}, {paste_x}), 源对象尺寸({obj_h},{obj_w}), 图像尺寸{img.shape}")
        
        # 确保粘贴位置在图像范围内
        paste_y = max(0, min(paste_y, img.shape[0] - obj_h))
        paste_x = max(0, min(paste_x, img.shape[1] - obj_w))
        # print(f"位置修正后: ({paste_y}, {paste_x})")
        
        # 计算实际可粘贴区域
        actual_h = min(obj_h, img.shape[0] - paste_y)
        actual_w = min(obj_w, img.shape[1] - paste_x)
        # print(f"可粘贴区域: {actual_h}x{actual_w}")
        
        # 裁剪源对象以适应目标区域
        if actual_h < obj_h or actual_w < obj_w:
            # print(f"裁剪源对象: 原始尺寸({obj_h},{obj_w}) -> 新尺寸({actual_h},{actual_w})")
            obj_img = obj_img[:actual_h, :actual_w]
            obj_mask = obj_mask[:actual_h, :actual_w]
            obj_h, obj_w = actual_h, actual_w
        else:
            # print("无需裁剪源对象")
            pass
        
        # 创建目标区域切片
        target_slice = (slice(paste_y, paste_y + obj_h), 
                        slice(paste_x, paste_x + obj_w))
        
        # 提取目标区域的图像和掩码
        target_img = img[target_slice]
        target_mask = mask[target_slice]
        
        # 打印目标区域信息
        # print(f"目标区域尺寸: {target_img.shape[:2]}, 源对象尺寸: ({obj_h},{obj_w})")
        
        # 检查尺寸是否匹配
        if target_img.shape[:2] != (obj_h, obj_w):
            print(f"⚠️ 尺寸不匹配! 目标区域{target_img.shape[:2]} vs 源对象{(obj_h, obj_w)}")
            # 尝试调整目标区域尺寸
            try:
                target_img = cv2.resize(target_img, (obj_w, obj_h), interpolation=cv2.INTER_NEAREST)
                target_mask = cv2.resize(target_mask, (obj_w, obj_h), interpolation=cv2.INTER_NEAREST)
                # print(f"调整目标区域尺寸为: {obj_h}x{obj_w}")
            except Exception as e:
                print(f"调整尺寸失败: {e}")
                return img, mask
        else:
            # print("尺寸匹配")
            pass
        
        # 标识目标区域的背景像素
        background_pixels = (target_mask == 0)
        # print(f"背景像素比例: {np.mean(background_pixels):.2%}")
        
        # 标识对象本身像素
        object_pixels = (obj_mask > 0)
        # print(f"对象像素比例: {np.mean(object_pixels):.2%}")
        
        # 需要更新的像素：既是对象像素又是目标背景
        update_mask = object_pixels & background_pixels
        # print(f"可更新像素比例: {np.mean(update_mask):.2%}")
        
        # 仅更新符合条件的像素
        if np.any(update_mask):
            # print(f"更新 {np.sum(update_mask)} 个像素")
            target_img[update_mask] = obj_img[update_mask]
            target_mask[update_mask] = obj_class
        else:
            # print("没有可更新的像素")
            pass
        
        # 将更新后的结果放回原图
        img[target_slice] = target_img
        mask[target_slice] = target_mask
        
        # print("粘贴完成")
        return img, mask
    
    def transform(self, results):
        """Transform function for CopyPaste."""
        if np.random.rand() > self.prob:
            return results
            
        img = results['img']
        
        # 使用正确的键名
        seg_key = 'gt_seg_map'
        if seg_key not in results:
            return results
            
        mask = results[seg_key]
        
        # 尝试粘贴多个对象
        for _ in range(random.randint(1, self.max_num_pasted)):
            # 获取要粘贴的物体
            obj_data = self._get_random_objects(mask)
            if obj_data is None:
                continue
                
            obj_class, obj_indices = obj_data
            
            # 随机选择粘贴位置
            paste_y = np.random.randint(0, img.shape[0])
            paste_x = np.random.randint(0, img.shape[1])
            
            # 复制物体
            try:
                obj_img, obj_mask, obj_class = self._copy_object(img, mask, obj_class, obj_indices)
            except Exception as e:
                print(f"复制对象错误: {e}")
                continue
            
            # 粘贴物体
            try:
                img, mask = self._paste_object(img, mask, obj_img, obj_mask, obj_class, (paste_y, paste_x))
            except Exception as e:
                print(f"粘贴对象错误: {e}")
                continue
        
        results['img'] = img
        results[seg_key] = mask
        return results
        
    def __repr__(self):
        return (f'{self.__class__.__name__}(max_num_pasted={self.max_num_pasted}, '
                f'prob={self.prob}, min_object_size={self.min_object_size}, '
                f'scale_range={self.scale_range}, rotation_range={self.rotation_range})')