"""
inference_api.py
PatchCore + TTT4AS 推理接口 (专为Flask后端设计)

功能：
- 接受图像路径或字节流
- 调用PatchCore模型推理
- 应用TTT4AS自适应阈值
- 生成并保存分类图片
- 返回结构化结果

作者：集成版本
日期：2024
"""

import os
import sys
import time
import logging
from io import BytesIO

# import opencv as cv2
import cv2
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as transforms
from scipy.ndimage import maximum_filter
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler

# #调整工作路径
# os.chdir(os.path.abspath(os.path.dirname(__file__)))

# # 添加patchcore到路径
# sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'patchcore'))

# print("Working Directory set to:", os.getcwd())
import sys

# 把工作目录切到当前 py 文件所在文件夹（可选，保留你原来的行为）
os.chdir(os.path.abspath(os.path.dirname(__file__)))

# # 把 src/patchcore 加入 Python 搜索路径
# sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src', 'patchcore'))

sys.path.insert(0, os.path.join(os.path.dirname(__file__),  'patchcore'))

print("Working directory:", os.getcwd())

import patchcore as patchcore
import patchcore.common
import patchcore.patchcore_model
import patchcore.metrics
import patchcore.utils

LOGGER = logging.getLogger(__name__)


class SingleImageDataset:
    """单图数据集处理类"""
    
    def __init__(self, resize=256, imagesize=224):
        self.resize = resize
        self.imagesize = imagesize
        
        # ImageNet标准化参数
        self.transform_mean = [0.485, 0.456, 0.406]
        self.transform_std = [0.229, 0.224, 0.225]
        
        self.transform_img = transforms.Compose([
            transforms.Resize(resize),
            transforms.CenterCrop(imagesize),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.transform_mean, std=self.transform_std)
        ])
    
    def process_image(self, image_input):
        """
        处理图像输入
        
        参数:
            image_input: PIL.Image 或 bytes 或 str(文件路径)
        
        返回:
            image_tensor: [1, 3, 224, 224] tensor
            original_pil: PIL.Image 原图
        """
        # 转换为PIL Image
        if isinstance(image_input, bytes):
            original_pil = Image.open(BytesIO(image_input)).convert("RGB")
        elif isinstance(image_input, str):
            original_pil = Image.open(image_input).convert("RGB")
        elif isinstance(image_input, Image.Image):
            original_pil = image_input.convert("RGB")
        else:
            raise ValueError("Unsupported image input type")
        
        # 预处理
        image_tensor = self.transform_img(original_pil).unsqueeze(0)
        
        return image_tensor, original_pil


class TTT4ASThresholder:
    """TTT4AS自适应阈值处理器"""
    
    def __init__(
        self,
        percentile_threshold=99,
        neighborhood_size=3,
        svm_C=0.001
    ):
        self.percentile_threshold = percentile_threshold
        self.neighborhood_size = neighborhood_size
        self.svm_C = svm_C
        
        self.svm_classifier = None
        self.scaler = StandardScaler()
    
    def generate_pseudo_labels(self, anomaly_score_map):
        """生成伪标签"""
        H, W = anomaly_score_map.shape
        
        # 1. 提取局部极大值
        local_max = maximum_filter(anomaly_score_map, size=5)
        local_maxima = (anomaly_score_map == local_max)
        
        # 2. 计算百分位阈值
        percentile_value = np.percentile(
            anomaly_score_map.flatten(), 
            self.percentile_threshold
        )
        
        # 3. 筛选高分异常点
        easy_anomaly_mask = local_maxima & (anomaly_score_map > percentile_value)
        easy_anomaly_coords = np.argwhere(easy_anomaly_mask)
        
        # 4. 添加邻域困难样本
        hard_anomaly_coords = []
        for y, x in easy_anomaly_coords:
            for dy in range(-self.neighborhood_size, self.neighborhood_size + 1):
                for dx in range(-self.neighborhood_size, self.neighborhood_size + 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W:
                        if anomaly_score_map[ny, nx] > percentile_value * 0.8:
                            hard_anomaly_coords.append([ny, nx])
        
        hard_anomaly_coords = np.array(hard_anomaly_coords)
        if len(hard_anomaly_coords) > 0:
            hard_anomaly_coords = np.unique(hard_anomaly_coords, axis=0)
        
        # 5. 合并异常点
        if len(hard_anomaly_coords) > 0:
            all_anomaly_coords = np.vstack([easy_anomaly_coords, hard_anomaly_coords])
        else:
            all_anomaly_coords = easy_anomaly_coords
        
        all_anomaly_coords = np.unique(all_anomaly_coords, axis=0)
        
        # 6. 采样正常点
        low_threshold = np.percentile(anomaly_score_map.flatten(), 50)
        normal_mask = anomaly_score_map < low_threshold
        normal_coords = np.argwhere(normal_mask)
        
        n_normal_samples = min(len(all_anomaly_coords) * 2, len(normal_coords))
        if n_normal_samples > 0 and len(normal_coords) > 0:
            indices = np.random.choice(
                len(normal_coords), 
                size=n_normal_samples, 
                replace=False
            )
            sampled_normal_coords = normal_coords[indices]
        else:
            sampled_normal_coords = normal_coords
        
        # 7. 构建伪标签
        pseudo_coords = np.vstack([all_anomaly_coords, sampled_normal_coords])
        pseudo_labels = np.concatenate([
            np.ones(len(all_anomaly_coords)),
            -np.ones(len(sampled_normal_coords))
        ])
        
        return pseudo_labels, pseudo_coords
    
    def extract_features(self, anomaly_score_map, coords):
        """提取局部patch特征"""
        H, W = anomaly_score_map.shape
        patch_size = 7
        half_patch = patch_size // 2
        
        features = []
        for y, x in coords:
            y1 = max(0, y - half_patch)
            y2 = min(H, y + half_patch + 1)
            x1 = max(0, x - half_patch)
            x2 = min(W, x + half_patch + 1)
            
            patch = anomaly_score_map[y1:y2, x1:x2]
            
            feat = [
                patch.mean(),
                patch.std(),
                patch.max(),
                patch.min(),
                np.median(patch),
                anomaly_score_map[y, x],
                np.abs(np.gradient(patch)[0]).mean(),
                np.abs(np.gradient(patch)[1]).mean(),
            ]
            
            features.append(feat)
        
        return np.array(features)
    
    def train_svm(self, features, labels):
        """训练SVM"""
        features_scaled = self.scaler.fit_transform(features)
        
        self.svm_classifier = LinearSVC(
            C=self.svm_C,
            loss='hinge',
            max_iter=2000,
            random_state=42
        )
        
        self.svm_classifier.fit(features_scaled, labels)
    
    def predict_with_svm(self, anomaly_score_map):
        """使用SVM预测"""
        H, W = anomaly_score_map.shape
        
        all_coords = np.array([[y, x] for y in range(H) for x in range(W)])
        all_features = self.extract_features(anomaly_score_map, all_coords)
        all_features_scaled = self.scaler.transform(all_features)
        
        predictions = self.svm_classifier.predict(all_features_scaled)
        decision_scores = self.svm_classifier.decision_function(all_features_scaled)
        
        binary_mask = predictions.reshape(H, W)
        decision_scores = decision_scores.reshape(H, W)
        
        binary_mask = (binary_mask > 0).astype(np.uint8)
        
        return binary_mask, decision_scores
    
    def apply_adaptive_threshold(self, anomaly_score_map):
        """应用自适应阈值"""
        pseudo_labels, pseudo_coords = self.generate_pseudo_labels(anomaly_score_map)
        
        if len(pseudo_labels) < 10:
            LOGGER.warning("Too few pseudo labels, falling back to statistical")
            return self.apply_statistical_threshold(anomaly_score_map)
        
        features = self.extract_features(anomaly_score_map, pseudo_coords)
        self.train_svm(features, pseudo_labels)
        
        binary_mask, decision_scores = self.predict_with_svm(anomaly_score_map)
        
        anomaly_pixels = anomaly_score_map[binary_mask == 1]
        if len(anomaly_pixels) > 0:
            adaptive_threshold = anomaly_pixels.min()
        else:
            adaptive_threshold = anomaly_score_map.max()
        
        return binary_mask, adaptive_threshold, decision_scores
    
    def apply_statistical_threshold(self, anomaly_score_map, c=3):
        """应用统计阈值"""
        mean_score = anomaly_score_map.mean()
        std_score = anomaly_score_map.std()
        threshold = mean_score + c * std_score
        
        binary_mask = (anomaly_score_map > threshold).astype(np.uint8)
        
        return binary_mask, threshold, None
    
    def apply_optimal_threshold(self, anomaly_score_map):
        """应用最优阈值"""

        threshold = 1
        
        binary_mask = (anomaly_score_map > threshold).astype(np.uint8)
        
        return binary_mask, threshold, None


def load_patchcore_model(model_path, device=torch.device("cpu"), faiss_on_gpu=False, faiss_num_workers=8):
    """加载PatchCore模型"""
    LOGGER.info(f"Loading PatchCore model from: {model_path}")
    
    loaded_patchcores = []
    n_patchcores = len([x for x in os.listdir(model_path) if ".faiss" in x])
    
    if n_patchcores == 0:
        raise FileNotFoundError(f"No .faiss files found in {model_path}")
    
    if n_patchcores == 1:
        nn_method = patchcore.common.FaissNN(faiss_on_gpu, faiss_num_workers)
        patchcore_instance = patchcore.patchcore_model.PatchCore(device)
        patchcore_instance.load_from_path(
            load_path=model_path, 
            device=device, 
            nn_method=nn_method
        )
        loaded_patchcores.append(patchcore_instance)
    else:
        for i in range(n_patchcores):
            nn_method = patchcore.common.FaissNN(faiss_on_gpu, faiss_num_workers)
            patchcore_instance = patchcore.patchcore_model.PatchCore(device)
            patchcore_instance.load_from_path(
                load_path=model_path,
                device=device,
                nn_method=nn_method,
                prepend=f"Ensemble-{i + 1}-{n_patchcores}_",
            )
            loaded_patchcores.append(patchcore_instance)
    
    return loaded_patchcores


def predict_with_patchcore(patchcore_list, image_tensor, device=torch.device("cpu")):
    """PatchCore推理"""
    aggregator = {"scores": [], "segmentations": []}
    
    for patchcore_model in patchcore_list:
        scores, masks = patchcore_model._predict(image_tensor.to(device))
        aggregator["scores"].append(scores[0])
        aggregator["segmentations"].append(masks[0])
    
    scores = np.array(aggregator["scores"])
    
    if len(scores) > 1:
        min_scores = scores.min(axis=-1).reshape(-1, 1)
        max_scores = scores.max(axis=-1).reshape(-1, 1)
        scores = (scores - min_scores) / (max_scores - min_scores)
        final_score = np.mean(scores, axis=0)
    else:
        final_score = scores[0]
    
    segmentations = np.array(aggregator["segmentations"])
    
    if len(segmentations) > 1:
        min_scores = (
            segmentations.reshape(len(segmentations), -1)
            .min(axis=-1)
            .reshape(-1, 1, 1)
        )
        max_scores = (
            segmentations.reshape(len(segmentations), -1)
            .max(axis=-1)
            .reshape(-1, 1, 1)
        )
        segmentations = (segmentations - min_scores) / (max_scores - min_scores)
        final_segmentation = np.mean(segmentations, axis=0)
    else:
        final_segmentation = segmentations[0]
    
    return final_score, final_segmentation


def save_separated_images(
    original_pil,
    segmentation,
    binary_mask,
    output_dir,
    image_id
):
    """
    保存分离的图片到不同文件夹
    
    返回: dict 包含各图片的相对路径
    """
    # 确保输出目录存在
    os.makedirs(os.path.join(output_dir, 'original'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'heatmap'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'overlay'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'contours'), exist_ok=True)
    
    # 转换原图为numpy
    img_np = np.array(original_pil)
    
    # 调整segmentation和mask尺寸
    if segmentation.shape != img_np.shape[:2]:
        segmentation_resized = cv2.resize(
            segmentation, 
            (img_np.shape[1], img_np.shape[0]),
            interpolation=cv2.INTER_LINEAR
        )
        binary_mask_resized = cv2.resize(
            binary_mask.astype(np.uint8), 
            (img_np.shape[1], img_np.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )
    else:
        segmentation_resized = segmentation
        binary_mask_resized = binary_mask
    
    image_paths = {}
    
    # 1. 保存原图
    original_path = f'original/{image_id}_original.png'
    original_pil.save(os.path.join(output_dir, original_path))
    image_paths['original'] = original_path
    
    # 2. 保存热力图
    heatmap_path = f'heatmap/{image_id}_heatmap.png'
    import matplotlib.pyplot as plt
    plt.imsave(
        os.path.join(output_dir, heatmap_path),
        segmentation_resized,
        cmap='jet',
        vmin=0,
        vmax=1
    )
    image_paths['heatmap'] = heatmap_path
    
    # 3. 保存叠加图
    overlay_path = f'overlay/{image_id}_overlay.png'
    heatmap_colored = plt.cm.jet(segmentation_resized)[:, :, :3]
    heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
    overlay = cv2.addWeighted(img_np, 0.5, heatmap_colored, 0.5, 0)
    Image.fromarray(overlay).save(os.path.join(output_dir, overlay_path))
    image_paths['overlay'] = overlay_path
    
    # 4. 保存轮廓图
    contours_path = f'contours/{image_id}_contours.png'
    contour_img = img_np.copy()
    contours, _ = cv2.findContours(
        binary_mask_resized, 
        cv2.RETR_EXTERNAL, 
        cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(contour_img, contours, -1, (255, 0, 0), 3)
    Image.fromarray(contour_img).save(os.path.join(output_dir, contours_path))
    image_paths['contours'] = contours_path
    
    return image_paths


def run_inference(
    image_input,
    model_base_dir,
    subset,
    device=torch.device("cpu"),
    faiss_on_gpu=False,
    threshold_mode='adaptive',
    output_dir='inference_data/SAVE_heatmaps',
    image_id=None,
    gpu=0,
    ## faiss_on_gpu=True,
    percentile=99,
    svm_C=0.001,
    **kwargs
):
    import torch
    if device is None:
        device = torch.device("cpu")
        faiss_on_gpu = False
    """
    核心推理函数
    
    参数:
        image_input: 图像输入 (bytes/PIL.Image/filepath)
        model_base_dir: 模型根目录 (如 'inference_data/infer_model')
        subset: 数据集子集 (如 'bottle', 'cable')
        threshold_mode: 阈值模式 ('statistical', 'adaptive', 'optimal','both')
        output_dir: 输出目录
        image_id: 图像ID (用于命名)
        gpu: GPU设备ID
        faiss_on_gpu: 是否使用GPU加速FAISS
        percentile: TTT4AS百分位参数
        svm_C: SVM正则化系数
    
    返回:
        dict: {
            'anomaly_score': float,
            'threshold': float,
            'result': 'defect' or 'normal',
            'image_paths': {...},
            'statistics': {...},
            'processing_time': float,
            'threshold_mode': str
        }
    """
    start_time = time.time()
    
    # 生成image_id
    if image_id is None:
        image_id = f"img_{int(time.time())}"
    
    # 设置设备
    # device = patchcore.utils.set_torch_device([gpu])
    device = torch.device("cpu")
    # 1. 图像预处理
    dataset = SingleImageDataset()
    image_tensor, original_pil = dataset.process_image(image_input)
    
    # 2. 加载模型
    model_path = os.path.join(model_base_dir, subset)
    patchcore_list = load_patchcore_model(model_path, device=torch.device("cpu"), faiss_on_gpu=False)
    
    # 3. PatchCore推理
    anomaly_score, segmentation = predict_with_patchcore(
        patchcore_list, image_tensor, device
    )
    
    # 4. 应用阈值
    thresholder = TTT4ASThresholder(
        percentile_threshold=percentile,
        svm_C=svm_C
    )
    
    if threshold_mode == 'adaptive':
        binary_mask, threshold, _ = thresholder.apply_adaptive_threshold(segmentation)
    elif threshold_mode == 'statistical':
        binary_mask, threshold, _ = thresholder.apply_statistical_threshold(segmentation)
    elif threshold_mode == 'optimal':
        binary_mask, threshold, _ = thresholder.apply_optimal_threshold(segmentation)       
    else:  # both
        # 默认使用adaptive，也可以返回两种结果
        binary_mask, threshold, _ = thresholder.apply_adaptive_threshold(segmentation)
    
    # 5. 判断结果
    anomaly_ratio = binary_mask.sum() / binary_mask.size
    result = "defect" if anomaly_ratio > 0.005 else "normal"  # 0.5%阈值
    
    # 6. 保存图片
    image_paths = save_separated_images(
        original_pil,
        segmentation,
        binary_mask,
        output_dir,
        image_id
    )
    # 修复图片路径，添加顶层目录（张冬凯修改添加部分）
    base_dir = os.path.basename(output_dir)  # 获取 'SAVE_heatmaps'
    for key in image_paths:
        image_paths[key] = os.path.join(base_dir, image_paths[key])

    # 7. 计算统计信息
    contours, _ = cv2.findContours(
        binary_mask.astype(np.uint8), 
        cv2.RETR_EXTERNAL, 
        cv2.CHAIN_APPROX_SIMPLE
    )
    
    statistics = {
        'anomaly_pixels': int(binary_mask.sum()),
        'total_pixels': int(binary_mask.size),
        'anomaly_ratio': float(anomaly_ratio * 100),  # 百分比
        'num_regions': len(contours)
    }
    
    processing_time = time.time() - start_time
    
    # 8. 构建返回结果
    result_dict = {
        'anomaly_score': float(anomaly_score),
        'threshold': float(threshold),
        'result': result,
        'image_paths': image_paths,
        'statistics': statistics,
        'processing_time': processing_time,
        'threshold_mode': threshold_mode,
        'subset': subset
    }
    
    # 清理GPU缓存
    if "cuda" in str(device):
        torch.cuda.empty_cache()
    
    return result_dict


# 测试函数
if __name__ == "__main__":
    # 测试推理接口
    logging.basicConfig(level=logging.INFO)
    
    test_image = "test.png"  # 替换为实际路径
    
    result = run_inference(
        image_input=test_image,
        model_base_dir="inference_data/infer_model",
        subset="bottle",
        threshold_mode="adaptive",
        output_dir="inference_data/SAVE_heatmaps"
    )
    
    print("推理结果:")
    print(f"异常分数: {result['anomaly_score']:.4f}")
    print(f"阈值: {result['threshold']:.4f}")
    print(f"结果: {result['result']}")
    print(f"处理时间: {result['processing_time']:.2f}秒")
    print(f"图片路径: {result['image_paths']}")
    print(f"统计信息: {result['statistics']}")