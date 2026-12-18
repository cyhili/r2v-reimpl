"""
图像预处理模块
对应 R2V/IMGLIB 的:
  - ImageSmooth (均值平滑)
  - ImageSetThresh / ThresholdImage8ToBinary (阈值化)
  - ImageRmSinglePix8 / ImageDespeckle (去噪)
  - ImageRemoveBackground (背景去除)
  - ImageEdge (边缘检测)
  - MedianFilterInPlace (中值滤波)
"""

import numpy as np
import cv2


def smooth_average(img: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    均值平滑 - 对应 IMGLIB.ImageSmooth / R2V "ImageSmooth Average"
    使用归一化卷积核进行均值滤波
    """
    return cv2.blur(img, (kernel_size, kernel_size))


def smooth_median(img: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    中值滤波 - 对应 IMGLIB.MedianFilterInPlace
    有效去除椒盐噪声
    """
    return cv2.medianBlur(img, kernel_size)


def smooth_gaussian(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """高斯平滑 - 通用图像平滑"""
    ksize = int(sigma * 6) | 1
    return cv2.GaussianBlur(img, (ksize, ksize), sigma)


def threshold_binary(img: np.ndarray, thresh: int = 150,
                     max_val: int = 255) -> np.ndarray:
    """
    二值化 - 对应 IMGLIB.ThresholdImage8ToBinary / R2V "ImageSetThresh 0 150"
    像素值 > thresh → max_val, 否则 → 0
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(img, thresh, max_val, cv2.THRESH_BINARY)
    return binary


def threshold_otsu(img: np.ndarray) -> np.ndarray:
    """
    Otsu自动阈值 - 对应 IMGLIB.GetOptimalThresh
    自动计算最优阈值
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def threshold_adaptive(img: np.ndarray, block_size: int = 31,
                       c: int = 5) -> np.ndarray:
    """自适应阈值 - 适用于光照不均的图像"""
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(
        img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, block_size, c
    )


def remove_noise(img: np.ndarray, min_neighbors: int = 2) -> np.ndarray:
    """
    去孤立点 - 对应 IMGLIB.ImageRmSinglePix8 / R2V "ImageDespeckle"
    移除邻域中白色像素数不足 min_neighbors 的孤立白点
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    binary = (img > 127).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    kernel[1, 1] = 0
    neighbor_count = cv2.filter2D(binary, -1, kernel)
    mask = neighbor_count >= min_neighbors
    result = np.where(mask & (binary > 0), 255, 0).astype(np.uint8)
    return result


def despeckle(img: np.ndarray, max_area: int = 10) -> np.ndarray:
    """
    去噪 - 对应 R2V "ImageDespeckle"
    移除面积小于 max_area 的连通区域
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    binary = (img > 127).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    result = np.zeros_like(binary)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= max_area:
            result[labels == i] = 1
    return (result * 255).astype(np.uint8)


def remove_background(img: np.ndarray, border_width: int = 25) -> np.ndarray:
    """
    背景去除 - 对应 IMGLIB.BackCorrect / R2V "ImageRemoveBackground 25"
    用图像边缘的均值作为背景，从图像中减去
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape
    border_pixels = np.concatenate([
        img[:border_width, :].ravel(),
        img[-border_width:, :].ravel(),
        img[:, :border_width].ravel(),
        img[:, -border_width:].ravel(),
    ])
    bg_value = int(np.median(border_pixels))
    result = np.clip(img.astype(np.int32) - bg_value, 0, 255).astype(np.uint8)
    return result


def edge_detect(img: np.ndarray, method: str = "gradient") -> np.ndarray:
    """
    边缘检测 - 对应 IMGLIB.ImageEdge / R2V "ImageEdge gradient"
    method: "gradient" (Sobel), "canny"
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if method == "canny":
        return cv2.Canny(img, 50, 150)
    else:
        grad_x = cv2.Sobel(img, cv2.CV_16S, 1, 0, ksize=3)
        grad_y = cv2.Sobel(img, cv2.CV_16S, 0, 1, ksize=3)
        abs_x = cv2.convertScaleAbs(grad_x)
        abs_y = cv2.convertScaleAbs(grad_y)
        edge = cv2.addWeighted(abs_x, 0.5, abs_y, 0.5, 0)
        return edge


def contrast_stretch(img: np.ndarray, low_pct: float = 0.5,
                     high_pct: float = 99.5) -> np.ndarray:
    """
    对比度拉伸（线性Min-Max拉伸）
    将灰度范围线性映射到 [0, 255]，适用于偏暗/偏亮/低对比度图像

    Args:
        img: 输入灰度图像
        low_pct: 低端百分位（忽略极少数暗点噪声），默认0.5%
        high_pct: 高端百分位（忽略极少数亮点噪声），默认99.5%
    """
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gmin = float(np.percentile(img, low_pct))
    gmax = float(np.percentile(img, high_pct))
    if gmax - gmin < 1:
        return img
    result = ((img.astype(np.float32) - gmin) / (gmax - gmin) * 255.0)
    return np.clip(result, 0, 255).astype(np.uint8)


def invert(img: np.ndarray) -> np.ndarray:
    """反色 - 对应 IMGLIB.NegateImage"""
    return cv2.bitwise_not(img)