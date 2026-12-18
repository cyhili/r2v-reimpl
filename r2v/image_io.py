"""图像加载模块 - 对应 R2V 的 File/Open Image"""

import numpy as np
import cv2
from pathlib import Path


def load_image(path: str) -> np.ndarray:
    """
    加载图像文件，返回灰度或彩色 numpy 数组

    支持: TIFF, BMP, JPEG, PNG (对应 R2V 支持的格式)
    返回: 8位灰度 (H, W) 或 24位彩色 (H, W, 3) 的 uint8 数组
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"图像文件不存在: {path}")

    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"无法解码图像: {path}")

    if len(img.shape) == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif img.shape[2] == 3:
            pass
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """彩色转灰度 - 对应 R2V 的 ImageConvert (24bit -> 8bit gray)"""
    if len(img.shape) == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def get_image_info(img: np.ndarray) -> dict:
    """返回图像信息 - 对应 R2V 的 SizeImage8/SizeImage1"""
    h, w = img.shape[:2]
    channels = 1 if len(img.shape) == 2 else img.shape[2]
    return {
        "width": w,
        "height": h,
        "channels": channels,
        "dtype": str(img.dtype),
        "min": int(img.min()),
        "max": int(img.max()),
    }