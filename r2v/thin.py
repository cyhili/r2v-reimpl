"""
骨架化/细线化模块
对应 IMGLIB.ImageThinning8

Zhang-Suen 细化算法 - 提取中心线
用于 R2V 的 "Center Line" 矢量化模式
"""

import numpy as np
import cv2


def zhang_suen_thinning(binary: np.ndarray) -> np.ndarray:
    """
    Zhang-Suen 细化算法
    输入: 二值图像 (前景=1, 背景=0)
    输出: 细化后的二值图像 (1像素宽骨架)

    使用查表法加速，确保不破坏连通性
    """
    img = (binary > 0).astype(np.uint8).copy()
    h, w = img.shape

    def _calc_ab(img_arr, y, x):
        p2 = img_arr[y - 1, x]
        p3 = img_arr[y - 1, x + 1]
        p4 = img_arr[y, x + 1]
        p5 = img_arr[y + 1, x + 1]
        p6 = img_arr[y + 1, x]
        p7 = img_arr[y + 1, x - 1]
        p8 = img_arr[y, x - 1]
        p9 = img_arr[y - 1, x - 1]

        a = (p2 == 0 and p3 == 1) + (p3 == 0 and p4 == 1) + \
            (p4 == 0 and p5 == 1) + (p5 == 0 and p6 == 1) + \
            (p6 == 0 and p7 == 1) + (p7 == 0 and p8 == 1) + \
            (p8 == 0 and p9 == 1) + (p9 == 0 and p2 == 1)
        b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
        return a, b, p2, p3, p4, p5, p6, p7, p8, p9

    changed = True
    while changed:
        changed = False

        # Sub-iteration 1
        to_remove = []
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                if img[y, x] != 1:
                    continue
                a, b, p2, p3, p4, p5, p6, p7, p8, p9 = _calc_ab(img, y, x)
                if a != 1 or b < 2 or b > 6:
                    continue
                if p2 * p4 * p6 == 0 and p4 * p6 * p8 == 0:
                    to_remove.append((y, x))
        if to_remove:
            for y, x in to_remove:
                img[y, x] = 0
            changed = True

        # Sub-iteration 2
        to_remove = []
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                if img[y, x] != 1:
                    continue
                a, b, p2, p3, p4, p5, p6, p7, p8, p9 = _calc_ab(img, y, x)
                if a != 1 or b < 2 or b > 6:
                    continue
                if p2 * p4 * p8 == 0 and p2 * p6 * p8 == 0:
                    to_remove.append((y, x))
        if to_remove:
            for y, x in to_remove:
                img[y, x] = 0
            changed = True

    return img


def thinning_fast(binary: np.ndarray) -> np.ndarray:
    """
    使用 OpenCV 形态学细化的快速版本
    优先使用 cv2.ximgproc.thinning (Zhang-Suen)
    回退到纯 Python 实现
    """
    try:
        if hasattr(cv2, 'ximgproc'):
            img = (binary > 0).astype(np.uint8) * 255
            result = cv2.ximgproc.thinning(
                img, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN
            )
            return (result > 0).astype(np.uint8)
    except (ImportError, AttributeError, cv2.error):
        pass
    return zhang_suen_thinning(binary)