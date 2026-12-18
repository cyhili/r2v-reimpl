"""
轮廓追踪模块
对应 IMGLIB.TrackChain / SmoothChain

Moore-Neighbor 边界追踪算法 - 提取二值图像中的轮廓线
支持边界线模式和中心线模式
"""

import numpy as np
import cv2
from typing import List, Tuple

Point = Tuple[float, float]


def trace_contours(binary: np.ndarray, mode: str = "external") -> List[List[Point]]:
    """
    轮廓追踪 - 对应 IMGLIB.TrackChain
    使用 OpenCV 的 findContours (Suzuki-Abe 算法)

    mode: "external" 仅外轮廓, "all" 所有轮廓(含内孔)
    返回: 轮廓点列表，每个轮廓是 [(x,y), ...] 列表
    """
    img = (binary > 0).astype(np.uint8)
    if mode == "external":
        contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    else:
        contours, _ = cv2.findContours(img, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    result = []
    for contour in contours:
        if len(contour) < 2:
            continue
        points = [(float(pt[0][0]), float(pt[0][1])) for pt in contour]
        result.append(points)
    return result


def trace_all_contours(binary: np.ndarray, min_length: int = 5) -> List[List[Point]]:
    """
    追踪所有轮廓并按层级组织 - 对应 R2V 的全图矢量化
    min_length: 过滤掉点数少于此值的短轮廓
    """
    img = (binary > 0).astype(np.uint8)
    contours, hierarchy = cv2.findContours(img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

    result = []
    for contour in contours:
        if len(contour) < min_length:
            continue
        points = [(float(pt[0][0]), float(pt[0][1])) for pt in contour]
        result.append(points)
    return result


def trace_skeleton_paths(skeleton: np.ndarray) -> List[List[Point]]:
    """
    追踪骨架线路径 - 用于中心线模式
    从细化的骨架图中提取连通路径

    算法:
    1. 找到端点(只有1个邻居)和交叉点(3+个邻居)
    2. 从端点开始沿骨架追踪路径
    3. 在交叉点处分割路径
    """
    img = (skeleton > 0).astype(np.uint8)
    h, w = img.shape

    def neighbors(y, x):
        nbrs = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and img[ny, nx] > 0:
                    nbrs.append((ny, nx))
        return nbrs

    endpoints = []
    junctions = []
    ys, xs = np.where(img > 0)
    for y, x in zip(ys, xs):
        n = neighbors(y, x)
        if len(n) == 1:
            endpoints.append((y, x))
        elif len(n) >= 3:
            junctions.append((y, x))

    start_points = endpoints if endpoints else list(zip(ys, xs))
    visited = set()
    paths = []

    for sy, sx in start_points:
        if (sy, sx) in visited:
            continue
        path = [(float(sx), float(sy))]
        visited.add((sy, sx))
        cy, cx = sy, sx

        while True:
            nbrs = [n for n in neighbors(cy, cx) if n not in visited]
            if not nbrs:
                break
            if (cy, cx) in junctions and len(path) > 1:
                break
            next_pt = nbrs[0]
            path.append((float(next_pt[1]), float(next_pt[0])))
            visited.add(next_pt)
            cy, cx = next_pt

        if len(path) >= 2:
            paths.append(path)

    for y in range(h):
        for x in range(w):
            if img[y, x] > 0 and (y, x) not in visited:
                path = [(float(x), float(y))]
                visited.add((y, x))
                cy, cx = y, x
                while True:
                    nbrs = [n for n in neighbors(cy, cx) if n not in visited]
                    if not nbrs:
                        break
                    next_pt = nbrs[0]
                    path.append((float(next_pt[1]), float(next_pt[0])))
                    visited.add(next_pt)
                    cy, cx = next_pt
                if len(path) >= 2:
                    paths.append(path)

    return paths