"""
矢量化后处理模块
对应 IMGLIB/IMGLIB 的:
  - GeneralizePoints (Douglas-Peucker 点简化)
  - RemoveRedundentPoints (去冗余点)
  - SmoothChain / LineSmooth (线平滑, tolerance=1.0)
  - LineSnap (端点吸附, tolerance=2.0)
  - LineDelete (短线过滤, min_length=10)
  - BSpline (B样条曲线拟合)
"""

import numpy as np
import cv2
from typing import List, Tuple, Optional

Point = Tuple[float, float]


def _segment_max_distance(pts: np.ndarray, start: int, end: int):
    """返回线段 [start, end] 上偏离最远的点 (d_max, idx_max)。

    距离计算逻辑与原递归实现逐字节一致，保证简化后的点集完全相同。
    """
    p1 = pts[start]
    p2 = pts[end]
    d_max = 0.0
    idx_max = start
    seg_len = np.linalg.norm(p2 - p1)
    if seg_len < 1e-10:
        for i in range(start + 1, end):
            d = np.linalg.norm(pts[i] - p1)
            if d > d_max:
                d_max = d
                idx_max = i
    else:
        seg_vec = p2 - p1
        for i in range(start + 1, end):
            point_vec = p1 - pts[i]
            d = abs(seg_vec[0] * point_vec[1] - seg_vec[1] * point_vec[0]) / seg_len
            if d > d_max:
                d_max = d
                idx_max = i
    return d_max, idx_max


def douglas_peucker(points: List[Point], epsilon: float = 2.0) -> List[Point]:
    """
    Douglas-Peucker 点简化 - 对应 IMGLIB.GeneralizePoints
    保留关键拐点，去除共线冗余点

    epsilon: 简化容差(像素)，越大越简化

    采用基于栈的迭代实现，替代原递归版本。原递归实现的递归深度
    在最坏情况下约等于"被保留的点数"，遇到复杂工程图纸中单条上千点的
    轮廓时会触发 RecursionError，导致整条矢量化管线（CLI 与 GUI）崩溃。
    迭代实现的简化结果与递归版本完全一致。
    """
    if len(points) < 3:
        return list(points)

    pts = np.array(points, dtype=np.float32)
    epsilon = float(epsilon)
    n = len(pts)

    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True

    stack = [(0, n - 1)]
    while stack:
        start, end = stack.pop()
        if end - start < 2:
            continue
        d_max, idx_max = _segment_max_distance(pts, start, end)
        if d_max > epsilon:
            keep[idx_max] = True
            stack.append((start, idx_max))
            stack.append((idx_max, end))

    return [points[i] for i in range(n) if keep[i]]


def remove_redundant_points(points: List[Point], min_dist: float = 1.0) -> List[Point]:
    """
    去冗余点 - 对应 IMGLIB.RemoveRedundentPoints
    移除距离过近的连续点
    """
    if len(points) < 2:
        return list(points)
    result = [points[0]]
    for pt in points[1:]:
        dx = pt[0] - result[-1][0]
        dy = pt[1] - result[-1][1]
        if np.sqrt(dx * dx + dy * dy) >= min_dist:
            result.append(pt)
    if len(result) >= 2 and result[0] == result[-1]:
        result.pop()
    return result


def smooth_line(points: List[Point], tolerance: float = 1.0,
                 iterations: int = 1) -> List[Point]:
    """
    线平滑 - 对应 IMGLIB.SmoothChain / R2V "LineSmooth 1.0"
    使用移动平均平滑

    tolerance: 平滑容差(对应 R2V 的 1.0)
    """
    if len(points) < 3:
        return list(points)

    result = list(points)
    for _ in range(iterations):
        smoothed = [result[0]]
        for i in range(1, len(result) - 1):
            avg_x = (result[i - 1][0] + result[i][0] + result[i + 1][0]) / 3.0
            avg_y = (result[i - 1][1] + result[i][1] + result[i + 1][1]) / 3.0
            dx = avg_x - result[i][0]
            dy = avg_y - result[i][1]
            if np.sqrt(dx * dx + dy * dy) <= tolerance * 2:
                smoothed.append((avg_x, avg_y))
            else:
                smoothed.append(result[i])
        smoothed.append(result[-1])
        result = smoothed
    return result


def snap_lines(lines: List[List[Point]], tolerance: float = 2.0) -> List[List[Point]]:
    """
    端点吸附 - 对应 R2V "LineSnap 2.0"
    将距离小于 tolerance 的线端点吸附到一起

    tolerance: 吸附距离(像素，对应 R2V 的 2.0)
    """
    if len(lines) < 2:
        return lines

    result = [list(line) for line in lines]
    n = len(result)

    for i in range(n):
        if len(result[i]) < 2:
            continue
        for j in range(i + 1, n):
            if len(result[j]) < 2:
                continue
            for end_i in (0, -1):
                for end_j in (0, -1):
                    dx = result[i][end_i][0] - result[j][end_j][0]
                    dy = result[i][end_i][1] - result[j][end_j][1]
                    dist = np.sqrt(dx * dx + dy * dy)
                    if 0 < dist <= tolerance:
                        mid_x = (result[i][end_i][0] + result[j][end_j][0]) / 2.0
                        mid_y = (result[i][end_i][1] + result[j][end_j][1]) / 2.0
                        result[i][end_i] = (mid_x, mid_y)
                        result[j][end_j] = (mid_x, mid_y)

    return result


def filter_short_lines(lines: List[List[Point]], min_length: float = 10.0) -> List[List[Point]]:
    """
    短线过滤 - 对应 R2V "LineDelete 0 10"
    移除总长度小于 min_length 的线

    min_length: 最小线长(像素，对应 R2V 的 10)
    """
    result = []
    for line in lines:
        if len(line) < 2:
            continue
        total_len = 0.0
        for i in range(1, len(line)):
            dx = line[i][0] - line[i - 1][0]
            dy = line[i][1] - line[i - 1][1]
            total_len += np.sqrt(dx * dx + dy * dy)
        if total_len >= min_length:
            result.append(line)
    return result


def fit_bspline(points: List[Point], degree: int = 3,
                n_control: int = 10) -> List[Point]:
    """
    B样条曲线拟合 - 对应 R2V "BSpline" / "BSpline 2"
    用 B样条逼近原始点序列，减少点数并平滑曲线

    degree: 样条阶数
    n_control: 控制点数
    """
    if len(points) < 4:
        return list(points)

    pts = np.array(points, dtype=np.float32)
    n = len(pts)

    if n_control >= n:
        n_control = max(4, n // 2)

    t = np.linspace(0, 1, n)
    t_ctrl = np.linspace(0, 1, n_control)

    basis = np.zeros((n, n_control), dtype=np.float32)
    for i in range(n):
        for j in range(n_control):
            d = np.abs(t[i] - t_ctrl[j])
            basis[i, j] = np.exp(-d * d * n_control * 2)

    row_sums = basis.sum(axis=1, keepdims=True)
    basis = basis / np.where(row_sums > 0, row_sums, 1.0)

    try:
        control_pts, _, _, _ = np.linalg.lstsq(basis, pts, rcond=None)
    except np.linalg.LinAlgError:
        return list(points)

    n_output = max(n // 2, n_control)
    t_output = np.linspace(0, 1, n_output)
    basis_out = np.zeros((n_output, n_control), dtype=np.float32)
    for i in range(n_output):
        for j in range(n_control):
            d = np.abs(t_output[i] - t_ctrl[j])
            basis_out[i, j] = np.exp(-d * d * n_control * 2)
    row_sums = basis_out.sum(axis=1, keepdims=True)
    basis_out = basis_out / np.where(row_sums > 0, row_sums, 1.0)

    fitted = basis_out @ control_pts
    return [(float(p[0]), float(p[1])) for p in fitted]


def vectorize_contours(contours: List[List[Point]],
                       simplify_epsilon: float = 2.0,
                       smooth_tolerance: float = 1.0,
                       min_line_length: float = 10.0,
                       snap_tolerance: float = 2.0,
                       enable_smooth: bool = True,
                       enable_snap: bool = True,
                       enable_filter: bool = True) -> List[List[Point]]:
    """
    完整矢量化后处理管线
    1. Douglas-Peucker 点简化 (GeneralizePoints)
    2. 去冗余点 (RemoveRedundentPoints)
    3. 线平滑 (SmoothChain / LineSmooth)
    4. 端点吸附 (LineSnap)
    5. 短线过滤 (LineDelete)
    """
    result = []
    for contour in contours:
        simplified = douglas_peucker(contour, epsilon=simplify_epsilon)
        cleaned = remove_redundant_points(simplified, min_dist=1.0)
        if len(cleaned) >= 2:
            result.append(cleaned)

    if enable_smooth:
        result = [smooth_line(line, tolerance=smooth_tolerance) for line in result]

    if enable_snap:
        result = snap_lines(result, tolerance=snap_tolerance)

    if enable_filter:
        result = filter_short_lines(result, min_length=min_line_length)

    return result