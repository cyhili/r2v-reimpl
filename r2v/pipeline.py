"""
管线编排模块
复现 R2V 的完整工作流: 图片灰度 → 自动矢量化 → CAD图形 → 边界线 → 输出DXF

对应 R2V 的 Vector/Auto Vectorize 命令
参数基于逆向分析:
  - ImageSmooth Average (3x3 均值平滑)
  - ImageSetThresh 0 150 (阈值默认150)
  - ImageDespeckle (去噪)
  - LineSmooth 1.0 (线平滑容差1.0)
  - LineSnap 2.0 (端点吸附2.0)
  - LineDelete 0 10 (短线过滤10像素)
"""

import numpy as np
import time
from typing import List, Tuple, Optional, Callable
from dataclasses import dataclass, field

from .image_io import load_image, to_grayscale, get_image_info
from .preprocess import (
    smooth_average, smooth_median, smooth_gaussian,
    threshold_binary, threshold_otsu, threshold_adaptive,
    remove_noise, despeckle, remove_background, edge_detect, invert,
    contrast_stretch,
)
from .thin import zhang_suen_thinning, thinning_fast
from .trace import trace_contours, trace_all_contours, trace_skeleton_paths
from .vectorize import vectorize_contours, douglas_peucker, smooth_line, snap_lines, filter_short_lines
from .dxf_writer import write_dxf, read_dxf

Point = Tuple[float, float]


class PipelineCancelled(Exception):
    """管线被用户取消时抛出，由 worker 捕获后放弃结果。"""
    pass


@dataclass
class VectorizeParams:
    """矢量化参数 - 基于 R2V 逆向分析的默认值"""
    line_mode: str = "boundary"  # "boundary" 边界线, "center" 中心线
    threshold: int = 150  # ImageSetThresh 默认值
    threshold_method: str = "fixed"  # "fixed", "otsu", "adaptive"
    smooth_method: str = "average"  # "average", "median", "gaussian"
    smooth_kernel: int = 3  # 平滑核大小
    despeckle_min_area: int = 10  # 去噪最小连通区域
    remove_isolated: bool = True  # 去孤立点
    bg_removal: bool = False  # 背景去除
    bg_border_width: int = 25  # ImageRemoveBackground 25

    enable_contrast_stretch: bool = True  # 自动对比度拉伸
    contrast_max_threshold: int = 220  # 灰度最大值低于此值时启用拉伸

    simplify_epsilon: float = 2.0  # Douglas-Peucker 简化容差
    smooth_tolerance: float = 1.0  # LineSmooth 1.0
    snap_tolerance: float = 2.0  # LineSnap 2.0
    min_line_length: float = 10.0  # LineDelete 0 10
    enable_smooth: bool = True
    enable_snap: bool = True
    enable_filter: bool = True

    dxf_layer: str = "0"
    dxf_color: int = 3  # 绿色 (R2V默认)


@dataclass
class PipelineResult:
    """管线执行结果"""
    polylines: List[List[Point]] = field(default_factory=list)
    image_info: dict = field(default_factory=dict)
    binary_shape: Tuple[int, int] = (0, 0)
    n_contours: int = 0
    n_polylines: int = 0
    total_points: int = 0
    timing: dict = field(default_factory=dict)
    intermediate: dict = field(default_factory=dict)


def _run_pipeline_from_array(img: np.ndarray,
                             params: Optional[VectorizeParams] = None,
                             save_intermediate: bool = False,
                             cancel_check: Optional[Callable[[], bool]] = None) -> PipelineResult:
    """
    从已加载的 numpy 数组执行矢量化管线 (步骤 2~9)

    前置条件: img 为 uint8 数组, 形状 (H,W) 或 (H,W,3)

    cancel_check: 可选的可调用对象，返回 True 时立即放弃并抛出
        PipelineCancelled（用于后台线程的"可取消"语义）。
    """
    def _check_cancel():
        if cancel_check is not None and cancel_check():
            raise PipelineCancelled()

    if params is None:
        params = VectorizeParams()

    result = PipelineResult()
    t0 = time.perf_counter()

    result.image_info = get_image_info(img)
    result.timing["load"] = 0.0

    # Step 2: 转灰度
    t1 = time.perf_counter()
    gray = to_grayscale(img)
    result.timing["grayscale"] = time.perf_counter() - t1

    # Step 2.5: 对比度拉伸 (自动检测偏暗/低对比度图像)
    if params.enable_contrast_stretch:
        gray_max = int(np.percentile(gray, 99.5))
        if gray_max < params.contrast_max_threshold:
            t1b = time.perf_counter()
            gray = contrast_stretch(gray)
            result.timing["contrast_stretch"] = time.perf_counter() - t1b
        else:
            result.timing["contrast_stretch"] = 0.0
    else:
        result.timing["contrast_stretch"] = 0.0

    # Step 3: 图像平滑
    t2 = time.perf_counter()
    if params.smooth_method == "average":
        smoothed = smooth_average(gray, params.smooth_kernel)
    elif params.smooth_method == "median":
        smoothed = smooth_median(gray, params.smooth_kernel)
    elif params.smooth_method == "gaussian":
        smoothed = smooth_gaussian(gray, sigma=params.smooth_kernel / 3.0)
    else:
        smoothed = gray
    result.timing["smooth"] = time.perf_counter() - t2

    # Step 4: 背景去除 (可选)
    if params.bg_removal:
        t3 = time.perf_counter()
        smoothed = remove_background(smoothed, params.bg_border_width)
        result.timing["bg_removal"] = time.perf_counter() - t3

    # Step 5: 阈值化
    t4 = time.perf_counter()
    if params.threshold_method == "otsu":
        binary = threshold_otsu(smoothed)
    elif params.threshold_method == "adaptive":
        binary = threshold_adaptive(smoothed)
    else:
        binary = threshold_binary(smoothed, params.threshold)
    result.timing["threshold"] = time.perf_counter() - t4

    # Step 6: 去噪
    t5 = time.perf_counter()
    binary = despeckle(binary, params.despeckle_min_area)
    if params.remove_isolated:
        binary = remove_noise(binary, min_neighbors=2)
    result.timing["denoise"] = time.perf_counter() - t5
    result.binary_shape = binary.shape
    _check_cancel()

    # Step 7: 骨架化 (中心线模式)
    t6 = time.perf_counter()
    if params.line_mode == "center":
        skeleton = thinning_fast(binary)
        result.timing["thinning"] = time.perf_counter() - t6
        if save_intermediate:
            result.intermediate["skeleton"] = skeleton
    else:
        result.timing["thinning"] = 0.0
    _check_cancel()

    # Step 8: 轮廓追踪
    t7 = time.perf_counter()
    if params.line_mode == "center":
        contours = trace_skeleton_paths(skeleton)
    else:
        contours = trace_all_contours(binary, min_length=3)
    result.n_contours = len(contours)
    result.timing["trace"] = time.perf_counter() - t7
    _check_cancel()

    # Step 9: 矢量化后处理
    t8 = time.perf_counter()
    polylines = vectorize_contours(
        contours,
        simplify_epsilon=params.simplify_epsilon,
        smooth_tolerance=params.smooth_tolerance,
        min_line_length=params.min_line_length,
        snap_tolerance=params.snap_tolerance,
        enable_smooth=params.enable_smooth,
        enable_snap=params.enable_snap,
        enable_filter=params.enable_filter,
    )
    result.timing["vectorize"] = time.perf_counter() - t8

    result.polylines = polylines
    result.n_polylines = len(polylines)
    result.total_points = sum(len(p) for p in polylines)
    result.timing["total"] = time.perf_counter() - t0

    if save_intermediate:
        result.intermediate["gray"] = gray
        result.intermediate["smoothed"] = smoothed
        result.intermediate["binary"] = binary

    return result


def run_pipeline(image_path: str, params: Optional[VectorizeParams] = None,
                 save_intermediate: bool = False,
                 cancel_check: Optional[Callable[[], bool]] = None) -> PipelineResult:
    """
    执行完整矢量化管线

    步骤:
    1. 加载图像
    2. 转灰度
    2.5. 对比度拉伸 (自动检测偏暗图像)
    3. 图像平滑 (ImageSmooth)
    4. 背景去除 (可选, ImageRemoveBackground)
    5. 阈值化 (ImageSetThresh)
    6. 去噪 (ImageDespeckle + ImageRmSinglePix8)
    7. 骨架化 (可选, 中心线模式 ImageThinning8)
    8. 轮廓追踪 (TrackChain)
    9. 矢量化后处理 (GeneralizePoints + LineSmooth + LineSnap + LineDelete)
    """
    if params is None:
        params = VectorizeParams()

    t0 = time.perf_counter()
    img = load_image(image_path)
    load_time = time.perf_counter() - t0

    result = _run_pipeline_from_array(img, params, save_intermediate, cancel_check)
    result.timing["load"] = load_time
    return result


def run_pipeline_array(img: np.ndarray, params: Optional[VectorizeParams] = None,
                       save_intermediate: bool = False,
                       cancel_check: Optional[Callable[[], bool]] = None) -> PipelineResult:
    """
    从内存数组执行矢量化管线

    前置条件: img 为 uint8 numpy 数组, 形状 (H,W) 灰度 或 (H,W,3) BGR
    异常透传: 图像处理过程中的异常直接向上抛出

    cancel_check: 见 _run_pipeline_from_array。
    """
    return _run_pipeline_from_array(img, params, save_intermediate, cancel_check)


def export_dxf(result: PipelineResult, output_path: str,
               params: Optional[VectorizeParams] = None,
               roi_offset: Optional[Tuple[int, int]] = None,
               full_image_size: Optional[Tuple[int, int]] = None) -> None:
    """将管线结果导出为 DXF 文件

    图像坐标系 Y 轴向下（原点左上角），DXF 坐标系 Y 轴向上（原点左下角）。

    全图模式 (roi_offset=None, full_image_size=None):
        y_dxf = h_sub - y_sub  (h_sub 为子图高度)
    区域模式 (roi_offset=(x0,y0), full_image_size=(W_orig,H_orig)):
        x_dxf = x0 + x_sub
        y_dxf = H_orig - (y0 + y_sub)
    """
    if params is None:
        params = VectorizeParams()
    h_sub, w_sub = result.binary_shape

    if roi_offset is not None and full_image_size is not None:
        x0, y0 = roi_offset
        W_orig, H_orig = full_image_size
        mapped_polylines = [
            [(x0 + x, H_orig - (y0 + y)) for x, y in polyline]
            for polyline in result.polylines
        ]
        ext_w, ext_h = float(W_orig), float(H_orig)
    else:
        mapped_polylines = [
            [(x, h_sub - y) for x, y in polyline]
            for polyline in result.polylines
        ]
        ext_w, ext_h = float(w_sub), float(h_sub)

    write_dxf(
        output_path, mapped_polylines,
        layer=params.dxf_layer, color=params.dxf_color,
        ext_min=(0.0, 0.0), ext_max=(ext_w, ext_h),
        closed=(params.line_mode == "boundary"),
    )


def vectorize(image_path: str, output_path: str,
              params: Optional[VectorizeParams] = None) -> PipelineResult:
    """
    一键矢量化: 加载图像 → 矢量化 → 输出DXF
    对应 R2V 的 Vector/Auto Vectorize → File/Export Vector → DXF
    """
    result = run_pipeline(image_path, params)
    export_dxf(result, output_path, params)
    return result