#!/usr/bin/env python
"""
R2V 核心算法 Python 复现 - CLI 入口
用法:
  python main.py input.jpg output.dxf
  python main.py input.jpg output.dxf --mode center --thresh otsu
  python main.py input.jpg output.dxf --mode boundary --thresh 150 --no-smooth
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from r2v.pipeline import vectorize, run_pipeline, export_dxf, VectorizeParams


def main():
    parser = argparse.ArgumentParser(
        description="R2V 核心算法复现 - 光栅图像转矢量DXF"
    )
    parser.add_argument("input", help="输入图像路径 (TIFF/BMP/JPEG/PNG)")
    parser.add_argument("output", help="输出 DXF 文件路径")

    parser.add_argument("--mode", choices=["boundary", "center"], default="boundary",
                        help="矢量化模式: boundary=边界线, center=中心线 (默认: boundary)")
    parser.add_argument("--thresh", default="150",
                        help="阈值: fixed数值(如150), otsu, adaptive (默认: 150)")
    parser.add_argument("--smooth", choices=["average", "median", "gaussian", "none"],
                        default="average", help="平滑方法 (默认: average)")
    parser.add_argument("--kernel", type=int, default=3, help="平滑核大小 (默认: 3)")

    parser.add_argument("--epsilon", type=float, default=2.0,
                        help="Douglas-Peucker 简化容差 (默认: 2.0)")
    parser.add_argument("--smooth-tol", type=float, default=1.0,
                        help="线平滑容差 (默认: 1.0)")
    parser.add_argument("--snap-tol", type=float, default=2.0,
                        help="端点吸附容差 (默认: 2.0)")
    parser.add_argument("--min-len", type=float, default=10.0,
                        help="最小线长度 (默认: 10.0)")

    parser.add_argument("--no-smooth", action="store_true", help="禁用线平滑")
    parser.add_argument("--no-snap", action="store_true", help="禁用端点吸附")
    parser.add_argument("--no-filter", action="store_true", help="禁用短线过滤")
    parser.add_argument("--bg-removal", action="store_true", help="启用背景去除")

    parser.add_argument("--layer", default="0", help="DXF 图层名 (默认: 0)")
    parser.add_argument("--color", type=int, default=3, help="DXF 颜色号 (默认: 3=绿色)")

    args = parser.parse_args()

    thresh_method = "fixed"
    thresh_val = 150
    if args.thresh == "otsu":
        thresh_method = "otsu"
    elif args.thresh == "adaptive":
        thresh_method = "adaptive"
    else:
        try:
            thresh_val = int(args.thresh)
        except ValueError:
            print(f"错误: 无效的阈值参数: {args.thresh}")
            sys.exit(1)

    params = VectorizeParams(
        line_mode=args.mode,
        threshold=thresh_val,
        threshold_method=thresh_method,
        smooth_method=args.smooth if args.smooth != "none" else "none",
        smooth_kernel=args.kernel,
        simplify_epsilon=args.epsilon,
        smooth_tolerance=args.smooth_tol,
        snap_tolerance=args.snap_tol,
        min_line_length=args.min_len,
        enable_smooth=not args.no_smooth,
        enable_snap=not args.no_snap,
        enable_filter=not args.no_filter,
        bg_removal=args.bg_removal,
        dxf_layer=args.layer,
        dxf_color=args.color,
    )

    print(f"输入: {args.input}")
    print(f"输出: {args.output}")
    print(f"模式: {params.line_mode} | 阈值: {params.threshold_method}({params.threshold}) | 平滑: {params.smooth_method}")
    print()

    result = vectorize(args.input, args.output, params)

    print(f"图像: {result.image_info['width']}x{result.image_info['height']} ({result.image_info['channels']}通道)")
    print(f"轮廓: {result.n_contours} → 矢量线: {result.n_polylines} ({result.total_points}点)")
    print(f"耗时: {result.timing['total']:.3f}s")
    for step, t in result.timing.items():
        if step != "total" and t > 0.001:
            print(f"  {step}: {t:.3f}s")
    print(f"\nDXF 已保存: {args.output}")


if __name__ == "__main__":
    main()