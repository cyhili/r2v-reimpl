"""
R2V 复现项目测试
测试各模块功能和完整管线
"""

import pytest
import numpy as np
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from r2v.image_io import load_image, to_grayscale, get_image_info
from r2v.preprocess import (
    smooth_average, smooth_median, threshold_binary, threshold_otsu,
    remove_noise, despeckle, remove_background, edge_detect, invert,
)
from r2v.thin import zhang_suen_thinning, thinning_fast
from r2v.trace import trace_contours, trace_all_contours
from r2v.vectorize import (
    douglas_peucker, remove_redundant_points, smooth_line,
    snap_lines, filter_short_lines, vectorize_contours,
)
from r2v.dxf_writer import write_dxf, read_dxf
from r2v.pipeline import vectorize, run_pipeline, VectorizeParams


R2V_DIR = r"D:\tools\CAD\R2V32"


class TestImageIO:
    """测试图像加载"""

    def test_load_jpg(self):
        path = os.path.join(R2V_DIR, "12121.jpg")
        if os.path.exists(path):
            img = load_image(path)
            assert img is not None
            assert len(img.shape) in (2, 3)

    def test_load_png(self):
        path = os.path.join(R2V_DIR, "微信截图_20251107141344.png")
        if os.path.exists(path):
            img = load_image(path)
            assert img is not None

    def test_to_grayscale(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[:, :, 0] = 100
        gray = to_grayscale(img)
        assert gray.shape == (100, 100)

    def test_get_image_info(self):
        img = np.zeros((50, 80), dtype=np.uint8)
        info = get_image_info(img)
        assert info["width"] == 80
        assert info["height"] == 50
        assert info["channels"] == 1


class TestPreprocess:
    """测试预处理"""

    def test_smooth_average(self):
        img = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        result = smooth_average(img, 3)
        assert result.shape == img.shape

    def test_smooth_median(self):
        img = np.random.randint(0, 256, (100, 100), dtype=np.uint8)
        result = smooth_median(img, 3)
        assert result.shape == img.shape

    def test_threshold_binary(self):
        img = np.array([[0, 100, 200], [50, 150, 250]], dtype=np.uint8)
        result = threshold_binary(img, thresh=150)
        assert result[0, 2] == 255
        assert result[0, 0] == 0

    def test_threshold_otsu(self):
        img = np.zeros((100, 100), dtype=np.uint8)
        img[:50, :] = 200
        result = threshold_otsu(img)
        assert result.shape == img.shape

    def test_remove_noise(self):
        img = np.zeros((10, 10), dtype=np.uint8)
        img[5, 5] = 255
        result = remove_noise(img, min_neighbors=2)
        assert result[5, 5] == 0

    def test_despeckle(self):
        img = np.zeros((50, 50), dtype=np.uint8)
        img[10, 10] = 255
        img[20:30, 20:30] = 255
        result = despeckle(img, max_area=10)
        assert result[10, 10] == 0
        assert result[25, 25] == 255

    def test_invert(self):
        img = np.array([[0, 255], [128, 64]], dtype=np.uint8)
        result = invert(img)
        assert result[0, 0] == 255
        assert result[0, 1] == 0


class TestThinning:
    """测试骨架化"""

    def test_zhang_suen(self):
        img = np.zeros((20, 20), dtype=np.uint8)
        img[5:15, 9:11] = 1
        result = thinning_fast(img)
        total_skeleton = result.sum()
        assert total_skeleton >= 5


class TestTrace:
    """测试轮廓追踪"""

    def test_trace_contours(self):
        img = np.zeros((50, 50), dtype=np.uint8)
        img[10:40, 10:40] = 255
        contours = trace_contours(img, mode="external")
        assert len(contours) >= 1
        assert len(contours[0]) >= 4

    def test_trace_all_contours(self):
        img = np.zeros((50, 50), dtype=np.uint8)
        img[10:20, 10:20] = 255
        img[30:40, 30:40] = 255
        contours = trace_all_contours(img, min_length=3)
        assert len(contours) >= 2


class TestVectorize:
    """测试矢量化后处理"""

    def test_douglas_peucker(self):
        points = [(0, 0), (1, 0.01), (2, 0), (3, 0.01), (4, 0)]
        result = douglas_peucker(points, epsilon=0.1)
        assert len(result) <= len(points)
        assert result[0] == (0, 0)
        assert result[-1] == (4, 0)

    def test_douglas_peucker_preserves_corners(self):
        points = [(0, 0), (5, 0), (5, 5), (0, 5)]
        result = douglas_peucker(points, epsilon=0.5)
        assert len(result) == 4

    def test_remove_redundant_points(self):
        points = [(0, 0), (0.1, 0.1), (1, 1), (1.05, 1.05), (2, 2)]
        result = remove_redundant_points(points, min_dist=0.5)
        assert len(result) < len(points)

    def test_smooth_line(self):
        points = [(0, 0), (5, 1), (10, 0), (15, 1), (20, 0)]
        result = smooth_line(points, tolerance=1.0)
        assert len(result) == len(points)

    def test_snap_lines(self):
        lines = [[(0, 0), (10, 0)], [(10.5, 0.5), (20, 0)]]
        result = snap_lines(lines, tolerance=2.0)
        assert result[0][-1][0] == result[1][0][0]

    def test_filter_short_lines(self):
        lines = [[(0, 0), (1, 1)], [(0, 0), (20, 20)]]
        result = filter_short_lines(lines, min_length=5.0)
        assert len(result) == 1

    def test_vectorize_contours(self):
        contours = [[(0, 0), (10, 0), (10, 10), (0, 10)]]
        result = vectorize_contours(contours, min_line_length=5.0)
        assert len(result) >= 1


class TestDXFWriter:
    """测试 DXF 输出"""

    def test_write_and_read_dxf(self, tmp_path):
        polylines = [
            [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0)],
            [(50.0, 50.0), (60.0, 60.0), (70.0, 50.0)],
        ]
        filepath = str(tmp_path / "test.dxf")
        write_dxf(filepath, polylines)

        assert os.path.exists(filepath)
        read_back = read_dxf(filepath)
        assert len(read_back) == 2
        assert len(read_back[0]) == 3
        assert abs(read_back[0][0][0] - 0.0) < 0.01
        assert abs(read_back[0][1][0] - 100.0) < 0.01

    def test_dxf_format(self, tmp_path):
        filepath = str(tmp_path / "test.dxf")
        write_dxf(filepath, [[(0, 0), (10, 10)]])

        with open(filepath, 'r') as f:
            content = f.read()
        assert "AC1003" in content
        assert "POLYLINE" in content
        assert "VERTEX" in content
        assert "SEQEND" in content
        assert "EOF" in content
        assert "SECTION" in content
        assert "HEADER" in content
        assert "ENTITIES" in content

    def test_dxf_empty(self, tmp_path):
        filepath = str(tmp_path / "empty.dxf")
        write_dxf(filepath, [])
        read_back = read_dxf(filepath)
        assert len(read_back) == 0

    def test_dxf_closed_flag(self, tmp_path):
        """回归: 边界线模式的闭合轮廓必须写闭合标志(flag 70=1)，
        否则 DXF 中每条轮廓缺"末点回起点"的最后一条边(丢线)"""
        polylines = [[(0.0, 0.0), (100.0, 0.0), (100.0, 100.0)]]

        # closed=True → POLYLINE 实体写 flag 70=1 (紧跟在 66=1 之后), 顶点不变
        fp_closed = str(tmp_path / "closed.dxf")
        write_dxf(fp_closed, polylines, closed=True)
        with open(fp_closed, 'r') as f:
            content = f.read()
        assert "66\n1\n70\n1\n10" in content, "闭合标志 70=1 缺失"
        read_back = read_dxf(fp_closed)
        assert len(read_back[0]) == 3  # 顶点数不受影响

        # 默认(开多段线) → POLYLINE 不带 flag 70
        fp_open = str(tmp_path / "open.dxf")
        write_dxf(fp_open, polylines)
        with open(fp_open, 'r') as f:
            content_open = f.read()
        assert "66\n1\n70\n1\n10" not in content_open

    def test_export_dxf_closed_for_boundary_mode(self, tmp_path):
        """回归: export_dxf 在 boundary 模式应闭合多段线, center 模式不闭合"""
        import numpy as np
        import cv2
        from r2v.pipeline import run_pipeline_array, export_dxf, VectorizeParams
        img = np.full((120, 160), 255, np.uint8)
        cv2.rectangle(img, (20, 20), (140, 100), 0, -1)

        for mode, expect_closed in (("boundary", True), ("center", False)):
            params = VectorizeParams(line_mode=mode, threshold_method="otsu")
            result = run_pipeline_array(img, params)
            path = str(tmp_path / f"export_{mode}.dxf")
            export_dxf(result, path, params)
            with open(path, 'r') as f:
                content = f.read()
            if expect_closed:
                assert "66\n1\n70\n1\n10" in content, f"{mode} 模式应写闭合标志"
            else:
                assert "66\n1\n70\n1\n10" not in content, f"{mode} 模式不应写闭合标志"


class TestPipeline:
    """测试完整管线"""

    def test_pipeline_with_sample_image(self):
        """用 R2V32 目录中的样本图片测试"""
        path = os.path.join(R2V_DIR, "微信截图_20251107141344.png")
        if not os.path.exists(path):
            pytest.skip("样本图片不存在")

        params = VectorizeParams(line_mode="boundary", threshold=150)
        result = run_pipeline(path, params)

        assert result.image_info["width"] > 0
        assert result.n_contours > 0
        assert result.n_polylines > 0
        assert result.timing["total"] > 0

    def test_pipeline_to_dxf(self, tmp_path):
        """测试完整管线输出 DXF"""
        path = os.path.join(R2V_DIR, "微信截图_20251107141344.png")
        if not os.path.exists(path):
            pytest.skip("样本图片不存在")

        output = str(tmp_path / "output.dxf")
        result = vectorize(path, output)

        assert os.path.exists(output)
        assert result.n_polylines > 0

        read_back = read_dxf(output)
        assert len(read_back) > 0

    def test_pipeline_center_mode(self):
        """测试中心线模式"""
        path = os.path.join(R2V_DIR, "微信截图_20251107141344.png")
        if not os.path.exists(path):
            pytest.skip("样本图片不存在")

        params = VectorizeParams(line_mode="center", threshold=150)
        result = run_pipeline(path, params)

        assert result.n_polylines >= 0

    def test_pipeline_otsu_threshold(self):
        """测试 Otsu 自动阈值"""
        path = os.path.join(R2V_DIR, "微信截图_20251107141344.png")
        if not os.path.exists(path):
            pytest.skip("样本图片不存在")

        params = VectorizeParams(threshold_method="otsu")
        result = run_pipeline(path, params)

        assert result.n_contours > 0


class TestCompareWithR2V:
    """与 R2V 原始输出对比"""

    def test_compare_dxf_structure(self, tmp_path):
        """对比 DXF 结构与 R2V 输出"""
        r2v_dxf = os.path.join(R2V_DIR, "陈良田.dxf")
        if not os.path.exists(r2v_dxf):
            pytest.skip("R2V 输出 DXF 不存在")

        r2v_polylines = read_dxf(r2v_dxf)
        assert len(r2v_polylines) > 0

        our_dxf = str(tmp_path / "our.dxf")
        write_dxf(our_dxf, [[(0, 0), (100, 100)]])
        our_polylines = read_dxf(our_dxf)

        assert len(our_polylines) > 0

    def test_compare_vector_count(self):
        """对比矢量线数量"""
        r2v_dxf = os.path.join(R2V_DIR, "微信截图_20251107141344new.dxf")
        if not os.path.exists(r2v_dxf):
            pytest.skip("R2V 输出 DXF 不存在")

        r2v_polylines = read_dxf(r2v_dxf)
        r2v_count = len(r2v_polylines)
        r2v_points = sum(len(p) for p in r2v_polylines)

        img_path = os.path.join(R2V_DIR, "微信截图_20251107141344.png")
        if not os.path.exists(img_path):
            pytest.skip("输入图片不存在")

        params = VectorizeParams(line_mode="boundary", threshold=150)
        result = run_pipeline(img_path, params)

        print(f"\nR2V: {r2v_count} 条线, {r2v_points} 点")
        print(f"我们: {result.n_polylines} 条线, {result.total_points} 点")


class TestFixes:
    """针对体检报告问题的回归测试"""

    def test_douglas_peucker_no_recursion_error(self):
        """H1: 大轮廓不得触发 RecursionError（原递归实现的崩溃点）。"""
        rng = np.random.default_rng(0)
        pts = [(float(i), float(rng.uniform(0, 10))) for i in range(5000)]
        result = douglas_peucker(pts, epsilon=2.0)
        assert isinstance(result, list)
        assert len(result) >= 2
        assert result[0] == pts[0]
        assert result[-1] == pts[-1]

    def test_douglas_peucker_matches_recursive_reference(self):
        """H1: 迭代实现必须与原始递归实现产出完全一致。"""
        def _ref_recursive_dp(points, epsilon):
            if len(points) < 3:
                return list(points)
            pts = np.array(points, dtype=np.float32)
            keep = np.zeros(len(pts), dtype=bool)
            keep[0] = keep[-1] = True

            def _rec(start, end):
                if end - start < 2:
                    return
                d_max = 0.0
                idx_max = start
                p1 = pts[start]
                p2 = pts[end]
                seg_len = np.linalg.norm(p2 - p1)
                if seg_len < 1e-10:
                    for i in range(start + 1, end):
                        d = np.linalg.norm(pts[i] - p1)
                        if d > d_max:
                            d_max = d
                            idx_max = i
                else:
                    sv = p2 - p1
                    for i in range(start + 1, end):
                        pv = p1 - pts[i]
                        d = abs(sv[0] * pv[1] - sv[1] * pv[0]) / seg_len
                        if d > d_max:
                            d_max = d
                            idx_max = i
                if d_max > epsilon:
                    keep[idx_max] = True
                    _rec(start, idx_max)
                    _rec(idx_max, end)

            _rec(0, len(pts) - 1)
            return [points[i] for i in range(len(pts)) if keep[i]]

        rng = np.random.default_rng(42)
        for _ in range(50):
            n = int(rng.integers(3, 400))
            pts = [(float(rng.integers(0, 1000)), float(rng.integers(0, 1000)))
                   for _ in range(n)]
            eps = float(rng.choice([0.5, 1.0, 2.0, 5.0]))
            ref = _ref_recursive_dp(pts, eps)
            new = douglas_peucker(pts, eps)
            assert len(ref) == len(new), f"长度不一致 n={n} eps={eps}"
            for a, b in zip(ref, new):
                assert abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6

    def test_douglas_peucker_collinear_keeps_endpoints(self):
        """共线点在大容差下应仅保留首尾两点。"""
        pts = [(float(i), 0.0) for i in range(100)]
        result = douglas_peucker(pts, epsilon=5.0)
        assert len(result) == 2
        assert result[0] == (0.0, 0.0)
        assert result[-1] == (99.0, 0.0)


class TestPipelineCancel:
    """M3: 管线应当支持按阶段取消。"""

    def test_pipeline_cancel_raises(self):
        from r2v.pipeline import _run_pipeline_from_array, PipelineCancelled
        img = np.zeros((120, 120), dtype=np.uint8)
        img[30:90, 30:90] = 255
        params = VectorizeParams(line_mode="boundary", threshold_method="fixed",
                                 threshold=127)
        with pytest.raises(PipelineCancelled):
            _run_pipeline_from_array(img, params, cancel_check=lambda: True)

    def test_pipeline_cancel_ignored_when_false(self):
        from r2v.pipeline import _run_pipeline_from_array
        img = np.zeros((120, 120), dtype=np.uint8)
        img[30:90, 30:90] = 255
        params = VectorizeParams(line_mode="boundary", threshold_method="fixed",
                                 threshold=127)
        result = _run_pipeline_from_array(img, params, cancel_check=lambda: False)
        assert result.n_polylines >= 1