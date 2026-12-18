"""管线扩展单元测试 - run_pipeline_array + export_dxf区域映射"""
import pytest
import numpy as np
import os
import tempfile

from r2v.pipeline import run_pipeline_array, export_dxf, VectorizeParams, PipelineResult
from r2v.dxf_writer import read_dxf


class TestRunPipelineArray:
    def test_grayscale_array(self):
        img = np.zeros((100, 100), dtype=np.uint8)
        img[20:80, 20:80] = 255
        result = run_pipeline_array(img, VectorizeParams(threshold_method="fixed", threshold=127))
        assert isinstance(result, PipelineResult)
        assert result.binary_shape == (100, 100)

    def test_color_array(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[20:80, 20:80] = 255
        result = run_pipeline_array(img, VectorizeParams(threshold_method="otsu"))
        assert isinstance(result, PipelineResult)

    def test_timing_load_zero(self):
        img = np.zeros((50, 50), dtype=np.uint8)
        result = run_pipeline_array(img)
        assert result.timing.get("load", -1) == 0.0


class TestExportDxfRegionMode:
    def test_full_mode_backward_compatible(self):
        result = PipelineResult()
        result.polylines = [[(10.0, 20.0), (30.0, 40.0)]]
        result.binary_shape = (100, 100)

        with tempfile.NamedTemporaryFile(suffix=".dxf", delete=False) as f:
            path = f.name
        try:
            export_dxf(result, path)
            polylines = read_dxf(path)
            assert len(polylines) == 1
            assert len(polylines[0]) == 2
            y_vals = [y for x, y in polylines[0]]
            assert abs(y_vals[0] - (100 - 20)) < 0.01
            assert abs(y_vals[1] - (100 - 40)) < 0.01
        finally:
            os.unlink(path)

    def test_region_mode_coordinate_mapping(self):
        result = PipelineResult()
        result.polylines = [[(5.0, 10.0), (15.0, 20.0)]]
        result.binary_shape = (40, 40)

        with tempfile.NamedTemporaryFile(suffix=".dxf", delete=False) as f:
            path = f.name
        try:
            export_dxf(result, path,
                       roi_offset=(20, 30),
                       full_image_size=(100, 100))
            polylines = read_dxf(path)
            assert len(polylines) == 1
            assert len(polylines[0]) == 2
            x0, y0 = polylines[0][0]
            assert abs(x0 - (20 + 5)) < 0.01
            assert abs(y0 - (100 - (30 + 10))) < 0.01
            x1, y1 = polylines[0][1]
            assert abs(x1 - (20 + 15)) < 0.01
            assert abs(y1 - (100 - (30 + 20))) < 0.01
        finally:
            os.unlink(path)

    def test_empty_polylines(self):
        result = PipelineResult()
        result.polylines = []
        result.binary_shape = (100, 100)

        with tempfile.NamedTemporaryFile(suffix=".dxf", delete=False) as f:
            path = f.name
        try:
            export_dxf(result, path)
            polylines = read_dxf(path)
            assert polylines == []
        finally:
            os.unlink(path)


class TestRegionIntegration:
    def test_region_mode_full_pipeline(self):
        full_img = np.zeros((100, 100), dtype=np.uint8)
        full_img[30:70, 20:60] = 255

        sub_img = full_img[30:70, 20:60].copy()
        params = VectorizeParams(threshold_method="fixed", threshold=127,
                                  simplify_epsilon=0.5, min_line_length=5.0)
        result = run_pipeline_array(sub_img, params)

        with tempfile.NamedTemporaryFile(suffix=".dxf", delete=False) as f:
            path = f.name
        try:
            export_dxf(result, path, params,
                       roi_offset=(20, 30),
                       full_image_size=(100, 100))
            polylines = read_dxf(path)
            assert len(polylines) > 0
            all_x = [x for pl in polylines for x, y in pl]
            all_y = [y for pl in polylines for x, y in pl]
            assert min(all_x) >= 20 - 1
            assert max(all_x) <= 60 + 1
            assert min(all_y) >= (100 - 70) - 1
            assert max(all_y) <= (100 - 30) + 1
        finally:
            os.unlink(path)