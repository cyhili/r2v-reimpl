"""GUI组件单元测试"""
import pytest
import numpy as np
import queue
import time
from conftest import get_shared_tk_root, HAS_TK


@pytest.mark.skipif(not HAS_TK, reason="tkinter不可用")
class TestParamPanel:
    def test_default_params(self):
        from r2v.gui.param_panel import ParamPanel
        root = get_shared_tk_root()
        panel = ParamPanel(root)
        params = panel.get_params()
        assert params.threshold == 150
        assert params.line_mode == "boundary"
        assert params.threshold_method == "otsu"

    def test_validate_valid(self):
        from r2v.gui.param_panel import ParamPanel
        root = get_shared_tk_root()
        panel = ParamPanel(root)
        valid, msg = panel.validate()
        assert valid is True
        assert msg == ""

    def test_validate_invalid_threshold(self):
        from r2v.gui.param_panel import ParamPanel
        root = get_shared_tk_root()
        panel = ParamPanel(root)
        panel.threshold_var.set(300)
        valid, msg = panel.validate()
        assert valid is False

    def test_set_and_get_params(self):
        from r2v.gui.param_panel import ParamPanel
        from r2v.pipeline import VectorizeParams
        root = get_shared_tk_root()
        panel = ParamPanel(root)
        params = VectorizeParams(threshold=100, threshold_method="fixed",
                                  line_mode="center")
        panel.set_params(params)
        result = panel.get_params()
        assert result.threshold == 100
        assert result.threshold_method == "fixed"
        assert result.line_mode == "center"


@pytest.mark.skipif(not HAS_TK, reason="tkinter不可用")
class TestImageCanvas:
    def test_set_image(self):
        from r2v.gui.image_canvas import ImageCanvas
        root = get_shared_tk_root()
        canvas = ImageCanvas(root)
        img = np.zeros((100, 100), dtype=np.uint8)
        canvas.set_image(img)
        assert canvas.get_display_scale() == 1.0

    def test_clear_roi(self):
        from r2v.gui.image_canvas import ImageCanvas
        root = get_shared_tk_root()
        canvas = ImageCanvas(root)
        canvas.clear_roi()
        assert canvas.get_roi() is None


class TestVectorizeWorker:
    def test_worker_success(self):
        from r2v.gui.worker import VectorizeWorker
        from r2v.pipeline import VectorizeParams
        img = np.zeros((100, 100), dtype=np.uint8)
        img[20:80, 20:80] = 255
        q = queue.Queue()
        worker = VectorizeWorker(img, VectorizeParams(threshold_method="fixed", threshold=127), q)
        worker.start()
        for _ in range(100):
            try:
                success, result, error, roi_offset, full_size = q.get_nowait()
                break
            except queue.Empty:
                time.sleep(0.1)
        else:
            pytest.fail("Worker超时")
        assert success is True
        assert error is None
        assert result is not None

    def test_worker_with_roi(self):
        from r2v.gui.worker import VectorizeWorker
        from r2v.pipeline import VectorizeParams
        img = np.zeros((50, 50), dtype=np.uint8)
        img[10:40, 10:40] = 255
        q = queue.Queue()
        worker = VectorizeWorker(img, VectorizeParams(threshold_method="otsu"), q,
                                  roi_offset=(20, 30), full_image_size=(100, 100))
        worker.start()
        for _ in range(100):
            try:
                success, result, error, roi_offset, full_size = q.get_nowait()
                break
            except queue.Empty:
                time.sleep(0.1)
        else:
            pytest.fail("Worker超时")
        assert success is True
        assert roi_offset == (20, 30)
        assert full_size == (100, 100)


class TestCoordMapperIntegration:
    def test_region_to_full_coordinate(self):
        from r2v.gui.coord_mapper import RoiRect, map_polylines_to_original
        roi = RoiRect(20, 30, 40, 40)
        assert roi.is_valid()
        clipped = roi.clip_to((100, 100))
        assert clipped.x0 == 20
        assert clipped.y0 == 30

        polylines = [[(5.0, 10.0)]]
        mapped = map_polylines_to_original(polylines, (20, 30))
        assert mapped[0][0] == (25.0, 40.0)