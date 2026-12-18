"""坐标映射与RoiRect单元测试"""
import pytest
from r2v.gui.coord_mapper import RoiRect, map_polylines_to_original


class TestRoiRect:
    def test_is_valid_default(self):
        roi = RoiRect(10, 20, 50, 60)
        assert roi.is_valid() is True

    def test_is_valid_min_size_2(self):
        roi = RoiRect(0, 0, 1, 1)
        assert roi.is_valid(min_size=2) is False

    def test_is_valid_exact_min(self):
        roi = RoiRect(0, 0, 2, 2)
        assert roi.is_valid(min_size=2) is True

    def test_clip_to_within_bounds(self):
        roi = RoiRect(10, 20, 50, 60)
        clipped = roi.clip_to((100, 100))
        assert clipped.x0 == 10
        assert clipped.y0 == 20
        assert clipped.width == 50
        assert clipped.height == 60

    def test_clip_to_exceeds_bounds(self):
        roi = RoiRect(80, 90, 50, 50)
        clipped = roi.clip_to((100, 100))
        assert clipped.x0 == 80
        assert clipped.y0 == 90
        assert clipped.width == 20
        assert clipped.height == 10

    def test_clip_to_negative_origin(self):
        roi = RoiRect(-10, -20, 50, 60)
        clipped = roi.clip_to((100, 100))
        assert clipped.x0 == 0
        assert clipped.y0 == 0
        assert clipped.width == 40
        assert clipped.height == 40

    def test_area(self):
        roi = RoiRect(0, 0, 10, 20)
        assert roi.area() == 200


class TestMapPolylines:
    def test_none_offset_returns_original(self):
        polylines = [[(1.0, 2.0), (3.0, 4.0)]]
        result = map_polylines_to_original(polylines, None)
        assert result == polylines

    def test_offset_translation(self):
        polylines = [[(1.0, 2.0)]]
        result = map_polylines_to_original(polylines, (10, 20))
        assert result == [[(11.0, 22.0)]]

    def test_multiple_polylines(self):
        polylines = [[(0.0, 0.0), (1.0, 1.0)], [(2.0, 3.0)]]
        result = map_polylines_to_original(polylines, (5, 7))
        assert result == [[(5.0, 7.0), (6.0, 8.0)], [(7.0, 10.0)]]