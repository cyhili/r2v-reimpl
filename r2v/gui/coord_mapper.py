"""
坐标映射与区域值对象
"""
from dataclasses import dataclass
from typing import List, Tuple, Optional

Point = Tuple[float, float]


@dataclass
class RoiRect:
    """矩形区域值对象"""
    x0: int
    y0: int
    width: int
    height: int

    def is_valid(self, min_size: int = 2) -> bool:
        return self.width >= min_size and self.height >= min_size

    def clip_to(self, image_size: Tuple[int, int]) -> "RoiRect":
        w, h = image_size
        nx0 = max(0, min(self.x0, w))
        ny0 = max(0, min(self.y0, h))
        nx1 = max(0, min(self.x0 + self.width, w))
        ny1 = max(0, min(self.y0 + self.height, h))
        return RoiRect(nx0, ny0, nx1 - nx0, ny1 - ny0)

    def area(self) -> int:
        return self.width * self.height


def map_polylines_to_original(
    polylines: List[List[Point]],
    roi_offset: Optional[Tuple[int, int]]
) -> List[List[Point]]:
    """将子图坐标平移到原图坐标系"""
    if roi_offset is None:
        return polylines
    x0, y0 = roi_offset
    return [
        [(x + x0, y + y0) for x, y in polyline]
        for polyline in polylines
    ]