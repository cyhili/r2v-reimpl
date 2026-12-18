"""
DXF 输出模块
对应 R2V 的 File/Export Vector → DXF

输出 AutoCAD R12 格式 DXF 文件
仅使用 POLYLINE/VERTEX/SEQEND 实体 (与 R2V 输出格式完全一致)

DXF 结构:
  HEADER (含 $ACADVER, $EXTMIN, $EXTMAX, $LIMMIN, $LIMMAX)
  TABLES (LAYER 表)
  BLOCKS (空)
  ENTITIES (POLYLINE → VERTEX* → SEQEND)
  EOF
"""

from typing import List, Tuple, Optional
from pathlib import Path

Point = Tuple[float, float]


def write_dxf(filepath: str, polylines: List[List[Point]],
              layer: str = "0", color: int = 3,
              ext_min: Optional[Tuple[float, float]] = None,
              ext_max: Optional[Tuple[float, float]] = None,
              closed: bool = False) -> None:
    """
    写入 DXF 文件 - 与 R2V 输出格式一致

    filepath: 输出文件路径
    polylines: 多段线列表，每条线是 [(x,y), ...] 点列表
    layer: 图层名 (R2V 默认 "0")
    color: 颜色号 (R2V 默认 3=绿色)
    ext_min/ext_max: 图形范围 (默认自动计算)
    closed: True 时所有 POLYLINE 写闭合标志(flag 70=1)。

    重要: cv2.findContours 返回的闭合轮廓**不会**把起点重复到末尾，
    若按开多段线写出，每条轮廓会缺失"末点回到起点"的最后一条边——
    边界线模式下表现为笔画轮廓缺一小段(丢线)。边界线模式必须 closed=True。
    """
    if not polylines:
        all_x, all_y = [0.0], [0.0]
    else:
        all_x = [p[0] for line in polylines for p in line]
        all_y = [p[1] for line in polylines for p in line]

    if ext_min is None:
        ext_min = (min(all_x), min(all_y))
    if ext_max is None:
        ext_max = (max(all_x), max(all_y))

    lines = []

    def _add(code, value):
        lines.append(str(code))
        if isinstance(value, float):
            lines.append(f"{value:.6f}")
        elif isinstance(value, int):
            lines.append(str(value))
        else:
            lines.append(str(value))

    _add(0, "SECTION")
    _add(2, "HEADER")
    _add(9, "$ACADVER")
    _add(1, "AC1003")
    _add(9, "$EXTMIN")
    _add(10, ext_min[0])
    _add(20, ext_min[1])
    _add(9, "$EXTMAX")
    _add(10, ext_max[0])
    _add(20, ext_max[1])
    _add(9, "$LIMMIN")
    _add(10, ext_min[0])
    _add(20, ext_min[1])
    _add(9, "$LIMMAX")
    _add(10, ext_max[0])
    _add(20, ext_max[1])
    _add(0, "ENDSEC")

    _add(0, "SECTION")
    _add(2, "TABLES")
    _add(0, "TABLE")
    _add(2, "LAYER")
    _add(70, 1)
    _add(0, "LAYER")
    _add(2, layer)
    _add(70, 64)
    _add(62, color)
    _add(6, "CONTINUOUS")
    _add(0, "ENDTAB")
    _add(0, "ENDSEC")

    _add(0, "SECTION")
    _add(2, "BLOCKS")
    _add(0, "ENDSEC")

    _add(0, "SECTION")
    _add(2, "ENTITIES")

    for polyline in polylines:
        if len(polyline) < 2:
            continue
        _add(0, "POLYLINE")
        _add(8, layer)
        _add(6, "CONTINUOUS")
        _add(66, 1)
        if closed:
            _add(70, 1)  # bit 1 = 闭合多段线
        _add(10, 0.0)
        _add(20, 0.0)
        _add(30, 0.0)

        for x, y in polyline:
            _add(0, "VERTEX")
            _add(8, layer)
            _add(10, float(x))
            _add(20, float(y))
            _add(30, 0.0)

        _add(0, "SEQEND")

    _add(0, "ENDSEC")
    _add(0, "EOF")

    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, 'w', encoding='ascii') as f:
        f.write('\n'.join(lines) + '\n')


def read_dxf(filepath: str) -> List[List[Point]]:
    """
    读取 DXF 文件，提取 POLYLINE 实体
    用于验证和对比
    """
    with open(filepath, 'r', encoding='ascii', errors='replace') as f:
        lines = [line.strip() for line in f.readlines()]

    polylines = []
    current_polyline = []
    i = 0
    in_entities = False

    while i < len(lines):
        if lines[i] == "0" and i + 1 < len(lines):
            entity = lines[i + 1]
            if entity == "SECTION" and i + 3 < len(lines) and lines[i + 3] == "ENTITIES":
                in_entities = True
            elif entity == "ENDSEC":
                in_entities = False
            elif in_entities:
                if entity == "POLYLINE":
                    current_polyline = []
                elif entity == "VERTEX":
                    x, y = 0.0, 0.0
                    j = i + 2
                    while j + 1 < len(lines):
                        code = lines[j]
                        value = lines[j + 1]
                        if code == "0":
                            break
                        if code == "10":
                            x = float(value)
                        elif code == "20":
                            y = float(value)
                        j += 2
                    current_polyline.append((x, y))
                elif entity == "SEQEND":
                    if current_polyline:
                        polylines.append(current_polyline)
                    current_polyline = []
        i += 1

    return polylines