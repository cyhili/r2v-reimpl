# R2V 光栅图像转矢量（DXF）工具

基于对 R2V.exe（Able Software Corp, 2004）逆向分析结果的 Python 复现，把扫描图、图片转成可用于 CAD 的 DXF 矢量线。

处理管线：

```
图像加载 → 灰度化 → 平滑 → 阈值化 → 去噪 → 骨架化 → 轮廓追踪 → 点简化 → 线平滑 → 端点吸附 → DXF 输出
```

## 两种使用方式

### 1. 免安装可执行文件（推荐给最终用户）

下载 [`dist/R2V-win64-portable.zip`](dist/R2V-win64-portable.zip)，解压后直接双击：

```
R2V可视化矢量化\R2V可视化矢量化.exe
```

- 目标平台：Windows x64（内置 Python 3.14 运行时，无需安装 Python）
- 支持拖拽图片进窗口，可视化框选需要矢量化的区域
- 注意：zip 需完整解压后再运行，exe 依赖同目录的 `_internal` 文件夹

### 2. 源码运行

```bash
pip install -r requirements.txt
python visual_roi_select.py            # 图形界面
python main.py input.jpg output.dxf    # 命令行
```

命令行参数示例：

```bash
python main.py 图纸.jpg 结果.dxf --mode center --thresh otsu
python main.py 图纸.jpg 结果.dxf --mode boundary --thresh 150 --smooth median --no-smooth
```

| 参数 | 说明 |
| --- | --- |
| `--mode` | `boundary` 边界线（默认）/ `center` 中心线（骨架化） |
| `--thresh` | 固定数值（如 150）/ `otsu` / `adaptive` |
| `--smooth` | `average`（默认）/ `median` / `gaussian` / `none` |
| `--epsilon` | Douglas-Peucker 简化容差，默认 2.0 |
| `--min-len` | 最短线长度过滤，默认 10.0 |
| `--layer` / `--color` | 输出 DXF 图层与颜色号（默认 0 图层 / 3 绿色） |

## 目录结构

```
main.py                 CLI 入口
visual_roi_select.py    GUI 入口
r2v/
  pipeline.py           管线编排与参数定义
  preprocess.py         灰度、平滑、阈值、去噪
  thin.py               骨架化（cv2.ximgproc.thinning，缺失时回退 Zhang-Suen）
  trace.py              轮廓追踪
  vectorize.py          点简化、线平滑、端点吸附
  dxf_writer.py         DXF 输出
  image_io.py           图像读写
  gui/                  Tkinter 界面（主窗口、画布、参数面板、拖拽、日志）
tests/                  pytest 测试
build.spec              PyInstaller 打包配置（--onedir）
dist/                   已打包的可执行文件（zip）
```

## 打包说明

```bash
pyinstaller build.spec
```

产出 `dist/R2V可视化矢量化/`，打包为 onedir 模式以避免 onefile 的临时目录提取/清理问题。

## 说明

- 中心线模式优先调用 `cv2.ximgproc.thinning` 加速；未安装 opencv-contrib-python 时自动回退纯 Python Zhang-Suen 算法，功能等价但更慢。
- 拖拽导入依赖 `tkinterdnd2`，缺失时自动降级为文件选择对话框。
- 运行环境以 Python 3.14 为准（代码内含针对 3.14 的兼容处理）。
- 本仓库为 R2V 算法的复现实现，与 Able Software Corp 无关，仅供学习与工程使用。
