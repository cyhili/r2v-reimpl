"""
GUI 主窗口编排
"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import queue
import os
from typing import Optional, Tuple

try:
    import tkinterdnd2
    HAS_TKDND = True
except ImportError:
    HAS_TKDND = False

from ..image_io import load_image, get_image_info
from ..pipeline import VectorizeParams, run_pipeline_array, export_dxf
from ..dxf_writer import write_dxf, read_dxf
from .image_canvas import ImageCanvas
from .param_panel import ParamPanel
from .worker import VectorizeWorker, CANCEL_MARKER
from .coord_mapper import RoiRect
from .app_logger import setup_logger
from .drag_drop import DragDropHandler, pick_first_supported

PRIMARY_COLOR = "#2E5C8A"
SECONDARY_COLOR = "#3E7CB1"
BG_COLOR = "#F0F4F8"


class MainWindow:
    """可视化框选矢量化主窗口"""

    def __init__(self):
        self.logger = setup_logger()
        self.root = tkinterdnd2.Tk() if HAS_TKDND else tk.Tk()
        self.root.title("可视化框选矢量化")
        self.root.geometry("1100x720")
        self.root.configure(bg=BG_COLOR)

        self._original_image: Optional[np.ndarray] = None
        self._result_queue: queue.Queue = queue.Queue()
        self._worker: Optional[VectorizeWorker] = None
        self._last_result = None
        self._last_params: Optional[VectorizeParams] = None
        self._last_roi_offset = None
        self._last_full_image_size = None

        self._build_ui()

        self._drop_handler = DragDropHandler(self.logger)
        self._drop_handler.register(self.root, self._on_drop_files)

        self.logger.info("主窗口已创建")

    def _build_ui(self):
        style = ttk.Style()
        style.configure("Tool.TButton", padding=6)
        style.configure("Status.TLabel", background=BG_COLOR, foreground="#555555")

        toolbar = tk.Frame(self.root, bg=PRIMARY_COLOR, height=40)
        toolbar.pack(side=tk.TOP, fill=tk.X)
        toolbar.pack_propagate(False)

        btn_import = tk.Button(toolbar, text="📂 导入图像", command=self._on_import,
                               bg=SECONDARY_COLOR, fg="white", relief=tk.FLAT,
                               padx=10, pady=4, font=("Microsoft YaHei", 9))
        btn_import.pack(side=tk.LEFT, padx=5, pady=6)

        btn_exec = tk.Button(toolbar, text="▶ 执行矢量化", command=self._on_execute,
                             bg=SECONDARY_COLOR, fg="white", relief=tk.FLAT,
                             padx=10, pady=4, font=("Microsoft YaHei", 9))
        btn_exec.pack(side=tk.LEFT, padx=5, pady=6)
        self.btn_exec = btn_exec

        btn_cancel = tk.Button(toolbar, text="⏹ 取消", command=self._on_cancel,
                               bg="#C0392B", fg="white", relief=tk.FLAT,
                               padx=10, pady=4, font=("Microsoft YaHei", 9),
                               state=tk.DISABLED)
        btn_cancel.pack(side=tk.LEFT, padx=5, pady=6)
        self.btn_cancel = btn_cancel

        btn_clear = tk.Button(toolbar, text="✕ 清除框选", command=self._on_clear_roi,
                              bg=SECONDARY_COLOR, fg="white", relief=tk.FLAT,
                              padx=10, pady=4, font=("Microsoft YaHei", 9))
        btn_clear.pack(side=tk.LEFT, padx=5, pady=6)

        btn_export = tk.Button(toolbar, text="💾 导出DXF", command=self._on_export,
                               bg=SECONDARY_COLOR, fg="white", relief=tk.FLAT,
                               padx=10, pady=4, font=("Microsoft YaHei", 9))
        btn_export.pack(side=tk.LEFT, padx=5, pady=6)

        main_pane = tk.PanedWindow(self.root, orient=tk.HORIZONTAL,
                                   bg=BG_COLOR, sashwidth=4)
        main_pane.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        left_frame = tk.Frame(main_pane, bg=BG_COLOR)
        main_pane.add(left_frame, minsize=400)

        self.canvas = ImageCanvas(left_frame, on_roi_change=self._on_roi_change)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        right_frame = tk.Frame(main_pane, bg=BG_COLOR)
        main_pane.add(right_frame, minsize=250)

        self.param_panel = ParamPanel(right_frame)
        self.param_panel.pack(fill=tk.Y, padx=5, pady=5, anchor="n")

        self.status_var = tk.StringVar(value="就绪 - 请导入图像")
        status_bar = tk.Label(self.root, textvariable=self.status_var,
                              bg=BG_COLOR, fg="#555555", anchor="w",
                              padx=10, pady=3, font=("Microsoft YaHei", 9))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _reset_vectorize_state(self):
        """重置矢量化历史状态"""
        self._last_result = None
        self._last_params = None
        self._last_roi_offset = None
        self._last_full_image_size = None

    def _import_image_from_path(self, path: str) -> bool:
        """从文件路径导入图像的公共方法

        Returns:
            True 表示导入成功，False 表示失败
        """
        try:
            img = load_image(path)
        except FileNotFoundError:
            messagebox.showerror("错误", "文件不存在")
            return False
        except ValueError as e:
            messagebox.showerror("错误", f"不支持的图像格式: {e}")
            return False
        except Exception as e:
            messagebox.showerror("错误", f"加载失败: {e}")
            return False

        self._reset_vectorize_state()
        self._original_image = img
        self.canvas.set_image(img)
        self.canvas.clear_roi()
        info = get_image_info(img)
        h, w = img.shape[:2]
        self.status_var.set(f"已导入: {os.path.basename(path)}  尺寸: {w}x{h}  模式: {info.get('mode', '?')}")
        self.logger.info(f"导入图像: {path} ({w}x{h})")
        return True

    def _on_import(self):
        path = filedialog.askopenfilename(
            title="选择图像文件",
            filetypes=[
                ("图像文件", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"),
                ("所有文件", "*.*"),
            ]
        )
        if not path:
            return
        self._import_image_from_path(path)

    def _on_drop_files(self, paths):
        """拖拽文件回调"""
        if not self.root.winfo_exists():
            return

        selected = pick_first_supported(paths)
        if selected is not None:
            self.logger.info(f"拖拽导入: {selected}")
            self._import_image_from_path(selected)
        else:
            self.logger.warning("拖拽的文件均不支持")
            messagebox.showwarning("提示", "不支持的文件格式")

    def _on_roi_change(self, roi: Optional[RoiRect]):
        if roi is None:
            self.status_var.set("全图模式")
        else:
            self.status_var.set(f"区域模式 ({roi.x0},{roi.y0}) {roi.width}x{roi.height}")

    def _on_clear_roi(self):
        self.canvas.clear_roi()
        self.status_var.set("全图模式")

    def _on_execute(self):
        if self._original_image is None:
            messagebox.showwarning("提示", "请先导入图像")
            return

        if self._worker is not None and self._worker.is_running():
            # 已有矢量化在后台运行，避免并发启动第二条管线
            return

        valid, msg = self.param_panel.validate()
        if not valid:
            messagebox.showwarning("参数错误", msg)
            return

        params = self.param_panel.get_params()
        roi = self.canvas.get_roi()

        if roi is not None and roi.is_valid():
            x0, y0 = roi.x0, roi.y0
            sub_img = self._original_image[y0:y0 + roi.height, x0:x0 + roi.width].copy()
            roi_offset = (x0, y0)
            full_image_size = (self._original_image.shape[1],
                               self._original_image.shape[0])
            self.status_var.set(f"处理中... 区域 ({x0},{y0}) {roi.width}x{roi.height}")
        else:
            sub_img = self._original_image.copy()
            roi_offset = None
            full_image_size = None
            self.status_var.set("处理中... 全图模式")

        self.btn_exec.config(state=tk.DISABLED)
        self.btn_cancel.config(state=tk.NORMAL)
        self._last_params = params
        self._last_roi_offset = roi_offset
        self._last_full_image_size = full_image_size

        self._worker = VectorizeWorker(
            sub_img, params, self._result_queue,
            roi_offset, full_image_size
        )
        self._worker.start()
        self.root.after(100, self._poll_result)

    def _on_cancel(self):
        """请求取消正在后台执行的矢量化。"""
        if self._worker is not None and self._worker.is_running():
            self._worker.cancel()
            self.status_var.set("正在取消...")
            self.logger.info("用户请求取消矢量化")

    def _poll_result(self):
        try:
            success, result, error, roi_offset, full_image_size = \
                self._result_queue.get_nowait()
        except queue.Empty:
            self.root.after(100, self._poll_result)
            return

        self.btn_exec.config(state=tk.NORMAL)
        self.btn_cancel.config(state=tk.DISABLED)

        if not success:
            if error == CANCEL_MARKER:
                self.logger.info("矢量化已取消")
                self.status_var.set("已取消矢量化")
                return
            self.logger.error(f"矢量化失败: {error}", exc_info=True)
            messagebox.showerror("矢量化失败", error)
            self.status_var.set("矢量化失败")
            return

        if not success:
            self.logger.error(f"矢量化失败: {error}", exc_info=True)
            messagebox.showerror("矢量化失败", error)
            self.status_var.set("矢量化失败")
            return

        self._last_result = result

        if result.n_polylines == 0:
            self.logger.info("框选区域内未检测到可矢量化的内容")
            self.status_var.set("未检测到矢量内容 - 将输出空DXF")
        else:
            mode = "区域" if roi_offset else "全图"
            self.status_var.set(
                f"{mode}模式完成: 轮廓={result.n_contours} 线={result.n_polylines} "
                f"点={result.total_points} 耗时={result.timing.get('total', 0):.2f}s"
            )
            self.logger.info(
                f"矢量化完成: 轮廓={result.n_contours} 线={result.n_polylines} "
                f"点={result.total_points}"
            )

        self._auto_export()

    def _auto_export(self):
        if self._last_result is None:
            return
        path = filedialog.asksaveasfilename(
            title="保存DXF文件",
            defaultextension=".dxf",
            filetypes=[("DXF文件", "*.dxf"), ("所有文件", "*.*")]
        )
        if not path:
            self.status_var.set("已取消导出")
            return

        if os.path.exists(path):
            if not messagebox.askyesno("确认", f"文件已存在，是否覆盖？\n{path}"):
                self.status_var.set("已取消导出")
                return

        try:
            export_dxf(self._last_result, path, self._last_params,
                       self._last_roi_offset, self._last_full_image_size)
            self.status_var.set(f"已保存: {path}")
            self.logger.info(f"DXF已保存: {path}")
        except Exception as e:
            self.logger.error(f"导出失败: {e}", exc_info=True)
            messagebox.showerror("导出失败", str(e))

    def _on_export(self):
        if self._last_result is None:
            messagebox.showwarning("提示", "请先执行矢量化")
            return
        self._auto_export()

    def run(self):
        self.root.mainloop()