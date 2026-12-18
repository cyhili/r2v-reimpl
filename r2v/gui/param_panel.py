"""
参数面板
"""
import tkinter as tk
from tkinter import ttk
from typing import Tuple

from ..pipeline import VectorizeParams


class ParamPanel(tk.Frame):
    """矢量化参数面板"""

    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg="#F0F4F8", **kwargs)
        self._build_ui()

    def _build_ui(self):
        style = ttk.Style()
        style.configure("Param.TLabel", background="#F0F4F8", foreground="#333333")
        style.configure("Param.TFrame", background="#F0F4F8")

        row = 0
        ttk.Label(self, text="矢量化参数", style="Param.TLabel",
                  font=("Microsoft YaHei", 10, "bold")).grid(
            row=row, column=0, columnspan=2, pady=(5, 10), sticky="w")
        row += 1

        ttk.Label(self, text="线模式:", style="Param.TLabel").grid(
            row=row, column=0, sticky="w", padx=5, pady=3)
        self.line_mode_var = tk.StringVar(value="boundary")
        ttk.Combobox(self, textvariable=self.line_mode_var,
                     values=["boundary", "center"], width=12, state="readonly").grid(
            row=row, column=1, padx=5, pady=3)
        row += 1

        ttk.Label(self, text="阈值方法:", style="Param.TLabel").grid(
            row=row, column=0, sticky="w", padx=5, pady=3)
        self.threshold_method_var = tk.StringVar(value="otsu")
        ttk.Combobox(self, textvariable=self.threshold_method_var,
                     values=["fixed", "otsu", "adaptive"], width=12, state="readonly").grid(
            row=row, column=1, padx=5, pady=3)
        row += 1

        ttk.Label(self, text="阈值:", style="Param.TLabel").grid(
            row=row, column=0, sticky="w", padx=5, pady=3)
        self.threshold_var = tk.IntVar(value=150)
        ttk.Spinbox(self, from_=0, to=255, textvariable=self.threshold_var,
                    width=10).grid(row=row, column=1, padx=5, pady=3)
        row += 1

        ttk.Label(self, text="平滑核:", style="Param.TLabel").grid(
            row=row, column=0, sticky="w", padx=5, pady=3)
        self.smooth_kernel_var = tk.IntVar(value=3)
        ttk.Spinbox(self, from_=1, to=15, textvariable=self.smooth_kernel_var,
                    width=10).grid(row=row, column=1, padx=5, pady=3)
        row += 1

        ttk.Label(self, text="简化容差:", style="Param.TLabel").grid(
            row=row, column=0, sticky="w", padx=5, pady=3)
        self.simplify_epsilon_var = tk.DoubleVar(value=2.0)
        ttk.Spinbox(self, from_=0.0, to=20.0, increment=0.5,
                    textvariable=self.simplify_epsilon_var, width=10).grid(
            row=row, column=1, padx=5, pady=3)
        row += 1

        ttk.Label(self, text="线平滑:", style="Param.TLabel").grid(
            row=row, column=0, sticky="w", padx=5, pady=3)
        self.smooth_tolerance_var = tk.DoubleVar(value=1.0)
        ttk.Spinbox(self, from_=0.0, to=10.0, increment=0.5,
                    textvariable=self.smooth_tolerance_var, width=10).grid(
            row=row, column=1, padx=5, pady=3)
        row += 1

        ttk.Label(self, text="吸附容差:", style="Param.TLabel").grid(
            row=row, column=0, sticky="w", padx=5, pady=3)
        self.snap_tolerance_var = tk.DoubleVar(value=2.0)
        ttk.Spinbox(self, from_=0.0, to=20.0, increment=0.5,
                    textvariable=self.snap_tolerance_var, width=10).grid(
            row=row, column=1, padx=5, pady=3)
        row += 1

        ttk.Label(self, text="最小线长:", style="Param.TLabel").grid(
            row=row, column=0, sticky="w", padx=5, pady=3)
        self.min_line_length_var = tk.DoubleVar(value=10.0)
        ttk.Spinbox(self, from_=0.0, to=100.0, increment=1.0,
                    textvariable=self.min_line_length_var, width=10).grid(
            row=row, column=1, padx=5, pady=3)
        row += 1

        self.enable_contrast_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(self, text="自动对比度拉伸",
                        variable=self.enable_contrast_var).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=5, pady=3)
        row += 1

        self.enable_smooth_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(self, text="线平滑",
                        variable=self.enable_smooth_var).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=5, pady=3)
        row += 1

        self.enable_snap_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(self, text="端点吸附",
                        variable=self.enable_snap_var).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=5, pady=3)
        row += 1

        self.enable_filter_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(self, text="短线过滤",
                        variable=self.enable_filter_var).grid(
            row=row, column=0, columnspan=2, sticky="w", padx=5, pady=3)

    def get_params(self) -> VectorizeParams:
        return VectorizeParams(
            line_mode=self.line_mode_var.get(),
            threshold=self.threshold_var.get(),
            threshold_method=self.threshold_method_var.get(),
            smooth_kernel=self.smooth_kernel_var.get(),
            simplify_epsilon=self.simplify_epsilon_var.get(),
            smooth_tolerance=self.smooth_tolerance_var.get(),
            snap_tolerance=self.snap_tolerance_var.get(),
            min_line_length=self.min_line_length_var.get(),
            enable_contrast_stretch=self.enable_contrast_var.get(),
            enable_smooth=self.enable_smooth_var.get(),
            enable_snap=self.enable_snap_var.get(),
            enable_filter=self.enable_filter_var.get(),
        )

    def set_params(self, params: VectorizeParams):
        self.line_mode_var.set(params.line_mode)
        self.threshold_var.set(params.threshold)
        self.threshold_method_var.set(params.threshold_method)
        self.smooth_kernel_var.set(params.smooth_kernel)
        self.simplify_epsilon_var.set(params.simplify_epsilon)
        self.smooth_tolerance_var.set(params.smooth_tolerance)
        self.snap_tolerance_var.set(params.snap_tolerance)
        self.min_line_length_var.set(params.min_line_length)
        self.enable_contrast_var.set(params.enable_contrast_stretch)
        self.enable_smooth_var.set(params.enable_smooth)
        self.enable_snap_var.set(params.enable_snap)
        self.enable_filter_var.set(params.enable_filter)

    def validate(self) -> Tuple[bool, str]:
        t = self.threshold_var.get()
        if t < 0 or t > 255:
            return (False, "阈值必须在 0~255 范围内")
        if self.line_mode_var.get() not in ("boundary", "center"):
            return (False, "线模式不合法")
        if self.threshold_method_var.get() not in ("fixed", "otsu", "adaptive"):
            return (False, "阈值方法不合法")
        return (True, "")