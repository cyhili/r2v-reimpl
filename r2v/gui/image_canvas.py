"""
图像画布与鼠标框选交互
"""
import tkinter as tk
import numpy as np
from typing import Optional, Callable
from PIL import Image, ImageTk
import cv2

from .coord_mapper import RoiRect


class ImageCanvas(tk.Canvas):
    """图像显示与鼠标框选画布"""

    def __init__(self, parent, on_roi_change: Optional[Callable] = None,
                 min_roi_size: int = 2, canvas_width: int = 700,
                 canvas_height: int = 600, **kwargs):
        super().__init__(parent, width=canvas_width, height=canvas_height,
                         bg="#F0F4F8", highlightthickness=1,
                         highlightbackground="#3E7CB1", **kwargs)
        self.on_roi_change = on_roi_change
        self.min_roi_size = min_roi_size
        self.canvas_width = canvas_width
        self.canvas_height = canvas_height

        self._original_image: Optional[np.ndarray] = None
        self._display_image: Optional[ImageTk.PhotoImage] = None
        self._fit_scale: float = 1.0
        self._image_id: Optional[int] = None
        self._roi_id: Optional[int] = None
        self._roi: Optional[RoiRect] = None

        self._drag_start: Optional[tuple] = None

        self.bind("<ButtonPress-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)

    def set_image(self, img: np.ndarray):
        self._original_image = img
        self._roi = None
        self._roi_id = None
        self.delete("all")

        h, w = img.shape[:2]
        self._fit_scale = min(self.canvas_width / w, self.canvas_height / h, 1.0)
        disp_w = int(w * self._fit_scale)
        disp_h = int(h * self._fit_scale)

        if len(img.shape) == 2:
            disp = cv2.resize(img, (disp_w, disp_h))
            pil_img = Image.fromarray(disp)
        else:
            disp = cv2.resize(img, (disp_w, disp_h))
            pil_img = Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))

        self._display_image = ImageTk.PhotoImage(pil_img)
        self._image_id = self.create_image(0, 0, anchor=tk.NW,
                                            image=self._display_image)
        self.configure(scrollregion=(0, 0, disp_w, disp_h))

    def get_display_scale(self) -> float:
        return self._fit_scale

    def get_roi(self) -> Optional[RoiRect]:
        return self._roi

    def clear_roi(self):
        if self._roi_id is not None:
            self.delete(self._roi_id)
            self._roi_id = None
        self._roi = None
        if self.on_roi_change:
            self.on_roi_change(None)

    def _on_press(self, event):
        if self._original_image is None:
            return
        self._drag_start = (event.x, event.y)
        if self._roi_id is not None:
            self.delete(self._roi_id)
            self._roi_id = None
        self._roi = None

    def _on_drag(self, event):
        if self._drag_start is None:
            return
        x0, y0 = self._drag_start
        x1, y1 = event.x, event.y
        if self._roi_id is not None:
            self.delete(self._roi_id)
        self._roi_id = self.create_rectangle(
            min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1),
            outline="#2E5C8A", width=2
        )

    def _on_release(self, event):
        if self._drag_start is None or self._original_image is None:
            return
        x0, y0 = self._drag_start
        x1, y1 = event.x, event.y
        self._drag_start = None

        if abs(x1 - x0) < 2 and abs(y1 - y0) < 2:
            if self._roi_id is not None:
                self.delete(self._roi_id)
                self._roi_id = None
            return

        scale = self._fit_scale
        ox0 = int(min(x0, x1) / scale)
        oy0 = int(min(y0, y1) / scale)
        ox1 = int(max(x0, x1) / scale)
        oy1 = int(max(y0, y1) / scale)

        h, w = self._original_image.shape[:2]
        roi = RoiRect(ox0, oy0, ox1 - ox0, oy1 - oy0)
        roi = roi.clip_to((w, h))

        if not roi.is_valid(self.min_roi_size):
            if self._roi_id is not None:
                self.delete(self._roi_id)
                self._roi_id = None
            if self.on_roi_change:
                self.on_roi_change(None)
            return

        self._roi = roi
        if self.on_roi_change:
            self.on_roi_change(roi)