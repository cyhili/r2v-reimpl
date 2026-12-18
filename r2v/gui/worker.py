"""
后台矢量化执行器
"""
import threading
import queue
import numpy as np
from typing import Optional, Tuple

from ..pipeline import VectorizeParams, PipelineResult, run_pipeline_array, PipelineCancelled

# 取消哨兵：worker 放弃结果时放入队列，供 GUI 区分"取消"与"错误"。
CANCEL_MARKER = "__R2V_CANCELLED__"


class VectorizeWorker:
    """后台线程执行矢量化"""

    def __init__(self, image: np.ndarray, params: VectorizeParams,
                 result_queue: queue.Queue,
                 roi_offset: Optional[Tuple[int, int]] = None,
                 full_image_size: Optional[Tuple[int, int]] = None):
        self._image = image
        self._params = params
        self._result_queue = result_queue
        self._roi_offset = roi_offset
        self._full_image_size = full_image_size
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._cancelled = False

    def start(self):
        self._running = True
        self._cancelled = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            result = run_pipeline_array(
                self._image, self._params,
                cancel_check=lambda: self._cancelled
            )
            self._result_queue.put((
                True, result, None,
                self._roi_offset, self._full_image_size
            ))
        except PipelineCancelled:
            self._result_queue.put((
                False, None, CANCEL_MARKER,
                self._roi_offset, self._full_image_size
            ))
        except Exception as e:
            self._result_queue.put((
                False, None, str(e),
                self._roi_offset, self._full_image_size
            ))
        finally:
            self._running = False

    def cancel(self):
        """请求取消当前矢量化。

        仅置标志位；管线会在下一个阶段检查点（去噪/骨架/轮廓追踪之后）
        抛出 PipelineCancelled 并放弃结果。CPU 密集型阶段无法被即时抢占，
        但结果不会被交付。
        """
        self._cancelled = True
        self._running = False

    def is_running(self) -> bool:
        return self._running