"""
拖拽文件接收模块

使用 tkinterdnd2 库实现跨平台文件拖拽接收（Tk 原生事件绑定）。
tkinterdnd2 不可用时自动降级，不影响按钮导入功能。
"""
import os
import traceback
from typing import Optional, Callable, List

SUPPORTED_IMAGE_EXTENSIONS: frozenset = frozenset({
    "jpg", "jpeg", "png", "bmp", "tif", "tiff",
})


def is_supported_image_path(path: str) -> bool:
    """判断路径是否为支持的图像格式（扩展名大小写不敏感）"""
    if not path or not isinstance(path, str):
        return False
    _, ext = os.path.splitext(path)
    if not ext:
        return False
    return ext.lstrip(".").lower() in SUPPORTED_IMAGE_EXTENSIONS


def _decode_path(p) -> Optional[str]:
    """将传入的路径解码为 str，失败返回 None"""
    if isinstance(p, str):
        return p
    if isinstance(p, bytes):
        for encoding in ("utf-8", "gbk", "mbcs", "latin-1"):
            try:
                return p.decode(encoding)
            except (UnicodeDecodeError, LookupError):
                continue
    return None


def pick_first_supported(paths: List[str]) -> Optional[str]:
    """从路径列表中返回首个支持格式的路径，全不支持返回 None"""
    for p in paths:
        decoded = _decode_path(p)
        if decoded is not None and is_supported_image_path(decoded):
            return decoded
    return None


def _parse_drop_data(root, event_data: str) -> List[str]:
    """解析 tkinterdnd2 的 event.data 字符串为路径列表

    tkinterdnd2 的 event.data 是字符串，多文件用空格分隔，
    含空格路径用大括号 { } 包裹。使用 root.tk.splitlist 解析。
    """
    if not event_data:
        return []
    try:
        result = root.tk.splitlist(event_data)
        return [str(p) for p in result]
    except Exception:
        return []


class DragDropHandler:
    """拖拽文件接收处理器

    封装 tkinterdnd2 的 <<Drop>> 事件绑定，提供降级能力。
    tkinterdnd2 不可用时 register 返回 False，不抛异常。
    """

    def __init__(self, logger=None):
        self._logger = logger
        self._enabled = False
        self._root = None
        self._callback = None

    @property
    def enabled(self) -> bool:
        """拖拽功能是否已启用"""
        return self._enabled

    def register(self, root, callback: Callable[[List[str]], None]) -> bool:
        """在 tk 根窗口上注册拖拽接收

        Args:
            root: tkinter Tk 根窗口（需支持 drop_target_register/bind）
            callback: 文件路径列表回调（在主线程中调用）

        Returns:
            True 表示注册成功，False 表示降级（tkinterdnd2 不可用）
        """
        self._root = root
        self._callback = callback

        try:
            import tkinterdnd2
            root.drop_target_register(tkinterdnd2.DND_FILES)
            root.dnd_bind('<<Drop>>', self._on_drop_event)
            self._enabled = True
            if self._logger:
                self._logger.info("拖拽功能已启用")
            return True
        except ImportError:
            if self._logger:
                self._logger.warning("tkinterdnd2 不可用，拖拽功能已降级，请使用按钮导入")
            return False
        except Exception as e:
            if self._logger:
                self._logger.warning(f"拖拽注册失败，已降级: {e}")
            return False

    def _on_drop_event(self, event) -> None:
        """tkinterdnd2 <<Drop>> 事件回调入口"""
        if self._root is None or self._callback is None:
            return

        try:
            paths = _parse_drop_data(self._root, event.data)
        except Exception as e:
            if self._logger:
                self._logger.error(f"解析拖拽数据失败: {e}")
            return

        if self._logger:
            self._logger.debug(f"拖拽收到路径: {paths}")

        dispatch = self._dispatch_factory(self._root, self._callback)
        dispatch(paths)

    def _dispatch_factory(self, root, callback: Callable[[List[str]], None]):
        """生成调度函数，通过 root.after 转交主线程"""

        def _dispatch(paths):
            def _run_in_main():
                try:
                    callback(paths)
                except Exception as e:
                    tb = traceback.format_exc()
                    if self._logger:
                        self._logger.error(f"拖拽回调执行失败: {e}\n{tb}")
                    try:
                        from tkinter import messagebox
                        messagebox.showerror("拖拽错误", f"{e}")
                    except Exception:
                        pass

            try:
                if root.winfo_exists():
                    root.after(0, _run_in_main)
            except Exception:
                pass

        return _dispatch