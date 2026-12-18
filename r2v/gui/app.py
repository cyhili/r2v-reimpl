"""
可视化框选矢量化应用入口
"""
import sys
import os
import tempfile
import traceback
import tkinter as tk
from tkinter import Event, EventType, TclError

from .main_window import MainWindow
from .app_logger import setup_logger


def _patch_substitute():
    """Monkey-patch tkinter.BaseWidget._substitute

    Python 3.14 的 _substitute 中 e.serial = getint(nsign) 使用 getint（非容错版）。
    当虚拟事件（如 filedialog 内部 bind）的 %# 替换返回字面字符串 "%#" 时，
    getint("%#") 抛出 TclError: expected integer but got "%#"。
    修复：serial 字段改用 getint_event（容错版），与其他字段一致。
    """
    def _safe_substitute(self, *args):
        if len(args) != len(self._subst_format):
            return args
        getboolean = self.tk.getboolean
        getint = self.tk.getint

        def getint_event(s):
            try:
                return getint(s)
            except (ValueError, TclError):
                return s

        if any(isinstance(s, tuple) for s in args):
            args = [s[0] if isinstance(s, tuple) and len(s) == 1 else s
                    for s in args]
        nsign, b, f, h, k, s, t, w, x, y, A, E, K, N, W, T, X, Y, D = args
        e = Event()
        e.serial = getint_event(nsign)
        e.num = getint_event(b)
        try:
            e.focus = getboolean(f)
        except TclError:
            pass
        e.height = getint_event(h)
        e.keycode = getint_event(k)
        e.state = getint_event(s)
        e.time = getint_event(t)
        e.width = getint_event(w)
        e.x = getint_event(x)
        e.y = getint_event(y)
        e.char = A
        try:
            e.send_event = getboolean(E)
        except TclError:
            pass
        e.keysym = K
        e.keysym_num = getint_event(N)
        try:
            e.type = EventType(T)
        except ValueError:
            try:
                e.type = EventType(str(T))
            except ValueError:
                e.type = T
        try:
            e.widget = self._nametowidget(W)
        except KeyError:
            e.widget = W
        e.x_root = getint_event(X)
        e.y_root = getint_event(Y)
        try:
            e.delta = getint(D)
        except (ValueError, TclError):
            e.delta = 0
        return (e,)

    tk.BaseWidget._substitute = _safe_substitute


def _write_error_dump(tb_text):
    """将错误 traceback 写入临时目录下的转储文件，确保始终可写"""
    try:
        dump_dir = os.path.join(tempfile.gettempdir(), "r2v_error_dumps")
        os.makedirs(dump_dir, exist_ok=True)
        import datetime
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        dump_path = os.path.join(dump_dir, f"error_{ts}.txt")
        with open(dump_path, "w", encoding="utf-8") as f:
            f.write(tb_text)
        return dump_path
    except Exception:
        return None


def _install_global_excepthook(logger):
    """安装全局异常处理器，防止闪退"""

    def _excepthook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.error(f"未捕获异常:\n{tb_text}")
        dump_path = _write_error_dump(tb_text)
        try:
            from tkinter import messagebox
            detail = f"\n\n错误转储: {dump_path}" if dump_path else ""
            messagebox.showerror("程序错误", f"{exc_type.__name__}: {exc_value}\n\n详细信息已写入日志文件。{detail}")
        except Exception:
            pass

    sys.excepthook = _excepthook

    def _tk_callback_exception(self, exc, val, tb):
        tb_text = "".join(traceback.format_exception(exc, val, tb))
        logger.error(f"Tkinter回调异常:\n{tb_text}")
        dump_path = _write_error_dump(tb_text)
        try:
            from tkinter import messagebox
            detail = f"\n\n错误转储: {dump_path}" if dump_path else ""
            messagebox.showerror("界面错误", f"{exc.__name__}: {val}\n\n详细信息已写入日志文件。{detail}")
        except Exception:
            pass

    tk.Tk.report_callback_exception = _tk_callback_exception

    try:
        import tkinterdnd2
        tkinterdnd2.Tk.report_callback_exception = _tk_callback_exception
    except ImportError:
        pass


class VisualRoiApp:
    """可视化框选矢量化应用"""

    def run(self):
        logger = setup_logger()
        logger.info("应用启动")
        _patch_substitute()
        _install_global_excepthook(logger)
        window = MainWindow()
        window.run()