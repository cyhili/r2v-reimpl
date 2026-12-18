"""共享测试 fixtures"""
import pytest

try:
    import tkinter as tk
    HAS_TK = True
except ImportError:
    HAS_TK = False

try:
    import tkinterdnd2
    HAS_TKDND = True
except ImportError:
    HAS_TKDND = False

_shared_root = None


def get_shared_tk_root():
    global _shared_root
    if _shared_root is None:
        if HAS_TKDND:
            _shared_root = tkinterdnd2.Tk()
        else:
            _shared_root = tk.Tk()
        _shared_root.withdraw()
    return _shared_root