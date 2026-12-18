"""拖拽导入功能单元测试"""
import pytest
import sys
import os
import numpy as np
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, PropertyMock
from typing import Optional
from conftest import get_shared_tk_root, HAS_TK, HAS_TKDND

try:
    import tkinter as tk
except ImportError:
    pass


# ============================================================
# 格式校验工具测试
# ============================================================

class TestSupportedExtensions:
    def test_supported_extensions_constant(self):
        from r2v.gui.drag_drop import SUPPORTED_IMAGE_EXTENSIONS
        assert isinstance(SUPPORTED_IMAGE_EXTENSIONS, frozenset)
        assert "jpg" in SUPPORTED_IMAGE_EXTENSIONS
        assert "jpeg" in SUPPORTED_IMAGE_EXTENSIONS
        assert "png" in SUPPORTED_IMAGE_EXTENSIONS
        assert "bmp" in SUPPORTED_IMAGE_EXTENSIONS
        assert "tif" in SUPPORTED_IMAGE_EXTENSIONS
        assert "tiff" in SUPPORTED_IMAGE_EXTENSIONS
        assert len(SUPPORTED_IMAGE_EXTENSIONS) == 6


class TestIsSupportedImagePath:
    def test_case_insensitive(self):
        from r2v.gui.drag_drop import is_supported_image_path
        assert is_supported_image_path("photo.JPG") is True
        assert is_supported_image_path("photo.jpg") is True
        assert is_supported_image_path("photo.Jpg") is True
        assert is_supported_image_path("photo.PNG") is True
        assert is_supported_image_path("photo.BMP") is True
        assert is_supported_image_path("photo.TIF") is True

    def test_unsupported_formats(self):
        from r2v.gui.drag_drop import is_supported_image_path
        assert is_supported_image_path("a.pdf") is False
        assert is_supported_image_path("a.txt") is False
        assert is_supported_image_path("a.docx") is False
        assert is_supported_image_path("a.gif") is False

    def test_empty_and_no_extension(self):
        from r2v.gui.drag_drop import is_supported_image_path
        assert is_supported_image_path("") is False
        assert is_supported_image_path("noext") is False
        assert is_supported_image_path(None) is False
        assert is_supported_image_path("   ") is False


class TestPickFirstSupported:
    def test_returns_first_supported(self):
        from r2v.gui.drag_drop import pick_first_supported
        assert pick_first_supported(["a.txt", "b.jpg", "c.png"]) == "b.jpg"
        assert pick_first_supported(["x.jpg"]) == "x.jpg"

    def test_all_unsupported_returns_none(self):
        from r2v.gui.drag_drop import pick_first_supported
        assert pick_first_supported(["a.txt", "b.pdf"]) is None
        assert pick_first_supported(["a.docx"]) is None

    def test_empty_list_returns_none(self):
        from r2v.gui.drag_drop import pick_first_supported
        assert pick_first_supported([]) is None

    def test_bytes_paths_decoded(self):
        from r2v.gui.drag_drop import pick_first_supported
        result = pick_first_supported([b"a.txt", b"b.jpg"])
        assert result == "b.jpg"


# ============================================================
# _parse_drop_data 测试
# ============================================================

@pytest.mark.skipif(not HAS_TK, reason="tkinter不可用")
class TestParseDropData:
    def test_single_file(self):
        from r2v.gui.drag_drop import _parse_drop_data
        root = get_shared_tk_root()
        result = _parse_drop_data(root, "C:/path/to/file.jpg")
        assert result == ["C:/path/to/file.jpg"]

    def test_multiple_files(self):
        from r2v.gui.drag_drop import _parse_drop_data
        root = get_shared_tk_root()
        result = _parse_drop_data(root, "C:/a.jpg C:/b.png")
        assert result == ["C:/a.jpg", "C:/b.png"]

    def test_path_with_spaces(self):
        from r2v.gui.drag_drop import _parse_drop_data
        root = get_shared_tk_root()
        result = _parse_drop_data(root, "{C:/path with spaces/file.jpg}")
        assert result == ["C:/path with spaces/file.jpg"]

    def test_empty_string(self):
        from r2v.gui.drag_drop import _parse_drop_data
        root = get_shared_tk_root()
        result = _parse_drop_data(root, "")
        assert result == []

    def test_none_returns_empty(self):
        from r2v.gui.drag_drop import _parse_drop_data
        root = get_shared_tk_root()
        result = _parse_drop_data(root, None)
        assert result == []


# ============================================================
# DragDropHandler 测试
# ============================================================

@pytest.mark.skipif(not HAS_TK, reason="tkinter不可用")
class TestDragDropHandler:
    def test_register_success(self):
        from r2v.gui.drag_drop import DragDropHandler
        root = get_shared_tk_root()
        logger = MagicMock()
        callback = MagicMock()

        with patch.object(root, "drop_target_register") as mock_reg, \
             patch.object(root, "dnd_bind") as mock_dnd_bind:
            handler = DragDropHandler(logger)
            result = handler.register(root, callback)

        assert result is True
        assert handler.enabled is True
        assert mock_reg.called
        assert mock_dnd_bind.called
        bind_args = mock_dnd_bind.call_args[0]
        assert bind_args[0] == "<<Drop>>"
        logger.info.assert_called_with("拖拽功能已启用")

    def test_register_degrade_on_import_error(self):
        from r2v.gui.drag_drop import DragDropHandler
        root = get_shared_tk_root()
        logger = MagicMock()
        callback = MagicMock()

        import builtins
        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "tkinterdnd2":
                raise ImportError("No module named 'tkinterdnd2'")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=mock_import):
            handler = DragDropHandler(logger)
            result = handler.register(root, callback)

        assert result is False
        assert handler.enabled is False
        assert logger.warning.called

    def test_register_degrade_on_hook_error(self):
        from r2v.gui.drag_drop import DragDropHandler
        root = get_shared_tk_root()
        logger = MagicMock()
        callback = MagicMock()

        with patch.object(root, "drop_target_register", side_effect=Exception("register failed")):
            handler = DragDropHandler(logger)
            result = handler.register(root, callback)

        assert result is False
        assert handler.enabled is False
        assert logger.warning.called

    def test_dispatch_uses_root_after(self):
        from r2v.gui.drag_drop import DragDropHandler
        root = MagicMock()
        root.winfo_exists.return_value = 1
        root.after = MagicMock()
        root.tk.splitlist.return_value = ("test.jpg",)
        logger = MagicMock()
        callback = MagicMock()

        handler = DragDropHandler(logger)
        handler._root = root
        handler._callback = callback

        event = SimpleNamespace(data="test.jpg")
        handler._on_drop_event(event)

        assert root.after.called
        after_args = root.after.call_args[0]
        assert after_args[0] == 0


# ============================================================
# 主窗口拖拽集成测试
# ============================================================

@pytest.mark.skipif(not HAS_TK, reason="tkinter不可用")
class TestMainWindowDragDrop:
    _shared_window = None

    def _get_window(self):
        if TestMainWindowDragDrop._shared_window is None:
            from r2v.gui.main_window import MainWindow
            root = get_shared_tk_root()

            window = MainWindow.__new__(MainWindow)
            window.logger = MagicMock()
            window.root = root
            window._original_image = None
            window._result_queue = __import__("queue").Queue()
            window._worker = None
            window._last_result = None
            window._last_params = None
            window._last_roi_offset = None
            window._last_full_image_size = None
            window.canvas = MagicMock()
            window.canvas.clear_roi = MagicMock()
            window.canvas.set_image = MagicMock()
            window.status_var = tk.StringVar(value="")
            window.btn_exec = MagicMock()
            window.param_panel = MagicMock()
            window.param_panel.validate.return_value = (True, "")
            window._drop_handler = MagicMock()

            TestMainWindowDragDrop._shared_window = window
        return TestMainWindowDragDrop._shared_window

    def test_on_drop_files_all_unsupported_shows_warning(self):
        window = self._get_window()
        with patch("r2v.gui.main_window.messagebox") as mock_mb:
            window._on_drop_files(["a.txt", "b.pdf"])
            mock_mb.showwarning.assert_called_with("提示", "不支持的文件格式")

    def test_on_drop_files_bytes_paths_decoded(self):
        window = self._get_window()
        with patch.object(window, "_import_image_from_path") as mock_import:
            window._on_drop_files([b"a.txt", b"b.jpg"])
            mock_import.assert_called_with("b.jpg")

    def test_on_drop_files_loads_image(self):
        window = self._get_window()
        with patch.object(window, "_import_image_from_path") as mock_import:
            mock_import.return_value = True
            window._on_drop_files(["photo.png"])
            mock_import.assert_called_with("photo.png")

    def test_import_image_from_path_success(self):
        window = self._get_window()
        fake_img = np.zeros((50, 50), dtype=np.uint8)
        with patch("r2v.gui.main_window.load_image", return_value=fake_img), \
             patch("r2v.gui.main_window.get_image_info", return_value={"mode": "L"}), \
             patch.object(window.canvas, "set_image") as mock_set, \
             patch.object(window.canvas, "clear_roi"):
            result = window._import_image_from_path("fake.jpg")
        assert result is True
        assert window._original_image is fake_img
        mock_set.assert_called_once_with(fake_img)

    def test_import_image_from_path_resets_vectorize_state(self):
        window = self._get_window()
        window._last_result = "dummy"
        window._last_params = "dummy"
        window._last_roi_offset = (1, 2)
        window._last_full_image_size = (100, 100)

        fake_img = np.zeros((50, 50), dtype=np.uint8)
        with patch("r2v.gui.main_window.load_image", return_value=fake_img), \
             patch("r2v.gui.main_window.get_image_info", return_value={"mode": "L"}), \
             patch.object(window.canvas, "set_image"), \
             patch.object(window.canvas, "clear_roi"):
            window._import_image_from_path("fake.jpg")

        assert window._last_result is None
        assert window._last_params is None
        assert window._last_roi_offset is None
        assert window._last_full_image_size is None

    def test_import_image_from_path_file_not_found(self):
        window = self._get_window()
        with patch("r2v.gui.main_window.load_image", side_effect=FileNotFoundError), \
             patch("r2v.gui.main_window.messagebox") as mock_mb:
            result = window._import_image_from_path("nonexist.jpg")
        assert result is False
        mock_mb.showerror.assert_called_with("错误", "文件不存在")

    def test_import_image_from_path_value_error(self):
        window = self._get_window()
        with patch("r2v.gui.main_window.load_image", side_effect=ValueError("bad format")), \
             patch("r2v.gui.main_window.messagebox") as mock_mb:
            result = window._import_image_from_path("bad.xyz")
        assert result is False
        assert mock_mb.showerror.called

    def test_reset_vectorize_state(self):
        window = self._get_window()
        window._last_result = "dummy"
        window._last_params = "dummy"
        window._last_roi_offset = (1, 2)
        window._last_full_image_size = (100, 100)

        window._reset_vectorize_state()

        assert window._last_result is None
        assert window._last_params is None
        assert window._last_roi_offset is None
        assert window._last_full_image_size is None

    def test_drop_handler_registered_in_init(self):
        window = self._get_window()
        assert hasattr(window, "_drop_handler")
        assert window._drop_handler is not None