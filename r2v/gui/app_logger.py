"""
应用日志配置
"""
import logging
import os
import tempfile
from pathlib import Path


def _resolve_log_dir() -> Path:
    """尝试多个位置创建日志目录，返回首个可写的路径"""
    candidates = [
        Path("logs"),
        Path(os.path.expanduser("~")) / ".r2v_logs",
        Path(tempfile.gettempdir()) / "r2v_logs",
    ]
    for d in candidates:
        try:
            d.mkdir(parents=True, exist_ok=True)
            test_file = d / ".write_test"
            test_file.write_text("ok", encoding="utf-8")
            test_file.unlink()
            return d
        except Exception:
            continue
    return Path(tempfile.gettempdir())


def setup_logger(name: str = "visual_roi_select") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)

    log_dir = _resolve_log_dir()
    log_file = log_dir / "visual_roi_select.log"

    try:
        fh = logging.FileHandler(str(log_file), encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        ))
        logger.addHandler(fh)
    except Exception:
        pass

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter(
        "[%(levelname)s] %(message)s"
    ))
    logger.addHandler(ch)
    return logger