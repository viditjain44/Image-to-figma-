"""onnxruntime sessions for a small cloud function (2 GB): one image model in memory at a time."""
import ctypes
import gc
from pathlib import Path

_loaded: dict[str, object] = {}


def session(path: Path):
    import onnxruntime as ort

    key = str(path)
    if key not in _loaded:
        release()
        o = ort.SessionOptions()
        o.enable_cpu_mem_arena = False  # hand memory back after each run instead of pooling it
        o.enable_mem_pattern = False
        o.add_session_config_entry("session.disable_prepacking", "1")
        _loaded[key] = ort.InferenceSession(key, o, providers=["CPUExecutionProvider"])
    return _loaded[key]


def release() -> None:
    """Drop the loaded model and return freed memory to the system (glibc keeps it otherwise)."""
    _loaded.clear()
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass
