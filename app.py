"""Entry point for Vercel (see vercel.json). On your Mac, use `uv run img-to-figma serve`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from img_to_figma.server import app  # noqa: E402

__all__ = ["app"]
