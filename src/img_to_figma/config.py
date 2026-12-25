"""All settings in one place. Override any of them with environment variables (I2F_<NAME>)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default):
    value = os.environ.get(f"I2F_{name}")
    if value is None:
        return default
    if isinstance(default, bool):
        return value.lower() in ("1", "true", "yes")
    return type(default)(value)


# Running on Vercel (it sets VERCEL=1): Linux, no GPU, no Ollama, files kept in Vercel Blob
CLOUD = _env("CLOUD", bool(os.environ.get("VERCEL")))

# Models
LLM_MODEL = _env("LLM_MODEL", "qwen3-vl:8b-instruct")   # Ollama; labels text roles + font kind
USE_LLM = _env("USE_LLM", not CLOUD)                     # False = heuristic roles only
LAMA_URL = _env("LAMA_URL", "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt")
LAMA_PATH = Path(_env("LAMA_PATH", str(ROOT / "models" / "big-lama.pt")))
LAMA_SIDE = _env("LAMA_SIDE", 768 if CLOUD else 1024)  # 768 peaks at ~1.6 GB; 1024 needs Vercel's 4 GB setting
CLOUD_WEIGHTS = Path(_env("CLOUD_WEIGHTS", str(ROOT / "cloud" / "weights")))  # made by cloud/vercel_build.py

# Folders
OUTPUT_DIR = Path(_env("OUTPUT_DIR", "/tmp/img-to-figma" if CLOUD else str(ROOT / "outputs")))

# Default Figma fonts per kind of type (the UI can override them per job)
SANS_FONT = _env("SANS_FONT", "Inter")
SERIF_FONT = _env("SERIF_FONT", "Playfair Display")
SCRIPT_FONT = _env("SCRIPT_FONT", "Dancing Script")

# Detection
MIN_OCR_CONFIDENCE = _env("MIN_OCR_CONFIDENCE", 0.3)
CLOUD_MIN_OCR_CONFIDENCE = _env("CLOUD_MIN_OCR_CONFIDENCE", 0.3)
CURRENCY = _env("CURRENCY", "₹")   # what "₴494" / "E3,994" really are; "" = leave prices as read
# Wordmarks: printed on packs or used as a logo, so they stay in the picture (comma-separated)
BRAND_NAMES = _env("BRAND_NAMES", "xtovia")
# Text smaller than this share of the image's short side stays baked into the
# background (tiny print on packaging, photos of screens…).
MIN_TEXT_HEIGHT = _env("MIN_TEXT_HEIGHT", 0.011)
COLOR_TOLERANCE = _env("COLOR_TOLERANCE", 14)        # flood fill tolerance for button/pill shapes
# Interfaces (flat colour, or many separate text blocks) skip the "main subject" cut-out
UI_FLAT_SHARE = _env("UI_FLAT_SHARE", 0.5)
UI_MIN_TEXT_BLOCKS = _env("UI_MIN_TEXT_BLOCKS", 15)
# Photos inside a UI (product shots…): regions of one exact colour larger than this share of the
# image are interface surfaces; a container where at least this share of pixels match none of
# their neighbours is a photo, and text inside it stays in the picture.
UI_SURFACE_MIN = _env("UI_SURFACE_MIN", 0.005)
UI_PHOTO_SHARE = _env("UI_PHOTO_SHARE", 0.15)
MAX_IMAGE_SIDE = _env("MAX_IMAGE_SIDE", 4096)        # Figma's image limit

# Server
API_HOST = _env("API_HOST", "127.0.0.1")
API_PORT = _env("API_PORT", 8001)
