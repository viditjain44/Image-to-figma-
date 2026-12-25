"""Subject masks with the same two models as rembg, without rembg: it pulls in ~300 MB of packages
(numba, scipy…) this project never uses and is slow to import, which matters on every cold start."""

import cv2
import numpy as np
from PIL import Image

from .. import config
from . import onnx_cpu

MODELS = {  # input size, mean, std
    "isnet-general-use": (1024, (0.5, 0.5, 0.5), (1.0, 1.0, 1.0)),
    "u2net": (320, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


def mask(im: Image.Image, model: str) -> np.ndarray:
    size, mean, std = MODELS[model]
    x = np.array(im.convert("RGB").resize((size, size), Image.Resampling.LANCZOS))
    x = ((x / max(x.max(), 1e-6) - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
    s = onnx_cpu.session(config.CLOUD_WEIGHTS / f"{model}.onnx")
    pred = s.run([s.get_outputs()[0].name], {s.get_inputs()[0].name: x})[0][0, 0]
    pred = (pred - pred.min()) / max(float(pred.max() - pred.min()), 1e-6)
    small = Image.fromarray((pred.clip(0, 1) * 255).astype("uint8"), mode="L")
    m = np.array(small.resize(im.size, Image.Resampling.LANCZOS))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    m = cv2.GaussianBlur(m, (5, 5), sigmaX=2, sigmaY=2, borderType=cv2.BORDER_DEFAULT)
    return np.where(m < 127, 0, 255).astype(np.uint8)
