"""Text recognition with Apple's Vision framework (built into macOS, runs on the Neural Engine).

Returns one `OcrLine` per text line, with a pixel box for the line and for each word.
"""
from pathlib import Path

import Vision
from Foundation import NSURL

from .. import config
from ..schemas import Box, OcrLine, Word
from . import text_fix
from .vision_ocr_lines import split_at_stars, tokens


def _to_px(bb, width: int, height: int) -> Box:
    """Vision boxes are normalised with the origin bottom-left."""
    (x, y), (w, h) = bb.origin, bb.size
    return Box(x=round(x * width), y=round((1 - y - h) * height), w=max(1, round(w * width)), h=max(1, round(h * height)))


def _utf16(s: str, i: int) -> int:
    return len(s[:i].encode("utf-16-le")) // 2


def recognize(path: Path, width: int, height: int, languages: list[str] | None = None) -> list[OcrLine]:
    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setUsesLanguageCorrection_(True)
    if languages:
        request.setRecognitionLanguages_(languages)
    handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(NSURL.fileURLWithPath_(str(path)), None)
    ok, error = handler.performRequests_error_([request], None)
    if not ok:
        raise RuntimeError(f"Vision text recognition failed: {error}")

    lines: list[OcrLine] = []
    for obs in request.results() or []:
        candidate = obs.topCandidates_(1)[0]
        text, confidence = str(candidate.string()), float(candidate.confidence())
        if not text.strip() or confidence < config.MIN_OCR_CONFIDENCE:
            continue
        words = []
        for a, b in tokens(text):
            start, end = _utf16(text, a), _utf16(text, b)
            rect, _ = candidate.boundingBoxForRange_error_((start, end - start), None)
            if rect is not None:
                words.append(Word(text=text[a:b], box=_to_px(rect.boundingBox(), width, height), start=a))
        line = OcrLine(text=text, box=_to_px(obs.boundingBox(), width, height), confidence=confidence, words=words)
        text_fix.fix_currency(line)
        lines.extend(split_at_stars(line))
    lines.sort(key=lambda l: (l.box.y, l.box.x))
    return lines
