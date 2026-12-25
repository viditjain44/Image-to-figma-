"""Text recognition on Linux (the Vercel version): PP-OCRv6 through RapidOCR, on the CPU.

Apple Vision only exists on macOS. Returns the same `OcrLine`s as `vision_ocr`.
"""
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .. import config
from ..schemas import Box, OcrLine, Word
from ..stages.text_style import CAP_HEIGHT, DESCENDERS, DESCENT, TALL, X_HEIGHT, _colors, glyph_alpha
from . import text_fix
from .vision_ocr_lines import split_at_stars, tokens

CURRENCY = "₹$€£"
MIN_CURRENCY = 0.04  # the model hesitates on ₹ (0.05-0.4) but gives it ~0 everywhere else


@lru_cache(maxsize=1)
def _engine():
    from rapidocr import RapidOCR

    return RapidOCR(params={"Global.use_cls": False, "Global.log_level": "error"})


@lru_cache(maxsize=1)
def _reader():
    """The recognition model on its own, to look at its probabilities."""
    import onnxruntime as ort
    import rapidocr

    path = next((Path(rapidocr.__file__).parent / "models").glob("*_rec_*.onnx"))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    chars = ["", *session.get_modelmeta().custom_metadata_map["character"].splitlines(), " "]
    return session, chars


def _currency_before(crop: np.ndarray, number: str) -> tuple[str, float] | None:
    """The currency sign the model saw right before `number` but was not sure enough to keep, and its
    position (0..1 across the crop). Prices are the last thing that may lose a character silently."""
    session, chars = _reader()
    h, w = crop.shape[:2]
    x = cv2.resize(crop, (max(8, round(48 * w / h)), 48))[..., ::-1].astype(np.float32) / 127.5 - 1
    probs = session.run(None, {session.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0]
    best = probs.argmax(1)
    text, steps = "", []  # decoded characters and the step each came from
    for j, i in enumerate(best):
        if i and (j == 0 or best[j - 1] != i):
            text += chars[i]
            steps.append(j)
    at = text.find(number)
    if at < 0:
        return None
    signs = [chars.index(c) for c in CURRENCY]
    first = steps[at]
    for j in range(first - 1, max(-1, first - 7), -1):
        if chars[best[j]].isalnum() and chars[best[j]].isascii():
            return None
        k = int(np.argmax(probs[j, signs]))
        if probs[j, signs[k]] >= MIN_CURRENCY:
            return CURRENCY[k], (j + 0.5) / len(best)
    return None


def _clean(text: str) -> str:
    """PP-OCR also knows pinyin and full-width forms: "Shampoǒ" -> "Shampoo", "２" -> "2"."""
    out = []
    for c in text:
        d = unicodedata.normalize("NFD", c)
        if len(d) == 2 and d[1] == "\u030c" and d[0] in "aeiouAEIOU":
            c = d[0]
        elif "\uff01" <= c <= "\uff5e":
            c = chr(ord(c) - 0xFEE0)
        out.append(c)
    return "".join(out)


def _is_icon(text: str) -> bool:
    """A lone symbol or CJK character: an icon (star, gear…) read as text. It stays in the picture."""
    t = text.strip()
    return len(t) <= 1 and not (t.isascii() and t.isalnum())


def _line_box(img: np.ndarray, full: Box, text: str) -> Box:
    """Turn the detector's loose box into one like Apple Vision's, which the later stages are tuned
    for: as wide as the glyphs, and about one em tall (0.8 above the baseline, 0.14 below).
    Falls back to the detector's height when the glyphs can't be told from the picture behind."""
    region = img[full.y:full.y2, full.x:full.x2]
    if min(region.shape[:2]) < 6:
        return full
    text_rgb, bg_rgb, _ = _colors(img, full)
    ink = glyph_alpha(img, full, text_rgb, bg_rgb) > 0.45
    share = ink.mean(axis=1)
    rows, cols = np.nonzero((share > 0.01) & (share < 0.8))[0], np.nonzero(ink.any(axis=0))[0]
    if len(rows) < 4 or len(cols) < 4:
        return full
    x0, x1 = full.x + int(cols[0]), full.x + int(cols[-1]) + 1
    if x1 - x0 < 0.8 * full.w:
        x0, x1 = full.x, full.x2
    chars = set(text)
    up = CAP_HEIGHT if chars & TALL else X_HEIGHT
    down = DESCENT if chars & DESCENDERS else 0.0
    em = (rows[-1] - rows[0] + 1) / (up + down)
    if not 0.7 <= em / full.h <= 1.35:
        return Box(x=x0, y=full.y, w=x1 - x0, h=full.h)
    baseline = full.y + rows[-1] + 1 - down * em
    y0, y1 = max(0, round(baseline - 0.8 * em)), min(img.shape[0], round(baseline + 0.14 * em))
    return Box(x=x0, y=y0, w=x1 - x0, h=max(1, y1 - y0))


def _snap(img: np.ndarray, box: Box, spans):
    """Move word edges to the real gaps between words: the model's word boxes are a few pixels off,
    which later reads as an icon followed by text ("So | does our repair.")."""
    if len(spans) < 2 or min(box.w, box.h) < 6:
        return spans
    text_rgb, bg_rgb, _ = _colors(img, box)
    empty = (glyph_alpha(img, box, text_rgb, bg_rgb) > 0.45).mean(axis=0) < 0.03
    out = [list(s) for s in spans]
    for left, right in zip(out, out[1:]):
        mid = (left[3] + right[2]) / 2 - box.x
        reach = 0.45 * box.h
        best = None
        x, stop = max(0, int(mid - reach)), min(len(empty), int(mid + reach))
        while x < stop:
            if not empty[x]:
                x += 1
                continue
            start = x
            while x < len(empty) and empty[x]:
                x += 1
            if best is None or x - start > best[1] - best[0]:
                best = (start, x)
        if best and best[1] - best[0] >= max(2, 0.1 * box.h):
            a, b = box.x + best[0], box.x + best[1]
            if a > left[2] and b < right[3]:
                left[3], right[2] = a, b
    return [tuple(s) for s in out]


def recognize(path: Path, width: int, height: int, languages: list[str] | None = None) -> list[OcrLine]:
    img = np.array(Image.open(path).convert("RGB"))
    result = _engine()(img[..., ::-1].copy(), return_word_box=True)
    if result.txts is None:
        return []

    def to_box(points) -> Box:
        p = np.asarray(points, dtype=float)
        x0, y0 = np.clip(p.min(axis=0), 0, [width - 1, height - 1])
        x1, y1 = np.clip(p.max(axis=0), 0, [width, height])
        return Box(x=round(x0), y=round(y0), w=max(1, round(x1 - x0)), h=max(1, round(y1 - y0)))

    lines: list[OcrLine] = []
    for text, score, points, parts in zip(result.txts, result.scores, result.boxes, result.word_results):
        text = re.sub(r"\s+", " ", _clean(text)).strip()
        if not text or _is_icon(text) or score < config.CLOUD_MIN_OCR_CONFIDENCE:
            continue
        full = to_box(points)
        # the box of a slightly tilted line is too tall: use the line's own height
        p = np.asarray(points, dtype=float)
        tall = (np.linalg.norm(p[3] - p[0]) + np.linalg.norm(p[2] - p[1])) / 2
        if 4 < tall < full.h:
            full = Box(x=full.x, y=round(full.cy - tall / 2), w=full.w, h=round(tall))
        box = _line_box(img, full, text)
        spans = _word_spans(text, parts, to_box, box)

        number = re.search(r"(?<![\w.,₹$€£₴%-])\d[\d,.]*", text)
        if number:
            pad = max(3, full.h // 8)
            y0, x0 = max(0, full.y - pad), max(0, full.x - pad)
            crop = img[y0:full.y2 + pad, x0:full.x2 + pad]
            found = _currency_before(crop, number.group())
            if found:
                sign, at = found
                sx = x0 + round(at * crop.shape[1])
                text, spans = _insert_sign(text, spans, number.start(), sign, sx)

        spans = _snap(img, box, spans)
        words = [Word(text=text[a:b], start=a, box=Box(x=x0, y=box.y, w=max(1, x1 - x0), h=box.h))
                 for a, b, x0, x1 in spans]
        lines.extend(split_at_stars(OcrLine(text=text, box=box, confidence=float(score), words=words)))
    for line in lines:
        text_fix.fix_currency(line)
    _engine.cache_clear()  # quick to load again, and the image models need the memory
    _reader.cache_clear()
    lines.sort(key=lambda l: (l.box.y, l.box.x))
    return lines


def _word_spans(text: str, parts, to_box, box: Box) -> list[tuple[int, int, int, int]]:
    """(start, end, x0, x1) per word. Uses the model's word boxes; when they don't line up with the
    text, shares the line's width out by character count."""
    toks = list(tokens(text))
    boxes, joined = [], ""
    for part in parts or ():
        piece = re.sub(r"\s+", "", _clean(part[0]))
        if piece:
            b = to_box(part[2])
            boxes.append((len(joined), len(joined) + len(piece), b.x, b.x2))
            joined += piece
    out = []
    if joined == re.sub(r"\s+", "", text):
        seen = 0
        for a, b in toks:
            n = b - a
            xs = []
            for s, e, x0, x1 in boxes:
                lo, hi = max(s, seen), min(e, seen + n)
                if lo < hi:
                    step = (x1 - x0) / (e - s)
                    xs += [x0 + (lo - s) * step, x0 + (hi - s) * step]
            seen += n
            out.append((a, b, max(box.x, round(min(xs))), min(box.x2, round(max(xs)))))
        if all(x1 > x0 for *_, x0, x1 in out):
            return out
    step = box.w / max(1, len(text))
    return [(a, b, round(box.x + a * step), round(box.x + b * step)) for a, b in toks]


def _insert_sign(text: str, spans, at: int, sign: str, sx: int):
    """Put a recovered currency sign in front of the number starting at `at`."""
    before, after = text[:at], text[at:]
    kept = before.rstrip()
    # the sign was sometimes read as a stray bracket or CJK character: replace that
    if kept and not kept[-1].isascii():
        before = kept[:-1]
    elif kept and kept[-1] in "[{|<" :
        before = kept[:-1]
    if before and not before.endswith(" "):
        before += " "
    new = before + sign + after
    shift = len(before) + 1 - at
    out = []
    for a, b, x0, x1 in spans:
        if b <= len(before):
            out.append((a, b, x0, min(x1, sx) if x0 < sx else x1))
        elif a <= at < b or a == at:
            out.append((len(before), b + shift, min(x0, sx), x1))
        elif a > at:
            out.append((a + shift, b + shift, x0, x1))
    return new, out
