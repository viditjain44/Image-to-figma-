"""Corrections for prices, shared by both text readers."""
import re

from .. import config
from ..schemas import OcrLine

# ₹ comes back as the lookalike ₴ (hryvnia), or as E in "E3,994" (thousands separator required, so
# product codes such as E45 are left alone). Same length, so word offsets stay valid.
_LOOKALIKES = re.compile(r"₴(?=\s?\d)|(?<!\w)E(?=\d{1,3}(?:,\d{2,3})+)")


def fix_currency(line: OcrLine) -> None:
    if not config.CURRENCY:
        return
    fixed = _LOOKALIKES.sub(config.CURRENCY, line.text)
    if fixed != line.text:
        line.text = fixed
        for w in line.words:
            w.text = fixed[w.start:w.start + len(w.text)]
