"""Splitting recognised lines into words, shared by both text readers."""
import re

from ..schemas import Box, OcrLine

# Rating stars come back as asterisks, often glued to the score: "4.7*****", "3 * **** (1.3K)"
STARS = "*★☆✩✪⭐✦"
_STAR_RUN = re.compile(f"[{re.escape(STARS)}]{{2,}}")


def tokens(text: str):
    """(start, end) of each word, with runs of 2+ stars split off as their own token.
    A single glued asterisk stays part of its word ("*Does", "straightener*")."""
    for m in re.finditer(r"\S+", text):
        pos = m.start()
        for run in _STAR_RUN.finditer(m.group()):
            a, b = m.start() + run.start(), m.start() + run.end()
            if a > pos:
                yield pos, a
            yield a, b
            pos = b
        if pos < m.end():
            yield pos, m.end()


def _is_stars(token: str) -> bool:
    return all(c in STARS for c in token)


def split_at_stars(line: OcrLine) -> list[OcrLine]:
    """Stars are artwork: cut the line around them so they stay in the picture
    and the score / count on either side stay editable text."""
    if not any(_is_stars(w.text) for w in line.words):
        return [line]
    out, run = [], []
    for w in line.words + [None]:
        if w is not None and not _is_stars(w.text):
            run.append(w)
            continue
        if run:
            glued = w is not None and run[-1].start + len(run[-1].text) == w.start
            start, end = run[0].start, run[-1].start + len(run[-1].text)
            x0, x1 = min(r.box.x for r in run), max(r.box.x2 for r in run)
            out.append(OcrLine(
                text=line.text[start:end], confidence=line.confidence,
                box=Box(x=x0, y=line.box.y, w=max(1, x1 - x0), h=line.box.h),
                words=[r.model_copy(update={"start": r.start - start}) for r in run], glued_stars=glued))
            run = []
    return out
