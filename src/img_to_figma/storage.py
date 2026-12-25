"""Where conversions live in the cloud: a private Vercel Blob store.

A function's own disk is temporary and not shared, so each finished job is copied here:
    jobs/<job-id>/<file>.png          pictures (never change)
    jobs/<job-id>/doc/<time>.json     the document; every save is a new file, the newest one counts
                                      (overwriting would keep serving the old copy from cache)
    uploads/<id>/<n>                  pieces of a big upload, deleted once put together
"""
import json
import re
import time
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException

JOB_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{4}")
FILE = re.compile(r"\d{8}-\d{6}-[0-9a-f]{4}/[\w-]+\.png")
UPLOAD_ID = re.compile(r"[0-9a-f]{32}")
CHUNK = 4_000_000    # Vercel rejects request bodies over 4.5 MB
MAX_CHUNKS = 10
ACCESS = "private"


def _blob():
    from vercel.blob import sync

    return sync


def check_id(job_id: str) -> str:
    if not JOB_ID.fullmatch(job_id):
        raise HTTPException(404, "job not found")
    return job_id


def save_doc(job_id: str, data: str) -> None:
    _blob().put_blob(f"jobs/{check_id(job_id)}/doc/{time.time_ns() // 1_000_000:013d}.json", data.encode(),
                     access=ACCESS, content_type="application/json")


def save_job(job_id: str, folder: Path, data: str) -> None:
    """Pictures first, document last, so a job that shows up in the list is always complete."""
    # mask.png and blocks.json are only for debugging on the Mac
    files = [p for p in folder.glob("*.png") if p.name != "mask.png" and not p.name.startswith("upload")]
    for p in files:
        _blob().put_blob(f"jobs/{check_id(job_id)}/{p.name}", p.read_bytes(), access=ACCESS,
                         content_type="image/png")
    save_doc(job_id, data)


def load_doc(job_id: str) -> dict:
    docs = sorted(b.pathname for b in _blob().query_blobs(prefix=f"jobs/{check_id(job_id)}/doc/"))
    if not docs:
        raise HTTPException(404, "job not found")
    if docs[:-1]:  # older saves
        _blob().delete_blob(docs[:-1])
    return _read(docs[-1])


@lru_cache(maxsize=200)
def _read_text(pathname: str) -> str:
    return _blob().get_blob(pathname, access=ACCESS).body.decode()


def _read(pathname: str) -> dict:
    return json.loads(_read_text(pathname))


def recent(limit: int) -> list[dict]:
    newest: dict[str, str] = {}
    for b in _blob().query_blobs(prefix="jobs/"):
        parts = b.pathname.split("/")
        if len(parts) == 4 and parts[2] == "doc":
            newest[parts[1]] = max(newest.get(parts[1], ""), b.pathname)
    chosen = [newest[j] for j in sorted(newest, reverse=True)[:limit]]
    return [_read(p) for p in chosen]


def open_file(path: str):
    """(context manager, download) for a picture; the caller closes the context when it is sent."""
    if not FILE.fullmatch(path):
        raise HTTPException(404, "not found")
    context = _blob().stream_blob(f"jobs/{path}", access=ACCESS)
    try:
        return context, context.__enter__()
    except _blob().BlobNotFoundError:
        raise HTTPException(404, "not found") from None


def put_chunk(upload_id: str, n: int, data: bytes) -> None:
    if not UPLOAD_ID.fullmatch(upload_id) or not 0 <= n < MAX_CHUNKS or not 0 < len(data) <= CHUNK:
        raise HTTPException(400, "bad upload")
    _blob().put_blob(f"uploads/{upload_id}/{n}", data, access=ACCESS, allow_overwrite=True,
                     content_type="application/octet-stream")


def take_upload(upload_id: str, chunks: int) -> bytes:
    if not UPLOAD_ID.fullmatch(upload_id) or not 1 <= chunks <= MAX_CHUNKS:
        raise HTTPException(400, "bad upload")
    names = [f"uploads/{upload_id}/{n}" for n in range(chunks)]
    try:
        data = b"".join(_blob().get_blob(n, access=ACCESS).body for n in names)
    except _blob().BlobNotFoundError:
        raise HTTPException(400, "the upload is incomplete, please try again") from None
    _blob().delete_blob(names)
    return data
