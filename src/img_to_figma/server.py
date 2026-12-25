"""FastAPI server used by the web UI and the Figma plugin.

Conversions run one at a time in a background thread (the models share one GPU/RAM),
so uploads queue up instead of fighting over memory.

On Vercel (config.CLOUD) there is no shared memory or disk between requests, so `/convert/stream` does
the whole conversion inside one request and reports progress as it goes, results are kept in Vercel
Blob (storage.py), and everything needs the team password (auth.py).
"""
import contextvars
import json
import queue
import shutil
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import UnidentifiedImageError
from starlette.background import BackgroundTask

from . import auth, config, pipeline, storage
from .schemas import Document

app = FastAPI(title="img-to-figma")
# Figma plugin iframes send requests with Origin "null"; the Vite dev server runs on another port.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
if not config.CLOUD:
    app.mount("/files", StaticFiles(directory=config.OUTPUT_DIR), name="files")
open_routes = APIRouter()
routes = APIRouter(dependencies=[Depends(auth.require)])

_worker = ThreadPoolExecutor(max_workers=1)
_jobs: dict[str, dict] = {}
_lock = threading.Lock()
# Cloud: one conversion per server, since two would not fit in its memory. Vercel may send several
# requests to the same server; the extra ones get BUSY and the client tries again, by then elsewhere.
_slot = threading.Lock()
BUSY = 429
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _run(job_id: str, path: Path, opts: pipeline.Options, name: str) -> None:
    job = _jobs[job_id]

    def progress(msg: str) -> None:
        with _lock:
            job["log"].append(msg)

    job["status"] = "running"
    try:
        job["document"] = pipeline.run(path, opts, job_id=job_id, source_name=name, progress=progress).model_dump()
        job["status"] = "done"
    except Exception as e:
        job["status"], job["error"] = "error", str(e)
        progress(traceback.format_exc())


@open_routes.get("/health")
def health():
    return {"ok": True, "cloud": config.CLOUD}


@open_routes.post("/login")
def login(response: Response, password: str = Form(..., max_length=200)):
    if not config.CLOUD:
        return {"token": ""}
    token = auth.sign_in(password)
    response.set_cookie(auth.COOKIE, token, max_age=auth.MAX_AGE, httponly=True, secure=True, samesite="lax")
    return {"token": token}


@open_routes.post("/logout")
def logout(response: Response):
    response.delete_cookie(auth.COOKIE, httponly=True, secure=True, samesite="lax")
    return {"ok": True}


@routes.get("/defaults")
def defaults():
    return pipeline.Options().model_dump()


@routes.post("/convert")
async def convert(image: UploadFile = File(...), options: str = Form("{}")):
    if config.CLOUD:
        raise HTTPException(400, "Use /convert/stream here")
    name = image.filename or "image.png"
    ext = Path(name).suffix.lower() or ".png"
    if ext not in IMAGE_EXTS:
        raise HTTPException(400, f"Unsupported file type {ext}")
    opts = pipeline.Options.model_validate(json.loads(options or "{}"))
    job_id = pipeline.new_job_id()
    folder = config.OUTPUT_DIR / job_id
    folder.mkdir(parents=True)
    path = folder / f"upload{ext}"
    path.write_bytes(await image.read())
    queued = sum(j["status"] in ("queued", "running") for j in _jobs.values())
    _jobs[job_id] = {"id": job_id, "status": "queued", "name": name, "log": [], "document": None, "error": ""}
    _worker.submit(_run, job_id, path, opts, name)
    return {"job_id": job_id, "position_in_queue": queued}


@routes.put("/uploads/{upload_id}/{n}")
async def upload_chunk(upload_id: str, n: int, request: Request):
    """One piece of an image too big for a single request."""
    if not config.CLOUD:
        raise HTTPException(404, "only used in the cloud version")
    data = b""
    async for part in request.stream():
        data += part
        if len(data) > storage.CHUNK:
            raise HTTPException(413, "piece too big")
    await run_in_threadpool(storage.put_chunk, upload_id, n, data)
    return {"ok": True}


@routes.post("/convert/stream")
def convert_stream(image: UploadFile | None = File(None), options: str = Form("{}"), upload_id: str = Form(""),
                   chunks: int = Form(0), name: str = Form("")):
    """Convert within this request. Answers one JSON object per line: {"log"}…, then {"document"} or
    {"error"}; {} in between keeps the connection open."""
    if not config.CLOUD:
        raise HTTPException(404, "only used in the cloud version")
    name = Path(name or (image and image.filename) or "image.png").name
    ext = Path(name).suffix.lower() or ".png"
    if ext not in IMAGE_EXTS:
        raise HTTPException(400, f"Unsupported file type {ext}")
    opts = pipeline.Options.model_validate(json.loads(options or "{}"))
    # before take_upload, which deletes the uploaded pieces: a retry still needs them
    if not _slot.acquire(blocking=False):
        raise HTTPException(BUSY, "busy")
    try:
        data = storage.take_upload(upload_id, chunks) if upload_id else image.file.read() if image else b""
        if not data:
            raise HTTPException(400, "No image received")
    except BaseException:
        _slot.release()
        raise
    job_id = pipeline.new_job_id()
    events: queue.Queue[dict | None] = queue.Queue()

    def work() -> None:
        folder = config.OUTPUT_DIR / job_id
        try:
            folder.mkdir(parents=True)
            path = folder / f"upload{ext}"
            path.write_bytes(data)
            doc = pipeline.run(path, opts, job_id=job_id, source_name=name,
                               progress=lambda m: events.put({"log": m}))
            events.put({"log": "Saving…"})
            storage.save_job(job_id, folder, doc.model_dump_json())
            events.put({"document": doc.model_dump()})
        except Exception as e:
            traceback.print_exc()  # Vercel's logs
            unreadable = isinstance(e, UnidentifiedImageError)
            events.put({"error": "This file isn't a readable image." if unreadable else f"{e.__class__.__name__}: {e}"})
        finally:
            shutil.rmtree(folder, ignore_errors=True)
            _slot.release()
            events.put(None)

    # the Blob credentials belong to this request, so the worker thread needs its context
    _worker.submit(contextvars.copy_context().run, work)

    def lines():
        while True:
            try:
                event = events.get(timeout=10)
            except queue.Empty:
                event = {}
            if event is None:
                return
            yield json.dumps(event) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@routes.get("/files/{path:path}")
def cloud_file(path: str):
    """Pictures from the private store, for signed-in people only. They never change, so browsers may
    keep them. (On the Mac, /files is a plain folder.)"""
    context, download = storage.open_file(path)
    return StreamingResponse(iter(download), media_type="image/png",
                             headers={"Cache-Control": "private, max-age=31536000, immutable",
                                      "X-Content-Type-Options": "nosniff"},
                             background=BackgroundTask(context.__exit__, None, None, None))


@routes.get("/jobs/{job_id}")
def job(job_id: str):
    if config.CLOUD:
        doc = storage.load_doc(job_id)
        return {"id": job_id, "status": "done", "name": doc["source_name"], "log": [], "document": doc, "error": ""}
    if job_id in _jobs:
        return _jobs[job_id]
    saved = config.OUTPUT_DIR / job_id / "document.json"  # finished before a server restart
    if saved.exists():
        doc = json.loads(saved.read_text())
        return {"id": job_id, "status": "done", "name": doc["source_name"], "log": [], "document": doc, "error": ""}
    raise HTTPException(404, "job not found")


@routes.get("/jobs")
def jobs(limit: int = 30):
    """Finished conversions, newest first."""
    limit = max(1, min(limit, 100))
    if config.CLOUD:
        docs = storage.recent(limit)
    else:
        saved = sorted(config.OUTPUT_DIR.glob("*/document.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        docs = [json.loads(p.read_text()) for p in saved[:limit]]
    out = []
    for doc in docs:
        out.append({"job_id": doc["job_id"], "name": doc["source_name"], "width": doc["width"],
                    "height": doc["height"], "layers": len(doc["layers"]),
                    "thumb": doc["files"]["original"]})
    return out


@routes.put("/jobs/{job_id}/document")
def save_document(job_id: str, doc: Document):
    """Save edits made in the web UI (text, sizes, colours, visibility)."""
    if config.CLOUD:
        if doc.job_id != job_id:
            raise HTTPException(404, "job not found")
        storage.save_doc(job_id, doc.model_dump_json())
        return {"ok": True}
    path = config.OUTPUT_DIR / job_id / "document.json"
    if not path.exists() or doc.job_id != job_id:
        raise HTTPException(404, "job not found")
    path.write_text(doc.model_dump_json(indent=2))
    if job_id in _jobs:
        _jobs[job_id]["document"] = doc.model_dump()
    return {"ok": True}


for part in (open_routes, routes):
    app.include_router(part, prefix="/api")  # the web editor
    app.include_router(part)                 # the Figma plugin, and Vite's proxy on the Mac

if config.CLOUD:  # one address for everything: the editor is the page itself
    _web = config.ROOT / "web" / "dist"
    if _web.exists():
        app.mount("/", StaticFiles(directory=_web, html=True), name="web")
else:
    @app.get("/", response_class=HTMLResponse)
    def home():
        """People open this port by mistake: point them to the editor."""
        return """<!doctype html><meta charset="utf-8"><title>img-to-figma API</title>
<body style="font:15px system-ui;max-width:520px;margin:15vh auto;padding:0 16px">
<h2>img-to-figma API is running ✓</h2>
<p>This port serves the editor and the Figma plugin. Open the editor at
<a href="http://localhost:5173">http://localhost:5173</a>.</p>
<p style="color:#888">Not loading? Start it with <code>cd web && npm run dev</code>
(or ⌘⇧B in VS Code).</p></body>"""
