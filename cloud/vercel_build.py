"""Runs on Vercel at every deploy: builds the web editor and fetches the image models."""
import json
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "weights"
WEB = HERE.parent / "web"
REMBG = "https://github.com/danielgatis/rembg/releases/download/v0.0.0"
LAMA = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
SIZES = {"isnet-general-use.onnx": 178648008, "u2net.onnx": 175997641, "big-lama.pt": 205803670}


def fetch(url: str, to: Path) -> Path:
    want = SIZES[to.name]
    if not to.exists() or to.stat().st_size != want:
        print(f"Downloading {to.name} ({want / 1e6:.0f} MB)", flush=True)
        part = to.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        if part.stat().st_size != want:
            raise SystemExit(f"{to.name}: got {part.stat().st_size} bytes, expected {want}")
        part.rename(to)
    return to


def models() -> None:
    WEIGHTS.mkdir(exist_ok=True)
    for name in ("isnet-general-use.onnx", "u2net.onnx"):
        fetch(f"{REMBG}/{name}", WEIGHTS / name)
    if (WEIGHTS / "lama.onnx").exists():
        return
    # LaMa: the committed graph + the weights taken out of the original file (see export_lama.py)
    pt = fetch(LAMA, WEIGHTS / "big-lama.pt")
    with zipfile.ZipFile(pt) as z, open(WEIGHTS / "lama.weights", "wb") as out:
        for item in json.loads((HERE / "lama.weights.json").read_text()):
            data = z.read(item["entry"])
            if len(data) != item["size"]:
                raise SystemExit(f"Unexpected LaMa weight size in {item['entry']}")
            out.write(data)
    shutil.copy(HERE / "lama.graph.onnx", WEIGHTS / "lama.onnx")
    pt.unlink()


def web() -> None:
    npm = shutil.which("npm")
    if not npm:
        raise SystemExit("npm is not available in this build environment, so the web editor can't be built")
    subprocess.run([npm, "ci", "--no-audit", "--no-fund"], cwd=WEB, check=True)
    subprocess.run([npm, "run", "build"], cwd=WEB, check=True)
    shutil.rmtree(WEB / "node_modules", ignore_errors=True)  # not needed at run time


if __name__ == "__main__":
    models()
    web()
