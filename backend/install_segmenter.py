"""Install the pinned, data-only BiRefNet Lite graph at build time."""
import hashlib
from pathlib import Path
import shutil
import urllib.request

MODEL = Path(__file__).parent / "models" / "birefnet-512.onnx"
URL = "https://huggingface.co/studioludens/birefnet-lite-512/resolve/962e67969ec6acec9c19fab76acee4f5e22e990c/onnx/model.onnx"
SHA256 = "1cb0fb360dadd15af77c639085d77a9df67db0c64315560c3de005f676345ac2"


def verified(path):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == SHA256


if __name__ == "__main__" and not verified(MODEL):
    tmp = MODEL.with_suffix(".onnx.part")
    with urllib.request.urlopen(URL, timeout=120) as src, tmp.open("wb") as dest:
        shutil.copyfileobj(src, dest)
    if not verified(tmp):
        raise ValueError("BiRefNet Lite dosyası doğrulanamadı.")
    tmp.replace(MODEL)
