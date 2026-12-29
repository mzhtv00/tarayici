from __future__ import annotations

import re
import hmac
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from zipfile import BadZipFile, ZipFile
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from docx.shared import Pt
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from PIL import Image, UnidentifiedImageError
try:
    import pi_heif
except ImportError:
    pi_heif = None
from pydantic import BaseModel, Field
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

if __package__:
    from .scanpage import monochrome, portrait_scan, rectify, paper_outline, warp_page, portrait_turns
    from . import objects, reconstruction, retake, reading, ai_shape, mat
    from .mesh import build_stl, rescale_stl
else:
    from scanpage import monochrome, portrait_scan, rectify, paper_outline, warp_page, portrait_turns
    import objects
    import ai_shape
    import mat
    import reconstruction
    import retake
    import reading
    from mesh import build_stl, rescale_stl

ROOT = Path(__file__).resolve().parent
UPLOAD_ROOT = Path(os.environ.get("SCAN_UPLOAD_DIR", ROOT / "uploads"))
UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
MAX_BYTES = 20 * 1024 * 1024
MAX_CAPTURES = 200
MAX_SESSIONS = int(os.environ.get("SCAN_MAX_SESSIONS") or 500)
KEEP_DAYS = float(os.environ.get("SCAN_KEEP_DAYS") or 0)  # 0 keeps every scan until it is deleted by hand.
MIN_FREE_BYTES = 500 * 1024 * 1024
ACCESS_CODE = os.environ.get("SCAN_ACCESS_CODE", "").strip()
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")
if pi_heif:
    pi_heif.register_heif_opener()
    IMAGE_FORMATS += ("HEIF",)

app = FastAPI(title="Tarayıcı API", version="0.1.0")
sessions: dict[str, dict] = {}
wrong_codes: list[float] = []


class NewSession(BaseModel):
    id: str
    kind: Literal["document", "object"]


def new_session(folder: Path, kind: str) -> dict:
    return {"id": folder.name, "kind": kind, "folder": folder, "files": [],
            "views": [], "crops": {}, "crop_revision": 0, "lock": threading.RLock(),
            "ocr_lock": threading.Lock(), "status": "capturing"}


def require_access(login: HTTPBasicCredentials | None = Depends(HTTPBasic(auto_error=False))):
    """Opening a scan needs the code. An existing scan is protected by its unguessable link.

    The browser asks for the password itself. Any user name is accepted.
    """
    if not ACCESS_CODE:
        return
    now = time.monotonic()
    wrong_codes[:] = [t for t in wrong_codes if now - t < 60]
    if len(wrong_codes) >= 10:
        raise HTTPException(429, "Çok fazla yanlış deneme yapıldı. Bir dakika sonra tekrar dene.")
    if login is None or not hmac.compare_digest(login.password.encode(), ACCESS_CODE.encode()):
        if login is not None:
            wrong_codes.append(now)
        raise HTTPException(401, "Yeni tarama açmak için erişim kodu gerekli.",
                            headers={"WWW-Authenticate": 'Basic realm="Tarayici", charset="UTF-8"'})


def require_space() -> None:
    if shutil.disk_usage(UPLOAD_ROOT).free < MIN_FREE_BYTES:
        raise HTTPException(507, "Sunucu diskinde yer kalmadı. Eski taramaları sil.")


def saved_folders() -> list[Path]:
    return [p for p in UPLOAD_ROOT.iterdir() if p.is_dir() and re.fullmatch(r"[0-9a-f-]{36}", p.name)]


def remove_expired() -> None:
    if KEEP_DAYS <= 0:
        return
    limit = time.time() - KEEP_DAYS * 86400
    for folder in saved_folders():
        try:
            if max(p.stat().st_mtime for p in (folder, *folder.iterdir())) < limit:
                remove_session(get_session(folder.name))
        except (OSError, ValueError, HTTPException):
            continue  # Busy or unreadable scans are tried again later.


def remove_session(session: dict) -> None:
    """Stop running work, then take the folder out of reach before deleting its files."""
    if session.get("cancel"):
        session["cancel"].set()
    deadline = time.monotonic() + 10
    while session.get("reconstruction", {}).get("state") == "running" and time.monotonic() < deadline:
        time.sleep(.1)
    if not session["ocr_lock"].acquire(blocking=False):
        raise HTTPException(409, "Bu taramanın metni okunuyor. Bitince tekrar dene.")
    try:
        with session["lock"]:
            folder = session["folder"]
            trash = folder.with_name(folder.name + ".silinen")
            try:
                folder.rename(trash)
            except OSError as exc:
                raise HTTPException(409, "Tarama şu anda kullanılıyor. Birkaç saniye sonra tekrar dene.") from exc
            session["deleted"] = True
            sessions.pop(session["id"], None)
        shutil.rmtree(trash, ignore_errors=True)
    finally:
        session["ocr_lock"].release()


def save_views(session: dict) -> None:
    manifest = session["folder"] / "views.json"
    tmp = manifest.with_suffix(".tmp")
    tmp.write_text(json.dumps(session["views"], separators=(",", ":")), encoding="utf-8")
    tmp.replace(manifest)
    session.pop("target", None)
    if session.get("reconstruction", {}).get("state") == "running":
        session["cancel"].set()


def public_session(session: dict) -> dict:
    with session["lock"]:
        usable = [r for r in session["views"] if r["state"] == "ok" or r.get("correction")]
        sectors = {r["sector"] for r in usable if r.get("sector") is not None}
        return {"id": session["id"], "kind": session["kind"], "captures": len(session["files"]),
                "marked": sum(r.get("marks", 0) >= mat.MIN_MARKERS for r in session["views"]),
                "revision": session["crop_revision"] + sum(r.get("revision", 0) for r in session["views"]),
                "usable": len(usable), "sectors": sorted(sectors, key=int), "status": session["status"]}


@app.get("/api/health")
def health():
    return {"ok": True, "objectDetection": True, "phoneOrigin": os.getenv("SCAN_PUBLIC_URL", ""),
            "accessCode": bool(ACCESS_CODE), "heic": pi_heif is not None,
            "segmenter": "birefnet-lite-512" if objects.segmenter.available() else "u2netp"}


@app.get("/")
def api_root():
    return {"service": "Tarayıcı API", "ok": True, "health": "/api/health", "web_app": "http://localhost:5173 (development)"}


@app.get("/api/mat.pdf")
def marker_mat():
    """Printable sheet whose markers give camera positions and the real size."""
    return Response(mat.sheet_pdf(), media_type="application/pdf",
                    headers={"Content-Disposition": 'inline; filename="isaretli-kagit.pdf"'})


@app.post("/api/sessions", dependencies=[Depends(require_access)])
def create_session(payload: NewSession):
    try:
        session_id = str(uuid.UUID(payload.id))
    except ValueError as exc:
        raise HTTPException(400, "Oturum kimliği geçersiz.") from exc
    require_space()
    remove_expired()
    if len(saved_folders()) >= MAX_SESSIONS:
        raise HTTPException(507, "Kayıtlı tarama sınırına ulaşıldı. Kullanmadığın taramaları sil.")
    folder = UPLOAD_ROOT / session_id
    try:
        folder.mkdir()
    except FileExistsError as exc:
        raise HTTPException(409, "Bu oturum zaten var.") from exc
    session = new_session(folder, payload.kind)
    if payload.kind == "object":
        save_views(session)
    else:
        # A phone can open the QR link before the first capture is uploaded.
        (folder / "document.json").write_text('{"kind":"document"}', encoding="utf8")
    sessions[session_id] = session
    return public_session(session)


def get_session(session_id: str) -> dict:
    try:
        key = str(uuid.UUID(session_id))
    except ValueError as exc:
        raise HTTPException(404, "Oturum bulunamadı. Bilgisayarda yeni bir oturum aç.") from exc
    if key not in sessions:
        folder = UPLOAD_ROOT / key
        manifest = folder / "views.json"
        if not manifest.is_file():
            # Reopen saved document captures after a service restart.
            pages = sorted(folder.glob("[0-9][0-9][0-9][0-9].jpg"))
            if (pages or (folder / "document.json").is_file()) and all(
                    p.name == f"{i:04d}.jpg" for i, p in enumerate(pages, 1)):
                session = new_session(folder, "document")
                session["files"] = pages
                saved = folder / "crops.json"
                if saved.is_file():
                    session.update(json.loads(saved.read_text(encoding="utf8")))
                restore_ocr(session)
                return sessions.setdefault(key, session)
            raise HTTPException(404, "Oturum bulunamadı. Bilgisayarda yeni bir oturum aç.")
        session = new_session(folder, "object")
        session["views"] = json.loads(manifest.read_text(encoding="utf-8"))
        if (folder / "model.json").is_file():
            session["selection"] = json.loads((folder / "model.json").read_text(encoding="utf-8"))
        session["files"] = [folder / f"{r['number']:04d}.jpg" for r in session["views"]]
        sessions.setdefault(key, session)
    return sessions[key]


@app.get("/api/sessions/{session_id}")
def read_session(session_id: str):
    session = get_session(session_id)
    result = public_session(session)
    if "selection" in session:
        result["selection"] = session["selection"]
    elif session["kind"] == "object":
        with session["lock"]:
            length = reconstruction.status(session).get("measuredLength")
        if length:
            # The page fills its length box from the last selection.
            result["selection"] = dict(top=1, side=2, front=None, rotations=[0, 0, 0], length_mm=length, automatic=True)
    return result


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str):
    remove_session(get_session(session_id))
    return {"deleted": True}


@app.delete("/api/sessions/{session_id}/captures/{number}")
def delete_capture(session_id: str, number: int, revision: int):
    """Remove one photo and renumber the later ones."""
    session = get_session(session_id)
    if not session["ocr_lock"].acquire(blocking=False):
        raise HTTPException(409, "Metin okunuyor. Bitince tekrar dene.")
    try:
        with session["lock"]:
            files = session["files"]
            if public_session(session)["revision"] != revision:
                raise HTTPException(409, "Fotoğraflar başka bir ekranda değişti. Listeyi kontrol edip tekrar dene.")
            if not 1 <= number <= len(files):
                raise HTTPException(404, "Fotoğraf bulunamadı.")
            if len(files) == 1:
                raise HTTPException(409, "Son fotoğraf tek başına silinemez. Taramanın tamamını sil.")
            if session.get("reconstruction", {}).get("state") == "running" or session.get("target"):
                raise HTTPException(409, "Önce süren 3D işlemini durdur veya bölge seçimini bitir.")
            folder = session["folder"]
            # Models, depth, text and thumbnails were made with the removed photo.
            for path in folder.iterdir():
                if path.is_file() and path not in files and path.name not in {"views.json", "document.json", "crops.json"}:
                    path.unlink()
            patiently(files[number - 1].unlink)
            for i in range(number, len(files)):
                patiently(files[i].rename, files[i - 1])
            files.pop()
            for key in ("reconstruction", "selection", "model_job", "cancel"):
                session.pop(key, None)
            if session["kind"] == "object":
                removed = session["views"].pop(number - 1)
                for i, record in enumerate(session["views"], 1):
                    record["number"] = i
                    if record.get("similar", 0) >= number:
                        record["similar"] = max(1, record["similar"] - 1)
                # Keep the total growing, so a version name never returns with other photos.
                first = session["views"][0]
                first["revision"] = first.get("revision", 0) + removed.get("revision", 0) + 1
                save_views(session)
            else:
                crops = {str(int(k) - (int(k) > number)): v for k, v in session["crops"].items() if int(k) != number}
                store_crops(session, crops, session["crop_revision"] + 1)
            return public_session(session)
    finally:
        session["ocr_lock"].release()


def patiently(action, *args):
    # Windows refuses to move a photo while a browser is still downloading it.
    for attempt in range(20):
        try:
            return action(*args)
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(.1)


def store_crops(session: dict, crops: dict, revision: int) -> None:
    saved = dict(crops=crops, crop_revision=revision)
    tmp = session["folder"] / "crops.tmp"
    tmp.write_text(json.dumps(saved), encoding="utf8")
    tmp.replace(session["folder"] / "crops.json")
    session.update(saved, ocr_ready=False, ocr_token=None, status="capturing")


def object_session(session_id: str) -> dict:
    session = get_session(session_id)
    if session["kind"] != "object":
        raise HTTPException(400, "Bu işlem için obje oturumu aç.")
    return session


def decode_upload(file: UploadFile, limit: int, longest: int) -> np.ndarray:
    data = file.file.read(limit + 1)
    if not data or len(data) > limit:
        raise HTTPException(413, "Görüntü boş veya boyut sınırını aşıyor.")
    try:
        # The content decides the format. Phones often send a missing or wrong type name.
        with Image.open(io.BytesIO(data), formats=IMAGE_FORMATS) as source:
            if source.width * source.height > 50_000_000:
                raise HTTPException(413, "Görüntü 50 megapikselden büyük.")
            edge = max(source.size)
            heif = np.asarray(source.convert("RGB"))[:, :, ::-1].copy() if source.format == "HEIF" else None
    except UnidentifiedImageError as exc:
        if data[4:8] == b"ftyp" and not pi_heif:
            raise HTTPException(415, "HEIC desteği kurulu değil. Sunucuda pip install -r requirements.txt çalıştır.") from exc
        raise HTTPException(415, "Görsel okunamadı. JPEG, PNG, WebP veya HEIC dosyası seç.") from exc
    except (ValueError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Görsel okunamadı. Dosya bozuk olabilir.") from exc
    mode = (cv2.IMREAD_REDUCED_COLOR_4 if edge >= 4 * longest else
            cv2.IMREAD_REDUCED_COLOR_2 if edge >= 2 * longest else cv2.IMREAD_COLOR)
    image = heif if heif is not None else cv2.imdecode(np.frombuffer(data, np.uint8), mode)
    if image is None:
        raise HTTPException(400, "Görsel okunamadı. Dosya bozuk olabilir.")
    ratio = longest / max(image.shape[:2])
    if ratio < 1:
        image = cv2.resize(image, (max(1, round(image.shape[1] * ratio)), max(1, round(image.shape[0] * ratio))),
                           interpolation=cv2.INTER_AREA)
    return image


def jpeg(image: np.ndarray, quality: int) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise HTTPException(400, "Görüntü işlenemedi.")
    return encoded.tobytes()


def visible_view(record: dict) -> dict:
    view = {key: value for key, value in record.items() if key not in {"signature", "correction"}}
    if record.get("correction"):
        view.update(record["correction"], state="ok", corrected=True)
        view.pop("similar", None)
    return view


@app.post("/api/sessions/{session_id}/preview")
def preview(session_id: str, file: UploadFile = File(...)):
    session = object_session(session_id)
    result = objects.analyze(decode_upload(file, 512 * 1024, 432), detailed=False)
    with session["lock"]:
        return visible_view(objects.classify(result, session["views"]))


@app.post("/api/sessions/{session_id}/captures")
def add_capture(session_id: str, file: UploadFile = File(...), sector: str = Form("upload"),
                automatic: bool = Form(False)):
    session = get_session(session_id)
    is_object = session["kind"] == "object"
    if is_object and sector != "upload" and sector not in {str(i) for i in range(24)}:
        raise HTTPException(422, "Geçersiz kamera açısı.")
    if len(session["files"]) >= MAX_CAPTURES:
        raise HTTPException(409, f"Bir taramada en fazla {MAX_CAPTURES} fotoğraf olabilir.")
    require_space()
    image = decode_upload(file, MAX_BYTES, 1920 if is_object else 8192)
    found = mat.detect(image) if is_object else None
    marks = len(found[0]) if is_object else 0
    detection = mat.find_subject(image, found, objects.analyze) if is_object else None
    encoded = jpeg(image, 92)
    # Analysis runs in FastAPI's worker pool. Only numbering and commits are serial.
    with session["lock"]:
        if session.get("deleted"):
            raise HTTPException(404, "Bu tarama silindi.")
        if session.get("target"):
            raise HTTPException(409, "Bölge seçili. Bölge çekimini kullan veya seçimi bitir.")
        number = len(session["files"]) + 1
        path = session["folder"] / f"{number:04d}.jpg"
        if detection is not None:
            result = objects.classify(detection, session["views"])
            if automatic and result["state"] != "ok":
                return {**public_session(session), "view": visible_view(result)}
            record = {**result, "number": number, "sector": None if sector == "upload" else sector,
                      "size": image.shape[1::-1], "marks": marks, "photo": uuid.uuid4().hex[:8]}
            path.write_bytes(encoded)
            session["views"].append(record)
            try:
                save_views(session)
            except OSError:
                session["views"].pop()
                raise
            session["files"].append(path)
            return {**public_session(session), "view": visible_view(record)}
        path.write_bytes(encoded)
        session["files"].append(path)
        session["ocr_ready"] = False
        session["ocr_token"] = None
        session["status"] = "capturing"
        return public_session(session)


@app.get("/api/sessions/{session_id}/views")
def views(session_id: str, after: int = 0):
    session = object_session(session_id)
    with session["lock"]:
        return [visible_view(record) for record in session["views"][max(after, 0):]]


@app.get("/api/sessions/{session_id}/views/{number}/image")
def view_image(session_id: str, number: int, full: bool = False):
    session = object_session(session_id)
    if number < 1 or number > len(session["files"]):
        raise HTTPException(404, "Fotoğraf bulunamadı.")
    original = session["files"][number - 1]
    if full:
        return FileResponse(original, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})
    thumb = original.with_suffix(".thumb.jpg")
    if not thumb.is_file():
        image = cv2.imread(str(original), cv2.IMREAD_REDUCED_COLOR_2)
        if image is None:
            raise HTTPException(404, "Fotoğraf okunamadı.")
        ratio = min(1., 360 / max(image.shape[:2]))
        size = tuple(max(1, round(edge * ratio)) for edge in image.shape[1::-1])
        content = jpeg(cv2.resize(image, size, interpolation=cv2.INTER_AREA), 82)
        with session["lock"]:
            if not thumb.exists():
                thumb.write_bytes(content)
    return FileResponse(thumb, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


def read_correction(file: UploadFile, size: tuple[int, int]) -> dict:
    data = file.file.read(2_000_001)
    if len(data) > 2_000_000:
        raise HTTPException(413, "Düzeltme dosyası çok büyük.")
    try:
        with Image.open(io.BytesIO(data), formats=("PNG",)) as image:
            if image.size != tuple(size) or max(size) > 1920 or "A" not in image.getbands():
                raise HTTPException(422, "Düzeltmenin boyutları veya biçimi fotoğrafa uymuyor.")
            mask = (np.asarray(image.getchannel("A")) >= 128).astype(np.uint8)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "Düzeltme okunamadı.") from exc
    try:
        return objects.corrected_outline(mask)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.put("/api/sessions/{session_id}/views/{number}/mask")
@app.delete("/api/sessions/{session_id}/views/{number}/mask")
def edit_mask(session_id: str, number: int, request: Request, revision: int = 0,
              mask: UploadFile | None = File(None)):
    session = object_session(session_id)
    with session["lock"]:
        if not 1 <= number <= len(session["views"]):
            raise HTTPException(404, "Fotoğraf bulunamadı.")
        size = session["views"][number - 1]["size"]
    correction = None
    if request.method == "PUT":
        if mask is None:
            raise HTTPException(422, "Düzeltme gönderilmedi.")
        correction = read_correction(mask, size)
    with session["lock"]:
        previous = session["views"][number - 1]
        if previous.get("revision", 0) != revision:
            raise HTTPException(409, "Kare başka bir ekranda değişti. Kapatıp tekrar aç.")
        # Keep the original detection and signature so reset never needs inference.
        updated = {**previous, "revision": revision + 1}
        if correction:
            updated["correction"] = correction
        else:
            updated.pop("correction", None)
        session["views"][number - 1] = updated
        try:
            save_views(session)
        except OSError:
            session["views"][number - 1] = previous
            raise
        return visible_view(updated)


@app.get("/api/sessions/{session_id}/reconstruction")
def reconstruction_status(session_id: str):
    session = object_session(session_id)
    with session["lock"]:
        return {**reconstruction.status(session), "target": session.get("target")}


def ready_model(session, key, generation):
    job = reconstruction.status(session)
    if job["state"] != "ready" or job["key"] != key or job["generation"] != generation:
        raise HTTPException(409, "Model değişti. Güncel modeli bekle ve yeniden seç.")
    return reconstruction.output(session["folder"], key, generation)


@app.get("/api/sessions/{session_id}/reconstruction/quality")
def quality_map(session_id: str, key: str, generation: int):
    session = object_session(session_id)
    with session["lock"]:
        path = ready_model(session, key, generation)
    return Response(path.with_suffix(".bin").read_bytes(), media_type="application/octet-stream")


@app.post("/api/sessions/{session_id}/reconstruction/target")
def select_region(session_id: str, key: str, generation: int, face: int | None = None):
    session = object_session(session_id)
    with session["lock"]:
        path = ready_model(session, key, generation)
        if session["reconstruction"].get("fallback"):
            raise HTTPException(409, "Yaklaşık modelde bölge seçilemez. Önce ayrıntılı modeli oluştur.")
        with np.load(path.with_suffix(".npz")) as mesh, np.load(path.parent / f"references-{key}.npz") as archive:
            vertices, faces = mesh["vertices"], mesh["faces"]
            try:
                if face is None:
                    face = retake.suggest_face(vertices, faces, mesh["quality"])
                if not 0 <= face < len(faces):
                    raise HTTPException(422, "Yüzey seçimi geçersiz.")
                refs, _, _ = retake.references(archive, vertices, faces, face)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            _, number, _, _, uv = refs[0]
            session["target"] = dict(token=uuid.uuid4().hex, face=face, number=number, uv=uv.tolist(),
                                     radius=retake.RADIUS / np.ptp(vertices[:, 1]), shots=0)
            return session["target"]


@app.delete("/api/sessions/{session_id}/reconstruction/target/{token}")
def clear_region(session_id: str, token: str):
    session = object_session(session_id)
    with session["lock"]:
        if session.get("target", {}).get("token") == token:
            session.pop("target")
        return {"target": session.get("target")}


@app.post("/api/sessions/{session_id}/reconstruction/target/{token}")
def patch_region(session_id: str, token: str, file: UploadFile = File(...)):
    session = object_session(session_id)
    image = decode_upload(file, MAX_BYTES, 1920)
    folder = session["folder"]
    with session["lock"]:
        target = session.get("target")
        if not target or token != target["token"] or target.get("busy"):
            raise HTTPException(409, "Bölge değişti veya işleniyor. Tekrar kontrol et.")
        job = reconstruction.status(session)
        key, generation = job["key"], job["generation"]
        path = ready_model(session, key, generation)
        target["busy"] = True
    try:
        for n in range(1, generation + 1):
            prior = cv2.imread(str(reconstruction.output(folder, key, n).with_suffix(".jpg")))
            if prior is not None and prior.shape == image.shape and np.mean(cv2.absdiff(prior, image)) < 4:
                raise ValueError("Bu açı zaten işlendi. Biraz yana geçip tekrar çek.")
        with np.load(path.with_suffix(".npz")) as mesh, np.load(folder / f"references-{key}.npz") as archive:
            v, f, q = mesh["vertices"], mesh["faces"], mesh["quality"]
            count = retake.update(folder, archive, v, f, q, target["face"], image)
            if not count:
                raise ValueError("Ölçülebilir değişiklik yok. Biraz yana geçip tekrar çek.")
        with session["lock"]:
            if session.get("target") is not target or reconstruction.status(session) is not job:
                raise HTTPException(409, "Bölge değişti. Bu çekim uygulanmadı.")
            report = dict(job, generation=generation + 1, updated=count)
            reconstruction.output(folder, key, generation + 1).with_suffix(".jpg").write_bytes(jpeg(image, 95))
            session["reconstruction"] = reconstruction.publish_surface(folder, report, v, f, q)
            target["shots"] += 1
            return report
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        with session["lock"]:
            target["busy"] = False


@app.get("/api/sessions/{session_id}/ai-model")
@app.post("/api/sessions/{session_id}/ai-model")
def ai_model(session_id: str, request: Request, key: str):
    session = object_session(session_id)
    with session["lock"]:
        if key != reconstruction.version(session["views"]):
            raise HTTPException(409, "Çekimler değişti. Güncel kareleri bekle.")
        folder = session["folder"]
        meta = folder / f"outline-v5-{key}.json"
        if meta.is_file() and meta.with_suffix(".stl").is_file():
            return json.loads(meta.read_text(encoding="utf8"))
        if request.method == "GET":
            return None
        views = [visible_view(v) for v in session["views"]]
        if not reconstruction.gpu.acquire(blocking=False):
            raise HTTPException(409, "Başka bir model işleniyor. Tamamlanınca tekrar dene.")
    try:
        data, info = ai_shape.build(views, session["files"][:len(views)])
        with session["lock"]:
            if key != reconstruction.version(session["views"]):
                raise HTTPException(409, "Kareler değişti. Modeli yeniden oluştur.")
            (folder / f"outline-v5-{key}.stl").write_bytes(data)
            temp = meta.with_suffix(".tmp")
            temp.write_text(json.dumps(info), encoding="utf8")
            temp.replace(meta)
            return info
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        reconstruction.gpu.release()


@app.get("/api/sessions/{session_id}/ai-model/stl")
def ai_download(session_id: str, key: str, length_mm: float = 100):
    session = object_session(session_id)
    with session["lock"]:
        if key != reconstruction.version(session["views"]) or not 0 < length_mm <= 5000:
            raise HTTPException(409, "Model sürümünü ve boyutu kontrol et.")
        path = session["folder"] / f"outline-v5-{key}.stl"
        if not path.is_file() or not path.with_suffix(".json").is_file():
            raise HTTPException(404, "Önce dış sınır modelini oluştur.")
        return Response(rescale_stl(path.read_bytes(), length_mm), media_type="model/stl",
                        headers={"Content-Disposition": f'attachment; filename="obje-{session_id[:8]}-dis-sinir.stl"'})


@app.post("/api/sessions/{session_id}/reconstruction")
def start_reconstruction(session_id: str):
    session = object_session(session_id)
    with session["lock"]:
        previous = reconstruction.status(session)
        if previous["state"] == "running" or (previous["state"] == "ready" and not previous.get("fallback")):
            return previous
        views = [visible_view(record) for record in session["views"]]
        if sum(bool(view.get("outline")) for view in views) < 4:
            raise HTTPException(422, "En az dört karede nesne sınırı gerekli. Eksik yerleri Düzelt ile işaretle.")
        result = reconstruction.start(session, views)
        if result is None:
            raise HTTPException(409, "Başka bir tarama işleniyor. Biraz sonra tekrar dene.")
        return result


@app.delete("/api/sessions/{session_id}/reconstruction")
def stop_reconstruction(session_id: str):
    session = object_session(session_id)
    with session["lock"]:
        if session.get("cancel"):
            session["cancel"].set()
        return reconstruction.status(session)


@app.get("/api/sessions/{session_id}/reconstruction/stl")
def download_reconstruction(session_id: str, key: str, length_mm: float = 100, generation: int | None = None):
    session = object_session(session_id)
    if not 0 < length_mm <= 5000:
        raise HTTPException(422, "Uzunluk 0 ile 5000 mm arasında olmalı.")
    with session["lock"]:
        job = reconstruction.status(session)
        if job["state"] != "ready" or job["key"] != key:
            raise HTTPException(409, "Fotoğraflar değişti. Modeli yeniden oluştur.")
        path = ready_model(session, key, job["generation"] if generation is None else generation)
    return Response(rescale_stl(path.read_bytes(), length_mm), media_type="model/stl",
                    headers={"Content-Disposition": f'attachment; filename="obje-{session_id[:8]}-detay.stl"'})


class ModelRequest(BaseModel):
    top: int
    side: int
    front: int | None = None
    rotations: tuple[Literal[0, 1, 2, 3], Literal[0, 1, 2, 3], Literal[0, 1, 2, 3]] = (0, 0, 0)
    length_mm: float = Field(default=100, gt=0, le=5000)
    automatic: bool = False


@app.post("/api/sessions/{session_id}/stl")
def make_model(session_id: str, selection: ModelRequest, remember: bool = True):
    session = object_session(session_id)
    indices = [selection.top, selection.side]
    if selection.front is not None:
        indices.append(selection.front)
    with session["lock"]:
        if len(set(indices)) != len(indices) or any(i < 1 or i > len(session["views"]) for i in indices):
            raise HTTPException(422, "Her görünüş için farklı bir fotoğraf seç.")
        records = [visible_view(session["views"][i-1]) for i in indices]
        if remember:
            job = session["model_job"] = object()
    if any(record["state"] != "ok" for record in records):
        raise HTTPException(422, "Sınırları belirgin olan kareleri seç.")
    try:
        content = build_stl(records[0], records[1], records[2] if len(records) == 3 else None,
                            list(selection.rotations), selection.length_mm)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    with session["lock"]:
        if remember and session["model_job"] is job:
            tmp = session["folder"] / "model.tmp"
            tmp.write_text(selection.model_dump_json(), encoding="utf-8")
            tmp.replace(tmp.with_suffix(".json"))
            session["selection"] = selection.model_dump()
    return Response(content, media_type="model/stl",
                    headers={"Content-Disposition": f'attachment; filename="obje-{session_id[:8]}.stl"'})




def restore_ocr(session):
    archive = session["folder"] / "ocr.zip"
    if not archive.is_file():
        return
    try:
        with ZipFile(archive) as saved:
            record = json.loads(saved.read("review.json"))
            if (record["revision"] == session["crop_revision"]
                    and len(record["pages"]) == len(session["files"])):
                session.update(readings=record["pages"], mode=record["mode"],
                               ocr_token=record["token"], ocr_ready=True, status="ready")
    except (BadZipFile, ValueError, KeyError, OSError):
        # A damaged cache must not prevent reopening the original photos.
        return


def run_ocr(session: dict, mode=None, corrections=None) -> None:
    with session["lock"]:
        if session.get("ocr_ready") and corrections is None and mode in (None, session.get("mode")):
            return
        pages = tuple(session["files"])
        mode = mode or session.get("mode", "auto")
        if corrections is not None and (not session.get("ocr_ready") or len(corrections) != len(pages)):
            raise HTTPException(409, "Sayfalar değişti. Yeniden tara.")
    if not pages:
        raise HTTPException(400, "Önce en az bir sayfa ekle.")
    tesseract = os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
    if not tesseract:
        raise HTTPException(503, "Metin tanıma için sunucuda Tesseract ve Türkçe dil verisi (tur) kurulu olmalı.")
    language = os.environ.get("TESSERACT_LANG", "tur+eng")
    temp_root = Path(tempfile.mkdtemp(prefix="ocr-", dir=session["folder"]))
    readings = []
    ocr_pages: list[tuple[Path, list[dict[str, str]], int, int]] = []
    try:
        for index, path in enumerate(pages, start=1):
            image = cv2.imread(str(path))
            if image is None:
                raise HTTPException(422, f"{index}. sayfa açılamadı.")
            if corrections is None:
                page, turns = crop_page(image, session["crops"].get(str(index)))
                gray, words, info = reading.read_page(page, tesseract, language, mode, turns=turns)
            else:
                prior = session["readings"][index-1]
                value = corrections[index-1]
                kind, language = reading.classify(value)
                info = dict(text=value, kind=kind, language=language, angle=prior["angle"],
                            original=prior.get("original", prior["text"]),
                            uncertain=[], review=False, engine="Düzenlendi")
                gray, words = None, []
            readings.append(info)
            input_path = temp_root / f"page-{index:04d}.png"
            if words:
                cv2.imwrite(str(input_path), monochrome(gray))
            ocr_pages.append((input_path, words, gray.shape[1] if words else 0, gray.shape[0] if words else 0))

        output = io.BytesIO()
        pdf = canvas.Canvas(output, pagesize=A4, pageCompression=1)
        page_w, page_h = A4
        font_path = next((candidate for candidate in (
            Path(os.environ.get("OCR_FONT", "")),
            Path("C:/Windows/Fonts/arial.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ) if str(candidate) and candidate.is_file()), None)
        font_name = "Helvetica"
        if font_path:
            font_name = "ScanOCRUnicode"
            if font_name not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(font_name, str(font_path)))
        body_font = font_name
        mono_path = next((p for p in (Path("C:/Windows/Fonts/consola.ttf"),
                          Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")) if p.is_file()), None)
        if mono_path and "ScanMono" not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont("ScanMono", str(mono_path)))
        for info, (input_path, words, image_w, image_h) in zip(readings, ocr_pages):
            font_name = "ScanMono" if mono_path and info["kind"] == "Kod" else body_font
            if not words:
                # A vision model has no reliable word boxes. Typeset selectable text.
                y = page_h - 36
                pdf.setFont(font_name, 10)
                for line in info["text"].expandtabs(4).splitlines():
                    start, width = 0, 0
                    indent = min(150, pdfmetrics.stringWidth(line[:len(line)-len(line.lstrip())],font_name,10))
                    for pos, char in enumerate(line):
                        advance = pdfmetrics.stringWidth(char, font_name, 10)
                        if width + advance > page_w - 64:
                            pdf.drawString(32 + (indent if start else 0), y, line[start:pos])
                            start, width, y = pos, indent, y - 14
                            if y < 32:
                                pdf.showPage()
                                pdf.setFont(font_name, 10)
                                y = page_h - 36
                        width += advance
                    pdf.drawString(32 + (indent if start else 0), y, line[start:])
                    y -= 14
                    if y < 32:
                        pdf.showPage()
                        pdf.setFont(font_name, 10)
                        y = page_h - 36
                pdf.showPage()
                continue
            scale = min((page_w - 36) / image_w, (page_h - 36) / image_h)
            draw_w, draw_h = image_w * scale, image_h * scale
            offset_x, offset_y = (page_w - draw_w) / 2, (page_h - draw_h) / 2
            pdf.drawImage(ImageReader(str(input_path)), offset_x, offset_y, draw_w, draw_h, preserveAspectRatio=True)
            text_layer = pdf.beginText()
            text_layer.setTextRenderMode(3)  # invisible, but searchable/selectable in PDF viewers
            for word in words:
                x = offset_x + int(word["left"]) * scale
                y = offset_y + (image_h - int(word["top"]) - int(word["height"]) * 0.15) * scale
                font_size = max(2, min(36, int(word["height"]) * scale))
                text_layer.setTextOrigin(x, y)
                text_layer.setFont(font_name, font_size)
                text_layer.textOut(word["text"])
            pdf.drawText(text_layer)
            pdf.showPage()
        pdf.save()
        extracted_pages = [r["text"] for r in readings]
        word = Document()
        word.add_heading("Taranan belge — OCR metni", level=1)
        for index, text in enumerate(extracted_pages):
            if index:
                word.add_page_break()
            word.add_heading(f"Sayfa {index + 1}", level=2)
            paragraph = word.add_paragraph()
            info = readings[index]
            weak = set(info["uncertain"])
            for token in re.findall(r"\s+|\S+", text.expandtabs(4) or "Bu sayfada okunabilir metin algılanamadı."):
                run = paragraph.add_run(token)
                if info["kind"] == "Kod":
                    run.font.name = "Consolas"
                    run.font.size = Pt(9)
                if token in weak:
                    run.font.highlight_color = WD_COLOR_INDEX.YELLOW
        word.save(temp_root / "document.docx")
        token = uuid.uuid4().hex
        # Publish the three formats and editable transcript as one version.
        archive = temp_root / "ocr.zip"
        with ZipFile(archive, "w") as saved:
            saved.writestr("review.json", json.dumps(dict(pages=readings, mode=mode,
                            revision=session["crop_revision"], token=token)))
            saved.writestr("document.pdf", output.getvalue())
            saved.writestr("document.txt", "\n\n--- Sayfa sonu ---\n\n".join(extracted_pages))
            saved.write(temp_root / "document.docx", "document.docx")
        with session["lock"]:
            if len(pages) == len(session["files"]):
                archive.replace(session["folder"] / "ocr.zip")
                session.update(readings=readings, mode=mode, ocr_token=token)
                session["ocr_ready"] = True
                session["status"] = "ready"
            else:
                raise HTTPException(409, "Tarama sırasında sayfa eklendi. Yeniden tara.")
    except FileNotFoundError as exc:
        if exc.filename != tesseract and exc.filename is not None:
            raise
        raise HTTPException(503, "Tesseract başlatılamadı. TESSERACT_CMD yolunu kontrol edin.") from exc
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "Metin okuma zaman sınırını aştı. Daha az sayfayla tekrar dene.") from exc
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


@app.get("/api/sessions/{session_id}/pages/{number}")
def source_page(session_id: str, number: int):
    session = get_session(session_id)
    with session["lock"]:
        if session["kind"] != "document" or not 1 <= number <= len(session["files"]):
            raise HTTPException(404, "Sayfa bulunamadı.")
        return FileResponse(session["files"][number-1], media_type="image/jpeg",
                            headers={"Cache-Control": "private, no-store"})


class PageCrop(BaseModel):
    corners: list[tuple[float, float]] | None = Field(default=None, min_length=4, max_length=4)
    turns: int | None = Field(default=None, ge=0, le=3)
    revision: int = Field(ge=0)


def crop_source(session_id, number):
    session = get_session(session_id)
    with session["lock"]:
        if session["kind"] != "document" or not 1 <= number <= len(session["files"]):
            raise HTTPException(404, "Sayfa bulunamadı.")
        path = session["files"][number-1]
    image = cv2.imread(str(path))
    if image is None:
        raise HTTPException(422, "Sayfa açılamadı.")
    return session, image


def crop_page(image, settings):
    settings = settings or {}
    points = settings.get("corners")
    if points is None:
        return rectify(image), settings.get("turns")
    unit = np.array(points, dtype=np.float32)
    if not np.isfinite(unit).all() or np.any(unit < 0) or np.any(unit > 1):
        raise HTTPException(422, "Köşeler fotoğrafın içinde olmalı.")
    h,w = image.shape[:2]
    quad = unit * np.float32([w-1,h-1])
    if (not cv2.isContourConvex(quad) or cv2.contourArea(quad, oriented=True)<.01*w*h
            or np.min(np.linalg.norm(quad-np.roll(quad,1,axis=0),axis=1))<32):
        raise HTTPException(422, "Köşeler kesişmemeli veya birbirine çok yakın olmamalı.")
    return warp_page(image,quad), settings.get("turns")


@app.get("/api/sessions/{session_id}/pages/{number}/crop")
def crop_info(session_id: str, number: int):
    session,image = crop_source(session_id,number)
    outline = paper_outline(image)
    h,w = image.shape[:2]
    if outline is None:
        corners = [[0,0],[1,0],[1,1],[0,1]]
        page = image
    else:
        corners = np.clip(outline[0]/[w-1,h-1],0,1).tolist()
        page = warp_page(image,*outline)
    auto = portrait_turns(monochrome(page,clean_corners=True))
    with session["lock"]:
        return dict(automatic=corners, detected=outline is not None, autoTurns=auto,
                    saved=session["crops"].get(str(number)),revision=session["crop_revision"])


@app.post("/api/sessions/{session_id}/pages/{number}/preview")
def crop_preview(session_id: str, number: int, crop: PageCrop):
    _,image = crop_source(session_id,number)
    page,turns = crop_page(image,crop.model_dump())
    preview = portrait_scan(page,turns)
    scale = min(1.,1200/max(preview.shape))
    if scale < 1:
        preview = cv2.resize(preview,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    return Response(cv2.imencode(".png",preview)[1].tobytes(),media_type="image/png",
                    headers={"Cache-Control":"private, no-store"})


@app.put("/api/sessions/{session_id}/pages/{number}/crop")
def save_crop(session_id: str, number: int, crop: PageCrop):
    session,image = crop_source(session_id,number)
    settings = crop.model_dump(exclude={"revision"})
    crop_page(image,settings)
    with session["ocr_lock"], session["lock"]:
        if session["crop_revision"] != crop.revision:
            raise HTTPException(409, "Sayfa başka bir cihazda değişti. Yeniden yükle.")
        crops = session["crops"].copy()
        if crop.corners is None and crop.turns is None:
            crops.pop(str(number),None)
        else:
            crops[str(number)] = settings
        store_crops(session, crops, crop.revision + 1)
        return {"revision":session["crop_revision"]}


@app.get("/api/sessions/{session_id}/image-pdf")
def image_pdf(session_id: str):
    """Export upright black-and-white pages without transcription."""
    session = get_session(session_id)
    with session["lock"]:
        if session["kind"] != "document" or not session["files"]:
            raise HTTPException(400, "Önce belge oturumuna bir sayfa ekle.")
        pages = tuple(session["files"])
        crops = session["crops"]
    output = io.BytesIO()
    pdf = canvas.Canvas(output, pageCompression=1)
    uncropped = []
    for number, path in enumerate(pages, 1):
        image = cv2.imread(str(path))
        if image is None:
            raise HTTPException(422, f"{number}. sayfa açılamadı.")
        page, turns = crop_page(image, crops.get(str(number)))
        if page is image:
            uncropped.append(str(number))
        page = portrait_scan(page, turns)
        source = ImageReader(Image.fromarray(page))
        height, width = page.shape[:2]
        scale = max(A4) / max(width, height)
        size = (width * scale, height * scale)
        margin = 12
        pdf.setPageSize((size[0]+2*margin, size[1]+2*margin))
        pdf.drawImage(source, margin, margin, *size)
        pdf.showPage()
    pdf.save()
    with session["lock"]:
        if tuple(session["files"]) != pages or crops is not session["crops"]:
            raise HTTPException(409, "PDF hazırlanırken sayfalar değişti. Tekrar indir.")
    return Response(output.getvalue(), media_type="application/pdf", headers={
        "Content-Disposition": f'attachment; filename="belge-{session_id[:8]}.pdf"',
        "Cache-Control": "private, no-store",
        "X-Uncropped-Pages": ",".join(uncropped),
    })


class Review(BaseModel):
    token: str
    pages: list[str]


@app.post("/api/sessions/{session_id}/ocr")
def preview_text(session_id: str, mode: Literal["auto", "vision", "print"] = "auto", edit: Review | None = None):
    session = get_session(session_id)
    if session["kind"] != "document":
        raise HTTPException(400, "Belge oturumu gerekli.")
    with session["ocr_lock"]:
        if edit:
            if edit.token != session.get("ocr_token"):
                raise HTTPException(409, "Metin değişti. Yeniden aç.")
            if any(len(t) > 100000 or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", t) for t in edit.pages):
                raise HTTPException(422, "Metin çok uzun veya geçersiz karakter içeriyor.")
        run_ocr(session, mode, edit.pages if edit else None)
        return {"pages": session["readings"], "token": session["ocr_token"]}


@app.get("/api/sessions/{session_id}/ocr")
def saved_text(session_id: str):
    session = get_session(session_id)
    with session["lock"]:
        if session.get("ocr_ready"):
            return dict(pages=session["readings"], token=session["ocr_token"], mode=session["mode"])
        return None


def document_export(session_id: str, output: str, version: str | None) -> bytes:
    session = get_session(session_id)
    if session["kind"] != "document":
        raise HTTPException(400, "Belge oturumu gerekli.")
    # Serialize generation and reading, while allowing captures and status polls.
    with session["ocr_lock"]:
        if version is None:
            run_ocr(session)
        with session["lock"]:
            if not session.get("ocr_ready") or (version is not None and version != session["ocr_token"]):
                raise HTTPException(409, "Belge değişti. Güncel metni açıp tekrar indir.")
            with ZipFile(session["folder"] / "ocr.zip") as saved:
                return saved.read(output)


@app.get("/api/sessions/{session_id}/pdf")
def make_pdf(session_id: str, v: str | None = None):
    return Response(document_export(session_id, "document.pdf", v), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="tarama-{session_id[:8]}.pdf"'})


@app.get("/api/sessions/{session_id}/docx")
def make_docx(session_id: str, v: str | None = None):
    return Response(document_export(session_id, "document.docx", v), media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    headers={"Content-Disposition": f'attachment; filename="tarama-{session_id[:8]}.docx"'})


@app.get("/api/sessions/{session_id}/text")
def make_text(session_id: str, v: str | None = None):
    return Response(document_export(session_id, "document.txt", v), media_type="text/plain; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="tarama-{session_id[:8]}.txt"'})
