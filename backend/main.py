from __future__ import annotations

import re
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from docx import Document
from docx.enum.text import WD_COLOR_INDEX
from docx.shared import Pt
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

if __package__:
    from . import objects, reconstruction, retake, reading
    from .mesh import build_stl, rescale_stl
else:
    import objects
    import reconstruction
    import retake
    import reading
    from mesh import build_stl, rescale_stl

ROOT = Path(__file__).resolve().parent
UPLOAD_ROOT = Path(os.environ.get("SCAN_UPLOAD_DIR", ROOT / "uploads"))
UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
MAX_BYTES = 20 * 1024 * 1024

app = FastAPI(title="Tarayıcı API", version="0.1.0")
sessions: dict[str, dict] = {}


class NewSession(BaseModel):
    id: str
    kind: Literal["document", "object"]


def new_session(folder: Path, kind: str) -> dict:
    return {"id": folder.name, "kind": kind, "folder": folder, "files": [],
            "views": [], "lock": threading.RLock(), "ocr_lock": threading.Lock(), "status": "capturing"}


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
                "revision": sum(r.get("revision", 0) for r in session["views"]),
                "usable": len(usable), "sectors": sorted(sectors, key=int), "status": session["status"]}


@app.get("/api/health")
def health():
    return {"ok": True, "objectDetection": True}


@app.get("/")
def api_root():
    return {"service": "Tarayıcı API", "ok": True, "health": "/api/health", "web_app": "http://localhost:5173 (development)"}


@app.post("/api/sessions")
def create_session(payload: NewSession):
    try:
        session_id = str(uuid.UUID(payload.id))
    except ValueError as exc:
        raise HTTPException(400, "Invalid session id") from exc
    folder = UPLOAD_ROOT / session_id
    try:
        folder.mkdir()
    except FileExistsError as exc:
        raise HTTPException(409, "Bu oturum zaten var.") from exc
    session = new_session(folder, payload.kind)
    if payload.kind == "object":
        save_views(session)
    sessions[session_id] = session
    return public_session(session)


def get_session(session_id: str) -> dict:
    try:
        key = str(uuid.UUID(session_id))
    except ValueError as exc:
        raise HTTPException(404, "Session not found") from exc
    if key not in sessions:
        folder = UPLOAD_ROOT / key
        manifest = folder / "views.json"
        if not manifest.is_file():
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
    return result


def object_session(session_id: str) -> dict:
    session = get_session(session_id)
    if session["kind"] != "object":
        raise HTTPException(400, "Bu işlem için obje oturumu aç.")
    return session


def decode_upload(file: UploadFile, limit: int, longest: int) -> np.ndarray:
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(415, "Only JPEG, PNG, and WebP images are accepted")
    data = file.file.read(limit + 1)
    if not data or len(data) > limit:
        raise HTTPException(413, "Görüntü boş veya boyut sınırını aşıyor.")
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as source:
            if source.width * source.height > 40_000_000:
                raise HTTPException(413, "Görüntü 40 megapikselden büyük.")
            edge = max(source.size)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Görsel okunamadı.") from exc
    mode = (cv2.IMREAD_REDUCED_COLOR_4 if edge >= 4 * longest else
            cv2.IMREAD_REDUCED_COLOR_2 if edge >= 2 * longest else cv2.IMREAD_COLOR)
    image = cv2.imdecode(np.frombuffer(data, np.uint8), mode)
    if image is None:
        raise HTTPException(400, "Image could not be decoded")
    ratio = longest / max(image.shape[:2])
    if ratio < 1:
        image = cv2.resize(image, (max(1, round(image.shape[1] * ratio)), max(1, round(image.shape[0] * ratio))),
                           interpolation=cv2.INTER_AREA)
    return image


def jpeg(image: np.ndarray, quality: int) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise HTTPException(400, "Image processing failed")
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
    result = objects.analyze(decode_upload(file, 512 * 1024, 432))
    with session["lock"]:
        return visible_view(objects.classify(result, session["views"]))


@app.post("/api/sessions/{session_id}/captures")
def add_capture(session_id: str, file: UploadFile = File(...), sector: str = Form("upload"),
                automatic: bool = Form(False)):
    session = get_session(session_id)
    is_object = session["kind"] == "object"
    if is_object and sector != "upload" and sector not in {str(i) for i in range(24)}:
        raise HTTPException(422, "Geçersiz kamera açısı.")
    image = decode_upload(file, MAX_BYTES, 1920 if is_object else 8192)
    detection = objects.analyze(image) if is_object else None
    encoded = jpeg(image, 92)
    # Analysis runs in FastAPI's worker pool. Only numbering and commits are serial.
    with session["lock"]:
        if session.get("target"):
            raise HTTPException(409, "Bölge seçili. Bölge çekimini kullan veya seçimi bitir.")
        number = len(session["files"]) + 1
        path = session["folder"] / f"{number:04d}.jpg"
        if detection is not None:
            result = objects.classify(detection, session["views"])
            if automatic and result["state"] != "ok":
                return {**public_session(session), "view": visible_view(result)}
            record = {**result, "number": number, "sector": None if sector == "upload" else sector,
                      "size": image.shape[1::-1]}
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
def select_region(session_id: str, key: str, generation: int, face: int):
    session = object_session(session_id)
    with session["lock"]:
        path = ready_model(session, key, generation)
        with np.load(path.with_suffix(".npz")) as mesh, np.load(path.parent / f"references-{key}.npz") as archive:
            vertices, faces = mesh["vertices"], mesh["faces"]
            if not 0 <= face < len(faces):
                raise HTTPException(422, "Yüzey seçimi geçersiz.")
            try:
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


@app.post("/api/sessions/{session_id}/reconstruction")
def start_reconstruction(session_id: str):
    session = object_session(session_id)
    with session["lock"]:
        previous = reconstruction.status(session)
        if previous["state"] in {"ready", "running"}:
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


def rectify(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 45, 140)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]
    corners = None
    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and cv2.contourArea(approx) > image.shape[0] * image.shape[1] * 0.12:
            corners = approx.reshape(4, 2).astype("float32")
            break
    if corners is None:
        return image
    sums, diffs = corners.sum(axis=1), np.diff(corners, axis=1).ravel()
    ordered = np.array([corners[np.argmin(sums)], corners[np.argmin(diffs)], corners[np.argmax(sums)], corners[np.argmax(diffs)]], dtype="float32")
    tl, tr, br, bl = ordered
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if width < 100 or height < 100:
        return image
    target = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(ordered, target), (width, height))


def run_ocr(session: dict, mode=None, corrections=None) -> None:
    with session["lock"]:
        if session.get("ocr_ready") and corrections is None and mode in (None, session.get("mode")):
            return
        pages = tuple(session["files"])
        mode = mode or session.get("mode", "auto")
        if corrections is not None and (not session.get("ocr_ready") or len(corrections) != len(pages)):
            raise HTTPException(409, "Sayfalar değişti. Yeniden tara.")
    if not pages:
        raise HTTPException(400, "Add at least one page first")
    tesseract = os.environ.get("TESSERACT_CMD") or shutil.which("tesseract")
    if not tesseract:
        raise HTTPException(503, "Tesseract OCR is missing. Install Tesseract and Turkish language data (tur).")
    language = os.environ.get("TESSERACT_LANG", "tur+eng")
    temp_root = Path(tempfile.mkdtemp(prefix="ocr-", dir=session["folder"]))
    readings = []
    ocr_pages: list[tuple[Path, list[dict[str, str]], int, int]] = []
    try:
        for index, path in enumerate(pages, start=1):
            image = cv2.imread(str(path))
            if image is None:
                raise HTTPException(422, f"Page {index} could not be opened")
            if corrections is None:
                gray, words, info = reading.read_page(rectify(image), tesseract, language, mode)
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
                cv2.imwrite(str(input_path), gray)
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
        for info, (input_path, words, image_w, image_h) in zip(readings, ocr_pages):
            if not words:
                # A vision model has no reliable word boxes. Typeset selectable text.
                y = page_h - 36
                pdf.setFont(font_name, 10)
                for line in info["text"].expandtabs(4).splitlines():
                    start, width = 0, 0
                    for pos, char in enumerate(line):
                        advance = pdfmetrics.stringWidth(char, font_name, 10)
                        if width + advance > page_w - 64:
                            pdf.drawString(32, y, line[start:pos])
                            start, width, y = pos, 0, y - 14
                            if y < 32:
                                pdf.showPage()
                                pdf.setFont(font_name, 10)
                                y = page_h - 36
                        width += advance
                    pdf.drawString(32, y, line[start:])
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
        session["pdf_path"] = session["folder"] / "tarama-searchable.pdf"
        session["pdf_path"].write_bytes(output.getvalue())
        session["text_path"] = session["folder"] / "tarama-metin.txt"
        session["text_path"].write_text("\n\n--- Sayfa sonu ---\n\n".join(extracted_pages), encoding="utf-8")
        session["docx_path"] = session["folder"] / "tarama-duzenlenebilir.docx"
        word = Document()
        word.add_heading("Taranan belge — OCR metni", level=1)
        for index, text in enumerate(extracted_pages):
            if index:
                word.add_page_break()
            word.add_heading(f"Sayfa {index + 1}", level=2)
            paragraph = word.add_paragraph()
            info = readings[index]
            weak = set(info["uncertain"])
            for token in re.findall(r"\s+|\S+", text or "Bu sayfada okunabilir metin algılanamadı."):
                run = paragraph.add_run(token)
                if info["kind"] == "Kod":
                    run.font.name = "Consolas"
                    run.font.size = Pt(9)
                if token in weak:
                    run.font.highlight_color = WD_COLOR_INDEX.YELLOW
        word.save(session["docx_path"])
        with session["lock"]:
            if len(pages) == len(session["files"]):
                session.update(readings=readings, mode=mode, ocr_token=uuid.uuid4().hex)
                session["ocr_ready"] = True
                session["status"] = "ready"
            else:
                raise HTTPException(409, "Tarama sırasında sayfa eklendi. Yeniden tara.")
    except FileNotFoundError as exc:
        if exc.filename != tesseract and exc.filename is not None:
            raise
        raise HTTPException(503, "Tesseract başlatılamadı. TESSERACT_CMD yolunu kontrol edin.") from exc
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "OCR timed out. Try reducing image size or processing fewer pages at once.") from exc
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


def document_export(session_id: str, output: str) -> bytes:
    session = get_session(session_id)
    if session["kind"] != "document":
        raise HTTPException(400, "OCR exports are only available for document sessions")
    # Serialize generation and reading, while allowing captures and status polls.
    with session["ocr_lock"]:
        run_ocr(session)
        return session[output].read_bytes()


@app.get("/api/sessions/{session_id}/pdf")
def make_pdf(session_id: str):
    return Response(document_export(session_id, "pdf_path"), media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="tarama-{session_id[:8]}.pdf"'})


@app.get("/api/sessions/{session_id}/docx")
def make_docx(session_id: str):
    return Response(document_export(session_id, "docx_path"), media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    headers={"Content-Disposition": f'attachment; filename="tarama-{session_id[:8]}.docx"'})


@app.get("/api/sessions/{session_id}/text")
def make_text(session_id: str):
    return Response(document_export(session_id, "text_path"), media_type="text/plain; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="tarama-{session_id[:8]}.txt"'})
