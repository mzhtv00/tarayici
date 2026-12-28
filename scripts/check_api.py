"""Run inside the backend container with the web service up. Creates two test sessions."""
import io
import json
import struct
import sys
import uuid
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
from docx import Document


def call(path, method="GET", data=None, field=None, expected=200):
    headers = {}
    if field:
        boundary = uuid.uuid4().hex
        headers["Content-Type"] = "multipart/form-data; boundary=" + boundary
        data = (f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="img.png"\r\n'
                'Content-Type: image/png\r\n\r\n').encode() + cv2.imencode(".png", data)[1].tobytes() + (
                f"\r\n--{boundary}--\r\n").encode()
    elif data is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(data).encode()
    try:
        response = urlopen(Request("http://web" + path, data, headers, method=method), timeout=90)
    except HTTPError as exc:
        response = exc
    with response:
        body = response.read()
        assert response.status == expected, (path, response.status, body[:250])
        return json.loads(body) if response.headers.get_content_type() == "application/json" else body


def session(kind):
    key = str(uuid.uuid4())
    assert b'id="root"' in call("/capture/" + key)
    assert call("/api/sessions", "POST", dict(id=key, kind=kind))["id"] == key
    return "/api/sessions/" + key


def document():
    path = session("document")
    sheet = np.full((840, 640, 3), 255, np.uint8)
    for i in (1, 2):
        cv2.putText(sheet, f"TEST 1234{i}", (55, 260), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
        assert call(path + "/captures", "POST", sheet, "file")["captures"] == i
    page = path + "/pages/1"
    crop = dict(revision=call(page + "/crop")["revision"], turns=0,
                corners=[[.03,.04],[.98,.04],[.98,.97],[.03,.97]])
    assert call(page + "/preview", "POST", crop).startswith(b"\x89PNG")
    call(page + "/crop", "PUT", crop)
    call(page + "/crop", "PUT", crop, expected=409)
    assert b"/Count 2" in call(path + "/image-pdf")
    first = call(path + "/ocr?mode=print", "POST")
    assert [p["text"] for p in first["pages"]] == ["TEST 12341", "TEST 12342"], first["pages"]
    lines = ["    print('test')", "İkinci sayfa"]
    saved = call(path + "/ocr?mode=print", "POST", dict(token=first["token"], pages=lines))
    assert call(path + "/ocr")["token"] == saved["token"]
    call(path + "/pdf?v=" + first["token"], expected=409)
    assert call(path + "/pdf?v=" + saved["token"]).startswith(b"%PDF")
    assert call(path + "/text").decode().startswith(lines[0])
    doc = Document(io.BytesIO(call(path + "/docx")))
    assert all(line in [p.text for p in doc.paragraphs] for line in lines)
    print("OK: capture, crop, OCR, review, PDF, DOCX, TXT")


def check_mesh(stl, length):
    faces = struct.unpack_from("<I", stl, 80)[0]
    assert faces > 0 and len(stl) == 84 + faces * 50
    vertices = np.ndarray((faces, 3, 3), dtype="<f4", buffer=stl, offset=96, strides=(50, 12, 4))
    assert np.isfinite(vertices).all()
    assert np.isclose(np.ptp(vertices[:, :, 1]), length)
    return faces


def detailed(key):
    path = "/api/sessions/" + str(uuid.UUID(key)) + "/reconstruction"
    job = call(path)
    assert job["state"] == "ready", job
    frames = job["depth"] + job["outlines"] + job["omitted"]
    assert sorted(frames) == list(range(1, job["total"] + 1))
    version = f'?key={job["key"]}&generation={job["generation"]}'
    faces = check_mesh(call(path + "/stl" + version + "&length_mm=125"), 125)
    quality = call(path + "/quality" + version)
    assert len(quality) == faces == job["triangles"]
    assert sum(score < 90 for score in quality) == job["weak"]
    print("OK: detailed STL, 125 mm, quality map", faces, "faces")


def model():
    path = session("object")
    for i, radius in enumerate((135, 85), 1):
        img = np.full((640, 800, 3), 240, np.uint8)
        mask = np.zeros((640, 800, 4), np.uint8)
        for target, color in ((img, (30, 60, 110)), (mask, (255,)*4)):
            cv2.ellipse(target, (400, 320), (240, radius), 0, 0, 360, color, -1)
        assert call(path + "/captures", "POST", img, "file")["captures"] == i
        endpoint = path + f"/views/{i}/mask"
        call(endpoint, "PUT", mask, "mask")
        call(endpoint, "PUT", mask, "mask", expected=409)
    assert len(call(path + "/views")) == 2
    call(path + "/reconstruction", "POST", expected=422)
    stl = call(path + "/stl", "POST", dict(top=1, side=2, length_mm=80))
    faces = check_mesh(stl, 80)
    call(path + "/views/1/mask?revision=1", "DELETE")
    print("OK: object uploads, masks, STL", faces)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        detailed(sys.argv[1])
    else:
        document()
        model()
