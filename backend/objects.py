"""Find the central subject at preview resolution, independently of camera angles."""
from __future__ import annotations

import base64
import threading
from pathlib import Path

import cv2
import numpy as np


_model_path = Path(__file__).with_name("models") / "u2netp.onnx"
_net = None
_net_lock = threading.Lock()
_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def _saliency(image: np.ndarray) -> np.ndarray:
    global _net
    blob = cv2.dnn.blobFromImage(image, 1 / 255, (192, 192), swapRB=True)
    blob -= np.float32([.485, .456, .406])[None, :, None, None]
    blob /= np.float32([.229, .224, .225])[None, :, None, None]
    # OpenCV nets have mutable input and output buffers. Share one across requests.
    with _net_lock:
        if _net is None:
            _net = cv2.dnn.readNetFromONNX(str(_model_path))
        _net.setInput(blob)
        prediction = _net.forward(_net.getUnconnectedOutLayersNames()[0])[0, 0].copy()
    return cv2.resize(prediction, image.shape[1::-1])


def _candidates(mask: np.ndarray):
    height, width = mask.shape
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _close)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour) / (height * width)
        if not .022 < area < .74:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < .12 * min(height, width):
            continue
        dx, dy = (x + w / 2) / width - .5, (y + h / 2) / height - .5
        distance = dx * dx + dy * dy
        if distance > .11:
            continue
        clipped = min(x, y, width - x - w, height - y - h) <= 1
        score = area ** .5 / (1 + 12 * distance) * (.45 if clipped else 1)
        yield score, clipped, contour


def _region(image: np.ndarray, gray: np.ndarray):
    # High contrast objects on a plain surface need no neural inference.
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    options = [item for mask in (binary, 255 - binary) for item in _candidates(mask)]
    options.sort(key=lambda item: item[0], reverse=True)
    fallback = None
    for score, clipped, contour in options:
        if clipped or score < .14:
            continue
        mask = cv2.drawContours(np.zeros_like(gray), [contour], -1, 255, -1)
        inside = cv2.erode(mask, _close)
        outside = cv2.dilate(mask, _close) - mask
        if not cv2.countNonZero(inside) or not cv2.countNonZero(outside):
            continue
        contrast = abs(cv2.mean(gray, inside)[0] - cv2.mean(gray, outside)[0])
        solidity = cv2.contourArea(contour) / cv2.contourArea(cv2.convexHull(contour))
        if contrast >= 35 and solidity > .63:
            fallback = contour
            if contrast > 65 and solidity > .94 and cv2.meanStdDev(gray, mask=inside)[1][0, 0] < 30:
                return contour, False
            break

    prob = _saliency(image)
    if prob.max() < .6 or prob.max() - prob.min() < .4:
        return fallback, False
    best = max(_candidates(np.uint8(prob > .50) * 255), key=lambda item: item[0], default=None)
    if fallback is not None and (not best or best[1]):
        return fallback, False
    return (best[2], best[1]) if best else (None, False)


def _signature(gray: np.ndarray, mask: np.ndarray, box: tuple) -> bytes:
    # Compare the cropped subject, so moving it across the table does not count as a new view.
    x, y, w, h = box
    scale = 24 / max(w, h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    subject = gray[y:y+h, x:x+w].copy()
    subject[mask[y:y+h, x:x+w] == 0] = 128
    thumb = np.full((24, 24), 128, np.uint8)
    left, top = (24 - width) // 2, (24 - height) // 2
    thumb[top:top+height, left:left+width] = cv2.resize(subject, (width, height), interpolation=cv2.INTER_AREA)
    silhouette = cv2.resize(mask[y:y+h, x:x+w], (12, 12), interpolation=cv2.INTER_AREA)
    # A second, uncropped sample catches the same shot at different JPEG
    # qualities even when segmentation moved a boundary by a few pixels.
    frame = cv2.resize(gray, (24, 24), interpolation=cv2.INTER_AREA)
    return thumb.tobytes() + silhouette.tobytes() + frame.tobytes()


def analyze(image: np.ndarray) -> dict:
    height, width = image.shape[:2]
    ratio = min(1., 432 / max(width, height))
    if ratio < 1:
        image = cv2.resize(image, (max(1, round(width * ratio)), max(1, round(height * ratio))),
                           interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    if min(height, width) < 72:
        return {"state": "small"}
    if gray.std() < 5:
        return {"state": "empty"}
    contour, clipped = _region(image, gray)
    # An elongated frame may merge the subject with a sheet of paper. Retry
    # uncertain portraits/landscapes with extra context on the shorter axis.
    if (contour is None or clipped) and max(width, height) > 1.35 * min(width, height):
        x, y = (round(width * .08), 0) if width < height else (0, round(height * .08))
        padded = cv2.copyMakeBorder(image, y, y, x, x, cv2.BORDER_REPLICATE)
        retry, touches = _region(padded, cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY))
        if retry is not None and not touches:
            retry -= np.int32([x, y])
            left, top, w, h = cv2.boundingRect(retry)
            if min(left, top, width - left - w, height - top - h) > 1:
                contour, clipped = retry, False
    if contour is None:
        return {"state": "empty"}
    poly = cv2.approxPolyDP(contour, .003 * cv2.arcLength(contour, True), True)
    outline = np.round(poly[:, 0, :] / [width, height], 4).tolist()
    result = {"outline": outline, "state": "clipped" if clipped else "ok"}
    if clipped:
        return result
    mask = cv2.drawContours(np.zeros_like(gray), [contour], -1, 255, -1)
    box = cv2.boundingRect(contour)
    edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, _open)
    strength = cv2.mean(cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_16S)), edge)[0]
    if strength < 2.4:
        return {**result, "state": "blur"}
    result["signature"] = base64.b64encode(_signature(gray, mask, box)).decode("ascii")
    return result


def corrected_outline(mask: np.ndarray) -> dict:
    """Convert a painted alpha mask into one normalized silhouette and its cutouts."""
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        raise ValueError("Seçili alan boş. Ekle ile objenin üzerini boya.")
    parents = tree[0, :, 3]
    outer = sorted(((cv2.contourArea(contours[i]), i) for i in np.flatnonzero(parents == -1)), reverse=True)
    area, main = outer[0]
    if area < 36 or np.count_nonzero(mask) < 36:
        raise ValueError("Seçim çok küçük. Objeyi biraz daha geniş boya.")
    if len(outer) > 1 and outer[1][0] > max(12, area * .003):
        raise ValueError("Ayrı parçalar var. Parçaları birleştir veya fazlalıkları sil.")

    def polygon(contour):
        points = cv2.approxPolyDP(contour, .8, True)[:, 0, :]
        return np.round((points + .5) / mask.shape[::-1], 5).tolist()

    outline = polygon(contours[main])
    holes = [polygon(contours[i]) for i in np.flatnonzero(parents == main) if cv2.contourArea(contours[i]) >= 5]
    if len(outline) < 3 or len(outline) + sum(map(len, holes)) > 6000:
        raise ValueError("Seçimin sınırını daha sade çiz.")
    return {"outline": outline, "holes": [p for p in holes if len(p) >= 3]}


def classify(result: dict, records: list[dict]) -> dict:
    if result["state"] != "ok":
        return result
    current = np.frombuffer(base64.b64decode(result["signature"]), np.uint8)
    for record in reversed(records):
        if record["state"] != "ok":
            continue
        previous = np.frombuffer(base64.b64decode(record["signature"]), np.uint8)
        # Signature layout: 24x24 subject, 12x12 shape, optional 24x24 frame.
        subject_end = 24 * 24
        shape_end = subject_end + 12 * 12
        common = min(current.size, previous.size)
        diff = cv2.absdiff(current[:common], previous[:common])
        frame = diff[shape_end:]
        same_frame = frame.size and frame.mean() < 3.5 and np.count_nonzero(frame > 16) < 10
        same_subject = diff[:subject_end].mean() < 9 and diff[subject_end:shape_end].mean() < 12
        if same_frame or same_subject:
            return {"state": "duplicate", "outline": result["outline"], "similar": record["number"]}
    return result
