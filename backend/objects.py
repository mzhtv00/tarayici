"""Find the central subject at preview resolution, independently of camera angles."""
from __future__ import annotations

import base64
import threading
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import segmenter
else:
    import segmenter


_model_path = Path(__file__).with_name("models") / "u2netp.onnx"
_net = None
_net_lock = threading.Lock()
_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def _saliency(image: np.ndarray, size=192) -> np.ndarray:
    global _net
    blob = cv2.dnn.blobFromImage(image, 1 / 255, (size, size), swapRB=True)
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


def _region(image: np.ndarray, gray: np.ndarray, holes=None):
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
    if best and not best[1] and holes is not None:
        holes.extend(_cutouts(prob, best[2]))
    return (best[2], best[1]) if best else (None, False)


def _cutouts(prob, contour):
    # Only low foreground scores fully enclosed by the selected object count.
    interior = cv2.drawContours(np.zeros(prob.shape, np.uint8), [contour], -1, 255, -1)
    core = cv2.erode(interior, _close)
    holes, _ = cv2.findContours(np.uint8((prob < .35) & (interior > 0)),
                                cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    minimum = max(12, .005 * cv2.contourArea(contour))
    return [h for h in holes if cv2.contourArea(h) > minimum
            and core[h[:, 0, 1], h[:, 0, 0]].all()]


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


def _detail(image):
    height, width = image.shape[:2]
    for margin in (0, .09):
        x, y = round(width * margin), round(height * margin)
        crop = image[y:height-y, x:width-x]
        h, w = crop.shape[:2]
        dx, dy = max(0, (h-w)//2), max(0, (w-h)//2)
        square = cv2.copyMakeBorder(crop, dy, dy, dx, dx, cv2.BORDER_REPLICATE)
        prob = _saliency(square, 320)[dy:dy+h, dx:dx+w]
        if prob.max() < .65 or prob.min() > .25:
            continue
        mask = np.uint8(prob > .45) * 255
        best = max((c for c in _candidates(mask) if not c[1]), key=lambda c: c[0], default=None)
        if best is None:
            continue
        contour = best[2]
        shift = np.int32([x, y])
        return contour + shift, [hole + shift for hole in _cutouts(prob, contour)]
    return None, []


def trim_shadow(image, contour):
    """Remove background-connected spill along low-contrast matte boundaries."""
    base = cv2.drawContours(np.zeros(image.shape[:2], np.uint8), [contour], -1, 255, -1)
    inside = cv2.distanceTransform(base, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(255-base, cv2.DIST_L2, 5)
    radius = inside.max()
    ring = (outside > 2) & (outside < .33*radius)
    core = inside > .5*radius
    if not ring.any() or not core.any():
        return contour
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    fg, bg = np.median(gray[core]), np.median(gray[ring])
    if bg - fg < 38:
        return contour
    # Restrict reclassification to a narrow strip. Dark areas in the object
    # are not shadows, and bright regions surrounded by the object are kept.
    labels = np.full(base.shape, cv2.GC_BGD, np.uint8)
    labels[base > 0] = cv2.GC_PR_FGD
    labels[(inside > 0) & (inside < .38*radius) & (gray > fg+.52*(bg-fg))] = cv2.GC_PR_BGD
    labels[inside > .4*radius] = cv2.GC_FGD
    cv2.grabCut(image, labels, None, None, None, 2, cv2.GC_INIT_WITH_MASK)
    cut = np.uint8(labels & 1)*255
    # Suppress narrow lines continuing into the background on the support.
    cut = cv2.morphologyEx(cut, cv2.MORPH_OPEN, _open)
    # Keep light markings on the object when their original outline is
    # already well contrasted. Require a substantial, coherent correction.
    removed = cv2.subtract(base, cut)
    gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, _close)
    n, components, stats, _ = cv2.connectedComponentsWithStats(removed)
    area = cv2.countNonZero(base)
    for i in range(1, n):
        piece = components == i
        edge = piece & (inside < 2)
        if stats[i, cv2.CC_STAT_AREA] < .014*area or not edge.any():
            cut[piece] = 255
            continue
        proposed = piece & (cv2.dilate(cut, _close) != 0)
        old_edge = np.median(gradient[edge])
        stronger = proposed.any() and np.median(gradient[proposed]) > 1.7*old_edge
        if old_edge > 34 and not (stronger and np.median(gray[piece]) < bg-8):
            cut[piece] = 255
    # A thin background line can be connected at one end. Only trim if
    # both the color segmentation and a width check reject that extension.
    width = min(17, max(5, 2*int(.15*radius)+1))
    opened = cv2.morphologyEx(base, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width)))
    n, parts, stats, _ = cv2.connectedComponentsWithStats(cv2.subtract(base, opened))
    for i in range(1, n):
        component = parts == i
        if (max(stats[i, 2:4]) > .6*radius and np.mean(labels[component] & 1) < .45):
            cut[component] = 0
    loops, _ = cv2.findContours(cut, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = max(loops, key=cv2.contourArea, default=contour)
    if cv2.contourArea(best) < .80*cv2.contourArea(contour):
        return contour
    return best


def _foreground(prob, shape):
    """Retain the dominant complete object and its enclosed background."""
    h, w = shape
    if prob is None or not np.isfinite(prob).all() or prob.max() < .85:
        return None
    prob = cv2.resize(prob, (w, h))
    mask = np.uint8(prob > .58) * 255
    best = max(_candidates(mask), key=lambda c: c[0], default=None)
    if not best or best[1]:
        return None
    contour = best[2]
    interior = cv2.drawContours(np.zeros_like(mask), [contour], -1, 255, -1)
    if cv2.mean(prob, interior)[0] < .6:
        return None
    return contour, _cutouts(prob, contour)


def analyze(image: np.ndarray, detailed=True) -> dict:
    original = image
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
    holes = []
    precise = _foreground(segmenter.probability(original), gray.shape) if detailed else None
    if precise:
        contour, holes = precise
        if not holes:
            contour = trim_shadow(image, contour)
        clipped = False
    else:
        contour, clipped = _region(image, gray, holes if detailed else None)
    if detailed and not precise and (contour is None or clipped or cv2.contourArea(contour) > .55 * gray.size):
        retry, cutouts = _detail(image)
        if retry is not None:
            contour, clipped, holes = retry, False, cutouts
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
    if detailed and not precise and not clipped and segmenter.available():
        # A distant subject may be missed among page edges. Re-run on the
        # band containing the fast detector's candidate, preserving coordinates.
        x, y, w, h = cv2.boundingRect(contour)
        size = round(1.25*max(w, h))
        top = max(0, y+(h-size)//2)
        end = min(height, top+size)
        if end-top < .9*height:
            crop = original[round(top/ratio):round(end/ratio)]
            retry = _foreground(segmenter.probability(crop), (end-top, width))
            if retry:
                shift = np.int32([0, top])
                precise = retry
                contour = retry[0]+shift
                holes = [hole+shift for hole in retry[1]]
                if not holes:
                    contour = trim_shadow(image, contour)
    poly = cv2.approxPolyDP(contour, .75 if precise else .003 * cv2.arcLength(contour, True), True)
    outline = np.round(poly[:, 0, :] / [width, height], 4).tolist()
    result = {"outline": outline, "state": "clipped" if clipped else "ok"}
    if precise:
        result["segmenter"] = "birefnet"
    if clipped:
        return result
    mask = cv2.drawContours(np.zeros_like(gray), [contour], -1, 255, -1)
    if holes:
        cv2.drawContours(mask, holes, -1, 0, -1)
        result["holes"] = [np.round(cv2.approxPolyDP(hole, .8, True)[:, 0] / [width, height], 5).tolist()
                           for hole in holes]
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
