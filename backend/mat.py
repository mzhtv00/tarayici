"""Printable marker sheet. It gives camera positions, the real size and the table plane."""
from __future__ import annotations

import io

import cv2
import numpy as np
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from scipy.spatial.transform import Rotation

DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
SIZE, PITCH = 17., 21.  # Marker edge and spacing in millimetres.
COLUMNS, ROWS = 9, 13
MIN_MARKERS = 5


def _layout():
    """Corners of every marker on the table (z = 0), in millimetres around the sheet centre."""
    result = {}
    for row in range(ROWS):
        for column in range(COLUMNS):
            if 2 <= column < COLUMNS - 2 and 3 <= row < ROWS - 3:
                continue  # Plain paper under the subject keeps its outline easy to find.
            x = (column - (COLUMNS - 1) / 2) * PITCH - SIZE / 2
            y = ((ROWS - 1) / 2 - row) * PITCH + SIZE / 2
            result[len(result)] = np.array([[x, y, 0], [x + SIZE, y, 0], [x + SIZE, y - SIZE, 0], [x, y - SIZE, 0]])
    return result


LAYOUT = _layout()


def sheet_pdf():
    output = io.BytesIO()
    page = canvas.Canvas(output, pagesize=A4, pageCompression=1)
    page.setTitle("Isaretli kagit")
    width, height = A4
    for number, corners in LAYOUT.items():
        # Whole pixels per cell and no smoothing keep the printed edges sharp.
        image = cv2.aruco.generateImageMarker(DICTIONARY, number, 6 * 20)
        ok, png = cv2.imencode(".png", image)
        page.drawImage(ImageReader(io.BytesIO(png.tobytes())), width / 2 + corners[3][0] * mm,
                       height / 2 + corners[3][1] * mm, SIZE * mm, SIZE * mm)
    page.setLineWidth(.6)
    page.line(width / 2 - 50 * mm, 8 * mm, width / 2 + 50 * mm, 8 * mm)
    for x in (-50, 50):
        page.line(width / 2 + x * mm, 6.5 * mm, width / 2 + x * mm, 9.5 * mm)
    page.setFont("Helvetica", 7)
    page.drawCentredString(width / 2, 4 * mm, "100 mm. Print at 100% / gercek boyut. Cizgi 100 mm degilse olcek yanlis cikar.")
    page.showPage()
    page.save()
    return output.getvalue()


_parameters = cv2.aruco.DetectorParameters()
_parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
_parameters.cornerRefinementWinSize = 4


def detect(image):
    """Sheet points (mm) and photo points (pixels) of the markers lying on one plane."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    corners, ids, _ = cv2.aruco.ArucoDetector(DICTIONARY, _parameters).detectMarkers(gray)
    empty = np.zeros((0, 4, 3)), np.zeros((0, 4, 2)), []
    if ids is None:
        return empty
    found = [(int(i), c[0].astype(float)) for i, c in zip(ids.ravel(), corners) if int(i) in LAYOUT]
    if len(found) < MIN_MARKERS:
        return empty
    world = np.array([LAYOUT[i] for i, _ in found])
    seen = np.array([c for _, c in found])
    # Small marker codes can be misread on patterned subjects. All real ones share a homography.
    limit = max(3., max(gray.shape) * .003)
    matrix, _ = cv2.findHomography(world[:, :, :2].reshape(-1, 2), seen.reshape(-1, 2), cv2.RANSAC, limit)
    if matrix is None:
        return empty
    error = np.linalg.norm(cv2.perspectiveTransform(world[:, :, :2].reshape(-1, 1, 2), matrix)[:, 0]
                           - seen.reshape(-1, 2), axis=1).reshape(-1, 4).max(1)
    good = error < 2 * limit
    if good.sum() < MIN_MARKERS:
        return empty
    return world[good], seen[good] + .5, [i for (i, _), ok in zip(found, good) if ok]


def _plan(scale=2):
    """Printed sheet seen from above: 1 is paper, 2 is ink. Value 0 is left for the table."""
    size = np.int32([210 * scale, 297 * scale])
    plan = np.ones(size[::-1], np.uint8)
    for number, corners in LAYOUT.items():
        x, y = np.int32(np.round((corners[0][:2] * [1, -1] + [105, 148.5]) * scale))
        edge = round(SIZE * scale)
        marker = cv2.aruco.generateImageMarker(DICTIONARY, number, 6 * 20)
        marker = cv2.resize(marker, (edge, edge), interpolation=cv2.INTER_NEAREST)
        plan[y:y + edge, x:x + edge] = np.where(marker > 127, 1, 2)
    return plan, np.array([[1 / scale, 0, -105], [0, -1 / scale, 148.5], [0, 0, 1]])


def _paint_partial(photo, result, matrix, paper):
    """Paint ink of markers half hidden by the subject, wherever the paper around it is visible."""
    plan, to_sheet = _plan()
    expected = cv2.warpPerspective(plan, matrix @ to_sheet, photo.shape[1::-1], flags=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    level = float(np.mean(paper))
    white = np.float32(expected == 1)
    # Three millimetres, about one printed cell, in photo pixels at the sheet centre.
    centre = cv2.perspectiveTransform(np.array([[[0., 0.]], [[3., 0.]], [[0., 3.]]]), matrix)[:, 0]
    reach = max(1.5, np.linalg.norm(centre[1:] - centre[0], axis=1).mean())
    known = cv2.GaussianBlur(white, (0, 0), reach)
    bright = cv2.GaussianBlur(white * (gray > .55 * level), (0, 0), reach)
    visible = bright > .72 * np.maximum(known, 1e-3)
    ink = np.uint8((expected == 2) & visible & (known > .02))
    ink = cv2.dilate(ink, np.ones((5, 5), np.uint8)) & np.uint8((gray < .85 * level) & visible)
    result[ink > 0] = paper


def without_markers(image, found=None):
    """Copy for outline detection with the markers painted in the paper colour."""
    world, seen, _ = found or detect(image)
    if not len(seen):
        return image
    height, width = image.shape[:2]
    matrix, _ = cv2.findHomography(world[:, :, :2].reshape(-1, 2), seen.reshape(-1, 2))

    def outline(corners, extra):
        grown = corners[:, :2] + extra * np.array([[-1, 1], [1, 1], [1, -1], [-1, -1]])
        return cv2.perspectiveTransform(grown.reshape(-1, 1, 2), matrix)[:, 0]

    result = image.copy()
    papers = []
    for corners in world:
        # The white gap around a marker holds the paper colour in the local light.
        ring = np.vstack([outline(corners, 1.8), outline(corners, 1.)]).round().astype(int)
        inside = (ring >= 0).all(1) & (ring < [width, height]).all(1)
        if inside.any():
            paper = np.median(image[ring[inside, 1], ring[inside, 0]], axis=0)
            papers.append(paper)
            cv2.fillConvexPoly(result, np.int32(outline(corners, .7).round()), paper.tolist(), cv2.LINE_AA)
    if papers:
        _paint_partial(image, result, matrix, np.median(papers, axis=0))
    return result


def find_subject(image, found, analyze):
    """Outline of the subject on the sheet. A closer crop without markers is easier to read."""
    world, seen, _ = found
    if not len(seen):
        return analyze(image)
    clean = without_markers(image, found)
    height, width = image.shape[:2]
    matrix, _ = cv2.findHomography(world[:, :, :2].reshape(-1, 2), seen.reshape(-1, 2))
    x, y = (COLUMNS - 4) / 2 * PITCH, (ROWS - 6) / 2 * PITCH
    centre = cv2.perspectiveTransform(np.array([[[-x, y]], [[x, y]], [[x, -y]], [[-x, -y]]]), matrix)[:, 0]
    low, high = centre.min(0), centre.max(0)
    # Tall subjects reach well above the paper in low views.
    margin = .3 * max(high - low)
    left, top = np.int32(np.clip(low - margin, 0, [width, height]))
    right, bottom = np.int32(np.clip(high + margin, 0, [width, height]))
    if min(right - left, bottom - top) >= 200:
        result = analyze(clean[top:bottom, left:right])
        if result["state"] == "ok":
            def full(ring):
                points = (np.array(ring) * [right - left, bottom - top] + [left, top]) / [width, height]
                return np.round(points, 5).tolist()
            result["outline"] = full(result["outline"])
            if result.get("holes"):
                result["holes"] = [full(ring) for ring in result["holes"]]
            return result
    return analyze(clean)


def solve(files, views):
    """Camera of every photo showing the sheet: {number: (k, rotation, t in mm, marker ids, pixels)}."""
    photos = []
    for path, view in zip(files, views):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        world, seen, ids = detect(image)
        if len(ids):
            photos.append((view["number"], image.shape[1::-1], world, seen, ids))
    # Photos of one phone share a focal length. Centred units also allow mixed portrait and landscape.
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_FIX_PRINCIPAL_POINT |
             cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3)
    for _ in range(3):
        if len(photos) < 4:
            return {}
        units = [np.float32((seen.reshape(-1, 2) - np.array(size) / 2) / max(size) * 1000)
                 for _, size, _, seen, _ in photos]
        _, matrix, _, turns, offsets, _, _, errors = cv2.calibrateCameraExtended(
            [np.float32(world.reshape(-1, 3)) for _, _, world, _, _ in photos], units, (1000, 1000),
            np.array([[820., 0, 0], [0, 820., 0], [0, 0, 1]]), np.zeros(5), flags=flags)
        errors = errors.ravel()
        keep = errors < max(1.2, 3 * np.median(errors))
        if keep.all():
            break
        photos = [p for p, ok in zip(photos, keep) if ok]
    else:
        return {}
    focal = matrix[0, 0] / 1000
    if not .45 < focal < 2.5 or np.median(errors) > 2:
        return {}
    result = {}
    for (number, size, _, seen, ids), turn, offset in zip(photos, turns, offsets):
        k = np.array([focal * max(size) / size[0], focal * max(size) / size[1], .5, .5])
        result[number] = k, cv2.Rodrigues(turn)[0], offset.ravel(), ids, seen, size
    return result


def consistent(poses, views):
    """The outlines agree on one shape only if the subject never moved on the sheet."""
    if __package__:
        from . import fusion
    else:
        import fusion
    cams, masks = [], {}
    for view in views:
        i = view["number"]
        if i in poses and view.get("outline"):
            k, rot, t, _, _, size = poses[i]
            scale = 400 / max(size)
            masks[i] = fusion.image_mask(view, round(size[0] * scale), round(size[1] * scale))
            cams.append(fusion.Camera(i, k, rot.copy(), t.copy()))
    loops = fusion.contours(masks)
    cams = [c for c in cams if c.number in loops]
    if len(cams) < 4:
        return False
    total = len(cams)
    try:
        cams, hull = fusion.normalize_group(cams, masks, loops)
    except ValueError:
        return False
    if len(cams) < .75 * total:
        return False
    points = fusion.support_points(hull)
    scores = [fusion.outline_agreement(c, points, loops[c.number]) for c in cams]
    return bool(np.median(scores) > .85 and np.mean(np.array(scores) > .75) > .8)


def write_model(folder, poses, names):
    """COLMAP text model. Shared marker corners tell PatchMatch which photos overlap and how deep they are."""
    folder.mkdir(parents=True, exist_ok=True)
    cameras, images, tracks = [], [], {}
    sizes = {}
    for index, (number, (k, rot, t, ids, seen, size)) in enumerate(sorted(poses.items()), 1):
        if size not in sizes:
            sizes[size] = len(sizes) + 1
            cameras.append(f"{sizes[size]} SIMPLE_PINHOLE {size[0]} {size[1]} {k[0] * size[0]:.6f} "
                           f"{size[0] / 2} {size[1] / 2}")
        quat = np.roll(Rotation.from_matrix(rot).as_quat(), 1)
        images.append(" ".join([str(index), *(f"{v:.9f}" for v in (*quat, *t)), str(sizes[size]), names[number]]))
        row = []
        for marker, corners in zip(ids, seen):
            for corner, (x, y) in enumerate(corners):
                point = marker * 4 + corner + 1
                tracks.setdefault(point, []).append((index, len(row)))
                row.append(f"{x:.3f} {y:.3f} {point}")
        images.append(" ".join(row))
    points = []
    for point, track in sorted(tracks.items()):
        x, y, z = LAYOUT[(point - 1) // 4][(point - 1) % 4]
        points.append(f"{point} {x} {y} {z} 128 128 128 1 " + " ".join(f"{i} {j}" for i, j in track))
    for name, lines in (("cameras", cameras), ("images", images), ("points3D", points)):
        (folder / (name + ".txt")).write_text("\n".join(lines) + "\n")
    return folder
