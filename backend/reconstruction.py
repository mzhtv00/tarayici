"""Run a single GPU job, keep its measurements, and publish only complete models."""
from __future__ import annotations

import json
import logging
from pathlib import Path
import shutil
import tempfile
import threading

import cv2
import numpy as np

if __package__:
    from . import fusion, photogrammetry as pg, ai_shape, view_faces
    from .mesh import binary_stl
else:
    import fusion
    import photogrammetry as pg
    import ai_shape
    import view_faces
    from mesh import binary_stl


gpu = threading.Lock()
logger = logging.getLogger(__name__)


def version(views):
    return f"{len(views)}-{sum(v.get('revision', 0) for v in views)}"


def output(folder, key, generation=0):
    return folder / f"obje-v4-{key}-{generation}.stl"


def publish_surface(folder, report, vertices, faces, quality):
    path = output(folder, report["key"], report["generation"])
    path.write_bytes(binary_stl(vertices, faces, 100.))
    np.savez(path.with_suffix(".npz"), vertices=vertices, faces=faces, quality=quality)
    # STL preserves face order even when its winding is reversed.
    score = np.rint(quality[faces].mean(1) * 255).astype(np.uint8)
    path.with_suffix(".bin").write_bytes(score.tobytes())
    weak = score < 90
    report["weak"] = int(weak.sum())
    triangles = vertices[faces]
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                    triangles[:, 2] - triangles[:, 0]), axis=1)
    report["weakAreaPercent"] = round(float(100 * areas[weak].sum() / max(areas.sum(), 1e-12)), 2)
    tmp = folder / "reconstruction.tmp"
    tmp.write_text(json.dumps(report), encoding="utf-8")
    tmp.replace(folder / "reconstruction.json")
    return report


def publish_silhouette_fallback(folder, key, files, views, error):
    """Publish an AI silhouette model when stereo has no shared feature points."""
    stl, details = ai_shape.build(views, files)
    count = (len(stl) - 84) // 50
    if count <= 0:
        raise ValueError("Siluetlerden yaklaşık model üretilemedi.") from error
    triangles = np.ndarray((count, 3, 3), dtype='<f4', buffer=stl, offset=96,
                           strides=(50, 12, 4)).copy()
    vertices = triangles.reshape(-1, 3)
    faces = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
    quality = np.full(len(vertices), .2, np.float32)
    path = output(folder, key, 0)
    path.write_bytes(stl)
    np.savez(path.with_suffix('.npz'), vertices=vertices, faces=faces, quality=quality)
    path.with_suffix('.bin').write_bytes(np.full(count, 50, np.uint8).tobytes())
    report = {
        "state": "ready", "key": key, "percent": 100,
        "message": "Yaklaşık siluet modeli hazır",
        "total": len(files), "depth": [],
        "outlines": sorted(v["number"] for v in views if v.get("outline")),
        "omitted": [], "samples": 0, "triangles": count, "generation": 0,
        "weak": count, "weakAreaPercent": 100.0,
        "fallback": "silhouette", "fallbackReason": str(error), "fallbackDetails": details,
    }
    tmp = folder / 'reconstruction.tmp'
    tmp.write_text(json.dumps(report), encoding='utf-8')
    tmp.replace(folder / 'reconstruction.json')
    return report


def status(session):
    key = version(session["views"])
    job = session.get("reconstruction")
    if job and job["key"] == key:
        return job
    path = session["folder"] / "reconstruction.json"
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            data = {}  # A damaged report must not lock the photos. The model can be made again.
        if data.get("key") == key and output(session["folder"], key, data.get("generation", 0)).exists():
            session["reconstruction"] = data
            return data
    return {"state": "idle", "key": key, "percent": 0, "message": ""}


def depth_cache(folder, files, views=None):
    # COLMAP uses masks during feature extraction. Corrections invalidate poses too.
    revision = sum(v.get("revision", 0) for v in views or [])
    suffix = f"-r{revision}" if revision else ""
    return folder / f"depth-v4-{len(files)}{suffix}.npz"


def merge_depths(fine, coarse):
    """Keep one Z per ray. Only use a supported wide-window match at a missing pixel."""
    valid = np.isfinite(coarse) & (coarse > 0)
    kernel = np.ones((3, 3), np.uint8)
    count = cv2.filter2D(valid.astype(np.float32), -1, kernel, borderType=cv2.BORDER_CONSTANT)
    near = cv2.erode(np.where(valid, coarse, np.inf), kernel)
    far = cv2.dilate(np.where(valid, coarse, 0.), kernel)
    # Reject isolated pixels and windows crossing a depth discontinuity.
    stable = valid & (count >= 5) & (far - near <= .015 * coarse)
    extra = cv2.resize(np.where(stable, coarse, 0.), fine.shape[::-1],
                       interpolation=cv2.INTER_NEAREST_EXACT)
    return np.where(np.isfinite(fine) & (fine > 0), fine, extra)


def verified_depths(poses, folder, masks):
    """Recover only coherent photometric depths confirmed in two other baseline directions."""
    maps = {}
    for number in poses:
        path = folder / f"{number:04d}.jpg.photometric.bin"
        if not path.is_file() or number not in masks:
            continue
        z = pg.read_depth(path)
        inside = cv2.resize(masks[number], z.shape[::-1]) > 127
        # Raw PatchMatch estimates include arbitrary depths on textureless areas.
        # Demand a compact local cluster before cross-checking other cameras.
        z = np.where(inside & np.isfinite(z) & (z > 0), z, 0.).astype(np.float32)
        median = cv2.medianBlur(z, 3)
        stable = (z > 0) & (abs(z - median) < .002 * z)
        count = cv2.boxFilter(stable.astype(np.uint8), -1, (3, 3), normalize=False)
        maps[number] = np.where(stable & (count >= 6), z, 0.)
    verified = {}
    for number, depth in maps.items():
        k, rot, t = poses[number]
        y, x = np.nonzero(depth)
        uv = (np.c_[x, y] + .5) / depth.shape[::-1]
        xyz = (np.c_[(uv - k[2:]) / k[:2], np.ones(len(x))] * depth[y, x, None] - t) @ rot
        first = np.full(len(x), -1, dtype=int)
        accepted = np.zeros(len(x), dtype=bool)
        directions = np.array([poses[i][1][2] for i in maps])
        for j, (other, z) in enumerate(maps.items()):
            intr, r, shift = poses[other]
            if abs(rot[2] @ r[2]) > .985:
                continue
            p = xyz @ r.T + shift
            u, v = np.int32((p[:, :2] / np.maximum(p[:, 2:], .001) * intr[:2] + intr[2:]) * z.shape[::-1]).T
            hit = z[v.clip(0, len(z)-1), u.clip(0, z.shape[1]-1)]
            ok = ((u >= 0) & (u < z.shape[1]) & (v >= 0) & (v < len(z)) &
                  (hit > 0) & (abs(hit - p[:, 2]) < .002 * hit))
            accepted |= ok & (first >= 0) & (abs(directions @ r[2])[first] < .985)
            first[ok & (first < 0)] = j
        result = np.zeros_like(depth)
        result[y[accepted], x[accepted]] = depth[y[accepted], x[accepted]]
        verified[number] = result
    return verified


def save_measurements(cache, data, masks=None):
    arrays = {}
    if data[0][0] is not None and data[0][1].parents[1].name == "dense-mat":
        arrays["sheet"] = np.array(1)
    for group, (poses, depth_dir, wide_dir) in enumerate(data):
        verified = verified_depths(poses, depth_dir, masks) if masks else {}
        for number, (k, rot, t) in poses.items():
            prefix = f"{group}_{number}"
            arrays["pose_" + prefix] = np.r_[k, rot.ravel(), t]
            path = depth_dir / f"{number:04d}.jpg.geometric.bin"
            extra = wide_dir / path.name
            if extra.is_file():
                wide = pg.read_depth(extra)
                fine = pg.read_depth(path) if path.is_file() else np.zeros_like(wide)
                arrays["depth_" + prefix] = merge_depths(fine, wide)
                arrays["primary_" + prefix] = np.isfinite(fine) & (fine > 0)
            elif path.is_file():
                arrays["depth_" + prefix] = pg.read_depth(path)
            z = arrays.get("depth_" + prefix)
            if number in verified and z is not None and z.shape == verified[number].shape:
                arrays.setdefault("primary_" + prefix, z > 0)
                arrays["depth_" + prefix] = np.where(z > 0, z, verified[number])
    tmp = cache.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        np.savez_compressed(fh, **arrays)
    tmp.replace(cache)


def load_measurements(cache):
    groups = {}
    with np.load(cache, allow_pickle=False) as data:
        for key in data.files:
            if not key.startswith("pose_"):
                continue
            _, group, number = key.split("_")
            p = data[key]
            z = data.get(f"depth_{group}_{number}")
            camera = fusion.Camera(int(number), p[:4], p[4:13].reshape(3, 3), p[13:], z,
                                   primary=data.get(f"primary_{group}_{number}"))
            groups.setdefault(group, []).append(camera)
    return list(groups.values())


def capture_depth(folder, files, views, cache, progress, cancel):
    with tempfile.TemporaryDirectory(prefix="stereo-", dir=folder) as temp:
        work = Path(temp)
        try:
            groups = pg.estimate(work, files, views, progress, cancel)
            if not groups:
                raise ValueError("Ortak yüzeyler bulunamadı. Sabit ışıkta daha yakın açılar ekle.")
            data = []
            count = 2 * sum(len(poses) for _, poses in groups)
            done = 0

            def monitor(path):
                processed = done * 2 + len(list(path.glob("*.bin")))
                progress(50 + min(30, int(15 * processed / count)), "Ekran kartında derinlik haritaları hesaplanıyor")

            for sparse, poses in groups:
                depth_dir = pg.stereo(work, work / "images", sparse, cancel, monitor)
                done += len(poses)
                wide_dir = pg.stereo(work, work / "images", sparse, cancel, monitor, wide=True)
                data.append((poses, depth_dir, wide_dir))
                done += len(poses)
            progress(81, "Derinlik haritaları saklanıyor")
            masks = {view["number"]: pg.image_mask(view, 576, 576) for view in views}
            save_measurements(cache, data, masks)
        except Exception:
            for log in work.glob("*.log"):
                shutil.copyfile(log, folder / log.name)
            raise


def reconstruct(folder, files, views, key, progress, cancel):
    try:
        return measure(folder, files, views, key, progress, cancel)
    except ValueError as exc:
        # Any stereo failure still leaves usable outlines. Cancellation is not a ValueError.
        logger.warning("Stereo unavailable, using silhouettes: %s", exc)
        progress(86, "Derinlik ölçülemedi. Dış sınırlardan yaklaşık model hazırlanıyor")
        try:
            return publish_silhouette_fallback(folder, key, files, views, exc)
        except ValueError:
            raise exc from None


def measure(folder, files, views, key, progress, cancel):
    cache = depth_cache(folder, files, views)
    if not cache.is_file():
        capture_depth(folder, files, views, cache, progress, cancel)
    progress(82, "Nesne sınırları ve yüzeyler hizalanıyor")
    groups = load_measurements(cache)
    with np.load(cache, allow_pickle=False) as data:
        # Positions on the marker sheet are in millimetres, with the table at height zero.
        sheet = {c.number: (c, c.rot.copy(), c.t.copy()) for c in groups[0]} if "sheet" in data.files else {}
    photos, masks, gray_frames = {}, {}, {}
    for path, view in zip(files, views):
        if cancel.is_set():
            raise InterruptedError
        i = view["number"]
        photo = cv2.imread(str(path))
        if photo is None:
            raise ValueError(f"Kare {i} okunamadı.")
        h, w = photo.shape[:2]
        size = tuple(max(1, round(n * 576 / max(h, w))) for n in (w, h))
        photos[i] = cv2.resize(photo, size, interpolation=cv2.INTER_AREA)
        gray_frames[i] = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
        masks[i] = fusion.refine_mask(photos[i], view)
    coverage = {}
    labels = {}
    if not sheet and groups and max(map(len, groups)) < len(masks):
        progress(83, "Yapay zekâ üst, alt ve yan yüzleri karşılaştırıyor")
        labels = view_faces.classify(photos, masks, cancel)
    cams, points = fusion.register(groups, masks, photos, measured=sheet, labels=labels, report=coverage)
    corrected = {v["number"] for v in views if v.get("corrected")}
    base = scale = None
    if sheet:
        points, base, scale = fusion.table_frame(cams, sheet, points)
    vertices, faces, samples, quality, poses = fusion.volume(cams, masks, corrected, points, progress, cancel, photos,
                                                             gray_frames=gray_frames, report=coverage, base=base)
    used = {c.number for c in cams}
    if base is not None:
        coverage["measuredLength"] = round(float(np.ptp(vertices[:, 1]) * scale), 1)
    coverage["unseenAreaPercent"] = fusion.unseen_area(vertices, faces, cams, base)
    report = {
        **coverage, "state": "ready", "key": key, "percent": 100, "message": "Model hazır",
        "total": len(files), "depth": sorted(samples), "outlines": sorted(used - samples.keys()),
        "omitted": sorted(masks.keys() - used), "samples": sum(samples.values()), "triangles": len(faces),
    }
    if cancel.is_set():
        raise InterruptedError
    np.savez_compressed(folder / f"references-{key}.npz", **poses)
    report["generation"] = 0
    return publish_surface(folder, report, vertices, faces, quality)


def start(session, views):
    # Caller holds the session lock only for taking an immutable snapshot.
    key = version(views)
    files = session["files"].copy()
    folder = session["folder"]
    if not gpu.acquire(blocking=False):
        return None
    cancel = session["cancel"] = threading.Event()

    def publish(result):
        with session["lock"]:
            session["reconstruction"] = result

    def progress(percent, message):
        publish({"state": "running", "key": key, "percent": percent, "message": message})

    def worker():
        try:
            publish(reconstruct(folder, files, views, key, progress, cancel))
        except InterruptedError:
            publish({"state": "idle", "key": key, "percent": 0, "message": "İşlem durduruldu."})
        except Exception as exc:
            logger.exception("Multi-view reconstruction failed")
            message = str(exc) if isinstance(exc, ValueError) else "Model oluşturulamadı. Sunucu kayıtlarını kontrol et."
            publish({"state": "error", "key": key, "percent": 0, "message": message})
        finally:
            gpu.release()

    progress(1, "Tarama başlatılıyor")
    threading.Thread(target=worker, name="stereo", daemon=True).start()
    return session["reconstruction"]
