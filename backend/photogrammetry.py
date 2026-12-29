"""Local COLMAP reconstruction. Camera poses and metric-free depth are cached separately from STL."""
from __future__ import annotations

import sqlite3
from contextlib import closing
import os
from pathlib import Path
import shutil
import subprocess
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from . import mat
else:
    import mat


def image_mask(view, width, height):
    mask = np.zeros((height, width), np.uint8)
    if view.get("outline"):
        for polygon, value in [(view["outline"], 255), *((h, 0) for h in view.get("holes", []))]:
            coords = np.int32(np.round(np.asarray(polygon) * [width, height]))
            cv2.fillPoly(mask, [coords], value)
    return mask


def read_poses(folder):
    cameras = {}
    for line in (folder / "cameras.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        key, model, width, height, *params = line.split()
        if model != "SIMPLE_PINHOLE":
            raise ValueError("Kamera modeli desteklenmiyor.")
        f, x, y = map(float, params)
        cameras[key] = [f / int(width), f / int(height), x / int(width), y / int(height)]
    lines = [l for l in (folder / "images.txt").read_text().splitlines() if not l.startswith("#")]
    result = {}
    for line in lines[::2]:
        row = line.split()
        rot = Rotation.from_quat(np.roll(np.asarray(row[1:5], float), -1)).as_matrix()
        result[int(Path(row[9]).stem)] = (np.array(cameras[row[8]]), rot, np.array(row[5:8], float))
    return result


def read_depth(path):
    # COLMAP single-channel depth map, width&height&channels& followed by floats.
    with path.open("rb") as fh:
        header = fh.read(64).split(b"&", 3)
        w, h, channels = (int(item) for item in header[:3])
        if channels != 1 or not 0 < w * h <= 16_000_000:
            raise ValueError("Derinlik haritası okunamadı.")
        fh.seek(64 - len(header[3]))
        return np.fromfile(fh, dtype="<f4").reshape(h, w)


def downloading(log):
    # COLMAP fetches its matching models on first use. Its log ends with the URL meanwhile.
    try:
        lines = log.read_bytes()[-2000:].decode("utf8", "replace").strip().splitlines()
    except OSError:
        return False
    return bool(lines) and "Downloading file from" in lines[-1]


def run(work, name, cancel, monitor=None, notice=None, **options):
    exe = shutil.which(os.environ.get("SCAN_COLMAP", "colmap"))
    if not exe:
        raise ValueError("Ayrıntılı tarama için sunucuda CUDA destekli COLMAP 4.2 gerekli.")
    cmd = [exe, name]
    for key, val in options.items():
        cmd.extend(["--" + key.replace("__", "."), str(val)])
    log = work / (name + ".log")
    with log.open("wb") as fp:
        process = subprocess.Popen(cmd, stdout=fp, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        deadline = time.monotonic() + 1800
        try:
            while process.poll() is None:
                if cancel.wait(.35):
                    raise InterruptedError
                if notice and downloading(log):
                    notice("COLMAP modeli ilk kullanım için indiriliyor. İnternet hızına göre birkaç dakika sürebilir")
                elif monitor:
                    monitor()
                if time.monotonic() > deadline:
                    raise ValueError("İşlem zaman sınırını aştı. Daha küçük bir fotoğraf grubu kullan.")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    if process.returncode:
        if b"Download failed" in log.read_bytes():
            raise ValueError("COLMAP modeli indirilemedi. İnternet bağlantısını kontrol edip tekrar dene.")
        if name == "mapper":
            raise ValueError("Kareler ortak bir konuma yerleşmedi. Ara açılar ve daha belirgin yüzey ayrıntıları gerekli.")
        if name == "patch_match_stereo":
            raise ValueError("Derinlik hesaplanamadı. CUDA destekli COLMAP ve NVIDIA sürücüsünü kontrol et.")
        raise ValueError(f"COLMAP işlemi tamamlanamadı ({name}). Sunucudaki {log.name} dosyasını kontrol et.")


def prepare(work, files, views):
    images, masks = work / "images", work / "masks"
    images.mkdir(exist_ok=True)
    masks.mkdir(exist_ok=True)
    (work / "wide").mkdir(exist_ok=True)
    sizes = set()
    for path, view in zip(files, views):
        photo = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if photo is None:
            raise ValueError(f"Kare {view['number']} açılamadı.")
        h, w = photo.shape
        sizes.add((w, h))
        target = images / path.name
        if not target.exists():
            try:
                os.link(path, target)
            except OSError:
                shutil.copyfile(path, target)
        mask = image_mask(view, w, h)
        # Avoid tracking the stationary table when a subject is rotated by hand.
        wide = cv2.dilate(mask, np.ones((7, 7), np.uint8))
        cv2.imwrite(str(work / "wide" / (path.name + ".png")), wide)
        if mask.any():
            r = max(1, round(max(h, w) * .0035))
            mask = cv2.erode(mask, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        if not cv2.imwrite(str(masks / (path.name + ".png")), mask):
            raise ValueError("Kare maskesi yazılamadı.")
    return len(sizes) == 1


def add_rotated_matches(database, sift):
    """Add rotation-invariant tracks, particularly for cameras rolled 180 degrees."""
    divisor = 2147483647  # COLMAP database pair_id encoding
    with closing(sqlite3.connect(database)) as dst, closing(sqlite3.connect(sift)) as src, dst:
        # Weak learned pairs between opposite faces can join two unrelated poses.
        dst.execute("DELETE FROM two_view_geometries WHERE rows < 28")
        ids = dict(dst.execute("SELECT name, image_id FROM images"))
        mapping = {key: ids[name] for name, key in src.execute("SELECT name,image_id FROM images")}
        offsets = {}
        for i, n, cols, blob in src.execute("SELECT image_id,rows,cols,data FROM keypoints"):
            k = mapping[i]
            offset, width, old = dst.execute("SELECT rows,cols,data FROM keypoints WHERE image_id=?", (k,)).fetchone()
            if width == cols:
                offsets[i] = offset
                dst.execute("UPDATE keypoints SET rows=?,data=? WHERE image_id=?",
                            (offset + n, (old or b"") + (blob or b""), k))
        for pid, n, raw in src.execute("SELECT pair_id,rows,data FROM two_view_geometries WHERE rows>=19"):
            i, j = divmod(pid, divisor)
            if i not in offsets or j not in offsets:
                continue
            k, l = mapping[i], mapping[j]
            key = min(k, l) * divisor + max(k, l)
            pairs = np.frombuffer(raw, np.uint32).reshape(-1, 2) + np.uint32([offsets[i], offsets[j]])
            if k > l:
                pairs = pairs[:, ::-1]
            prev = dst.execute("SELECT rows,data FROM two_view_geometries WHERE pair_id=?", (key,)).fetchone()
            if prev:
                dst.execute("UPDATE two_view_geometries SET rows=?,data=? WHERE pair_id=?",
                            (n + prev[0], prev[1] + pairs.tobytes(), key))
            else:
                dst.execute("INSERT INTO two_view_geometries (pair_id,rows,cols,data,config) VALUES (?,?,2,?,3)",
                            (key, n, pairs.tobytes()))
    # Only geometric tracks are used by mapper. Descriptors from different
    # extractors have different formats and are never mixed for matching.


def estimate(work, files, views, progress, cancel):
    images, db = work / "images", work / "features.db"
    progress(3, "Fotoğraflar ve nesne sınırları hazırlanıyor")
    shared = prepare(work, files, views)
    marked = sheet_group(work, files, views, progress)
    if marked and len(marked[1]) == len(files):
        progress(46, "Kamera konumları işaretli kâğıttan hesaplandı")
        return [marked]
    progress(5, "Belirgin yüzey noktaları eşleştiriliyor")
    sift = work / "sift.db"
    run(work, "feature_extractor", cancel, database_path=sift, image_path=images,
        ImageReader__mask_path=work / "wide", ImageReader__single_camera=int(shared),
        ImageReader__camera_model="SIMPLE_PINHOLE", ImageReader__default_focal_length_factor=.82,
        SiftExtraction__peak_threshold=.004)
    run(work, "exhaustive_matcher", cancel, database_path=sift, TwoViewGeometry__min_num_inliers=10)
    # Strict rules leave a doubtful photo out instead of placing it on the wrong side.
    # Photos left out are positioned later from their outlines.
    groups = solve(work, images, sift, cancel, "sparse-sift", strict=True)
    if marked:
        groups.insert(0, marked)
    if marked or reliable(groups, len(files)):
        progress(46, "Kamera konumları ve bakış açıları hesaplandı")
        return useful(groups)
    try:
        return learned_groups(work, files, progress, cancel, images, db, sift, shared, groups)
    except ValueError:
        if not groups:
            raise
        return useful(groups)


def learned_groups(work, files, progress, cancel, images, db, sift, shared, groups):
    progress(8, "Yüzey noktaları aranıyor")
    run(work, "feature_extractor", cancel, notice=lambda text: progress(8, text), database_path=db, image_path=images,
        ImageReader__mask_path=work / "masks", ImageReader__single_camera=int(shared),
        ImageReader__camera_model="SIMPLE_PINHOLE", ImageReader__default_focal_length_factor=.82,
        FeatureExtraction__type="ALIKED_N16ROT", FeatureExtraction__use_gpu=0,
        FeatureExtraction__num_threads=2, FeatureExtraction__max_image_size=1280,
        AlikedExtraction__max_num_features=2200, AlikedExtraction__min_score=.025)
    progress(18, "Fotoğraf çiftlerinde ortak noktalar eşleştiriliyor")
    pairs = len(files) * (len(files) - 1) // 2
    def count_pairs():
        try:
            with closing(sqlite3.connect(db, timeout=.05)) as connection:
                n = connection.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
            progress(18 + int(24 * n / pairs), f"Ortak yüzey noktaları eşleştiriliyor · {n}/{pairs} çift")
        except sqlite3.Error:
            pass

    run(work, "exhaustive_matcher", cancel, monitor=count_pairs, notice=lambda text: progress(18, text), database_path=db, TwoViewGeometry__min_num_inliers=10,
        FeatureMatching__type="ALIKED_LIGHTGLUE", FeatureMatching__use_gpu=0, FeatureMatching__num_threads=3)
    progress(43, "Döndürülmüş karelerin eşleşmeleri kontrol ediliyor")
    add_rotated_matches(db, sift)
    progress(46, "Kamera konumları ve bakış açıları hesaplanıyor")
    candidates = [groups]
    try:
        candidates.append(solve(work, images, db, cancel))
    except ValueError:
        if shared and not groups:
            raise
    # A rotated phone frame has swapped dimensions. Test common intrinsics
    # per resolution alongside independent calibrations, retaining the latter
    # when the new fit does not connect more views.
    if not shared:
        try:
            share_intrinsics(db)
            candidates.append(solve(work, images, db, cancel, "sparse-shared"))
        except (sqlite3.Error, ValueError):
            if not any(candidates):
                raise
    # Preserve complementary groups. Prefer the shared fit on equal-size
    # components and let registration reject cameras with poor reprojection.
    return useful(sorted((g for fit in reversed(candidates) for g in fit),
                         key=lambda group: len(group[1]), reverse=True))


def share_intrinsics(db):
    """Group single-image COLMAP rigs by camera model, dimensions and initial focal prior."""
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("""UPDATE images SET camera_id=(
            SELECT min(c.camera_id) FROM cameras c JOIN cameras d
            ON c.width=d.width AND c.height=d.height AND c.model=d.model AND c.params=d.params
            WHERE d.camera_id=images.camera_id)""")
        conn.execute("UPDATE frame_data SET sensor_id=(SELECT camera_id FROM images WHERE image_id=data_id)")
        conn.execute("UPDATE frames SET rig_id=(SELECT rig_id FROM rigs JOIN frame_data ON ref_sensor_id=sensor_id WHERE frame_data.frame_id=frames.frame_id)")


def sheet_group(work, files, views, progress):
    """Measured cameras when most photos show the marker sheet and the subject stayed in place."""
    if sum(v.get("marks", 0) >= mat.MIN_MARKERS for v in views) < 4:
        return None
    progress(4, "İşaretli kâğıt okunuyor")
    poses = mat.solve(files, views)
    if len(poses) < max(4, .4 * len(files)) or not mat.consistent(poses, views):
        return None
    folder = mat.write_model(work / "sparse-mat" / "mat", poses, {v["number"]: f.name for f, v in zip(files, views)})
    return folder, {number: pose[:3] for number, pose in poses.items()}


def useful(groups):
    """Drop groups whose photos are all in earlier ones. Their depth maps would be computed twice."""
    seen, result = set(), []
    for folder, poses in groups:
        if poses.keys() - seen:
            result.append((folder, poses))
            seen |= poses.keys()
    return result


def reliable(groups, total):
    """Count connected components separately, even if the overall count is high."""
    components = []
    for _, poses in groups:
        connected = set(poses)
        for other in components.copy():
            if connected & other:
                connected.update(other)
                components.remove(other)
        components.append(connected)
    return max(map(len, components), default=0) >= max(6, .5 * total)


def solve(work, images, db, cancel, name="sparse", strict=False):
    sparse = work / name
    sparse.mkdir(exist_ok=True)
    rules = {} if strict else dict(
        Mapper__init_min_num_inliers=30, Mapper__abs_pose_min_num_inliers=9, Mapper__min_num_matches=19,
        Mapper__init_min_tri_angle=8, Mapper__tri_ignore_two_view_tracks=0)
    try:
        run(work, "mapper", cancel, database_path=db, image_path=images, output_path=sparse,
            Mapper__min_model_size=3, Mapper__min_focal_length_ratio=.5,
            Mapper__max_focal_length_ratio=1.6, Mapper__random_seed=7, **rules)
    except ValueError:
        if strict:
            return []
        raise
    groups = []
    for folder in sorted(sparse.iterdir()):
        if not (folder / "images.bin").exists():
            continue
        run(work, "model_converter", cancel, input_path=folder, output_path=folder, output_type="TXT")
        poses = read_poses(folder)
        if len(poses) >= 3:
            groups.append((folder, poses))
    return sorted(groups, key=lambda item: -len(item[1]))


def stereo(work, images, sparse, cancel, monitor, *, wide=False):
    name = sparse.name if sparse.name == "mat" else sparse.parent.name + "-" + sparse.name
    dense = work / (("wide-depth-" if wide else "dense-") + name)
    dense.mkdir(exist_ok=True)
    run(work, "image_undistorter", cancel, image_path=images, input_path=sparse,
        output_path=dense, max_image_size=720 if wide else 1200)
    config = dense / "stereo" / "patch-match.cfg"
    config.write_text(config.read_text().replace("__auto__, 20", "__auto__, 7"))
    run(work, "patch_match_stereo", cancel, monitor=lambda: monitor(dense / "stereo" / "depth_maps"),
        workspace_path=dense, PatchMatchStereo__num_iterations=3,
        PatchMatchStereo__window_radius=9 if wide else 5,
        PatchMatchStereo__num_samples=8, PatchMatchStereo__cache_size=2, PatchMatchStereo__window_step=2)
    return dense / "stereo" / "depth_maps"
