"""Register one extra view and fuse only corroborated local stereo measurements."""
import cv2
import numpy as np
from scipy.spatial import cKDTree

RADIUS = .13
EDGE = 1100


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def project(p, points):
    x = points @ p[:, :3].T + p[:, 3]
    return x[..., :2] / np.maximum(x[..., 2:], 1e-8)


def suggest_face(vertices, faces, quality):
    """Choose an area-weighted center of a weak patch, independent of mesh density."""
    tri = vertices[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1)
    scores = np.rint(quality[faces].mean(1) * 255)
    ids = np.flatnonzero((scores < 90) & (area > 1e-12))
    if not len(ids):
        raise ValueError("Düşük güvenli bölge kalmadı.")
    centers = tri[ids].mean(1)
    # Separate opposing sides of thin objects even when they share a cell.
    normal = unit(cross[ids])
    axis = abs(normal).argmax(1)
    side = axis * 2 + (normal[np.arange(len(ids)), axis] > 0)
    cells = np.column_stack((np.floor(centers / RADIUS), side))
    _, group = np.unique(cells, axis=0, return_inverse=True)
    group = group.ravel()
    weights = area[ids] * (1 - scores[ids] / 255)
    patch = group == np.bincount(group, weights).argmax()
    center = np.average(centers[patch], axis=0, weights=weights[patch])
    return int(ids[patch][np.linalg.norm(centers[patch] - center, axis=1).argmin()])


def references(archive, vertices, faces, face):
    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    if (normals * tri[:, 0]).sum() < 0:
        normals *= -1
    accum = np.zeros_like(vertices)
    for i in range(3):
        np.add.at(accum, faces[:, i], normals)
    center = tri[face].mean(0)
    direction = unit(accum[faces[face]].sum(0))
    refs = []
    for key in archive.files:
        if not key.startswith("cam_"):
            continue
        a = archive[key]
        fx, fy, cx, cy = a[:4]
        r, t = a[4:13].reshape(3, 3), a[13:]
        origin = -t @ r
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        p = k @ np.column_stack((r, t))
        uv = project(p, center)
        score = direction @ unit(origin - center)
        if score > .08 and np.all((uv > .01) & (uv < .99)):
            refs.append((score, int(key[4:]), p, origin, uv))
    if not refs:
        raise ValueError("Bu yüzey için referans açı yok. Yakınındaki görünür bir noktayı seç.")
    return sorted(refs, reverse=True), center, unit(accum)


def gray(image, size):
    return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)


def locate(folder, archive, refs, image):
    h, w = image.shape[:2]
    size = tuple(max(1, round(v * EDGE / max(w, h))) for v in (w, h))
    if min(size) < 180:
        raise ValueError("Kadraja nesnenin çevresini de al.")
    current = gray(image, size)
    sift = cv2.SIFT_create(nfeatures=3000, contrastThreshold=.012)
    keys, desc = sift.detectAndCompute(current, None)
    error = "Kare eşleşmedi. Örnekteki açıya yaklaş, nesnenin çevresini de göster."
    if len(keys) < 12:
        raise ValueError(error)
    matches, frames, focal = {}, [], []
    for _, number, projection, origin, _ in refs[:7]:
        depth = archive[f"z_{number}"]
        source = cv2.imread(str(folder / f"{number:04d}.jpg"))
        ref = gray(source, size)
        if np.mean(cv2.absdiff(ref, current)) < 1.5:
            raise ValueError("Aynı kare zaten var. Biraz yana geçip tekrar çek.")
        p = np.diag([*size, 1.]) @ projection
        frames.append((ref, p, origin))
        focal.append(archive[f"cam_{number}"][0] * depth.shape[1] / max(depth.shape))
        mask = cv2.resize(np.uint8(depth > 0) * 255, size, interpolation=cv2.INTER_NEAREST)
        pts, descriptors = sift.detectAndCompute(ref, mask)
        if descriptors is None:
            continue
        for a, b in cv2.BFMatcher().knnMatch(descriptors, desc, k=2):
            if a.distance >= .78 * b.distance:
                continue
            xy = np.array(pts[a.queryIdx].pt)
            x, y = np.int32(xy / size * depth.shape[::-1])
            z = depth[y, x]
            if z <= 0 or (a.trainIdx in matches and matches[a.trainIdx][0] <= a.distance):
                continue
            xyz = np.linalg.solve(p[:, :3], np.r_[xy, 1.] * z - p[:, 3])
            matches[a.trainIdx] = (a.distance, xyz, keys[a.trainIdx].pt)
    if len(matches) < 12:
        raise ValueError(error)
    _, xyz, xy = zip(*matches.values())
    xyz, xy = np.float64(xyz), np.float64(xy)
    f = np.median(focal) * EDGE
    k = np.array([[f, 0, size[0]/2], [0, f, size[1]/2], [0, 0, 1]])
    ok, rv, tv, idx = cv2.solvePnPRansac(xyz, xy, k, None, iterationsCount=500,
                                         reprojectionError=3.5, flags=cv2.SOLVEPNP_EPNP)
    if not ok or len(idx) < max(10, .3 * len(xy)):
        raise ValueError(error)
    idx = idx.ravel()
    rv, tv = cv2.solvePnPRefineLM(xyz[idx], xy[idx], k, None, rv, tv)
    r = cv2.Rodrigues(rv)[0]
    new = k @ np.column_stack((r, tv))
    if np.median(np.linalg.norm(project(new, xyz[idx]) - xy[idx], axis=1)) > 2.5:
        raise ValueError(error)
    return current, new, -tv.ravel() @ r, frames


def measure(current, new, eye, frames, xyz, normals, center):
    opts = dict(winSize=(17, 17), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    guess = np.float32(project(new, xyz))
    offsets = []
    for ref, p, origin in frames:
        cosine = unit(origin - center) @ unit(eye - center)
        if not .76 < cosine < .998:
            continue
        src = np.float32(project(p, xyz))
        transform, _ = cv2.findHomography(src, guess, 0)
        if transform is None:
            continue
        warped = cv2.warpPerspective(ref, transform, current.shape[::-1])
        aligned = cv2.perspectiveTransform(src[:, None], transform)[:, 0]
        dst, ok, err = cv2.calcOpticalFlowPyrLK(warped, current, aligned, guess.copy(), **opts)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(current, warped, dst, aligned.copy(), **opts)
        valid = (ok.ravel() > 0) & (reverse.ravel() > 0) & (err.ravel() < 15)
        valid &= (np.linalg.norm(aligned - back, axis=1) < .8) & (np.linalg.norm(dst - guess, axis=1) < 16)
        valid &= (normals * unit(origin - xyz)).sum(1) > .25
        homogeneous = cv2.triangulatePoints(p, new, src.T, dst.T).T
        measured = homogeneous[:, :3] / np.where(abs(homogeneous[:, 3:]) > 1e-8, homogeneous[:, 3:], 1.)
        valid &= np.linalg.norm(project(new, measured) - dst, axis=1) < .85
        valid &= np.linalg.norm(measured - xyz, axis=1) < .025
        offsets.append(np.where(valid, ((measured - xyz) * normals).sum(1), np.nan))
    if len(offsets) < 2:
        raise ValueError("Açı farkı uygun değil. Örnekten biraz yana geçerek çek.")
    # Require agreement from two distinct source views before moving a vertex.
    data = np.ma.masked_invalid(offsets)
    median = np.ma.median(data, axis=0).filled(0)
    agree = np.abs(np.array(offsets) - median) < .003
    count = agree.sum(0)
    return count >= 2, np.where(agree, offsets, 0).sum(0) / np.maximum(count, 1)


def update(folder, archive, vertices, faces, quality, face, image):
    refs, center, normals = references(archive, vertices, faces, face)
    current, new, eye, frames = locate(folder, archive, refs, image)
    distance = np.linalg.norm(vertices - center, axis=1)
    visible = (normals * unit(eye - vertices)).sum(1) > .25
    inside = ((project(new, vertices) > 10) & (project(new, vertices) < np.array(current.shape[::-1])-10)).all(1)
    ids = np.flatnonzero((distance < RADIUS) & visible & inside)
    error = "Seçili bölgede yeterli ortak ayrıntı yok. Işığı sabitle ve bölgeyi ortalayarak tekrar çek."
    if len(ids) < 30 or distance[ids].min() > RADIUS / 3:
        raise ValueError(error)
    xyz = vertices[ids]
    valid, delta = measure(current, new, eye, frames, xyz, normals[ids], center)
    if valid.sum() < 20 or (distance[ids[valid]] < RADIUS * .55).sum() < 6:
        raise ValueError(error)
    dist, neighbors = cKDTree(xyz[valid]).query(xyz, k=16)
    weights = np.exp(-(dist / .011)**2) * (dist < .022)
    support = weights.sum(1)
    shift = (weights * delta[valid][neighbors]).sum(1) / np.maximum(support, 1e-6)
    taper = np.clip((RADIUS - distance[ids]) / .04, 0., 1.) * np.minimum(support / 6, 1.)
    # Keep the original scale and bound changes at thin edges.
    lo, hi = vertices.min(0), vertices.max(0)
    taper[np.min(np.minimum(xyz - lo, hi - xyz), axis=1) < .005] = 0
    vertices[ids] += normals[ids] * (np.clip(shift, -.004, .004) * taper * .6)[:, None]
    quality[ids] += (1 - quality[ids]) * taper * valid * .53
    return int((valid & (taper > 0)).sum())
