"""Fuse posed depth maps with soft foreground constraints on a common signed-distance grid."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

if __package__:
    from . import patches
    from .photogrammetry import image_mask
else:
    import patches
    from photogrammetry import image_mask


def refine_mask(photo, view):
    h, w = photo.shape[:2]
    base = image_mask(view, w, h)
    if view.get("corrected") or view.get("segmenter") == "birefnet" or not base.any():
        return base
    inside = cv2.distanceTransform(base, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(255 - base, cv2.DIST_L2, 5)
    labels = np.where(base > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    labels[outside > .45 * inside.max()] = cv2.GC_BGD
    labels[inside > .72 * inside.max()] = cv2.GC_FGD
    if not np.any(labels == cv2.GC_BGD):
        return base
    cv2.grabCut(photo, labels, None, None, None, 2, cv2.GC_INIT_WITH_MASK)
    clean = cv2.morphologyEx(labels & 1, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    loops, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not loops:
        return base
    mask = cv2.drawContours(np.zeros_like(base), [max(loops, key=cv2.contourArea)], -1, 255, -1)
    for hole in view.get("holes", []):
        cv2.fillPoly(mask, [np.rint(np.asarray(hole) * [w, h]).astype(np.int32)], 0)
    return mask if cv2.countNonZero(mask & base) > .57 * cv2.countNonZero(mask | base) else base


@dataclass
class Camera:
    number: int
    intr: np.ndarray
    rot: np.ndarray
    t: np.ndarray
    depth: np.ndarray | None = None
    aligned: bool = True
    primary: np.ndarray | None = None

    def change_frame(self, origin, axes, scale):
        # Input coordinates are mapped to origin + scale * axes @ x.
        self.t = (self.t + self.rot @ origin) / scale
        self.rot = self.rot @ axes
        if self.depth is not None:
            self.depth /= scale

    def project(self, xyz):
        v = xyz @ self.rot.T + self.t
        return v[..., :2] / np.maximum(v[..., 2:], 1e-6) * self.intr[:2] + self.intr[2:]


def contours(masks):
    result = {}
    for i, mask in masks.items():
        curves, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if curves:
            loop = max(curves, key=cv2.contourArea)
            result[i] = (loop[:, 0] + .5) / mask.shape[::-1]
    return result


def center_rays(cams, loops):
    matrices, offsets, extents = [], [], []
    for cam in cams:
        loop = loops[cam.number]
        c = (loop.min(0) + loop.max(0)) / 2
        jac = np.c_[np.eye(2), (cam.intr[2:] - c) / cam.intr[:2]]
        extents.append(max(np.ptp(loop, axis=0) / cam.intr[:2]))
        matrices.append(jac @ cam.rot)
        offsets.append(-jac @ cam.t)
    a, b = np.array(matrices), np.array(offsets)

    def residual(center):
        return np.linalg.norm(a @ center - b, axis=1)
    # A single incorrect registration can lie far behind the other cameras.
    pairs = list(itertools.combinations(range(len(cams)), 2))
    best = np.inf
    center = None
    for i, j in pairs[::max(1, len(pairs) // 180)]:
        v = np.linalg.lstsq(a[[i, j]].reshape(-1, 3), b[[i, j]].ravel(), rcond=None)[0]
        score = np.median(residual(v))
        if score < best:
            center, best = v, score
    for _ in range(3):
        keep = residual(center) < max(2.8 * best, 1e-7)
        center = np.linalg.lstsq(a[keep].reshape(-1, 3), b[keep].ravel(), rcond=None)[0]
    observed = np.array([(c.rot @ center + c.t)[2] for c in cams]) * extents
    scale = np.median(observed)
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("Kamera konumları tutarsız.")
    good = (observed > scale * .46) & (observed < scale * 1.7) & (residual(center) < scale * .18)
    return center, scale, [c for c, ok in zip(cams, good) if ok]


def sample(mask, uv, default=0.):
    h, w = mask.shape
    return cv2.remap(mask, np.float32(uv[:, 0] * w - .5).reshape(-1, 1),
                     np.float32(uv[:, 1] * h - .5).reshape(-1, 1), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=default).ravel()


def rough_hull(cams, masks):
    xyz = np.indices((48, 48, 48), dtype=np.float32).reshape(3, -1).T
    xyz = (xyz - 23.5) * .035
    hits = np.zeros(len(xyz), np.int32)
    for c in cams:
        for start in range(0, len(xyz), 24000):
            part = slice(start, start + 24000)
            hits[part] += sample(masks[c.number], c.project(xyz[part])) > 127
    return xyz[hits >= len(cams) - int(.12 * len(cams))]


def normalize_group(cams, masks, loops):
    origin, scale, valid = center_rays(cams, loops)
    if len(valid) < 3:
        return [], None
    for cam in valid:
        cam.change_frame(origin, np.eye(3), scale)
    hull = rough_hull(valid, masks)
    if len(hull) < 80:
        return [], None
    centroid = hull.mean(0)
    _, basis = np.linalg.eigh(np.cov(hull.T))
    basis = basis[:, [1, 2, 0]]
    if np.mean([c.rot[2] @ basis[:, 2] for c in valid]) > 0:
        basis[:, 2] *= -1
    if np.mean([c.rot[1] @ basis[:, 1] for c in valid]) > 0:
        basis[:, 1] *= -1
    basis[:, 0] = np.cross(basis[:, 1], basis[:, 2])
    length = np.ptp(hull @ basis, 0)[1]
    for cam in valid:
        cam.change_frame(centroid, basis, length)
    return valid, (hull - centroid) @ basis / length


# Represent outlines by their support in regularly spaced directions. Unlike
# raw masks, this is independent of contour sampling and image resolution.
ANGLES = np.arange(28) * 2 * np.pi / 28
DIR = np.stack([np.cos(ANGLES), np.sin(ANGLES)])
RIGID = Rotation.create_group("O").as_matrix()


def support_points(hull):
    rng = np.random.default_rng(0)
    return hull[np.unique((hull @ rng.normal(size=(3, 500))).argmax(axis=0))]


def fit_pose(points, cameras, loops, seeds, extra_cost=None):
    focal = np.array([c.intr[:2] for c in cameras])[:, None, :]
    principal = np.array([c.intr[2:] for c in cameras])[:, None, :]
    rot = np.array([c.rot for c in cameras])
    t = np.array([c.t for c in cameras])[:, None, :]
    target = np.stack([(loops[c.number] @ DIR).max(0) for c in cameras])
    extent = np.array([max(np.ptp(loops[c.number], 0)) for c in cameras])[:, None]

    def transform(x, initial):
        orientation = Rotation.from_rotvec(x[:3]).as_matrix() @ initial
        return x[3:6], orientation, math.exp(x[6]) if len(x) > 6 else 1.

    def fun(x, initial):
        origin, axes, scale = transform(x, initial)
        coords = (scale * (points @ axes.T) + origin) @ rot.transpose(0, 2, 1) + t
        image = coords[:, :, :2] / np.maximum(.01, coords[:, :, 2:]) * focal + principal
        return (((image @ DIR).max(1) - target) / extent).ravel()

    def error(x, r):
        return np.mean(np.minimum(abs(fun(x, r)), .09)) + (extra_cost(x, r) if extra_cost else 0)

    best = (np.inf, None)
    for x, r in sorted(seeds, key=lambda item: error(*item))[:8]:
        sol = least_squares(fun, x, args=(r,), loss="soft_l1", f_scale=.018, max_nfev=26)
        e = error(sol.x, r)
        if e < best[0]:
            best = e, transform(sol.x, r)
    return best


def appearance(points, cams, photos):
    # Use colors only to disambiguate similarly shaped sides, never as height.
    from scipy.spatial import ConvexHull
    hull = ConvexHull(points)
    triangles = points[hull.simplices]
    xyz = triangles.mean(1)
    weights = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    colors = np.zeros((len(xyz), 3))
    count = np.zeros(len(xyz))
    for cam in cams:
        photo = photos[cam.number]
        h, w = photo.shape[:2]
        uv = cam.project(xyz) * [w, h]
        x, y = np.int32(uv.T)
        facing = ((-cam.rot.T @ cam.t - xyz) * hull.equations[:, :3]).sum(1) / cam.t[2]
        score = np.maximum(facing - .1, 0) ** 2
        score[(x < 0) | (y < 0) | (x >= w) | (y >= h)] = 0
        colors += photo[y.clip(0,h-1), x.clip(0,w-1)] * score[:, None]
        count += score
    return colors / np.maximum(count[:,None],1e-8), np.minimum(1, count * 12) * weights

def align_group(points, cams, loops, main, photos, face=None):
    colors, weights = appearance(points, main, photos)
    view = np.mean([c.rot[2] for c in main], axis=0)
    other = np.mean([c.rot[2] for c in cams], axis=0)

    def penalty(x, r):
        # Disjoint view sets usually see opposite faces of the subject.
        axes = Rotation.from_rotvec(x[:3]).as_matrix() @ r
        candidate = [Camera(c.number, c.intr, c.rot @ axes, (c.rot @ x[3:6] + c.t) / math.exp(x[6])) for c in cams]
        patch, confidence = appearance(points, candidate, photos)
        overlap = np.minimum(weights, confidence)
        delta = np.average(np.linalg.norm(colors - patch, axis=1), weights=overlap) if overlap.sum() > .05 else 90
        direction = axes.T @ other
        if face:
            sign = 1 if face == "bottom" else -1
            return .08 * (1 - sign * direction[2] / np.linalg.norm(other)) + .00010 * delta
        return .024 * max(0., view @ direction) + .00010 * delta

    error, (offset, axes, scale) = fit_pose(points, cams, loops, [(np.zeros(7), r) for r in RIGID], penalty)
    if error > .065 or not .5 < scale < 2:
        return []
    for cam in cams:
        cam.change_frame(offset, axes, scale)
    return cams

def end_hints(cams, photos, masks, labels, points):
    """Resolve opposite narrow profiles using the measured upper surface as a color reference."""
    span = np.ptp(points, axis=0)
    if span[0] >= .85 * span[1]:
        return {}
    middle = (points[:, 1].max() + points[:, 1].min()) / 2
    contrasts = []
    for c in cams:
        if c.depth is None or -c.rot[2, 2] < .6:
            continue
        y, x = np.nonzero(c.depth > 0)
        y, x = y[::8], x[::8]
        uv = (np.c_[x, y] + .5) / c.depth.shape[::-1]
        rays = np.c_[(uv - c.intr[2:]) / c.intr[:2], np.ones(len(x))]
        along = (rays * c.depth[y, x, None] - c.t) @ c.rot[:, 1] - middle
        u, v = np.int32(uv * photos[c.number].shape[1::-1]).T
        pixels = photos[c.number][v, u].astype(float)
        ends = [pixels[sign * along > .17 * span[1]] for sign in (-1, 1)]
        if min(map(len, ends)) >= 50:
            contrasts.append(ends[1].mean(0) - ends[0].mean(0))
    if len(contrasts) < 3:
        return {}
    axis = np.median(contrasts, axis=0)
    if np.linalg.norm(axis) < 35 or np.mean(np.array(contrasts) @ axis > 0) < .8:
        return {}
    axis /= np.linalg.norm(axis)
    # Flipping the arbitrary PCA axis must reverse the vote, not select
    # the opposite quantile of the same photographed band.
    quantile = 75 if axis.sum() >= 0 else 25
    profiles = {}
    horizontal = {c.number for c in cams if abs(c.rot[2, 2]) < .3}
    for i in labels.keys() - {c.number for c in cams if c.number not in horizontal}:
        if labels[i] != "side" and i not in horizontal:
            continue
        x, y, w, h = cv2.boundingRect(masks[i])
        if h < 6:
            continue
        band = np.s_[y:y+h//3, x:x+w]
        pixels = photos[i][band][masks[i][band] > 127]
        if len(pixels) > 30:
            profiles[i] = (w/h, np.percentile(pixels @ axis, quantile))
    if len(profiles) < 4:
        return {}
    narrow = min(r for r, _ in profiles.values())
    if max(r for r, _ in profiles.values()) < narrow * 1.3:
        return {}
    values = {i: value for i, (ratio, value) in profiles.items() if ratio < narrow * 1.23}
    if len(values) < 2 or np.ptp(list(values.values())) < 45:
        return {}
    center = (max(values.values()) + min(values.values())) / 2
    return {i: int(np.sign(value-center)) for i, value in values.items() if abs(value-center) > 18}


def estimate_view(i, known, points, loops, aspect, face=None, end=0):
    f = np.median([min(c.intr[:2]) for c in known])
    intr = np.array([f * max(1, 1 / aspect), f * max(1, aspect), .5, .5])
    cam = Camera(i, intr, np.eye(3), np.zeros(3), aligned=False)
    loop = (loops[i] - .5) / intr[:2]
    center = (loop.max(0) + loop.min(0)) * .5
    extent = np.ptp(loop, 0)
    if min(extent) <= 0:
        return None
    rotations = list(RIGID)
    if face == "side":
        rotations.extend(np.array([[np.cos(a), np.sin(a), 0], [0, 0, -1],
                                   [-np.sin(a), np.cos(a), 0]]) for a in np.arange(16)*np.pi/8)
    earlier = sorted((c for c in known if c.number < i), key=lambda c: -c.number)
    later = sorted((c for c in known if c.number > i), key=lambda c: c.number)
    prior = None
    if earlier and later:
        left, right = earlier[0], later[0]
        ratio = (i - left.number) / (right.number - left.number)
        delta = Rotation.from_matrix(left.rot.T @ right.rot).as_rotvec()
        if len(earlier) > 1 and np.linalg.norm(delta) > 2.2:
            prev = Rotation.from_matrix(earlier[1].rot.T @ left.rot).as_rotvec()
            if prev @ delta < 0:
                delta *= 1 - 2 * np.pi / np.linalg.norm(delta)
        prior = left.rot @ Rotation.from_rotvec(delta * ratio).as_matrix()
        rotations.append(prior)
    seeds = []
    for r in rotations:
        size = np.ptp(points @ r[:2].T, 0)
        distance = max(.8, np.mean(size / extent))
        seeds.append((np.r_[np.zeros(3), center * distance, distance], r))

    def penalty(x, r):
        if face:
            pose = Rotation.from_rotvec(x[:3]).as_matrix() @ r
            z = pose[2, 2]
            if face == "side":
                opposite = max(0., .65 + end * pose[2, 1]) if end else 0.
                return .06 * abs(z) + .005 * (1 + pose[1, 2]) + .035 * opposite
            return .045 * (1 + (z if face == "top" else -z))
        if prior is None:
            return 0
        return .012 * np.linalg.norm(Rotation.from_rotvec(x[:3]).as_matrix() @ r - prior)

    err, (t, rot, _) = fit_pose(points, [cam], loops, seeds, penalty)
    if err > .055 or t[2] <= .5:
        return None
    cam.t, cam.rot = t, rot
    return cam


def outline_agreement(cam, points, loop):
    """Overlap of the convex projected shape and the photographed outline."""
    size = 256
    drawn = []
    for uv in (cam.project(points), loop):
        canvas = np.zeros((size, size), np.uint8)
        polygon = np.int32(np.clip(np.rint(uv * size), -4 * size, 5 * size))
        cv2.fillConvexPoly(canvas, cv2.convexHull(polygon.reshape(-1, 1, 2)), 1)
        drawn.append(canvas > 0)
    return np.count_nonzero(drawn[0] & drawn[1]) / max(1, np.count_nonzero(drawn[0] | drawn[1]))


def misplaced(cams, points, loops):
    """Photos whose outline contradicts the shape that the other photos agree on."""
    scores = np.array([outline_agreement(c, points, loops[c.number]) for c in cams])
    limit = min(.82, np.median(scores) - .1)
    worst = [c for _, c in sorted(zip(scores, cams), key=lambda item: item[0]) if _ < limit]
    # Never discard so many photos that the remaining ones define the shape alone.
    return worst[:max(0, min(len(cams) // 5, len(cams) - 3))]


def join_group(group, used):
    """Place a group through a photo it shares with the placed cameras. Needs no shape guess."""
    placed = {c.number: c for c in used if c.depth is not None}
    best = None
    for cam in group:
        ref = placed.get(cam.number)
        if ref is None or cam.depth is None:
            continue
        depth = cv2.resize(cam.depth, ref.depth.shape[::-1], interpolation=cv2.INTER_NEAREST)
        valid = (depth > 0) & (ref.depth > 0) & np.isfinite(depth) & np.isfinite(ref.depth)
        count = np.count_nonzero(valid)
        if count < 200 or (best and count <= best[0]):
            continue
        # Both depth maps show the same surface, so their ratio is the scale between the groups.
        ratios = ref.depth[valid] / depth[valid]
        scale = np.median(ratios)
        if np.median(abs(ratios / scale - 1)) < .03:
            best = count, scale, cam, ref
    if best is None:
        return []
    _, scale, cam, ref = best
    turn, offset = cam.rot.T @ ref.rot, cam.rot.T @ (ref.t / scale - cam.t)
    result = []
    for c in group:
        if c.number not in {u.number for u in used}:
            depth = None if c.depth is None else c.depth * scale
            result.append(Camera(c.number, c.intr, c.rot @ turn, scale * (c.rot @ offset + c.t), depth,
                                 primary=c.primary))
    return result


def group_face(cams, labels):
    votes = [labels.get(c.number) for c in cams]
    if np.linalg.norm(np.mean([c.rot[2] for c in cams], axis=0)) < .75:
        return None
    for face, opposite in (("top", "bottom"), ("bottom", "top")):
        if votes.count(face) >= 3 and votes.count(face) > len(votes)/2 and opposite not in votes:
            return face


def orient_surface(cams, hull, masks, labels):
    """Limit the unobserved extension of a one-sided hull using side silhouettes."""
    face = group_face(cams, labels)
    if not face:
        return None
    ratios = []
    for i in masks.keys() - {c.number for c in cams}:
        if labels.get(i) == "side":
            _, _, w, h = cv2.boundingRect(masks[i])
            if w > h > 0:
                ratios.append(h/w)
    if len(ratios) < 3:
        return None
    up = -np.mean([c.rot[2] for c in cams], axis=0)
    up /= np.linalg.norm(up)
    if face == "bottom":
        up *= -1
    axis = np.argmax(abs(up))
    if abs(up[axis]) > .97:
        up = np.eye(3)[axis] * np.sign(up[axis])
    flat = hull - np.outer(hull @ up, up)
    long = np.linalg.eigh(np.cov(flat.T))[1][:, -1]
    axes = np.stack([np.cross(long, up), long, up], axis=1)
    rotated = hull @ axes
    height = np.median(sorted(ratios)[:3]) * np.ptp(rotated[:, 1])
    surfaces = []
    sign = 1 if face == "top" else -1
    for c in cams:
        if c.depth is None:
            continue
        y, x = np.nonzero(c.depth > 0)
        if len(x) < 50:
            continue
        uv = (np.c_[x, y] + .5) / c.depth.shape[::-1]
        rays = np.c_[(uv - c.intr[2:]) / c.intr[:2], np.ones(len(x))]
        z = (rays * c.depth[y, x, None] - c.t) @ (c.rot @ up)
        surfaces.append(np.percentile(sign*z, [5, 99]))
    if len(surfaces) < 3:
        return None
    lower, roof = np.median(surfaces, axis=0)
    if roof - lower > height * 1.15:
        return None
    z = rotated[:, 2] * sign
    trimmed = rotated[(z >= roof - height) & (z <= roof + .015)]
    if len(trimmed) < 80 or np.ptp(trimmed[:, 1]) < .75 * np.ptp(rotated[:, 1]):
        return None
    center = (trimmed.max(0) + trimmed.min(0)) / 2
    scale = np.ptp(trimmed[:, 1])
    for c in cams:
        c.change_frame(axes @ center, axes, scale)
    return (trimmed - center) / scale


def check_profiles(labels, photos, masks, placed):
    """Check isolated votes against visually similar profiles, independent of file order."""
    checked = labels.copy()
    thumbs = {i: cv2.resize(photos[i], (16, 16), interpolation=cv2.INTER_AREA).astype(float)
              for i in labels}
    for i, face in labels.items():
        if face == "side" or i in placed:
            continue
        _, _, w, h = cv2.boundingRect(masks[i])
        if w < 1.5*h:
            continue
        nearest = sorted((np.mean(abs(thumbs[i] - thumbs[j])), j) for j in labels if j != i)[:3]
        if len(nearest) == 3 and all(d < 25 and labels[j] == "side" for d, j in nearest):
            checked[i] = "side"
    return checked


def register(groups, masks, photos, measured=(), labels=None, report=None):
    # Cameras in `measured` come from the marker sheet. A bad outline must not move them.
    loops = contours(masks)
    used, reference = [], None
    labels = labels if labels and not measured else {}
    guided = False
    groups = sorted(groups, key=len, reverse=True)
    waiting = list(groups)
    while waiting:
        # Groups sharing a photo with the placed ones go first. Their position is measured.
        joined = []
        for group in waiting:
            if used:
                joined = join_group([c for c in group if c.number in loops], used)
                agreement = [outline_agreement(c, reference, loops[c.number]) for c in joined]
                if joined and np.median(agreement) > .7:
                    used.extend(joined)
                    break
                joined = []
        if joined:
            waiting = [g for g in waiting if g is not group]
            continue
        group = waiting.pop(0)
        possible = [c for c in group if c.number in loops and c.number not in {v.number for v in used}]
        if len(possible) < 3:
            continue
        valid, hull = normalize_group(possible, masks, loops)
        if not valid:
            continue
        if reference is None:
            oriented = orient_surface(valid, hull, masks, labels) if labels else None
            # Mixed groups already constrain the height. Validate the principal
            # axes with independent top and profile observations, without trimming.
            top = [c for c in valid if labels.get(c.number) == "top" and -c.rot[2, 2] > .6]
            side = [c for c in valid if labels.get(c.number) == "side" and abs(c.rot[2, 2]) < .3]
            guided = oriented is not None or (len(top) >= 3 and len(side) >= 2)
            if oriented is not None:
                hull = oriented
            if guided and report is not None:
                report["faceGuided"] = True
            reference = support_points(hull)
            used.extend(valid)
        else:
            face = group_face(valid, labels) if guided else None
            used.extend(align_group(reference, valid, loops, used, photos, face))
    if len(used) < 3:
        raise ValueError("En az üç güvenilir kamera konumu gerekli. Birbirine yakın açılardan daha fazla fotoğraf çek.")
    ends = {}
    if guided:
        labels = check_profiles(labels, photos, masks, {c.number for c in used})
        ends = end_hints(used, photos, masks, labels, reference)
    def shape(cams):
        # Every placed outline narrows the shape, including the opposite side.
        hull = rough_hull(cams, masks)
        return support_points(hull) if len(hull) >= 80 else reference

    def place(points):
        found = (estimate_view(i, used, points, loops, masks[i].shape[1] / masks[i].shape[0],
                               labels.get(i) if guided else None, ends.get(i, 0))
                 for i in sorted(loops.keys() - {c.number for c in used}))
        return [cam for cam in found if cam]

    if len(used) < len(loops) and not guided:
        reference = shape(used)
    silhouettes = place(reference)
    if silhouettes:
        # The first pass fills in unseen sides. Position those photos again on the improved shape.
        reference = shape(used + silhouettes)
        silhouettes = place(reference)
    wrong = {c.number for c in misplaced(used, reference, loops)} - set(measured)
    if wrong:
        used = [c for c in used if c.number not in wrong]
        reference = shape(used + silhouettes)
        silhouettes = place(reference)
    if ends and report is not None:
        report["endDirections"] = {str(c.number): (-c.rot[2]).round(4).tolist()
                                   for c in used + silhouettes if c.number in ends}
    return used + silhouettes, reference


def table_frame(cams, sheet, points):
    """Stand the model upright on the marker sheet. Returns its table height and millimetres per unit."""
    known = [(c, *sheet[c.number][1:]) for c in cams if c.number in sheet and sheet[c.number][0] is c]
    if len(known) < 3:
        return points, None, None
    axes = Rotation.from_matrix([rot.T @ c.rot for c, rot, _ in known]).mean().as_matrix()
    before = np.array([-rot.T @ t for _, rot, t in known])
    after = np.array([-c.rot.T @ c.t for c, _, _ in known])
    scale = np.linalg.norm(before - before.mean(0)) / np.linalg.norm(after - after.mean(0))
    origin = before.mean(0) - scale * axes @ after.mean(0)
    up = axes.T @ [0., 0., 1.]
    flat = points - points.mean(0)
    flat = flat - np.outer(flat @ up, up)
    long = np.linalg.eigh(np.cov(flat.T))[1][:, -1]
    long -= (long @ up) * up
    long /= np.linalg.norm(long)
    basis = np.stack([np.cross(long, up), long, up], axis=1)
    for c in cams:
        c.rot = c.rot @ basis
    return points @ basis, float(-origin[2] / scale), float(scale)


def unseen_area(vertices, faces, cams, base=None):
    """Share of the surface that no photo faces. Its shape is a guess."""
    corners = vertices[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    if np.einsum("ij,ij->", corners[:, 0], normals) < 0:
        normals = -normals
    area = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(area[:, None], 1e-12)
    middle = corners.mean(1)
    seen = np.zeros(len(faces), bool)
    for c in cams:
        ray = -c.rot.T @ c.t - middle
        seen |= (ray * normals).sum(1) > .1 * np.linalg.norm(ray, axis=1)
    if base is not None:
        # The side resting on the sheet is known to be flat.
        seen |= (normals[:, 2] < -.7) & (middle[:, 2] < base + .04)
    return round(float(100 * area[~seen].sum() / max(area.sum(), 1e-12)), 1)


def orbit_frame(cameras, points):
    """Identify a full, single-height orbit looking down on the subject."""
    views = [c for c in cameras if c.aligned and c.depth is not None]
    if len(views) < 6:
        return None
    directions = np.stack([c.rot[2] for c in views])
    mean = directions.mean(0)
    _, spread, axes = np.linalg.svd(directions - mean, full_matrices=False)
    if spread[1] < .45 or spread[2] > .16 * spread[1]:
        return None
    up = axes[-1] if axes[-1] @ mean < 0 else -axes[-1]
    angles = np.degrees(np.arcsin(np.clip(-directions @ up, -1., 1.)))
    if angles.min() < 15 or angles.max() > 72 or np.ptp(angles) > 16:
        return None
    azimuth = np.sort(np.arctan2(directions @ axes[1], directions @ axes[0]))
    if np.max(np.diff(np.r_[azimuth, azimuth[0]+2*np.pi])) > np.radians(105):
        return None
    # The cone hidden under the object can be wider than the real footprint.
    # Align height with the orbit axis before computing horizontal dimensions.
    xy = points @ axes[:2].T
    long = np.linalg.eigh(np.cov(xy.T))[1][:, -1] @ axes[:2]
    if long[1] < 0:
        long *= -1
    return np.stack([np.cross(long, up), long, up], axis=1), angles


def support_plane(cameras, depths):
    # Detect a flat supporting face only when measurements span most of it.
    samples = []
    for c in cameras:
        if c.number not in depths or c.rot[2, 2] < .4:
            continue
        depth = depths[c.number]
        y, x = np.nonzero(depth)
        y, x = y[::12], x[::12]
        uv = (np.column_stack((x, y)) + .5) / depth.shape[::-1]
        rays = np.column_stack(((uv - c.intr[2:]) / c.intr[:2], np.ones(len(x))))
        samples.append((rays * depth[y, x, None] - c.t) @ c.rot)
    if len(samples) < 3:
        return None
    pts = np.vstack(samples)
    pts = pts[pts[:, 2] < -.04]
    if len(pts) < 400:
        return None
    rng = np.random.default_rng(13)
    design = np.column_stack((pts[:, :2], np.ones(len(pts))))
    best = 0
    for _ in range(80):
        idx = rng.choice(len(pts), 3, replace=False)
        abc = np.linalg.lstsq(design[idx], pts[idx, 2], rcond=None)[0]
        if np.linalg.norm(abc[:2]) > .4:
            continue
        on_plane = abs(design @ abc - pts[:, 2]) < .005
        if on_plane.sum() <= max(best, .55 * len(pts)):
            continue
        best, mask = on_plane.sum(), on_plane
    if best and all(np.ptp(pts[mask, :2], axis=0) > [.27, .56]):
        return np.linalg.lstsq(design[mask], pts[mask, 2], rcond=None)[0]
    return None


def orbit_ceiling(cameras, depths, lo, resolution, shape):
    """Bound false peaks above a single-ring scan by nearby stereo observations."""
    layers = []
    for c in cameras:
        if c.number not in depths or not c.aligned:
            continue
        depth = depths[c.number]
        y, x = np.nonzero(depth)
        uv = (np.column_stack((x, y)) + .5) / depth.shape[::-1]
        rays = np.column_stack(((uv - c.intr[2:]) / c.intr[:2], np.ones(len(x))))
        xyz = (rays * depth[y, x, None] - c.t) @ c.rot
        ij = np.rint((xyz-lo)[:, :2]*resolution).astype(int)
        ok = ((ij >= 0) & (ij < shape[:2])).all(1)
        layer = np.full(tuple(shape[:2]), -np.inf, np.float32)
        np.maximum.at(layer, tuple(ij[ok].T), xyz[ok, 2])
        layers.append(ndimage.maximum_filter(layer, 5))
    if len(layers) < 3:
        return None
    # Require two views at comparable height, ignoring isolated outliers.
    values = np.sort(np.stack(layers), axis=0)
    close = np.isfinite(values[:-1]) & (values[1:] < values[:-1] + .015)
    surface = np.where(close, values[1:], -np.inf).max(0)
    good = np.isfinite(surface)
    if good.sum() < .05 * np.prod(shape[:2]):
        return None
    # Do not extrapolate local depressions into unseen areas. Only limit
    # the global top when a high point is corroborated over a neighborhood.
    roof = ndimage.median_filter(surface, size=5)
    return float(np.max(roof)) + .012 if np.isfinite(roof).any() else None


def plane_fallback(depth, x, y, visible, measured):
    """Recover gaps missed by the radial search, without reusing interpolated samples."""
    h, w = depth.shape
    # A 5x5 grid bounds the cost even on high resolution images.
    dy, dx = np.mgrid[-2:3, -2:3].reshape(2, -1)
    scale = max(h, w)
    steps = {1, 2, max(3, round(scale / 300)), max(4, round(scale / 150)), max(5, round(scale / 90))}
    for step in sorted(steps):
        ids = np.flatnonzero(visible & (measured == 0))
        if not ids.size:
            break
        a, b = x[ids, None] + dx * step, y[ids, None] + dy * step
        z = depth[b.clip(0, h-1), a.clip(0, w-1)]
        valid = (a >= 0) & (a < w) & (b >= 0) & (b < h) & (z > 0) & np.isfinite(z)
        # Interpolation only: require samples surrounding the center in 2D.
        keep = valid.sum(1) >= 8
        for i, j in ((1,0), (0,1), (1,1), (1,-1)):
            side = dx*i + dy*j
            keep &= valid[:, side < 0].any(1) & valid[:, side > 0].any(1)
        if not keep.any():
            continue
        valid, z = valid[keep], z[keep]
        # Reject edges and inconsistent measurements before using the fit.
        design = np.column_stack((dx, dy, np.ones_like(dx))).astype(float)
        weights = valid.astype(float)
        inv = np.divide(1., z, where=valid, out=np.zeros_like(z))
        gram = (weights @ (design[:,:,None]*design[:,None,:]).reshape(-1,9)).reshape(-1,3,3)
        coeff = np.linalg.solve(gram, (inv @ design)[...,None])[...,0]
        center = 1 / np.maximum(coeff[:,2], 1e-9)
        residual = np.abs(inv - coeff @ design.T) * center[:,None]**2
        span = np.where(valid,z,0).max(1) - np.where(valid,z,np.inf).min(1)
        accept = (span < .025*center) & ((residual*weights).max(1) <= .003)
        measured[ids[keep][accept]] = center[accept]
    return measured


def sample_depth(depth, x, y, visible):
    """Interpolate small stereo holes only between agreeing, opposing samples."""
    measured = depth[y, x].copy()
    direct = measured > 0
    missing = np.flatnonzero(visible & ~direct)
    if not missing.size:
        return measured, direct
    h, w = depth.shape
    radius = int(np.clip(round(max(h, w) * .01), 3, 12))
    u, v = x[missing], y[missing]
    estimates = []
    # Inverse depth is affine on a plane in a pinhole camera. Search both
    # sides of the hole; never extrapolate from a single edge or another fill.
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        steps = np.arange(1, 1 + round(radius / math.hypot(dx, dy)))
        def first(sign):
            a = u[:, None] + sign * dx * steps
            b = v[:, None] + sign * dy * steps
            inside = (a >= 0) & (a < w) & (b >= 0) & (b < h)
            samples = depth[b.clip(0, h-1), a.clip(0, w-1)]
            good = inside & (samples > 0) & np.isfinite(samples)
            idx = good.argmax(axis=1)
            values = samples[np.arange(len(u)), idx]
            return np.where(good.any(1), values, 0.), steps[idx]
        left, a = first(-1)
        right, b = first(1)
        valid = (left > 0) & (right > 0) & (abs(left-right) <= .012 * np.minimum(left, right))
        center = (a+b) * left * right / np.maximum(b*right + a*left, 1e-9)
        estimates.append(np.where(valid, center, 0.))
    values = np.array(estimates)
    count = (values > 0).sum(0)
    spread = values.max(0) - np.where(values > 0, values, np.inf).min(0)
    keep = (count >= 2) & (spread <= .004)
    measured[missing[keep]] = values[:, keep].sum(0) / count[keep]
    return plane_fallback(depth, x, y, visible, measured), direct


def refine_surface(vertices, faces, normals, cameras, depths, photos, cancel, gray_frames=None):
    """Regularize uncertain regions and restore relief from independent depth observations."""
    from scipy.sparse import csr_matrix

    edges = np.concatenate((faces[:, :2], faces[:, 1:], faces[:, [2, 0]]))
    adjacency = csr_matrix((np.ones(len(edges)), edges.T), shape=(len(vertices),) * 2)
    adjacency = adjacency + adjacency.T
    adjacency = adjacency.multiply(1 / np.maximum(adjacency.sum(axis=1).A, 1)).tocsr()

    def smooth(values, steps, rate=.55):
        for _ in range(steps):
            values = values + rate * (adjacency @ values - values)
        return values

    # A broad surface estimate removes ripples from silhouettes with weak texture.
    base = smooth(vertices, 64)
    normal = smooth(normals.astype(float), 18)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    offsets, weights, ridges, direct_hits, relief, seams = [], [], [], [], [], []
    for cam in cameras:
        if cancel.is_set():
            raise InterruptedError
        if cam.number not in depths:
            continue
        depth = depths[cam.number]
        h, w = depth.shape
        xyz = base @ cam.rot.T + cam.t
        ray = xyz / np.maximum(xyz[:, 2:], 1e-6)
        cosine = -np.sum((normal @ cam.rot.T) * ray, axis=1)
        uv = ray[:, :2] * cam.intr[:2] + cam.intr[2:]
        x, y = np.int32(uv * [w, h]).T
        visible = (cosine > .38) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        x, y = x.clip(0, w-1), y.clip(0, h-1)
        measured, direct = sample_depth(depth, x, y, visible)
        delta = (xyz[:, 2] - measured) * cosine
        valid = visible & (measured > 0) & (abs(delta) < .036)
        offsets.append(np.where(valid, delta, 0.).astype(np.float32))
        direct_hits.append(valid & direct)
        weights.append(np.where(valid, cosine**2 * np.where(direct, 1., .65), 0.).astype(np.float32))
        # Image lines can reinforce a measured valley but never set its depth.
        gray = (gray_frames[cam.number] if gray_frames is not None else
                cv2.cvtColor(photos[cam.number], cv2.COLOR_BGR2GRAY))
        gray = cv2.resize(gray, (w, h))
        response = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        ridges.append(np.minimum(response[y, x].astype(np.float32) / 12, 1.))
        # A narrow valley has brighter banks on *both* sides. A paint
        # boundary or the side of a sticker usually has only one.
        lum = cv2.GaussianBlur(np.float32(gray), (5, 5), 1.)
        center = lum[y, x]
        signal = np.zeros_like(center)
        for dx, dy in ((4, 0), (0, 4), (3, 3), (3, -3), (7, 0), (0, 7)):
            left = lum[(y-dy).clip(0,h-1), (x-dx).clip(0,w-1)]
            right = lum[(y+dy).clip(0,h-1), (x+dx).clip(0,w-1)]
            contrast = (np.minimum(left, right)-center)/(center+12)
            signal = np.maximum(signal, contrast)
        seams.append(np.where(visible & (cosine > .55), np.clip((signal-.045)*8, 0., 1.), 0.))
        # Compare direct depths to a local surface in each camera, before
        # voxel filtering erases narrow recesses. Never carve from ink alone.
        def blur(a):
            return cv2.GaussianBlur(a, (0, 0), max(2., max(h, w)*.007))
        coverage = blur(np.float32(depth > 0))
        local = blur(depth) / np.maximum(coverage, 1e-6)
        valley = (depth[y, x] - local[y, x]) * cosine
        relief.append(np.where(valid & direct & (coverage[y, x] > .65)
                               & (valley > .001) & (valley < .018), valley, 0.))
    observations, confidence = np.array(offsets), np.array(weights)
    direct_hits = np.array(direct_hits)
    if gray_frames is not None:
        active = [c for c in cameras if c.number in depths]
        for spacing in (.005, .011):
            patches.recover(base, normal, active, depths, gray_frames, observations, confidence, cancel,
                            spacing=spacing, measured=direct_hits)
    def average(values, weight):
        return (values * weight).sum(0) / np.maximum(weight.sum(0), 1e-6)

    # Downweight inconsistent depths, including views grazing the surface.
    # A weighted median keeps a single remote surface from dragging the
    # initial estimate away from a cluster of agreeing measurements.
    order = observations.argsort(axis=0)
    cumulative = np.take_along_axis(confidence, order, axis=0).cumsum(0)
    mid = (cumulative >= .5*cumulative[-1]).argmax(0)
    ids = np.arange(len(mid))
    shift = observations[order[mid, ids], ids]
    for _ in range(2):
        weights = confidence / (1 + ((observations - shift) / .004)**2)
        shift = average(observations, weights)
    support = (weights > .15).sum(0)
    trust = np.clip((support - 1) / 3, 0., 1.) * np.minimum(weights.sum(0) / 1.8, 1.)
    # Interpolation alone cannot certify a surface, even across many views.
    trust *= (direct_hits & (weights > .15)).any(0)
    lines = average(np.array(ridges), weights)
    # Suppress isolated matches and taper corrections at the edge of a patch.
    density = smooth(trust, 22)
    fine = smooth(shift * trust, 6) * np.clip(density * 1.7, 0., 1.)
    valley = np.minimum(fine - smooth(fine, 18), 0.)
    detail = fine + valley * np.clip(smooth(lines, 3) * 2, 0., 1.)
    grooves = np.array(relief)
    supported = (grooves > 0) & (weights > .15) & (np.array(ridges) > .25)
    observed = average(grooves, supported * weights)
    reliable = (supported & (abs(grooves-observed) < .003)).sum(0) >= 2
    detail = np.where(reliable, np.minimum(detail, smooth(fine, 12)-observed), detail)
    # Limit displacement across abrupt visibility changes and keep thin parts.
    original = np.sum((vertices - base) * normal, axis=1)
    residual = smooth(original, 12)
    offset = detail + residual * (1 - smooth(trust, 6)) * .16
    surface = smooth(base + normal * np.clip(offset, -.018, .018)[:, None], 4)
    # Preserve sub-voxel grooves only when the projected lines coincide in
    # at least three calibrated photos and nearby depth observations agree.
    score = np.array(seams)
    seen = (score > .25).sum(0)
    agreement = np.clip((seen-2)/3, 0., 1.) * score.max(0)
    depression = np.maximum(smooth(shift, 26)-shift, 0.)
    evidence = np.maximum(depression, np.where(reliable, observed, 0.))
    amount = np.minimum(.008, evidence)*agreement*trust
    return surface - normal * smooth(amount, 1)[:, None], density


def volume(cameras, masks, corrected, points, progress, cancel, photos, resolution=232, gray_frames=None, report=None, base=None):
    orbit = orbit_frame(cameras, points) if base is None else None
    if orbit is not None:
        axes, angles = orbit
        points = points @ axes
        for c in cameras:
            c.rot = c.rot @ axes
        if report is not None:
            report["orbitElevation"] = [round(float(angles.min())), round(float(angles.max()))]
    lo, hi = points.min(0) - .095, points.max(0) + .095
    if base is not None:
        lo[2] = max(lo[2], base - .05)
    resolution = min(resolution, int((8_500_000 / np.prod(hi - lo))**(1/3)))
    shape = np.ceil((hi - lo) * resolution).astype(int)
    if np.prod(shape) > 9_000_000:
        raise ValueError("Kamera ölçeği tutarsız. Daha fazla açı ekle.")
    field = np.empty(tuple(shape), np.float32)
    measured, votes, outside = (np.zeros_like(field) for _ in range(3))
    n = len(cameras)
    # The first few extreme projections are retained to limit the effect of
    # an occasional shadow, a missing piece, or a small alignment error.
    trim = min(4, int(n * .12))
    distances, depths, projections = {}, {}, {}
    sample_counts = {}
    for c in cameras:
        i = c.number
        m = masks[i]
        distances[i] = cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(255 - m, cv2.DIST_L2, 5)
        projections[i] = np.float32(np.column_stack((c.rot, c.t)))
        if c.depth is None:
            continue
        h, w = c.depth.shape
        inside = cv2.erode(cv2.resize(m, (w, h)), np.ones((7, 7), np.uint8))
        depth = c.depth
        valid = (inside > 127) & (depth > 0) & (abs(depth - c.t[2]) < .72)
        if np.count_nonzero(valid) < 40:
            continue
        sample_counts[i] = int(np.count_nonzero(valid))
        depths[i] = np.where(valid, depth, 0).astype(np.float32)
    if len(depths) < 3:
        raise ValueError("Ortak yüzey ayrıntısı yetersiz. Işığı sabitle ve daha küçük açı adımlarıyla tekrar çek.")
    # Large windows can cross an outline. Use them for local refinement,
    # never for carving the base shape when fine stereo has enough views.
    primary = {}
    for c in cameras:
        if c.number in depths:
            z = depths[c.number]
            z = z if c.primary is None else np.where(c.primary, z, 0.)
            if np.count_nonzero(z) >= 40:
                primary[c.number] = z
    carving = primary if len(primary) >= 3 else depths
    plane = support_plane(cameras, carving) if base is None else np.array([0., 0., base])
    # Each slab fits OpenCV's coordinate limits independently of object size.
    yz = np.indices(tuple(shape[1:]), dtype=np.float32)
    y = (lo[1] + yz[0] / resolution).astype(np.float32)
    z = (lo[2] + yz[1] / resolution).astype(np.float32)
    for start in range(0, shape[0], 8):
        if cancel.is_set():
            raise InterruptedError
        progress(86 + int(11 * start / shape[0]), "Derinlik ve nesne sınırları birleştiriliyor")
        block = field[start:start + 8]
        x = np.float32(lo[0] + np.arange(start, start + len(block)) / resolution)[:, None, None]
        nearest = np.full((trim + 2, *block.shape), .06, np.float32)
        hard = np.full_like(block, .06)
        total, weight, free = (np.zeros_like(block) for _ in range(3))
        for c in cameras:
            i = c.number
            def component(row):
                return row[0]*x + row[1]*y + row[2]*z + row[3]
            a, b, d = projections[i]
            dist = component(d)
            fx, fy, cx, cy = np.float32(c.intr)
            u = (component(a) * fx / dist + cx).reshape(-1, block.shape[-1])
            v = (component(b) * fy / dist + cy).reshape(u.shape)
            def lookup(array, interpolation, default):
                h, w = array.shape
                return cv2.remap(array, u*w - .5, v*h - .5, interpolation,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=default).reshape(block.shape)
            h, w = distances[i].shape
            sdf = lookup(distances[i], cv2.INTER_LINEAR, -w) * dist / (fx*w)
            if i in corrected:
                np.minimum(hard, sdf, out=hard)
            if not c.aligned:
                sdf *= .55
            for level in nearest:
                higher = np.maximum(sdf, level)
                np.minimum(sdf, level, out=level)
                sdf = higher
            if i not in carving:
                continue
            depth = lookup(carving[i], cv2.INTER_NEAREST, 0)
            delta = dist - depth
            # A depth sample only describes the first visible surface on its ray.
            near = (depth > 0) & (delta > -.07) & (delta < .035)
            total += np.clip(delta, -.022, .022) * near
            weight += near
            free += (depth > 0) & (delta <= -.018)
        hull = np.maximum(nearest, -.03).mean(axis=0)
        section = slice(start, start + len(block))
        measured[section], votes[section], outside[section] = total, weight, free
        if plane is not None:
            a, b, height = plane
            hull = np.minimum(hull, z - a*x - b*y - height)
        block[:] = np.minimum(hull, hard)
    # Smooth the numerator and weights separately so missing depth does not
    # pull the surface towards zero or produce isolated spikes at support edges.
    measured = ndimage.gaussian_filter(measured, 1.25)
    votes = ndimage.gaussian_filter(votes, 1.25)
    outside = ndimage.gaussian_filter(outside, 1.25)
    stereo = measured / np.maximum(votes, .1)
    blend = np.clip((votes - .55) / 2.0, 0, .96)
    field = np.minimum(field, stereo * blend + (1 - blend) * np.minimum(.016, field))
    limit = 1.5 if orbit is not None else 2.8
    field = np.minimum(field, np.clip((limit - outside) * .008, -.012, .016))
    if orbit is not None and plane is None:
        roof = orbit_ceiling(cameras, depths, lo, resolution, shape)
        if roof is not None:
            # Blend the cap into the hull rather than leaving a sharp ridge.
            top = np.maximum(0., 1. - np.abs(field-(roof-z))/.045)
            np.minimum(field, roof-z, out=field)
            field -= .01125*top**2
        # An unseen underside otherwise extends to the intersection of
        # oblique rays. Keep the broad footprint and all supported depths.
        area = np.count_nonzero(field > 0, axis=(0, 1))
        supported = np.count_nonzero((votes > 1.5) & (abs(stereo) < .006), axis=(0, 1))
        observed = np.flatnonzero(supported > .01 * area.max())
        if len(observed) and area.max():
            base = min(np.argmax(area >= .8*area.max()), observed[0]-2)
            if base > 0:
                np.minimum(field, (np.arange(shape[2])-base-.5)/resolution, out=field)
                if report is not None:
                    report["estimatedBase"] = True
    progress(97, "Yüzey üçgenleri hazırlanıyor")
    field = ndimage.gaussian_filter(np.clip(field, -.014, .014), 1.12)
    inside = ndimage.binary_fill_holes(field > 0)
    labels, count = ndimage.label(inside)
    if not count:
        raise ValueError("Ortak bir yüzey bulunamadı. Yanlış algılanan sınırları düzelt.")
    keep = np.bincount(labels.ravel())[1:].argmax() + 1
    field[(labels != keep) & (field > 0)] = -.005
    field[(labels == keep) & (field <= 0)] = .005
    if (labels == keep).sum() < resolution**3 * .002:
        raise ValueError("Eşleşen yüzey çok küçük. Yeni açılar ekle.")
    surface = np.pad(field, 1, constant_values=-.015)
    vertices, faces, normals, _ = marching_cubes(surface, level=0., allow_degenerate=False)
    progress(98, "Yüzey gürültüsü azaltılıyor ve ince ayrıntılar doğrulanıyor")
    vertices, quality = refine_surface((vertices - 1) / resolution + lo, faces, normals, cameras, depths, photos, cancel, gray_frames)
    if plane is not None:
        normal = np.array([-plane[0], -plane[1], 1.])
        rot, _ = Rotation.align_vectors([[0., 0., 1.]], [normal])
        vertices = rot.apply(vertices)
        for c in cameras:
            c.rot = c.rot @ rot.as_matrix().T
    poses = {f"cam_{c.number}": np.r_[c.intr, c.rot.ravel(), c.t]
             for c in cameras if c.number in depths}
    poses.update({f"z_{i}": depth for i, depth in depths.items()})
    return vertices, faces, sample_counts, quality, poses
