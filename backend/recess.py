"""Fit a pair of coaxial circular edges in perspective. No category prior."""
import cv2
import numpy as np
from scipy.optimize import least_squares


def edge(image, circle, sign):
    x, y, r = circle
    theta = np.arange(360) * np.pi / 180
    dirs = np.column_stack([np.cos(theta), np.sin(theta)])
    radii = np.arange(round(.87*r), round(1.13*r), .5)
    xy = np.float32([x, y] + radii[None, :, None] * dirs[:, None, :])
    gray = cv2.remap(image, xy, None, cv2.INTER_LINEAR).astype(float)
    gradient = sign * np.gradient(cv2.GaussianBlur(gray, (13, 1), 3), axis=1)
    idx = gradient.argmax(axis=1)
    points = xy[np.arange(len(idx)), idx]
    points = points[gradient.max(1) > .35]
    for _ in range(4):
        if len(points) < 225:
            return None
        (x, y), (w, h), angle = cv2.fitEllipse(points)
        if w < .76*h or abs(h/2-r) > .14*r:
            return None
        a = np.deg2rad(angle)
        local = (points-[x, y]) @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        points = points[abs(np.linalg.norm(local/[w/2, h/2], axis=1)-1) < .065]
    return points if len(points) >= 225 else None


def fit(opening, floor, center, focal):
    # Fix rim distance to 1. Intersect both sets of rays with parallel planes
    # and fit the shared axis, two radii and separation in camera coordinates.
    rays = [np.c_[(pts-center)/focal, np.ones(len(pts))] for pts in (opening, floor)]

    def residual(v):
        cx, cy, nx, ny, depth, r1, r2 = v
        n = np.array([nx, ny, 1.])
        n /= np.linalg.norm(n)
        top = np.array([cx, cy, 1.])
        errors = []
        for ray, origin, radius in zip(rays, (top, top+depth*n), (r1, r2)):
            xyz = ray * ((origin@n) / (ray@n))[:, None]
            errors.append((np.linalg.norm(xyz-origin, axis=1)-radius)*focal/origin[2])
        return np.concatenate(errors)

    start = (opening.mean(0)-center)/focal
    radius = np.ptp(opening, axis=0).mean()/(2*focal)
    axis = (floor.mean(0)-opening.mean(0))/(2*radius*focal)
    result = least_squares(residual, [*start, *axis, radius, radius, radius],
                           loss='soft_l1', f_scale=1.5, max_nfev=70)
    depth, rim, base = result.x[4:]
    if (not result.success or rim <= 0 or not .1 < depth/rim < 5 or
            not .22 < base/rim < 1.1 or np.percentile(abs(result.fun), 90) > .025*rim*focal):
        return None
    return np.array([depth/(2*rim), base/rim, rim*focal])


def measure(image, approx_center, diameter):
    # Use the actual frame center for the optical axis, not a cropped image center.
    h, w = image.shape
    if diameter < 120:
        return None
    blur = cv2.GaussianBlur(image, (7, 7), 1.7)
    edges = []
    for lo, hi, sign in ((.40, .56, 1), (.17, .38, -1)):
        rings = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, 1.2, .07*diameter,
                                  param1=15, param2=38, minRadius=int(lo*diameter),
                                  maxRadius=int(hi*diameter))
        if rings is None:
            return None
        ring = next((c for c in rings[0] if np.linalg.norm(c[:2]-approx_center) < .20*diameter), None)
        if ring is None:
            return None
        points = edge(image, ring, sign)
        if points is None:
            return None
        edges.append(points)
    # Without measurable parallax a printed ring cannot establish depth.
    if np.linalg.norm(edges[0].mean(0)-edges[1].mean(0)) < .04*diameter:
        return None
    fits = [fit(*edges, np.array([w/2, h/2]), f*max(w, h)) for f in (.70, .85, 1.)]
    if any(v is None for v in fits):
        return None
    ratios = np.array(fits)
    if np.ptp(ratios[:, 0]) > .20:
        return None
    depth, bottom, radius = ratios[1]
    fraction = 2*radius/diameter
    # On light backgrounds the segmentation may end at the inner lip.
    # Only expand it if a separate outer edge recurs around the aperture.
    if .99 <= fraction < 1.12:
        center = cv2.fitEllipse(edges[0])[0]
        theta = np.arange(360)*np.pi/180
        directions = np.column_stack([np.cos(theta), np.sin(theta)])
        radii = np.arange(radius*.93, radius*1.23)
        xy = np.float32(center + directions[:, None, :]*radii[None, :, None])
        pixels = cv2.remap(image, xy, None, cv2.INTER_LINEAR).astype(float)
        gradient = np.gradient(cv2.GaussianBlur(pixels, (9, 1), 1.2), axis=1)
        candidates = radii[gradient.argmin(1)]
        valid = (gradient.min(1) < -1.5) & (candidates > 1.02*radius) & (candidates < 1.17*radius)
        if valid.sum() < 120 or np.ptp(np.percentile(candidates[valid], [25, 75])) > .06*radius:
            return None
        fraction = radius/np.median(candidates[valid])
    if not .68 < fraction < .99:
        return None
    return dict(depth=float(depth*fraction), rim=float(fraction/2),
                floor=float(bottom*fraction/2), spread=float(np.ptp(ratios[:, 0])*fraction))


def detect(files, ends, views):
    if not files:
        return None
    for i in ends:
        img = cv2.imread(str(files[i-1]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        scale = 960 / max(img.shape)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        mask = np.zeros_like(img)
        poly = np.int32(np.asarray(views[i]['outline']) * img.shape[::-1])
        cv2.fillPoly(mask, [poly], 255)
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        _, radius, _, center = cv2.minMaxLoc(distance)
        value = measure(img, np.array(center), 2*radius)
        if value:
            return dict(value, view=i)
    return None
