"""Exterior silhouette reconstruction. Only image masks enter the geometry solver."""
import cv2
import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes

if __package__:
    from . import recess
    from .mesh import binary_stl, _silhouette, _field
else:
    import recess
    from mesh import binary_stl, _silhouette, _field


def smooth_distance(mask, sigma):
    """Suppress short contour ripples without rounding away narrow openings."""
    inside = ndimage.distance_transform_edt(mask)
    outside = ndimage.distance_transform_edt(~mask)
    distance = inside - outside
    # Reduce the filter radius for narrow parts, using the nearest local width.
    local = ndimage.maximum_filter(inside, 2 * round(sigma) + 1)
    weight = np.clip(local / (2 * sigma), 0, 1)
    return (weight * ndimage.gaussian_filter(distance, sigma)
            + (1 - weight) * ndimage.gaussian_filter(distance, sigma * .45))


def smooth_outline(mask, scale):
    # Smooth closed contours in arc length, avoiding erosion at narrow bends.
    loops, _ = cv2.findContours(np.uint8(mask), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    polygons = []
    for loop in loops:
        if len(loop) < 4:
            continue
        points = loop[:, 0].astype(float)
        lengths = np.linalg.norm(np.diff(points, axis=0, append=points[:1]), axis=1)
        steps = np.r_[0., lengths.cumsum()]
        samples = np.arange(0, steps[-1], .5)
        path = np.column_stack([np.interp(samples, steps, np.r_[axis, axis[0]]) for axis in points.T])
        path = ndimage.gaussian_filter1d(path, min(.11*scale, len(path)/22), axis=0, mode='wrap')
        polygons.append(np.rint(path*4).astype(np.int32))
    out = np.zeros(tuple(4*n for n in mask.shape), np.uint8)
    cv2.fillPoly(out, polygons, 1)
    return out[::4, ::4].astype(bool)


def dimensions(mask):
    distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(distance.argmax(), distance.shape)
    return x, y, 2 * float(distance[y, x])


def profile(mask):
    h, w = mask.shape
    center, _, _ = dimensions(mask)
    rows = np.arange(h)
    left = np.argmax(mask, axis=1)
    right = w - 1 - np.argmax(mask[:, ::-1], axis=1)
    radii = np.minimum(center-left, right-center)
    good = (radii > 1) & (mask[:, center] > 0)
    if good.sum() < h * .45:
        raise ValueError("Yan görünüşte gövde eksik. Sınırı kontrol et.")
    radius = np.interp(rows, rows[good], radii[good])
    diameter = 2 * np.percentile(radius, 90)
    # Exclude foreshortened end caps up to the first full-width rows.
    cap = min(int(.16*h), int(.16*diameter))
    radius = radius[cap:h-cap]
    shape = np.interp(np.linspace(0, len(radius)-1, 160), np.arange(len(radius)), radius)
    return center, diameter, (h-2*cap)/diameter, shape[::-1] / diameter, cap


def radial_hull(side, others, above, cavity=None):
    center, diameter, ratio, base, cap = profile(side)
    profiles, ratios = [base], [ratio]
    for mask in others:
        try:
            _, _, aspect, radii, _ = profile(mask)
        except ValueError:
            continue
        if .7*ratio < aspect < 1.3*ratio:
            profiles.append(radii)
            ratios.append(aspect)
    height = np.clip(np.median(ratios), .1, 6.)
    radius = ndimage.gaussian_filter1d(np.median(profiles, axis=0), 6)
    h, w = side.shape
    scale = min(148, 230 / max(height, w/diameter))
    x = np.arange(-max(center/diameter, .55)*scale, max((w-center)/diameter, .55)*scale+1)/scale
    y = np.arange(-.55*scale, .55*scale+1)/scale
    z = np.linspace(0, height, max(20, round(height*scale)))
    r = np.interp(z, np.linspace(0, height, len(radius)), radius)
    radial = np.hypot(x[:, None, None], y[None, :, None])
    field = (r - radial) * scale
    ix = np.rint(center + x*diameter).astype(int)
    iz = np.rint(h-1-cap - z/height*(h-1-2*cap)).astype(int)
    extra = side[iz[None, :], ix.clip(0, w-1)[:, None]].astype(bool)
    extra &= ((ix >= 0) & (ix < w))[:, None] & (abs(x[:, None]) > r-.045)
    reaches = extra & (abs(x[:, None]) > r+.075)
    extra &= ndimage.maximum_filter1d(reaches, int(.32*scale)+1, axis=0)
    if extra.any():
        # Measure projection thickness from the transverse silhouette.
        cx, _, span = dimensions(above)
        outer = abs(np.arange(above.shape[1])-cx) > .53*span
        widths = above[:, outer].sum(axis=0)
        widths = widths[widths > 0]
        if not widths.size:
            # If the transverse outline missed this extension, use its observed
            # in-plane thickness as an approximation, never a fixed dimension.
            inner = ndimage.distance_transform_edt(extra)
            peaks = (inner == ndimage.maximum_filter(inner, 5)) & extra
            widths = 2 * inner[peaks]
            span = scale
        if widths.size:
            half = .5 * np.median(widths) / span
            dist = smooth_distance(smooth_outline(extra, scale), max(1., .016*scale))
            cross = (half - abs(y)) * scale
            extension = -np.logaddexp(-dist[:, None, :]/2, -cross[None, :, None]/2) * 2
            extension = ndimage.gaussian_filter(np.clip(extension, -9, 9), 2.)
            np.maximum(field, extension, out=field)
    if cavity:
        floor_z = height - cavity['depth']
        lip = r[-1] - cavity['rim']
        if floor_z > 2/scale and lip > 1.5/scale:
            # Preserve the measured lip. Constrain the inner profile by the
            # exterior at every height so pose errors cannot puncture a wall.
            inner = np.interp(z, [floor_z, height], [cavity['floor'], cavity['rim']])
            inner = np.minimum(inner, r-lip)
            field = np.minimum(field, np.maximum(radial-inner, floor_z-z)*scale)
            cavity['heightFraction'] = float(cavity['depth']/height)
    return np.rot90(field, 1, (0, 1)), len(profiles)


def hull(above, lateral):
    # Apply the same contour filter conservatively to asymmetric silhouettes.
    above = smooth_outline(above, .25 * min(above.shape)).astype(np.uint8)
    lateral = smooth_outline(lateral, .25 * min(lateral.shape)).astype(np.uint8)
    if above.shape[0] > above.shape[1] and lateral.shape[1] > lateral.shape[0]:
        above = np.rot90(above)
    sizes = np.array([1., above.shape[0]/above.shape[1], lateral.shape[0]/lateral.shape[1]])
    w, d, h = np.maximum(8, np.rint(180*sizes/sizes.max()).astype(int))
    xy = _field(above, w, d)[::-1, :].T
    xz = _field(lateral, w, h)[::-1, :].T
    return np.rot90(np.minimum(xy[:, :, None], xz[:, None, :]), 1, (0, 1))


def build(views, files=None):
    cavity = None
    masks = {v['number']: _silhouette(v, 0) for v in views if v.get('outline') and v['state'] == 'ok'}
    if len(masks) < 2:
        raise ValueError("En az iki net görünüş gerekli. Obje sınırlarını düzelt.")
    # A circular end projection needs both a nearly inscribed disk and
    # a cluster of mutually consistent, longer side profiles.
    spans = {i: dimensions(m)[2] / m.shape[0] for i, m in masks.items()}
    ends = [i for i, span in spans.items() if span > .90 and masks[i].shape[1] >= masks[i].shape[0] * .93
            and masks[i].mean() < .86]
    sides = [i for i in masks if i not in ends]
    def hole_area(i):
        mask = masks[i]
        return (ndimage.binary_fill_holes(mask).sum() - float(mask.sum())) / mask.size

    if sides:
        median = np.median([spans[i] for i in sides])
        sides = [i for i in sides if abs(spans[i]-median) < .115]
    if ends and len(sides) >= max(3, len(masks)*.5):
        top = max(ends, key=lambda i: masks[i].shape[1]/masks[i].shape[0] + spans[i])
        side = max(sides, key=lambda i: min(hole_area(i), .05) + .1*masks[i].shape[1]/masks[i].shape[0])
        cavity = recess.detect(files, ends, {v['number']: v for v in views})
        volume, used = radial_hull(masks[side], [masks[i] for i in sides if i != side], masks[top], cavity)
        used += 1
        if cavity and 'heightFraction' in cavity and cavity['view'] != top:
            used += 1
    else:
        side = max(masks, key=lambda i: masks[i].shape[1]/masks[i].shape[0] * masks[i].mean())
        top = max((i for i in masks if i != side), key=lambda i: masks[i].mean() * min(1, masks[i].shape[0]/masks[i].shape[1]))
        volume, used = hull(masks[top], masks[side]), 2
    # Avoid blurring across both sides of a thin wall.
    sigma = .48 if cavity and 'heightFraction' in cavity else 1.
    field = ndimage.gaussian_filter(np.pad(np.clip(volume, -4, 4).astype('f'), 3, constant_values=-4), sigma)
    labels, count = ndimage.label(field > 0)
    if not count:
        raise ValueError("Görünüşler örtüşmedi. Sınırları kontrol et.")
    largest = np.bincount(labels.ravel())[1:].argmax()+1
    field[(labels != 0) & (labels != largest)] = -1.
    # Keep opposite crossings distinct after the STL's float32 conversion.
    # Near-zero field values otherwise collapse adjacent vertices on a grid point.
    tiny = np.abs(field) < .001
    field[tiny] = np.where(field[tiny] > 0, .001, -.001)
    vertices, faces, _, _ = marching_cubes(field, 0., allow_degenerate=False)
    if cavity and 'heightFraction' in cavity:
        extent = np.ptp(vertices, axis=0)
        cavity['widthFraction'] = float(cavity['heightFraction'] * extent[2]/extent[1])
    return binary_stl(vertices, faces, 100., b'Tarayici - external silhouettes, mm'), dict(
        kind='hull', side=side, top=top, inspected=len(masks), profiles=used,
        cavity=cavity if cavity and 'heightFraction' in cavity else None)
