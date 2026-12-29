"""Local plane sweep for missing samples, using independent calibrated views."""
import cv2
import numpy as np


def recover(base, normal, cams, depths, images, offsets, weights, cancel, spacing=.005, measured=None):
    if len(cams) < 3:
        return
    # World-space tangent patches make foreshortened views comparable.
    axis = np.eye(3)[np.abs(normal).argmin(1)]
    u = np.cross(normal, axis)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-8)
    v = np.cross(normal, u)
    grid = np.mgrid[-2:3, -2:3].reshape(2, -1) * spacing
    steps = np.arange(-7, 8, dtype=np.float32) * .003
    photos = [cv2.GaussianBlur(images[c.number], (3, 3), .75) for c in cams]
    batch = min(1600, max(1, 48000 // len(cams)))
    for start in range(0, len(base), batch):
        if cancel.is_set():
            raise InterruptedError
        ids = np.arange(start, min(start+batch, len(base)))
        known = measured if measured is not None else weights
        ids = ids[(known[:, ids] > 0).sum(0) < 5]
        if not len(ids):
            continue
        shape = (len(cams), len(ids), len(steps))
        patches = np.zeros((*shape, grid.shape[1]), np.float32)
        angle = np.zeros(shape[:2], np.float32)
        for j, c in enumerate(cams):
            center = base[ids] @ c.rot.T + c.t
            cosine = -(normal[ids] @ c.rot.T * center).sum(1)/np.linalg.norm(center, axis=1)
            k = np.flatnonzero((cosine > .43) & (center[:, 2] > .1))
            if not len(k):
                continue
            img = photos[j]
            h, w = img.shape
            uv = c.project(base[ids[k]])
            depth = depths[c.number]
            x, y = np.int32(uv * depth.shape[::-1]).T
            z = depth[y.clip(0, depth.shape[0]-1), x.clip(0, depth.shape[1]-1)]
            keep = ((uv > .025) & (uv < .975)).all(1) & ((z == 0) | (abs(z-center[k, 2]) < .04))
            k = k[keep]
            if not len(k):
                continue
            idx = ids[k]
            # Project local 3D offsets with the camera Jacobian, in pixels.
            xyz = center[k]
            def project(direction):
                d = direction[idx] @ c.rot.T
                return (d[:, :2] - xyz[:, :2]/xyz[:, 2:] * d[:, 2:]) * (c.intr[:2]*[w, h])/xyz[:, 2:]
            origin = uv[keep]*[w, h]-.5
            pixels = (origin[:, None, :] + grid[0, :, None]*project(u)[:, None, :]
                      + grid[1, :, None]*project(v)[:, None, :])
            loc = np.float32(pixels[:, None] + steps[:, None, None]*project(normal)[:, None, None])
            values = cv2.remap(img, loc.reshape(len(k), -1, 2), None, cv2.INTER_LINEAR)
            values = np.float32(values.reshape(len(k), len(steps), -1))
            values -= values.mean(2, keepdims=True)
            norm = np.linalg.norm(values, axis=2, keepdims=True)
            patches[j, k] = values / np.maximum(norm, 10.)
            angle[j, k] = cosine[k] * np.minimum(1., norm[:, len(steps)//2, 0]/15.)
        ref = angle.argmax(0)
        ref_patch = patches[ref, np.arange(len(ids))]
        corr = np.einsum('ijkl,jkl->ijk', patches, ref_patch)
        directions = np.array([c.rot[2] for c in cams])
        diverse = directions @ directions[ref].T < .985
        corr[~diverse] = -1
        peaks = corr.argmax(2)
        best = corr.max(2)
        far = np.abs(np.arange(len(steps))-peaks[:, :, None]) > 2
        margin = best - np.where(far, corr, -1).max(2)
        good = (best > .87) & (margin > .09) & (peaks > 0) & (peaks < len(steps)-1)
        # Two different baselines must agree with the reference. Never
        # duplicate a camera vote or overwrite an existing depth sample.
        agree = np.zeros_like(good)
        for j in np.flatnonzero(good.any(1)):
            near = np.abs(peaks-peaks[j]) <= 1
            separated = (directions @ directions[j] < .985)[:, None]
            agree[j] = good[j] & (near & separated & good).any(0)
        if not agree.any():
            continue
        mean = (agree * peaks).sum(0)/np.maximum(agree.sum(0), 1)
        agree &= np.abs(peaks-mean) <= .75
        ok = agree.sum(0) >= 2
        agree[:, ~ok] = False
        agree[ref[ok], np.flatnonzero(ok)] = True
        shifts = np.interp(mean, np.arange(len(steps)), steps)
        # A triangulated patch supersedes interpolation, never a direct depth.
        j, k = np.where(agree & (known[:, ids] == 0))
        offsets[j, ids[k]] = shifts[k]
        weights[j, ids[k]] = .75*angle[j, k]**2
        if measured is not None:
            measured[j, ids[k]] = True
