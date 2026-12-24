"""Quick orthographic visual hull from aligned silhouettes."""
import struct

import cv2
import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes


def _silhouette(view: dict, rotation: int) -> np.ndarray:
    # Outlines are normalized to the full frame. Restore its aspect ratio first.
    polygon = np.asarray(view["outline"], dtype=float) * view["size"]
    origin = polygon.min(axis=0)
    polygon -= origin
    longest = polygon.max()
    if longest <= 0:
        raise ValueError("Nesne sınırları okunamadı.")
    points = np.int32(np.round(polygon * (255 / longest)))
    width, height = points.max(axis=0) + 1
    if min(width, height) < 8:
        raise ValueError("Nesne çok ince görünüyor. Farklı bir kare seç.")
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [points], 1)
    for hole in view.get("holes", []):
        local = np.asarray(hole) * view["size"] - origin
        cv2.fillPoly(mask, [np.int32(np.round(local * (255 / longest)))], 0)
    return np.rot90(mask, -rotation)


def _field(mask: np.ndarray, w: int, h: int) -> np.ndarray:
    # Preserve sub-voxel edges by sampling the signed distance at mask resolution.
    pixels = np.pad(mask.astype(bool), 1)
    field = ndimage.distance_transform_edt(pixels) - ndimage.distance_transform_edt(~pixels)
    scaled = cv2.resize(field[1:-1, 1:-1], (w, h), interpolation=cv2.INTER_AREA)
    return np.pad(scaled * (max(w, h) / 255), 3, constant_values=-1)


def build_stl(top: dict, side: dict, front: dict | None, rotations: list[int], length_mm: float) -> bytes:
    above = _silhouette(top, rotations[0])
    lateral = _silhouette(side, rotations[1])
    # Top points toward the bottom of the image. In the side view the front faces right.
    proportions = np.array([above.shape[1] / above.shape[0], 1., lateral.shape[0] / lateral.shape[1]])
    width, depth, height = np.maximum(5, np.rint(80 * proportions / proportions.max()).astype(int))
    xy = _field(above, width, depth)[::-1, :].T
    yz = _field(lateral, depth, height)[::-1, ::-1].T
    field = np.minimum(xy[:, :, None], yz[None, :, :])
    if front:
        xz = _field(_silhouette(front, rotations[2]), width, height)[::-1, :].T
        field = np.minimum(field, xz[:, None, :])
    field = ndimage.gaussian_filter(field, 1.3)
    labels, count = ndimage.label(field > 0)
    if not count:
        raise ValueError("Siluetler örtüşmedi. Görünüşleri ve yönlerini kontrol et.")
    if count > 1:
        largest = np.bincount(labels.ravel())[1:].argmax() + 1
        field[(labels != 0) & (labels != largest)] = -1
    vertices, faces, _, _ = marching_cubes(field, level=0., allow_degenerate=False)
    return binary_stl(vertices, faces, length_mm, b"Tarayici - silhouette estimate, mm")


def binary_stl(vertices, faces, length_mm, title=b"Tarayici - multi-view stereo, mm"):
    vertices = vertices - vertices.min(axis=0)
    vertices *= length_mm / vertices[:, 1].max()
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    if (normals * triangles[:, 0]).sum() < 0:
        triangles = triangles[:, ::-1]
        normals *= -1
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    records = np.zeros(len(faces), dtype=[("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
    records["normal"] = normals
    records["vertices"] = triangles
    return struct.pack("<80sI", title, len(faces)) + records.tobytes()


def rescale_stl(content: bytes, length_mm: float) -> bytes:
    if length_mm == 100:
        return content
    scaled = bytearray(content)
    vertices = np.ndarray(((len(scaled) - 84) // 50, 9), dtype="<f4", buffer=scaled,
                          offset=96, strides=(50, 4))
    vertices *= length_mm / 100
    return bytes(scaled)
