"""The marker sheet must give exact cameras, scale and table height."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import fusion
import mat
import photogrammetry as pg

PIXELS = 6
SHEET = np.full((297 * PIXELS, 210 * PIXELS, 3), 235, np.uint8)
for _number, _corners in mat.LAYOUT.items():
    _x, _y = round((_corners[0][0] + 105) * PIXELS), round((148.5 - _corners[0][1]) * PIXELS)
    _n = round(mat.SIZE * PIXELS)
    SHEET[_y:_y + _n, _x:_x + _n] = cv2.cvtColor(
        cv2.aruco.generateImageMarker(mat.DICTIONARY, _number, _n), cv2.COLOR_GRAY2BGR)


def shoot(azimuth, elevation, size=(960, 1280), focal=1040., move=0.):
    """Photo of a dark 60 x 100 x 40 mm box on the sheet, with its true camera and outline."""
    a, e = np.radians([azimuth, elevation])
    aim = np.array([0, 0, 20.])
    eye = aim + 330 * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    forward = (aim - eye) / 330
    right = np.cross(forward, [0, 0, 1.])
    right /= np.linalg.norm(right)
    rot = np.stack([right, np.cross(forward, right), forward])
    t = -rot @ eye
    k = np.array([[focal, 0, size[0] / 2], [0, focal, size[1] / 2], [0, 0, 1]])
    plane = k @ np.c_[rot[:, 0], rot[:, 1], t] @ np.array(
        [[1 / PIXELS, 0, -105], [0, -1 / PIXELS, 148.5], [0, 0, 1]])
    image = cv2.warpPerspective(SHEET, plane, size, flags=cv2.INTER_AREA, borderValue=(120, 140, 150))
    box = np.array([[x + move, y, z] for x in (-30, 30) for y in (-50, 50) for z in (0, 40)], float) @ rot.T + t
    outline = cv2.convexHull(np.float32(box[:, :2] / box[:, 2:] * focal + np.array(size) / 2))[:, 0]
    cv2.fillConvexPoly(image, np.int32(outline.round()), (38, 38, 38), cv2.LINE_AA)
    return image, rot, t, (outline / size).tolist()


class MarkerSheet(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def scan(self, moves=None):
        files, views, truth = [], [], {}
        for i in range(8):
            image, rot, t, outline = shoot(i * 45 + 5, 30 + 25 * (i % 2), move=moves[i] if moves else 0)
            path = self.folder / f"{i + 1:04d}.png"
            cv2.imwrite(str(path), image)
            files.append(path)
            truth[i + 1] = rot, t
            views.append(dict(number=i + 1, state="ok", outline=outline, marks=len(mat.detect(image)[0])))
        return files, views, truth

    def test_cameras_match_the_real_ones(self):
        files, views, truth = self.scan()
        poses = mat.solve(files, views)
        self.assertEqual(len(poses), 8)
        for number, (k, rot, t, *_rest) in poses.items():
            real, offset = truth[number]
            self.assertLess(np.linalg.norm(rot.T @ t - real.T @ offset), 1.)  # millimetres
            self.assertAlmostEqual(k[1] * 1280, 1040, delta=6)
        self.assertTrue(mat.consistent(poses, views))
        model = mat.write_model(self.folder / "mat", poses, {v["number"]: f.name for f, v in zip(files, views)})
        for number, (_, rot, t) in pg.read_poses(model).items():
            np.testing.assert_allclose(rot, poses[number][1], atol=1e-6)
            np.testing.assert_allclose(t, poses[number][2], atol=1e-6)

    def test_moved_subject_is_noticed(self):
        files, views, _ = self.scan([0, 0, 0, 0, 55, 55, 55, 55])
        self.assertFalse(mat.consistent(mat.solve(files, views), views))

    def test_table_height_and_scale_return_after_normalizing(self):
        files, views, truth = self.scan()
        cams = [fusion.Camera(i, np.array([1.08, .81, .5, .5]), rot.copy(), t.copy()) for i, (rot, t) in truth.items()]
        sheet = {c.number: (c, c.rot.copy(), c.t.copy()) for c in cams}
        corners = np.array([[x, y, z] for x in (-30, 30) for y in (-50, 50) for z in (0, 40)], float)
        origin, axes = np.array([12., -7., 21.]), Rotation.from_euler("xyz", [20, 40, 60], degrees=True).as_matrix()
        for c in cams:
            c.change_frame(origin, axes, 100.)
        points, base, scale = fusion.table_frame(cams, sheet, (corners - origin) @ axes / 100)
        self.assertAlmostEqual(scale, 100, places=4)
        np.testing.assert_allclose(np.ptp(points, 0) * scale, [60, 100, 40], atol=1e-3)
        self.assertAlmostEqual(points[:, 2].min(), base, places=5)

    def test_marker_paint_leaves_the_subject_alone(self):
        image, _, _, outline = shoot(20, 40)
        clean = mat.without_markers(image)
        inside = np.zeros(image.shape[:2], np.uint8)
        cv2.fillConvexPoly(inside, np.int32(np.array(outline) * [960, 1280]), 1)
        inside = cv2.erode(inside, np.ones((9, 9), np.uint8)) > 0
        self.assertLess(np.mean(np.any(clean != image, axis=2)[inside]), .03)
        self.assertEqual(len(mat.detect(clean)[0]), 0)
        plain = np.full((400, 600, 3), 200, np.uint8)
        self.assertIs(mat.without_markers(plain), plain)

    def test_sheet_pdf(self):
        self.assertTrue(mat.sheet_pdf().startswith(b"%PDF"))
        self.assertLess(max(np.abs(c[:, :2]).max(0)[0] for c in mat.LAYOUT.values()), 100)

    def test_repeated_groups_are_dropped(self):
        poses = lambda *numbers: ("folder", dict.fromkeys(numbers))
        kept = pg.useful([poses(1, 2, 3, 4), poses(2, 3, 4), poses(4, 5, 6)])
        self.assertEqual([list(p) for _, p in kept], [[1, 2, 3, 4], [4, 5, 6]])

    def test_unseen_side_is_reported(self):
        corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
        faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                          [2, 3, 7], [2, 7, 6], [1, 5, 7], [1, 7, 3], [0, 2, 6], [0, 6, 4]])
        above = [fusion.Camera(i, np.ones(4), np.eye(3), -np.array([x, y, 4.]))
                 for i, (x, y) in enumerate(((5, .5), (-5, .5), (.5, 5), (.5, -5)))]
        self.assertAlmostEqual(fusion.unseen_area(corners, faces, above), 100 / 6, delta=.1)
        self.assertEqual(fusion.unseen_area(corners, faces, above, base=0.), 0)


if __name__ == "__main__":
    unittest.main()
