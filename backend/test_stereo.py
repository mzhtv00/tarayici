import tempfile
import unittest
from pathlib import Path

import numpy as np

import reconstruction as rc
import retake


class StereoTests(unittest.TestCase):
    def sample_center(self, depth):
        x = np.array([depth.shape[1] // 2])
        y = np.array([depth.shape[0] // 2])
        z, direct = rc.fusion.sample_depth(depth, x, y, np.array([True]))
        return z[0], direct[0]

    def test_plane_holes_and_direct_samples(self):
        y, x = np.mgrid[-15:16, -15:16]
        for slope in (0., .0002, -.0004):
            depth = (1 / (.5 + slope*x - .0001*y)).astype(np.float32)
            self.assertEqual(self.sample_center(depth), (2., True))
            depth[14:17, 14:17] = 0
            value, measured = self.sample_center(depth)
            self.assertAlmostEqual(value, 2., places=5)
            self.assertFalse(measured)
            # Remove radial samples to force a scattered plane fit.
            depth[(x == 0) | (y == 0) | (abs(x) == abs(y))] = 0
            self.assertAlmostEqual(self.sample_center(depth)[0], 2., places=5)

    def test_missing_support_and_steps_stay_empty(self):
        depth = np.zeros((31, 31), np.float32)
        for z in (0., 2.):
            depth[:, :15] = z
            self.assertEqual(self.sample_center(depth), (0., False))
        depth[:, 16:] = 3.
        self.assertEqual(self.sample_center(depth), (0., False))
        depth[15, 15] = 1.7
        self.assertEqual(self.sample_center(depth), (np.float32(1.7), True))

    def test_suggest_only_weak_faces_by_area(self):
        v = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                      [2.,0.,0.],[2.1,0.,0.],[2.,.1,0.]])
        f = np.arange(6).reshape(2, 3)
        q = np.zeros(6)
        self.assertEqual(retake.suggest_face(v, f, q), 0)
        q[:3] = 1.
        self.assertEqual(retake.suggest_face(v, f, q), 1)
        with self.assertRaises(ValueError):
            retake.suggest_face(v, f, np.ones(6))

    def test_primary_wins_and_discontinuities_are_not_filled(self):
        coarse = np.full((9, 9), 2., np.float32)
        coarse[:, 5:] = 4
        coarse[2, 2] = 0
        fine = np.zeros((18, 18), np.float32)
        fine[6, 6] = 1.5
        z = rc.merge_depths(fine, coarse)
        self.assertEqual(z[6, 6], 1.5)
        self.assertEqual(z[4, 4], 0)
        self.assertEqual(z[8, 9], 0)
        self.assertEqual(z[12, 12], 4)
        self.assertEqual(z[12, 4], 2)

    def test_isolated_samples_are_rejected(self):
        coarse = np.zeros((9, 9), np.float32)
        coarse[4, 4] = 1.
        coarse[2, 3] = np.nan
        self.assertFalse(rc.merge_depths(np.zeros((18, 18), np.float32), coarse).any())

    def test_wide_only_map_keeps_one_camera_and_its_native_grid(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            grid = np.full((5, 7), 2., dtype="<f4")
            (root / "0001.jpg.geometric.bin").write_bytes(b"7&5&1&" + grid.tobytes())
            poses = {1: (np.ones(4), np.eye(3), np.zeros(3))}
            rc.save_measurements(root / "cache.npz", [(poses, root / "missing", root)])
            group, = rc.load_measurements(root / "cache.npz")
            self.assertEqual(len(group), 1)
            self.assertEqual(group[0].depth.shape, grid.shape)
            self.assertEqual(group[0].depth[2, 3], 2.)

            self.assertFalse(group[0].primary.any())
            fine = root / "fine"
            fine.mkdir()
            grid[:] = 0
            grid[2, 3] = 1.5
            (fine / "0001.jpg.geometric.bin").write_bytes(b"7&5&1&" + grid.tobytes())
            rc.save_measurements(root / "cache.npz", [(poses, fine, root)])
            camera, = rc.load_measurements(root / "cache.npz")[0]
            self.assertEqual(camera.depth[2, 3], 1.5)
            self.assertEqual(camera.depth[2, 2], 2.)
            np.testing.assert_array_equal(camera.primary, grid > 0)

    def test_area_is_not_face_count(self):
        vertices = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[2.,0.,0.],[5.,0.,0.],[2.,1.,0.]])
        faces = np.array([[0,1,2],[3,4,5]])
        with tempfile.TemporaryDirectory() as folder:
            report = rc.publish_surface(Path(folder), {"key":"x", "generation":0},
                                        vertices, faces, np.array([89.]*3 + [90.]*3)/255)
            self.assertEqual(report["weak"], 1)
            self.assertAlmostEqual(report["weakAreaPercent"], 25.)
