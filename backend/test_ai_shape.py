import unittest
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

if __package__:
    from . import ai_shape, objects, reconstruction, recess
else:
    import ai_shape, objects, reconstruction, recess


class ShapeTests(unittest.TestCase):
    def test_concentric_print_has_no_parallax(self):
        frame = np.full((480, 480), 180, np.uint8)
        for radius in (80, 145):
            cv2.circle(frame, (240, 240), radius, 40, 6)
        self.assertIsNone(recess.measure(frame, np.array([240, 240]), 300))

    def test_projected_parallel_circles(self):
        # Test against a known geometry at two inclinations.
        for tilt in (.23, .36):
            origin = np.array([.04, -.03, 1.])
            n = np.array([0., np.sin(tilt), np.cos(tilt)])
            t = np.arange(360)*np.pi/180
            direction = np.column_stack([np.cos(t), np.sin(t)*n[2], -np.sin(t)*n[1]])
            center = np.array([360, 480])
            def project(distance, radius):
                xyz = origin + distance*n + radius*direction
                return center + 820*xyz[:, :2]/xyz[:, 2:]
            value = recess.fit(project(0, .2), project(.28, .14), center, 820)
            self.assertIsNotNone(value)
            self.assertAlmostEqual(value[0], .7, places=3)
            self.assertAlmostEqual(value[1], .7, places=3)

    def test_changed_mask_invalidates_measurements(self):
        folder = Path("session")
        self.assertNotEqual(reconstruction.depth_cache(folder, [1]),
                            reconstruction.depth_cache(folder, [1], [{"revision": 1}]))

    def test_requires_two_views(self):
        with self.assertRaises(ValueError):
            ai_shape.build([])

    def test_enclosed_cutout_excludes_edge_and_noise(self):
        scores = np.ones((100, 100), np.float32)
        scores[10:35, 35:50] = scores[42:60, 30:50] = scores[75:77, 75:77] = 0
        outline = np.int32([[10, 10], [90, 10], [90, 90], [10, 90]])
        holes = objects._cutouts(scores, outline)
        self.assertEqual(len(holes), 1)
        self.assertEqual(cv2.boundingRect(holes[0]), (30, 42, 20, 18))

    def test_noisy_loop_keeps_one_opening(self):
        y, x = np.indices((160, 160)) - 80
        r = np.hypot(x, y)
        ring = (r > 40) & (r < 55 + 3*np.sin(30*np.arctan2(y, x)))
        cleaned = ai_shape.smooth_outline(ring, 140)
        self.assertEqual(ndimage.label(cleaned)[1], 1)
        self.assertEqual(ndimage.label(~cleaned)[1], 2)
        self.assertLess(cv2.arcLength(max(cv2.findContours(np.uint8(cleaned), 0, 1)[0],
                                         key=cv2.contourArea), True), 390)

    def test_all_masks_inspected_without_language_model(self):
        views = [dict(number=n, state="ok", size=[140, 100],
                      outline=[[.25, .1], [.75, .1], [.7, .9], [.3, .9]]) for n in range(1, 29)]
        data, meta = ai_shape.build(views)
        self.assertEqual(meta['inspected'], 28)
        count = int.from_bytes(data[80:84], "little")
        self.assertEqual(len(data), 84 + 50 * count)
        vertices = np.ndarray((count, 3, 3), "<f4", data, 96, (50, 12, 4))
        self.assertTrue(np.isfinite(vertices).all())
        self.assertAlmostEqual(vertices[:, :, 1].max(), 100, places=4)
