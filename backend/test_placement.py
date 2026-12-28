"""Camera placement must prefer few correct photos over many doubtful ones."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import fusion
import photogrammetry as pg


class PlacementTests(unittest.TestCase):
    def test_strict_groups_need_enough_photos(self):
        poses = lambda *numbers: (None, dict.fromkeys(numbers))
        self.assertFalse(pg.reliable([], 10))
        self.assertFalse(pg.reliable([poses(1, 2, 3)], 4))
        self.assertFalse(pg.reliable([poses(*range(8))], 28))
        self.assertTrue(pg.reliable([poses(*range(8)), poses(*range(7, 15))], 28))

    def test_wrongly_turned_photo_is_found(self):
        corners = np.array([[x, y, z] for x in (-.2, .2) for y in (-.5, .5) for z in (-.1, .1)])
        intr = np.array([1., 1., .5, .5])
        cams, loops = [], {}
        for i, angle in enumerate(np.arange(0, 360, 36)):
            rot = Rotation.from_euler("zx", [angle, 20], degrees=True).as_matrix().T
            cams.append(fusion.Camera(i, intr, rot, np.array([0., 0., 2.])))
            loops[i] = cams[-1].project(corners)
        self.assertEqual(fusion.misplaced(cams, corners, loops), [])
        cams[4].rot = Rotation.from_euler("z", 90, degrees=True).as_matrix() @ cams[4].rot
        self.assertEqual([c.number for c in fusion.misplaced(cams, corners, loops)], [4])

    def test_group_joins_through_a_shared_photo(self):
        intr = np.array([1., 1., .5, .5])
        true = [fusion.Camera(i, intr, Rotation.from_euler("zx", [40 * i, 20], degrees=True).as_matrix(),
                              np.array([0., .1 * i, 2.]), np.full((30, 30), 2. + i)) for i in range(4)]
        # The second group has its own origin, orientation and scale.
        axes, origin, scale = Rotation.from_euler("xyz", [30, 50, 70], degrees=True).as_matrix(), np.array([.3, -.2, .5]), 2.5
        other = []
        for c in true[1:]:
            moved = fusion.Camera(c.number, intr, c.rot.copy(), c.t.copy(), c.depth.copy())
            moved.change_frame(origin, axes, scale)
            other.append(moved)
        joined = fusion.join_group(other, true[:2])
        self.assertEqual([c.number for c in joined], [2, 3])
        for c in joined:
            np.testing.assert_allclose(c.rot, true[c.number].rot, atol=1e-9)
            np.testing.assert_allclose(c.t, true[c.number].t, atol=1e-9)
            np.testing.assert_allclose(c.depth, true[c.number].depth)
        self.assertEqual(fusion.join_group(other[1:], true[:2]), [])


if __name__ == "__main__":
    unittest.main()
