import unittest
from unittest.mock import patch

import cv2
import numpy as np

if __package__:
    from . import objects
else:
    import objects


class SegmentationTests(unittest.TestCase):
    def test_preview_does_not_run_large_network(self):
        image = np.full((320, 240, 3), 240, np.uint8)
        cv2.circle(image, (120, 160), 65, (44, 44, 44), -1)
        with patch.object(objects.segmenter, 'probability') as infer:
            objects.analyze(image, detailed=False)
            infer.assert_not_called()

    def test_uncertain_and_empty_masks(self):
        for p in [None, np.full((100, 100), .5), np.ones((100, 100)), np.full((100, 100), np.nan)]:
            self.assertIsNone(objects._foreground(p, (100, 100)))

    def test_contact_shadow_and_light_label(self):
        image = np.full((320, 320, 3), 223, np.uint8)
        cv2.rectangle(image, (85, 195), (235, 226), (167, 167, 167), -1)
        cv2.rectangle(image, (75, 100), (245, 210), (31, 31, 31), -1)
        cv2.rectangle(image, (105, 146), (195, 181), (242, 242, 242), -1)
        p = np.zeros((320, 320), np.float32)
        p[100:211, 75:246] = 1
        p[195:227, 85:236] = 1
        with patch.object(objects.segmenter, 'probability', return_value=p):
            result = objects.analyze(image)
        self.assertEqual(result['segmenter'], 'birefnet')
        self.assertFalse(result.get('holes'))
        bottom = max(y for x, y in result['outline'])
        self.assertAlmostEqual(bottom*320, 210, delta=3)
