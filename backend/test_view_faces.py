import os
import threading
import unittest
from unittest.mock import patch

import numpy as np

import fusion
import view_faces


class FaceTests(unittest.TestCase):
    def setUp(self):
        self.photos = {n: np.zeros((30, 60, 3), np.uint8) for n in range(4)}
        self.masks = {n: np.ones((30, 60), np.uint8) for n in self.photos}

    def test_profile_consensus_respects_measured_poses(self):
        labels = {0: "top", 1: "side", 2: "side", 3: "side"}
        self.assertEqual(fusion.check_profiles(labels, self.photos, self.masks, set())[0], "side")
        self.assertEqual(fusion.check_profiles(labels, self.photos, self.masks, {0})[0], "top")
        self.photos[0].fill(200)
        self.assertEqual(fusion.check_profiles(labels, self.photos, self.masks, set())[0], "top")

    def test_conflicting_directions_abstain(self):
        cams = [fusion.Camera(n, np.ones(4), np.eye(3), np.zeros(3)) for n in self.photos]
        labels = dict.fromkeys(self.photos, "top")
        self.assertEqual(fusion.group_face(cams, labels), "top")
        labels[0] = "bottom"
        self.assertIsNone(fusion.group_face(cams, labels))
        labels[0] = "top"
        cams[0].rot = np.diag([1., -1., -1.])
        self.assertIsNone(fusion.group_face(cams, labels))

    @patch.dict(os.environ, SCAN_FACE_URL="http://localhost:11434")
    @patch("view_faces.http.client.HTTPConnection")
    def test_offline_and_cancel(self, client):
        client.return_value.request.side_effect = ConnectionRefusedError()
        cancel = threading.Event()
        self.assertEqual(view_faces.classify(self.photos, self.masks, cancel), {})
        cancel.set()
        with self.assertRaises(InterruptedError):
            view_faces.classify(self.photos, self.masks, cancel)

    @patch.dict(os.environ, SCAN_FACE_URL="http://example.org")
    @patch("view_faces.http.client.HTTPConnection")
    def test_remote_endpoint_rejected(self, client):
        self.assertEqual(view_faces.classify(self.photos, self.masks, threading.Event()), {})
        client.assert_not_called()
