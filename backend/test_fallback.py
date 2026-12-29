"""Stereo failures must still give a usable model, and never a server error."""
import tempfile
import time
import unittest
import uuid
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from fastapi import HTTPException

import main
import photogrammetry as pg
import reconstruction as rc


def outline(w, h):
    x, y = .5 - w / 2, .5 - h / 2
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


class FallbackTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name) / str(uuid.uuid4())
        self.folder.mkdir()
        self.session = main.new_session(self.folder, "object")
        for n, size in enumerate([(.6, .3), (.6, .4), (.5, .3), (.6, .35)], 1):
            path = self.folder / f"{n:04d}.jpg"
            cv2.imwrite(str(path), np.full((400, 400, 3), 200, np.uint8))
            self.session["files"].append(path)
            self.session["views"].append(dict(number=n, state="ok", sector=None, size=[400, 400],
                                              outline=outline(*size)))
        main.sessions[self.folder.name] = self.session
        self.addCleanup(main.sessions.pop, self.folder.name, None)

    def scan(self):
        main.start_reconstruction(self.folder.name)
        for _ in range(200):
            job = main.reconstruction_status(self.folder.name)
            if job["state"] != "running":
                break
            time.sleep(.05)
        # The worker frees the GPU right after publishing.
        self.assertTrue(rc.gpu.acquire(timeout=5))
        rc.gpu.release()
        return job

    def test_every_stereo_failure_has_a_model(self):
        for text in ("Kareler ortak bir konuma yerleşmedi.", "COLMAP modeli indirilemedi."):
            with mock.patch.object(rc.pg, "estimate", side_effect=ValueError(text)):
                job = self.scan()
            self.assertEqual((job["state"], job["fallback"], job["fallbackReason"]), ("ready", "silhouette", text))
            stl = main.download_reconstruction(self.folder.name, job["key"], 100, 0).body
            self.assertGreater(len(stl), 84)

    def test_fallback_rejects_regions_without_crashing(self):
        with mock.patch.object(rc.pg, "estimate", return_value=[]):
            job = self.scan()
        with self.assertRaises(HTTPException) as caught:
            main.select_region(self.folder.name, job["key"], job["generation"], 0)
        self.assertEqual(caught.exception.status_code, 409)

    def test_original_error_when_outlines_fail_too(self):
        with mock.patch.object(rc.pg, "estimate", side_effect=ValueError("ilk neden")), \
                mock.patch.object(rc.ai_shape, "build", side_effect=ValueError("ikinci")):
            self.assertEqual(self.scan()["message"], "ilk neden")

    def test_cancel_is_not_a_fallback(self):
        with mock.patch.object(rc.pg, "estimate", side_effect=InterruptedError):
            self.assertEqual(self.scan()["state"], "idle")

    def test_download_problem_is_named(self):
        log = Path(self.temp.name) / "x.log"
        log.write_text("a\nI file.cc] Downloading file from: https://example.test/a.onnx\n")
        self.assertTrue(pg.downloading(log))
        log.write_text("Downloading file from: x\nFeatures: 12\n")
        self.assertFalse(pg.downloading(log))
        self.assertFalse(pg.downloading(log.with_name("none.log")))


if __name__ == "__main__":
    unittest.main()
