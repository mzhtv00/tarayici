"""Deleting scans and photos, limits, access code and accepted image types."""
import io
import json
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi import HTTPException, UploadFile
from PIL import Image
from starlette.datastructures import Headers

import main


def upload(data, kind="image/jpeg"):
    return UploadFile(io.BytesIO(data), headers=Headers({"content-type": kind}))


def photo(shade, kind=".jpg"):
    image = np.full((480, 640, 3), 240, np.uint8)
    cv2.ellipse(image, (320, 240), (150, 60 + shade), 0, 0, 360, (shade, 40, 60), -1)
    return cv2.imencode(kind, image)[1].tobytes()


class Sessions(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for item in (patch.object(main, "UPLOAD_ROOT", self.root),
                     patch.object(main.objects.segmenter, "available", return_value=False)):
            item.start()
            self.addCleanup(item.stop)
        self.addCleanup(main.sessions.clear)
        main.wrong_codes.clear()

    def create(self, kind, count=0):
        key = str(uuid.uuid4())
        main.create_session(main.NewSession(id=key, kind=kind))
        for i in range(count):
            main.add_capture(key, upload(photo(30 * i)), sector="upload", automatic=False)
        return key

    def status(self, number, action, *args, **kwargs):
        with self.assertRaises(HTTPException) as failure:
            action(*args, **kwargs)
        self.assertEqual(failure.exception.status_code, number)
        return failure.exception.detail

    def test_deleted_scan_is_gone_from_disk(self):
        key = self.create("object", 1)
        main.delete_session(key)
        self.assertEqual(list(self.root.iterdir()), [])
        self.status(404, main.read_session, key)
        self.status(404, main.add_capture, key, upload(photo(10)))

    def test_scan_is_kept_while_its_text_is_read(self):
        key = self.create("document", 1)
        with main.sessions[key]["ocr_lock"]:
            self.status(409, main.delete_session, key)
        self.assertEqual(main.read_session(key)["captures"], 1)

    def test_deleting_an_object_photo_renumbers_and_drops_old_models(self):
        key = self.create("object", 4)
        folder = self.root / key
        kept = [(folder / f"000{i}.jpg").read_bytes() for i in (1, 3, 4)]
        for name in ("depth-v3-4.npz", "obje-v4-4-0-0.stl", "reconstruction.json", "0003.thumb.jpg"):
            (folder / name).write_bytes(b"old")
        before = main.reconstruction.version(main.sessions[key]["views"])
        result = main.delete_capture(key, 2, main.read_session(key)["revision"])
        self.assertEqual(result["captures"], 3)
        self.assertEqual([p.read_bytes() for p in sorted(folder.glob("*.jpg"))], kept)
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["0001.jpg", "0002.jpg", "0003.jpg", "views.json"])
        self.status(409, main.delete_capture, key, 1, 0)  # Another screen still shows the old list.
        main.sessions.clear()
        self.assertEqual([v["number"] for v in main.views(key)], [1, 2, 3])
        # Adding a photo again must not bring back the name of the earlier model.
        main.add_capture(key, upload(photo(110)), sector="upload", automatic=False)
        self.assertNotEqual(main.reconstruction.version(main.sessions[key]["views"]), before)

    def test_deleting_a_page_moves_the_later_crops(self):
        key = self.create("document", 3)
        crop = dict(corners=[[.1, .1], [.9, .1], [.9, .9], [.1, .9]], turns=1)
        main.save_crop(key, 3, main.PageCrop(**crop, revision=0))
        main.delete_capture(key, 1, 1)
        main.sessions.clear()
        self.assertIsNone(main.crop_info(key, 1)["saved"])
        self.assertEqual(main.crop_info(key, 2)["saved"]["turns"], 1)
        main.delete_capture(key, 1, 2)
        self.status(409, main.delete_capture, key, 1, 3)

    def test_limits(self):
        key = self.create("document", 1)
        with patch.object(main, "MAX_CAPTURES", 1):
            self.status(409, main.add_capture, key, upload(photo(10)))
        with patch.object(main, "MAX_SESSIONS", 1):
            self.status(507, self.create, "document")
        with patch.object(main, "MIN_FREE_BYTES", 1 << 62):
            self.status(507, main.add_capture, key, upload(photo(10)))

    def test_only_expired_scans_are_removed(self):
        old, new = self.create("document", 1), self.create("document", 1)
        import os
        for path in (*(self.root / old).iterdir(), self.root / old):
            os.utime(path, (1, 1))
        main.remove_expired()
        self.assertEqual(len(main.saved_folders()), 2)
        with patch.object(main, "KEEP_DAYS", 7):
            main.remove_expired()
        self.assertEqual([p.name for p in main.saved_folders()], [new])

    def test_access_code(self):
        login = lambda code: main.HTTPBasicCredentials(username="", password=code)
        main.require_access(None)
        with patch.object(main, "ACCESS_CODE", "çok gizli"):
            self.status(401, main.require_access, None)
            main.require_access(login("çok gizli"))
            for _ in range(10):
                self.status(401, main.require_access, login("yanlış"))
            self.status(429, main.require_access, login("çok gizli"))

    def test_measured_length_reaches_the_page(self):
        key = self.create("object", 2)
        self.assertNotIn("selection", main.read_session(key))
        session = main.sessions[key]
        session["reconstruction"] = dict(state="ready", key=main.reconstruction.version(session["views"]),
                                         measuredLength=99.6)
        self.assertEqual(main.read_session(key)["selection"]["length_mm"], 99.6)

    def test_image_type_comes_from_the_content(self):
        key = self.create("document")
        main.add_capture(key, upload(photo(10, ".png"), "application/octet-stream"))
        self.status(415, main.add_capture, key, upload(b"<html>not a photo</html>"))
        self.status(400, main.add_capture, key, upload(photo(10)[:300]))

    @unittest.skipUnless(main.pi_heif, "pi-heif is not installed")
    def test_broken_heic_is_refused(self):
        key = self.create("document")
        data = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic" + bytes(200)
        with self.assertRaises(HTTPException) as failure:
            main.add_capture(key, upload(data, "image/heic"))
        self.assertIn(failure.exception.status_code, (400, 415))


if __name__ == "__main__":
    unittest.main()
