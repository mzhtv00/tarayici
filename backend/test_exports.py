import io, os, tempfile, unittest, uuid
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from docx import Document
from fastapi import UploadFile
from starlette.datastructures import Headers
import main

class Exports(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = patch.object(main, "UPLOAD_ROOT", Path(tmp.name))
        root.start()
        self.addCleanup(root.stop)
        self.key = str(uuid.uuid4())
        main.create_session(main.NewSession(id=self.key, kind="document"))
        self.addCleanup(main.sessions.pop, self.key)
        self.page()

    def page(self):
        img = np.full((600, 900, 3), 255, np.uint8)
        cv2.putText(img, "TEST 12345", (90, 300), cv2.FONT_HERSHEY_SIMPLEX, 3, (0,0,0), 5)
        main.add_capture(self.key, UploadFile(io.BytesIO(main.jpeg(img, 95)),
            headers=Headers({"content-type":"image/jpeg"})))

    def test_empty_document_qr_survives_restart(self):
        key = str(uuid.uuid4())
        created = main.create_session(main.NewSession(id=key, kind="document"))
        main.sessions.pop(key)
        self.addCleanup(main.sessions.pop, key, None)
        self.assertEqual(main.read_session(key), created)

    def test_crop_preview_rotation_and_restore(self):
        self.page()
        original = main.sessions[self.key]["files"][0].read_bytes()
        info = main.crop_info(self.key, 1)
        self.assertFalse(info["detected"])
        crop = main.PageCrop(corners=[[.1,.1],[.9,.1],[.9,.9],[.1,.9]],
                             turns=1, revision=info["revision"])
        preview = main.crop_preview(self.key, 1, crop)
        gray = cv2.imdecode(np.frombuffer(preview.body, np.uint8), 0)
        self.assertEqual(gray.shape, (719, 479))
        self.assertEqual(main.save_crop(self.key, 1, crop)["revision"], 1)
        with self.assertRaises(main.HTTPException) as conflict:
            main.save_crop(self.key, 1, crop)
        self.assertEqual(conflict.exception.status_code, 409)
        main.sessions.pop(self.key)
        self.assertEqual(main.crop_info(self.key, 1)["saved"]["turns"], 1)
        self.assertIsNone(main.crop_info(self.key, 2)["saved"])
        self.assertEqual(main.sessions[self.key]["files"][0].read_bytes(), original)
        pdf = main.image_pdf(self.key)
        self.assertIn(b"/Width 479", pdf.body)
        self.assertEqual(pdf.headers["x-uncropped-pages"], "2")
        meta = dict(text="test", kind="Metin", uncertain=[], angle=0, review=False, engine="test")
        with patch.object(main.reading, "read_page", return_value=(gray, [], meta)) as read:
            main.preview_text(self.key, "print")
        self.assertEqual(read.call_args_list[0].args[0].shape[:2], (479, 719))
        self.assertEqual(read.call_args_list[0].kwargs["turns"], 1)
        self.assertIsNone(read.call_args_list[1].kwargs["turns"])
        main.save_crop(self.key, 1, main.PageCrop(revision=1))
        self.assertFalse(main.sessions[self.key]["ocr_ready"])
        self.assertIsNone(main.crop_info(self.key, 1)["saved"])

    def test_invalid_corners_do_not_change_page(self):
        for corners in ([[0,0],[1,1],[1,0],[0,1]], [[-1,0],[1,0],[1,1],[0,1]],
                        [[0,0],[.01,0],[.01,1],[0,1]]):
            with self.assertRaises(main.HTTPException) as invalid:
                main.save_crop(self.key, 1, main.PageCrop(corners=corners, revision=0))
            self.assertEqual(invalid.exception.status_code, 422)
        self.assertEqual(main.crop_info(self.key, 1)["revision"], 0)

    def test_image_export_does_not_require_ocr(self):
        sheet = np.zeros((700, 900, 3), np.uint8)
        cv2.rectangle(sheet, (190, 45), (710, 645), (255, 255, 255), -1)
        cv2.circle(sheet, (440, 320), 50, (0, 0, 255), -1)
        main.add_capture(self.key, UploadFile(io.BytesIO(main.jpeg(sheet, 95)),
            headers=Headers({"content-type":"image/jpeg"})))
        with patch.object(main, "run_ocr", side_effect=AssertionError("OCR called")):
            response = main.image_pdf(self.key)
        self.assertEqual(response.headers["x-uncropped-pages"], "1")
        self.assertTrue(response.body.startswith(b"%PDF"))
        self.assertIn(b"/Count 2", response.body)
        self.assertIn(b"/DeviceGray", response.body)
        self.assertNotIn(b"/DeviceRGB", response.body)
        self.assertIn(b"/Width 600", response.body)
        self.assertRegex(response.body, rb"/Width 52\d\b")
        self.assertFalse(main.sessions[self.key].get("ocr_ready"))

    def test_portrait_both_rotations_and_two_tones(self):
        sheet = np.full((800,550,3),195,np.uint8)
        for y in range(80,680,45):
            cv2.putText(sheet,"Abc",(40,y),cv2.FONT_HERSHEY_SIMPLEX,1,(90,70,40),2)
        expected = main.monochrome(sheet)
        self.assertEqual(set(np.unique(expected)), {0,255})
        for k in (1,3):
            np.testing.assert_array_equal(main.portrait_scan(np.rot90(sheet,k)),expected)

    def test_preserve_code_offsets(self):
        original = "class Item {\nprivate:\n    int id;\n\t\tint number;\n};"
        info = dict(text=original,kind="Kod",language="C++",uncertain=[],angle=0,
                    review=True,engine="Ollama")
        with patch.object(main.reading,"read_page",return_value=(np.zeros((10,10)),[],info)):
            main.preview_text(self.key, "vision")
        self.assertEqual(main.make_text(self.key).body.decode(),original)
        doc = Document(io.BytesIO(main.make_docx(self.key).body))
        self.assertEqual(doc.paragraphs[-1].text,original.expandtabs(4))

    def test_edit_and_image_exports_are_independent(self):
        info = dict(text="original",kind="Metin",language=None,uncertain=[],angle=0,
                    review=True,engine="Ollama")
        with patch.object(main.reading,"read_page",return_value=(np.zeros((10,10)),[],info)):
            result = main.preview_text(self.key, "vision")
        edited = main.Review(token=result["token"],pages=["Edited 123"])
        saved = main.preview_text(self.key, "vision", edited)
        main.sessions.pop(self.key)
        self.assertEqual(main.saved_text(self.key)["token"], saved["token"])
        for export in (main.make_text, main.make_docx, main.make_pdf):
            with self.assertRaises(main.HTTPException) as outdated:
                export(self.key, result["token"])
            self.assertEqual(outdated.exception.status_code, 409)
        self.assertEqual(main.make_text(self.key, saved["token"]).body, b"Edited 123")
        main.image_pdf(self.key)
        self.assertEqual(main.make_text(self.key).body.strip(), b"Edited 123")
        self.assertTrue(main.make_pdf(self.key).body.startswith(b"%PDF"))
        doc = Document(io.BytesIO(main.make_docx(self.key).body))
        self.assertEqual(doc.paragraphs[-1].text, "Edited 123")
        self.page()
        main.sessions.pop(self.key)
        self.assertIsNone(main.saved_text(self.key))

    def test_crop_invalidates_saved_text_after_restart(self):
        result = main.preview_text(self.key, "print")
        main.save_crop(self.key, 1, main.PageCrop(turns=2, revision=0))
        main.sessions.pop(self.key)
        self.assertIsNone(main.saved_text(self.key))
        with self.assertRaises(main.HTTPException) as outdated:
            main.make_pdf(self.key, result["token"])
        self.assertEqual(outdated.exception.status_code, 409)

    def test_missing_engine(self):
        with patch.dict(os.environ, TESSERACT_CMD="nonexistent-ocr-command"):
            with self.assertRaises(main.HTTPException) as err:
                main.make_text(self.key)
            self.assertEqual(err.exception.status_code, 503)

    def test_upload_during_export(self):
        original = main.subprocess.run
        def upload(*args, **kwargs):
            result = original(*args, **kwargs)
            if len(main.sessions[self.key]["files"]) == 1:
                self.page()
            return result
        with patch.object(main.subprocess, "run", upload):
            with self.assertRaises(main.HTTPException) as err:
                main.make_text(self.key)
        self.assertEqual(err.exception.status_code, 409)
        self.assertFalse(main.sessions[self.key].get("ocr_ready"))
        self.assertEqual(main.make_text(self.key).body.count(b"12345"), 2)
        self.assertTrue(main.make_pdf(self.key).body.startswith(b"%PDF"))
        doc = Document(io.BytesIO(main.make_docx(self.key).body))
        self.assertEqual(sum("12345" in p.text for p in doc.paragraphs), 2)

    def test_page_added_while_cropping(self):
        with patch.object(main, "rectify", side_effect=lambda image: self.page() or image):
            with self.assertRaises(main.HTTPException) as err:
                main.image_pdf(self.key)
        self.assertEqual(err.exception.status_code, 409)
        self.assertIn(b"/Count 2", main.image_pdf(self.key).body)
