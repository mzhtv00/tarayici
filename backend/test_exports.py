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
            first = main.make_text(self.key).body
        self.assertEqual(first.count(b"12345"), 1)
        self.assertEqual(main.make_text(self.key).body.count(b"12345"), 2)
        self.assertTrue(main.make_pdf(self.key).body.startswith(b"%PDF"))
        doc = Document(io.BytesIO(main.make_docx(self.key).body))
        self.assertEqual(sum("12345" in p.text for p in doc.paragraphs), 2)
