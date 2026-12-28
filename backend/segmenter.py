"""Offline foreground matting. No runtime model downloads or network providers."""
import logging
import os
import threading

import cv2
import numpy as np

if __package__:
    from .install_segmenter import MODEL
else:
    from install_segmenter import MODEL

_session = None
_lock = threading.Lock()
_disabled = os.getenv("SCAN_SEGMENTER", "").lower() == "u2netp"


def available():
    return not _disabled and MODEL.is_file()


def probability(image):
    global _session, _disabled
    # Requests can arrive in parallel from phones. Bound peak memory to one
    # full-resolution inference and keep the lightweight preview independent.
    with _lock:
        if not available():
            return None
        try:
            if _session is None:
                import onnxruntime as ort
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = min(os.cpu_count() or 1, 4)
                opts.enable_cpu_mem_arena = False
                opts.enable_mem_pattern = False
                opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
                _session = ort.InferenceSession(str(MODEL), opts, providers=["CPUExecutionProvider"])
            blob = cv2.dnn.blobFromImage(image, 1/255, (512, 512), swapRB=True)
            blob -= np.float32([.485, .456, .406])[None, :, None, None]
            blob /= np.float32([.229, .224, .225])[None, :, None, None]
            name = _session.get_inputs()[0].name
            logits = _session.run(None, {name: blob})[-1][0, 0]
            return 1 / (1 + np.exp(-np.clip(logits, -25, 25)))
        except Exception:
            logging.exception("BiRefNet Lite unavailable, reverting to U2-Net")
            _disabled = True
            _session = None
            return None
