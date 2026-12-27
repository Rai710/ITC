"""Smoke test UI tanpa kamera dan pipeline menggunakan gambar sintetis."""

import importlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from face_lab.config import LANDMARK_MODEL, RECOGNITION_MODEL, ROOT
from face_lab.engine import buat_embedding
from face_lab.geometry import unit_vector
from face_lab.profiles import simpan_profil


class AppTests(unittest.TestCase):
    def test_main_menus_render_without_errors(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.title[0].value, "Face Lab · Kenali wajah")
        for menu in ("Tambah wajah", "Daftar wajah", "Kenali wajah"):
            app.radio[0].set_value(menu).run(timeout=30)
            self.assertEqual(len(app.exception), 0, menu)

    def test_photo_demos_render_without_errors(self):
        for filename in ("webcam.py", "landmarks_photo.py", "enroll.py"):
            with self.subTest(filename=filename):
                app = AppTest.from_file(str(ROOT / "demos" / filename)).run(timeout=30)
                self.assertEqual(len(app.exception), 0)

    def test_saved_profile_can_be_displayed(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            embedding = np.zeros(128, dtype=np.float32)
            embedding[0] = 1
            _, photo = cv2.imencode(".jpg", np.zeros((112, 112, 3), dtype=np.uint8))
            simpan_profil(folder, "Profil uji", "Data sintetis", embedding, photo.tobytes())
            with patch("face_lab.ui.DATA", folder):
                app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
                self.assertEqual(len(app.exception), 0)
                app.radio[0].set_value("Daftar wajah").run(timeout=30)
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(app.selectbox[0].options, ["Profil uji"])
                self.assertIn("Nama: Profil uji", [item.value for item in app.text])

    def test_importing_live_demos_does_not_open_camera(self):
        with patch("cv2.VideoCapture", side_effect=AssertionError("Camera opened")):
            importlib.import_module("demos.verify_live")
            importlib.import_module("demos.landmarks_live")


@unittest.skipUnless(
    LANDMARK_MODEL.is_file() and RECOGNITION_MODEL.is_file(),
    "Model lokal belum tersedia.",
)
class ModelTests(unittest.TestCase):
    def test_sface_loads_and_produces_128_features(self):
        recognizer = cv2.FaceRecognizerSF.create(str(RECOGNITION_MODEL), "")
        image = np.zeros((112, 112, 3), dtype=np.uint8)
        feature = unit_vector(recognizer.feature(image))
        self.assertEqual(feature.shape, (128,))
        self.assertTrue(np.isfinite(feature).all())
        self.assertAlmostEqual(float(np.linalg.norm(feature)), 1.0, places=5)

    def test_blank_photo_is_rejected_by_mediapipe(self):
        success, encoded = cv2.imencode(".jpg", np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertTrue(success)
        with self.assertRaisesRegex(ValueError, "tepat satu wajah"):
            buat_embedding(io.BytesIO(encoded.tobytes()))


if __name__ == "__main__":
    unittest.main()
