"""Lokasi berkas dan parameter bersama, terlepas dari working directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
DATA = ROOT / "data_wajah"
LANDMARK_MODEL = MODEL_DIR / "face_landmarker.task"
RECOGNITION_MODEL = MODEL_DIR / "face_recognition_sface_2021dec.onnx"

EMBEDDING_SIZE = 128
PROFILE_VERSION = 1
MODEL_NAME = "sface_2021dec"
ALIGNMENT_NAME = "mediapipe_5points_v1"

# Nilai percobaan; belum dikalibrasi sebagai ambang keamanan.
MATCH_THRESHOLD = 0.50
MINIMUM_MARGIN = 0.08
ENROLL_SAMPLES = 15
SAMPLE_INTERVAL = 0.15
WINDOW_SIZE = 5
REQUIRED_MATCHES = 4


def validate_models(*paths):
    """Pastikan berkas model tersedia sebelum membuat detector/recognizer."""
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Model belum ada: {path}")
        if path.stat().st_size < 1_000_000:
            raise ValueError(f"File model terlalu kecil: {path}")
