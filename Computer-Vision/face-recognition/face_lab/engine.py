"""Pipeline foto -> landmark -> alignment -> embedding SFace."""

import cv2
import mediapipe as mp
import numpy as np

from .config import LANDMARK_MODEL, RECOGNITION_MODEL, validate_models
from .geometry import prepare_face, unit_vector


def buat_embedding(foto):
    """Kembalikan embedding unit dan JPEG aligned dari file foto di memori."""
    validate_models(LANDMARK_MODEL, RECOGNITION_MODEL)
    data = np.frombuffer(foto.getvalue(), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Foto tidak bisa dibaca. Jepret ulang.")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARK_MODEL)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=2,
    )
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        result = detector.detect(image)
    if len(result.face_landmarks) != 1:
        raise ValueError("Foto perlu tepat satu wajah yang terlihat jelas.")

    height, width = bgr.shape[:2]
    face_row, _ = prepare_face(result.face_landmarks[0], width, height)
    if face_row is None:
        raise ValueError("Dekatkan wajah, pastikan terlihat utuh, dan hadap kamera.")

    recognizer = cv2.FaceRecognizerSF.create(str(RECOGNITION_MODEL), "")
    aligned = recognizer.alignCrop(bgr, face_row)
    embedding = unit_vector(recognizer.feature(aligned))
    success, encoded = cv2.imencode(".jpg", aligned)
    if not success:
        raise ValueError("Gagal menyiapkan foto profil.")
    return embedding, encoded.tobytes()
