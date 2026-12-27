"""Verifikasi 1:1 live. R: daftar, C: hapus referensi RAM, Q: keluar."""

import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

from face_lab.config import (
    ENROLL_SAMPLES, LANDMARK_MODEL, MATCH_THRESHOLD, RECOGNITION_MODEL,
    REQUIRED_MATCHES, SAMPLE_INTERVAL, WINDOW_SIZE, validate_models,
)
from face_lab.geometry import prepare_face, unit_vector


def main():
    validate_models(LANDMARK_MODEL, RECOGNITION_MODEL)

    recognizer = cv2.FaceRecognizerSF.create(str(RECOGNITION_MODEL), "")
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(LANDMARK_MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=2,  # Detect a second face so enrollment can be blocked.
    )
    connections = mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS

    reference = None
    samples = []
    enrolling = False
    last_sample_time = 0.0
    last_timestamp = -1
    history = deque(maxlen=WINDOW_SIZE)

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Kamera gagal dibuka.")

    print("R: daftar wajah | C: hapus referensi | Q: keluar")
    print("Referensi hanya ada di RAM. Tidak ada liveness/anti-spoofing.")

    try:
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
            while True:
                success, frame = camera.read()
                if not success:
                    print("Gagal membaca frame kamera.")
                    break

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                now = time.monotonic()
                last_timestamp = max(last_timestamp + 1, int(now * 1000))
                result = detector.detect_for_video(image, last_timestamp)

                display = frame.copy()
                height, width = frame.shape[:2]
                preview = np.zeros((112, 112, 3), dtype=np.uint8)
                status = "Belum ada referensi - tekan R"
                color = (0, 200, 255)
                score = None
                feature = None

                if len(result.face_landmarks) != 1:
                    history.clear()
                    status = (
                        "Wajah tidak ditemukan"
                        if not result.face_landmarks
                        else "Hanya satu orang di depan kamera"
                    )
                    # Do not mix samples across an interrupted enrollment.
                    if enrolling:
                        samples.clear()
                else:
                    face_row, points = prepare_face(
                        result.face_landmarks[0], width, height
                    )

                    if face_row is None:
                        history.clear()
                        if enrolling:
                            samples.clear()
                        status = "Dekatkan wajah dan hadap kamera"
                    else:
                        # Use the clean frame, NOT the frame with drawn landmarks.
                        preview = recognizer.alignCrop(frame, face_row)
                        feature = unit_vector(recognizer.feature(preview))

                        if enrolling:
                            if now - last_sample_time >= SAMPLE_INTERVAL:
                                samples.append(feature.copy())
                                last_sample_time = now
                            status = f"Daftar: {len(samples)}/{ENROLL_SAMPLES} - tetap hadap kamera"
                            if len(samples) >= ENROLL_SAMPLES:
                                reference = unit_vector(np.mean(samples, axis=0))
                                samples.clear()
                                enrolling = False
                                history.clear()
                                status = "Referensi tersimpan sementara di RAM"
                                print(status)
                        elif reference is not None:
                            score = float(np.clip(np.dot(reference, feature), -1, 1))
                            history.append(score >= MATCH_THRESHOLD)
                            if len(history) < WINDOW_SIZE:
                                status = "Memeriksa beberapa frame..."
                            elif sum(history) >= REQUIRED_MATCHES:
                                status = "COCOK dengan wajah referensi"
                                color = (0, 255, 0)
                            else:
                                status = "TIDAK COCOK dengan wajah referensi"
                                color = (0, 0, 255)

                    pixel_points = np.rint(points).astype(int)
                    for connection in connections:
                        cv2.line(
                            display,
                            tuple(pixel_points[connection.start]),
                            tuple(pixel_points[connection.end]),
                            color,
                            1,
                        )

                cv2.putText(display, status, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                if score is not None:
                    cv2.putText(
                        display,
                        f"Cosine: {score:.3f} | Ambang demo: {MATCH_THRESHOLD:.2f}",
                        (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1,
                    )
                cv2.putText(
                    display, "R: daftar | C: hapus | Q: keluar - DEMO, tanpa anti-spoofing",
                    (15, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                )
                cv2.imshow("Face Verification - Demo", display)
                cv2.imshow("Aligned Face", cv2.resize(preview, (280, 280)))

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                if key in (ord("r"), ord("R")):
                    if feature is None:
                        print("Pendaftaran belum dimulai: pastikan satu wajah terlihat jelas.")
                    else:
                        reference = None
                        samples.clear()
                        history.clear()
                        enrolling = True
                        last_sample_time = 0.0
                        print("Mendaftarkan wajah. Jangan berganti orang selama proses ini.")
                elif key in (ord("c"), ord("C")):
                    reference = None
                    samples.clear()
                    history.clear()
                    enrolling = False
                    print("Referensi di RAM dihapus.")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
