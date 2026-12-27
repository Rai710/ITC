"""Landmark webcam OpenCV; tekan Q untuk keluar."""

import time

import cv2
import mediapipe as mp

from face_lab.config import LANDMARK_MODEL, validate_models


def main():
    validate_models(LANDMARK_MODEL)

    # Atur cara MediaPipe bekerja.
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(LANDMARK_MODEL)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=1,
    )

    connections = (
        mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS
    )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Kamera gagal dibuka.")

    last_timestamp = -1

    try:
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
            while True:
                berhasil, frame = camera.read()

                if not berhasil:
                    break

                # Siapkan gambar untuk MediaPipe.
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )

                last_timestamp = max(last_timestamp + 1, int(time.monotonic() * 1000))

                result = detector.detect_for_video(
                    mp_image,
                    last_timestamp,
                )

                # Gambar landmark pada frame OpenCV.
                tinggi, lebar = frame.shape[:2]

                for face in result.face_landmarks:
                    points = []

                    for landmark in face:
                        x = int(landmark.x * lebar)
                        y = int(landmark.y * tinggi)

                        points.append((x, y))

                        cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

                    for connection in connections:
                        cv2.line(
                            frame,
                            points[connection.start],
                            points[connection.end],
                            (0, 200, 255),
                            1,
                        )

                cv2.imshow("MediaPipe Face Landmarks", frame)

                if cv2.waitKey(1) == ord("q"):
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
