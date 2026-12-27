"""Visualisasi landmark pada satu jepretan browser."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st

from face_lab.config import LANDMARK_MODEL


def gambar_landmarks(rgb, faces, connections):
    # Menggambar pada salinan supaya foto asli tidak berubah.
    tampilan = rgb.copy()
    tinggi, lebar = tampilan.shape[:2]

    for face in faces:
        points = []

        for landmark in face:
            # Koordinat relatif diubah menjadi lokasi pixel.
            x = int(landmark.x * lebar)
            y = int(landmark.y * tinggi)

            points.append((x, y))

            # Titik hijau: radius 1 pixel, -1 berarti terisi.
            cv2.circle(
                tampilan,
                (x, y),
                1,
                (0, 255, 0),
                -1,
            )

        for connection in connections:
            # Hubungkan pasangan titik sesuai pola dari MediaPipe.
            cv2.line(
                tampilan,
                points[connection.start],
                points[connection.end],
                (255, 180, 0),
                1,
            )

    return tampilan


def main():
    st.set_page_config(
        page_title="Face Lab - Deteksi wajah",
        layout="centered",
    )

    st.title("Face Lab · Deteksi wajah")
    st.caption(
        "Jepret foto untuk melihat titik dan garis wajah. "
        "Belum mengenali siapa orangnya."
    )
    st.caption("Foto belum disimpan oleh program ke file.")

    model_path = LANDMARK_MODEL

    foto = st.camera_input("Ambil foto wajah")

    if foto is None:
        st.info("Izinkan kamera di browser, lalu ambil satu foto.")
        st.stop()

    if not model_path.is_file():
        st.error(f"Model belum ditemukan: {model_path}")
        st.info(
            "Letakkan face_landmarker.task di folder models/."
        )
        st.stop()

    # Membaca isi file foto menjadi matriks gambar.
    data = np.frombuffer(foto.getvalue(), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if bgr is None:
        st.error("Foto tidak bisa dibaca. Coba ambil foto ulang.")
        st.stop()

    # OpenCV membaca BGR, sedangkan MediaPipe membutuhkan RGB.
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb,
    )

    # IMAGE dipakai karena kita memproses foto sekali jepret.
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(model_path)
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=2,
    )

    try:
        with st.spinner("Mendeteksi titik wajah..."):
            with mp.tasks.vision.FaceLandmarker.create_from_options(
                options
            ) as detector:
                result = detector.detect(mp_image)

    except (RuntimeError, ValueError) as error:
        st.error(f"MediaPipe gagal memproses foto: {error}")
        st.stop()

    connections = (
        mp.tasks.vision.FaceLandmarksConnections
        .FACE_LANDMARKS_CONTOURS
    )

    tampilan = gambar_landmarks(
        rgb,
        result.face_landmarks,
        connections,
    )

    if not result.face_landmarks:
        st.warning(
            "Wajah belum terdeteksi. Coba hadap kamera "
            "dengan pencahayaan yang cukup."
        )

    elif len(result.face_landmarks) > 1:
        st.warning(
            "Lebih dari satu wajah terdeteksi. "
            "Untuk percobaan, gunakan satu orang dulu."
        )

    else:
        jumlah = len(result.face_landmarks[0])
        st.success(
            f"Satu wajah terdeteksi, dengan {jumlah} titik landmark."
        )

    st.image(
        tampilan,
        caption="Hasil deteksi pada foto",
        width="stretch",
    )

if __name__ == "__main__":
    main()
