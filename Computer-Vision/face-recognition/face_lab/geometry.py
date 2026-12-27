"""Normalisasi vektor dan konversi landmark MediaPipe ke format SFace."""

import numpy as np


def unit_vector(vector):
    """Validasi angka embedding dan normalkan panjang vektornya menjadi satu."""
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(vector).all() or norm < 1e-8:
        raise ValueError("Embedding wajah tidak valid.")
    return vector / norm


def prepare_face(landmarks, width, height):
    """Ubah landmark MediaPipe menjadi lima titik alignment format OpenCV."""
    points = np.array(
        [(point.x * width, point.y * height) for point in landmarks],
        dtype=np.float32,
    )

    lower = points.min(axis=0)
    upper = points.max(axis=0)
    size = upper - lower

    # Tolak wajah terlalu kecil untuk alignment yang cukup stabil.
    if min(size) < 100:
        return None, points

    # Urutan dari sisi gambar: mata kiri/kanan, hidung, sudut mulut kiri/kanan.
    eyes = sorted(
        [points[[33, 133]].mean(axis=0), points[[263, 362]].mean(axis=0)],
        key=lambda point: point[0],
    )
    mouth = sorted([points[61], points[291]], key=lambda point: point[0])
    five_points = np.array([eyes[0], eyes[1], points[1], mouth[0], mouth[1]])

    if (
        (five_points[:, 0] < 0).any()
        or (five_points[:, 0] >= width).any()
        or (five_points[:, 1] < 0).any()
        or (five_points[:, 1] >= height).any()
        or np.linalg.norm(eyes[1] - eyes[0]) < 35
    ):
        return None, points

    # Bounding box (4 angka), lima titik (10 angka), skor pelengkap (1 angka).
    row = np.concatenate([lower, size, five_points.reshape(-1), [1.0]])
    return row.astype(np.float32).reshape(1, 15), points
