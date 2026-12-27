"""Identifikasi 1:N dengan cosine similarity dan margin dua kandidat."""

import numpy as np

from .config import EMBEDDING_SIZE, MATCH_THRESHOLD, MINIMUM_MARGIN
from .geometry import unit_vector


def identifikasi(
    query, profiles, ambang=MATCH_THRESHOLD, selisih_minimum=MINIMUM_MARGIN
):
    """1:N matching. Jangan mengembalikan profil sebagai identitas jika ditolak."""
    query = unit_vector(query)
    if query.size != EMBEDDING_SIZE:
        raise ValueError("Ukuran embedding SFace tidak sesuai.")
    if (
        not np.isfinite([ambang, selisih_minimum]).all()
        or not -1 <= ambang <= 1
        or not 0 <= selisih_minimum <= 2
    ):
        raise ValueError("Pengaturan pencocokan tidak valid.")
    if not profiles:
        return {"status": "kosong", "profil": None, "skor": None, "selisih": None}

    candidates = []
    for profile in profiles:
        reference = unit_vector(profile["embedding"])
        if reference.size != query.size:
            raise ValueError("Ukuran embedding referensi tidak sesuai.")
        skor = float(np.clip(np.dot(query, reference), -1, 1))
        candidates.append((skor, profile))

    candidates.sort(key=lambda item: item[0], reverse=True)
    skor, best = candidates[0]
    selisih = skor - candidates[1][0] if len(candidates) > 1 else None

    if skor < ambang:
        status, profile = "tidak_dikenal", None
    elif selisih is not None and selisih < selisih_minimum:
        status, profile = "belum_yakin", None
    else:
        status, profile = "cocok", best
    return {"status": status, "profil": profile, "skor": skor, "selisih": selisih}
