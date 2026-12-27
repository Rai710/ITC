"""Regresi perilaku pencocokan dan penyimpanan, memakai data sintetis."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from face_lab.geometry import prepare_face, unit_vector
from face_lab.matching import identifikasi
from face_lab.profiles import baca_profil, hapus_profil, simpan_profil, valid_id


def vector(score=1.0):
    embedding = np.zeros(128, dtype=np.float32)
    embedding[0] = score
    embedding[1] = np.sqrt(1 - score ** 2)
    return embedding


def profile(name, score):
    return {"nama": name, "embedding": vector(score).tolist()}


class MatchingTests(unittest.TestCase):
    def test_decision_rules(self):
        query = vector()
        cases = [
            ([], "kosong"),
            ([profile("A", 0.78), profile("B", 0.41)], "cocok"),
            ([profile("A", 0.78), profile("B", 0.74)], "belum_yakin"),
            ([profile("A", 0.46), profile("B", 0.20)], "tidak_dikenal"),
            ([profile("A", 0.80)], "cocok"),
            ([profile("A", 0.50)], "cocok"),
            ([profile("A", 0.49)], "tidak_dikenal"),
        ]
        for profiles, status in cases:
            with self.subTest(status=status, count=len(profiles)):
                result = identifikasi(query, profiles)
                self.assertEqual(result["status"], status)
                if status == "cocok":
                    self.assertEqual(result["profil"]["nama"], "A")
                else:
                    self.assertIsNone(result["profil"])

    def test_scale_and_order_do_not_change_identity(self):
        profiles = [profile("B", 0.30), profile("A", 0.90)]
        result = identifikasi(vector() * 7, profiles)
        self.assertEqual(result["profil"]["nama"], "A")
        self.assertAlmostEqual(result["skor"], 0.90, places=5)

    def test_invalid_vectors_and_settings_are_rejected(self):
        for embedding in (np.zeros(128), [np.nan] * 128, [np.inf] * 128, [1] * 127):
            with self.subTest(embedding=str(embedding)[:30]):
                with self.assertRaises(ValueError):
                    identifikasi(embedding, [])
        for settings in ({"ambang": 2}, {"selisih_minimum": -1}, {"ambang": np.nan}):
            with self.assertRaises(ValueError):
                identifikasi(vector(), [], **settings)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name) / "profiles"

    def test_round_trip_and_delete_only_selected_profile(self):
        first = simpan_profil(self.folder, " A ", " kelas ", vector(), b"photo-a")
        second = simpan_profil(self.folder, "B", "", vector(0.6), b"photo-b")
        profiles, errors = baca_profil(self.folder)
        self.assertEqual(errors, [])
        self.assertEqual([p["nama"] for p in profiles], ["A", "B"])
        self.assertEqual(profiles[0]["keterangan"], "kelas")
        self.assertEqual(profiles[0]["versi"], 1)
        self.assertEqual(profiles[0]["model"], "sface_2021dec")
        self.assertEqual(profiles[0]["alignment"], "mediapipe_5points_v1")
        self.assertAlmostEqual(np.linalg.norm(profiles[0]["embedding"]), 1)
        self.assertEqual((self.folder / f"{first['id']}.jpg").read_bytes(), b"photo-a")
        self.assertFalse(list(self.folder.glob("*.tmp")))
        hapus_profil(self.folder, first["id"])
        profiles, errors = baca_profil(self.folder)
        self.assertEqual(errors, [])
        self.assertEqual([p["id"] for p in profiles], [second["id"]])
        self.assertFalse((self.folder / f"{first['id']}.jpg").exists())

    def test_duplicate_name_does_not_write_another_profile(self):
        simpan_profil(self.folder, "Andi", "", vector(), b"photo")
        before = sorted(p.name for p in self.folder.iterdir())
        with self.assertRaises(ValueError):
            simpan_profil(self.folder, "andi", "", vector(), b"photo")
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), before)

    def test_corrupt_profile_blocks_enrollment_without_overwriting(self):
        self.folder.mkdir()
        broken = self.folder / "broken.json"
        broken.write_text("{broken", encoding="utf-8")
        profiles, errors = baca_profil(self.folder)
        self.assertEqual(profiles, [])
        self.assertEqual(len(errors), 1)
        with self.assertRaises(ValueError):
            simpan_profil(self.folder, "A", "", vector(), b"photo")
        self.assertEqual(broken.read_text(encoding="utf-8"), "{broken")
        self.assertEqual(len(list(self.folder.iterdir())), 1)

    def test_mismatched_model_is_reported(self):
        saved = simpan_profil(self.folder, "A", "", vector(), b"photo")
        path = self.folder / f"{saved['id']}.json"
        saved["model"] = "another-model"
        path.write_text(json.dumps(saved), encoding="utf-8")
        profiles, errors = baca_profil(self.folder)
        self.assertEqual(profiles, [])
        self.assertEqual(len(errors), 1)

    def test_path_traversal_ids_are_rejected(self):
        for profile_id in ("../outside", "..\\outside", "", None):
            with self.subTest(profile_id=profile_id):
                with self.assertRaises(ValueError):
                    valid_id(profile_id)
                with self.assertRaises(ValueError):
                    hapus_profil(self.folder, profile_id)


class GeometryTests(unittest.TestCase):
    def test_five_points_and_small_face_rejection(self):
        width, height = 640, 480
        pixels = np.tile([240.0, 200.0], (478, 1))
        pixels[0], pixels[2] = [110, 90], [390, 390]
        pixels[[33, 133]] = [[170, 180], [190, 180]]
        pixels[[263, 362]] = [[310, 180], [330, 180]]
        pixels[1] = [250, 250]
        pixels[61], pixels[291] = [200, 310], [300, 310]

        def landmarks(points):
            return [SimpleNamespace(x=x / width, y=y / height) for x, y in points]

        row, _ = prepare_face(landmarks(pixels), width, height)
        self.assertEqual(row.shape, (1, 15))
        np.testing.assert_allclose(
            row[0, 4:14], [180, 180, 320, 180, 250, 250, 200, 310, 300, 310]
        )
        row, _ = prepare_face(landmarks(pixels * 0.1), width, height)
        self.assertIsNone(row)

    def test_normalization(self):
        np.testing.assert_allclose(unit_vector([3, 4]), [0.6, 0.8])


if __name__ == "__main__":
    unittest.main()
