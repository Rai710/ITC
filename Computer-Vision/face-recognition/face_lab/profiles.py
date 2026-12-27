"""Baca, simpan, dan hapus profil lokal; tidak bergantung pada UI."""

import json
from uuid import UUID, uuid4

from .config import ALIGNMENT_NAME, EMBEDDING_SIZE, MODEL_NAME, PROFILE_VERSION
from .geometry import unit_vector


def valid_id(profile_id):
    """Terima hanya UUID hex yang aman sebagai nama berkas."""
    # Nama file dibuat dari UUID, bukan nama orang atau alamat dari input pengguna.
    if not isinstance(profile_id, str) or UUID(profile_id).hex != profile_id:
        raise ValueError("ID profil tidak valid.")
    return profile_id


def baca_profil(folder):
    """Kembalikan profil valid terurut dan daftar error tanpa menimpa data."""
    profiles, errors = [], []
    if not folder.exists():
        return profiles, errors

    for path in sorted(folder.glob("*.json")):
        try:
            profile = json.loads(path.read_text(encoding="utf-8"))
            profile_id = valid_id(profile["id"])
            if (
                profile_id != path.stem
                or profile["versi"] != PROFILE_VERSION
                or profile["model"] != MODEL_NAME
                or profile["alignment"] != ALIGNMENT_NAME
            ):
                raise ValueError("Format profil tidak sesuai.")
            if not isinstance(profile["nama"], str) or not profile["nama"].strip():
                raise ValueError("Nama kosong atau tidak valid.")
            if not isinstance(profile["keterangan"], str):
                raise ValueError("Keterangan tidak valid.")
            embedding = unit_vector(profile["embedding"])
            if embedding.size != EMBEDDING_SIZE:
                raise ValueError("Ukuran embedding SFace tidak sesuai.")
            profiles.append(profile)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            errors.append(f"{path.name}: {error}")

    return sorted(profiles, key=lambda p: p["nama"].casefold()), errors


def simpan_profil(folder, nama, keterangan, embedding, foto_jpg):
    """Simpan JPG dan JSON versi 1; publikasikan JSON setelah penulisan selesai."""
    nama, keterangan = nama.strip(), keterangan.strip()
    if not nama or len(nama) > 80 or len(keterangan) > 300:
        raise ValueError("Isi nama maksimal 80 dan keterangan maksimal 300 karakter.")
    embedding = unit_vector(embedding)
    if embedding.size != EMBEDDING_SIZE:
        raise ValueError("Ukuran embedding SFace tidak sesuai.")

    existing, errors = baca_profil(folder)
    if errors:
        raise ValueError("Ada file profil bermasalah. Periksa menu Daftar wajah dulu.")
    if any(p["nama"].casefold() == nama.casefold() for p in existing):
        raise ValueError("Nama profil sudah dipakai. Gunakan nama profil yang berbeda.")

    folder.mkdir(parents=True, exist_ok=True)
    profile_id = uuid4().hex
    profile = {
        "versi": PROFILE_VERSION,
        "id": profile_id,
        "nama": nama,
        "keterangan": keterangan,
        "model": MODEL_NAME,
        "alignment": ALIGNMENT_NAME,
        "embedding": embedding.tolist(),
    }
    photo_path = folder / f"{profile_id}.jpg"
    json_path = folder / f"{profile_id}.json"
    temporary = folder / f"{profile_id}.tmp"
    photo_created, temporary_created = False, False
    try:
        with photo_path.open("xb") as photo_file:
            photo_created = True
            photo_file.write(foto_jpg)
        with temporary.open("x", encoding="utf-8") as json_file:
            temporary_created = True
            json.dump(profile, json_file, ensure_ascii=False, indent=2, allow_nan=False)
        # Profil baru terlihat oleh pembaca setelah JSON selesai ditulis.
        temporary.replace(json_path)
    except (OSError, ValueError, TypeError):
        if temporary_created:
            temporary.unlink(missing_ok=True)
        if photo_created:
            photo_path.unlink(missing_ok=True)
        raise
    return profile


def hapus_profil(folder, profile_id):
    """Hapus hanya pasangan JPG/JSON milik satu UUID tervalidasi."""
    profile_id = valid_id(profile_id)
    # Hanya dua file milik ID yang dipilih, tidak menghapus folder secara rekursif.
    (folder / f"{profile_id}.jpg").unlink(missing_ok=True)
    (folder / f"{profile_id}.json").unlink(missing_ok=True)
