"""Antarmuka Streamlit; logika model dan profil ada di modul terpisah."""

import cv2
import streamlit as st

from .config import DATA
from .engine import buat_embedding
from .matching import identifikasi
from .profiles import baca_profil, hapus_profil, simpan_profil


def tampilkan_profil(profile):
    """Tampilkan metadata dan foto dari profil yang sudah diterima."""
    st.text(f"Nama: {profile['nama']}")
    st.text(f"Keterangan: {profile['keterangan'] or '-'}")
    photo_path = DATA / f"{profile['id']}.jpg"
    if photo_path.is_file():
        st.image(str(photo_path), caption="Foto profil terdaftar", width=200)


def menu_kenali():
    """Proses satu foto pencarian tanpa menyimpannya ke disk."""
    profiles, errors = baca_profil(DATA)
    if errors:
        st.error(
            "Ada data profil bermasalah. Periksa menu Daftar wajah "
            "sebelum mencari identitas."
        )
        return
    if not profiles:
        st.info("Belum ada wajah terdaftar. Buka Tambah wajah dan daftarkan dirimu dulu.")
        return

    st.caption("Satu orang di depan kamera. Jepret foto baru, lalu tekan Kenali wajah.")
    with st.form("pencarian"):
        foto = st.camera_input("Foto untuk dikenali")
        submitted = st.form_submit_button("Kenali wajah")
    if not submitted:
        return
    if foto is None:
        st.warning("Ambil foto dahulu.")
        return

    try:
        with st.spinner("Mendeteksi wajah dan membandingkan referensi..."):
            query, foto_jpg = buat_embedding(foto)
            hasil = identifikasi(query, profiles)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        st.error(f"Foto belum bisa dikenali: {error}")
        return

    st.image(foto_jpg, caption="Wajah dari jepretan yang sudah disejajarkan", width=200)
    st.caption(
        f"Skor cosine terbaik: {hasil['skor']:.3f}. "
        "Ini bukan persentase keyakinan."
    )

    if hasil["status"] == "cocok":
        st.success("Wajah cocok dengan profil terdaftar pada ambang demo.")
        tampilkan_profil(hasil["profil"])
    elif hasil["status"] == "belum_yakin":
        st.warning(
            "Belum yakin: dua profil memiliki skor yang terlalu dekat. "
            "Jepret ulang dengan wajah menghadap kamera."
        )
    else:
        st.warning(
            "Tidak dikenal: kecocokan wajah belum cukup. "
            "Tidak menampilkan identitas kandidat."
        )
    st.caption("Pencarian ini tidak menyimpan foto baru atau riwayat pencarian.")


def menu_tambah():
    """Daftarkan satu foto dan metadata menggunakan penyimpanan bersama."""
    with st.form("pendaftaran"):
        nama = st.text_input("Nama profil", max_chars=80)
        keterangan = st.text_area(
            "Keterangan, misalnya kelas atau peran", max_chars=300
        )
        foto = st.camera_input("Foto untuk pendaftaran")
        izin = st.checkbox(
            "Ini wajah saya, atau saya sudah mendapat izin pemilik wajah "
            "untuk menyimpannya."
        )
        submitted = st.form_submit_button("Simpan wajah")
    if not submitted:
        return
    if not nama.strip() or foto is None or not izin:
        st.warning("Isi nama, ambil foto, dan pastikan izin penyimpanan sudah dicentang.")
        return
    try:
        with st.spinner("Menyiapkan wajah dan menyimpan profil..."):
            embedding, foto_jpg = buat_embedding(foto)
            profile = simpan_profil(
                DATA, nama, keterangan, embedding, foto_jpg
            )
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        st.error(f"Belum berhasil menyimpan: {error}")
        return
    st.success(f"Profil {profile['nama']} tersimpan. Sekarang buka Kenali wajah.")
    st.image(foto_jpg, caption="Wajah yang disimpan", width=200)


def menu_daftar():
    """Daftar profil dan penghapusan dengan konfirmasi eksplisit."""
    profiles, errors = baca_profil(DATA)
    for error in errors:
        st.warning(f"File profil bermasalah, tidak ditimpa: {error}")
    if not profiles:
        st.info("Belum ada profil yang bisa ditampilkan.")
        return
    by_id = {p["id"]: p for p in profiles}
    selected = st.selectbox(
        "Pilih profil", list(by_id), format_func=lambda uid: by_id[uid]["nama"]
    )
    tampilkan_profil(by_id[selected])
    st.caption(f"Jumlah profil: {len(profiles)}")
    confirm = st.checkbox(
        "Hapus foto dan embedding profil ini secara permanen.",
        key=f"hapus_{selected}",
    )
    if st.button("Hapus profil", disabled=not confirm):
        try:
            hapus_profil(DATA, selected)
        except OSError as error:
            st.error(f"Penghapusan belum selesai: {error}")
            return
        st.session_state["notice"] = (
            "Foto dan profil dihapus langsung, tidak masuk Recycle Bin."
        )
        st.rerun()


def main():
    """Titik masuk antarmuka dengan tiga menu."""
    st.set_page_config(page_title="Face Lab - Kenali wajah", layout="centered")
    st.title("Face Lab · Kenali wajah")
    notice = st.session_state.pop("notice", None)
    if notice:
        st.success(notice)
    st.caption(
        "Jepret wajah untuk menampilkan profil yang cocok. "
        "Tidak menyimpan riwayat pencarian."
    )
    st.warning(
        "Demo lokal tanpa liveness/anti-spoofing. Foto atau video bisa menipu "
        "sistem. Data profil disimpan tanpa enkripsi."
    )
    menu = st.radio(
        "Menu", ["Kenali wajah", "Tambah wajah", "Daftar wajah"], horizontal=True
    )
    if menu == "Kenali wajah":
        menu_kenali()
    elif menu == "Tambah wajah":
        menu_tambah()
    else:
        menu_daftar()
