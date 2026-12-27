"""Pendaftaran terpisah dengan komponen UI yang sama dengan aplikasi utama."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from face_lab.ui import menu_daftar, menu_tambah


def main():
    st.set_page_config(page_title="Face Lab - Daftar wajah", layout="centered")
    st.title("Face Lab · Daftar wajah")
    notice = st.session_state.pop("notice", None)
    if notice:
        st.success(notice)
    st.info(
        "Foto dan embedding disimpan lokal tanpa enkripsi. "
        "Gunakan wajah sendiri atau yang sudah memberi izin."
    )
    menu = st.radio("Menu", ["Tambah wajah", "Daftar wajah"], horizontal=True)
    if menu == "Tambah wajah":
        menu_tambah()
    else:
        menu_daftar()


if __name__ == "__main__":
    main()
