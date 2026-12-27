"""Uji kamera browser tanpa menyimpan atau mengenali foto."""

import streamlit as st


def main():
    # Mengatur judul tab browser dan lebar halaman.
    st.set_page_config(page_title="Face Lab - Uji kamera", layout="centered")

    # Menampilkan judul dan keterangan di halaman.
    st.title("Face Lab · Uji kamera")
    st.caption("Tahap 1: buka kamera, jepret foto, lalu lihat hasilnya.")
    st.caption("Foto belum disimpan oleh program ke file dan belum dikenali.")

    # Browser meminta izin kamera. Sebelum dijepret, nilai foto adalah None.
    # Setelah dijepret, foto berisi objek file gambar, bukan nama orang.
    foto = st.camera_input("Ambil foto wajah")

    # "is None" mengecek apakah belum ada foto hasil jepretan.
    if foto is None:
        st.info("Izinkan kamera di browser, lalu ambil satu foto.")
    else:
        # Blok ini berjalan ketika foto sudah tersedia.
        st.success("Foto berhasil diterima. Kamera dan alur jepretan sudah bekerja.")
        st.image(foto, caption="Hasil jepretan", width="stretch")

if __name__ == "__main__":
    main()
