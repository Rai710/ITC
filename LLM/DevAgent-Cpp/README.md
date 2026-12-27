# DevAgent C++

> ITC LLM/agentic AI portfolio project. Source, tests, and a curated textual C++ knowledge base only. No actual API credentials, .env files, or user data are included.

Asisten belajar C++17 untuk Windows. Python memanggil dua alat lokal. Analyzer memeriksa sintaks lewat `g++`, sementara pencarian dokumentasi mengambil bagian relevan dari [dokumen C++](data/cpp_knowledge.txt). Gemini memilih alat dan menyusun jawaban dari hasilnya.

## Cek file lewat jendela DevAgent

Klik dua kali **Buka DevAgent.cmd** dari folder proyek, lalu klik **Pilih file C++**. Pilih file lo atau salah satu [file contoh](cpp). Hasil cek sintaks langsung muncul di jendela. Untuk mendapat penjelasan AI, klik **Jelaskan dengan Gemini** dan masukkan key di dialog yang menyamarkan input.

## Jalankan agent dan masukkan API key

1. Buat key di [Google AI Studio](https://aistudio.google.com/apikey). Kalau ingin tetap gratis, pilih proyek **Free Tier** dengan billing yang belum diaktifkan.
2. Buka PowerShell sendiri, masuk ke folder proyek, lalu jalankan mode agent.

   ```powershell
   cd LLM/DevAgent-Cpp
   python main.py --agent
   ```

3. Tempel key saat muncul prompt **Gemini API key (input disembunyikan)**, lalu tekan Enter. Terminal tidak menampilkan key yang lo ketik. Program tidak menulisnya ke file atau log. Tutup program setelah selesai. Simpan key di password manager kalau perlu digunakan lagi.

Program juga bisa membaca `GEMINI_API_KEY` jika variabel itu sudah disetel di sesi PowerShell. Masukkan key sendiri. Hindari menempelkannya ke chat, file kode, atau argumen command. Key hanya dipakai di header autentikasi HTTPS ke Google. Gemini menerima pertanyaan dan hasil tool yang dipakai untuk menyusun jawaban. [Format API Gemini](https://aistudio.google.com/docs/openai#function-calling)

## Cek akses Gemini

Kalau agent lama menunggu atau muncul error, jalankan `python main.py --check-api`. Program meminta key lewat prompt tersembunyi, lalu mengecek akses model dan meminta satu jawaban pendek. Baris terakhir menunjukkan tahap yang berhasil atau pesan error yang diterima. Sapaan singkat seperti `hai` dijawab langsung oleh Python, jadi pakai pertanyaan C++ atau perintah ini untuk memastikan koneksi Gemini.

## Pakai GroqCloud Free dari CLI

Pakai key dari [Groq Console](https://console.groq.com/keys) dan pastikan akun GroqCloud lo berada di paket **Free**. DevAgent memakai `openai/gpt-oss-20b` untuk dua tool yang sama. Ketika batas gratis tercapai, DevAgent menampilkan pesan `429`. [Batas GroqCloud](https://console.groq.com/docs/rate-limits)

```powershell
python main.py --agent --provider groq
```

Tempel key saat prompt tersembunyi muncul. Lo juga bisa memakai `GROQ_API_KEY` jika sudah disetel di terminal. Untuk mengecek akses dan respons terlebih dahulu, jalankan `python main.py --check-api --provider groq`.

## Pindah ke OpenRouter Free dari CLI

Selain Gemini sebagai bawaan, DevAgent bisa memakai key dari [OpenRouter](https://openrouter.ai/keys). Gunakan perintah ini dan tempel key saat prompt tersembunyi muncul.

```powershell
python main.py --agent --provider openrouter
```

`openrouter/free` memilih model gratis yang tersedia dan cocok dengan pemanggilan tool. Model yang melayani permintaan ditampilkan di log. Untuk memilih sendiri, ambil ID model dengan akhiran `:free` yang mendukung tool calling. DevAgent membatasi harga input, output, dan request ke nol. [Dokumentasi Free Router](https://openrouter.ai/docs/guides/routing/routers/free-router) · [Daftar model gratis](https://openrouter.ai/collections/free-models)

```powershell
python main.py --agent --provider openrouter --model 'google/gemma-4-26b-a4b-it:free'
```

Ketik `cek file` di prompt seperti biasa. Untuk mengecek key dan satu respons, jalankan `python main.py --check-api --provider openrouter`. Kuota gratis OpenRouter dibagi oleh model gratis di akun; jika mendapat `429`, cek jatah akun atau tunggu batasnya reset. [Batas OpenRouter](https://openrouter.ai/docs/api_reference/limits)

## Coba tiga alur

Di `Tanya C++>`, ketik `cek file` untuk membuka pemilih file. Kalau lokasinya sudah diketahui, ketik `cek file .\cpp\kurang_titik_koma.cpp`. Agent membaca isi file yang dipilih, memakainya sebagai konteks untuk Gemini, dan dapat menjalankan pemeriksaan lokal lewat analyzer. Lo bisa lanjut bertanya di sesi yang sama.

| Skenario | Pertanyaan yang bisa lo masukkan | Urutan tool yang diharapkan |
|---|---|---|
| RAG | Apa beda array dan `std::vector`? | `search_documentation` |
| Analyzer | Cek sintaks saja untuk `int main() { return 0; }` | `analyze_code` |
| Gabungan | Periksa kode `int main() { int nilai = 90 return nilai; }`, jelaskan berdasarkan dokumentasi, dan perbaiki. | `analyze_code` → `search_documentation` |

Untuk kode panjang, pakai file. Ganti `contoh.cpp` dengan path file milik lo.

```powershell
python main.py --agent --file '.\contoh.cpp' 'Cek sintaks, jelaskan penyebab error, dan validasi ulang perbaikannya.'
```

Mode `python main.py` tetap tersedia untuk mencari dokumentasi lokal. `python analyzer.py .\contoh.cpp` bisa dipakai untuk melihat diagnostik langsung dari compiler.

## Ikuti alurnya dari kode

1. `main.py` membaca pertanyaan dan menyiapkan akses Gemini.
2. `agent.py` menjalankan `run_agent()`. Tiap putaran, model dapat memberi jawaban atau meminta tool. Log menampilkan nomor putaran, nama tool, dan status tanpa mencetak key.
3. `tools.py` memeriksa nama dan argumen, lalu memanggil fungsi di `rag.py` atau `analyzer.py`.
4. `agent.py` menyisipkan hasil tool ke pesan berikutnya. Riwayat percakapan yang selesai disimpan di memori sesi. Maksimal lima panggilan model untuk satu pertanyaan, termasuk percobaan ulang. Jika Gemini mengembalikan `503`, agent dapat mencoba ulang hingga dua kali dengan jeda 1 dan 2 detik. Jika Gemini mengembalikan `429`, agent menghentikan pertanyaan itu dan menampilkan pesan kuota.

Uji lokal tanpa API key dengan `python -B -m unittest -v`. Tes agent memakai respons model simulasi dengan pencarian dan compiler sungguhan, sehingga urutan tool dan hasilnya bisa diperiksa terpisah dari kualitas jawaban Gemini.
