# Deklarasi Penggunaan AI

| Kolom | Isi |
|---|---|
| Alat | Claude Opus 5.5 (`claude-opus-5-5`) lewat Claude Code di VS Code |
| Tujuan | Mengecek kesesuaian foto dengan ketentuan, memilih implementasi LaMa, menulis kerangka kode dan dokumen awal |
| Prompt utama | "aku ada tugas baru di image_inpainting ada briefnya dan ak dah ambil fotonya, dah pas blom itu ya fotonya" |
| Bagian dari AI | `inpainting/` (semua modul), `inpaint.py`, `run_all.py`, `scripts/`, `notebook_inpainting.ipynb`, draf awal `HIPOTESIS.md`, `LOGBOOK.md`, `README.md`, draf slide |
| Tidak memakai AI | Foto data, analisis kasus gagal, perbandingan hipotesis vs hasil |
| Yang saya ubah | Menyiapkan notebook: kode yang awalnya terpisah di beberapa file .py disatukan menjadi satu notebook (penyatuannya dibantu AI). |

## Contoh saran AI yang salah atau kurang tepat

| No | Masalah | Cara ketahuan | Perbaikan |
|---|---|---|---|
| 1 | Draf pertama patch-based memakai *data term* Criminisi yang menghitung gradien dari citra asli, padahal piksel di area mask masih berisi isi aslinya. Urutan pengisian jadi "mengintip" ground truth | Ditemukan saat membaca ulang kode sebelum dijalankan: gradien dihitung dari `img`, bukan dari citra yang area mask-nya sudah dikosongkan | Data term dibuang (versi sederhana, prioritas hanya dari confidence). Area mask dikosongkan (`work[hole] = 0`) sebelum pencarian, dan LaMa menerima citra yang area mask-nya sudah dinolkan |
