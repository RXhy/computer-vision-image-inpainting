# Image Inpainting – Tugas CPMK 4 Visi Komputer

Royan Harits Yustanto · NRP 5054241022 · EA234503 Visi Komputer

## Penugasan dari NRP

| Digit | Nilai | Aturan | Hasil |
|---|---|---|---|
| D1 | 2 | genap | Track I: Inpainting. Telea (klasik) dan LaMa (deep learning) |
| D2 | 2 | 2 mod 3 = 2 | Metode ketiga: inpainting patch-based buatan sendiri (SSD + isi dari tepi ke dalam) |
| D3 | 0 | 0 mod 3 = 0 | Variasi: mask persegi dengan luas 10%, 25%, 40% |

## Isi repo

```
data/raw/                 foto asli dari HP (EXIF utuh), 01.jpg sampai 25.jpg
data/raw/nrp/             frame NRP, 01_nrp.jpg pasangan dari 01.jpg (tersedia untuk 01–10)
inpainting/
  io_utils.py             baca foto (ikut orientasi EXIF) dan kecilkan ke ukuran kerja 512 px
  masks.py                mask persegi 10/25/40%
  patch_based.py          metode patch-based buatan sendiri
  methods.py              Telea, LaMa, patch-based dengan antarmuka yang sama
  metrics.py              PSNR, SSIM, LPIPS di wilayah mask dan seluruh citra
  report.py               tabel ringkasan, grid, dan grafik
run_all.py                jalankan semua eksperimen dan buat ulang isi results/
notebook_inpainting.ipynb seluruh kode dalam satu notebook, lengkap dengan output
results/                  tabel (CSV) dan gambar hasil eksperimen
results/survei/           soal kuesioner, kunci, dan hasil suara
inpaint.py                jalankan inpainting satu citra (untuk live demo)
scripts/download_weights.py   unduh bobot LaMa
scripts/survei.py         buat soal kuesioner dan hitung suara
HIPOTESIS.md  LOGBOOK.md  AI_DECLARATION.md
```

## Menjalankan

```
pip install -r requirements.txt
python scripts/download_weights.py
python run_all.py
python inpaint.py --image data/raw/12.jpg --ratio 0.25
python inpaint.py --image foto.jpg --mask mask.png --method patch --patch-size 15
python inpaint.py --image foto.jpg --mask mask.png --metrics
```

`run_all.py` memproses semua foto di `data/raw/` dan menyimpan hasilnya di `results/`. Percobaan yang sudah selesai
dilewati kalau dijalankan lagi; pakai `--force` untuk menghitung dari awal, atau `--only 01 12` untuk sebagian foto.
Dengan 25 foto, dari awal butuh lebih dari satu jam karena metode patch-based berjalan di CPU.

`inpaint.py` memproses satu citra dan menyimpan hasilnya di `demo_out/`. Mask: putih = area yang dihapus;
kalau mask yang dipakai hitam = area yang dihapus, tambahkan `--invert-mask`. `--metrics` mencetak PSNR, SSIM,
dan LPIPS terhadap citra input dan menyimpannya di `demo_out/metrik.txt`.

`notebook_inpainting.ipynb` berisi kode yang sama dengan folder `inpainting/` dalam satu file: baca foto dan mask,
Telea, LaMa, patch-based, metrik, demo satu foto, lalu tabel dan gambar dari `results/`. Untuk mencoba foto atau
mask lain, ubah `FOTO`, `MASK`, `RATIO`, `RADIUS`, dan `PATCH_SIZE` di bagian demo lalu jalankan dari atas. Ada sel
yang membandingkan hasil notebook dengan modul `inpainting/`; selisihnya 0. Bagian hasil hanya membaca isi
`results/`, jadi jalankan `run_all.py` dulu kalau folder itu kosong. Membuka notebook butuh Jupyter atau VS Code.

Eksperimen dijalankan di laptop dengan CPU Ryzen 7 8845HS dan GPU RTX 3050 6 GB. LaMa berjalan di GPU, Telea dan
patch-based di CPU.

## Penilaian subyektif

```
python scripts/survei.py buat
python scripts/survei.py hitung "results/survei/Mana gambar yang paling realistis_ (Responses).xlsx"
```

`buat` memilih 2 foto acak dari tiap kelompok (seed 0) dan menyimpan 10 gambar soal berisi hasil ketiga metode
pada mask 25%. Posisi A/B/C diacak per soal dan kuncinya ada di `kunci.csv`. Soal dibagikan lewat Google Form.
`hitung` membaca unduhan jawaban (.xlsx atau .csv), lalu menyimpan jumlah suara per soal, perbandingan pilihan
responden dengan metode terbaik menurut PSNR, SSIM, dan LPIPS, serta grafiknya.

## Ringkasan hasil

Rata-rata 25 foto, dihitung di wilayah mask. Tabel lengkap ada di `results/`.

| Mask | Metode | PSNR (dB) | SSIM | LPIPS | Waktu (s) |
|---|---|---|---|---|---|
| 10% | Telea | 16,58 | 0,496 | 0,639 | 0,03 |
| 10% | LaMa | 21,93 | 0,601 | 0,238 | 0,14 |
| 10% | Patch-based | 17,10 | 0,471 | 0,427 | 10,4 |
| 25% | Telea | 15,46 | 0,517 | 0,663 | 0,06 |
| 25% | LaMa | 18,70 | 0,581 | 0,344 | 0,15 |
| 25% | Patch-based | 14,92 | 0,451 | 0,491 | 26,8 |
| 40% | Telea | 15,16 | 0,516 | 0,678 | 0,09 |
| 40% | LaMa | 17,36 | 0,551 | 0,385 | 0,15 |
| 40% | Patch-based | 14,17 | 0,441 | 0,510 | 41,7 |

Ablation `patch_size` (mask 25%): LPIPS 0,505 / 0,491 / 0,478 / 0,486 untuk patch 5 / 9 / 15 / 21, dengan waktu
71,2 / 26,8 / 10,3 / 5,9 detik per citra.

Kuesioner: 17 responden, 170 suara. LaMa 147, Telea 13, patch-based 10.

## Izin foto

Semua foto diambil sendiri: 11–25 pada 14 Desember 2026 di kampus ITS, 01–10 pada 19 Desember 2026 di lingkungan
pribadi dengan GPS kamera dimatikan. Tidak ada orang lain yang terlihat di foto. Satu foto yang memuat kartu nama
orang lain tidak dipakai. Responden kuesioner tidak dimintai nama maupun email.
