# Logbook – Tugas CPMK 4 (Image Inpainting)

| Tanggal | Yang dicoba | Hasil singkat | Keputusan berikutnya |
|---|---|---|---|
| 14 Des 2026 | Mengambil foto di sekitar kampus dan lab (siang dan malam) | 16 foto asli POCO X7 Pro, 3072×4096, EXIF lengkap | Cek kesesuaian dengan ketentuan |
| 16 Des 2026 | Menghitung penugasan NRP 5054241022 | D1 = 2 → Track I; D2 = 2 → patch-based sendiri; D3 = 0 → mask persegi 10/25/40% | Metode: Telea, LaMa, patch-based |
| 16 Des 2026 | Mengecek foto terhadap ketentuan | Tekstur (paving, keyboard) dan garis (panel, keramik) sudah ada. Frame NRP belum ada. Foto kartu nama (202521) tidak dipakai karena berisi data pribadi orang lain | Ambil frame NRP untuk tiap foto |
| 16 Des 2026 | Memilih implementasi LaMa | Repo resmi LaMa butuh banyak dependensi lama. Dipilih bobot big-lama versi TorchScript yang bisa dimuat langsung dengan `torch.jit.load`, tanpa package tambahan | Skrip unduh `scripts/download_weights.py` + checksum |
| 16 Des 2026 | Menyusun repo: modul `inpainting/` (mask, metode, metrik), `inpaint.py` untuk demo | Telea, LaMa, dan patch-based berjalan | Uji coba pipeline |
| 16 Des 2026 | Uji coba pipeline pada gambar contoh `ext_coffee` dan `ext_brick` (bukan data sendiri) | Piksel di luar mask tidak berubah. Waktu: Telea 0,03–0,1 s, LaMa 0,14–0,22 s (GPU), patch-based 8–71 s | Tulis hipotesis sebelum eksperimen pada foto sendiri |
| 16 Des 2026 | Menulis `HIPOTESIS.md` | 6 hipotesis + pengelompokan foto berdasarkan isi area mask | Commit hipotesis, lalu buat `run_all.py` |
| 19 Des 2026 | Menambah 10 foto dari kos beserta frame NRP, lalu menamai ulang semua foto dengan nomor | 25 foto: 01–10 punya frame NRP, 11–25 (kampus) belum. Frame NRP 08 gelap dan buram | Foto ulang frame 08, lengkapi frame NRP foto kampus, commit hipotesis |
| 19 Des 2026 | Commit `HIPOTESIS.md` sebelum eksperimen | Commit e7eef49 pukul 12.44 | Buat `run_all.py` |
| 19 Des 2026 | Membuat `run_all.py` dan mengujinya pada foto 01 dan 02 | Berjalan, piksel di luar mask tidak berubah, sekitar 3 menit per foto | Jalankan semua foto |
| 19 Des 2026 | Hasil LaMa di foto 01 berkabut kebiruan. Cara pemanggilan dibandingkan dengan implementasi referensi (simple-lama) | Selisih hanya pembulatan (maksimal 1 level), jadi bukan salah pemanggilan | Jadikan kandidat kasus gagal |
| 19 Des 2026 | Eksperimen penuh: 25 foto × 3 rasio × 3 metode, ditambah ablation `patch_size` 5/9/15/21 | 300 percobaan dalam 67 menit. LPIPS mask rata-rata (10/25/40%): LaMa 0,24/0,34/0,38, patch-based 0,43/0,49/0,51, Telea 0,64/0,66/0,68. Ablation: patch 15 paling baik (LPIPS 0,478, 10,3 s) | Buat kuesioner, pakai patch 15 saat demo |
| 19 Des 2026 | Menyiapkan kuesioner: 10 soal, 2 foto acak per kelompok (seed 0), posisi A/B/C diacak. Google Form dibuat dengan Apps Script | Form mulai disebar, jawaban pertama masuk pukul 14.31 | Kumpulkan minimal 5 responden |
| 22 Des 2026 | Mengunduh jawaban kuesioner (.xlsx) dan menghitung suara | 17 responden (19–21 Des), 170 suara: LaMa 147, Telea 13, patch-based 10. Pilihan terbanyak sama dengan metode terbaik menurut LPIPS di 10 dari 10 soal, menurut PSNR dan SSIM di 8 dari 10 | Masukkan ke presentasi |
| 22 Des 2026 | Menyusun presentasi di template IF dari tabel dan gambar di `results/` | Draf 15 slide jadi | Tulis analisis kasus gagal dan hipotesis vs hasil, rekam video |
| 22 Des 2026 | Menyatukan seluruh kode ke `notebook_inpainting.ipynb` (baca data, Telea, LaMa, patch-based, metrik, demo satu foto, hasil) | Hasil ketiga metode di notebook identik dengan modul `inpainting/` (selisih piksel 0) | File `.py` tetap dipakai untuk `run_all.py` dan `inpaint.py` |
| 22 Des 2026 | Menyiapkan live demo: menambah opsi `--metrics` dan `--invert-mask` di `inpaint.py`, peringatan kalau mask lebih dari 60% citra | Foto 12, mask 25%, patch 15: LPIPS mask Telea 0,980, LaMa 0,196, patch-based 0,626; patch-based 12 detik. Mask terbalik + `--invert-mask` memberi hasil yang sama | Latihan demo dengan foto dan mask baru |
| 23 Des 2026 | Melengkapi slide: grafik PSNR, SSIM, dan LPIPS terhadap luas mask (slide 8), interpretasi ablation, hipotesis vs hasil, tiga kasus gagal, deklarasi AI; ekspor ulang PDF | Presentasi 16 slide | Rekam video, kumpulkan di myITS Classroom |
