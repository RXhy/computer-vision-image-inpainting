# Hipotesis

Ditulis 16 Desember 2026 (daftar foto diperbarui 19 Desember 2026), **sebelum** eksperimen pada foto sendiri dijalankan. Sampai tanggal ini yang sudah
dijalankan hanya uji coba pipeline pada dua gambar contoh scikit-image (`ext_coffee`, `ext_brick`) untuk
memastikan kode berjalan. Hasil eksperimen akan dibandingkan dengan hipotesis ini di bagian akhir laporan,
tanpa mengubah isi file ini.

**Penugasan (NRP 5054241022):** Track I. Telea vs. LaMa vs. patch-based buatan sendiri, mask persegi di tengah
foto dengan luas 10%, 25%, 40%. Semua metode bekerja di ukuran 512 piksel (sisi terpanjang).

## Pengelompokan foto

Dari pratinjau posisi mask, isi area yang dihapus bisa dikelompokkan menjadi:

| Kelompok | Foto | Isi area yang dihapus |
|---|---|---|
| Tekstur berulang | 01, 12, 18, 20, 24 | kain bermotif, paving, tuts keyboard, kisi casing PC |
| Garis dan tepi bidang | 08, 13, 14, 22, 25 | teralis jendela, nat keramik, garis panel dinding, tepi kusen |
| Objek utama tertutup | 04, 05, 06, 07, 10, 11, 16, 19 | hiasan gembok, kompas, dan buku, botol, bangku, kaleng, isi casing PC |
| Teks | 15, 23 | huruf papan nama lab |
| Bidang polos | 02, 03, 09, 17, 21 | dinding putih atau biru, dengan sebagian saklar, panel listrik, atau termos |

## H1. Peringkat umum

LaMa akan menjadi metode terbaik di hampir semua foto dan rasio mask, terutama menurut LPIPS. Urutan menurut
LPIPS: LaMa < patch-based < Telea.

*Alasan:* Telea hanya meneruskan warna dari tepi ke dalam (fast marching + rata-rata berbobot), sehingga area
besar menjadi kabur. Patch-based bisa menyalin tekstur asli, tetapi tidak memahami struktur keseluruhan. LaMa
memakai fast Fourier convolution dengan receptive field selebar citra dan dilatih dengan mask besar.

## H2. Pengaruh luas mask

Semua metode turun saat mask membesar dari 10% ke 40%, tetapi Telea turun paling tajam dan LaMa paling stabil.
Pada 40%, hasil Telea akan berupa pola kabur berbentuk "X" karena empat sisi mask merambat ke tengah.

## H3. PSNR tidak selalu sejalan dengan LPIPS

Pada mask 25% dan 40%, Telea bisa menyamai atau mengalahkan patch-based menurut PSNR walaupun secara visual lebih
buruk. Hasil kabur mendekati rata-rata warna sehingga error kuadratnya kecil, sedangkan patch-based menyalin
tekstur yang tajam tapi posisinya tidak tepat, sehingga dihukum dua kali oleh PSNR. LPIPS dan penilaian responden
akan lebih memihak patch-based.

## H4. Tergantung isi area yang hilang

- **Tekstur berulang:** patch-based paling mendekati LaMa di kelompok ini, karena patch yang cocok tersedia di
  sekitar mask.
- **Garis dan tepi:** LaMa meneruskan garis panel dan nat keramik dengan lurus. Patch-based membuat garis patah
  atau bergeser, karena urutan pengisian hanya berdasarkan confidence, tanpa memperhitungkan arah garis.
- **Objek utama tertutup:** tidak ada metode yang bisa mengembalikan objek aslinya. LaMa akan mengisi dengan
  latar yang masuk akal (meja atau dinding), sehingga metriknya rendah walaupun hasilnya tampak wajar.
- **Teks:** semua metode gagal membentuk huruf. LaMa paling mungkin menghapus huruf dan mengisi dengan warna biru
  papan nama.
- **Bidang polos:** ketiganya bagus pada 10%, selisihnya kecil.

## H5. Waktu proses

Di laptop (RTX 3050 6 GB), Telea < 0,1 detik, LaMa sekitar 0,2 detik di GPU, dan patch-based paling lambat
(puluhan detik) serta makin lama hampir sebanding dengan luas mask, karena setiap iterasi mencari ke seluruh
citra.

## H6. Ablation: ukuran patch (5, 9, 15, 21 piksel)

Patch 5 akan menghasilkan tekstur berbintik dan pengulangan kecil. Patch 21 menghasilkan blok yang terlihat
jelas dan garis yang meloncat. Nilai terbaik ada di tengah, sekitar 9–15 piksel. Pada tekstur besar seperti
paving, patch yang lebih besar lebih menguntungkan.
