"""Bahan penilaian subyektif: gambar soal dengan urutan metode diacak, lalu penghitungan suara.

  python scripts/survei.py buat      # results/survei/soal_01.jpg ... + kunci.csv (jalankan setelah run_all.py)
  python scripts/survei.py hitung jawaban.csv

Tiap soal menampilkan hasil tiga metode berlabel A, B, C tanpa nama metode. Kunci jangan dibagikan ke responden.
jawaban.csv = unduhan Google Form: satu baris per responden. Kolom soal harus memuat "Soal 1", "Soal 2", dst.,
dan isinya diawali huruf A, B, atau C.
"""
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from inpainting import report  # noqa: E402
from inpainting.methods import DEFAULTS  # noqa: E402

SEED = 0
RATIO = 0.25
PER_GROUP = 2
OUT = ROOT / "results" / "survei"


def buat():
    rng = random.Random(SEED)
    # foto dipilih acak, 2 per kelompok, supaya tidak memihak metode tertentu
    fotos = [f for fs in report.GROUPS.values() for f in sorted(rng.sample(fs.split(), PER_GROUP))]
    rng.shuffle(fotos)
    OUT.mkdir(parents=True, exist_ok=True)
    kunci = []
    for no, foto in enumerate(fotos, 1):
        urut = list(report.METHODS)
        rng.shuffle(urut)
        fig, axes = report.plt.subplots(1, 3, figsize=(12, 5.6), layout="constrained")
        for ax, huruf, m in zip(axes, "ABC", urut):
            path = report.result_path(ROOT / "results", foto, RATIO, m, DEFAULTS[m])
            report.draw(ax, np.asarray(Image.open(path)))
            ax.set_title(huruf, loc="center", fontsize=20)
        fig.suptitle(f"Soal {no}", fontsize=14)
        report.save(fig, OUT / f"soal_{no:02d}.jpg", 110)
        kunci.append({"soal": no, "foto": foto, "kelompok": report.GROUP_OF[foto], **dict(zip("ABC", urut))})
    pd.DataFrame(kunci).to_csv(OUT / "kunci.csv", index=False)
    print(f"{len(fotos)} soal disimpan di {OUT}")


def hitung(path):
    kunci = pd.read_csv(OUT / "kunci.csv", dtype={"foto": str}).set_index("soal")
    jawab = pd.read_csv(path, dtype=str)
    rows = []
    for no, k in kunci.iterrows():
        kol = [c for c in jawab.columns if re.search(rf"soal\s*0*{no}\b", c, re.I)]
        if len(kol) != 1:
            sys.exit(f"kolom untuk Soal {no} ditemukan {len(kol)} buah, seharusnya 1")
        huruf = jawab[kol[0]].dropna().str.strip().str[:1].str.upper()
        if not huruf.isin(list("ABC")).all():
            sys.exit(f"jawaban Soal {no} harus diawali A, B, atau C")
        suara = huruf.map(k[["A", "B", "C"]]).value_counts()
        rows.append({"soal": no, "foto": k["foto"], "kelompok": k["kelompok"],
                     **{m: int(suara.get(m, 0)) for m in report.METHODS}})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "hasil_suara.csv", index=False)
    total = df[list(report.METHODS)].sum()
    print(df.to_string(index=False))
    print(f"\n{len(jawab)} responden, {total.sum()} suara")
    for m in report.METHODS:
        print(f"{report.LABEL[m]:12s} {total[m]:4d} suara ({total[m] / total.sum():.0%})")


if __name__ == "__main__":
    if sys.argv[1:] == ["buat"]:
        buat()
    elif len(sys.argv) == 3 and sys.argv[1] == "hitung":
        hitung(sys.argv[2])
    else:
        sys.exit(__doc__)
