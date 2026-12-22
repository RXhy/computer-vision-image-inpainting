"""Bahan penilaian subyektif: gambar soal dengan urutan metode diacak, lalu penghitungan suara.

  python scripts/survei.py buat      # results/survei/soal_01.jpg ... + kunci.csv (jalankan setelah run_all.py)
  python scripts/survei.py hitung jawaban.csv      # atau .xlsx unduhan Google Form

Tiap soal menampilkan hasil tiga metode berlabel A, B, C tanpa nama metode. Kunci jangan dibagikan ke responden.
File jawaban = unduhan Google Form (.csv atau .xlsx): satu baris per responden. Kolom soal harus memuat "Soal 1",
"Soal 2", dst., dan isinya diawali huruf A, B, atau C.

Keluaran hitung: hasil_suara.csv (suara per soal), komparasi_metrik.csv (pilihan responden vs metode terbaik menurut
PSNR, SSIM, dan LPIPS di soal yang sama), dan grafik_suara.png.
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
    path = Path(path)
    jawab = pd.read_excel(path, dtype=str) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path, dtype=str)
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
    komparasi(df)
    grafik(df, len(jawab))


def komparasi(df):
    """Metode pilihan terbanyak di tiap soal dibandingkan dengan metode terbaik menurut metrik (mask yang sama)."""
    met = pd.read_csv(ROOT / "results" / "metrik_per_foto.csv", dtype={"foto": str}, keep_default_na=False)
    met = met[report.is_main(met) & (met["rasio"] == RATIO)].set_index(["foto", "metode"])
    rows = []
    for _, r in df.iterrows():
        suara = r[list(report.METHODS)]
        top = suara[suara == suara.max()].index.tolist()
        row = {"soal": r["soal"], "foto": r["foto"], "kelompok": r["kelompok"],
               "pilihan_responden": "/".join(top) if len(top) > 1 else top[0]}
        for k, fn in (("psnr_mask", "idxmax"), ("ssim_mask", "idxmax"), ("lpips_mask", "idxmin")):
            best = getattr(met.loc[r["foto"]][k], fn)()
            row[f"terbaik_{k.split('_')[0]}"] = best
            row[f"sama_{k.split('_')[0]}"] = best in top
        rows.append(row)
    k = pd.DataFrame(rows)
    k.to_csv(OUT / "komparasi_metrik.csv", index=False)
    print()
    print(k.to_string(index=False))
    for m in ("psnr", "ssim", "lpips"):
        print(f"pilihan terbanyak = terbaik menurut {m.upper():5s}: {int(k[f'sama_{m}'].sum())} dari {len(k)} soal")


def grafik(df, n):
    """Bar bertumpuk: bagian suara tiap metode di tiap soal, plus total."""
    ms = list(report.METHODS)
    tot = df[ms].sum()
    labels = ["Total"] + [f"Soal {r.soal} · foto {r.foto} ({r.kelompok.lower()})" for r in df.itertuples()]
    share = np.vstack([tot.values / tot.sum()] + [df.loc[i, ms].values / df.loc[i, ms].sum() for i in df.index]).astype(float)
    fig, ax = report.plt.subplots(figsize=(9, 0.42 * len(labels) + 1.3), layout="constrained")
    y = np.arange(len(labels))[::-1]
    left = np.zeros(len(labels))
    for j, m in enumerate(ms):
        ax.barh(y, share[:, j], left=left, height=0.62, color=report.COLOR[m], label=report.LABEL[m],
                edgecolor="white", linewidth=2)
        for yi, l, v in zip(y, left, share[:, j]):
            if v >= 0.09:
                ax.text(l + v / 2, yi, f"{v:.0%}", ha="center", va="center", fontsize=8.5, color="white",
                        fontweight="bold")
        left += share[:, j]
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    report.legend(fig, ax)
    fig.suptitle(f"Pilihan hasil paling realistis ({n} responden, mask 25%)", x=0.01, ha="left", fontsize=11)
    report.save(fig, OUT / "grafik_suara.png")


if __name__ == "__main__":
    if sys.argv[1:] == ["buat"]:
        buat()
    elif len(sys.argv) == 3 and sys.argv[1] == "hitung":
        hitung(sys.argv[2])
    else:
        sys.exit(__doc__)
