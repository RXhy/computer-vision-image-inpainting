"""Tabel ringkasan (CSV) dan gambar dari hasil run_all.py. Tidak ada metode inpainting di file ini."""
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from .io_utils import load_image
from .masks import RATIOS, mask_bbox, square_mask
from .methods import DEFAULTS

METHODS = ("telea", "lama", "patch")
LABEL = {"telea": "Telea", "lama": "LaMa", "patch": "Patch-based"}
COLOR = {"telea": "#257de0", "lama": "#f47230", "patch": "#00b894"}
MARK = {"telea": "o", "lama": "s", "patch": "^"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
METRICS = ("psnr_mask", "ssim_mask", "lpips_mask", "psnr_full", "ssim_full", "lpips_full")
ZOOM = 96  # sisi potongan zoom (piksel, di ukuran kerja)

# Pengelompokan foto sesuai HIPOTESIS.md
GROUPS = {
    "Tekstur berulang": "01 12 18 20 24",
    "Garis dan tepi": "08 13 14 22 25",
    "Objek utama": "04 05 06 07 10 11 16 19",
    "Teks": "15 23",
    "Bidang polos": "02 03 09 17 21",
}
GROUP_OF = {f: g for g, fs in GROUPS.items() for f in fs.split()}

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.titlesize": 11,
    "axes.titlelocation": "left", "legend.frameon": False, "xtick.major.size": 0, "ytick.major.size": 0,
})


def result_path(out, foto, ratio, method, params):
    tag = "".join(f"_{k}{v}" for k, v in params.items())
    return out / "inpainted" / foto / f"m{round(ratio * 100)}_{method}{tag}.png"


def is_main(df):
    """Baris eksperimen utama (parameter default), tanpa percobaan ablation."""
    return df["metode"].ne("patch") | df["param"].eq(f"patch_size={DEFAULTS['patch']['patch_size']}")


def patch_sizes(df):
    return df["param"].str.extract(r"patch_size=(\d+)")[0].astype(float)


# ---------- tabel ----------

def tables(df, out, ab_ratio):
    main = df[is_main(df)]
    cols = [*METRICS, "waktu_s"]
    agg = main.groupby(["rasio", "metode"])[cols].agg(["mean", "std"]).round(4)
    agg.columns = ["_".join(c) for c in agg.columns]
    agg.to_csv(out / "ringkasan_metode.csv")
    g = main.groupby(["kelompok", "rasio", "metode"])
    per = g[cols].mean().round(4)
    per.insert(0, "jumlah_foto", g["foto"].nunique())
    per.to_csv(out / "ringkasan_kelompok.csv")

    # berapa foto yang dimenangkan tiap metode, per metrik
    rows = []
    for r in RATIOS:
        for k in METRICS:
            t = main[main["rasio"] == r].pivot(index="foto", columns="metode", values=k)
            best = (t.idxmax(axis=1) if not k.startswith("lpips") else t.idxmin(axis=1)).value_counts()
            rows.append({"rasio": r, "metrik": k, **{m: int(best.get(m, 0)) for m in METHODS}})
    type(df)(rows).to_csv(out / "jumlah_menang.csv", index=False)

    ab = df[(df["metode"] == "patch") & (df["rasio"] == ab_ratio)].assign(patch_size=lambda d: patch_sizes(d).astype(int))
    ab.groupby("patch_size")[cols].mean().round(4).to_csv(out / "ablation_patch_size.csv")
    ab.groupby(["kelompok", "patch_size"])[cols].mean().round(4).to_csv(out / "ablation_per_kelompok.csv")

    # hasil dengan LPIPS terburuk tiap metode: bahan untuk memilih kasus gagal
    worst = main.sort_values("lpips_mask", ascending=False).groupby("metode").head(8)
    worst.sort_values(["metode", "lpips_mask"], ascending=[True, False])[
        ["metode", "foto", "kelompok", "rasio", "psnr_mask", "ssim_mask", "lpips_mask"]
    ].to_csv(out / "lpips_terburuk.csv", index=False)


# ---------- grid gambar ----------

def zoom_box(gt, hole, size=ZOOM):
    """Potongan zoom: jendela yang berpusat di batas mask dengan detail (gradien) terbanyak di foto asli."""
    g = cv2.cvtColor(gt, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    energy = cv2.boxFilter(mag, -1, (size, size), borderType=cv2.BORDER_REFLECT)
    edge = hole & (cv2.erode(hole.astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=0) == 0)
    energy[~edge] = -1
    cy, cx = np.unravel_index(int(np.argmax(energy)), energy.shape)
    h, w = hole.shape
    return int(np.clip(cy - size // 2, 0, h - size)), int(np.clip(cx - size // 2, 0, w - size))


def load_results(out, foto, gt, ratio):
    hole = square_mask(gt.shape, ratio)
    masked = gt.copy()
    masked[hole] = 255
    return hole, [masked] + [np.asarray(Image.open(result_path(out, foto, ratio, m, DEFAULTS[m]))) for m in METHODS] + [gt]


def draw(ax, img):
    ax.imshow(img, interpolation="nearest")
    ax.set(xticks=[], yticks=[])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


TITLES = ["Masukan (dimask)"] + [LABEL[m] for m in METHODS] + ["Acuan (foto asli)"]


def photo_grid(df, path, out):
    """Satu foto: baris mask 10/25/40% + satu baris zoom dari mask 25%."""
    foto, gt = path.stem, load_image(path)
    h, w = gt.shape[:2]
    cw = 2.5
    heights = [cw * h / w] * 3 + [cw]
    fig, axes = plt.subplots(4, 5, figsize=(5 * cw + 0.6, sum(heights) + 1.6), height_ratios=heights,
                             layout="constrained")
    main = df[is_main(df) & (df["foto"] == foto)].set_index(["rasio", "metode"])
    for i, r in enumerate(RATIOS):
        hole, tiles = load_results(out, foto, gt, r)
        for j, im in enumerate(tiles):
            draw(axes[i, j], im)
            if 1 <= j <= 3:
                s = main.loc[(r, METHODS[j - 1])]
                axes[i, j].set_xlabel(f"PSNR {s.psnr_mask:.1f} | SSIM {s.ssim_mask:.2f} | LPIPS {s.lpips_mask:.2f}",
                                      fontsize=8)
        axes[i, 0].set_ylabel(f"Mask {r:.0%}")
        if r == 0.25:
            y, x = zoom_box(gt, hole)
            for j, im in enumerate(tiles):
                axes[i, j].add_patch(Rectangle((x, y), ZOOM, ZOOM, fill=False, ec="#ec4647", lw=1.5))
                draw(axes[3, j], im[y:y + ZOOM, x:x + ZOOM])
            axes[3, 0].set_ylabel("Zoom, mask 25%")
    for ax, t in zip(axes[0], TITLES):
        ax.set_title(t, loc="center")
    fig.suptitle(f"Foto {foto} ({GROUP_OF.get(foto, 'Lainnya')}). Angka dihitung di wilayah mask.", fontsize=11)
    save(fig, out / "gambar" / f"grid_{foto}.jpg", 110)


def ablation_grid(photos, out, ratio, sizes):
    """Contoh visual ablation: satu foto per kelompok."""
    by = {p.stem: p for p in photos}
    pick = [next((f for f in fs.split() if f in by), None) for fs in GROUPS.values()]
    pick = [f for f in pick if f]
    if not pick:
        return
    fig, axes = plt.subplots(len(pick), len(sizes) + 1, figsize=(2.2 * (len(sizes) + 1), 2.35 * len(pick) + 0.3),
                             squeeze=False, layout="constrained")
    for i, f in enumerate(pick):
        gt = load_image(by[f])
        y0, y1, x0, x1 = mask_bbox(square_mask(gt.shape, ratio))
        c = (slice(max(y0 - 16, 0), y1 + 16), slice(max(x0 - 16, 0), x1 + 16))
        for j, s in enumerate(sizes):
            draw(axes[i, j], np.asarray(Image.open(result_path(out, f, ratio, "patch", {"patch_size": s})))[c])
            if i == 0:
                axes[i, j].set_title(f"patch {s}", loc="center")
        draw(axes[i, -1], gt[c])
        axes[i, 0].set_ylabel(f"Foto {f}")
    axes[0, -1].set_title("Acuan", loc="center")
    save(fig, out / "gambar" / "ablation_contoh.jpg", 130)


# ---------- grafik ----------

def save(fig, path, dpi=160):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)


def line(ax, x, y, m):
    ax.plot(x, y, color=COLOR[m], lw=2, marker=MARK[m], ms=8, mec="white", mew=1.5, label=LABEL[m],
            solid_capstyle="round")


def legend(fig, ax):
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper right", ncols=3)


def chart_ratio(df, out):
    mean = df[is_main(df)].groupby(["metode", "rasio"])[list(METRICS)].mean()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    for ax, (k, t) in zip(axes, [("psnr_mask", "PSNR (dB), makin tinggi makin baik"),
                                 ("ssim_mask", "SSIM, makin tinggi makin baik"),
                                 ("lpips_mask", "LPIPS, makin rendah makin baik")]):
        for m in METHODS:
            s = mean.loc[m][k]
            line(ax, s.index * 100, s.values, m)
        ax.set_title(t)
        ax.set_xticks([10, 25, 40], ["10%", "25%", "40%"])
        ax.set_xlabel("Luas mask")
        ax.margins(x=0.1, y=0.15)
    legend(fig, axes[0])
    fig.suptitle(f"Rata-rata {df['foto'].nunique()} foto, dihitung di wilayah mask", x=0.01, ha="left", fontsize=11)
    save(fig, out / "gambar" / "grafik_metrik_vs_luas_mask.png")


def chart_groups(df, out):
    main = df[is_main(df)]
    t = main.groupby(["kelompok", "metode"])["lpips_mask"].mean().unstack()
    names = [g for g in [*GROUPS, "Lainnya"] if g in t.index]
    n = main.groupby("kelompok")["foto"].nunique()
    fig, ax = plt.subplots(figsize=(9, 3.9), layout="constrained")
    bw = 0.24
    for i, m in enumerate(METHODS):
        x = np.arange(len(names)) + (i - 1) * (bw + 0.025)
        v = t.loc[names, m].values
        ax.bar(x, v, bw, color=COLOR[m], label=LABEL[m])
        for a, b in zip(x, v):
            ax.text(a, b + 0.008, f"{b:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(names)), [f"{g}\n({n[g]} foto)" for g in names])
    ax.grid(axis="x", visible=False)
    ax.spines["left"].set_visible(False)
    fig.suptitle("LPIPS di wilayah mask per kelompok foto\n(rata-rata tiga luas mask, makin rendah makin baik)",
                 x=0.01, ha="left", fontsize=11)
    legend(fig, ax)
    save(fig, out / "gambar" / "grafik_lpips_per_kelompok.png")


def chart_time(df, out):
    mean = df[is_main(df)].groupby(["metode", "rasio"])["waktu_s"].mean()
    fig, ax = plt.subplots(figsize=(6.6, 3.9), layout="constrained")
    for m in METHODS:
        s = mean.loc[m]
        line(ax, s.index * 100, s.values, m)
        ax.annotate(f"{s.iloc[-1]:.2g} s", (s.index[-1] * 100, s.iloc[-1]), xytext=(9, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    ax.minorticks_off()
    ax.set_xticks([10, 25, 40], ["10%", "25%", "40%"])
    ax.margins(x=0.14)
    ax.set_xlabel("Luas mask")
    ax.set_ylabel("Detik per citra (skala log)")
    fig.suptitle("Waktu proses per citra\n(LaMa di GPU, lainnya di CPU)", x=0.01, ha="left", fontsize=11)
    legend(fig, ax)
    save(fig, out / "gambar" / "grafik_waktu.png")


def chart_ablation(df, out, ratio, sizes):
    ab = df[(df["metode"] == "patch") & (df["rasio"] == ratio)].assign(s=lambda d: patch_sizes(d))
    mean = ab.groupby("s")[["psnr_mask", "ssim_mask", "lpips_mask", "waktu_s"]].mean()
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), layout="constrained")
    for ax, (k, t, f) in zip(axes, [("psnr_mask", "PSNR (dB), tinggi lebih baik", "{:.2f}"),
                                    ("ssim_mask", "SSIM, tinggi lebih baik", "{:.3f}"),
                                    ("lpips_mask", "LPIPS, rendah lebih baik", "{:.3f}"),
                                    ("waktu_s", "Waktu (detik per citra)", "{:.1f}")]):
        line(ax, mean.index, mean[k], "patch")
        v = mean[k].values
        for i, (x, y) in enumerate(mean[k].items()):
            near = np.r_[v[max(i - 1, 0):i], v[i + 1:i + 2]]          # nilai tetangga kiri dan kanan
            below = len(near) > 0 and near.mean() > y                 # garis datang dari atas: label di bawah
            ax.annotate(f.format(y), (x, y), xytext=(0, -17 if below else 9), textcoords="offset points",
                        ha="center", fontsize=8.5)
        ax.set_title(t)
        ax.set_xticks(sizes)
        ax.set_xlabel("patch_size (piksel)")
        ax.margins(x=0.12, y=0.25)
        if k == "waktu_s":
            ax.set_ylim(bottom=min(0, -0.12 * v.max()))
            ax.set_yticks([t for t in ax.get_yticks() if t >= 0])
    fig.suptitle(f"Ablation ukuran patch pada metode patch-based (mask {ratio:.0%}, rata-rata "
                 f"{ab['foto'].nunique()} foto, wilayah mask)", x=0.01, ha="left", fontsize=11)
    save(fig, out / "gambar" / "grafik_ablation_patch_size.png")


def make_all(df, photos, out, ab_ratio, ab_sizes):
    tables(df, out, ab_ratio)
    chart_ratio(df, out)
    chart_groups(df, out)
    chart_time(df, out)
    chart_ablation(df, out, ab_ratio, ab_sizes)
    ablation_grid(photos, out, ab_ratio, ab_sizes)
    for p in photos:
        photo_grid(df, p, out)
