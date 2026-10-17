# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Visual comparisons (Fig. 6 and Fig. 19 of the supplementary material): for a few images, the original, the
error-free token image and the reconstructions of BP, one-shot fusion, token-domain iteration and TokTurbo with the
masked prior at one Es/N0, with the PSNR and LPIPS under every panel. Input: the PNG files and <set>_meta.json written
by scripts/visual_examples.py (run/08_visual.sh), which need the data sets and the VQ-16 decoder. The figure is set at
the printed width (7.16 in) with the images at 270 pixels per inch or more.
  python paper_tools/visual.py --vis runs/visual --figure 6 --out runs/paper/fig6_visual.pdf
  python paper_tools/visual.py --rows "runs/visual|coco|5|0.6;runs/visual|imagenetv2|7|0.6" --out fig.pdf
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
COLS = (("original", "Original"), ("vq", "Error-free tokens"), ("separate", "BP only"),
        ("oneshot_mg", "One-shot fusion"), ("iter_mg", "Token-domain iteration"), ("turbo_mg", "TokTurbo"))


FIGURES = {  # rows (set|image index|Es/N0) and printed panel width of the figures of the paper
    "6": (["coco|5|0.6", "imagenetv2|7|0.6"], 0.95),
    "19": ([f"{s}|{i}|0.6" for s, i in (("imagenetv2", 1), ("imagenetv2", 5), ("coco", 0), ("coco", 1))], 0.9),
}


def find(vis, tag, key, snr):
    if key in ("original", "vq"):
        f = vis / f"{tag}_{key}.png"
        return f if f.exists() else None
    hits = sorted(vis.glob(f"{tag}_{key}@{snr}_ter*.png"))
    return hits[0] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vis", default="", help="folder of the PNG files (with --figure or --set)")
    ap.add_argument("--figure", default="", choices=["", "6", "19"], help="the rows of a figure of the paper")
    ap.add_argument("--set", default="imagenetv2")
    ap.add_argument("--snr", default="0.6")
    ap.add_argument("--images", default="", help="comma-separated image indices, default the first --k chosen")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--crop", default="", help="per image x,y,size of the enlarged crop, ';' separated")
    ap.add_argument("--rows", default="", help="rows from several runs: 'VISDIR|SET|INDEX;...' (overrides --vis/--set)")
    ap.add_argument("--pw", type=float, default=0.78, help="printed width of a panel in inches")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.figure:
        a.rows = ";".join(f"{a.vis}|{r}" for r in FIGURES[a.figure][0])
        a.pw = FIGURES[a.figure][1]
    if a.rows:   # VISDIR|SET|INDEX[|SNR]
        spec = [(r.split("|") + [a.snr])[:4] for r in a.rows.split(";")]
    else:
        meta0 = json.load(open(Path(a.vis) / f"{a.set}_meta.json"))
        idx0 = [int(i) for i in a.images.split(",")] if a.images else meta0["image_index"][:a.k]
        spec = [(a.vis, a.set, str(i), a.snr) for i in idx0]
    metas = {}
    for v, s, _, _ in spec:
        metas[(v, s)] = json.load(open(Path(v) / f"{s}_meta.json"))
    idx = [int(i) for _, _, i, _ in spec]
    crops = [tuple(int(v) for v in c.split(",")) for c in a.crop.split(";")] if a.crop else [None] * len(idx)
    ncol, nrow = len(COLS), len(idx) * (2 if a.crop else 1)
    w, pw = 7.16, a.pw        # 256 pixels over 0.78 in print at 328 ppi, over 0.66 in at 388 ppi
    gap = (w - ncol * pw) / ncol
    th_in = 0.15              # room for the metrics under the last row of an image
    rows_h = [pw + (th_in if (not a.crop or k % 2 == 1) else 0.04) for k in range(nrow)]
    fig = plt.figure(figsize=(w, sum(rows_h) + 0.16))
    H = fig.get_figheight()
    for r, ((vdir, sname, _, snr), i, crop) in enumerate(zip(spec, idx, crops)):
        vis, tag = Path(vdir), f"{sname}_{i}"
        mets = metas[(vdir, sname)].get("metrics", {})
        for c, (key, label) in enumerate(COLS):
            f = find(vis, tag, key, snr)
            rows = [0, 1] if crop else [0]
            for sub in rows:
                rr = r * len(rows) + sub
                y_top = H - 0.16 - sum(rows_h[:rr])          # inches from the bottom
                ax = fig.add_axes([(c * (pw + gap) + gap / 2) / w, (y_top - pw) / H, pw / w, pw / H])
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_linewidth(0.4)
                if rr == 0:
                    ax.set_title(label, fontsize=7, pad=2)
                if f is None:
                    ax.text(0.5, 0.5, "n/a", ha="center", va="center", transform=ax.transAxes)
                    continue
                img = np.asarray(Image.open(f).convert("RGB"))
                if sub == 1:  # enlarged by pixel repetition, so that the file keeps 300 ppi at print size
                    x, y, cs = crop
                    img = np.repeat(np.repeat(img[y:y + cs, x:x + cs], 256 // cs, 0), 256 // cs, 1)
                ax.imshow(img, interpolation="none")
                if sub == 0 and crop and key == "original":
                    ax.add_patch(Rectangle((crop[0], crop[1]), crop[2], crop[2], fill=False, ec="#FFD700", lw=0.6))
                m = mets.get(f.name)
                if sub == len(rows) - 1 and key == "original":
                    ax.text(0.5, -0.03, rf"$E_\mathrm{{s}}/N_0={snr}$ dB", ha="center", va="top", fontsize=7.5,
                            transform=ax.transAxes)   # subscripts at 0.7 of this size stay above 5 pt
                if sub == len(rows) - 1 and m and key != "original":
                    ax.text(0.5, -0.03, f"{m['psnr']:.2f} dB, {m['lpips']:.3f}" if "lpips" in m else
                            f"{m['psnr']:.2f} dB", ha="center", va="top", fontsize=6.2, transform=ax.transAxes)
    fig.savefig(a.out, dpi=300, pad_inches=0.01)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
