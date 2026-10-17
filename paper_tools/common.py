# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Shared parts of the paper tools: the result folder, the figure style, readers of the result files and the
thresholds with bootstrap intervals.

The result folder (default paper_results/, or --results) holds receivers/, errors/, quality/, exit/, code_length/ and
example/ as described in paper_results/README.md. A complete rerun written by run/*.sh to runs/ has
the same layout.
"""
import glob
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R = ROOT / "paper_results"
TARGET = 1e-2
BOOT = 1000
SAME_TX = ["separate", "iter_mg", "turbo_ar", "turbo_ra", "turbo_mg"]   # receivers of the TER figures

COL, DCOL = 3.5, 7.16
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "lines.linewidth": 1.1, "lines.markersize": 3.2, "legend.frameon": True,
    "legend.framealpha": 1.0, "legend.edgecolor": "0.75", "legend.fancybox": False, "legend.handlelength": 2.0,
    "legend.borderpad": 0.35, "legend.labelspacing": 0.25, "grid.color": "0.85", "grid.linewidth": 0.5,
    "axes.grid": True, "axes.axisbelow": True, "savefig.dpi": 600, "ps.fonttype": 42, "pdf.fonttype": 42})

# label, colour, marker, line style and marker face of every receiver, the same in every figure
STY = {
    "separate": ("BP only", "#000000", "x", (0, (1, 1.5)), None),
    "oneshot_mg": ("One-shot fusion", "#0072B2", "s", (0, (5, 1.5, 1, 1.5)), "white"),
    "iter_mg": ("Token-domain iteration", "#56B4E9", "^", (0, (4, 1.5)), None),
    "fill_mg": ("Gating and completion", "#009E73", "v", (0, (4, 1.5)), None),
    "crc_mg": ("CRC erasure and completion", "#4D4D4D", "D", (0, (4, 1.5)), None),
    "turbo_ar": ("TokTurbo, raster", "#E69F00", "s", "-", "white"),
    "turbo_ra": ("TokTurbo, any-order", "#D55E00", "o", "-", None),
    "turbo_mg": ("TokTurbo, masked", "#CC79A7", "D", "-", None),
}
PRIOR_STY = {"ar": ("Raster", "#E69F00", "s", "-"), "ra": ("Any-order", "#D55E00", "o", "-"),
             "mg": ("Masked", "#CC79A7", "D", "-")}


def set_results(path):
    global R
    R = Path(path)


def res(sub, name):
    return R / sub / name


def save(fig, path):
    fig.savefig(path, pad_inches=0.02)
    plt.close(fig)
    print("wrote", path)


def rows_of(pattern, sub="receivers"):
    """Per-SNR entries of a sweep split into parts, merged over Es/N0 (receiver -> Es/N0 -> entry)."""
    out = {}
    for f in sorted((R / sub).glob(pattern)):
        for r in json.load(open(f))["rows"]:
            for m, v in r.items():
                if isinstance(v, dict) and "ter" in v:
                    out.setdefault(m, {})[r["snr_db"]] = v
    return out


def raw_rows(pattern, sub="receivers"):
    """All rows of a sweep split into parts, sorted by Es/N0."""
    rows = []
    for f in sorted((R / sub).glob(pattern)):
        rows += json.load(open(f))["rows"]
    return sorted(rows, key=lambda r: r["snr_db"])


def metrics_rows(pattern):
    """Per-SNR quality of a sweep split into parts (receiver -> Es/N0 or 'clean' -> metrics), and the quality of the
    error-free tokens."""
    out, vq = {}, None
    for f in sorted((R / "quality").glob(pattern)):
        d = json.load(open(f))
        vq = d["vq"]
        for snr, row in d["rows"].items():
            for m, v in row.items():
                out.setdefault(m, {})[float(snr) if snr != "clean" else snr] = v
    return out, vq


def threshold(snrs, ter, target=TARGET, floor=1e-6):
    """Es/N0 at which the TER crosses the target, linear in log(TER) between grid points. A zero error count enters
    as the floor. Returns -inf below the grid and None above it."""
    for i in range(len(snrs) - 1):
        if ter[i] > target >= ter[i + 1]:
            a, b = math.log(max(ter[i], floor)), math.log(max(ter[i + 1], floor))
            return snrs[i] + (snrs[i + 1] - snrs[i]) * (a - math.log(target)) / (a - b)
    if ter[0] <= target:
        return -math.inf
    return None


def crossing(snrs, ter, target=TARGET, floor=1e-6):
    """As threshold, but None unless the TER crosses the target inside the grid."""
    t = threshold(snrs, ter, target, floor)
    return None if t is None or not math.isfinite(t) else t


def errors_of(pattern):
    """Error fractions of every codeword (receiver -> Es/N0 -> array), the image index of every codeword and the
    number of tokens per image, from the errors files of a sweep."""
    files = sorted(glob.glob(str(R / "errors" / pattern)))
    per, sel, n = {}, None, None
    for f in files:
        z = np.load(f)
        sel, n = z["sel"], int(z["n_tokens"])
        for k in z.files:
            if "@" in k:
                m, s = k.split("@")
                per.setdefault(m, {})[float(s)] = z[k] / n
    return per, sel, n


def _groups(sel):
    groups = {}
    for row, img in enumerate(sel):
        groups.setdefault(int(img), []).append(row)
    return list(groups.values())


def thresholds(pattern):
    """Point threshold and 95% bootstrap interval of every receiver of a sweep. The images are resampled 1000 times
    with replacement, and the repetitions of an image (Kodak x 8) are resampled together."""
    per, sel, n = errors_of(pattern)
    if not per:
        return {}
    gl = _groups(sel)
    floor = 0.5 / (len(sel) * n)
    rng = np.random.default_rng(20261012)
    draws = [np.concatenate([gl[j] for j in rng.integers(0, len(gl), len(gl))]) for _ in range(BOOT)]
    out = {"_n_images": len(gl), "_n_rows": int(len(sel))}
    for m, by in per.items():
        snrs = sorted(by)
        mat = np.stack([by[s] for s in snrs])
        pt = threshold(snrs, mat.mean(1), TARGET, floor)
        bs = [threshold(snrs, mat[:, d].mean(1), TARGET, floor) for d in draws]
        vals = np.array([v for v in bs if v is not None and np.isfinite(v)])
        out[m] = {"thr": pt if pt is None or np.isfinite(pt) else "below", "grid": [snrs[0], snrs[-1]],
                  "ci": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
                  if len(vals) > 0.9 * BOOT else None}
    return out


def paired_gain(pattern, a="separate", b="turbo_mg"):
    """Gain thr(a) - thr(b) of a sweep with a paired bootstrap over images (the same draws for both receivers)."""
    per, sel, n = errors_of(pattern)
    gl = _groups(sel)
    floor = 0.5 / (len(sel) * 256)
    rng = np.random.default_rng(20261012)

    def thr(m, rows):
        snrs = sorted(per[m])
        return threshold(snrs, [per[m][s][rows].mean() for s in snrs], TARGET, floor)
    every = np.arange(len(sel))
    pt = thr(a, every) - thr(b, every)
    gs = []
    for _ in range(BOOT):
        rows = np.concatenate([gl[j] for j in rng.integers(0, len(gl), len(gl))])
        ta, tb = thr(a, rows), thr(b, rows)
        if ta is not None and tb is not None and np.isfinite(ta) and np.isfinite(tb):
            gs.append(ta - tb)
    return {"gain": pt, "ci": [float(np.percentile(gs, 2.5)), float(np.percentile(gs, 97.5))], "n": len(gs)}


def val(e):
    """Threshold of a thresholds() entry, or None if it lies outside the grid."""
    return e["thr"] if e and isinstance(e.get("thr"), float) else None


def json_thr(pattern, method, n_img, n_tok=256):
    """Threshold of one receiver from the per-SNR TER of a sweep (no interval): a float, 'below' the grid, or
    ('above', last Es/N0) when the TER stays above the target."""
    rows = [r for r in raw_rows(pattern) if method in r]
    if not rows:
        return None
    t = threshold([r["snr_db"] for r in rows], [r[method]["ter"] for r in rows], TARGET, 0.5 / (n_img * n_tok))
    if t is None:
        return ("above", rows[-1]["snr_db"])
    return "below" if t == -math.inf else t


def plot_ter(ax, by, methods, floor=1e-4):
    """TER versus Es/N0 of the given receivers. Points without token errors are drawn on the lower edge."""
    for m in methods:
        if m not in by:
            continue
        lab, c, mk, ls, mfc = STY[m]
        s = sorted(by[m])
        t = [by[m][x]["ter"] for x in s]
        runs, cur = [], []
        for x, y in zip(s, t):         # runs of consecutive points with errors, joined by lines
            if y > 0:
                cur.append((x, y))
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        for k, run in enumerate(runs):
            ax.plot(*zip(*run), color=c, marker=mk, ls=ls, label=lab if k == 0 else None, mfc=mfc or c, mec=c)
        zeros = [x for x, y in zip(s, t) if y == 0]
        if zeros:
            ax.plot(zeros, [floor * 1.08] * len(zeros), color=c, marker=mk or "o", mfc="white", mec=c, ls="none",
                    ms=3.0, label=None if runs else lab)
    ax.axhline(1e-2, color="0.45", lw=0.6, ls=(0, (1, 1.5)))
    ax.set_yscale("log")
    ax.set_ylim(floor, 1.2)
    ax.set_xlabel(r"$E_\mathrm{s}/N_0$ (dB)")
    ax.grid(True, which="minor", color="0.93", lw=0.3)


def pr_open(lab):
    return lab.lower().startswith("raster")


def per_image_thresholds(patterns, methods=("separate", "turbo_mg", "turbo_ra", "turbo_ar")):
    """Per-image threshold of every receiver: the lowest Es/N0 of the grid from which on all tokens of the image are
    decoded, from the errors files of a sweep and of its extension below the grid (censored images sent again).
    Returns the image order of the first file and, per receiver, the thresholds (NaN if the image is not decoded at
    the top of the grid) and whether the image is decoded at the lowest point (censored)."""
    dec = {}   # receiver -> image index -> {Es/N0: all tokens correct}
    sel0 = None
    for pat in patterns:
        for f in sorted(glob.glob(str(R / "errors" / pat))):
            z = np.load(f)
            zs = z["sel"]
            sel0 = zs if sel0 is None else sel0
            for k in z.files:
                if "@" not in k:
                    continue
                m, s = k.split("@")
                if m in methods:
                    ok = z[k] == 0
                    for i, img in enumerate(zs):
                        dec.setdefault(m, {}).setdefault(int(img), {})[float(s)] = bool(ok[i])
    out = {}
    for m, by in dec.items():
        thr, cen = [], []
        for img in sel0:
            d = by[int(img)]
            s = sorted(d)
            if not d[s[-1]]:          # not decoded at the top of the grid
                thr.append(np.nan)
                cen.append(False)
                continue
            k = len(s) - 1
            while k > 0 and d[s[k - 1]]:
                k -= 1
            thr.append(s[k])
            cen.append(k == 0)
        out[m], out[m + "_censored"] = thr, cen
    return sel0, out


def legend_below(fig, handles, labels, ncol=2):
    fig.legend(handles, labels, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, 0.0), columnspacing=0.8,
               fontsize=7, handlelength=2.2)


def quality_lines(ax, tok, vq, key):
    """One quality metric versus Es/N0 of BP, token-domain iteration and TokTurbo, with error-free tokens."""
    for m in ("separate", "iter_mg", "turbo_ar", "turbo_mg"):
        if m in tok:
            lab, c, mk, ls, mfc = STY[m]
            x = sorted(t for t in tok[m] if t != "clean")
            ax.plot(x, [tok[m][t][key] for t in x], color=c, marker=mk, ls=ls, label=lab, mfc=mfc or c, mec=c)
    ax.axhline(vq[key], color="0.35", ls=":", lw=0.8, label="Error-free tokens")
    ax.set_xlabel(r"$E_\mathrm{s}/N_0$ (dB)")
    ax.set_xlim(-0.05, 1.65)


def first_within(tok, m, vq, key, tol=0.01):
    """Lowest Es/N0 from which on the metric of receiver m stays within tol of error-free tokens."""
    x = sorted(t for t in tok[m] if t != "clean")
    ok = [abs(tok[m][t][key] - vq[key]) <= tol for t in x]
    return next((x[i] for i in range(len(x)) if all(ok[i:])), None)


def perimage_axes(ax, d, lowest_label=False):
    """Per-image thresholds of BP and of TokTurbo with the masked prior versus the code length of the image."""
    h = np.array(d["h"])
    for m, lab, c, mk in (("separate", "BP only", "#7F7F7F", "o"), ("turbo_mg", "TokTurbo, masked", "#A61C00", "s")):
        y = np.array(d[m], float)
        cen = np.array(d[m + "_censored"], bool)
        jit = (np.random.default_rng(0).random(len(y)) - 0.5) * 0.06   # the grid is 0.1 dB
        k = ~np.isnan(y) & ~cen
        ax.plot(h[k], y[k] + jit[k], ls="none", marker=mk, ms=1.6, mfc=c, mec=c, label=lab)
        if cen.any():   # decoded at the lowest point of the extended grid: threshold at or below it
            lowest = float(np.nanmin(y[cen]))
            ax.plot(h[cen], y[cen], ls="none", marker="v", ms=2.4, mfc="white", mec=c,
                    label=f"{lab}, at or below {lowest:g} dB" if lowest_label else None)
    ax.set_xlabel("Code length of the image (bits per token)")
    ax.set_ylabel("Per-image threshold (dB)")
