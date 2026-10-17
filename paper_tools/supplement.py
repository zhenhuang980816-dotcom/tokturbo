# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Figures of the supplementary material (Figs. 12 to 18; Fig. 19 is drawn by paper_tools/visual.py), saved as EPS
at the printed width from the result folder.
  python paper_tools/supplement.py [--results paper_results] [--out runs/paper]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import COL, DCOL, PRIOR_STY, SAME_TX, crossing, metrics_rows, plt, pr_open, rows_of, save  # noqa: E402


def fig12_ter(out):
    """TER of the five columns of Table I that Fig. 4 does not show."""
    panels = [
        ("(a) ImageNetV2$^{\\dagger}$, QPSK", rows_of("turbo256__imagenetv2__cond__n512_main_p*.json")),
        ("(b) COCO, QPSK", rows_of("turbo256__coco__uncond__n512_main_p*.json")),
        ("(c) Kodak, QPSK", rows_of("turbo256__kodak__uncond__n192_main_p*.json")),
        ("(d) COCO, 16QAM", rows_of("turbo256__coco__uncond__n256__16qam_r0.667_main_p*.json")),
        ("(e) ImageNetV2$^{\\dagger}$, $384\\times384$", rows_of("turbo384__imagenetv2__cond__n256_main_p*.json")),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(DCOL, 3.4))
    for ax, (title, by) in zip(axs.flat, panels):
        C.plot_ter(ax, by, SAME_TX)
        ax.set_title(title, pad=3)
    for ax in axs[:, 0]:
        ax.set_ylabel("Token error rate")
    handles = {}
    for ax in axs.flat[:5]:
        for hd, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, hd)
    axs.flat[5].axis("off")
    axs.flat[5].legend(list(handles.values()), list(handles.keys()), loc="center", fontsize=7, ncol=1)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.946, bottom=0.109, wspace=0.25, hspace=0.5)
    save(fig, out / "fig12_ter.eps")


def fig13_metrics(out):
    """DISTS and CLIP similarity on ImageNetV2 (unconditional priors, the run of Fig. 5)."""
    tok, vq = metrics_rows("metrics256__imagenetv2__uncond__n512_main_p*.json")
    fig, axs = plt.subplots(1, 2, figsize=(COL, 2.1))
    for ax, (k, ylab, tag) in zip(axs, (("dists", r"DISTS $\downarrow$", "(a)"),
                                        ("clip", r"CLIP similarity $\uparrow$", "(b)"))):
        C.quality_lines(ax, tok, vq, k)
        ax.set_ylabel(ylab)
        ax.set_title(tag, pad=3)
    C.legend_below(fig, *axs[0].get_legend_handles_labels())
    fig.subplots_adjust(left=0.12, right=0.98, top=0.92, bottom=0.40, wspace=0.42)
    save(fig, out / "fig13_metrics.eps")
    print("Fig. 13: TokTurbo (masked) DISTS and CLIP within 0.01 of error-free tokens from",
          C.first_within(tok, "turbo_mg", vq, "dists"), "and", C.first_within(tok, "turbo_mg", vq, "clip"), "dB")


def fig14_datasets(out):
    """PSNR and LPIPS on COCO and Kodak (unconditional priors)."""
    fig, axs = plt.subplots(1, 4, figsize=(DCOL, 2.0))
    tags = iter("abcd")
    for j, (name, n, lab) in enumerate((("coco", 512, "COCO"), ("kodak", 192, "Kodak"))):
        tok, vq = metrics_rows(f"metrics256__{name}__uncond__n{n}_main_p*.json")
        for i, (k, ylab) in enumerate((("psnr", r"PSNR (dB) $\uparrow$"), ("lpips", r"LPIPS $\downarrow$"))):
            ax = axs[2 * j + i]
            C.quality_lines(ax, tok, vq, k)
            ax.set_ylabel(ylab)
            ax.set_title(f"({next(tags)}) {lab}", pad=3)
    C.legend_below(fig, *axs[0].get_legend_handles_labels(), ncol=5)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.91, bottom=0.30, wspace=0.42)
    save(fig, out / "fig14_datasets.eps")


def exit_axes(ax, name, curves, snr="1"):
    d = json.load(open(C.res("exit", name)))
    ias = np.array(d["ias"])
    if snr in d["ldpc"]:
        ax.plot(d["ldpc"][snr], ias, color="#1F1F1F", lw=0.9, label=f"Code, {float(snr):g} dB")
    for src, p_, k, lab, c, mk, ls, mfc in curves:
        dd = json.load(open(C.res("exit", src))) if src else d
        if p_ in dd["prior"] and k in dd["prior"][p_]:
            ax.plot(np.array(dd["ias"]), dd["prior"][p_][k], color=c, marker=mk, ls=ls, label=lab, ms=2.4,
                    mfc=mfc or c, mec=c, lw=1.1 if mk else 0.8)
    ax.set_xlim(0.55, 1.0)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel(r"$I_A$ of the prior, $I_E$ of the code")


def fig15_exit(out):
    """EXIT functions of the unconditional priors on ImageNetV2 and COCO and of three sizes of the masked prior."""
    mgc, rac, arc = PRIOR_STY["mg"][1], PRIOR_STY["ra"][1], PRIOR_STY["ar"][1]
    std = [(None, "mg", "fused_tau0.5", "Masked, later calls", mgc, "D", "-", None),
           (None, "mg", "lik_tau0.5", "Masked, first call", mgc, None, (0, (4, 1.5)), None),
           (None, "ra", "fused_tau0.5", "Any-order, later calls", rac, "o", "-", None),
           (None, "ar", "fused", "Raster, decisions", arc, "s", "-", "white"),
           (None, "mg", "true", "Masked, true tokens", "#000000", None, (0, (3, 2)), None),
           (None, "mg", "free", "Masked, no context", "#8C8C8C", None, (0, (1, 1.2)), None)]
    sizes = [("exit256__imagenetv2__cond__n64_exit_mgT.json", "mg", "fused_tau0.5", "Masked, 23M, later calls",
              "#E7B5D3", "v", "-", None),
             ("exit256__imagenetv2__cond__n64_exit_mgS.json", "mg", "fused_tau0.5", "Masked, 69M, later calls",
              "#B06A93", "^", "-", None),
             (None, "mg", "fused_tau0.5", "Masked, later calls", mgc, "D", "-", None),
             (None, "mg", "true", "Masked, true tokens", "#000000", None, (0, (3, 2)), None)]
    fig, axs = plt.subplots(1, 3, figsize=(DCOL, 2.55), sharey=True)
    exit_axes(axs[0], "exit256__imagenetv2__uncond__n64_exit_uncond.json", std)
    exit_axes(axs[1], "exit256__coco__uncond__n64_exit_uncond.json", std)
    exit_axes(axs[2], "exit256__imagenetv2__cond__n64_exit2.json", sizes)
    for ax, t in zip(axs, ("(a) ImageNetV2, unconditional", "(b) COCO, unconditional",
                           "(c) ImageNetV2$^{\\dagger}$, masked prior sizes")):
        ax.set_title(t, pad=3)
    axs[0].set_ylabel(r"$I_E$ of the prior, $I_A$ of the code")
    h0, l0 = axs[0].get_legend_handles_labels()
    h2, l2 = axs[2].get_legend_handles_labels()
    keep = [(h, lab) for h, lab in zip(h2, l2) if lab not in l0]
    fig.legend(h0 + [h for h, _ in keep], l0 + [lab for _, lab in keep], loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, 0.0), columnspacing=1.0, fontsize=7, handlelength=2.0)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.925, bottom=0.399, wspace=0.08)
    save(fig, out / "fig15_exit.eps")


def fig16_codes(out):
    """EXIT functions of the rate-1/2 IRA code with information-node degrees 3 and 4 (axes swapped) at 0.6 and 1 dB,
    with the first-call and later-call transfer functions of the unconditional masked prior on ImageNetV2."""
    d3, d4 = (json.load(open(C.res("exit", f"exit_code__imagenetv2__dv{k}.json"))) for k in (3, 4))
    ias = np.array(d3["ias"])
    fig, ax = plt.subplots(figsize=(COL, 2.45))
    for snr, lw in (("0.6", 1.0), ("1", 0.7)):
        ax.plot(d3["ldpc"][snr], ias, color="#1F1F1F", lw=lw, ls="-", label=f"Degree 3, {float(snr):g} dB")
        ax.plot(d4["ldpc"][snr], ias, color="#1F1F1F", lw=lw, ls=(0, (4, 1.5)), label=f"Degree 4, {float(snr):g} dB")
    mgc = PRIOR_STY["mg"][1]
    ax.plot(ias, d3["prior"]["mg"]["lik_tau0.5"], color=mgc, ls=(0, (4, 1.5)), lw=0.9, label="Masked, first call")
    ax.plot(ias, d3["prior"]["mg"]["fused_tau0.5"], color=mgc, marker="D", ms=2.4, lw=1.1, label="Masked, later calls")
    ax.set_xlim(0.6, 1.0)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel(r"$I_A$ of the prior, $I_E$ of the code")
    ax.set_ylabel(r"$I_E$ of the prior, $I_A$ of the code")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7, columnspacing=0.8)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.98, bottom=0.36)
    save(fig, out / "fig16_codes.eps")


def fig17_rounds(out):
    """(a) Mean number of calls of the prior per image versus Es/N0 and (b) the threshold versus the budget of calls,
    from the TER after every call in the main sweep (ImageNetV2, unconditional priors)."""
    rows = C.raw_rows("turbo256__imagenetv2__uncond__n512_main_p*.json")
    snrs = [r["snr_db"] for r in rows]
    fig, axs = plt.subplots(1, 2, figsize=(COL, 2.05))
    for p, (lab, c, mk, ls) in PRIOR_STY.items():
        axs[0].plot(snrs, [r["turbo_rounds"][p]["mean"] for r in rows], color=c, marker=mk, ls=ls, label=lab,
                    mfc="white" if pr_open(lab) else c, mec=c, ms=2.6)
        traj = np.array([r["turbo_ter_by_outer"][p] for r in rows])  # (Es/N0, calls)
        budget = np.arange(1, traj.shape[1] + 1)
        thr = [crossing(snrs, list(traj[:, t - 1]), floor=0.5 / (512 * 256)) for t in budget]
        axs[1].plot(budget, thr, color=c, marker=mk, ls=ls, mfc="white" if pr_open(lab) else c, mec=c, ms=2.6)
    sep = crossing(snrs, [r["separate"]["ter"] for r in rows], floor=0.5 / (512 * 256))
    axs[1].axhline(sep, color="#000000", ls=(0, (3, 1.5)), lw=0.8, label="BP only")
    axs[0].set_xlabel(r"$E_\mathrm{s}/N_0$ (dB)")
    axs[0].set_ylabel("Prior calls per image")
    axs[1].set_xlabel(r"Budget of prior calls $T$")
    axs[1].set_ylabel("Threshold (dB)")
    axs[0].set_title("(a)", pad=3)
    axs[1].set_title("(b)", pad=3)
    h, lab = axs[0].get_legend_handles_labels()
    h2, lab2 = axs[1].get_legend_handles_labels()
    fig.legend(h + h2, lab + lab2, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), columnspacing=0.8,
               fontsize=7)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.92, bottom=0.33, wspace=0.38)
    save(fig, out / "fig17_rounds.eps")


def per_image_coco():
    """Per-image thresholds on COCO (unconditional priors, QPSK, rate 1/2) with the 50 censored images sent again
    down to -2.0 dB, and the code length of every image."""
    sel, d = C.per_image_thresholds(["errors256__coco__uncond__n512_main_p*.npz",
                                     "errors256__coco__uncond__n50_cens_*.npz"])
    d["h"] = json.load(open(C.res("code_length", "per_image_coco.json")))["bits_per_token"]
    return d


def fig18_perimage(out):
    """Per-image threshold on COCO versus the code length of the image under the raster prior."""
    d = per_image_coco()
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    C.perimage_axes(ax, d, lowest_label=True)
    ax.set_ylim(-1.2, 1.9)
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0), columnspacing=0.8, fontsize=7)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.79, bottom=0.2)
    save(fig, out / "fig18_perimage.eps")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(C.R))
    ap.add_argument("--out", default=str(C.ROOT / "runs" / "paper"))
    a = ap.parse_args()
    C.set_results(a.results)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig12_ter(out)
    fig13_metrics(out)
    fig14_datasets(out)
    fig15_exit(out)
    fig16_codes(out)
    fig17_rounds(out)
    fig18_perimage(out)


if __name__ == "__main__":
    main()
