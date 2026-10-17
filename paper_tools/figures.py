# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Result figures of the paper (Figs. 1, 4, 5 and 7 to 11; Fig. 6 is drawn by paper_tools/visual.py), saved as EPS at
the printed width (3.5 in, scale 1.00 in LaTeX) from the result folder.
  python paper_tools/figures.py [--results paper_results] [--out runs/paper]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import COL, PRIOR_STY, SAME_TX, STY, crossing, metrics_rows, plt, pr_open, rows_of, save  # noqa: E402
from tokturbo import capacity  # noqa: E402
from tokturbo.exit_chart import area  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

MOTIVATION = [  # (label, errors files of the sweep) with the unconditional masked prior
    ("ImageNetV2\nQPSK", "errors256__imagenetv2__uncond__n512_main_p*.npz"),
    ("COCO\nQPSK", "errors256__coco__uncond__n512_main_p*.npz"),
    ("Kodak\nQPSK", "errors256__kodak__uncond__n192_main_p*.npz"),
    ("COCO\n16QAM", "errors256__coco__uncond__n256__16qam_r0.667_main_p*.npz"),
]


FIG1_COLORS = {"oneshot_mg": "#8ECFC9", "iter_mg": "#82B0D2", "fill_mg": "#FFBE7A", "crc_mg": "#BEB8DC",
               "turbo_mg": "#C82423"}   # open-loop receivers in muted colors, TokTurbo in deep red


def darker(hex_color, f=0.6):
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#{:02x}{:02x}{:02x}".format(*(int(v * f) for v in (r, g, b)))


def fig1_motivation(out):
    """Threshold gain over BP of the open-loop token receivers of the literature and of TokTurbo, all with the
    unconditional masked prior, the degree-3 code and the same noise realizations."""
    recv = [("oneshot_mg", None), ("iter_mg", None), ("fill_mg", "////"), ("crc_mg", "xxxx"), ("turbo_mg", None)]
    gains = []
    for _, pat in MOTIVATION:
        t = C.thresholds(pat)
        gains.append([C.val(t["separate"]) - C.val(t[m]) for m, _ in recv])
    gains = np.array(gains)
    fig, ax = plt.subplots(figsize=(COL, 2.05))
    w = 0.16
    x0 = np.arange(len(MOTIVATION))
    with plt.rc_context({"hatch.color": "white", "hatch.linewidth": 0.6}):
        for k, (m, hatch) in enumerate(recv):
            lab, c = STY[m][0], FIG1_COLORS[m]
            xs = x0 + (k - 2) * w
            ax.bar(xs, gains[:, k], width=w * 0.92, color=c, edgecolor=darker(c, 0.7), linewidth=0.5, hatch=hatch,
                   label="TokTurbo (Ours)" if m == "turbo_mg" else lab, zorder=3)
            if m == "turbo_mg":
                for x, g in zip(xs, gains[:, k]):
                    ax.text(x, g + 0.025, f"{g:.2f}", ha="center", va="bottom", fontsize=7, zorder=4)
    ax.axhline(0, color="#000000", lw=0.6, zorder=4)
    ax.set_xticks(x0)
    ax.set_xticklabels([lab for lab, _ in MOTIVATION])
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_xlim(-0.55, len(MOTIVATION) - 0.45)
    ax.set_ylim(-0.15, 1.2)
    ax.set_yticks(np.arange(0, 1.21, 0.2))
    ax.grid(False, axis="x")
    ax.set_ylabel("Threshold gain over BP (dB)")
    h, lab = ax.get_legend_handles_labels()
    order = [0, 2, 1, 3, 4]      # rows: fusion and iteration with TokTurbo, then the two completion receivers
    left, right = 0.13, 0.985
    fig.legend([h[i] for i in order], [lab[i] for i in order], loc="upper center", ncol=3,
               bbox_to_anchor=((left + right) / 2, 1.0), columnspacing=0.4, fontsize=6.5, handlelength=1.0,
               handletextpad=0.35, borderpad=0.35)   # centered over the axes, as wide as they are
    fig.subplots_adjust(left=left, right=right, top=0.81, bottom=0.17)
    save(fig, out / "fig1_motivation.eps")
    print("Fig. 1 gains over BP (one-shot, iteration, gating, CRC, TokTurbo):",
          {lab.replace(chr(10), " "): [round(g, 3) for g in row] for (lab, _), row in zip(MOTIVATION, gains)})


def fig4_ter(out):
    """TER versus Es/N0 on ImageNetV2: (a) QPSK, rate 1/2, unconditional priors, (b) 16QAM, rate 2/3,
    class-conditional priors."""
    q = rows_of("turbo256__imagenetv2__uncond__n512_main_p*.json")
    h = rows_of("turbo256__imagenetv2__cond__n512__16qam_r0.667_main_p*.json")
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.95), sharey=True)
    C.plot_ter(axs[0], q, SAME_TX)
    axs[0].set_title("(a) QPSK, rate 1/2", pad=3)
    axs[0].set_ylabel("Token error rate")
    C.plot_ter(axs[1], h, SAME_TX)
    s16 = sorted(h["separate"])
    axs[1].set_xlim(s16[0] - 0.1, s16[-1] + 0.1)
    axs[1].set_title("(b) 16QAM, rate 2/3", pad=3)
    C.legend_below(fig, *axs[0].get_legend_handles_labels())
    fig.subplots_adjust(left=0.13, right=0.98, top=0.92, bottom=0.44, wspace=0.08)
    save(fig, out / "fig4_ter.eps")


def fig5_quality(out):
    """PSNR and LPIPS versus Es/N0 on ImageNetV2 (QPSK, rate 1/2, unconditional priors)."""
    tok, vq = metrics_rows("metrics256__imagenetv2__uncond__n512_main_p*.json")
    fig, axs = plt.subplots(1, 2, figsize=(COL, 2.1))
    for ax, (k, ylab, tag) in zip(axs, (("psnr", r"PSNR (dB) $\uparrow$", "(a)"),
                                        ("lpips", r"LPIPS $\downarrow$", "(b)"))):
        C.quality_lines(ax, tok, vq, k)
        ax.set_ylabel(ylab)
        ax.set_title(tag, pad=3)
    C.legend_below(fig, *axs[0].get_legend_handles_labels())
    fig.subplots_adjust(left=0.12, right=0.98, top=0.92, bottom=0.40, wspace=0.42)
    save(fig, out / "fig5_quality.eps")
    print("Fig. 5: TokTurbo (masked) LPIPS within 0.01 of error-free tokens from",
          C.first_within(tok, "turbo_mg", vq, "lpips"), "dB, BP from", C.first_within(tok, "separate", vq, "lpips"),
          "dB")


def fig7_rel(out):
    """Reliable fraction and wrong fraction among the reliable tokens versus I_A. Lines: exact under the Gaussian-LLR
    model of Proposition 1. Markers: the first call on the real BP output (trace run, binned by the mutual
    information of the image) and the fused posterior of the EXIT measurement."""
    rows = json.load(open(C.res("exit", "theory_rho.json")))
    ia = np.array([r["ia"] for r in rows])
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.85))
    for tau, c, ls in ((0.3, "#6F6F6F", (0, (4, 1.5))), (0.5, "#000000", "-"), (0.9, "#A8A8A8", (0, (1.5, 1)))):
        rho = np.array([r[f"rho_{tau}"] for r in rows])
        wrong = np.array([r[f"wrong_{tau}"] for r in rows])
        axs[0].plot(ia, rho, color=c, ls=ls, lw=1.0, label=rf"$\tau={tau:g}$")
        axs[1].plot(ia, np.where(rho > 1e-3, wrong / np.maximum(rho, 1e-12), np.nan), color=c, ls=ls, lw=1.0)
        axs[1].axhline(1 - tau, color=c, ls=":", lw=0.6)
    lo = np.array([r["lower_0.5"] for r in rows])
    hi = np.array([r["upper_0.5"] for r in rows])
    axs[0].plot(ia, lo, color="#000000", ls=":", lw=0.7, label=r"Bounds, $\tau=0.5$")
    axs[0].plot(ia, hi, color="#000000", ls=":", lw=0.7)
    mi, rel, wr = [], [], []
    for r in json.load(open(C.res("receivers", "turbo256__imagenetv2__cond__n128_trace.json")))["rows"]:
        fc = r.get("first_call", {}).get("mg")
        if fc:
            mi += fc["mi_hist"]
            rel += fc["rel_0.5"]
            wr += fc["wrong_0.5"]
    mi, rel, wr = map(np.array, (mi, rel, wr))
    edges = np.arange(0.5, 1.0001, 0.05)
    xs, ys, ws = [], [], []
    for a_, b_ in zip(edges[:-1], edges[1:]):
        k = (mi >= a_) & (mi < b_) if b_ < 1 else (mi >= a_)
        if k.sum() >= 5:
            xs.append(mi[k].mean())
            ys.append(rel[k].mean())
            ws.append(wr[k].sum() / max(rel[k].sum(), 1e-12))
    axs[0].plot(xs, ys, ls="none", marker="o", mfc="white", mec="#0072B2", ms=3.2, label=r"BP output, $\tau=0.5$")
    axs[1].plot(xs, ws, ls="none", marker="o", mfc="white", mec="#0072B2", ms=3.2)
    d = json.load(open(C.res("exit", "exit256__imagenetv2__cond__n64_exit2.json")))
    st = d["rel_stats"]["mg"]["fused_tau0.5"]
    x = np.array(d["ias"])
    r_, w_ = np.array(st["rel"]), np.array(st["wrong"])
    k = x >= 0.5
    axs[0].plot(x[k], r_[k], ls="none", marker="^", color="#A61C00", ms=3.2, label=r"Fused, $\tau=0.5$")
    axs[1].plot(x[k], np.where(r_[k] > 1e-3, w_[k] / np.maximum(r_[k], 1e-12), np.nan), ls="none", marker="^",
                color="#A61C00", ms=3.2)
    axs[0].set_ylabel(r"Reliable fraction $\rho_\tau$")
    axs[1].set_ylabel("Wrong among reliable")
    for ax, tag in zip(axs, ("(a)", "(b)")):
        ax.set_xlim(0.48, 1.0)
        ax.set_ylim(0, 1.0 if tag == "(a)" else 0.75)
        ax.set_xlabel(r"$I_A$")
        ax.set_title(tag, pad=3)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=0.8, fontsize=7)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.916, bottom=0.379, wspace=0.42)
    save(fig, out / "fig7_rel.eps")


def fig8_exit(out, snrs=("0.4", "0.7", "1"), traj_snr=0.7):
    """EXIT chart: prior curves with the receiver's context (tau = 0.5), the raster prior, the true-context and
    context-free references, code curves (axes swapped) and the measured trajectory."""
    d = json.load(open(C.res("exit", "exit256__imagenetv2__cond__n64_exit2.json")))
    ias = np.array(d["ias"])
    fig, ax = plt.subplots(figsize=(COL, 2.35))
    for snr, c in zip(snrs, ("#1F1F1F", "#6F6F6F", "#A8A8A8")):
        if snr in d["ldpc"]:
            ax.plot(d["ldpc"][snr], ias, color=c, lw=0.9, label=f"Code, {float(snr):g} dB")
    pr = d["prior"]
    curves = [("mg", "fused_tau0.5", r"Masked, $\tau=0.5$, later calls", PRIOR_STY["mg"][1], "D", "-", None),
              ("mg", "lik_tau0.5", r"Masked, $\tau=0.5$, first call", PRIOR_STY["mg"][1], None, (0, (4, 1.5)), None),
              ("ar", "fused", "Raster, decisions", PRIOR_STY["ar"][1], "s", "-", "white"),
              ("mg", "true", "Masked, true tokens", "#000000", None, (0, (3, 2)), None),
              ("mg", "free", "Masked, no context", "#8C8C8C", None, (0, (1, 1.2)), None)]
    for p_, k, lab, c, mk, ls, mfc in curves:
        if p_ in pr and k in pr[p_]:
            ax.plot(ias, pr[p_][k], color=c, marker=mk, ls=ls, label=lab, ms=2.6, mfc=mfc or c, mec=c,
                    lw=1.1 if mk else 0.8)
    for r in json.load(open(C.res("receivers", "turbo256__imagenetv2__cond__n128_trace.json")))["rows"]:
        if abs(r["snr_db"] - traj_snr) < 1e-6 and "mg" in r.get("mi_trace", {}):
            t = r["mi_trace"]["mg"]
            xs, ys = [t["mi_in"][0]], [0.0]
            for a_, b_ in zip(t["mi_in"], t["mi_out"]):
                xs += [a_, a_]
                ys += [ys[-1], b_]
                xs.append(a_)
                ys.append(b_)
            ax.plot(xs, ys, color=PRIOR_STY["mg"][1], lw=0.6, ls="-", label=f"Measured trajectory, {traj_snr:g} dB")
    ax.set_xlim(0.55, 1.0)   # the region where the curves meet (the true-context curve starts at I_A = 0)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel(r"$I_A$ of the prior, $I_E$ of the code")
    ax.set_ylabel(r"$I_E$ of the prior, $I_A$ of the code")
    hs, ls_ = ax.get_legend_handles_labels()
    code = [(h_, l_) for h_, l_ in zip(hs, ls_) if l_.startswith("Code")]
    rest = [(h_, l_) for h_, l_ in zip(hs, ls_) if not l_.startswith("Code")]
    first = ax.legend(*zip(*code), loc="upper left", fontsize=7, handlelength=2.0)   # empty above the dashed line
    ax.add_artist(first)
    ax.legend(*zip(*rest), loc="upper center", bbox_to_anchor=(0.5, -0.20), fontsize=7, ncol=2, handlelength=2.0,
              columnspacing=0.8)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.979, bottom=0.335)
    save(fig, out / "fig8_exit.eps")


def exit_area(name, prior, key):
    d = json.load(open(C.res("exit", name)))
    return area(d["ias"], d["prior"][prior][key])


def measured_gain(pattern, method, n_img, bp_ref=None):
    """Threshold gain of a receiver over BP of the same run, or over bp_ref when the grid of the run ends below the
    threshold of BP (the tau and prior-size runs on 256 of the class-conditional test images)."""
    by = rows_of(pattern)
    if "separate" not in by or method not in by:
        return None
    s_ = sorted(by["separate"])
    floor = 0.5 / (n_img * 256)
    a = crossing(s_, [by["separate"][x]["ter"] for x in s_], floor=floor)
    if a is None:
        a = bp_ref
    b = crossing(sorted(by[method]), [by[method][x]["ter"] for x in sorted(by[method])], floor=floor)
    return None if a is None or b is None else a - b


def gain_pairs():
    """(first-call estimate, later-call estimate, measured gain, configuration, prior) for the 26 configurations with
    measured transfer functions: the threshold gains over BP that (21) gives with the area of the first-call and of
    the later-call transfer function, and the measured gain."""
    keys = {"ar": ("lik", "fused"), "ra": ("lik_tau0.5", "fused_tau0.5"), "mg": ("lik_tau0.5", "fused_tau0.5")}
    ex2 = "exit256__imagenetv2__cond__n64_exit2.json"
    cfgs = []
    for pat, n_img, M, R, grp in (("turbo256__imagenetv2__cond__n512_main_p*.json", 512, 4, 0.5, "QPSK 1/2"),
                                  ("turbo256__imagenetv2__cond__n512__16qam_r0.667_main_p*.json", 512, 16, 2 / 3,
                                   "16QAM 2/3"),
                                  ("turbo256__imagenetv2__cond__n256__qpsk_r0.667_se_p*.json", 256, 4, 2 / 3,
                                   "QPSK 2/3"),
                                  ("turbo256__imagenetv2__cond__n256__16qam_r0.5_se_p*.json", 256, 16, 0.5,
                                   "16QAM 1/2")):
        for pr in ("ar", "ra", "mg"):
            cfgs.append((ex2, pr, keys[pr], pat, f"turbo_{pr}", n_img, M, R, grp))
    for t in ("0.3", "0.7", "0.9"):
        for pr in ("ra", "mg"):
            cfgs.append((ex2, pr, (f"lik_tau{t}", f"fused_tau{t}"), f"turbo256__imagenetv2__cond__n256_tau{t}.json",
                         f"turbo_{pr}", 256, 4, 0.5, r"$\tau$"))
    for tag in ("mgT", "mgS"):
        cfgs.append((f"exit256__imagenetv2__cond__n64_exit_{tag}.json", "mg", keys["mg"],
                     f"turbo256__imagenetv2__cond__n256_{tag}.json", "turbo_mg", 256, 4, 0.5, "size"))
    for name in ("imagenetv2", "coco"):
        for pr in ("ar", "ra", "mg"):
            cfgs.append((f"exit256__{name}__uncond__n64_exit_uncond.json", pr, keys[pr],
                         f"turbo256__{name}__uncond__n512_main_p*.json", f"turbo_{pr}", 512, 4, 0.5, "no label"))
    by = rows_of("turbo256__imagenetv2__cond__n512_main_p*.json")
    s_ = sorted(by["separate"])
    bp_ref = crossing(s_, [by["separate"][x]["ter"] for x in s_], floor=0.5 / (512 * 256))
    out, cache = [], {}
    for ex, pr, (k1, k2), pat, meth, n_img, M, R, grp in cfgs:
        A1, A2 = exit_area(ex, pr, k1), exit_area(ex, pr, k2)
        g = measured_gain(pat, meth, n_img, bp_ref if "n256" in pat and "cond" in pat and "_se_" not in pat else None)
        if g is None:
            continue
        nc = int(round(3584 / R / math.log2(M)))
        if (M, nc) not in cache:
            cache[(M, nc)] = capacity.finite_threshold(3584, nc, M)
        lo, hi = (cache[(M, nc)] - capacity.finite_threshold(256 * 14 * (1 - A), nc, M) for A in (A1, A2))
        out.append((lo, hi, g, grp, pr))
    return out


def fig9_pred(out):
    """Threshold gain estimated by (21) from the area of the first-call and later-call transfer functions versus the
    measured gain, for the 26 configurations on the degree-3 code."""
    pairs = gain_pairs()
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    marks = {"QPSK 1/2": "o", "16QAM 2/3": "s", "QPSK 2/3": "^", "16QAM 1/2": "v", r"$\tau$": "D", "size": "P",
             "no label": "X"}
    seen = set()
    for lo, hi, g, grp, pr in pairs:
        c = PRIOR_STY[pr][1]
        ax.plot([g, g], [lo, hi], color=c, lw=0.5)
        ax.plot([g], [hi], ls="none", marker=marks[grp], mfc="white", mec=c, ms=3.0, mew=0.6)
        ax.plot([g], [lo], ls="none", marker=marks[grp], mfc=c, mec="#000000", mew=0.4, ms=4.0)
        seen.add(grp)
    top = max(max(h for _, h, *_ in pairs), max(g for _, _, g, *_ in pairs)) * 1.06
    ax.plot([0, top], [0, top], color="#000000", ls=(0, (3, 2)), lw=0.7)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_xlabel("Measured gain over BP (dB)")
    ax.set_ylabel("Estimated gain over BP (dB)")
    shapes = [Line2D([], [], ls="none", marker=marks[g], mfc="0.65", mec="#000000", mew=0.4, ms=4.0, label=g)
              for g in marks if g in seen]
    colors = [Line2D([], [], ls="none", marker="s", mfc=PRIOR_STY[p][1], mec=PRIOR_STY[p][1], ms=4.5,
                     label=PRIOR_STY[p][0]) for p in ("ar", "ra", "mg")]
    first = ax.legend(handles=shapes, loc="upper left", fontsize=7, ncol=1, handletextpad=0.3, borderpad=0.3,
                      labelspacing=0.2)
    ax.add_artist(first)
    ax.legend(handles=colors, loc="lower right", fontsize=7, handletextpad=0.3)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.969, bottom=0.167)
    save(fig, out / "fig9_pred.eps")
    err = np.array([lo - g for lo, hi, g, *_ in pairs])
    over = np.array([hi - g for lo, hi, g, *_ in pairs])
    print(f"Fig. 9: {len(pairs)} configurations, first-call estimate minus measured: rms "
          f"{np.sqrt((err ** 2).mean()):.3f}"
          f" dB, max |.| {np.abs(err).max():.3f} dB; later-call estimate minus measured {over.min():+.2f} to "
          f"{over.max():+.2f} dB")


def gains_vs_se():
    """Measured threshold gains over BP of TokTurbo at four spectral efficiencies (class-conditional priors on
    ImageNetV2)."""
    runs = (("n512_main_p*", 1.0, 512), ("n256__qpsk_r0.667_se_p*", 4 / 3, 256), ("n256__16qam_r0.5_se_p*", 2.0, 256),
            ("n512__16qam_r0.667_main_p*", 8 / 3, 512))
    meas = {}
    for pat, se, n_img in runs:
        by = rows_of(f"turbo256__imagenetv2__cond__{pat}.json")
        s_ = sorted(by["separate"])
        sep = crossing(s_, [by["separate"][x]["ter"] for x in s_], floor=0.5 / (n_img * 256))
        for pr in ("ar", "ra", "mg"):
            m = f"turbo_{pr}"
            if m in by and sep is not None:
                t = crossing(s_, [by[m][x]["ter"] for x in s_], floor=0.5 / (n_img * 256))
                if t is not None:
                    meas.setdefault(pr, []).append((se, sep - t))
    return meas


def fig10_robust(out):
    """(a) Threshold gain over BP versus R m (class-conditional priors); (b) TER under Rayleigh fast fading
    (unconditional priors, QPSK, rate 1/2)."""
    fig, axs = plt.subplots(1, 2, figsize=(COL, 2.1))
    meas = gains_vs_se()
    for pr, (lab, c, mk, ls) in PRIOR_STY.items():
        if pr in meas:
            xs, ys = zip(*sorted(meas[pr]))
            axs[0].plot(xs, ys, color=c, marker=mk, ls=ls, lw=0.8, mfc="white" if pr_open(lab) else c, mec=c, ms=3.4)
    axs[0].set_xticks([1, 4 / 3, 2, 8 / 3])
    axs[0].set_xticklabels(["1", "1.33", "2", "2.67"])
    axs[0].set_xlim(0.8, 2.87)
    axs[0].set_ylim(0, 1.25)
    axs[0].set_xlabel(r"$Rm$ (bits per channel use)")
    axs[0].set_ylabel("Threshold gain over BP (dB)")
    axs[0].set_title("(a) Spectral efficiency", pad=3)
    by = rows_of("turbo256__imagenetv2__uncond__n512_rayleigh_p*.json")
    fad = ["separate", "oneshot_mg", "turbo_ar", "turbo_mg"]
    C.plot_ter(axs[1], by, fad)
    axs[1].set_xlim(1.35, 4.05)
    axs[1].set_ylabel("Token error rate")
    axs[1].set_title("(b) Rayleigh fading", pad=3)
    keys = ["separate", "oneshot_mg", "turbo_ar", "turbo_ra", "turbo_mg"]
    hs = [Line2D([], [], color=STY[k][1], marker=STY[k][2], ls=STY[k][3], mfc=STY[k][4] or STY[k][1], mec=STY[k][1])
          for k in keys]
    C.legend_below(fig, hs, [STY[k][0] for k in keys])
    fig.subplots_adjust(left=0.12, right=0.98, top=0.92, bottom=0.40, wspace=0.48)
    save(fig, out / "fig10_robust.eps")
    print("Fig. 10: gains over BP versus Rm",
          {k: [(round(a, 2), round(b, 2)) for a, b in sorted(v)] for k, v in meas.items()})


def per_image_imagenetv2():
    """Per-image thresholds on ImageNetV2 (unconditional priors) with the censored images sent again down to
    -2.0 dB, and the code length of every image."""
    sel, d = C.per_image_thresholds(["errors256__imagenetv2__uncond__n512_main_p*.npz",
                                     "errors256__imagenetv2__uncond__n61_cens_*.npz"])
    d["h"] = json.load(open(C.res("code_length", "per_image_imagenetv2_uncond.json")))["bits_per_token"]
    return d


def fig11_perimage(out):
    """Per-image threshold on ImageNetV2 versus the code length of the image under the raster prior."""
    d = per_image_imagenetv2()
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    C.perimage_axes(ax, d)
    ax.set_ylim(-2.2, 1.9)
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0), columnspacing=0.8, fontsize=7)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.84, bottom=0.22)
    save(fig, out / "fig11_perimage.eps")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(C.R))
    ap.add_argument("--out", default=str(C.ROOT / "runs" / "paper"))
    a = ap.parse_args()
    C.set_results(a.results)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig1_motivation(out)
    fig4_ter(out)
    fig5_quality(out)
    fig7_rel(out)
    fig8_exit(out)
    fig9_pred(out)
    fig10_robust(out)
    fig11_perimage(out)


if __name__ == "__main__":
    main()
