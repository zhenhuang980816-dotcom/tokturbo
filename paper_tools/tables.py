# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Tables I to IV of the paper and Table V of the supplementary material as LaTeX table bodies, and the numbers of the
text of both in numbers.json, from the result folder. Thresholds are the Es/N0 at a token error rate of 1e-2 with 95%
bootstrap intervals over images (repetitions of an image, Kodak x 8, are resampled together).
  python paper_tools/tables.py [--results paper_results] [--out runs/paper]
"""
import argparse
import json
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from common import crossing, json_thr, metrics_rows, paired_gain, thresholds, val  # noqa: E402
from tokturbo.exit_chart import CodeCurves, area, calibrate_delta, context_model, tunnel_threshold  # noqa: E402

COLUMNS = [  # (name, sweep) of the seven columns of Table I
    ("ImageNetV2", "errors256__imagenetv2__uncond__n512_main_p*.npz"),
    ("ImageNetV2, label", "errors256__imagenetv2__cond__n512_main_p*.npz"),
    ("COCO", "errors256__coco__uncond__n512_main_p*.npz"),
    ("Kodak", "errors256__kodak__uncond__n192_main_p*.npz"),
    ("ImageNetV2, label, 16QAM", "errors256__imagenetv2__cond__n512__16qam_r0.667_main_p*.npz"),
    ("COCO, 16QAM", "errors256__coco__uncond__n256__16qam_r0.667_main_p*.npz"),
    ("ImageNetV2, label, 384", "errors384__imagenetv2__cond__n256_main_p*.npz"),
]
ROWS = [  # (group label, prior label, receiver) of Table I
    ("BP only", "none", "separate"),
    ("One-shot fusion", "raster", "oneshot_ar"), ("", "any-order", "oneshot_ra"), ("", "masked", "oneshot_mg"),
    ("Token-domain iteration", "raster", "iter_ar"), ("", "any-order", "iter_ra"), ("", "masked", "iter_mg"),
    ("Gating and completion", "masked", "fill_mg"), ("CRC erasure and completion", "masked", "crc_mg"),
    ("TokTurbo", "raster", "turbo_ar"), ("", "any-order", "turbo_ra"), ("", "masked", "turbo_mg")]
ABLATIONS = [  # (variant, setting, run) of Table II
    ("TokTurbo", r"colored, $\tau=0.5$", "abl_col_t05"),
    ("w/o leave-out", r"single pass, $\tau=0.5$", "abl_single_t05"),
    ("w/o gate", r"colored, $\tau=0$", "abl_col_t0"), ("w/o both", r"single pass, $\tau=0$", "abl_single_t0"),
    ("w/o context", "empty", "abl_free")]
DEGREE4 = [  # (label, LaTeX label, degree-4 errors, degree-3 errors) of Table V
    ("ImageNetV2", "ImageNetV2", "errors256__imagenetv2__uncond__n512_dv4_p*.npz",
     "errors256__imagenetv2__uncond__n512_main_p*.npz"),
    ("ImageNetV2, label", "ImageNetV2$^{\\dagger}$", "errors256__imagenetv2__uncond__n512_dv4_p*.npz",
     "errors256__imagenetv2__cond__n512_main_p*.npz"),
    ("COCO", "COCO", "errors256__coco__uncond__n512_dv4.npz", "errors256__coco__uncond__n512_main_p*.npz"),
    ("Kodak", "Kodak", "errors256__kodak__uncond__n192_dv4.npz", "errors256__kodak__uncond__n192_main_p*.npz"),
    ("ImageNetV2, label, 16QAM", "ImageNetV2$^{\\dagger}$, 16QAM",
     "errors256__imagenetv2__cond__n512__16qam_r0.667_dv4.npz",
     "errors256__imagenetv2__cond__n512__16qam_r0.667_main_p*.npz"),
    ("COCO, 16QAM", "COCO, 16QAM", "errors256__coco__uncond__n256__16qam_r0.667_dv4.npz",
     "errors256__coco__uncond__n256__16qam_r0.667_main_p*.npz"),
    ("ImageNetV2, label, 384", "ImageNetV2$^{\\dagger}$, $384\\times384$", "errors384__imagenetv2__cond__n256_dv4.npz",
     "errors384__imagenetv2__cond__n256_main_p*.npz"),
    ("Rayleigh fading", "ImageNetV2, fading", "errors256__imagenetv2__uncond__n512_rayleigh_dv4.npz",
     "errors256__imagenetv2__uncond__n512_rayleigh_p*.npz"),
]
EXIT2 = "exit256__imagenetv2__cond__n64_exit2.json"


def span(vals):
    vals = [v for v in vals if v is not None]
    return [min(vals), max(vals)]


def r2(v):
    return round(v, 2) if isinstance(v, float) else None


def fmt(e, ci=False, bold=False):
    if not e or e.get("thr") is None:
        return "above grid" if e else ""
    if e["thr"] == "below":
        return f"$<{e['grid'][0]:g}$"
    s = f"{e['thr']:.2f}" if e["thr"] >= 0 else f"${e['thr']:.2f}$"
    if bold:
        s = f"\\textbf{{{s}}}"
    if ci and e.get("ci"):
        s += f" [{e['ci'][0]:.2f}, {e['ci'][1]:.2f}]"
    return s


def cell(v, bold=False):
    """A threshold of json_thr(): a float, 'below' the grid or ('above', last Es/N0)."""
    if v is None:
        return ""
    if isinstance(v, (tuple, list)):
        return f"$>{v[1]:g}$"
    if v == "below":
        return "$<$grid"
    return f"\\textbf{{{v:.2f}}}" if bold else f"{v:.2f}"


def table1():
    """Table I: thresholds of every receiver in the seven columns, the interval for the main data set (first column),
    bold for the lowest threshold of every column at two decimals."""
    cols = [thresholds(pat) for _, pat in COLUMNS]
    best = [min(r2(val(t.get(k))) for _, _, k in ROWS if val(t.get(k)) is not None) for t in cols]
    lines = []
    for g, lab, k in ROWS:
        cells = [fmt(t.get(k), ci=(j == 0), bold=val(t.get(k)) is not None and r2(val(t[k])) == b)
                 for j, (t, b) in enumerate(zip(cols, best))]
        if g in ("One-shot fusion", "TokTurbo"):
            lines.append("\\midrule")
        lines.append(f"{g} & {lab} & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines), cols


def table2():
    """Table II: the ablations of RCC on 256 class-conditional ImageNetV2 test images (QPSK, rate 1/2), and the exact
    leave-one-out context against the colored context on 16 of them, bold for the lowest threshold of every block."""
    out = {}
    for lab, _, tag in ABLATIONS:
        pat = f"turbo256__imagenetv2__cond__n256_{tag}.json"
        out[lab] = {"any-order": json_thr(pat, "turbo_ra", 256), "masked": json_thr(pat, "turbo_mg", 256)}
    best = {p: min(r2(v[p]) for v in out.values() if isinstance(v[p], float)) for p in ("any-order", "masked")}
    rows = [f"{lab} & {setting} & " + " & ".join(cell(out[lab][p], r2(out[lab][p]) == best[p])
                                                  for p in ("any-order", "masked")) + " \\\\"
            for lab, setting, _ in ABLATIONS]
    c16, l16 = (json_thr(f"turbo256__imagenetv2__cond__n16_abl_{k}.json", "turbo_mg", 16) for k in ("col16", "loo"))
    b16 = min(r2(c16), r2(l16))
    rows += ["\\midrule", r"\multicolumn{4}{l}{\textit{On 16 of these images:}} \\",
             r"TokTurbo & colored, 4 passes & & " + cell(c16, r2(c16) == b16) + " \\\\",
             r"Exact leave-one-out & 256 passes & & " + cell(l16, r2(l16) == b16) + " \\\\"]
    out["16 images"] = {"TokTurbo": c16, "exact leave-one-out": l16}
    out["BP only"] = json_thr("turbo256__imagenetv2__cond__n256_abl_col_t05.json", "separate", 256)
    return "\n".join(rows), out


def table3():
    """Table III: thresholds on 256 validation images of ImageNetV2 (class labels, QPSK, rate 1/2) for the reliability
    threshold tau and the scale gamma, bold for the lowest threshold of every prior."""
    spec = (("0.3", "0.8"), ("0.5", "0.6"), ("0.5", "0.8"), ("0.5", "1.0"), ("0.7", "0.8"))
    out = {f"tau {t}, gamma {g}": {p: json_thr(f"turbo256__imagenetv2__cond__n256_val_t{t}_g{g}.json", f"turbo_{p}",
                                               256) for p in ("ra", "mg")} for t, g in spec}
    best = {p: min(r2(v[p]) for v in out.values()) for p in ("ra", "mg")}
    lines = []
    for t, g in spec:
        v = out[f"tau {t}, gamma {g}"]
        lines.append(f"{t} & {g} & " + " & ".join(cell(v[p], r2(v[p]) == best[p]) for p in ("ra", "mg")) + " \\\\")
    return "\n".join(lines), out


def table4(snrs=(0.7, 0.9)):
    """Table IV: cost per image on ImageNetV2 (QPSK, rate 1/2) with the stopping rule, i.e. the first BP plus the mean
    number of calls of the prior times the time of one call (the one-shot fusion time per image in batches of 32) and
    of D BP iterations. Token-domain iteration, which has no stopping rule, is timed directly."""
    rows = C.raw_rows("turbo256__imagenetv2__uncond__n512_main_p*.json")
    by = {r["snr_db"]: r for r in rows}
    ms = {k: float(np.mean([r["ms_per_image"][k] for r in rows if k in r["ms_per_image"]]))
          for k in rows[0]["ms_per_image"]}
    bp_first = ms["separate"]
    bp_round = bp_first * 30 / 200
    res = {"call_ms": {p: ms.get(f"oneshot_{p}") for p in ("ar", "ra", "mg")}, "bp_ms": bp_first, "rows": {},
           "iter_ms": {x: by[x]["ms_per_image"]["iter_mg"] for x in snrs}}
    lines = ["BP only & & & " + " & ".join(f"0 & {bp_first:.1f}" for _ in snrs) + " \\\\",
             f"Token-domain iteration & masked & {res['call_ms']['mg']:.1f} & " +
             " & ".join(f"& {res['iter_ms'][x]:.0f}" for x in snrs) + " \\\\"]
    for p, lab in (("ar", "raster"), ("ra", "any-order"), ("mg", "masked")):
        call = res["call_ms"][p]
        cells = []
        for x in snrs:
            c = by[x]["turbo_rounds"][p]["mean"]
            tot = bp_first + c * (call + bp_round)
            res["rows"].setdefault(p, {})[x] = {"calls": c, "unsolved": by[x]["turbo_rounds"][p]["unsolved"], "ms": tot}
            cells.append(f"{c:.2f} & {tot:.0f}")
        lines.append(("TokTurbo" if p == "ar" else "") + f" & {lab} & {call:.1f} & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines), res


def table5():
    """Table V of the supplementary material: BP and TokTurbo with the masked prior on the codes with information-node
    degrees 3 and 4, and the gain of TokTurbo over BP with each receiver on its better code. BP does not use the prior
    and sees the same noise in both ImageNetV2 rows, so the class-conditional row takes BP on degree 4 from the
    unconditional run, and TokTurbo was not run on degree 4 in that row and at 384 x 384 pixels."""
    res, lines = {}, []
    for lab, tex, pat4, pat3 in DEGREE4:
        t4, t3 = thresholds(pat4), thresholds(pat3)
        row = {"bp3": t3.get("separate"), "bp4": t4.get("separate"), "tt3": t3.get("turbo_mg"),
               "tt4": None if lab == "ImageNetV2, label" else t4.get("turbo_mg")}
        bps = [v for v in (val(row["bp3"]), val(row["bp4"])) if v is not None]
        tts = [v for v in (val(row["tt3"]), val(row["tt4"])) if v is not None]
        row["best_vs_best"] = min(bps) - min(tts)
        res[lab] = row
        f = lambda e: "" if val(e) is None else f"{val(e):.2f}"  # noqa: E731
        lines.append(f"{tex} & {f(row['bp3'])} & {f(row['bp4'])} & {f(row['tt3'])} & {f(row['tt4'])} & "
                     f"{row['best_vs_best']:.2f} \\\\")
    return "\n".join(lines), res


def gains_by_column(cols, entries=False):
    """Gain over BP of every receiver in every column of Table I, including the variants of Section V-C, or with
    entries=True the difference of the two thresholds at two decimals, as the text reads the gains off Table I."""
    out = {}
    for (name, _), t in zip(COLUMNS, cols):
        sep = val(t["separate"])
        out[name] = {k: round(r2(sep) - r2(val(v)), 2) if entries else sep - val(v) for k, v in t.items()
                     if not k.startswith("_") and k != "separate" and val(v) is not None}
    return out


def tunnel(codes_file, bp, curves):
    """Tunnel condition (15) with delta calibrated on the threshold bp of BP of the same code: the threshold of the code
    alone and that of the closed loop with every given transfer function of the prior."""
    d = json.load(open(C.res("exit", codes_file)))
    codes = CodeCurves(d["ldpc"], d["ias"])
    eps = calibrate_delta(codes, bp)
    out = {"delta": eps, "BP": tunnel_threshold(np.zeros(len(d["ias"])), codes, eps)}
    for name, (p, k) in curves.items():
        out[name] = tunnel_threshold(np.array(d["prior"][p][k]), codes, eps)
    return out


def section_v_d(cols, abl):
    """Validation of the EXIT analysis: Proposition 1 on the real BP output, the context model (17), the area relation
    (20), the measured trajectory, the gain prediction (21) and the tunnel condition (15)."""
    from figures import gain_pairs
    rows = json.load(open(C.res("exit", "theory_rho.json")))
    ia = np.array([r["ia"] for r in rows])
    rho, wr = np.array([r["rho_0.5"] for r in rows]), np.array([r["wrong_0.5"] for r in rows])
    trace = json.load(open(C.res("receivers", "turbo256__imagenetv2__cond__n128_trace.json")))["rows"]
    mi, rel, wrong = [], [], []
    for r in trace:
        fc = r.get("first_call", {}).get("mg")
        if fc:
            mi += fc["mi_hist"]
            rel += fc["rel_0.5"]
            wrong += fc["wrong_0.5"]
    mi, rel, wrong = map(np.array, (mi, rel, wrong))
    dev_rel, dev_wrong = [], []
    edges = np.arange(0.5, 1.0001, 0.05)   # the bins of Fig. 7
    for a_, b_ in zip(edges[:-1], edges[1:]):
        k = (mi >= a_) & (mi < b_) if b_ < 1 else (mi >= a_)
        x = mi[k].mean() if k.sum() else 0
        if k.sum() >= 5 and x >= 0.6:
            dev_rel.append(abs(rel[k].mean() - np.interp(x, ia, rho)))
            dev_wrong.append(abs(wrong[k].sum() / rel[k].sum() - np.interp(x, ia, wr / np.maximum(rho, 1e-12))))
    d = json.load(open(C.res("exit", EXIT2)))
    ce = {}
    for name in ("ce256_raster_anyorder.json", "ce256_mgB.json"):
        d_ = json.load(open(C.res("code_length", name)))["imagenetv2:cond"]
        ce.update({k: v["bits_per_token"] for k, v in d_.items() if isinstance(v, dict)})
    areas = {p: {"area, true context": area(d["ias"], d["prior"][p]["true"]),
                 "1 - h/b": 1 - ce["ar_raster" if p == "ar" else f"{p}_colored"] / 14} for p in ("ar", "ra", "mg")}
    traj = next(r["mi_trace"]["mg"] for r in trace if abs(r["snr_db"] - 0.7) < 1e-6)
    pairs = gain_pairs()
    first = np.array([lo - g for lo, hi, g, *_ in pairs])
    later = np.array([hi - g for lo, hi, g, *_ in pairs])
    # tunnel condition: the class-conditional priors and the thresholds tau, with the first-call and the later-call
    # transfer functions, against the thresholds measured on the 512 test images (priors) and on 256 of them (tau)
    bp_cond = val(cols[1]["separate"])
    tun = {}
    for call, (k_ar, k_t) in (("first call", ("lik", "lik_tau")), ("later calls", ("fused", "fused_tau"))):
        curves = {"raster": ("ar", k_ar)}
        curves.update({f"{lab}, tau {t}": (p, f"{k_t}{t}") for p, lab in (("ra", "any-order"), ("mg", "masked"))
                       for t in ("0.3", "0.5", "0.7", "0.9")})
        tun[call] = tunnel(EXIT2, bp_cond, curves)
    measured = {"512 images": {lab: val(cols[1][f"turbo_{p}"]) for p, lab in (("ar", "raster"), ("ra", "any-order"),
                                                                              ("mg", "masked"))},
                "256 images": {}}
    for t in ("0.3", "0.5", "0.7", "0.9"):
        for p, lab in (("ra", "any-order"), ("mg", "masked")):
            measured["256 images"][f"{lab}, tau {t}"] = (abl["TokTurbo"][lab] if t == "0.5" else json_thr(
                f"turbo256__imagenetv2__cond__n256_tau{t}.json", f"turbo_{p}", 256))
    return {
        "Proposition 1, largest deviation of the BP output at I_A >= 0.6": {"reliable fraction": max(dev_rel),
                                                                             "wrong among reliable": max(dev_wrong)},
        "context model (17), rms deviation of the later-call transfer function (bits)":
            {p: context_model(d, p, "fused_tau0.5")["correct"] for p in ("ra", "mg")},
        "area relation (20), class-conditional priors": areas,
        "area relation (20), largest deviation": max(abs(v["area, true context"] - v["1 - h/b"])
                                                      for v in areas.values()),
        "trajectory at 0.7 dB, calls until the code output reaches 0.99": 1 + next(
            i for i, v in enumerate(traj["mi_in"]) if v >= 0.99),
        "trajectory at 0.7 dB": traj,
        "gain prediction (21)": {"configurations": len(pairs), "first-call estimate, rms error (dB)":
                                 float(np.sqrt(np.mean(first ** 2))), "later-call estimate minus measured (dB)":
                                 [float(later.min()), float(later.max())]},
        "tunnel condition (15)": {"thresholds": tun, "measured": measured},
    }


def per_image_numbers(d):
    """Statistics of the per-image thresholds of BP and of TokTurbo with the masked prior."""
    h = np.array(d["h"])
    bp, mg = np.array(d["separate"], float), np.array(d["turbo_mg"], float)
    cen = np.array(d["turbo_mg_censored"], bool)
    both = ~np.isnan(mg) & ~np.isnan(bp)
    g = bp - mg
    out = {"images": int(len(mg)), "BP not decoded within the grid": int(np.isnan(bp).sum()),
           "lowered by TokTurbo": int(np.sum(mg[both] < bp[both]) + np.sum(np.isnan(bp) & ~np.isnan(mg))),
           "lowered among the images that BP decodes": int(np.sum(mg[both] < bp[both])),
           "correlation with the code length, masked": float(np.corrcoef(h[both & ~cen], mg[both & ~cen])[0, 1]),
           "correlation with the code length, BP": float(np.corrcoef(h[both], bp[both])[0, 1]),
           "gain by code length (bits per token)": {}}
    for lo, hi in ((0, 9), (9, 10), (10, 11), (11, 12), (12, 14)):
        k = (h >= lo) & (h < hi) & both
        out["gain by code length (bits per token)"][f"[{lo},{hi})"] = {
            "images": int(k.sum()), "mean": float(np.mean(g[k])), "max": float(np.max(g[k]))}
    return out


def worked_example():
    """The worked example of Fig. 3 and Section III: one call of SSP on one token, and the reliable and correct
    tokens of the image after BP and after every call."""
    ex = json.load(open(C.res("example", "worked_example.json")))
    tk, m = ex["token"], ex["maps"]
    lik = dict(zip(tk["likelihood"]["index"], tk["likelihood"]["prob"]))
    j = 14 - (tk["true"] ^ tk["bp_decision"]).bit_length()   # the bit in which the two indices differ, from the MSB

    def comp(rel, cor):
        rel, cor = np.array(rel, bool), np.array(cor, bool)
        return {"reliable, correct": float((rel & cor).mean()), "reliable, wrong": float((rel & ~cor).mean()),
                "unreliable": float((~rel).mean()), "correct": float(cor.mean())}
    return {"image, Es/N0 (dB)": [ex["image"], ex["snr"]],
            "likelihoods of the BP decision and of the true index": [lik[tk["bp_decision"]], lik[tk["true"]]],
            "bit in which they differ (1 = most significant)": j + 1, "its input LLR": tk["Lambda"][j],
            "posterior of the true index": tk["posterior"]["p_true"], "extrinsic LLR of that bit": tk["E"][j],
            "reliable fraction of the first context": float(np.mean(m["rel_lik"])),
            "codeword found after call": ex["done_call"],
            "tokens after BP (first context) and after every call": [comp(m["rel_lik"], m["bp_correct"])] + [
                comp(r, c) for r, c in zip(m["rel"], m["correct"])]}


def numbers(cols, abl, tau, cost, deg4):
    from figures import gains_vs_se, per_image_imagenetv2
    from supplement import per_image_coco
    out = {}
    g, ge = gains_by_column(cols), gains_by_column(cols, entries=True)
    q = 1 - NormalDist().cdf(10 ** (0.6 / 20))   # bit error probability of a QPSK hard decision at 0.6 dB
    ce = json.load(open(C.res("code_length", "ce256_raster_anyorder.json")))["imagenetv2:uncond"]["ar_raster"]
    out["Section III, worked example (Fig. 3)"] = worked_example()
    out["Section I"] = {"tokens with all 14 hard decisions correct, QPSK at 0.6 dB": (1 - q) ** 14,
                        "cross-entropy of the raster prior on ImageNetV2 (bits per token)": ce["bits_per_token"],
                        "redundant fraction of the token bits": 1 - ce["bits_per_token"] / 14}
    qpsk3 = ["ImageNetV2", "COCO", "Kodak"]
    out["Section V-B"] = {
        "gain over BP by column": g,
        "TokTurbo, any-order and masked, QPSK without labels": span([ge[n][k] for n in qpsk3
                                                                    for k in ("turbo_ra", "turbo_mg")]),
        "TokTurbo, largest gain with 16QAM": max(ge[n][k] for n in ("ImageNetV2, label, 16QAM", "COCO, 16QAM")
                                                 for k in ("turbo_ra", "turbo_mg")),
        "TokTurbo, any-order and masked, COCO with 16QAM": span([ge["COCO, 16QAM"][k]
                                                                 for k in ("turbo_ra", "turbo_mg")]),
        "token-domain receivers, largest gain": max(ge[n][k] for n in ge for k in ge[n]
                                                    if k.startswith(("oneshot", "iter"))),
        "any-order against masked, largest difference": round(max(abs(ge[n]["turbo_ra"] - ge[n]["turbo_mg"])
                                                                  for n in ge if "turbo_ra" in ge[n]), 2),
        "raster prior": span([ge[n]["turbo_ar"] for n in ge]),
        "class label, lower threshold (entries of Table I)": {p: round(r2(val(cols[0][f"turbo_{p}"])) -
                                                                    r2(val(cols[1][f"turbo_{p}"])), 2)
                                                              for p in ("ar", "ra", "mg")},
        "paired gains on ImageNetV2 with 95% intervals": {k: paired_gain(COLUMNS[0][1], "separate", k)
                                                          for k in ("turbo_ar", "turbo_ra", "turbo_mg")},
    }
    tok, vq = metrics_rows("metrics256__imagenetv2__uncond__n512_main_p*.json")
    t_mg, t_bp = C.first_within(tok, "turbo_mg", vq, "lpips"), C.first_within(tok, "separate", vq, "lpips")
    out["Section V-B, quality"] = {"error-free tokens": vq, "LPIPS within 0.01 of error-free tokens from (dB)":
                                   {"TokTurbo, masked": t_mg, "BP only": t_bp, "difference": t_bp - t_mg}}
    out["Section V-C"] = {
        "BP iterations of w/o prior": 200 + 14 * 30,
        "largest gain of w/o prior": max(ge[n]["seplong"] for n in ge if "seplong" in ge[n]),
        "largest gain of w/o feedback (token-domain iteration)": max(ge[n][k] for n in ge for k in ge[n]
                                                                     if k.startswith("iter")),
        "largest gain of w/o feedback, true context (masked prior)": max(ge[n]["genie_mg"] for n in ge),
        "w/o context": abl["w/o context"],
        "w/o leave-out minus TokTurbo, any-order": abl["w/o leave-out"]["any-order"] - abl["TokTurbo"]["any-order"],
        "w/o gate minus TokTurbo, any-order": abl["w/o gate"]["any-order"] - abl["TokTurbo"]["any-order"],
        "exact leave-one-out minus TokTurbo, 16 images": abl["16 images"]["exact leave-one-out"] - abl["16 images"][
            "TokTurbo"],
        "forward passes per call, exact leave-one-out over colored": 256 // 4,
    }
    out["Section V-D"] = section_v_d(cols, abl)
    se = gains_vs_se()
    fad = thresholds("errors256__imagenetv2__uncond__n512_rayleigh_p*.npz")
    out["Section V-E"] = {
        "masked prior sizes on the images of Table II": {
            "23M": json_thr("turbo256__imagenetv2__cond__n256_mgT.json", "turbo_mg", 256),
            "69M": json_thr("turbo256__imagenetv2__cond__n256_mgS.json", "turbo_mg", 256),
            "142M": abl["TokTurbo"]["masked"]},
        "gain over BP versus Rm (class labels)": {p: sorted(v) for p, v in se.items()},
        "masked prior over the four spectral efficiencies": span([b for _, b in se["mg"]]),
        "masked prior at 384 x 384 pixels": ge["ImageNetV2, label, 384"]["turbo_mg"],
        "Rayleigh fading, thresholds": {k: val(v) for k, v in fad.items() if not k.startswith("_")},
        "Rayleigh fading, masked prior": paired_gain("errors256__imagenetv2__uncond__n512_rayleigh_p*.npz",
                                                     "separate", "turbo_mg"),
        "better code, gain over BP": span([v["best_vs_best"] for v in deg4.values()]),
    }
    tv = {k: v for k, v in tau.items()}
    keep = [k for k in tv if not k.startswith("tau 0.7")]
    base = tv["tau 0.5, gamma 0.8"]
    out["Section V-F"] = {
        "largest change for tau 0.3 and 0.5 and gamma 0.6 to 1.0 (entries of Table III)": round(max(
            max(r2(tv[k][p]) for k in keep) - min(r2(tv[k][p]) for k in keep) for p in ("ra", "mg")), 2),
        "tau 0.7 against tau 0.5 (gamma 0.8)": {p: tv["tau 0.7, gamma 0.8"][p] - base[p] for p in ("ra", "mg")},
    }
    rows = C.raw_rows("turbo256__imagenetv2__uncond__n512_main_p*.json")
    snrs = [r["snr_db"] for r in rows]
    sep = crossing(snrs, [r["separate"]["ter"] for r in rows], floor=0.5 / (512 * 256))
    budget = {}
    for p in ("ar", "ra", "mg"):
        traj = np.array([r["turbo_ter_by_outer"][p] for r in rows])
        budget[p] = [crossing(snrs, list(traj[:, t]), floor=0.5 / (512 * 256)) for t in range(traj.shape[1])]
    out["Section V-F"]["threshold for a budget of T calls (ImageNetV2, unconditional priors)"] = {
        "BP only": sep, **{p: budget[p] for p in budget}}
    out["Section V-F"]["gain over BP with T = 4"] = {p: sep - budget[p][3] for p in ("ra", "mg")}
    out["Section V-G"] = per_image_numbers(per_image_imagenetv2())
    r7, r9 = cost["rows"]["mg"][0.7], cost["rows"]["mg"][0.9]
    out["Section V-H"] = {"calls of the masked prior at 0.7 and 0.9 dB": [r7["calls"], r9["calls"]],
                          "time of TokTurbo, masked, at 0.7 and 0.9 dB (ms)": [r7["ms"], r9["ms"]],
                          "time of token-domain iteration at 0.7 and 0.9 dB (ms)": [cost["iter_ms"][0.7],
                                                                                    cost["iter_ms"][0.9]],
                          "TokTurbo, masked, over token-domain iteration at 0.7 dB": r7["ms"] / cost["iter_ms"][0.7]}
    out["Supplementary material"] = supplement_numbers(cols, ge, deg4, rows, budget, sep)
    out["Supplementary material"]["S-V, per-image thresholds on COCO"] = per_image_numbers(per_image_coco())
    return out


def supplement_numbers(cols, g, deg4, rows, budget, sep):
    out = {}
    five = ["ImageNetV2, label", "COCO", "Kodak", "COCO, 16QAM", "ImageNetV2, label, 384"]   # Fig. 12
    out["S-I, gains in the five columns of Fig. 12"] = {
        "any-order and masked": span([g[n][k] for n in five for k in ("turbo_ra", "turbo_mg") if k in g[n]]),
        "raster": span([g[n]["turbo_ar"] for n in five]), "token-domain iteration, masked": span([g[n]["iter_mg"]
                                                                                                 for n in five])}
    out["S-I, thresholds of w/o feedback, true context (masked prior)"] = {n: val(t["genie_mg"])
                                                                          for (n, _), t in zip(COLUMNS, cols)}
    qpsk = [k for k in deg4 if "16QAM" not in k and "fading" not in k and k != "ImageNetV2, label"]
    out["S-I, Table V"] = {
        "degree 4 lowers BP, QPSK": span([val(deg4[k]["bp3"]) - val(deg4[k]["bp4"]) for k in qpsk]),
        "degree 4 lowers BP, 16QAM": span([val(deg4[k]["bp3"]) - val(deg4[k]["bp4"]) for k in deg4 if "16QAM" in k]),
        "gain on the better code": {k: v["best_vs_best"] for k, v in deg4.items()}}
    tok, vq = metrics_rows("metrics256__imagenetv2__uncond__n512_main_p*.json")
    out["S-II, ImageNetV2"] = {
        "error-free tokens": {k: vq[k] for k in ("dists", "clip")},
        "TokTurbo, masked, within 0.01 of error-free tokens from (dB)": {k: C.first_within(tok, "turbo_mg", vq, k)
                                                                        for k in ("dists", "clip")},
        "at 0.6 dB": {m: {k: tok[m][0.6][k] for k in ("dists", "clip")} for m in ("turbo_mg", "separate", "iter_mg")}}
    for name, n in (("coco", 512), ("kodak", 192)):
        tk, v = metrics_rows(f"metrics256__{name}__uncond__n{n}_main_p*.json")
        out[f"S-II, {name}"] = {"TokTurbo, masked, LPIPS within 0.01 of error-free tokens from (dB)":
                                C.first_within(tk, "turbo_mg", v, "lpips"), "BP only, LPIPS at 0.7 dB":
                                tk["separate"][0.7]["lpips"]}
    later = {}
    for name in ("imagenetv2", "coco"):
        d = json.load(open(C.res("exit", f"exit256__{name}__uncond__n64_exit_uncond.json")))
        later[f"{name}, unconditional"] = {p: area(d["ias"], d["prior"][p][k]) for p, k in
                                           (("ar", "fused"), ("ra", "fused_tau0.5"), ("mg", "fused_tau0.5"))}
    d2 = json.load(open(C.res("exit", EXIT2)))
    later["imagenetv2, class labels"] = {"mg": area(d2["ias"], d2["prior"]["mg"]["fused_tau0.5"])}
    sizes = {}
    for lab, f, ce in (("23M", "exit256__imagenetv2__cond__n64_exit_mgT.json", "ce256_mgT.json"),
                       ("69M", "exit256__imagenetv2__cond__n64_exit_mgS.json", "ce256_mgS.json"),
                       ("142M", EXIT2, "ce256_mgB.json")):
        d = json.load(open(C.res("exit", f)))
        h = json.load(open(C.res("code_length", ce)))["imagenetv2:cond"]["mg_colored"]["bits_per_token"]
        sizes[lab] = {"later call": area(d["ias"], d["prior"]["mg"]["fused_tau0.5"]),
                      "true context": area(d["ias"], d["prior"]["mg"]["true"]), "1 - h/b": 1 - h / 14}
    out["S-III, areas under the later-call transfer functions"] = later
    out["S-III, masked prior sizes"] = sizes
    d3, d4 = (json.load(open(C.res("exit", f"exit_code__imagenetv2__dv{k}.json"))) for k in (3, 4))
    ias = np.array(d3["ias"])
    c3, c4 = d3["ldpc"]["0.6"][0], d4["ldpc"]["0.6"][0]
    first = np.array(d3["prior"]["mg"]["lik_tau0.5"])
    higher = [s for s in sorted(d3["ldpc"], key=float) if d4["ldpc"][s][0] > d3["ldpc"][s][0]]
    bp3, bp4 = val(deg4["ImageNetV2"]["bp3"]), val(deg4["ImageNetV2"]["bp4"])
    t3 = tunnel("exit_code__imagenetv2__dv3.json", bp3, {"masked, first call": ("mg", "lik_tau0.5")})
    t4 = tunnel("exit_code__imagenetv2__dv4.json", bp4, {"masked, first call": ("mg", "lik_tau0.5")})
    out["S-III, codes of degrees 3 and 4"] = {
        "code output without a priori information at 0.6 dB": {"degree 3": c3, "degree 4": c4},
        "first-call transfer function of the masked prior at these inputs": {
            "degree 3": float(np.interp(c3, ias, first)), "degree 4": float(np.interp(c4, ias, first))},
        "degree 4 higher without a priori information from (dB)": float(higher[0]) if higher else None,
        "tunnel condition (15)": {"degree 3": t3, "degree 4": t4, "BP, degree 4 minus degree 3": t4["BP"] - t3["BP"],
                                  "closed loop, degree 4 minus degree 3": t4["masked, first call"] -
                                  t3["masked, first call"]}}
    calls = {p: {r["snr_db"]: r["turbo_rounds"][p]["mean"] for r in rows} for p in ("ar", "ra", "mg")}
    out["S-IV, calls of the prior"] = {
        "any-order and masked at 0 dB": [calls["ra"][0.0], calls["mg"][0.0]],
        "any-order and masked at 0.7 dB": [calls["ra"][0.7], calls["mg"][0.7]],
        "any-order and masked, largest from 1.2 dB on": max(calls[p][s] for p in ("ra", "mg") for s in calls[p]
                                                            if s >= 1.2),
        "raster at 0.7 dB": calls["ar"][0.7],
        "threshold with T = 4, 8 and 15": {p: [budget[p][3], budget[p][7], budget[p][14]] for p in budget},
        "raster, threshold with T = 11 and 15": [budget["ar"][10], budget["ar"][14]],
        "any-order and masked, gain of the 15th call": [budget[p][13] - budget[p][14] for p in ("ra", "mg")],
        "BP only": sep}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(C.R))
    ap.add_argument("--out", default=str(C.ROOT / "runs" / "paper"))
    a = ap.parse_args()
    C.set_results(a.results)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    body1, cols = table1()
    body2, abl = table2()
    body3, tau = table3()
    body4, cost = table4()
    body5, deg4 = table5()
    for name, body in (("table1_thresholds", body1), ("table2_ablations", body2), ("table3_parameters", body3),
                       ("table4_cost", body4), ("table5_degree4", body5)):
        (out / f"{name}.tex").write_text(body + "\n")
        print(f"{name}:\n{body}\n")
    js = {"Table I": {n: {k: v for k, v in t.items()} for (n, _), t in zip(COLUMNS, cols)}, "Table II": abl,
          "Table III": tau, "Table IV": cost, "Table V": deg4, "text": numbers(cols, abl, tau, cost, deg4)}
    json.dump(js, open(out / "numbers.json", "w"), indent=1, default=float)
    print("wrote", out / "numbers.json")


if __name__ == "__main__":
    main()
