# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Analysis of measured EXIT functions (Section IV and V-D).

  area             area under a transfer function (trapezoid over the I_A grid, extended linearly to I_A = 1),
                   compared with 1 - h / b for the cross-entropy h of the prior under the same true context (20)
  trajectory       calls of the prior on the decoding trajectory I <- phi_c(phi_q(I)) from phi_c(0)
  tunnel_threshold smallest Es/N0 on a 0.01 dB grid at which the trajectory passes 1 - delta (tunnel condition (15)),
                   with the code curve interpolated linearly in Es/N0 between the measured ones
  calibrate_delta  delta for which the code alone (phi_q = 0) meets the measured threshold of BP
  context_model    the context-limited model of the later-call transfer function, psi(f, I_A) at the measured reliable
                   fraction f of the fused posterior, with psi interpolated in f between the curves with a random
                   fraction f of true tokens
An EXIT result (scripts/run_receivers.py --exit, scripts/code_exit.py) holds the I_A grid "ias", the prior curves
"prior"[p][context] and the code curves "ldpc"[Es/N0].
"""
import numpy as np

B = 14


def area(ias, curve):
    x, y = np.asarray(ias, float), np.clip(np.asarray(curve, float), 0, 1)
    if x[-1] < 1:
        y1 = y[-1] + (y[-1] - y[-2]) / (x[-1] - x[-2]) * (1 - x[-1])
        x, y = np.append(x, 1.0), np.append(y, min(max(y1, 0.0), 1.0))
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))


def trajectory(tq, tc, ias, eps, steps=200):
    """Calls of the prior until the code output passes 1 - eps, or None if the trajectory gets stuck."""
    x = float(np.interp(0.0, ias, tc))
    for k in range(steps):
        if x >= 1 - eps:
            return k
        y = float(np.interp(x, ias, tq))
        x_new = float(np.interp(max(y, 0.0), ias, tc))
        if x_new <= x + 1e-6:
            return k if x_new >= 1 - eps else None
        x = x_new
    return None


class CodeCurves:
    """Code transfer functions measured at several Es/N0, interpolated linearly in Es/N0 in between."""

    def __init__(self, ldpc, ias):
        self.ias = np.asarray(ias, float)
        self.snrs = sorted(float(s) for s in ldpc)
        self.at = {s: np.array(ldpc[f"{s:g}"]) for s in self.snrs}
        self.grid = np.round(np.arange(self.snrs[0], self.snrs[-1] + 1e-9, 0.01), 2)

    def __call__(self, snr):
        k = int(np.searchsorted(self.snrs, snr))
        if k == 0:
            return self.at[self.snrs[0]]
        if k >= len(self.snrs):
            return self.at[self.snrs[-1]]
        lo, hi = self.snrs[k - 1], self.snrs[k]
        w = (snr - lo) / (hi - lo)
        return (1 - w) * self.at[lo] + w * self.at[hi]


def tunnel_threshold(tq, codes, eps):
    """Smallest Es/N0 of the grid of `codes` (CodeCurves) at which the tunnel between tq and the code curve is open,
    or None."""
    return next((float(s) for s in codes.grid if trajectory(tq, codes(s), codes.ias, eps) is not None), None)


def calibrate_delta(codes, bp_thr):
    """delta of (15) on a grid of 0.001 for which the code alone meets the measured threshold of BP."""
    zero = np.zeros_like(codes.ias)
    grid = np.round(np.arange(0.001, 0.2, 0.001), 3)

    def miss(e):
        t = tunnel_threshold(zero, codes, e)
        return abs((t if t is not None else 99) - bp_thr)
    return float(min(grid, key=miss))


def context_model(d, prior, key, i_min=0.6):
    """Root-mean-square deviation (I_A >= i_min) between the measured later-call transfer function d["prior"][prior]
    [key] and the context-limited model with the reliable fraction ('reliable') or with the correct reliable fraction
    ('correct') of the fused posterior."""
    ias = np.array(d["ias"])
    fr = np.array(d["fracs"])
    psi = np.array([d["prior"][prior][f"frac{f:g}"] for f in fr])     # (fractions, I_A)
    st = d["rel_stats"][prior][key]
    rel, wrong = np.array(st["rel"]), np.array(st["wrong"])
    model = np.array([np.interp(rel[i], fr, psi[:, i]) for i in range(len(ias))])
    model_c = np.array([np.interp(rel[i] - wrong[i], fr, psi[:, i]) for i in range(len(ias))])
    meas = np.array(d["prior"][prior][key])
    hi = ias >= i_min
    return {"reliable": float(np.sqrt(np.mean((model[hi] - meas[hi]) ** 2))),
            "correct": float(np.sqrt(np.mean((model_c[hi] - meas[hi]) ** 2)))}
