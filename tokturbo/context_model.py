# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Gaussian model of the reliable context (Proposition 1).

With independent consistent Gaussian bit LLRs of mutual information I_A and a uniform index, the normalized likelihood
of a token is the product of its bit posteriors, so its largest value is pi_max = prod_j theta(|L_j|), which is the
probability that the token decision is correct. With the bit error probability P_b = Q(J^-1(I_A) / 2),
  P_c(I_A) = E[pi_max] = (1 - P_b)^b                                           (token decision correct)
  1 - (1 - P_c) / (1 - tau) <= rho_tau(I_A) = P(pi_max >= tau) <= P_c / tau     (both sides by Markov's inequality)
and a reliable decision is wrong with probability at most 1 - tau. rho_tau and the wrong fraction are also evaluated
exactly by Monte Carlo, with -log2 pi_max = sum_j xi_j and i.i.d. xi_j = log2(1 + exp(-|L_j|)).
"""
from statistics import NormalDist

import numpy as np

B = 14
GH_X, GH_W = np.polynomial.hermite.hermgauss(200)


def J(sigma):
    """Mutual information of a consistent Gaussian LLR with standard deviation sigma (Gauss-Hermite quadrature)."""
    if sigma < 1e-9:
        return 0.0
    L = sigma ** 2 / 2 + np.sqrt(2) * sigma * GH_X
    return float(1 - np.sum(GH_W / np.sqrt(np.pi) * np.log2(1 + np.exp(-L))))


def sigma_for(ia):
    lo, hi = 0.0, 60.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if J(mid) < ia else (lo, mid)
    return (lo + hi) / 2


def delta(ia):
    """E[log2(1 + exp(-|L|))] for a consistent Gaussian LLR with mutual information ia."""
    s = sigma_for(ia)
    L = s ** 2 / 2 + np.sqrt(2) * s * GH_X
    return float(np.sum(GH_W / np.sqrt(np.pi) * np.log2(1 + np.exp(-np.abs(L)))))


def p_bit(ia):
    """Bit error probability of a consistent Gaussian LLR with mutual information ia."""
    return 1 - NormalDist().cdf(sigma_for(ia) / 2)


def bounds(ia, tau, b=B):
    """Probability P_c that the token decision is correct and the two-sided bound on the reliable fraction."""
    pc = (1 - p_bit(ia)) ** b
    return pc, max(0.0, 1 - (1 - pc) / (1 - tau)), min(1.0, pc / tau)


def rho_mc(ia, tau, b=B, n=200_000, seed=0):
    """Exact reliable fraction and wrong fraction (among all tokens) of the likelihood posterior, by Monte Carlo."""
    rng = np.random.default_rng(seed)
    s = sigma_for(ia)
    L = s ** 2 / 2 + s * rng.standard_normal((n, b))      # transmitted bits all 0 (symmetric channel)
    xi = np.log2(1 + np.exp(-np.abs(L)))
    rel = xi.sum(1) <= np.log2(1 / tau)
    wrong = rel & (L < 0).any(1)                           # the decision on some bit is wrong
    return float(rel.mean()), float(wrong.mean())


def table(ias, taus=(0.3, 0.5, 0.7, 0.9)):
    """Rows of P_b, P_c, the exact reliable and wrong fractions and the bounds of Proposition 1 at every I_A."""
    rows = []
    for ia in ias:
        d = delta(ia)
        row = {"ia": ia, "delta": d, "p_bit": p_bit(ia)}
        for tau in taus:
            r, w = rho_mc(ia, tau)
            pc, lo, hi = bounds(ia, tau)
            row.update({f"rho_{tau}": r, f"wrong_{tau}": w, f"lower_{tau}": lo, f"upper_{tau}": hi, "p_c": pc})
        row["markov_0.5"] = max(0.0, 1 - B * d / np.log2(1 / 0.5))
        rows.append(row)
    return rows
