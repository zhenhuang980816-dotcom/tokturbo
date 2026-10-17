# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Thresholds of the ideal systems with and without the prior (Section IV-C).

Every token carries b = 14 bits at code rate R on Gray-mapped square M-QAM (m = log2 M bits per symbol), so a token
occupies b / (R m) channel uses. Without a prior the receiver needs the BICM capacity C(snr) >= R m, with a prior of
cross-entropy h it needs C(snr) >= R m h / b (the gain (18)). The finite-length thresholds use the normal
approximation (19) with the BICM dispersion. The capacity is computed per real dimension by Gauss-Hermite quadrature.
"""
from statistics import NormalDist

import numpy as np

B = 14
GH_X, GH_W = np.polynomial.hermite.hermgauss(200)


def bicm_capacity(snr_db, M):
    """Bits per complex symbol of Gray-mapped square M-QAM with unit average symbol energy at Es/N0 = snr_db."""
    k = int(np.log2(M)) // 2
    L = 2 ** k
    pam = np.arange(-(L - 1), L, 2, dtype=float)
    pam /= np.sqrt(2 * np.mean(pam ** 2))
    gray = np.array([i ^ (i >> 1) for i in range(L)])
    bits = (gray[:, None] >> np.arange(k - 1, -1, -1)) & 1
    sigma = np.sqrt(1 / (2 * 10 ** (snr_db / 10)))
    cap = 0.0
    for i, x in enumerate(pam):
        y = x + np.sqrt(2) * sigma * GH_X
        ll = -(y[:, None] - pam[None, :]) ** 2 / (2 * sigma ** 2)
        den = np.logaddexp.reduce(ll, axis=1)
        for j in range(k):
            same = bits[:, j] == bits[i, j]
            num = np.logaddexp.reduce(np.where(same[None, :], ll, -np.inf), axis=1)
            cap += np.sum(GH_W / np.sqrt(np.pi) * (1 + (num - den) / np.log(2))) / L
    return 2 * cap


def inverse(target, M, lo=-15.0, hi=30.0):
    """Es/N0 (dB) at which the BICM capacity of M-QAM reaches target bits per complex symbol."""
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if bicm_capacity(mid, M) < target else (lo, mid)
    return (lo + hi) / 2


def gain(h, M, R):
    """Asymptotic ideal threshold gain (dB) of a prior with cross-entropy rate h bits per token."""
    m = np.log2(M)
    return inverse(R * m, M) - inverse(R * m * h / B, M)


def bicm_moments(snr_db, M):
    """Capacity C and dispersion V per complex symbol of Gray BICM, from the information densities
    i_j = 1 + log2 p(b_j | y) of the bit channels (independent bit channels, two real dimensions)."""
    k = int(np.log2(M)) // 2
    L = 2 ** k
    pam = np.arange(-(L - 1), L, 2, dtype=float)
    pam /= np.sqrt(2 * np.mean(pam ** 2))
    gray = np.array([i ^ (i >> 1) for i in range(L)])
    bits = (gray[:, None] >> np.arange(k - 1, -1, -1)) & 1
    sigma = np.sqrt(1 / (2 * 10 ** (snr_db / 10)))
    C = V = 0.0
    for j in range(k):
        m1 = m2 = 0.0
        for i, x in enumerate(pam):
            y = x + np.sqrt(2) * sigma * GH_X
            ll = -(y[:, None] - pam[None, :]) ** 2 / (2 * sigma ** 2)
            den = np.logaddexp.reduce(ll, axis=1)
            same = bits[:, j] == bits[i, j]
            num = np.logaddexp.reduce(np.where(same[None, :], ll, -np.inf), axis=1)
            dens = 1 + (num - den) / np.log(2)
            w = GH_W / np.sqrt(np.pi) / L
            m1 += np.sum(w * dens)
            m2 += np.sum(w * dens ** 2)
        C += 2 * m1
        V += 2 * (m2 - m1 ** 2)
    return C, V


def finite_threshold(k_bits, n_uses, M, eps=1e-2, lo=-15.0, hi=30.0):
    """Smallest Es/N0 (dB) at which the normal approximation lets k_bits pass n_uses channel uses at frame error
    rate eps: n C - sqrt(n V) Q^-1(eps) + log2(n) / 2 >= k_bits."""
    qinv = NormalDist().inv_cdf(1 - eps)

    def kmax(snr):
        C, V = bicm_moments(snr, M)
        return n_uses * C - np.sqrt(n_uses * V) * qinv + 0.5 * np.log2(n_uses)

    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if kmax(mid) < k_bits else (lo, mid)
    return (lo + hi) / 2

