# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Checks of tokturbo/channel.py (CPU, no models).   python tests/test_channel.py"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokturbo import channel  # noqa: E402


def main():
    torch.manual_seed(0)
    K = M = 8064
    for rate, want in ((0.5, 16128), (2 / 3, 12096), (0.75, 10752)):
        m = channel.tx_mask(K, M, rate)
        assert int(m.sum()) == want and bool(m[:K].all()), (rate, int(m.sum()))
    bits = torch.randint(0, 2, (4, 1000))
    for mod in ("qpsk", "16qam"):
        x = channel.modulate(bits, mod)
        assert abs(float((x ** 2).mean()) - 1.0) < 0.05  # unit energy per real dimension
        L = channel.llr(x, 1e-4, mod)  # noiseless, tiny variance: signs must give the bits back
        assert torch.equal((L < 0).long(), bits), mod
    # 16QAM LLR against a direct evaluation of the definition
    y = torch.randn(1, 3)
    s2 = 0.3
    L = channel.llr(y, s2, "16qam")
    lv = [(-3, (0, 0)), (-1, (0, 1)), (1, (1, 1)), (3, (1, 0))]
    for k in range(3):
        for j in range(2):
            num = sum(math.exp(-(float(y[0, k]) - a / math.sqrt(5)) ** 2 / (2 * s2)) for a, b in lv if b[j] == 0)
            den = sum(math.exp(-(float(y[0, k]) - a / math.sqrt(5)) ** 2 / (2 * s2)) for a, b in lv if b[j] == 1)
            assert abs(math.log(num / den) - float(L[0, 2 * k + j])) < 1e-4
    cb = torch.randint(0, 2, (2, K + M))
    Lc, uses = channel.channel_llrs(cb, channel.tx_mask(K, M, 2 / 3), "16qam", 10.0, torch.Generator().manual_seed(1))
    assert Lc.shape == cb.shape and uses == 12096 / 4 and bool((Lc[:, ~channel.tx_mask(K, M, 2 / 3)] == 0).all())
    # Rayleigh fast fading: the AWGN path is unchanged, |h| is shared by the two real dimensions of a complex symbol,
    # E|h|^2 = 1, and the receiver's LLRs give the bits back at high SNR
    m2 = channel.tx_mask(K, M, 0.5)
    a1, _ = channel.channel_llrs(cb, m2, "qpsk", 1.0, torch.Generator().manual_seed(3))
    a2, _ = channel.channel_llrs(cb, m2, "qpsk", 1.0, torch.Generator().manual_seed(3), "awgn")
    assert torch.equal(a1, a2)
    z = torch.zeros(8, K + M, dtype=torch.long)
    Lr, _ = channel.channel_llrs(z, m2, "qpsk", 80.0, torch.Generator().manual_seed(4), "rayleigh")
    h2 = Lr * 1e-8 / 2                                   # = |h|^2 + |h| n, with n of standard deviation 1e-4
    assert abs(float(h2.mean()) - 1.0) < 0.02, float(h2.mean())
    assert float((h2[:, 0::2] - h2[:, 1::2]).abs().max()) < 1e-2
    for mod in ("qpsk", "16qam"):   # deep fades still cause a few errors at 40 dB
        Lf, _ = channel.channel_llrs(cb, m2, mod, 40.0, torch.Generator().manual_seed(5), "rayleigh")
        assert float(((Lf < 0).long() != cb).float().mean()) < 1e-2, mod
    print("channel checks passed")


if __name__ == "__main__":
    main()
