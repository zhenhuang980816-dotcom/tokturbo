# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Checks of tokturbo/ldpc.py and of the token and bit helpers of tokturbo/receiver.py (CPU, small sizes, no models).
  python tests/test_ldpc.py
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tokturbo.ldpc import IRACode  # noqa: E402
from tokturbo.receiver import bits_to_tokens, token_bits  # noqa: E402


def main():
    torch.manual_seed(0)
    t = torch.randint(0, 2 ** 14, (3, 40))
    assert torch.equal(bits_to_tokens(token_bits(t)), t)
    code = IRACode(560, dv=3, seed=1)
    u = torch.randint(0, 2, (8, code.K))
    c = code.encode(u)
    assert code.syndrome_ok(c).all() and torch.equal(c[:, :code.K], u)
    flip = c.clone()
    flip[:, 5] ^= 1
    assert not code.syndrome_ok(flip).any()
    x = 1.0 - 2.0 * c.float()
    for snr_db, want in ((4.0, 1.0), (-3.0, 0.0)):
        s2 = 10 ** (-snr_db / 10)
        y = x + torch.randn(x.shape) * s2 ** 0.5
        app = code.decode(2 * y / s2, iters=60)
        ok = ((app[:, :code.K] < 0).long() == u).all(1).float().mean().item()
        assert (ok == 1.0) if want == 1.0 else (ok < 0.5), (snr_db, ok)
    # a priori information alone (no channel on the information bits) must pass through unchanged when the
    # parity bits are erased
    Lin = torch.cat([(1 - 2 * u.float()) * 3.0, torch.zeros(8, code.M)], 1)
    app = code.decode(Lin, iters=5)
    assert ((app[:, :code.K] < 0).long() == u).all()
    print("ldpc and token-bit checks passed")


if __name__ == "__main__":
    main()
