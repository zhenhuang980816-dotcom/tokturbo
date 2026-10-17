# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Checks of tokturbo/masked.py on a tiny randomly initialized Halton-MaskGIT (CPU, no weights).
  python tests/test_masked.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokturbo import masked as mg  # noqa: E402


def main():
    torch.manual_seed(0)
    m = mg.build("tiny", 256).eval()
    with torch.no_grad():  # the zero-initialized adaLN layers would make every block the identity
        for p in m.parameters():
            p.add_(0.02 * torch.randn_like(p))
    tok = torch.randint(0, mg.V, (2, 256))
    cls = torch.tensor([3, 1000])
    rel = torch.rand(2, 256) < 0.6
    out = mg.colored_logits(m, tok, rel, cls)
    for t in (0, 17, 130, 255):  # changing token t (reliable or not) must not change its own conditional
        tok2 = tok.clone()
        tok2[:, t] = (tok2[:, t] + 123) % mg.V
        assert torch.allclose(out[:, t], mg.colored_logits(m, tok2, rel, cls)[:, t], atol=1e-5), t
    t = int((~rel[0]).nonzero()[0])  # an unreliable token must not change any conditional
    tok3 = tok.clone()
    tok3[0, t] = (tok3[0, t] + 7) % mg.V
    assert torch.allclose(out[0], mg.colored_logits(m, tok3, rel, cls)[0], atol=1e-5)
    # the label 1000 is the unconditional model, i.e. the same as dropping the label
    x = torch.where(rel, tok, mg.MASK).view(2, 16, 16)
    ref = m(x, torch.tensor([3, 5]), torch.tensor([False, True]))[..., :mg.V]
    got = mg.masked_logits(m, tok, rel, cls)
    assert torch.allclose(got, ref, atol=1e-5)
    known = torch.rand(2, 256) < 0.5
    fill = mg.complete(m, tok, known, cls, rounds=4)
    assert torch.equal(fill[known], tok[known])
    scrambled = torch.where(known, tok, torch.randint(0, mg.V, tok.shape))
    assert torch.equal(fill, mg.complete(m, scrambled, known, cls, rounds=4))
    one = mg.masked_logits(m, tok, known, cls).argmax(-1)
    assert torch.equal(mg.complete(m, tok, known, cls, rounds=1), torch.where(known, tok, one))
    print("masked prior checks passed")


if __name__ == "__main__":
    main()
