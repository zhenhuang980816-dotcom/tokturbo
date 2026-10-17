# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Checks of tokturbo/anyorder.py on a tiny randomly initialized RandAR (CPU, no weights).
  python tests/test_anyorder.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokturbo import anyorder as ra  # noqa: E402
from tokturbo.third_party.randar.randar_gpt import RandARTransformer  # noqa: E402


def main():
    torch.manual_seed(0)
    m = RandARTransformer(n_layer=2, n_head=2, dim=64, model_type="c2i", vocab_size=ra.V, block_size=256,
                          num_classes=1000, cls_token_num=1, position_order="random", grad_checkpointing=False,
                          resid_dropout_p=0.0, ffn_dropout_p=0.0, token_dropout_p=0.0).eval()
    with torch.no_grad():  # make the random model less degenerate
        for p in m.parameters():
            p.add_(0.02 * torch.randn_like(p))
    tok = torch.randint(0, ra.V, (2, 256))
    cls = torch.tensor([3, 1000])
    worst = ra.self_check(m, tok, cls, ts=(0, 5, 37, 200, 255))
    assert worst < 1e-4, worst
    rel = torch.rand(2, 256) < 0.6
    out = ra.colored_logits(m, tok, rel, cls)
    for t in (0, 17, 130, 255):  # changing token t (reliable or not) must not change its own conditional
        tok2 = tok.clone()
        tok2[:, t] = (tok2[:, t] + 123) % ra.V
        out2 = ra.colored_logits(m, tok2, rel, cls)
        assert torch.allclose(out[:, t], out2[:, t], atol=1e-5), t
    # an unreliable token must not change any conditional
    t = int((~rel[0]).nonzero()[0])
    tok3 = tok.clone()
    tok3[0, t] = (tok3[0, t] + 7) % ra.V
    assert torch.allclose(out[0], ra.colored_logits(m, tok3, rel, cls)[0], atol=1e-5)
    # completion: known tokens are kept, everything is filled, unknown inputs do not matter, and one round is the
    # argmax of the prior given all known positions
    known = torch.rand(2, 256) < 0.5
    fill = ra.complete(m, tok, known, cls, rounds=4)
    assert torch.equal(fill[known], tok[known])
    scrambled = torch.where(known, tok, torch.randint(0, ra.V, tok.shape))
    assert torch.equal(fill, ra.complete(m, scrambled, known, cls, rounds=4))
    pos = torch.arange(256)
    one = ra.query_logits(m, tok, known, cls, pos, pos).argmax(-1)
    assert torch.equal(ra.complete(m, tok, known, cls, rounds=1), torch.where(known, tok, one))
    print(f"any-order prior checks passed (self-check max |diff| {worst:.1e})")


if __name__ == "__main__":
    main()
