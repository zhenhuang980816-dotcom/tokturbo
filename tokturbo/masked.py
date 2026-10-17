# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Halton-MaskGIT (bidirectional masked transformer over LlamaGen VQ-16 tokens, vendored unchanged in
tokturbo/third_party/maskgit) as the receiver's prior. Hidden positions enter as the mask token, and one forward pass
returns p(z_t | visible tokens) for every hidden position t. This is the kind of context model that the masked-
completion receivers of the token-communication literature use.

colored_logits gives, for every position t, the logits of p(z_t | reliable tokens of the other classes) under the same
2 x 2 class pattern as tokturbo/anyorder.py, from four forward passes, so that a token never enters the context of its
own prediction. loo_logits is the exact leave-one-out reference with one forward pass per position.
"""
import math
import sys
import types
from pathlib import Path

import torch

try:
    import einops  # noqa: F401
except ImportError:  # the vendored file uses einops only for proj > 1, which the released models do not use
    def _needs_einops(*args, **kwargs):
        raise RuntimeError("einops is required for proj > 1")
    sys.modules["einops"] = types.SimpleNamespace(rearrange=_needs_einops)
from .anyorder import colors  # noqa: E402
from .third_party.maskgit.transformer import Transformer  # noqa: E402

V = 16384
MASK = V
SIZES = {"tiny": (384, 6, 6), "small": (512, 12, 6), "base": (768, 12, 12), "large": (1024, 24, 16)}
MODELS = {"MaskGIT-T-256": ("ImageNet_256_tiny.pth", 256, "tiny"),
          "MaskGIT-S-256": ("ImageNet_256_small.pth", 256, "small"),
          "MaskGIT-B-256": ("ImageNet_256_base.pth", 256, "base"),
          "MaskGIT-L-384": ("ImageNet_384_large.pth", 384, "large")}


def build(size, image_size):
    d, depth, heads = SIZES[size]
    return Transformer(input_size=image_size // 16, hidden_dim=d, codebook_size=V, depth=depth, heads=heads,
                       mlp_dim=4 * d, dropout=0.0, nclass=1000, register=1, proj=1)


def load_maskgit(name, weights_dir, device="cuda", dtype=torch.float32):
    f, image_size, size = MODELS[name]
    model = build(size, image_size)
    ckpt = torch.load(Path(weights_dir) / f, map_location="cpu", weights_only=True)
    sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    return model.to(device=device, dtype=dtype).eval()


@torch.no_grad()
def masked_logits(model, tokens, visible, classes):
    """tokens (B, n), visible (B, n) bool, classes (B,) with 1000 = unconditional. Returns (B, n, V) float32 logits of
    p(z_t | visible tokens), meaningful at the hidden positions (the logit of the mask token is dropped)."""
    B, n = tokens.shape
    g = math.isqrt(n)
    x = torch.where(visible, tokens, MASK).view(B, g, g)
    y = torch.as_tensor(classes, device=tokens.device, dtype=torch.long)
    return model(x, y, y == model.nclass)[..., :V].float()


@torch.no_grad()
def colored_logits(model, tokens, reliable, classes):
    """As tokturbo.anyorder.colored_logits: (B, n, V) logits of p(z_t | {z_s : s reliable, class(s) != class(t)})."""
    B, n = tokens.shape
    col = colors(n, tokens.device)
    out = torch.empty(B, n, V, device=tokens.device, dtype=torch.float32)
    for c in range(4):
        q = col == c
        out[:, q] = masked_logits(model, tokens, reliable & ~q, classes)[:, q]
    return out


@torch.no_grad()
def loo_logits(model, tokens, reliable, classes, chunk=256):
    """Exact leave-one-out reference: (B, n, V) logits of p(z_t | {z_s : s != t, s reliable}) for every t, from one
    forward pass per position (n passes per call, run in chunks of `chunk` sequences)."""
    B, n = tokens.shape
    dev = tokens.device
    out = torch.empty(B, n, V, device=dev, dtype=torch.float32)
    pairs = [(b, t) for b in range(B) for t in range(n)]
    for k in range(0, len(pairs), chunk):
        bs = torch.tensor([b for b, _ in pairs[k:k + chunk]], device=dev)
        ts = torch.tensor([t for _, t in pairs[k:k + chunk]], device=dev)
        vis = reliable[bs].clone()
        vis[torch.arange(len(ts), device=dev), ts] = False
        cl = torch.as_tensor(classes, device=dev)[bs]
        lg_ = masked_logits(model, tokens[bs], vis, cl)
        out[bs, ts] = lg_[torch.arange(len(ts), device=dev), ts]
    return out


@torch.no_grad()
def complete(model, tokens, known, classes, rounds=4):
    """Masked-token completion in the style of MaskGIT (as tokturbo.anyorder.complete): positions not in `known` are
    filled with the most probable token over `rounds` rounds, most confident first, conditioning on every known
    position."""
    B, n = tokens.shape
    pos = torch.arange(n, device=tokens.device)
    tok, known = tokens.clone(), known.clone()
    erased0 = (~known).sum(1)
    for r in range(rounds):
        if bool(known.all()):
            break
        conf, arg = torch.softmax(masked_logits(model, tok, known, classes), -1).max(-1)
        conf = conf.masked_fill(known, -1.0)
        k = torch.ceil(erased0.float() * (r + 1) / rounds).long() - (erased0 - (~known).sum(1))
        rank = torch.empty_like(pos).expand(B, n).clone()
        rank.scatter_(1, conf.argsort(-1, descending=True), pos.expand(B, n).contiguous())
        accept = (rank < k[:, None]) & ~known
        tok, known = torch.where(accept, arg, tok), known | accept
    return tok
