# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""RandAR (any-order autoregressive model over LlamaGen VQ-16 tokens at 256 x 256 pixels, vendored unchanged in
tokturbo/third_party/randar) as the receiver's prior. RandAR interleaves a position-instruction token (a learned
vector rotated by the 2D RoPE of the target position) with every image token, so a prefix may hold any subset of
positions in any order and the next instruction token queries any position.

colored_logits gives, for every position t, the logits of p(z_t | reliable tokens of the other classes) under the
2 x 2 class pattern, from four forward passes. A token never enters the context of its own prediction, and only the
tokens flagged reliable are visible (attention mask), so that unreliable decisions do not reach the prior.
"""
import math
from pathlib import Path

import torch

from .third_party.randar.randar_gpt import RandARTransformer
from .third_party.randar.utils import interleave_tokens

V = 16384
FILES = {"RandAR-XL": "randar_0.7b_llamagen_360k_bs_1024_lr_0.0004.safetensors"}
ARCH = {"RandAR-XL": dict(n_layer=36, n_head=20, dim=1280)}


def load_randar(name, weights_dir, device="cuda", dtype=torch.float16):
    from safetensors.torch import load_file
    model = RandARTransformer(**ARCH[name], model_type="c2i", vocab_size=V, block_size=256, num_classes=1000,
                              cls_token_num=1, resid_dropout_p=0.1, ffn_dropout_p=0.1, drop_path_rate=0.0,
                              token_dropout_p=0.1, position_order="random", num_inference_steps=88,
                              zero_class_qk=True, grad_checkpointing=False)
    sd = load_file(str(Path(weights_dir) / FILES[name]))
    sd = {k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in sd.items()}
    sd.pop("freqs_cis", None)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"state_dict mismatch for {name}: missing {missing}, unexpected {unexpected}")
    return model.to(device=device, dtype=dtype).eval()


def colors(n, device):
    """Class of every position of the g x g token grid under the 2 x 2 interleaved pattern (0 to 3)."""
    g = int(math.isqrt(n))
    pos = torch.arange(n, device=device)
    return (pos // g % 2) * 2 + (pos % g % 2)


@torch.no_grad()
def query_logits(model, tokens, reliable, classes, P, Q):
    """Logits (B, |Q|, V) for the query positions Q, given the prefix positions P (in the given order) of which only
    those flagged in `reliable` (B, n) are visible. Query rows see the class token, the visible prefix and
    themselves, never each other."""
    B, n = tokens.shape
    dev = tokens.device
    model.freqs_cis = model.freqs_cis.to(dev)
    f_cls = model.freqs_cis[:model.cls_token_num].unsqueeze(0).expand(B, -1, -1, -1)
    f_pos = model.freqs_cis[model.cls_token_num:]
    cls = torch.as_tensor(classes, device=dev, dtype=torch.long)
    cond = model.cls_embedding(cls, train=False)[:, :model.cls_token_num]
    tok = model.tok_embeddings(tokens[:, P])
    pos_all = torch.arange(n, device=dev).expand(B, n)
    inst = model.get_position_instruction_tokens(pos_all).to(tok.dtype)
    nQ = len(Q)
    h = torch.cat([cond, interleave_tokens(inst[:, P], tok), inst[:, Q]], dim=1)
    fP = f_pos[P].unsqueeze(0).expand(B, -1, -1, -1)
    freqs = torch.cat([f_cls, interleave_tokens(fP, fP), f_pos[Q].unsqueeze(0).expand(B, -1, -1, -1)], dim=1)
    L = h.shape[1]
    key_ok = torch.cat([torch.ones(B, model.cls_token_num, dtype=torch.bool, device=dev),
                        reliable[:, P].repeat_interleave(2, dim=1),
                        torch.zeros(B, nQ, dtype=torch.bool, device=dev)], dim=1)
    causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=dev))
    mask = (causal.unsqueeze(0) & key_ok.unsqueeze(1)) | torch.eye(L, dtype=torch.bool, device=dev).unsqueeze(0)
    x = h
    for layer in model.layers:
        x = layer(x, freqs, None, mask.unsqueeze(1))
    return model.output(model.norm(x[:, L - nQ:])).float()


@torch.no_grad()
def colored_logits(model, tokens, reliable, classes):
    """tokens (B, n) current token decisions, reliable (B, n) bool, classes (B,). Returns (B, n, V) float32 logits
    of p(z_t | {z_s : s reliable, class(s) != class(t)}) for every position t (four forward passes)."""
    B, n = tokens.shape
    pos = torch.arange(n, device=tokens.device)
    col = colors(n, tokens.device)
    out = torch.empty(B, n, V, device=tokens.device, dtype=torch.float32)
    for c in range(4):
        P, Q = pos[col != c], pos[col == c]
        out[:, Q] = query_logits(model, tokens, reliable, classes, P, Q)
    return out


@torch.no_grad()
def complete(model, tokens, known, classes, rounds=4):
    """Masked-token completion in the style of MaskGIT, used by the erasure receivers: positions not flagged in
    `known` (B, n) are filled with the prior's most probable token over `rounds` rounds, most confident first, each
    round conditioning on every known position (an unknown position never enters its own context)."""
    B, n = tokens.shape
    pos = torch.arange(n, device=tokens.device)
    tok, known = tokens.clone(), known.clone()
    erased0 = (~known).sum(1)
    for r in range(rounds):
        if bool(known.all()):
            break
        conf, arg = torch.softmax(query_logits(model, tok, known, classes, pos, pos), -1).max(-1)
        conf = conf.masked_fill(known, -1.0)
        k = torch.ceil(erased0.float() * (r + 1) / rounds).long() - (erased0 - (~known).sum(1))
        rank = torch.empty_like(pos).expand(B, n).clone()
        rank.scatter_(1, conf.argsort(-1, descending=True), pos.expand(B, n).contiguous())
        accept = (rank < k[:, None]) & ~known
        tok, known = torch.where(accept, arg, tok), known | accept
    return tok


@torch.no_grad()
def sequence_logits(model, tokens, classes):
    """Raster-order teacher forcing through the model's own forward: (B, n, V) logits of p(z_t | z_<t)."""
    B, n = tokens.shape
    order = torch.arange(n, device=tokens.device).expand(B, n).contiguous()
    logits, _, _ = model.forward_train(tokens, torch.as_tensor(classes, device=tokens.device), token_order=order,
                                       targets=tokens)
    return logits.float()


@torch.no_grad()
def self_check(model, tokens, classes, ts=(0, 37, 200)):
    """query_logits with the raster prefix {s < t} must reproduce the model's own p(z_t | z_<t)."""
    B, n = tokens.shape
    ref = sequence_logits(model, tokens, classes)
    pos = torch.arange(n, device=tokens.device)
    worst = 0.0
    for t in ts:
        rel = (pos < t).expand(B, n)
        got = query_logits(model, tokens, rel, classes, pos, pos[t:t + 1])[:, 0]
        worst = max(worst, (got - ref[:, t]).abs().max().item())
    return worst
