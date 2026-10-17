# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""The worked example of Fig. 3 and Section III: one test image decoded by TokTurbo with the masked prior at one Es/N0,
with the noise of the main sweep (the batch of scripts/run_receivers.py that holds the image, same seed and layout),
and per call of the prior its decisions and reliability flags. For one token whose BP decision is wrong and whose
first fused decision is right, the first call of SSP: the input LLRs, the eight most likely indices of the
likelihood, the prior and the posterior, and the extrinsic LLRs.
The image is the first of the run (in run order) that the closed loop decodes without error while BP alone gets more
than --min_ter of its tokens wrong, unless --image gives its index in the data set.
Writes example/worked_example.json to the result folder --out: the quantities of the token, and the maps of the color
classes, of the reliable tokens (first context and after every call) and of the correct tokens (BP and after every
call). With --pictures, the decoded images of BP and of every call go to example/pictures/ (they show a test image and
are not part of paper_results/).
  python scripts/worked_example.py --prep work/prep256 --weights weights --snr 0.6 --out runs
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokturbo import channel, masked, raster  # noqa: E402
from tokturbo.ldpc import IRACode  # noqa: E402
from tokturbo.receiver import NB, SEED, Prior, bits_to_tokens, context, token_bits  # noqa: E402


def colors(n):
    g = int(round(n ** 0.5))
    r, c = np.divmod(np.arange(n), g)
    return 2 * (r % 2) + (c % 2)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--set", default="imagenetv2")
    ap.add_argument("--mode", default="uncond", choices=["cond", "uncond"])
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--snr", type=float, default=0.6)
    ap.add_argument("--image", type=int, default=-1)
    ap.add_argument("--min_ter", type=float, default=0.3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=0.8)
    ap.add_argument("--clip", type=float, default=20.0)
    ap.add_argument("--outer", type=int, default=15)
    ap.add_argument("--bp_first", type=int, default=200)
    ap.add_argument("--bp_iters", type=int, default=30)
    ap.add_argument("--pictures", type=int, default=0, help="also write the decoded images")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True, help="result folder")
    a = ap.parse_args()
    raster.set_numerics()
    dev = a.device
    out = Path(a.out) / "example"
    out.mkdir(parents=True, exist_ok=True)
    d = np.load(Path(a.prep) / f"{a.set}.npz")
    N = len(d["tokens"])
    sel = np.array([(i * N) // a.n for i in range(a.n)]) if a.n < N else np.arange(N)
    pr = Prior("mg", masked.load_maskgit("MaskGIT-B-256", a.weights, dev, dtype=torch.float32))
    code = IRACode(d["tokens"].shape[1] * NB, dv=3, seed=SEED, device=dev)
    K, n = code.K, d["tokens"].shape[1]

    def run(i0):
        """The batch of scripts/run_receivers.py that starts at run position i0, with the decisions and the
        reliability flags of every call."""
        idx = sel[i0:i0 + a.batch]
        tok = torch.as_tensor(d["tokens"][idx], device=dev, dtype=torch.long)
        cls = d["labels"][idx] if a.mode == "cond" else np.full(len(idx), raster.NULL_CLASS)
        gen = torch.Generator(device=dev)
        gen.manual_seed(SEED + 1000 * i0 + int(round(100 * a.snr)) + 110_000)
        mask = channel.tx_mask(K, code.M, 0.5, dev)
        Lch, _ = channel.channel_llrs(code.encode(token_bits(tok)), mask, "qpsk", a.snr, gen)
        app0 = code.decode(Lch, a.bp_first)
        hard0 = (app0 < 0).long()
        w = code.syndrome_weight(hard0)
        valid0 = w == 0
        B = tok.shape[0]
        Lb0 = app0[:, :K].view(B, n, NB)
        sep = bits_to_tokens(hard0[:, :K])
        ll0 = pr.token_ll(Lb0)
        ctx0, rel0 = context(ll0, a.tau)
        lq0 = pr.logq(ctx0, rel0, cls)
        post, dec, E = pr.fuse(Lb0, lq0)
        first = {"Lb0": Lb0, "ll0": ll0, "lq0": lq0, "post": post, "E": E, "rel0": rel0}
        dec = torch.where(valid0[:, None], sep, dec)
        A = (a.gamma * E).clamp(-a.clip, a.clip).reshape(B, K)
        ctx_t, rel = context(post, a.tau)
        ctx_t = torch.where(valid0[:, None], sep, ctx_t)
        rel = rel | valid0[:, None]
        hist = {"dec": [dec.clone()], "rel": [rel.clone()]}
        for _ in range(1, a.outer):
            if bool((w == 0).all()):
                break
            app = code.decode(Lch + torch.cat([A, torch.zeros_like(A)], 1), a.bp_iters)
            hard = (app < 0).long()
            w = code.syndrome_weight(hard)
            post, dec, E = pr.fuse((app[:, :K] - A).view(B, n, NB), pr.logq(ctx_t, rel, cls))
            valid = w == 0
            cw = bits_to_tokens(hard[:, :K])
            dec = torch.where(valid[:, None], cw, dec)
            A = (a.gamma * E).clamp(-a.clip, a.clip).reshape(B, K)
            ctx_t, rel = context(post, a.tau)
            ctx_t = torch.where(valid[:, None], cw, ctx_t)
            rel = rel | valid[:, None]
            hist["dec"].append(dec.clone())
            hist["rel"].append(rel.clone())
        return idx, tok, sep, hist, first

    if a.image >= 0:
        pos = int(np.flatnonzero(sel == a.image)[0])
        i0 = (pos // a.batch) * a.batch
        idx, tok, sep, hist, first = run(i0)
        b = pos - i0
    else:
        b = None
        for i0 in range(0, a.n, a.batch):
            idx, tok, sep, hist, first = run(i0)
            hit = torch.nonzero((hist["dec"][-1] == tok).all(1) & ((sep != tok).float().mean(1) > a.min_ter)).flatten()
            if len(hit):
                b = int(hit[0])
                break
        assert b is not None, "no image found"
    true = tok[b]
    # the first call at which the decisions equal the codeword of the image
    done = next((k + 1 for k, h in enumerate(hist["dec"]) if bool((h[b] == true).all())), len(hist["dec"]))
    # one token: wrong after BP, right after the first fusion, with the most reliable neighbours in the first context
    g = int(round(n ** 0.5))
    rel0 = first["rel0"][b].cpu().numpy()
    cand = []
    for t in range(n):
        if sep[b, t] == true[t] or first["post"][b, t].argmax() != true[t]:
            continue
        r, c = divmod(t, g)
        nb = [(r + dr) * g + (c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
              if (dr or dc) and 0 <= r + dr < g and 0 <= c + dc < g]
        cand.append((sum(rel0[s] for s in nb), t))
    t = max(cand)[1] if cand else int(torch.nonzero(sep[b] != true).flatten()[0])

    def top(logits, k=8):
        p = torch.softmax(logits.float(), -1)
        v, i = p.topk(k)
        return {"index": i.tolist(), "prob": v.tolist(), "p_true": float(p[true[t]]),
                "true_rank": int((p > p[true[t]]).sum())}

    token = {"token": t, "row": t // g, "col": t % g, "true": int(true[t]), "bp_decision": int(sep[b, t]),
             "Lambda": first["Lb0"][b, t].tolist(), "E": first["E"][b, t].tolist(),
             "Gamma": (a.gamma * first["E"][b, t]).clamp(-a.clip, a.clip).tolist(),
             "true_bits": [int(x) for x in token_bits(true[t:t + 1][None])[0]],
             "likelihood": top(first["ll0"][b, t]), "prior": top(first["lq0"][b, t]),
             "posterior": top(first["post"][b, t])}
    maps = {"class": colors(n).reshape(g, g).tolist(), "rel_lik": rel0.reshape(g, g).astype(int).tolist(),
            "rel": [h[b].cpu().numpy().reshape(g, g).astype(int).tolist() for h in hist["rel"][:done]],
            "correct": [(h[b] == true).cpu().numpy().reshape(g, g).astype(int).tolist() for h in hist["dec"][:done]],
            "bp_correct": (sep[b] == true).cpu().numpy().reshape(g, g).astype(int).tolist()}
    json.dump({"set": a.set, "mode": a.mode, "snr": a.snr, "image": int(idx[b]), "done_call": done, "tau": a.tau,
               "token": token, "maps": maps}, open(out / "worked_example.json", "w"), indent=1)
    if a.pictures:
        vq = raster.load_vq(a.weights, dev)
        pics = out / "pictures"
        pics.mkdir(exist_ok=True)
        save = lambda tk, name: Image.fromarray(raster.decode(vq, tk[None].long())[0]).save(pics / name)  # noqa: E731
        Image.fromarray(d["imgs"][int(idx[b])]).save(pics / "original.png")
        save(true, "vq.png")
        save(sep[b], "bp.png")
        for k in range(done):
            save(hist["dec"][k][b], f"call{k + 1}.png")
    print(f"image {int(idx[b])}, codeword after call {done}, token {t}: likelihood of the true index "
          f"{token['likelihood']['p_true']:.2f}, posterior {token['posterior']['p_true']:.2f}", flush=True)


if __name__ == "__main__":
    main()
