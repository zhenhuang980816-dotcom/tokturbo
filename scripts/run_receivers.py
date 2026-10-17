# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Sweep of the receivers over Es/N0 (tokturbo/receiver.py), or with --exit the EXIT functions of the priors and of
the code.

One IRA LDPC codeword per image (rate 1/2, or 2/3 by puncturing the parity), QPSK or 16QAM over AWGN or Rayleigh fast
fading. At 256 x 256 pixels: 16 x 16 = 256 tokens, K = 3584 information bits. At 384 x 384 pixels (--prep of the
384 px data, --ar_model GPT-XL, --mg_model MaskGIT-L-384): 576 tokens, K = 8064. The receivers of --extra:
  iter, fill, crc  token-domain iteration, gating and completion, CRC erasure and completion
  seplong          BP only with the iteration budget of TokTurbo
With --genie 1 (default), also one-shot fusion with the true tokens as context (genie_p).
Outputs in the result folder --out (the layout of paper_results/), with <tag> =
<set>__<mode>__n<codewords>[__<mod>_r<rate>]<--tag>:
  receivers/turbo<res>__<tag>.json  per Es/N0: TER, image error rate and LPIPS of every receiver, the TER after every call of
                            the prior, the mean number of calls and the time per image of every receiver
  errors/errors<res>__<tag>.npz     number of wrong tokens of every codeword for every receiver and Es/N0 ("<receiver>@<Es/N0>"),
                                    the image index of every codeword ("sel") and the number of tokens per image
  tokens/tokens<res>__<tag>.npz     with --save_tokens, the decoded tokens (for scripts/quality_metrics.py and
                                    scripts/visual_examples.py)
  exit/exit<res>__<tag>.json        with --exit
Example (the masked prior on ImageNetV2 at two Es/N0):
  python scripts/run_receivers.py --prep work/prep256 --weights weights --priors mg --set imagenetv2 --mode uncond \
      --n 64 --snrs=0.6,0.8 --out runs
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokturbo import anyorder, masked, raster  # noqa: E402
from tokturbo.ldpc import IRACode  # noqa: E402
from tokturbo.receiver import NB, SEED, Clock, Prior, decode_batch, measure_exit  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True, help="folder of <set>.npz written by scripts/prepare_data.py")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--priors", default="ar,ra", help="comma list of ar, ra, mg, or none for BP only")
    ap.add_argument("--ar_model", default="GPT-L-256")
    ap.add_argument("--ra_model", default="RandAR-XL")
    ap.add_argument("--mg_model", default="MaskGIT-B-256")
    ap.add_argument("--set", default="imagenetv2")
    ap.add_argument("--mode", default="cond", choices=["cond", "uncond"])
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--reps", type=int, default=1, help="channel realizations per image (codewords = n reps)")
    ap.add_argument("--snrs", default="0.4,0.6,0.8,1.0,1.2,1.4,1.6,1.8")
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--mod", default="qpsk", choices=["qpsk", "16qam"])
    ap.add_argument("--rate", type=float, default=0.5)
    ap.add_argument("--fading", default="awgn", choices=["awgn", "rayleigh"])
    ap.add_argument("--dv", type=int, default=3, help="information-node degree of the IRA code")
    ap.add_argument("--outer", type=int, default=15, help="budget T of calls of the prior")
    ap.add_argument("--bp_first", type=int, default=200)
    ap.add_argument("--bp_iters", type=int, default=30)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.8)
    ap.add_argument("--clip", type=float, default=20.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--genie", type=int, default=1, help="also one-shot fusion with the true tokens as context")
    ap.add_argument("--extra", default="", help="comma list of iter, fill, crc, seplong")
    ap.add_argument("--fill_rounds", type=int, default=4)
    ap.add_argument("--fill_priors", default="ra,mg", help="priors that run the fill and crc receivers")
    ap.add_argument("--ctx", default="colored", choices=["colored", "single", "loo"],
                    help="context of the any-order and masked priors (loo: masked prior only)")
    ap.add_argument("--trace_mi", type=int, default=0, help="record the measured EXIT trajectory of the closed loop")
    ap.add_argument("--trace_rel", type=int, default=0, help="record decisions and reliability per call (images)")
    ap.add_argument("--split", default="test", choices=["test", "val"],
                    help="val: images disjoint from the --n_test evenly spaced test images")
    ap.add_argument("--n_test", type=int, default=512)
    ap.add_argument("--images", default="", help="comma-separated dataset indices (overrides --n and --split)")
    ap.add_argument("--save_tokens", type=int, default=0, help="also write the decoded tokens")
    ap.add_argument("--lpips", type=int, default=1)
    ap.add_argument("--exit", action="store_true")
    ap.add_argument("--ias", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99")
    ap.add_argument("--taus", default="0.5,0.9,0.99")
    ap.add_argument("--fracs", default="", help="EXIT with the true tokens visible at random with these fractions")
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", required=True, help="result folder")
    a = ap.parse_args()
    raster.set_numerics()
    root = Path(a.out)
    out, err_dir, tok_dir = root / "receivers", root / "errors", root / "tokens"
    for d_ in (out, err_dir, tok_dir):
        d_.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    d = np.load(Path(a.prep) / f"{a.set}.npz")
    N = len(d["tokens"])
    if a.split == "val":
        test = set(int((i * N) // a.n_test) for i in range(a.n_test)) if a.n_test < N else set(range(N))
        pool = np.array([j for j in range(N) if j not in test])
        sel = pool[[(i * len(pool)) // a.n for i in range(a.n)]] if a.n < len(pool) else pool
    else:
        sel = np.array([(i * N) // a.n for i in range(a.n)]) if a.n < N else np.arange(N)
    if a.images:
        sel = np.array([int(v) for v in a.images.split(",")])
    sel = np.tile(sel, a.reps)  # repetitions get their own noise (the seed follows the codeword index)
    imgs, tokens, labels = d["imgs"][sel], d["tokens"][sel], d["labels"][sel]
    classes = labels if a.mode == "cond" else np.full(len(sel), raster.NULL_CLASS)
    priors = {}
    for name in [x for x in a.priors.split(",") if x and x != "none"]:
        if name == "ar":
            priors["ar"] = Prior("ar", raster.load_gpt(a.ar_model, a.weights, dev, dtype=torch.float16))
        elif name == "mg":
            priors["mg"] = Prior("mg", masked.load_maskgit(a.mg_model, a.weights, dev, dtype=torch.float32),
                                 ctx=a.ctx)
        else:
            m = anyorder.load_randar(a.ra_model, a.weights, dev, dtype=torch.float16)
            t0 = torch.as_tensor(tokens[:2], device=dev, dtype=torch.long)
            print(f"RandAR context check: max |diff| = {anyorder.self_check(m, t0, classes[:2]):.2e}", flush=True)
            priors["ra"] = Prior("ra", m, ctx=a.ctx)
    code = IRACode(tokens.shape[1] * NB, dv=a.dv, seed=SEED, device=dev)
    res_px = 16 * math.isqrt(tokens.shape[1])
    tag = f"{a.set}__{a.mode}__n{len(sel)}" + ("" if (a.mod, a.rate) == ("qpsk", 0.5) else f"__{a.mod}_r{a.rate:.3g}") \
        + a.tag
    if a.exit:
        (root / "exit").mkdir(parents=True, exist_ok=True)
        json.dump(measure_exit(priors, code, tokens, classes, a), open(root / "exit" / f"exit{res_px}__{tag}.json", "w"),
                  indent=1)
        return
    vq = lp = None
    if a.lpips:
        import lpips
        vq = raster.load_vq(a.weights, dev)
        lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    extra = set(filter(None, a.extra.split(",")))
    methods = ["separate"] + (["seplong"] if "seplong" in extra else []) \
        + [f"{m}_{p}" for p in priors for m in ("oneshot", "turbo")] \
        + ([f"genie_{p}" for p in priors] if a.genie else []) \
        + ([f"iter_{p}" for p in priors] if "iter" in extra else []) \
        + [f"{m}_{p}" for p in priors if p in ("ra", "mg") and p in a.fill_priors.split(",")
           for m in ("fill", "crc") if m in extra]
    rows, saved = [], {"sel": sel, "set": a.set}
    errors = {"sel": sel, "set": np.array(a.set), "n_tokens": np.array(tokens.shape[1])}
    for snr in [float(s) for s in a.snrs.split(",")]:
        t1 = time.time()
        err = {m: [] for m in methods}
        lpv = {m: [] for m in methods}
        trajs = {p: [] for p in priors}
        rnds = {p: [] for p in priors}
        mis = {p: {"mi_in": [], "mi_out": []} for p in priors}
        fcs = {p: {} for p in priors}
        clock = Clock()
        for i in range(0, len(sel), a.batch):
            gen = torch.Generator(device=dev)
            gen.manual_seed(SEED + 1000 * i + int(round(100 * snr)) + 110_000)
            tok = torch.as_tensor(tokens[i:i + a.batch], device=dev, dtype=torch.long)
            res, traj, rounds, info = decode_batch(code, priors, tok, classes[i:i + a.batch], snr, gen, a, clock)
            for p in priors:
                trajs[p].append(np.array(traj[p]) * len(tok))
                rnds[p].append(rounds[p])
                for k in ("mi_in", "mi_out"):
                    if k in info[p]:
                        mis[p][k].append(np.array(info[p][k]) * len(tok))
                for k, v in info[p].get("first_call", {}).items():
                    fcs[p].setdefault(k, []).extend(v)
                if i == 0 and "rel" in info[p]:
                    saved_tr = {f"{k}_{p}@{snr:g}": np.stack(info[p][k]) for k in ("rel", "dec")}
                    saved_tr["sel"] = sel[:a.trace_rel]
                    np.savez_compressed(tok_dir / f"trace{res_px}__{tag}_{p}@{snr:g}.npz", **saved_tr)
            if lp is not None:
                ref = torch.as_tensor(imgs[i:i + a.batch], device=dev).permute(0, 3, 1, 2).float() / 127.5 - 1
            for m in methods:
                err[m].append((res[m] != tok).float().mean(1).cpu().numpy())
                errors.setdefault(f"{m}@{snr:g}", []).append((res[m] != tok).sum(1).cpu().numpy().astype(np.uint16))
                if a.save_tokens:
                    saved.setdefault(f"{m}@{snr:g}", []).append(res[m].cpu().numpy().astype(np.int16))
                if lp is not None:
                    rec = torch.as_tensor(raster.decode(vq, res[m]), device=dev).permute(0, 3, 1, 2).float() \
                        / 127.5 - 1
                    lpv[m].append(lp(ref, rec).flatten().cpu().numpy())
        row = {"snr_db": snr, "seconds": round(time.time() - t1, 1),
               "turbo_ter_by_outer": {p: (np.sum(trajs[p], 0) / len(sel)).tolist() for p in priors},
               "turbo_rounds": {p: {"mean": float(np.concatenate(rnds[p]).mean()),
                                    "unsolved": float((np.concatenate(rnds[p]) >= a.outer).mean())} for p in priors},
               "ms_per_image": {k: round(1000 * v / len(sel), 2) for k, v in clock.t.items()}}
        if a.trace_mi:
            row["mi_trace"] = {p: {k: (np.sum(v, 0) / len(sel)).tolist() for k, v in mis[p].items()} for p in priors}
            row["first_call"] = {p: v for p, v in fcs.items() if v}
        for m in methods:
            e = np.concatenate(err[m])
            row[m] = {"ter": float(e.mean()), "image_err": float((e > 0).mean())}
            if lp is not None:
                row[m]["lpips"] = float(np.concatenate(lpv[m]).mean())
        rows.append(row)
        json.dump({"set": a.set, "mode": a.mode, "n": len(sel), "K": code.K, "mod": a.mod, "rate": a.rate,
                   "fading": a.fading, "dv": a.dv, "ar_model": a.ar_model, "ra_model": a.ra_model,
                   "mg_model": a.mg_model, "tau": a.tau, "outer": a.outer, "bp_first": a.bp_first,
                   "bp_iters": a.bp_iters, "alpha": a.alpha, "gamma": a.gamma, "clip": a.clip, "extra": a.extra,
                   "ctx": a.ctx, "split": a.split, "fill_rounds": a.fill_rounds, "rows": rows},
                  open(out / f"turbo{res_px}__{tag}.json", "w"), indent=1)
        np.savez_compressed(err_dir / f"errors{res_px}__{tag}.npz",
                            **{k: (np.concatenate(v) if isinstance(v, list) else v) for k, v in errors.items()})
        print(f"{tag} Es/N0 {snr:+.2f} dB", {m: (round(row[m]["ter"], 4), round(row[m].get("lpips", float("nan")), 3))
                                              for m in methods}, f"{row['seconds']}s", flush=True)
        if a.save_tokens:
            np.savez_compressed(tok_dir / f"tokens{res_px}__{tag}.npz",
                                **{k: (np.concatenate(v) if isinstance(v, list) else v) for k, v in saved.items()})


if __name__ == "__main__":
    main()
