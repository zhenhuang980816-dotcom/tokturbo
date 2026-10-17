# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Reconstructions for the visual comparisons (Fig. 6 and Fig. 19 of the supplementary material): for a few images of
one run (tokens256__<tag>.npz of scripts/run_receivers.py --save_tokens) the token images of chosen receivers at chosen
Es/N0 are decoded with the VQ-16 decoder and written as PNG, together with the original and the error-free token
image. Images are chosen by a fixed rule: the first --k images of the run (in run order) whose
tokens the receiver --pick decodes without error at --at dB while BP alone gets more than --min_ter of the tokens
wrong. With --clip, PSNR, LPIPS, DISTS and CLIP similarity of every written image go to <set>_meta.json.
  python scripts/visual_examples.py --prep work/prep256 --weights weights --clip weights/clip-vit-base-patch32 \
      --tokens runs/tokens/tokens256__coco__uncond__n512_main_p1.npz --pick turbo_mg --at 0.6 --out runs/visual
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokturbo import raster  # noqa: E402
from tokturbo.metrics import Metrics, psnr  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--methods", default="separate,oneshot_mg,iter_mg,turbo_mg")
    ap.add_argument("--snrs", default="0.4,0.6,0.8")
    ap.add_argument("--pick", default="turbo_ra")
    ap.add_argument("--at", type=float, default=0.6)
    ap.add_argument("--min_ter", type=float, default=0.3)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip", default="", help="CLIP directory: also compute the metrics of every written image")
    a = ap.parse_args()
    raster.set_numerics()
    vq = raster.load_vq(a.weights, "cuda")
    z = np.load(a.tokens)
    sel, name = z["sel"], str(z["set"])
    d = np.load(Path(a.prep) / f"{name}.npz")
    imgs, true_tok = d["imgs"][sel], d["tokens"][sel]
    at = f"{a.at:g}"
    ok = (z[f"{a.pick}@{at}"] == true_tok).all(1)
    bad = (z[f"separate@{at}"] != true_tok).mean(1) > a.min_ter
    chosen = [int(i) for i in np.flatnonzero(ok & bad)[:a.k]]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"set": name, "chosen_run_index": chosen, "image_index": [int(sel[i]) for i in chosen], "files": [],
            "metrics": {}}
    met = Metrics("cuda", a.clip) if a.clip else None

    def write(arr, fname, ref=None):
        Image.fromarray(arr).save(out / fname)
        meta["files"].append(fname)
        if ref is not None:
            m = met(ref[None], arr[None]) if met is not None else {"psnr": psnr(ref[None], arr[None])}
            meta["metrics"][fname] = {k: float(np.asarray(v)[0]) for k, v in m.items()}

    for i in chosen:
        tag = f"{name}_{int(sel[i])}"
        write(imgs[i], f"{tag}_original.png")
        write(raster.decode(vq, torch.as_tensor(true_tok[i:i + 1].astype(np.int64)))[0], f"{tag}_vq.png", imgs[i])
        for snr in a.snrs.split(","):
            s = f"{float(snr):g}"
            for m in a.methods.split(","):
                key = f"{m}@{s}"
                if key not in z.files:
                    continue
                tok = z[key][i:i + 1].astype(np.int64)
                ter = float((tok[0] != true_tok[i]).mean())
                write(raster.decode(vq, torch.as_tensor(tok))[0], f"{tag}_{m}@{s}_ter{ter:.3f}.png", imgs[i])
    json.dump(meta, open(out / f"{name}_meta.json", "w"), indent=1)
    print("chosen", meta["image_index"], "files", len(meta["files"]))


if __name__ == "__main__":
    main()
