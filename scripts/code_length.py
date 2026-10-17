# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Code length of every test image under the raster prior (LlamaGen-L-256) in bits per token, -log2 q(z) / n, which
Section V-G, Fig. 11 and Fig. 18 of the supplementary material use. The images are those of a receiver sweep (its
errors file gives the image index of every codeword).
  python scripts/code_length.py --prep work/prep256 --weights weights --mode uncond \
      --errors runs/main/errors256__imagenetv2__uncond__n512_main_p0.npz --out runs/code_length/per_image_imagenetv2_uncond.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokturbo import raster  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--errors", required=True, help="errors file of a sweep, for the image selection")
    ap.add_argument("--mode", default="cond", choices=["cond", "uncond"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    raster.set_numerics()
    z = np.load(a.errors)
    sel, name = z["sel"], str(z["set"])
    d = np.load(Path(a.prep) / f"{name}.npz")
    tok, labels = d["tokens"][sel], d["labels"][sel]
    classes = labels if a.mode == "cond" else np.full(len(sel), raster.NULL_CLASS)
    model = raster.load_gpt("GPT-L-256", a.weights, "cuda", dtype=torch.float32)
    bits = []
    for i in range(0, len(sel), 32):
        t = torch.as_tensor(tok[i:i + 32], device="cuda", dtype=torch.long)
        lp = torch.log_softmax(raster.teacher_logits(model, t, classes[i:i + 32]), -1)
        bits.append((-lp.gather(-1, t[..., None]).squeeze(-1) / math.log(2)).sum(1).cpu().numpy())
    h = np.concatenate(bits) / tok.shape[1]
    res = {"set": name, "mode": a.mode, "n": int(len(sel)), "bits_per_token": h.tolist()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(name, "bits per token", round(float(h.mean()), 3))


if __name__ == "__main__":
    main()
