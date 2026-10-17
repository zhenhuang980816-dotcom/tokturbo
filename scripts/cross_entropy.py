# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Cross-entropy of the 256 x 256 token images under the priors (Section V-D, check of (20)):
  raster   LlamaGen-L-256 (ar) and RandAR-XL (ra) with all earlier tokens visible, -log2 q(z_t | z_<t). The sum over
           t is the code length of the token image, so its mean per token is the cross-entropy rate h_q.
  colored  RandAR-XL (ra) and Halton-MaskGIT (mg) with all tokens of the other classes visible,
           -log2 q(z_t | other classes), the end point (I_A -> 1) of the transfer function with the true context.
  python scripts/cross_entropy.py --prep work/prep256 --weights weights --sets imagenetv2:cond --priors ar,ra \
      --name ce256_raster_anyorder.json --out runs
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokturbo import anyorder, masked, raster  # noqa: E402

LN2 = math.log(2)


@torch.no_grad()
def nll_bits(logits, tok):
    return (-torch.log_softmax(logits, -1).gather(-1, tok[..., None]).squeeze(-1) / LN2).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--sets", default="imagenetv2:cond,imagenetv2:uncond,coco:uncond,kodak:uncond")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--priors", default="ar,ra")
    ap.add_argument("--mg_model", default="MaskGIT-B-256")
    ap.add_argument("--name", default="ce256.json")
    ap.add_argument("--out", required=True, help="result folder")
    a = ap.parse_args()
    raster.set_numerics()
    out = Path(a.out) / "code_length"
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    pri = a.priors.split(",")
    ar = raster.load_gpt("GPT-L-256", a.weights, dev, dtype=torch.float32) if "ar" in pri else None
    rm = anyorder.load_randar("RandAR-XL", a.weights, dev, dtype=torch.float32) if "ra" in pri else None
    gm = masked.load_maskgit(a.mg_model, a.weights, dev, dtype=torch.float32) if "mg" in pri else None
    res = {}
    for spec in a.sets.split(","):
        name, mode = spec.split(":")
        d = np.load(Path(a.prep) / f"{name}.npz")
        tokens, labels = d["tokens"], d["labels"]
        classes = labels if mode == "cond" else np.full(len(tokens), raster.NULL_CLASS)
        acc = {}
        for i in range(0, len(tokens), a.batch):
            tok = torch.as_tensor(tokens[i:i + a.batch], device=dev, dtype=torch.long)
            cl = classes[i:i + a.batch]
            every = torch.ones_like(tok, dtype=torch.bool)
            if ar is not None:
                acc.setdefault("ar_raster", []).append(nll_bits(raster.teacher_logits(ar, tok, cl), tok))
            if rm is not None:
                acc.setdefault("ra_raster", []).append(nll_bits(anyorder.sequence_logits(rm, tok, cl), tok))
                acc.setdefault("ra_colored", []).append(nll_bits(anyorder.colored_logits(rm, tok, every, cl), tok))
            if gm is not None:
                acc.setdefault("mg_colored", []).append(nll_bits(masked.colored_logits(gm, tok, every, cl), tok))
        res[spec] = {k: {"bits_per_token": float(np.concatenate(v).mean()),
                         "per_image_pct": {p: float(np.percentile(np.concatenate(v).mean(1), p)) for p in (5, 50, 95)}}
                     for k, v in acc.items()}
        res[spec]["n"] = int(len(tokens))
        print(spec, {k: round(v["bits_per_token"], 3) for k, v in res[spec].items() if k != "n"}, flush=True)
    json.dump(res, open(out / a.name, "w"), indent=1)


if __name__ == "__main__":
    main()
