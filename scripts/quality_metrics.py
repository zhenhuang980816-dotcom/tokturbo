# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Quality of the decoded token images (Fig. 5, and Figs. 13 and 14 of the supplementary material): every receiver and
Es/N0 of a file of decoded tokens (tokens<res>__<tag>.npz of scripts/run_receivers.py with --save_tokens) is decoded
with the VQ-16 decoder and compared with the original crop (PSNR, LPIPS AlexNet, DISTS, CLIP ViT-B/32 cosine
similarity). 'vq' is the error-free token image, the ceiling of every digital receiver. The originals come from the
first --prep folder whose token grid matches. Writes quality/metrics<res>__<tag>.json in the
result folder --out.
  python scripts/quality_metrics.py --prep work/prep256 work/prep --weights weights \
      --clip weights/clip-vit-base-patch32 --tokens runs/tokens/tokens256__imagenetv2__uncond__n512_main_p0.npz --out runs
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokturbo import raster  # noqa: E402
from tokturbo.metrics import Metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True, nargs="+")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--clip", required=True)
    ap.add_argument("--tokens", required=True, nargs="+")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", required=True, help="result folder")
    a = ap.parse_args()
    (Path(a.out) / "quality").mkdir(parents=True, exist_ok=True)
    raster.set_numerics()
    dev = "cuda"
    vq = raster.load_vq(a.weights, dev)
    met = Metrics(dev, a.clip)
    for f in a.tokens:
        f = Path(f)
        z = np.load(f)
        sel, name = z["sel"], str(z["set"])
        arr0 = next(z[k] for k in z.files if "@" in k)
        d = next(dd for dd in (np.load(Path(pd) / f"{name}.npz") for pd in a.prep)
                 if dd["tokens"].shape[1] == arr0.shape[1])
        ref, true_tok = d["imgs"][sel], d["tokens"][sel]

        def score(tok):
            acc = {}
            for i in range(0, len(tok), a.batch):
                out = raster.decode(vq, torch.as_tensor(tok[i:i + a.batch].astype(np.int64), device=dev))
                for k, v in met(ref[i:i + a.batch], out).items():
                    acc.setdefault(k, []).append(v)
            return {k: float(np.nanmean(np.concatenate(v))) for k, v in acc.items()}

        res = {"set": name, "n": int(len(sel)), "lpips_name": met.lpips_name, "vq": score(true_tok), "rows": {}}
        print(f.name, "vq", {k: round(v, 4) for k, v in res["vq"].items()}, flush=True)
        for key in sorted(k for k in z.files if "@" in k):
            m, snr = key.split("@")
            res["rows"].setdefault(snr, {})[m] = score(z[key])
            print(f.name, snr, m, {k: round(v, 4) for k, v in res["rows"][snr][m].items()}, flush=True)
        out_name = re.sub(r"^tokens", "metrics", f.name).replace(".npz", ".json")
        json.dump(res, open(Path(a.out) / "quality" / out_name, "w"), indent=1)


if __name__ == "__main__":
    main()
