# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Test images and their tokens. Every image is center-cropped to 384 x 384 pixels (the ADM crop of LlamaGen) and
tokenized with the VQ-16 tokenizer (24 x 24 tokens), and the crop is resized to 256 x 256 pixels (bicubic with
antialiasing, the same image region) and tokenized again (16 x 16 tokens). Writes <out>/prep/<set>.npz and
<out>/prep256/<set>.npz with imgs (N, S, S, 3) uint8, tokens (N, (S/16)^2) int32, labels (N,) int32 and ids (N,).
  python scripts/prepare_data.py --data data --weights weights --out work
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokturbo import data, raster  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default="imagenetv2:1000,coco:1000,kodak:24")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    raster.set_numerics()
    out384, out256 = Path(args.out) / "prep", Path(args.out) / "prep256"
    out384.mkdir(parents=True, exist_ok=True)
    out256.mkdir(parents=True, exist_ok=True)
    vq = raster.load_vq(args.weights)
    summary = {}
    for spec in args.sets.split(","):
        name, n = spec.split(":")
        items = data.listing(name, args.data, int(n))
        with ThreadPoolExecutor(8) as ex:
            imgs = np.stack(list(ex.map(raster.load_image, [it["path"] for it in items])))
        labels = np.array([it["label"] for it in items], np.int32)
        ids = np.array([it["id"] for it in items])
        toks = torch.cat([raster.encode(vq, imgs[i:i + args.batch]).cpu() for i in range(0, len(imgs), args.batch)])
        np.savez(out384 / f"{name}.npz", imgs=imgs, tokens=toks.numpy().astype(np.int32), labels=labels, ids=ids)
        imgs256 = np.stack([np.array(Image.fromarray(im).resize((256, 256), Image.BICUBIC, reducing_gap=None))
                            for im in imgs])
        toks256 = torch.cat([raster.encode(vq, imgs256[i:i + 32]).cpu() for i in range(0, len(imgs256), 32)])
        np.savez(out256 / f"{name}.npz", imgs=imgs256, tokens=toks256.numpy().astype(np.int32), labels=labels, ids=ids)
        summary[name] = {"n": len(items), "codes_used_384": int(len(np.unique(toks.numpy()))),
                         "codes_used_256": int(len(np.unique(toks256.numpy())))}
        print(name, summary[name], flush=True)
    json.dump(summary, open(Path(args.out) / "prep_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
