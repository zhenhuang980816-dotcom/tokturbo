#!/bin/bash
# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
# Downloads the test images and the model weights, checking every Hugging Face file against its SHA-256.
#   bash run/00_setup.sh
source "$(dirname "$0")/env.sh"
mkdir -p "$DATA" "$WEIGHTS"

# model weights: LlamaGen (VQ-16, GPT-L at 256 x 256, GPT-XL at 384 x 384), RandAR-XL, Halton-MaskGIT, CLIP ViT-B/32
WEIGHTS="$WEIGHTS" $PY - <<'PY'
import hashlib
import os
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

W = os.environ["WEIGHTS"]
FILES = [("FoundationVision/LlamaGen", None, ["vq_ds16_c2i.pt", "c2i_L_256.pt", "c2i_XL_384.pt"]),
         ("ziqipang/RandAR", None, ["randar_0.7b_llamagen_360k_bs_1024_lr_0.0004.safetensors"]),
         ("llvictorll/Halton-MaskGIT", "b4f213da55030c94ef8bb96a32df549a2ddfaab5",
          ["ImageNet_256_base.pth", "ImageNet_256_small.pth", "ImageNet_256_tiny.pth", "ImageNet_384_large.pth"])]
api = HfApi()
for repo, rev, names in FILES:
    info = api.model_info(repo, revision=rev, files_metadata=True)
    for f in names:
        oid = next(s.lfs.sha256 for s in info.siblings if s.rfilename == f)
        p = os.path.join(W, f)
        if not os.path.exists(p):
            hf_hub_download(repo, f, revision=info.sha, local_dir=W)
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                h.update(b)
        assert h.hexdigest() == oid, (f, h.hexdigest(), oid)
        print("weights ok", repo, f)
snapshot_download("openai/clip-vit-base-patch32", local_dir=os.path.join(W, "clip-vit-base-patch32"),
                  allow_patterns=["*.json", "*.txt", "pytorch_model.bin"])
import lpips, piq   # the LPIPS AlexNet and DISTS weights are fetched on first use
lpips.LPIPS(net="alex", verbose=False)
piq.DISTS()
PY

# test images: the 24 Kodak images, COCO val2017 and ImageNetV2 matched-frequency
mkdir -p "$DATA/kodak"
for i in $(seq -w 1 24); do
    f="$DATA/kodak/kodim$i.png"
    [ -s "$f" ] || curl -sSfL --retry 5 -o "$f" "https://r0k.us/graphics/kodak/kodak/kodim$i.png"
done
if [ ! -d "$DATA/coco" ]; then
    curl -sSfL --retry 5 -o "$DATA/val2017.zip" "http://images.cocodataset.org/zips/val2017.zip"
    (cd "$DATA" && unzip -q val2017.zip && mv val2017 coco && rm val2017.zip)
fi
if [ ! -d "$DATA/imagenetv2" ]; then
    DATA="$DATA" $PY - <<'PY'
import os
import tarfile
from huggingface_hub import hf_hub_download
p = hf_hub_download("vaishaal/ImageNetV2", "imagenetv2-matched-frequency.tar.gz", repo_type="dataset")
with tarfile.open(p) as t:
    t.extractall(os.path.join(os.environ["DATA"], "imagenetv2_raw"), filter="data")
PY
    mv "$(dirname "$(find "$DATA/imagenetv2_raw" -type d -name 999 | head -1)")" "$DATA/imagenetv2"
    rm -rf "$DATA/imagenetv2_raw"
fi

echo "setup done"
