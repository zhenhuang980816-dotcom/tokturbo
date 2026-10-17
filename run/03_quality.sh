#!/bin/bash
# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
# PSNR, LPIPS, DISTS and CLIP similarity of the decoded token images (Fig. 5, and Figs. 13 and 14 of the supplementary
# material) (GPU). Needs run/02_main.sh.
source "$(dirname "$0")/env.sh"
shopt -s nullglob
FILES=("$RUNS"/tokens/tokens256__imagenetv2__uncond__n512_main_p*.npz "$RUNS"/tokens/tokens256__coco__uncond__n512_main_p*.npz
       "$RUNS"/tokens/tokens256__kodak__uncond__n192_main_p*.npz)
$PY scripts/quality_metrics.py --prep "$WORK/prep256" "$WORK/prep" --weights "$WEIGHTS" \
    --clip "$WEIGHTS/clip-vit-base-patch32" --tokens "${FILES[@]}" --out "$RUNS"
