#!/bin/bash
# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
# The worked example of Fig. 3 and the visual comparisons (Fig. 6 and Fig. 19 of the supplementary material) (GPU):
# reconstructions of the first images that TokTurbo with the masked prior decodes at 0.6 dB while BP gets more than 30%
# of their tokens wrong, from the decoded tokens of the main sweep, then the figures. Needs run/02_main.sh.
source "$(dirname "$0")/env.sh"
$PY scripts/worked_example.py $P256 --weights "$WEIGHTS" --set imagenetv2 --mode uncond --snr 0.6 --pictures 1 \
    --out "$RUNS"
for set in imagenetv2 coco; do
    $PY scripts/visual_examples.py $P256 --weights "$WEIGHTS" --clip "$WEIGHTS/clip-vit-base-patch32" \
        --tokens "$RUNS/tokens/tokens256__${set}__uncond__n512_main_p1.npz" \
        --methods separate,oneshot_mg,iter_mg,turbo_mg --pick turbo_mg --snrs 0.6 --at 0.6 --out "$RUNS/visual"
done
mkdir -p "$RUNS/paper"
for k in 6 19; do
    $PY paper_tools/visual.py --vis "$RUNS/visual" --figure $k --out "$RUNS/paper/fig${k}_visual.pdf"
done
