#!/bin/bash
# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
# Center crops of the test images and their VQ-16 tokens at 384 x 384 and 256 x 256 pixels (GPU), and the Gaussian
# model of Proposition 1 (CPU).
source "$(dirname "$0")/env.sh"
$PY scripts/prepare_data.py --data "$DATA" --weights "$WEIGHTS" --out "$WORK"
$PY scripts/gaussian_context.py --out "$RUNS/exit/theory_rho.json"
