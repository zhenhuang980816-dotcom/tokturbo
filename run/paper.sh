#!/bin/bash
# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
# Tables, numbers and result figures of the paper and of the supplementary material from the stored results (CPU, a few
# minutes). RESULTS=runs bash run/paper.sh uses a complete rerun instead of paper_results/.
source "$(dirname "$0")/env.sh"
RESULTS=${RESULTS:-paper_results}
OUT=${OUT:-$RUNS/paper}
$PY paper_tools/tables.py --results "$RESULTS" --out "$OUT"
$PY paper_tools/figures.py --results "$RESULTS" --out "$OUT"
$PY paper_tools/supplement.py --results "$RESULTS" --out "$OUT"
