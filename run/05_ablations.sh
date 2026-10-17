#!/bin/bash
# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
# Ablations of RCC (Table II), the validation of tau and gamma (Table III), the thresholds tau of Fig. 9 and the
# smaller masked priors (Section V-E) on class-conditional ImageNetV2, QPSK, rate 1/2 (GPU).
source "$(dirname "$0")/env.sh"
G13="--snrs=0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4"
S11="--snrs=0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2"
A="$RX $P256 --genie 0 --set imagenetv2 --mode cond --out $RUNS"
# 2 x 2 factorial of the colored leave-out and the reliability gate, and the empty context (no token reaches 1.01)
for cfg in "colored 0.5 _abl_col_t05" "single 0.5 _abl_single_t05" "colored 0 _abl_col_t0" "single 0 _abl_single_t0" \
           "colored 1.01 _abl_free"; do
    set -- $cfg
    $A --priors ra,mg --ctx $1 --tau $2 --n 256 $G13 --tag $3
done
# exact leave-one-out against the colored context on 16 images
$A --priors mg --ctx loo --n 16 --batch 16 $G13 --tag _abl_loo
$A --priors mg --ctx colored --n 16 --batch 16 $G13 --tag _abl_col16
# tau and gamma on 256 validation images disjoint from the test images
for cfg in "0.5 0.8" "0.3 0.8" "0.7 0.8" "0.5 0.6" "0.5 1.0"; do
    set -- $cfg
    $A --priors ra,mg --split val --tau $1 --gamma $2 --n 256 --snrs=0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1 --tag _val_t$1_g$2
done
# further thresholds tau and the masked priors of 23M and 69M parameters on 256 test images
for t in 0.3 0.7 0.9; do $A --priors ra,mg --tau $t --n 256 $S11 --tag _tau$t; done
$A --priors mg --mg_model MaskGIT-T-256 --n 256 $S11 --tag _mgT
$A --priors mg --mg_model MaskGIT-S-256 --n 256 $S11 --tag _mgS
