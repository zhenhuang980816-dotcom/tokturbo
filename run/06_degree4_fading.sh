#!/bin/bash
# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
# The code of information-node degree 4 (Section V-E and Table V of the supplementary material) and Rayleigh fast
# fading with the amplitude known at the receiver (Fig. 10(b) and Table V) (GPU).
source "$(dirname "$0")/env.sh"
D4="--genie 0 --save_tokens 1 --dv 4 --out $RUNS"
# ImageNetV2, unconditional priors, QPSK, rate 1/2
$RX $P256 $D4 --priors ar,mg --set imagenetv2 --mode uncond --n 512 --snrs=$(grid 0.0 0.2 10) --tag _dv4_p0
$RX $P256 $D4 --priors ar,mg --set imagenetv2 --mode uncond --n 512 --snrs=$(grid 0.1 0.2 9) --tag _dv4_p1
# the other columns of Table I (BP only at 384 x 384 pixels)
Q="--snrs=0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6"
Q16="--snrs=7,7.25,7.5,7.75,8,8.25,8.5,8.75,9,9.25,9.5"
$RX $P256 $D4 --priors mg --set coco --mode uncond --n 512 $Q --tag _dv4
$RX $P256 $D4 --priors mg --set kodak --mode uncond --n 24 --reps 8 --batch 24 $Q --tag _dv4
$RX $P256 $D4 --priors mg --set imagenetv2 --mode cond --n 512 --mod 16qam --rate 0.6667 $Q16 --tag _dv4
$RX $P256 $D4 --priors mg --set coco --mode uncond --n 256 --mod 16qam --rate 0.6667 $Q16 --tag _dv4
$RX $P384 $D4 --priors none --set imagenetv2 --mode cond --n 256 --batch 16 --snrs=0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4 \
    --tag _dv4
# Rayleigh fast fading: BP and TokTurbo on the degree-3 code, and BP and TokTurbo on the degree-4 code
F="--genie 0 --save_tokens 1 --fading rayleigh --set imagenetv2 --mode uncond --n 512 --out $RUNS"
$RX $P256 $F --priors ar,mg --snrs=$(grid 1.4 0.2 14) --tag _rayleigh_p0
$RX $P256 $F --priors ar,mg --snrs=$(grid 1.5 0.2 13) --tag _rayleigh_p1
$RX $P256 $F --priors mg --dv 4 --snrs=$(grid 1.8 0.1 21) --tag _rayleigh_dv4
