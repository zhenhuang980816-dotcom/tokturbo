#!/bin/bash
# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
# EXIT functions of the priors and of the code, the measured trajectory and the reliable context on the real BP output
# (Figs. 7 to 9, and Figs. 15 and 16 of the supplementary material), and the cross-entropies of the priors for the
# check of (20) (GPU).
source "$(dirname "$0")/env.sh"
IAS="0,0.1,0.2,0.3,0.4,0.5,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.925,0.95,0.975,0.99"
SNRS=$(grid -0.2 0.05 37)
X="$RX $P256 --genie 0 --n 64 --exit --ias $IAS --out $RUNS"
# class-conditional priors: first-call and later-call contexts at four thresholds, true tokens, empty context and
# random fractions of true tokens, and the code at Es/N0 from -0.2 to 1.6 dB
$X --priors ar,ra,mg --set imagenetv2 --mode cond --taus 0.3,0.5,0.7,0.9 --fracs 0,0.1,0.25,0.5,0.75,0.9,1 \
    --snrs=$SNRS --tag _exit2
# smaller masked priors and the unconditional priors on ImageNetV2 and COCO
$X --priors mg --mg_model MaskGIT-T-256 --set imagenetv2 --mode cond --taus 0.5 --snrs=1.0 --tag _exit_mgT
$X --priors mg --mg_model MaskGIT-S-256 --set imagenetv2 --mode cond --taus 0.5 --snrs=1.0 --tag _exit_mgS
$X --priors ar,ra,mg --set imagenetv2 --mode uncond --taus 0.5 --snrs=1.0 --tag _exit_uncond
$X --priors ar,ra,mg --set coco --mode uncond --taus 0.5 --snrs=1.0 --tag _exit_uncond
# codes of information-node degrees 3 and 4 with the prior curves of the unconditional run
$PY scripts/code_exit.py $P256 --set imagenetv2 --n 64 --dvs 3,4 \
    --prior "$RUNS/exit/exit256__imagenetv2__uncond__n64_exit_uncond.json" --out "$RUNS"
# measured trajectory of the closed loop and the context of the first call on the real BP output
$RX $P256 --genie 0 --priors ar,ra,mg --set imagenetv2 --mode cond --n 128 --trace_mi 1 \
    --snrs=0.3,0.5,0.6,0.7,0.8,1.0,1.2 --tag _trace --out "$RUNS"
# cross-entropies: raster and any-order priors with the raster context, any-order and masked priors (three sizes) with
# the colored context of the true tokens
$PY scripts/cross_entropy.py $P256 --weights "$WEIGHTS" --priors ar,ra --name ce256_raster_anyorder.json --out "$RUNS"
for s in B S T; do
    $PY scripts/cross_entropy.py $P256 --weights "$WEIGHTS" --priors mg --mg_model MaskGIT-$s-256 \
        --name ce256_mg$s.json --out "$RUNS"
done
