#!/bin/bash
# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
# The receiver sweeps of Tables I and IV, Figs. 1, 4 and 9 to 11, the variants of the closed loop in Section V-C and
# Figs. 12, 17 and 18 of the supplementary material (GPU), with the decoded tokens for Figs. 5 and 6. Every sweep is
# split into parts of Es/N0 that can run on different GPUs. The batch size fixes which codewords share a noise draw, so
# keep the given values.
#   QPSK, rate 1/2, 256 x 256: ImageNetV2 (unconditional and class-conditional priors), COCO, Kodak (24 images in 8
#   channel realizations); 16QAM, rate 2/3: ImageNetV2 (class labels) and COCO; QPSK at 384 x 384; ImageNetV2 at QPSK
#   rate 2/3 and 16QAM rate 1/2 (spectral efficiency).
source "$(dirname "$0")/env.sh"
ALL="--priors ar,ra,mg --extra iter,fill,crc,seplong --fill_priors mg --genie 1 --save_tokens 1"
Q=("0,0.1,0.2,0.3" "0.4,0.5,0.6,0.7" "0.8,0.9,1.0,1.1" "1.2,1.3,1.4,1.5,1.6")
for i in "${!Q[@]}"; do
    $RX $P256 $ALL --set imagenetv2 --mode uncond --n 512 --snrs=${Q[$i]} --tag _main_p$i --out "$RUNS"
    $RX $P256 $ALL --set imagenetv2 --mode cond --n 512 --snrs=${Q[$i]} --tag _main_p$i --out "$RUNS"
    $RX $P256 $ALL --set coco --mode uncond --n 512 --snrs=${Q[$i]} --tag _main_p$i --out "$RUNS"
done
$RX $P256 $ALL --set kodak --mode uncond --n 24 --reps 8 --batch 24 --snrs=0,0.1,0.2,0.3,0.4,0.5,0.6,0.7 --tag _main_p0 \
    --out "$RUNS"
$RX $P256 $ALL --set kodak --mode uncond --n 24 --reps 8 --batch 24 --snrs=0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5,1.6 \
    --tag _main_p1 --out "$RUNS"
Q16=("7,7.25,7.5" "7.75,8,8.25" "8.5,8.75,9,9.25,9.5")
for i in "${!Q16[@]}"; do
    $RX $P256 $ALL --set imagenetv2 --mode cond --n 512 --mod 16qam --rate 0.6667 --snrs=${Q16[$i]} --tag _main_p$i \
        --out "$RUNS"
done
$RX $P256 $ALL --set coco --mode uncond --n 256 --mod 16qam --rate 0.6667 --snrs=7,7.25,7.5,7.75,8 --tag _main_p0 \
    --out "$RUNS"
$RX $P256 $ALL --set coco --mode uncond --n 256 --mod 16qam --rate 0.6667 --snrs=8.25,8.5,8.75,9,9.25,9.5 --tag _main_p1 \
    --out "$RUNS"
X384="--priors ar,mg --ar_model GPT-XL --mg_model MaskGIT-L-384 --extra iter,seplong --genie 1 --save_tokens 1"
$RX $P384 $X384 --set imagenetv2 --mode cond --n 256 --batch 16 --snrs=0.2,0.3,0.4,0.5,0.6,0.7,0.8 --tag _main_p0 \
    --out "$RUNS"
$RX $P384 $X384 --set imagenetv2 --mode cond --n 256 --batch 16 --snrs=0.9,1.0,1.1,1.2,1.3,1.4 --tag _main_p1 \
    --out "$RUNS"
# spectral efficiency: QPSK at rate 2/3 and 16QAM at rate 1/2 on 256 class-conditional test images
SE="--priors ar,ra,mg --genie 0 --save_tokens 1 --set imagenetv2 --mode cond --n 256"
$RX $P256 $SE --mod qpsk --rate 0.6667 --snrs=1.8,2.0,2.2,2.4,2.6,2.8 --tag _se_p0 --out "$RUNS"
$RX $P256 $SE --mod qpsk --rate 0.6667 --snrs=3.0,3.2,3.4,3.6,3.8,4.0 --tag _se_p1 --out "$RUNS"
$RX $P256 $SE --mod 16qam --rate 0.5 --snrs=4.8,5.0,5.2,5.4,5.6,5.8 --tag _se_p0 --out "$RUNS"
$RX $P256 $SE --mod 16qam --rate 0.5 --snrs=6.0,6.2,6.4,6.6,6.8,7.0 --tag _se_p1 --out "$RUNS"
