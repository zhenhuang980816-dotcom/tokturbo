# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""TokTurbo: closed-loop decoding of visual tokens, in which a pretrained visual-token generator and an LDPC decoder
exchange extrinsic information.

channel        coded modulation (QPSK, Gray 16QAM), AWGN and Rayleigh fast fading, exact bit LLRs, puncturing
ldpc           irregular repeat-accumulate (IRA) LDPC codes and the sum-product decoder with a priori LLRs
raster         LlamaGen raster prior and the VQ-16 tokenizer
anyorder       RandAR any-order prior with the reliable colored context
masked         Halton-MaskGIT masked prior with the reliable colored context and the exact leave-one-out context
receiver       the soft-in soft-out prior (SSP), the receivers of the paper (TokTurbo, BP only, one-shot fusion,
               token-domain iteration, completion after gating or CRC erasure, one-shot fusion with the true context)
               and the EXIT measurement of the priors and the code
capacity       BICM capacity and dispersion, ideal and finite-length thresholds
exit_chart     area under an EXIT function, decoding trajectory and the tunnel condition with a calibrated delta
context_model  Gaussian model of the reliable context (Proposition 1)
data           test images of ImageNetV2, COCO and Kodak
metrics        PSNR, LPIPS, DISTS and CLIP similarity

The modules that need PyTorch are imported only where they are used, so the analysis modules (capacity, exit_chart,
context_model) and the paper tools run without it.
"""
