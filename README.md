# TokTurbo: Generative Turbo Decoding for Visual Token Communication

**Author:** Huang Zhen | **Last modified:** 2026-12-15

This repository contains the code and the result data of the paper. An image is sent as the discrete indices of a visual tokenizer (LlamaGen VQ-16, 14 bits per token) over a standard digital link, one IRA LDPC codeword per image. TokTurbo is a receiver in which a frozen visual-token generator and the LDPC decoder exchange extrinsic information, while the transmitter remains unchanged. The code implements:

- **The soft-in soft-out prior (SSP)**: token likelihoods from the bit LLRs of the code, the fusion with the prediction of the generator into the token posterior, and the extrinsic LLR of every bit, for an any-order generator (RandAR), a masked generator (Halton-MaskGIT) and a raster generator (LlamaGen) with its causal context.
- **The reliable colored context (RCC)**: the token grid split into four interleaved classes, each predicted from the reliable tokens of the other three classes, i.e. the colored leave-out with four forward passes per call and the reliability gate with threshold tau.
- **The turbo iterative scheduling (TIS)** of Algorithm 1, the receivers of the comparison (BP only, one-shot fusion, token-domain iteration, gating and completion, CRC erasure and completion) and the variants of the ablation study (BP with the iteration budget of TokTurbo, one-shot fusion with the true tokens as context, the empty context, the single-pass context and the exact leave-one-out context).
- **The EXIT analysis**: the transfer functions of the priors and of the code measured as the receiver uses them, the tunnel condition (15), the Gaussian model of the reliable context (Proposition 1) and the context model (17), the area relation (20), and the gain prediction (21) with the finite-length thresholds (19).
- **The channel**: QPSK and Gray 16QAM, rates 1/2 and 2/3 by puncturing, AWGN and Rayleigh fast fading, IRA codes of information-node degrees 3 and 4.

The tables, the result figures and the numbers of the text of the paper and of the supplementary material can be regenerated in a few minutes on a CPU from the stored results in `paper_results/`.

## Contents

| Path | Content |
| --- | --- |
| `tokturbo/channel.py`, `tokturbo/ldpc.py` | Coded modulation over AWGN and Rayleigh fast fading, IRA codes and the sum-product decoder with a priori LLRs |
| `tokturbo/raster.py`, `tokturbo/anyorder.py`, `tokturbo/masked.py` | The raster, any-order and masked generators with their contexts, and the VQ-16 tokenizer |
| `tokturbo/receiver.py` | SSP, RCC and TIS, the receivers of the comparison and the EXIT measurement |
| `tokturbo/capacity.py`, `tokturbo/exit_chart.py`, `tokturbo/context_model.py` | Ideal and finite-length thresholds, EXIT area and tunnel condition, Gaussian model of the reliable context |
| `tokturbo/data.py`, `tokturbo/metrics.py` | Test images, PSNR, LPIPS, DISTS and CLIP similarity |
| `tokturbo/third_party/` | LlamaGen, RandAR and Halton-MaskGIT model code, unchanged (MIT, see the `LICENSE` and `SOURCE.md` of each folder) |
| `scripts/prepare_data.py` | Center crops of the test images and their tokens at 384 x 384 and 256 x 256 pixels |
| `scripts/run_receivers.py` | Sweep of the receivers over Es/N0, or the EXIT functions of the priors and of the code (`--exit`) |
| `scripts/code_exit.py`, `scripts/cross_entropy.py`, `scripts/code_length.py`, `scripts/gaussian_context.py` | EXIT functions of the codes of degrees 3 and 4, cross-entropies of the priors, code length of every image, Proposition 1 |
| `scripts/worked_example.py` | The worked example of Fig. 3 and Section III |
| `scripts/quality_metrics.py`, `scripts/visual_examples.py` | Quality of the decoded images, reconstructions for the visual comparisons |
| `run/*.sh` | The experiments of the paper in order (see below) |
| `paper_tools/tables.py`, `paper_tools/figures.py`, `paper_tools/supplement.py`, `paper_tools/visual.py` | Tables and numbers, result figures of the paper and of the supplementary material, visual comparisons |
| `paper_results/` | Results behind every table, number and figure (see `paper_results/README.md`) |
| `tests/` | Checks of the channel, the code and the contexts of the priors (CPU, no weights) |

## Installation

Python 3.12. The paper tools run on a CPU. The receivers need a CUDA GPU (the paper used NVIDIA V100 and A100 GPUs with PyTorch 2.9.1 and CUDA 12.6).

```bash
pip install -r requirements.txt
```

All commands are run from the repository root. New results are written to `runs/` in the layout of `paper_results/`.

## Data and weights

The test images and the weights are not redistributed. `bash run/00_setup.sh` downloads them to `data/` and `weights/` (or to `DATA` and `WEIGHTS`) and checks every Hugging Face file against its SHA-256:

- ImageNetV2 matched-frequency (Hugging Face dataset `vaishaal/ImageNetV2`, MIT), COCO val2017 (<https://cocodataset.org>) and the 24 Kodak images. The paper uses the first image of every ImageNetV2 class, of which 512 evenly spaced images are the test images and 256 of the other 488 the validation images of Table III, 512 evenly spaced images of the first 1000 COCO val2017 images, and the 24 Kodak images, each sent in 8 channel realizations. All images are center-cropped to 384 x 384 pixels and resized to 256 x 256 pixels, except for the resolution study at 384 x 384 pixels.
- LlamaGen (`FoundationVision/LlamaGen`, MIT): the VQ-16 tokenizer, GPT-L at 256 x 256 pixels and GPT-XL at 384 x 384 pixels. RandAR-XL (`ziqipang/RandAR`, MIT). Halton-MaskGIT (`llvictorll/Halton-MaskGIT`, MIT): base, small and tiny at 256 x 256 pixels and large at 384 x 384 pixels. CLIP ViT-B/32 (`openai/clip-vit-base-patch32`).

## Reproducing the paper

### 1. Tables, numbers and figures (CPU, minutes)

```bash
bash run/paper.sh
```

writes to `runs/paper/` the LaTeX bodies of Tables I to IV of the paper and of Table V of the supplementary material, `numbers.json` with the numbers of the text of both, Figs. 1, 4, 5 and 7 to 11 of the paper and Figs. 12 to 18 of the supplementary material, all from `paper_results/`. With matplotlib 3.10.9 the figures equal those of the paper. `RESULTS=runs bash run/paper.sh` does the same for a complete rerun. Figs. 6 and 19 show test images and come from `run/08_visual.sh`, and Figs. 2 and 3 are drawings, with the data of Fig. 3 from `scripts/worked_example.py`.

### 2. Experiments (GPU)

```bash
bash run/00_setup.sh              # data and weights
bash run/01_prepare.sh            # crops and tokens, Gaussian model of Proposition 1
bash run/02_main.sh               # receiver sweeps of Tables I and IV, Figs. 1, 4 and 9 to 11, Section V-C
bash run/03_quality.sh            # PSNR, LPIPS, DISTS and CLIP similarity
bash run/04_exit.sh               # EXIT functions, trajectory, cross-entropies
bash run/05_ablations.sh          # Tables II and III, thresholds tau, prior sizes
bash run/06_degree4_fading.sh     # degree-4 codes and Rayleigh fading
bash run/07_per_image.sh          # code lengths and the censored images below 0 dB
bash run/08_visual.sh             # worked example of Fig. 3, Figs. 6 and 19
```

Every sweep is split into parts of Es/N0 that can run on separate GPUs. The noise of every codeword is drawn from a seed that depends on its index and on Es/N0, so a rerun with the given batch sizes repeats the channel realizations of the paper. On one GPU, two runs give the same decoded tokens (checked on an A100). On another GPU type, floating-point differences can change a few decoded tokens near the threshold and the thresholds by a few hundredths of a decibel.

`python tests/test_channel.py`, `tests/test_ldpc.py`, `tests/test_anyorder.py` and `tests/test_masked.py` check the modulation, the code and the contexts of the priors (that no token enters its own prediction and that unreliable tokens change no prediction) on a CPU without weights.

## Where the numbers of the paper come from

| Paper | Result files | Produced by |
| --- | --- | --- |
| Fig. 1, Table I, Fig. 4, gains of Section V-B | `errors/errors*_main_p*.npz`, `receivers/turbo*_main_p*.json` | `run/02_main.sh` |
| Fig. 3, Section III | `example/worked_example.json` | `run/08_visual.sh` |
| Fig. 5, quality in Section V-B, Figs. 13 and 14 | `quality/metrics256__*_main_p*.json` | `run/03_quality.sh` |
| Section V-C, Table II | `errors/errors*_main_p*.npz` (`seplong`, `iter_<p>`, `genie_mg`), `receivers/*_abl_*.json` | `run/02_main.sh`, `run/05_ablations.sh` |
| Section V-D, Figs. 7 and 8 | `exit/theory_rho.json`, `exit/exit256__imagenetv2__cond__n64_exit2.json`, `receivers/turbo256__imagenetv2__cond__n128_trace.json`, `code_length/ce256_*.json` | `run/01_prepare.sh`, `run/04_exit.sh` |
| Fig. 9, the 26 configurations | `exit/exit256__*.json`, `receivers/turbo*.json` | `run/02`, `04`, `05` |
| Section V-E, Fig. 10, Table V | `receivers/*_se_p*.json`, `receivers/*_mgT.json`, `receivers/*_mgS.json`, `errors/*_rayleigh*.npz`, `errors/*_dv4*.npz` | `run/02`, `05`, `06` |
| Section V-F, Table III, Fig. 17 | `receivers/*_val_*.json`, `receivers/turbo256__imagenetv2__uncond__n512_main_p*.json` | `run/05_ablations.sh`, `run/02_main.sh` |
| Section V-G, Figs. 11 and 18 | `errors/*_main_p*.npz`, `errors/*_cens_*.npz`, `code_length/per_image_*.json` | `run/02_main.sh`, `run/07_per_image.sh` |
| Section V-H, Table IV | `receivers/turbo256__imagenetv2__uncond__n512_main_p*.json` (time per image, calls of the prior) | `run/02_main.sh` |
| Figs. 15 and 16 | `exit/exit256__*_exit_*.json`, `exit/exit_code__*.json`, `code_length/ce256_mg*.json` | `run/04_exit.sh` |

## Notes

- Receiver keys in the result files: `separate` (BP only), `seplong` (BP with the iteration budget of TokTurbo), `oneshot_<p>`, `iter_<p>`, `fill_<p>` (gating and completion), `crc_<p>` (CRC erasure and completion), `turbo_<p>` (TokTurbo) and `genie_<p>` (one-shot fusion with the true tokens as context), with the prior `<p>` = `ar` (raster), `ra` (any-order) or `mg` (masked).
- Thresholds are the Es/N0 at a token error rate of 1e-2, interpolated linearly in the logarithm of the token error rate, with a zero error count taken as half a token error over all tokens of the run, and 95% intervals from 1000 bootstrap resamples of the images (`paper_tools/common.py`).

## License

MIT, see `LICENSE`. The model code in `tokturbo/third_party/` keeps its own MIT licenses.
