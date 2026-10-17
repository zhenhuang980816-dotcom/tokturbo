# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""EXIT functions of the rate-1/2 IRA code for several information-node degrees (Section V-E and Fig. 16 of the
supplementary material), measured as in scripts/run_receivers.py --exit: Gaussian a priori LLRs of mutual information
I_A on the information bits, BPSK per real dimension (QPSK) over AWGN, I_E of the extrinsic LLRs of the information bits
after bp_iters iterations. The prior curves do not depend on the code, so this script measures the code curves only and
copies the prior curves of an existing EXIT result (--prior), which keeps the output in the format of an EXIT result.
  python scripts/code_exit.py --prep work/prep256 --set imagenetv2 --n 64 --dvs 3,4 \
      --prior runs/exit/exit256__imagenetv2__uncond__n64_exit_uncond.json --out runs
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokturbo.ldpc import IRACode  # noqa: E402
from tokturbo.receiver import NB, SEED, code_exit  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True)
    ap.add_argument("--set", default="imagenetv2")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--dvs", default="3,4")
    ap.add_argument("--snrs", default=",".join(f"{-0.2 + 0.05 * k:.2f}" for k in range(37)))
    ap.add_argument("--bp_iters", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--prior", required=True, help="EXIT result whose I_A grid and prior curves are reused")
    ap.add_argument("--out", required=True, help="result folder")
    a = ap.parse_args()
    dev = "cuda"
    pj = json.load(open(a.prior))
    ias = pj["ias"]
    d = np.load(Path(a.prep) / f"{a.set}.npz")
    N0 = len(d["tokens"])
    sel = np.array([(i * N0) // a.n for i in range(a.n)])
    tokens = d["tokens"][sel]
    (Path(a.out) / "exit").mkdir(parents=True, exist_ok=True)
    for dv in [int(x) for x in a.dvs.split(",")]:
        code = IRACode(tokens.shape[1] * NB, dv=dv, seed=SEED, device=dev)
        res = dict(pj)
        res.update({"ldpc": {}, "dv": dv, "bp_iters": a.bp_iters, "n_code": len(tokens)})
        for snr in [float(s) for s in a.snrs.split(",")]:
            res["ldpc"][f"{snr:g}"] = code_exit(code, tokens, ias, snr, a.bp_iters, a.batch)
            print(f"dv {dv} Es/N0 {snr:+.2f}", [round(v, 3) for v in res["ldpc"][f"{snr:g}"]], flush=True)
        json.dump(res, open(Path(a.out) / "exit" / f"exit_code__{a.set}__dv{dv}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
