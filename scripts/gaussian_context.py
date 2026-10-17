# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
"""Reliable fraction, wrong fraction and the bounds of Proposition 1 under the Gaussian model (tokturbo/
context_model.py) on a grid of I_A, for Fig. 7. Runs on a CPU.
  python scripts/gaussian_context.py --out runs/exit/theory_rho.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tokturbo import context_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ias = [round(x, 3) for x in np.arange(0.3, 0.951, 0.025)] + [0.96, 0.97, 0.98, 0.99, 0.995]
    rows = context_model.table(ias)
    print("I_A    P_b     P_c     rho(0.5) [lower, upper]   wrong/rel")
    for r in rows:
        print(f"{r['ia']:.3f}  {r['p_bit']:.4f}  {r['p_c']:.4f}  {r['rho_0.5']:.4f} [{r['lower_0.5']:.3f}, "
              f"{r['upper_0.5']:.3f}]  {r['wrong_0.5'] / max(r['rho_0.5'], 1e-12):9.4f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
