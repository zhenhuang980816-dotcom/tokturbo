#!/bin/bash
# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
# Image-level analysis (Section V-G, Fig. 11 and Fig. 18 of the supplementary material) (GPU): the code length of
# every test image under the raster prior, and the images whose threshold is censored at the lowest point of the main
# sweep (decoded at every Es/N0 of it by the any-order or masked prior) sent again from -2.0 dB. Needs run/02_main.sh.
source "$(dirname "$0")/env.sh"
CL="$PY scripts/code_length.py --weights $WEIGHTS $P256"
$CL --mode uncond --errors "$RUNS/errors/errors256__imagenetv2__uncond__n512_main_p0.npz" \
    --out "$RUNS/code_length/per_image_imagenetv2_uncond.json"
$CL --mode uncond --errors "$RUNS/errors/errors256__coco__uncond__n512_main_p0.npz" \
    --out "$RUNS/code_length/per_image_coco.json"
censored() {   # image indices decoded at every Es/N0 of the main sweep by the any-order or the masked prior
    $PY - "$RUNS/errors" "$1" <<'PY'
import glob
import sys
import numpy as np
ok, sel = {}, None
for f in sorted(glob.glob(f"{sys.argv[1]}/errors256__{sys.argv[2]}_main_p*.npz")):
    z = np.load(f)
    sel = z["sel"]
    for k in z.files:
        if k.startswith(("turbo_ra@", "turbo_mg@")):
            m, s = k.split("@")
            ok.setdefault(m, []).append(z[k] == 0)
every = np.stack(ok["turbo_ra"]).all(0) | np.stack(ok["turbo_mg"]).all(0)
print(",".join(str(int(i)) for i in sorted(sel[every])))
PY
}
NEG1=$(grid -2.0 0.1 10)
NEG2=$(grid -1.0 0.1 10)
for spec in "imagenetv2 imagenetv2__uncond__n512" "coco coco__uncond__n512"; do
    set -- $spec
    CEN=$(censored "$2")
    C="$RX $P256 --genie 0 --priors ra,mg --set $1 --mode uncond --images $CEN --save_tokens 1 --out $RUNS"
    $C --snrs=$NEG1 --tag _cens_a
    $C --snrs=$NEG2 --tag _cens_b
done
