# TokTurbo: Generative Turbo Decoding for Visual Token Communication
# Author: Huang Zhen
# Last modified: 2026-10-18
# Folders and the Python interpreter of the run scripts, sourced by run/*.sh. Every variable may be set beforehand.
#   DATA     test images (imagenetv2/, coco/, kodak/)
#   WEIGHTS  model weights
#   WORK     cropped images and their tokens (prep/ at 384 x 384, prep256/ at 256 x 256)
#   RUNS     results, in the layout of paper_results/
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
DATA=${DATA:-data}
WEIGHTS=${WEIGHTS:-weights}
WORK=${WORK:-work}
RUNS=${RUNS:-runs}
PY=${PY:-python}
mkdir -p "$RUNS"
P256="--prep $WORK/prep256"
P384="--prep $WORK/prep"
RX="$PY scripts/run_receivers.py --weights $WEIGHTS"
grid() { $PY -c "import sys; a, d, k = map(float, sys.argv[1:]); print(','.join(f'{a + d * i:.2f}'.rstrip('0').rstrip('.') for i in range(int(k))))" "$@"; }
