#!/bin/bash
# Install the Task 3 Python env (run on the Pelle login node).
set -eu
T=/proj/uppmax2026-1-299/jimcai/task3
module load Python/3.12.3-GCCcore-13.3.0
source "$T/envs/geo/bin/activate"
export HF_HOME="$T/hf_cache"
export PIP_DEFAULT_TIMEOUT=120
echo "== torch $(date)"
pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128
echo "== mapanything + extras $(date)"
cd "$T/code/map-anything"
pip install -e ".[pi3,depth-anything-3,data]"
echo "== hf cache $(date)"
for r in facebook/map-anything facebook/VGGT-1B yyfz233/Pi3 yyfz233/Pi3X depth-anything/DA3NESTED-GIANT-LARGE-1.1 depth-anything/DA3METRIC-LARGE; do
  hf download "$r" --exclude "*.pt" --exclude "*.png" > /dev/null && echo "CACHED $r" || echo "CACHE_FAIL $r"
done
pip freeze > "$T/logs/pip_freeze.txt"
echo "SETUP_DONE $(date)"
