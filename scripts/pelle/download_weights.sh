#!/bin/bash
# Download model weights for Task 3 (run on the Pelle login node).
set -u
T=/proj/uppmax2026-1-299/jimcai/task3
module load Python/3.12.3-GCCcore-13.3.0
source "$T/envs/geo/bin/activate"
export HF_HOME="$T/hf_cache"
cd "$T/weights"
dl() {
  echo "== $1 -> $2 $(date)"
  if hf download "$1" --local-dir "$2" --exclude "*.pt" --exclude "*.png"; then echo "OK $1"; else echo "FAIL $1"; fi
}
dl facebook/map-anything map-anything
dl facebook/VGGT-1B VGGT-1B
dl yyfz233/Pi3 Pi3
dl yyfz233/Pi3X Pi3X
dl depth-anything/DA3NESTED-GIANT-LARGE-1.1 DA3NESTED-GIANT-LARGE-1.1
dl depth-anything/DA3METRIC-LARGE DA3METRIC-LARGE
echo "ALL_DONE $(date)"
