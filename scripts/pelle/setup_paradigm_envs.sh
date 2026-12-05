#!/bin/bash
# Build one venv per new model (pinned torch versions differ). Usage: setup_paradigm_envs.sh <dvlt|zipmap|lingbot|weights>
set -u
T=/proj/uppmax2026-1-299/jimcai/task3
module load Python/3.12.3-GCCcore-13.3.0
export HF_HOME="$T/hf_cache" PIP_DEFAULT_TIMEOUT=120
mk() { [ -d "$T/envs/$1" ] || python -m venv "$T/envs/$1"; source "$T/envs/$1/bin/activate"; pip install -q --upgrade pip; }
case "$1" in
  dvlt)
    mk dvlt
    pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
    pip install -e "$T/code/dvlt" ;;
  zipmap)
    mk zipmap
    pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
    pip install -e "$T/code/ZipMap" ;;
  lingbot)
    mk lingbot
    pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
    pip install -e "$T/code/lingbot-map[vis]"
    pip install flashinfer-python || echo "flashinfer failed; use --use_sdpa" ;;
  weights)
    source "$T/envs/geo/bin/activate"
    hf download nvidia/dvlt && echo "CACHED nvidia/dvlt"
    hf download coast01/ZipMap checkpoint_aff_inv.pt checkpoint_online.pt README.md && echo "CACHED coast01/ZipMap"
    hf download robbyant/lingbot-map lingbot-map.pt config.json skyseg_batch.onnx README.md && echo "CACHED robbyant/lingbot-map" ;;
esac
python -c "import torch; print('torch', torch.__version__)" 2>/dev/null
pip freeze > "$T/logs/pip_freeze_$1.txt" 2>/dev/null
echo "DONE $1 $(date)"
