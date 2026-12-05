#!/bin/bash
#SBATCH -A uppmax2026-1-299
#SBATCH -J t3_smoke_h100
#SBATCH -p gpu
#SBATCH --gres=gpu:h100:1
#SBATCH -c 4
#SBATCH -t 0:15:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/proj/uppmax2026-1-299/jimcai/task3/logs/%x_%j.out
set -euo pipefail
T=/proj/uppmax2026-1-299/jimcai/task3
module load Python/3.12.3-GCCcore-13.3.0
source "$T/envs/geo/bin/activate"
export HF_HOME="$T/hf_cache"
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
cd "$T/code/map-anything"   # init_model_from_config resolves configs/ relative to the repo
python -u "$T/code/smoke_models.py" --video "$T/code/Pi3/examples/cartoon_horse.mp4" --out "$T/runs/smoke_${SLURM_JOB_ID}" --frames 8 "$@"
