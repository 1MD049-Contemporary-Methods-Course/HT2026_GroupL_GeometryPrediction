#!/bin/bash
# Usage: sbatch [-p ... --gres/--gpus ...] smoke_paradigms.sbatch <dvlt|zipmap|lingbot> [frames]
#SBATCH -A uppmax2026-1-299
#SBATCH -J t3_paradigm
#SBATCH -p haswell
#SBATCH --gpus=t4:1
#SBATCH -c 4
#SBATCH -t 0:30:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/proj/uppmax2026-1-299/jimcai/task3/logs/%x_%j.out
set -euo pipefail
M=$1; FR=${2:-8,32}
T=/proj/uppmax2026-1-299/jimcai/task3
module load Python/3.12.3-GCCcore-13.3.0
source "$T/envs/$M/bin/activate"
export HF_HOME="$T/hf_cache" HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_COMPILE_DISABLE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u "$T/code/smoke_paradigms.py" --model "$M" --video "$T/code/Pi3/examples/cartoon_horse.mp4" \
  --out "$T/runs/paradigm_${M}_${SLURM_JOB_ID}" --frames "$FR"
