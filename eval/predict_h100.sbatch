#!/bin/bash
# Usage: sbatch predict_h100.sbatch <pi3|dvlt|zipmap|lingbot> <exp> [predict.py args]
# Writes runs/<exp>/<model>/. H100 variant of predict.sbatch.
#SBATCH -A uppmax2026-1-299
#SBATCH -J t3_predict
#SBATCH -p gpu
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH -t 1:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/proj/uppmax2026-1-299/jimcai/task3/logs/%x_%j.out
set -euo pipefail
M=$1; EXP=$2; shift 2
T=/proj/uppmax2026-1-299/jimcai/task3
ENV=$M; [ "$M" = pi3 ] && ENV=geo
module load Python/3.12.3-GCCcore-13.3.0
source "$T/envs/$ENV/bin/activate"
export HF_HOME="$T/hf_cache" HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_COMPILE_DISABLE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$T/code/eval"
python -u predict.py --model "$M" --out "$T/runs/$EXP/$M" "$@"
