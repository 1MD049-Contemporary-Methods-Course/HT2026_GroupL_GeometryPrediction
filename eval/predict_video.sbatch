#!/bin/bash
# Run one model on the own-video clips, for any member of project uppmax2026-1-299.
# Usage (from this eval/ directory, with T3_WORK exported, see docs/own_video_zh.md):
#   sbatch predict_video.sbatch <pi3|dvlt|zipmap|lingbot> <exp> [predict.py args]
# Uses the shared model envs and weights under /proj/uppmax2026-1-299/jimcai/task3 (read-only) and writes
# $T3_WORK/runs/<exp>/<model>/own/. The log goes to t3video_<jobid>.out in the submit directory.
#SBATCH -A uppmax2026-1-299
#SBATCH -J t3video
#SBATCH -p gpu
#SBATCH --gres=gpu:h100:1
#SBATCH -c 8
#SBATCH -t 0:45:00
#SBATCH --mail-type=END,FAIL
#SBATCH --output=t3video_%j.out
set -euo pipefail
M=$1; EXP=$2; shift 2
: "${T3_WORK:?export T3_WORK=/proj/uppmax2026-1-299/<your user>/task3_video first}"
T=/proj/uppmax2026-1-299/jimcai/task3
ENV=$M; [ "$M" = pi3 ] && ENV=geo
module load Python/3.12.3-GCCcore-13.3.0
source "$T/envs/$ENV/bin/activate"
export HF_HOME="$T/hf_cache" HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_COMPILE_DISABLE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd "$SLURM_SUBMIT_DIR"
python -u predict.py --model "$M" --out "$T3_WORK/runs/$EXP/$M" --datasets own "$@"
