#!/bin/bash
# Usage: sbatch [-t ...] finetune.sbatch <exp_name> [hydra overrides...]
# Fine-tunes ZipMap on 7-Scenes TrainSplit with ZipMap's own trainer (one H100, single-process DDP).
# Writes runs/e7_ft/<exp_name>/ (log, ckpts).
#SBATCH -A uppmax2026-1-299
#SBATCH -J e7_ft
#SBATCH -p gpu
#SBATCH --gres=gpu:h100:1
#SBATCH -c 16
#SBATCH -t 4:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --output=/proj/uppmax2026-1-299/jimcai/task3/logs/%x_%j.out
set -euo pipefail
EXP=$1; shift
T=/proj/uppmax2026-1-299/jimcai/task3
module load Python/3.12.3-GCCcore-13.3.0
source "$T/envs/zipmap/bin/activate"
export HF_HOME="$T/hf_cache" HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
CKPT=$(ls "$T"/hf_cache/hub/models--coast01--ZipMap/snapshots/*/checkpoint_aff_inv.pt | head -1)
cp "$T/code/finetune/ft_zipmap_7scenes.yaml" "$T/code/ZipMap/training/config/"
cd "$T/code/ZipMap/training"
export PYTHONPATH="$T/code/finetune:$T/code/ZipMap/training:$T/code/ZipMap:${PYTHONPATH:-}"
torchrun --standalone --nproc_per_node=1 launch.py --config ft_zipmap_7scenes \
  exp_name="$EXP" checkpoint.resume_checkpoint_path="$CKPT" "$@"
