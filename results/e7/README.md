# E7: fine-tuning ZipMap on 7-Scenes

Run 2026-12-06 on Pelle. Training: one H100 NVL, job 8229275 (81 min); evaluation: one T4, job 8229281.
Code: `finetune/` (dataset, config, sbatch) with ZipMap's own trainer; evaluation exactly as in E1
(`predict.py --zipmap-ckpt`, `evaluate.py`). The checkpoint was not kept (see below).

## Setup

- Start: the released affine-invariant checkpoint used in E1 (`checkpoint_aff_inv.pt`).
- Data: 7-Scenes official TrainSplit only (28 sequences, 26 000 frames); 4–24 frames per sample with up to
  40 frames between neighbours (the test clips use every 40th frame). Test sequences never seen.
- ZipMap's stage-3 recipe unchanged: camera (×5), depth (with gradient term) and local-point losses; AdamW,
  lr 1e-5 with 5 % warm-up and cosine decay, bf16, gradient clipping, EMA (decay 0.999). Full fine-tune
  (all 1.37 B parameters), 10 epochs × 200 steps = 2000 steps, up to 24 frames per step.
- Evaluated with the EMA weights. (`aggregator.patch_embed.mask_token` is not in the EMA state; it is only
  used for masked pre-training, not at inference.)
- 7-Scenes is not in ZipMap's original training data (29 datasets, `training/data/README.md`).

## Results (mean over sequences, same clips as E1)

| ZipMap | Dataset | Depth AbsRel ↓ | δ<1.25 ↑ | Pts RelErr ↓ | Pts Inlier@3% ↑ | AUC@3 ↑ | AUC@30 ↑ | ATE m ↓ |
|---|---|---|---|---|---|---|---|---|
| released | 7-Scenes | 0.066 | 0.934 | 0.086 | 0.240 | 0.175 | 0.818 | 0.067 |
| **fine-tuned** | 7-Scenes | **0.022** | **0.987** | **0.032** | **0.741** | **0.301** | **0.878** | **0.043** |
| released | ETH3D | **0.030** | **0.991** | **0.046** | **0.544** | **0.409** | **0.857** | **0.272** |
| fine-tuned | ETH3D | 0.056 | 0.975 | 0.091 | 0.218 | 0.116 | 0.752 | 0.398 |

For reference, the best E1 model on 7-Scenes (DVLT): AUC@3 0.211, AUC@30 0.842, ATE 0.053, Inlier@3% 0.283.
Per-sequence numbers: `metrics_per_seq.csv`; summary: `metrics_summary.csv`; training losses (every 10th
step): `train_loss.csv`. The 16 GB checkpoint and the raw 7-Scenes data were deleted after evaluation to free
shared disk. To re-train: re-download 7-Scenes (`scripts/pelle/download_datasets.sh`), then
`sbatch finetune/finetune.sbatch ft_e10 max_epochs=10 limit_train_batches=200 checkpoint.save_freq=10`.

## Reading

- **In-domain the weakest model becomes the best.** On the 7-Scenes test sequences, depth error drops to a
  third, the point inlier ratio triples (0.24 → 0.74), and pose AUC@3 rises from 0.18 to 0.30, well above
  every released model in E1 (best: DVLT 0.21). 2000 steps (81 min on one H100) are enough.
- **Out of domain it forgets.** On ETH3D (outdoor and indoor, DSLR, larger scenes) every metric gets worse:
  AUC@3 0.41 → 0.12, inlier ratio 0.54 → 0.22, ATE 0.27 → 0.40 m. A full fine-tune on one small indoor
  dataset trades general ability for the target domain (catastrophic forgetting).
- **Why the 7-Scenes gain is partly "easy".** The train and test splits are different recordings of the
  *same seven rooms*, so the model can learn the rooms themselves. And the GT depth comes from the same
  Kinect sensor in both splits (not registered to the RGB camera; nominal intrinsics), so part of the
  depth/point gain is learning that sensor's conventions. The pose gain (GT from KinectFusion tracking) is
  the less biased signal. This is domain (and scene) adaptation, not a better model in general.
- **Takeaway for the paradigm story:** the gap between architectures in E1 is smaller than the gap a little
  in-domain data makes. Which architecture is "best" depends on the data it was trained on as much as on the
  design.
