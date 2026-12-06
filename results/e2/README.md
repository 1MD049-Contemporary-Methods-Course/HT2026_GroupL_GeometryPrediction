# E2: scaling with the number of views

Run 2026-12-06 on Pelle, one H100 NVL (94 GB) per model, jobs 8229202 (π3), 8229224 (DVLT), 8229204 (ZipMap),
8229205 (LingBot-Map). Code: `eval/prepare_clips.py --e2-seq`, `eval/predict_h100.sbatch`, `eval/evaluate.py
--pixel-stride 4`, `eval/plot_results.py e2`. Raw predictions stay on Pelle in `task3/runs/e2/`.

![E2 scaling](e2_scaling.png)

## Setup

- One sequence, 7-Scenes `office/seq-09` (1000 frames, 12.9 m camera path), N = 8, 16, …, 512, 1000 frames
  picked evenly over the whole sequence (`np.linspace`). Every N covers the same path; larger N means denser
  frames, not a longer path. N = 1000 is every frame.
- Same input sizes, checkpoints and settings as E1 (DVLT K = 12). DVLT decodes in chunks of 64 frames
  (`decode_chunk_size`; the heads are per frame, so the output is unchanged; without it 256 frames fails with
  a 32-bit index error in the head convolution).
- Time: one forward pass over all N frames after a warm-up, `torch.cuda.synchronize` before and after.
  Memory: `torch.cuda.max_memory_allocated`.
- Metrics as in E1, but scored on every 4th pixel in x and y (to bound CPU memory at N = 1000); GT depth
  beyond 10 m is ignored, as in E1.

## Results

| N | π3 s / GB | DVLT s / GB | ZipMap s / GB | LingBot-Map s / GB |
|---|---|---|---|---|
| 8 | 0.14 / 6.1 | 0.14 / 2.5 | 0.33 / 9.4 | 0.55 / 6.3 |
| 64 | 2.1 / 8.6 | 1.4 / 15.0 | 1.4 / 14.0 | 3.9 / 13.2 |
| 256 | 23.5 / 17.3 | 13.1 / 19.1 | 5.5 / 33.6 | 24.0 / 16.1 |
| 512 | 92.4 / 28.7 | 48.4 / 24.6 | 10.9 / 59.7 | 52.8 / 17.6 |
| 1000 | 345.9 / 50.7 | 184.2 / 39.3 | OOM | 109.4 / 20.5 |

| N | π3 AUC@30 | DVLT AUC@30 | ZipMap AUC@30 | LingBot-Map AUC@30 |
|---|---|---|---|---|
| 64 | 0.745 | 0.766 | 0.722 | 0.726 |
| 512 | 0.744 | 0.766 | 0.717 | 0.695 |
| 1000 | 0.743 | 0.769 | — | 0.360 |

All metrics per N: `metrics_per_seq.csv`; per-clip timing: `timing_<model>.json`.

## Reading

- **Runtime follows the architecture.** From 512 to 1000 frames (×1.95) π3 takes ×3.7 and DVLT ×3.8 time,
  i.e. quadratic: both use global attention over all frames (DVLT loops a smaller block, so from 128 frames
  on it is about 2× faster, but the slope is the same). ZipMap (×2.0 from 256 to 512) and LingBot-Map
  (×2.1 from 512 to 1000) are linear.
- **Memory does not follow the same order.** All four grow roughly linearly in memory (attention kernels do
  not store the N² matrix). ZipMap has the steepest slope (≈0.1 GB per frame) and is the only one that runs
  out of memory at 1000 frames, although it is the fastest. LingBot-Map's memory is almost flat beyond 64
  frames (bounded KV cache: 8 scale frames + a 64-frame sliding window): 20 GB at 1000 frames.
- **Accuracy is flat for the full-sequence models.** π3, DVLT and ZipMap give the same pose accuracy at 64
  and at 1000 frames: extra frames of the same path neither help nor hurt them.
- **LingBot-Map drifts at 1000 frames.** AUC@30 drops from 0.70 (512) to 0.36 and the point inlier ratio to
  0.005. It is gradual scale drift, not a crash: fitting the first fifth of the trajectory, the first 400
  frames match the 512-frame run, then the predicted step length grows from 1.1× to 2.7× the true one
  towards the end. A likely reason (not tested): at 1000 frames the 64-frame window spans only ~0.8 m of
  path, half the baseline it has at 512 frames. This is the price of a bounded memory; E4 looks at drift
  directly.
