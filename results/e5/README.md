# E5: Own video IMG_9046 — no ground truth

## Input

- Video: `IMG_9046.MOV`
- Recording date: **2026-12-11**.
- Location: **Ångströmlaboratoriet**.
- Phone: **Apple iPhone 16**.
- Lens/zoom setting: **1×**.
- Stabilisation: **Action mode enabled**.
- Decoded video: landscape, **2816 × 1584 pixels**, approximately **29.98 fps**, **5,507 frames**, and **183.7 seconds**, according to the preprocessing log.
- Camera path: a closed-loop recording. The camera returned to the starting position with the same viewing direction. No ground-truth camera trajectory was recorded.

## Processing

The video was processed using `eval/prepare_video.py` with the following parameters:

`--video IMG_9046.MOV --name img9046 --fps 5 --max-frames 512 --start 1 --end 1`

The first and last second were removed, leaving approximately **181.7 seconds**. The frame limit was reached, so **512 frames were sampled uniformly across the entire trimmed video**, with an effective average sampling rate of approximately **2.82 frames/s**.

The script flagged **0 frames** as potentially blurry using its Laplacian-variance heuristic.

Two clips were generated:

| Clip | Frames | Sampling |
| --- | ---: | --- |
| `img9046/full` | 512 | Uniform sampling across the trimmed video, including its first and last retained frames. |
| `img9046/n064` | 64 | Uniform selection from `full`, retaining the same first and last frames. |

Model-input image sizes were **518 × 294** and **504 × 280 pixels** (width × height).

Models: **pi3, dvlt, zipmap, and lingbot**.

Prediction used `eval/predict_video.sbatch`. The submitted script requested **one H100 GPU per model, 8 CPUs, and a 45-minute time limit**. The actual GPU model is not recorded in the supplied CSV, so the timing and memory values below are reported as logged.

- LingBot-Map keyframe interval: **2**.
- Reference model for relative comparisons: **pi3**.
- Evaluation script: `eval/eval_video.py`.
- Point-cloud export: enabled using `--ply`.

Raw video, prepared inputs, and predictions remain on Pelle:

`/proj/uppmax2026-1-299/shch1790/task3_video/`

## Results

Values are taken from [metrics_video.csv](metrics_video.csv).

Lower is better for the reported error measures, runtime, and peak memory. Higher is better for Depth D1.25.

ATE, rotation agreement, and depth agreement are calculated against **pi3 predictions**, not ground truth.

A dash denotes an unavailable value (`nan` in the CSV).

### Full sequence — 512 frames

#### Trajectory and loop closure

| Model | Loop gap rel. ↓ | Loop rot. (°) ↓ | ATE vs. pi3 ↓ | Rot. vs. pi3 (°) ↓ |
| --- | ---: | ---: | ---: | ---: |
| pi3 (reference) | 0.0033 | 4.28 | 0.0000 | 0.00 |
| dvlt | 0.0004 | 5.00 | 0.0377 | 13.86 |
| zipmap | 0.0077 | 8.22 | 0.0371 | 51.41 |
| lingbot | 0.0008 | 4.39 | 0.0235 | 17.24 |

#### Depth agreement with pi3 and computational cost

| Model | Depth AbsRel ↓ | Depth D1.25 ↑ | Time (s) ↓ | Peak GPU memory (GB) ↓ |
| --- | ---: | ---: | ---: | ---: |
| pi3 (reference) | — | — | 58.63 | 22.4 |
| dvlt | 0.0179 | 0.9752 | 28.29 | 18.2 |
| zipmap | 0.0093 | 0.9937 | 8.66 | 47.8 |
| lingbot | 0.0116 | 0.9981 | 36.38 | 13.8 |

### Subset — 64 frames

#### Trajectory and loop closure

| Model | Loop gap rel. ↓ | Loop rot. (°) ↓ | ATE vs. pi3 ↓ | Rot. vs. pi3 (°) ↓ |
| --- | ---: | ---: | ---: | ---: |
| pi3 (reference) | 0.0048 | 3.73 | 0.0000 | 0.01 |
| dvlt | 0.0009 | 4.95 | 0.0613 | 24.54 |
| zipmap | 0.0201 | 4.00 | 0.0578 | 38.31 |
| lingbot | 0.0013 | 4.03 | 0.0368 | 26.99 |

#### Depth agreement with pi3 and computational cost

| Model | Depth AbsRel ↓ | Depth D1.25 ↑ | Time (s) ↓ | Peak GPU memory (GB) ↓ |
| --- | ---: | ---: | ---: | ---: |
| pi3 (reference) | — | — | 1.51 | 10.3 |
| dvlt | 0.0165 | 0.9713 | 0.96 | 11.8 |
| zipmap | 0.0096 | 0.9931 | 1.20 | 13.1 |
| lingbot | 0.0124 | 0.9953 | 3.02 | 12.1 |

### Metric interpretation

- **Loop gap rel.** (`loop_gap_rel`): distance between the estimated first and last camera positions, divided by the estimated trajectory length.
- **Loop rot.** (`loop_rot_deg`): orientation difference between the estimated first and last camera poses.
- **ATE vs. pi3** (`ate_vs_ref_rel`): relative trajectory discrepancy against pi3.
- **Rot. vs. pi3** (`rot_vs_ref_deg`): orientation discrepancy against pi3.
- **Depth AbsRel** (`depth_absrel_vs_ref`): depth discrepancy against pi3.
- **Depth D1.25** (`depth_d125_vs_ref`): depth agreement with pi3.
- **Time** (`infer_s`): reported inference time.
- **Peak GPU memory** (`peak_mem_gb`): reported peak GPU memory usage.

Because the recording returns to its starting pose, the loop metrics provide useful closure proxies. A small endpoint gap alone does not establish that the trajectory or scene geometry is correct.

The pi3 ATE and rotation comparison values are self-comparisons. Its zero or near-zero values do not demonstrate superior accuracy. Depth comparison values for pi3 were not reported.

## Visualisations

### Camera trajectories

![Camera trajectories](trajectories.png)

Top-view estimated camera paths, aligned to the reference. Circles mark the first frame and squares mark the last frame.

### Full-sequence point clouds

![Full-sequence point clouds](clouds_full.png)

### 64-frame point clouds

![64-frame point clouds](clouds_n064.png)

Within each point-cloud figure, the models use the same input frames and a common virtual camera, with alignment to pi3. These are fixed-view renderings of the reconstructed clouds.

## Observations

- **Loop closure:** DVLT has the smallest normalised endpoint gap in both clips: **0.0004** with 512 frames and **0.0009** with 64 frames. pi3 has the smallest endpoint orientation difference: **4.28°** and **3.73°**, respectively. These measures assess closure, not the correctness of the complete route.

- **Differences between models:** Among the non-reference models, LingBot-Map has the lowest translational ATE relative to pi3: **0.0235** for the full sequence and **0.0368** for the 64-frame subset. DVLT has the lowest orientation difference relative to pi3: **13.86°** and **24.54°**. ZipMap has larger orientation differences of **51.41°** and **38.31°**. All three non-reference models have higher ATE relative to pi3 on the 64-frame subset than on the full sequence.

- **Point-cloud appearance:** In the 512-frame rendering, LingBot-Map shows the clearest rectangular layout. pi3 shows more scattered points and uneven surfaces, DVLT has a more compact and folded appearance, and ZipMap forms a thin, elongated structure. The 64-frame renderings also show partial or narrow structures. These observations describe the displayed views.

- **Depth agreement:** ZipMap has the lowest depth AbsRel relative to pi3 in both clips (**0.0093** and **0.0096**), while LingBot-Map has the highest depth D1.25 agreement (**0.9981** and **0.9953**). These are comparisons with pi3 predictions.

- **Runtime and memory:** For 512 frames, ZipMap is the fastest (**8.66 s**) but has the highest reported peak GPU memory (**47.8 GB**). LingBot-Map has the lowest full-sequence peak memory (**13.8 GB**) and takes **36.38 s**. For 64 frames, DVLT is the fastest (**0.96 s**), while pi3 uses the least peak memory (**10.3 GB**).

## Limitations

This experiment contains one handheld recording and has no ground-truth camera trajectory, depth map, or 3D model.

Action mode was enabled, and its effect was not tested separately.

**Agreement with pi3 does not establish ground-truth accuracy.**
