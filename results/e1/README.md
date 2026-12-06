# E1: accuracy on the same inputs

Run 2026-12-06 on Pelle, one Tesla T4 (16 GB) per model, jobs 8229181–8229184. Code: `eval/`
(`prepare_clips.py` → `predict.py` → `evaluate.py`). Raw predictions stay on Pelle in `task3/runs/e1/`.

## Setup

- **ETH3D** high-res multi-view training split, 11 scenes (meadow and terrace dropped, plus a few views with
  broken GT, as in the DA3 / LingBot-Map benchmark), all remaining images per scene (14–76), sorted by name.
  Undistorted DSLR images; GT depth mapped from the distorted images through the COLMAP thin-prism fisheye model.
- **7-Scenes**: all 18 official test sequences, every 40th frame (25 frames; stairs 13).
- Input size: 518 × 336 (ETH3D) / 518 × 378 (7-Scenes) for π3, ZipMap, LingBot-Map; 504 wide for DVLT.
  Same frames for every model.
- Models: π3 (`yyfz233/Pi3`), DVLT (`nvidia/dvlt`, released default K = 12 loop steps), ZipMap
  (`checkpoint_aff_inv.pt`), LingBot-Map (streaming, `num_scale_frames = 8`, SDPA attention).

## Metrics (definitions in `eval/evaluate.py`)

- Depth: one median scale per sequence, then AbsRel and δ < 1.25.
- Point map: Sim(3) Umeyama fit of predicted to GT world points, no ICP. RelErr = mean point error divided
  by that pixel's GT depth; Inlier@3% = share of pixels with relative error < 3 %.
- Pose: all frame pairs, AUC@3° / AUC@30° of max(rotation error, translation direction error); ATE in metres
  after a Sim(3) fit of camera centres.

## Results (mean over sequences)

| Model | Dataset | Depth AbsRel ↓ | δ<1.25 ↑ | Pts RelErr ↓ | Pts Inlier@3% ↑ | AUC@3 ↑ | AUC@30 ↑ | ATE m ↓ | Time s | Peak GB |
|---|---|---|---|---|---|---|---|---|---|---|
| π3 | ETH3D | **0.022** | 0.998 | **0.032** | **0.649** | 0.523 | 0.877 | 0.123 | 11.5 | 7.2 |
| DVLT | ETH3D | 0.024 | 0.996 | 0.043 | 0.621 | **0.643** | **0.944** | **0.080** | **5.4** | **5.2** |
| ZipMap | ETH3D | 0.030 | 0.991 | 0.046 | 0.544 | 0.409 | 0.857 | 0.272 | 9.9 | 10.8 |
| LingBot-Map | ETH3D | 0.050 | 0.982 | 0.083 | 0.285 | 0.364 | 0.828 | 0.313 | 14.0 | 8.7 |
| π3 | 7-Scenes | 0.064 | 0.937 | 0.086 | 0.278 | 0.205 | 0.835 | 0.057 | 7.4 | 6.9 |
| DVLT | 7-Scenes | **0.062** | **0.939** | **0.082** | **0.283** | **0.211** | **0.842** | **0.053** | **3.5** | **4.2** |
| ZipMap | 7-Scenes | 0.066 | 0.934 | 0.086 | 0.240 | 0.175 | 0.818 | 0.067 | 8.6 | 10.3 |
| LingBot-Map | 7-Scenes | 0.069 | 0.938 | 0.089 | 0.199 | 0.144 | 0.805 | 0.072 | 9.5 | 7.3 |

Time and memory: one forward pass over the whole sequence after a warm-up, mean over sequences (ETH3D
sequences are longer). Largest scene (facade, 76 views): π3 39.4 s / 8.8 GB, DVLT 17.6 s / 10.6 GB,
ZipMap 22.0 s / 14.3 GB, LingBot-Map 43.6 s / 13.6 GB.

## Sanity check against the papers

DVLT paper (Table 2, own protocol): ETH3D AUC@3/@30 DVLT 66.0/95.4, π3 43.2/84.9; ours 64.3/94.4 and
52.3/87.7. 7-Scenes: DVLT 13.9/81.7, π3 11.3/81.3; ours 21.1/84.2 and 20.5/83.5 (we use every 40th frame,
so the baseline between views and the pair difficulty differ). Same ranking, similar magnitude.

## Reading

- On few, unordered-to-mildly-ordered views, global attention (π3) and the looped model (DVLT) lead; DVLT
  does it with 117M parameters in half the time of π3 and with the least memory on average (but not on the 76-view facade, where π3 needs less).
- ZipMap (linear-time TTT) is close behind on 7-Scenes but loses pose accuracy on ETH3D.
- LingBot-Map (streaming, cannot look ahead) is last everywhere, most clearly on ETH3D; a likely reason is that ETH3D image order
  is not a smooth video. Its strength is long sequences (E2/E4), not this setting.
- Runtime: ZipMap is already faster than π3 at 76 views (22 s vs 39 s on facade), the first sign of linear vs
  quadratic scaling; LingBot-Map is the slowest here (a per-frame streaming loop, built for long video at a
  steady frame rate, not for short batches). E2 measures the curves properly.
- Differences also reflect training data and budgets, not only architecture.

## Qualitative: courtyard point clouds

![ETH3D courtyard, four models](e1_courtyard.png)

`eval/render_views.py`: each model's world points Sim(3)-aligned to GT, the 70 % most confident pixels kept,
all rendered from the same virtual camera. ZipMap gives the most complete facade; DVLT has holes where its
confidence filter removes windows and part of the roof; π3 shows scattered dark and white dots; LingBot-Map
smears the roof and adds a ghost plane.
