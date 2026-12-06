# E3: DVLT loop count K

Run 2026-12-06 on Pelle, one Tesla T4 per K, jobs 8229216–8229223 (K = 2…16) and 8229251–8229253
(K = 20, 24, 32). Code: `predict.sbatch dvlt e3_k<K> --dvlt-steps K`, `evaluate.py`, `plot_results.py e3`.

![E3 loop count](e3_dvlt_k.png)

## Setup

- Same weights (`nvidia/dvlt`), same clips and metrics as E1 (11 ETH3D scenes, 18 7-Scenes sequences).
  Only the number of loop steps K changes, set at inference (`inference_steps` on `DVLTModel`; the released
  config uses the `linspace` schedule, which is the one that reads it).
- DVLT was trained with K drawn from 8–16 (grey band); the release defaults to K = 12, the paper uses 16.
  K = 12 reproduces E1 exactly (ETH3D AUC@3 0.643).
- All numbers: `metrics_by_k.csv` (mean over sequences per K and dataset).

## Results (ETH3D)

| K | AUC@3 ↑ | AUC@30 ↑ | Pts Inlier@3% ↑ | Depth AbsRel ↓ | ATE m ↓ | Time s | Peak GB |
|---|---|---|---|---|---|---|---|
| 2 | 0.001 | 0.088 | 0.001 | 0.112 | 2.37 | 2.2 | 5.2 |
| 4 | 0.044 | 0.537 | 0.098 | 0.065 | 0.98 | 2.8 | 5.2 |
| 8 | 0.444 | 0.898 | 0.525 | 0.031 | 0.134 | 4.2 | 5.2 |
| 12 | 0.643 | 0.944 | 0.621 | 0.024 | 0.080 | 5.5 | 5.2 |
| 16 | 0.673 | 0.953 | 0.619 | 0.024 | 0.062 | 7.1 | 5.2 |
| 20 | 0.674 | 0.953 | 0.606 | 0.024 | 0.065 | 8.6 | 5.0 |
| 24 | 0.645 | 0.946 | 0.589 | 0.023 | 0.078 | 9.4 | 5.0 |
| 32 | 0.579 | 0.936 | 0.522 | 0.027 | 0.079 | 12.9 | 5.0 |

## Reading

- **Depth is a dial at inference.** One set of weights gives a family of models: each extra loop step costs
  about 0.36 s per ETH3D sequence on a T4 (linear in K) and no extra memory (the block is weight-tied, and
  activations are not kept across steps at inference).
- **Too few steps break it.** Below the trained range accuracy collapses (K = 2: AUC@30 0.09, ATE 2.4 m;
  K = 4 is still far off). The model has not learned to produce a usable answer early.
- **Accuracy saturates inside the trained range.** On ETH3D, pose accuracy rises until K = 16–20 and point
  accuracy until K = 12–14. K = 12 (the release default) gives 95 % of the best AUC@3 for 78 % of the K = 16
  time. 7-Scenes (short, low-res, easier for pose) saturates earlier, around K = 8–10.
- **More steps beyond training hurt.** K = 24 and 32 are slower and worse (ETH3D AUC@3 0.645 and 0.579,
  inlier ratio 0.589 and 0.522). The loop is not a fixed-point iteration that keeps converging; it is
  trained for a range of K and degrades outside it on both sides.
