# E4: long-sequence drift

## Part 1: LingBot-Map's KV cache settings (2026-12-06)

E2 showed LingBot-Map drifting in scale on the 1000-frame clip (every frame of 7-Scenes `office/seq-09`).
Here the same model and weights run on the E2 clips with N = 512 and 1000, changing only two inference
settings: the sliding-window length of the KV cache (default 64 frames) and the keyframe interval (default 1:
every frame enters the cache; with k, only every k-th frame does, so the window spans k× more time).
One H100 NVL per run, jobs 8229264–8229267; scored as E2 (`evaluate.py --pixel-stride 4`).
All numbers: `lingbot_cache_ablation.csv`.

| Window | Keyframe interval | N | AUC@30 ↑ | AUC@3 ↑ | Pts Inlier@3% ↑ | ATE m ↓ | Time s | Peak GB |
|---|---|---|---|---|---|---|---|---|
| 64 (default) | 1 | 512 | 0.695 | 0.053 | 0.143 | 0.105 | 52.8 | 17.6 |
| 64 (default) | 1 | 1000 | **0.360** | 0.027 | 0.005 | 0.418 | 109.4 | 20.5 |
| 128 | 1 | 1000 | 0.437 | 0.027 | 0.034 | 0.335 | 165.2 | 30.8 |
| 256 | 1 | 1000 | 0.518 | 0.032 | 0.053 | 0.210 | 283.6 | 51.5 |
| 64 | 2 | 1000 | 0.705 | 0.057 | 0.143 | 0.101 | 93.5 | 19.9 |
| 64 | 4 | 1000 | **0.720** | 0.068 | 0.139 | 0.096 | 85.7 | 19.6 |

(At N = 512 the variants give AUC@30 0.69–0.72; see the CSV.)

Reading:

- **Keyframes remove the drift; a longer window does not.** With every 2nd or 4th frame as a keyframe, the
  1000-frame result matches the 512-frame one (AUC@30 0.72 vs 0.70, ATE 0.10 m), and it is faster with the
  same memory. A 4× longer window (256) covers the same time span as keyframe interval 4 but only gets
  AUC@30 0.52, at 2.6× the time and 2.5× the memory.
- So the problem is not only how much time the cache covers: a cache full of near-duplicate neighbouring
  frames (30 fps, ~1.3 cm apart) gives the model a tiny baseline to anchor scale, and the error compounds.
  Keeping fewer, more distinct frames is what helps.
- For the story: the streaming paradigm buys bounded memory, and the cost is that what it remembers has to
  be chosen. A good choice (keyframes) makes it robust at 1000 frames for 20 GB, where π3 needs 51 GB and
  ZipMap runs out of memory.
