"""Score saved predictions against the clip ground truth.

  python evaluate.py --exp <runs/exp dir> [--models pi3,dvlt,zipmap,lingbot]
Writes <exp>/metrics_per_seq.csv and <exp>/metrics_summary.csv (mean over sequences per model and dataset).

Every model is scored the same way; none of the predictions is metric-scale-trusted.
- Depth: one scale per sequence (median ratio over all valid pixels of all frames), then
  AbsRel = mean |s*d - d_gt| / d_gt and delta1 = share of pixels with max(s*d/d_gt, d_gt/(s*d)) < 1.25.
- Point map: Sim(3) (Umeyama) from predicted world points to GT world points (GT depth unprojected with
  GT cameras) over all valid pixels. Per-pixel relative error e = |p_aligned - p_gt| / d_gt (error as a
  fraction of that pixel's GT depth). RelErr = mean e, Inlier@3% = share with e < 0.03. No ICP.
- Pose: all frame pairs; relative rotation error and relative translation direction error (degrees);
  AUC@3 / AUC@30 of max(rot, trans) (VGGT / DVLT protocol). ATE: RMSE of camera centres after a
  Sim(3) fit, in metres (both datasets have metric GT).
"""

import argparse
import csv
import glob
import json
import os

import numpy as np

from t3common import MODEL_WIDTH, clip_path, umeyama, unproject


def depth_metrics(pd, gd, valid):
    p, g = pd[valid].astype(np.float64), gd[valid].astype(np.float64)
    s = np.median(g) / np.median(p)
    p = p * s
    ratio = np.maximum(p / g, g / p)
    return {"depth_absrel": float(np.mean(np.abs(p - g) / g)), "depth_delta1": float(np.mean(ratio < 1.25))}


def point_metrics(pw, gw, gd, valid, rng):
    P, G, D = pw[valid].astype(np.float64), gw[valid].astype(np.float64), gd[valid].astype(np.float64)
    idx = rng.choice(len(P), min(len(P), 200_000), replace=False)
    s, R, t = umeyama(P[idx], G[idx])
    e = np.linalg.norm(s * P @ R.T + t - G, axis=1) / D
    return {"pts_relerr": float(np.mean(e)), "pts_inlier3": float(np.mean(e < 0.03))}


def rot_angle(R):
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def pair_errors(c2w_p, c2w_g):
    n = len(c2w_p)
    i, j = np.triu_indices(n, 1)
    rel_p = np.linalg.inv(c2w_p[i]) @ c2w_p[j]
    rel_g = np.linalg.inv(c2w_g[i]) @ c2w_g[j]
    r_err = rot_angle(np.swapaxes(rel_p[:, :3, :3], 1, 2) @ rel_g[:, :3, :3])
    tp, tg = rel_p[:, :3, 3], rel_g[:, :3, 3]
    cos = np.sum(tp * tg, 1) / (np.linalg.norm(tp, axis=1) * np.linalg.norm(tg, axis=1) + 1e-12)
    t_err = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return r_err, t_err


def auc(err, max_th):
    bins = np.arange(max_th + 1)
    hist, _ = np.histogram(err, bins=bins)
    return float(np.mean(np.cumsum(hist) / len(err)))


def pose_metrics(c2w_p, c2w_g):
    r_err, t_err = pair_errors(c2w_p, c2w_g)
    e = np.maximum(r_err, t_err)
    cp, cg = c2w_p[:, :3, 3], c2w_g[:, :3, 3]
    s, R, t = umeyama(cp, cg)
    ate = float(np.sqrt(np.mean(np.sum((s * cp @ R.T + t - cg) ** 2, 1))))
    return {"auc3": auc(e, 3), "auc30": auc(e, 30), "rre_med": float(np.median(r_err)),
            "rte_med": float(np.median(t_err)), "ate": ate}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--models", default="pi3,dvlt,zipmap,lingbot")
    ap.add_argument("--pixel-stride", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    for m in args.models.split(","):
        W = MODEL_WIDTH[m]
        timing = {}
        for tf in glob.glob(f"{args.exp}/{m}/timing_*.json"):
            for c in json.load(open(tf))["clips"]:
                timing[(c["dataset"], c["seq"])] = c
        for pf in sorted(glob.glob(f"{args.exp}/{m}/*/*.npz")):
            ds = os.path.basename(os.path.dirname(pf))
            seq = os.path.basename(pf)[:-4].replace("__", "/")
            pr, gt = np.load(pf), np.load(clip_path(ds, seq))
            gd, K, c2w = gt[f"depth_{W}"], gt[f"K_{W}"], gt["c2w"]
            if ds in ("7scenes", "e2"):
                gd = np.where(gd < 10, gd, 0)
            pd, pw = pr["depth"], pr["world"]
            st = args.pixel_stride
            if st > 1:  # long sequences: score every st-th pixel in x and y to bound memory
                gd, pd, pw = gd[:, ::st, ::st], pd[:, ::st, ::st], pw[:, ::st, ::st]
                K = K.copy()
                K[:, :2, :] /= st  # pixel (x, y) of the strided grid is (st*x, st*y) of the full one
            gw = unproject(gd, K, c2w)
            pw = pw.astype(np.float32)
            valid = (gd > 0) & np.isfinite(pd) & (pd > 0) & np.all(np.isfinite(pw), -1)
            row = {"model": m, "dataset": ds, "seq": seq, "n": len(gd)}
            row.update(depth_metrics(pd, gd, valid))
            row.update(point_metrics(pw, gw, gd, valid, rng))
            row.update(pose_metrics(pr["c2w"], c2w))
            # convention guard: a model whose poses fit much better when inverted has a w2c/c2w mix-up
            inv = pose_metrics(np.linalg.inv(pr["c2w"]), c2w)
            if inv["auc30"] > row["auc30"] + 0.2:
                print(f"WARNING {m} {ds}/{seq}: inverted poses score better (AUC30 {inv['auc30']:.2f} vs "
                      f"{row['auc30']:.2f}); check the camera convention", flush=True)
            row["infer_s"] = float(pr["infer_s"])
            row["peak_mem_gb"] = float(pr["peak_mem_gb"])
            rows.append(row)
            print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
                  flush=True)
        for (ds, seq), c in timing.items():
            if c["status"] != "ok":
                rows.append({"model": m, "dataset": ds, "seq": seq, "n": c["n"], "status": c["status"]})
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{args.exp}/metrics_per_seq.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    metrics = [k for k in keys if k not in ("model", "dataset", "seq", "n", "status")]
    summary = []
    for m in args.models.split(","):
        for ds in sorted({r["dataset"] for r in rows}):
            rs = [r for r in rows if r["model"] == m and r["dataset"] == ds and "auc30" in r]
            if not rs:
                continue
            s = {"model": m, "dataset": ds, "seqs": len(rs),
                 "failed": sum(1 for r in rows if r["model"] == m and r["dataset"] == ds and "status" in r)}
            s.update({k: round(float(np.mean([r[k] for r in rs])), 4) for k in metrics})
            summary.append(s)
    with open(f"{args.exp}/metrics_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    print("\nSUMMARY")
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
