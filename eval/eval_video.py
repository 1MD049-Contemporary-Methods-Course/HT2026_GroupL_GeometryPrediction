"""Checks without ground truth for the own video (env geo, login node is fine).

  python eval_video.py --exp $T3_WORK/runs/<exp> --name <scene> --out <dir> [--ref pi3] [--ply]
Reads the predictions of predict.py (<exp>/<model>/own/<name>__<tag>.npz) for every clip of the scene
(full and the subset) and writes to <out>:
  metrics_video.csv     one row per (clip, model)
  trajectories.png      top-down camera paths of all models, aligned to the reference model, per clip
  clouds_<tag>.png      point clouds of all models from one virtual camera, aligned to the reference
  ply/*.ply             (with --ply) the same coloured clouds, for MeshLab / CloudCompare

Columns of metrics_video.csv (all scale-free, since the models predict geometry up to scale):
  loop_gap_rel      distance between the first and the last camera / length of the camera path.
                    The video starts and ends at the same spot, so 0 is perfect; this measures drift.
  loop_rot_deg      rotation between the first and the last camera (the video ends facing the start
                    direction, so ~0 is perfect).
  ate_vs_ref_rel    camera centres after Sim(3) alignment to the reference model, RMSE / reference path
                    length: how much the models agree on the trajectory (not accuracy: no GT).
  rot_vs_ref_deg    median angle between the model's and the reference's camera orientations after
                    the same alignment.
  depth_absrel_vs_ref  median over frames of the per-frame scale-aligned depth AbsRel against the reference.
  depth_d125_vs_ref    share of pixels with max(d/d_ref, d_ref/d) < 1.25 after the same alignment.
  infer_s, peak_mem_gb from predict.py.
"""

import argparse
import csv
import glob
import os

import matplotlib

matplotlib.use("Agg")
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from render_views import NAMES, look_at, render, write_ply  # noqa: E402
from t3common import MODEL_WIDTH, clip_path, load_index, umeyama  # noqa: E402

MODELS = ["pi3", "dvlt", "zipmap", "lingbot"]
COLORS = {"pi3": "#4269d0", "dvlt": "#efb118", "zipmap": "#ff725c", "lingbot": "#3ca951"}


def rot_angle(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def path_length(c):
    return float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())


def depth_agreement(d, d_ref, conf_ref):
    """Per frame: scale d to d_ref by the median ratio, then AbsRel and delta<1.25 on valid pixels."""
    if d.shape[1:] != d_ref.shape[1:]:  # DVLT runs at 504 wide, the others at 518
        d = np.stack([cv2.resize(x, d_ref.shape[1:][::-1], interpolation=cv2.INTER_LINEAR) for x in d])
    absrel, good, total = [], 0, 0
    for a, b, c in zip(d, d_ref, conf_ref):
        v = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0) & (c >= np.quantile(c, 0.3))
        if v.sum() < 100:
            continue
        a = a[v] * np.median(b[v] / a[v])
        absrel.append(np.median(np.abs(a - b[v]) / b[v]))
        r = np.maximum(a / b[v], b[v] / a)
        good += int((r < 1.25).sum())
        total += int(v.sum())
    return (float(np.median(absrel)) if absrel else np.nan), (good / total if total else np.nan)


def load_pred(exp, m, seq):
    p = f"{exp}/{m}/own/{seq.replace('/', '__')}.npz"
    return np.load(p) if os.path.exists(p) else None


def cloud(pred, clip, m, sim, rng, keep=0.7, max_pts=300_000):
    s, R, t = sim
    pw = pred["world"].astype(np.float32)
    conf = pred["conf"].astype(np.float32)
    rgb = clip[f"img_{MODEL_WIDTH[m]}"]
    ok = np.all(np.isfinite(pw), -1) & np.isfinite(conf)
    ok &= conf >= np.quantile(conf[ok], 1 - keep)
    pts, col = pw[ok].astype(np.float64), rgb[ok]
    if len(pts) > max_pts:
        i = rng.choice(len(pts), max_pts, replace=False)
        pts, col = pts[i], col[i]
    return pts @ (s * R).T + t, col


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default="pi3", help="model the others are aligned to")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--ply", action="store_true")
    ap.add_argument("--back", type=float, default=0.6)
    ap.add_argument("--lift", type=float, default=0.8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)
    clips = [c for c in load_index(["own"]) if c["seq"].split("/")[0] == args.name]
    if not clips:
        raise SystemExit(f"no own/{args.name}/* clips in the index; run prepare_video.py first")
    models = args.models.split(",")
    rows = []
    fig_t, axes_t = plt.subplots(1, len(clips), figsize=(5.2 * len(clips), 5), squeeze=False)
    for ci, c in enumerate(clips):
        seq, tag = c["seq"], c["seq"].split("/")[1]
        clip = np.load(clip_path("own", seq))
        preds = {m: load_pred(args.exp, m, seq) for m in models}
        missing = [m for m, p in preds.items() if p is None]
        preds = {m: p for m, p in preds.items() if p is not None}
        if missing:
            print(f"{seq}: no prediction for {', '.join(missing)} (OOM or not run)", flush=True)
        ref = args.ref if args.ref in preds else next(iter(preds), None)
        if ref is None:
            continue
        Tref = preds[ref]["c2w"].astype(np.float64)
        cref = Tref[:, :3, 3]
        len_ref = path_length(cref)
        sims = {}
        for m, p in preds.items():
            T = p["c2w"].astype(np.float64)
            cc = T[:, :3, 3]
            L = path_length(cc)
            s, R, t = umeyama(cc, cref) if m != ref else (1.0, np.eye(3), np.zeros(3))
            sims[m] = (s, R, t)
            aligned = cc @ (s * R).T + t
            rot = [rot_angle(R @ a[:3, :3], b[:3, :3]) for a, b in zip(T, Tref)]
            absrel, d125 = (np.nan, np.nan) if m == ref else depth_agreement(
                p["depth"].astype(np.float32), preds[ref]["depth"].astype(np.float32),
                preds[ref]["conf"].astype(np.float32))
            rows.append({
                "clip": seq, "model": m, "n": len(T), "ref": ref,
                "loop_gap_rel": round(float(np.linalg.norm(cc[-1] - cc[0]) / L), 4) if L > 0 else np.nan,
                "loop_rot_deg": round(rot_angle(T[0][:3, :3], T[-1][:3, :3]), 2),
                "ate_vs_ref_rel": round(float(np.sqrt(((aligned - cref) ** 2).sum(1).mean()) / len_ref), 4),
                "rot_vs_ref_deg": round(float(np.median(rot)), 2),
                "depth_absrel_vs_ref": round(absrel, 4), "depth_d125_vs_ref": round(d125, 4),
                "infer_s": round(float(p["infer_s"]), 2), "peak_mem_gb": round(float(p["peak_mem_gb"]), 1),
            })
            print(rows[-1], flush=True)

        # top-down trajectories: plane of the two main directions of the reference path
        mu = cref.mean(0)
        _, _, Vt = np.linalg.svd(cref - mu)
        ax = axes_t[0, ci]
        for m in preds:
            s, R, t = sims[m]
            xy = (preds[m]["c2w"][:, :3, 3].astype(np.float64) @ (s * R).T + t - mu) @ Vt[:2].T
            ax.plot(xy[:, 0], xy[:, 1], color=COLORS.get(m, "k"), lw=1.6, label=NAMES.get(m, m))
            ax.plot(*xy[0], "o", color=COLORS.get(m, "k"), ms=6)
            ax.plot(*xy[-1], "s", color=COLORS.get(m, "k"), ms=6, mfc="white")
        ax.set_aspect("equal")
        ax.set_title(f"own/{seq} ({len(Tref)} frames)", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        if ci == 0:
            ax.legend(fontsize=8, loc="best", frameon=False)

        # point clouds from one virtual camera placed behind and above the reference path
        clouds = {m: cloud(p, clip, m, sims[m], rng) for m, p in preds.items()}
        ref_pts = clouds[ref][0]
        center = np.median(ref_pts, 0)
        size = np.linalg.norm(np.percentile(ref_pts, 90, 0) - np.percentile(ref_pts, 10, 0))
        view = np.mean(Tref[:, :3, 2], 0)
        view /= np.linalg.norm(view)
        up = -np.mean(Tref[:, :3, 1], 0)
        up /= np.linalg.norm(up)
        eye = cref.mean(0) - view * args.back * size + up * args.lift * size
        Rv, tv = look_at(eye, center, up=-up)
        W, H = 900, 640
        fig, axes = plt.subplots(1, len(clouds), figsize=(4.2 * len(clouds), 3.4), squeeze=False)
        for ax, (m, (pts, col)) in zip(axes[0], clouds.items()):
            ax.imshow(render(pts, col, Rv, tv, f=0.9 * W, W=W, H=H))
            ax.set_title(NAMES.get(m, m), fontsize=10)
            ax.axis("off")
            if args.ply:
                os.makedirs(f"{args.out}/ply", exist_ok=True)
                write_ply(f"{args.out}/ply/{args.name}_{tag}_{m}.ply", pts, col)
        fig.suptitle(f"own/{seq}: same frames, same virtual camera, aligned to {ref} (no GT)",
                     x=0.01, ha="left", fontsize=11)
        fig.tight_layout()
        fig.savefig(f"{args.out}/clouds_{tag}.png", dpi=150)
        plt.close(fig)

    fig_t.suptitle("Camera paths, top view, aligned to the reference (circle = first frame, square = last)",
                   x=0.01, ha="left", fontsize=11)
    fig_t.tight_layout()
    fig_t.savefig(f"{args.out}/trajectories.png", dpi=150)
    with open(f"{args.out}/metrics_video.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", args.out, sorted(os.path.basename(p) for p in glob.glob(f"{args.out}/*")), flush=True)


if __name__ == "__main__":
    main()
