"""Side-by-side point-cloud renders of one sequence for all models (env geo).

  python render_views.py --exp <runs/e1> --dataset eth3d --seq courtyard --out <png> [--ply-dir <dir>]
Each model's world points are Sim(3)-aligned to the GT frame (same fit as evaluate.py), the most confident
70 % of pixels are kept, and all clouds are rendered from one virtual camera with a z-buffered point splat,
so differences in shape are directly comparable. Optionally writes coloured PLYs for an interactive viewer.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from t3common import MODEL_WIDTH, clip_path, umeyama, unproject  # noqa: E402

NAMES = {"pi3": "π3 · global attention", "dvlt": "DVLT · looped", "zipmap": "ZipMap · test-time training",
         "lingbot": "LingBot-Map · streaming"}


def aligned_cloud(exp, m, ds, seq, keep=0.7, rng=None):
    W = MODEL_WIDTH[m]
    gt = np.load(clip_path(ds, seq))
    pr = np.load(f"{exp}/{m}/{ds}/{seq.replace('/', '__')}.npz")
    gd, K, c2w = gt[f"depth_{W}"], gt[f"K_{W}"], gt["c2w"]
    pw = pr["world"].astype(np.float32)
    conf = pr["conf"].astype(np.float32)
    rgb = gt[f"img_{W}"]
    gw = unproject(gd, K, c2w)
    v = (gd > 0) & np.all(np.isfinite(pw), -1)
    idx = rng.choice(v.sum(), min(v.sum(), 200_000), replace=False)
    s, R, t = umeyama(pw[v][idx].astype(np.float64), gw[v][idx])
    ok = np.all(np.isfinite(pw), -1) & np.isfinite(conf)
    ok &= conf >= np.quantile(conf[ok], 1 - keep)
    pts = pw[ok].astype(np.float64) @ (s * R).T + t
    return pts, rgb[ok], gw[gd > 0], c2w


def look_at(eye, target, up=np.array([0, -1.0, 0])):
    """OpenCV camera (x right, y down, z forward) world-to-camera rotation and translation."""
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(-up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return R, -R @ eye


def render(pts, rgb, R, t, f, W, H, splat=1):
    cam = pts @ R.T + t
    z = cam[:, 2]
    m = z > 1e-3
    cam, z, rgb = cam[m], z[m], rgb[m]
    x = np.round(f * cam[:, 0] / z + W / 2).astype(int)
    y = np.round(f * cam[:, 1] / z + H / 2).astype(int)
    img = np.full((H, W, 3), 255, np.uint8)
    zbuf = np.full((H, W), np.inf)
    order = np.argsort(-z)  # far to near; nearer points overwrite
    for dx in range(-splat, splat + 1):
        for dy in range(-splat, splat + 1):
            xx, yy = x + dx, y + dy
            ok = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
            o = order[ok[order]]
            np.minimum.at(zbuf, (yy[o], xx[o]), z[o])
    for dx in range(-splat, splat + 1):
        for dy in range(-splat, splat + 1):
            xx, yy = x + dx, y + dy
            ok = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
            ok[ok] &= z[ok] <= zbuf[yy[ok], xx[ok]] + 1e-6
            img[yy[ok], xx[ok]] = rgb[ok]
    return img


def write_ply(path, pts, rgb):
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        rec = np.zeros(len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                        ("r", "u1"), ("g", "u1"), ("b", "u1")])
        rec["x"], rec["y"], rec["z"] = pts.T.astype(np.float32)
        rec["r"], rec["g"], rec["b"] = rgb.T
        f.write(rec.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--dataset", default="eth3d")
    ap.add_argument("--seq", default="courtyard")
    ap.add_argument("--models", default="pi3,dvlt,zipmap,lingbot")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ply-dir", default="")
    ap.add_argument("--back", type=float, default=0.6, help="pull the virtual camera back by this x scene size")
    ap.add_argument("--lift", type=float, default=0.35, help="raise it by this x scene size")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    models = args.models.split(",")
    clouds = {m: aligned_cloud(args.exp, m, args.dataset, args.seq, rng=rng) for m in models}
    _, _, gt_pts, c2w = clouds[models[0]]
    center = np.median(gt_pts, 0)
    size = np.linalg.norm(np.percentile(gt_pts, 90, 0) - np.percentile(gt_pts, 10, 0))
    cams = c2w[:, :3, 3]
    view = np.mean(c2w[:, :3, 2], 0)  # mean viewing direction
    view /= np.linalg.norm(view)
    up = -np.mean(c2w[:, :3, 1], 0)  # camera y points down
    up /= np.linalg.norm(up)
    eye = cams.mean(0) - view * args.back * size + up * args.lift * size
    R, t = look_at(eye, center, up=-up)
    W, H = 900, 640
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.4))
    for ax, m in zip(np.atleast_1d(axes), models):
        pts, rgb, _, _ = clouds[m]
        ax.imshow(render(pts, rgb, R, t, f=0.9 * W, W=W, H=H))
        ax.set_title(NAMES[m], fontsize=10, color="#1f1f1f")
        ax.axis("off")
        if args.ply_dir:
            os.makedirs(args.ply_dir, exist_ok=True)
            write_ply(f"{args.ply_dir}/{args.dataset}_{args.seq.replace('/', '_')}_{m}.ply", pts, rgb)
    fig.suptitle(f"{args.dataset} / {args.seq}: same views, same virtual camera, aligned to GT",
                 x=0.01, ha="left", fontsize=11, color="#1f1f1f")
    fig.tight_layout()
    fig.savefig(args.out, dpi=170)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
