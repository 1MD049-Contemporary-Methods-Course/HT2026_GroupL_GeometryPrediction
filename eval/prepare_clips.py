"""Build evaluation clips (inputs + ground truth) for ETH3D and 7-Scenes.

Run in the geo env:  python prepare_clips.py [--datasets eth3d,7scenes] [--check]
Writes data/clips/<dataset>/<seq>.npz (format in t3common.py) and data/clips/index.json.

ETH3D (high-res multi-view training split)
  - Inputs: the undistorted DSLR images (pinhole, COLMAP `dslr_calibration_undistorted`).
  - GT depth in `ground_truth_depth/dslr_images` belongs to the *distorted* 6048x4032 images
    (THIN_PRISM_FISHEYE, `dslr_calibration_jpg`). We map every pixel of the resized undistorted image
    through the distortion model and take the nearest distorted depth sample. Same camera centre and
    orientation, so z-depth carries over unchanged.
  - Scene and frame filter of the DA3 / LingBot-Map benchmark: drop meadow and terrace, and a few views
    with broken GT (DA3_FILTER_KEYS). All remaining frames, sorted by name.
7-Scenes
  - Official test sequences (TestSplit.txt), every 40th frame (25 frames; stairs 13), as in the
    "dense" protocol of CUT3R / pi3 / ZipMap. Kinect intrinsics fx = fy = 525, cx = 320, cy = 240 for
    the depth, used as is (depth is not registered to colour; common benchmark practice).
"""

import argparse
import glob
import json
import os

import cv2
import numpy as np

from t3common import CLIPS, DATA, HEIGHT, INDEX, WIDTHS, clip_path, scale_K, unproject

ETH3D_SCENES = ["courtyard", "delivery_area", "electro", "facade", "kicker", "meadow", "office", "pipes",
                "playground", "relief", "relief_2", "terrace", "terrains"]
ETH3D_DROP_SCENES = {"meadow", "terrace"}
ETH3D_DROP_KEYS = {  # suffix match on file name, from the LingBot-Map benchmark (aligned with DA3)
    "delivery_area": ["711.JPG", "712.JPG", "713.JPG", "714.JPG"],
    "electro": ["9289.JPG", "9290.JPG", "9291.JPG", "9292.JPG", "9293.JPG", "9298.JPG"],
    "playground": ["587.JPG", "588.JPG", "589.JPG", "590.JPG", "591.JPG", "592.JPG"],
    "relief": [f"{i}.JPG" for i in range(427, 439)],
    "relief_2": [f"{i}.JPG" for i in range(458, 469)],
}
SEVEN_SCENES = ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]
SEVEN_STRIDE = 40
SEVEN_K = np.array([[525.0, 0, 320.0], [0, 525.0, 240.0], [0, 0, 1]])


# ------------------------------------------------------------------ COLMAP text parsing
def read_cameras(path):
    cams = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        cams[int(p[0])] = {"model": p[1], "w": int(p[2]), "h": int(p[3]), "params": np.array(p[4:], float)}
    return cams


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_images(path):
    """name (basename) -> dict(id, cam, w2c 4x4)."""
    out, lines = {}, [l for l in open(path) if not l.startswith("#")]
    for i in range(0, len(lines), 2):
        p = lines[i].split()
        if len(p) < 10:
            continue
        w2c = np.eye(4)
        w2c[:3, :3] = qvec2rotmat(np.array(p[1:5], float))
        w2c[:3, 3] = np.array(p[5:8], float)
        out[os.path.basename(p[9])] = {"id": int(p[0]), "cam": int(p[8]), "w2c": w2c}
    return out


def pinhole_K(cam):
    fx, fy, cx, cy = cam["params"][:4]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])


def thin_prism_fisheye(u, v, params):
    """COLMAP THIN_PRISM_FISHEYE: normalised (u, v) -> pixel (x, y)."""
    fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1 = params
    r = np.sqrt(u * u + v * v)
    theta = np.arctan(r)
    f = np.where(r > 1e-8, theta / np.maximum(r, 1e-8), 1.0)
    uu, vv = u * f, v * f
    u2, uv, v2 = uu * uu, uu * vv, vv * vv
    r2 = u2 + v2
    radial = k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3 + k4 * r2 ** 4
    du = uu * radial + 2 * p1 * uv + p2 * (r2 + 2 * u2) + sx1 * r2
    dv = vv * radial + 2 * p2 * uv + p1 * (r2 + 2 * v2) + sy1 * r2
    return fx * (uu + du) + cx, fy * (vv + dv) + cy


# ------------------------------------------------------------------ ETH3D
def eth3d_clip(scene, check=False):
    root = f"{DATA}/eth3d/{scene}"
    ucams = read_cameras(f"{root}/dslr_calibration_undistorted/cameras.txt")
    uimgs = read_images(f"{root}/dslr_calibration_undistorted/images.txt")
    dcams = read_cameras(f"{root}/dslr_calibration_jpg/cameras.txt")
    dimgs = read_images(f"{root}/dslr_calibration_jpg/images.txt")
    drop = ETH3D_DROP_KEYS.get(scene, [])
    names = sorted(n for n in uimgs if not any(n.endswith(k) for k in drop))
    H = HEIGHT["eth3d"]
    clip = {"names": np.array(names), "c2w": np.stack([np.linalg.inv(uimgs[n]["w2c"]) for n in names])}
    for W in WIDTHS:
        clip[f"img_{W}"], clip[f"depth_{W}"], clip[f"K_{W}"] = [], [], []
    for n in names:
        uc, dc = ucams[uimgs[n]["cam"]], dcams[dimgs[n]["cam"]]
        assert dc["model"] == "THIN_PRISM_FISHEYE", dc["model"]
        img = cv2.cvtColor(cv2.imread(f"{root}/images/dslr_images_undistorted/{n}"), cv2.COLOR_BGR2RGB)
        assert img.shape[1] == uc["w"] and img.shape[0] == uc["h"], (n, img.shape, uc["w"], uc["h"])
        dfull = np.fromfile(f"{root}/ground_truth_depth/dslr_images/{n}", np.float32).reshape(dc["h"], dc["w"])
        Ku = pinhole_K(uc)
        for W in WIDTHS:
            K = scale_K(Ku, (uc["w"], uc["h"]), (W, H))
            ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
            u = (xs - K[0, 2]) / K[0, 0]
            v = (ys - K[1, 2]) / K[1, 1]
            xd, yd = thin_prism_fisheye(u, v, dc["params"])
            xi, yi = np.round(xd).astype(int), np.round(yd).astype(int)
            ok = (xi >= 0) & (xi < dc["w"]) & (yi >= 0) & (yi < dc["h"])
            d = np.zeros((H, W), np.float32)
            d[ok] = dfull[yi[ok], xi[ok]]
            d[~np.isfinite(d) | (d <= 0)] = 0
            clip[f"img_{W}"].append(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA))
            clip[f"depth_{W}"].append(d)
            clip[f"K_{W}"].append(K)
    clip = {k: np.stack(v) if isinstance(v, list) else v for k, v in clip.items()}
    if check:
        check_eth3d(root, scene, names, uimgs, clip)
    return clip


def check_eth3d(root, scene, names, uimgs, clip, W=518):
    """Project COLMAP sparse points seen in an image; compare their z with the GT depth we built."""
    pts = {}
    for line in open(f"{root}/dslr_calibration_undistorted/points3D.txt"):
        if line.startswith("#"):
            continue
        p = line.split()
        pts[int(p[0])] = (np.array(p[1:4], float), set(int(x) for x in p[8::2]))
    i = len(names) // 2
    n = names[i]
    w2c, img_id = uimgs[n]["w2c"], uimgs[n]["id"]
    X = np.array([x for x, ids in pts.values() if img_id in ids])
    cam = X @ w2c[:3, :3].T + w2c[:3, 3]
    K = clip[f"K_{W}"][i]
    px = cam @ K.T
    x, y = np.round(px[:, 0] / px[:, 2]).astype(int), np.round(px[:, 1] / px[:, 2]).astype(int)
    H = clip[f"depth_{W}"].shape[1]
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (cam[:, 2] > 0)
    d = clip[f"depth_{W}"][i][y[ok], x[ok]]
    z = cam[ok, 2]
    v = d > 0
    rel = np.abs(d[v] / z[v] - 1)
    print(f"[check eth3d/{scene}/{n}] {v.sum()} sparse pts with GT depth: median |d/z-1| = "
          f"{np.median(rel):.4f}, within 2%: {np.mean(rel < 0.02):.2%}", flush=True)


# ------------------------------------------------------------------ 7-Scenes
def seven_seqs():
    out = []
    for s in SEVEN_SCENES:
        for line in open(f"{DATA}/7scenes/{s}/TestSplit.txt"):
            if line.strip():
                out.append(f"{s}/seq-{int(line.strip().replace('sequence', '')):02d}")
    return out


def seven_clip(seq, check=False, stride=SEVEN_STRIDE):
    root = f"{DATA}/7scenes/{seq}"
    nframes = len(glob.glob(f"{root}/frame-*.color.png"))
    ids = list(range(0, nframes, stride))
    H = HEIGHT["7scenes"]
    clip = {"names": np.array([f"frame-{i:06d}" for i in ids]),
            "c2w": np.stack([np.loadtxt(f"{root}/frame-{i:06d}.pose.txt") for i in ids])}
    for W in WIDTHS:
        clip[f"img_{W}"], clip[f"depth_{W}"], clip[f"K_{W}"] = [], [], []
    for i in ids:
        img = cv2.cvtColor(cv2.imread(f"{root}/frame-{i:06d}.color.png"), cv2.COLOR_BGR2RGB)
        d = cv2.imread(f"{root}/frame-{i:06d}.depth.png", cv2.IMREAD_UNCHANGED).astype(np.float32)
        d[d >= 65535] = 0
        d /= 1000.0
        for W in WIDTHS:
            clip[f"img_{W}"].append(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA))
            clip[f"depth_{W}"].append(cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST))
            clip[f"K_{W}"].append(scale_K(SEVEN_K, (640, 480), (W, H)))
    clip = {k: np.stack(v) if isinstance(v, list) else v for k, v in clip.items()}
    if check:
        check_multiview(seq, clip)
    return clip


def check_multiview(seq, clip, W=518):
    """Unproject frame 0 with GT pose, project into frame 1, compare with frame 1 GT depth."""
    D, K, T = clip[f"depth_{W}"], clip[f"K_{W}"], clip["c2w"]
    P = unproject(D[:1], K[:1], T[:1])[0][D[0] > 0]
    cam = (P - T[1][:3, 3]) @ T[1][:3, :3]  # world -> cam1
    px = cam @ K[1].T
    x, y = np.round(px[:, 0] / px[:, 2]).astype(int), np.round(px[:, 1] / px[:, 2]).astype(int)
    H = D.shape[1]
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H) & (cam[:, 2] > 0)
    d1 = D[1][y[ok], x[ok]]
    v = d1 > 0
    rel = np.abs(d1[v] / cam[ok, 2][v] - 1)
    print(f"[check 7scenes/{seq}] frame0->frame1 reprojection: {v.sum()} px, median |d/z-1| = "
          f"{np.median(rel):.4f}, within 5%: {np.mean(rel < 0.05):.2%}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="eth3d,7scenes")
    ap.add_argument("--check", action="store_true", help="print GT consistency checks")
    ap.add_argument("--only", default="", help="comma list of sequences to (re)build, e.g. courtyard,chess/seq-03")
    ap.add_argument("--e2-seq", default="", help="E2: build view-count clips from this 7-Scenes sequence")
    ap.add_argument("--e2-n", default="8,16,32,64,128,256,512,1000")
    args = ap.parse_args()
    only = set(filter(None, args.only.split(",")))
    index = json.load(open(INDEX)) if os.path.exists(INDEX) else []
    if args.e2_seq:
        # E2 (scaling with views): N frames spread evenly over the whole trajectory, so the scene stays the same
        # and only the view density grows (the "view density" protocol of the ZipMap paper).
        full = seven_clip(args.e2_seq, stride=1)
        total = len(full["names"])
        index = [c for c in index if c["dataset"] != "e2"]
        for n in [min(int(x), total) for x in args.e2_n.split(",")]:
            idx = np.unique(np.round(np.linspace(0, total - 1, n)).astype(int))
            seq = f"{args.e2_seq}/n{len(idx):04d}"
            path = clip_path("e2", seq)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.savez(path, **{k: v[idx] for k, v in full.items()})
            index.append({"dataset": "e2", "seq": seq, "path": path, "n": int(len(idx))})
            print(f"e2/{seq}: {len(idx)} frames", flush=True)
        with open(INDEX, "w") as f:
            json.dump(index, f, indent=1)
        return
    for ds in args.datasets.split(","):
        seqs = [s for s in ETH3D_SCENES if s not in ETH3D_DROP_SCENES] if ds == "eth3d" else seven_seqs()
        if only:
            seqs = [s for s in seqs if s in only]
        index = [c for c in index if not (c["dataset"] == ds and c["seq"] in seqs)]
        for seq in seqs:
            clip = eth3d_clip(seq, args.check) if ds == "eth3d" else seven_clip(seq, args.check)
            path = clip_path(ds, seq)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.savez(path, **clip)
            n = len(clip["names"])
            cover = float((clip["depth_518"] > 0).mean())
            index.append({"dataset": ds, "seq": seq, "path": path, "n": n})
            print(f"{ds}/{seq}: {n} frames, GT depth coverage {cover:.1%}", flush=True)
    os.makedirs(CLIPS, exist_ok=True)
    with open(INDEX, "w") as f:
        json.dump(index, f, indent=1)


if __name__ == "__main__":
    main()
