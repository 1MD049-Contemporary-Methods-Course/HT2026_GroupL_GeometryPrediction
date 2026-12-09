"""Shared paths, clip I/O and geometry helpers for Task 3.

Pure numpy (+ optional torch), so it imports in every model env (geo, dvlt, zipmap, lingbot).

A "clip" is one evaluation sequence (an ETH3D scene or a 7-Scenes test sequence) stored as one .npz in
data/clips/<dataset>/<seq>.npz with the exact inputs every model gets and the matching ground truth:
  names            (N,)        frame names
  c2w              (N,4,4)     GT camera-to-world (OpenCV axes; metres)
  img_<W>          (N,H,W,3)   uint8 RGB input for models of input width W (518 or 504)
  depth_<W>        (N,H,W)     float32 GT z-depth at the same pixels, 0 = invalid
  K_<W>            (N,3,3)     GT intrinsics at that resolution (pixel centres at integer coords)
"""

import json
import os

import numpy as np

ROOT = "/proj/uppmax2026-1-299/jimcai/task3"  # shared envs and model weights (read-only for other users)
# Where clips (data/clips) and run outputs go. Other project members set T3_WORK to a directory of their own,
# since ROOT is not writable for them; see docs/own_video_zh.md.
WORK = os.environ.get("T3_WORK", ROOT)
DATA = f"{WORK}/data"
CLIPS = f"{DATA}/clips"
INDEX = f"{CLIPS}/index.json"
WIDTHS = (518, 504)  # 518: pi3, zipmap, lingbot (patch 14, VGGT family); 504: dvlt
HEIGHT = {"eth3d": 336, "7scenes": 378}  # multiples of 14; 504x336 = 3:2, 504x378 = 4:3
MODEL_WIDTH = {"pi3": 518, "zipmap": 518, "lingbot": 518, "dvlt": 504, "vggt": 518}


def load_index(datasets=None):
    with open(INDEX) as f:
        clips = json.load(f)
    if datasets:
        clips = [c for c in clips if c["dataset"] in datasets]
    return clips


def clip_path(dataset, seq):
    return f"{CLIPS}/{dataset}/{seq.replace('/', '__')}.npz"


def scale_K(K, src_wh, dst_wh):
    """Scale intrinsics from a src image size to a dst size (pixel centres at integer coordinates)."""
    sx, sy = dst_wh[0] / src_wh[0], dst_wh[1] / src_wh[1]
    K = np.array(K, dtype=np.float64).copy()
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K


def to_4x4(T):
    T = np.asarray(T, dtype=np.float64)
    if T.shape[-2:] == (4, 4):
        return T
    out = np.zeros(T.shape[:-2] + (4, 4))
    out[..., :3, :4] = T
    out[..., 3, 3] = 1.0
    return out


def unproject(depth, K, c2w):
    """depth (N,H,W), K (N,3,3), c2w (N,4,4) -> world points (N,H,W,3)."""
    N, H, W = depth.shape
    ys, xs = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    pix = np.stack([xs, ys, np.ones_like(xs)], -1).reshape(-1, 3).astype(np.float64)  # (HW,3)
    out = np.empty((N, H, W, 3), dtype=np.float32)
    for i in range(N):
        rays = pix @ np.linalg.inv(K[i]).T  # z = 1
        cam = rays * depth[i].reshape(-1, 1)
        out[i] = (cam @ c2w[i][:3, :3].T + c2w[i][:3, 3]).reshape(H, W, 3)
    return out


def umeyama(src, dst, with_scale=True):
    """Sim(3) (s, R, t) minimising ||s R src + t - dst||^2. src, dst: (M,3)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / xs.var(0).sum() if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t
