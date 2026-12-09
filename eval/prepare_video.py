"""Turn an own phone video into model input clips (no ground truth).

Run in the geo env (login node is fine, CPU only):
  python prepare_video.py --video <file.mp4> --name <scene> [--fps 5] [--max-frames 512] [--subset 64]
                          [--start 1.0] [--end 1.0]
Writes, under $T3_WORK/data/clips/own/ (format in t3common.py, input keys only):
  <name>__full.npz    evenly spaced frames over the whole video (at --fps, capped at --max-frames)
  <name>__n064.npz    --subset frames picked evenly from the full clip (first and last frame kept)
and registers both in $T3_WORK/data/clips/index.json as dataset "own", seq "<name>/full" and "<name>/n064",
so predict.py runs on them with `--datasets own`.

Clip keys: names (N,) frame labels, frame_idx (N,) index in the video, time_s (N,), fps (scalar),
img_518 (N,H518,518,3), img_504 (N,H504,504,3) uint8 RGB. Heights keep the video aspect ratio, rounded to a
multiple of 14 (16:9 video: 518x294 and 504x280). There is no depth, K or c2w: evaluate.py and render_views.py
need GT and do not apply; use eval_video.py.

The first and the last frame of the trimmed video are always in both clips: eval_video.py uses them for the
loop-closure check (the video should end where it started).
"""

import argparse
import json
import os

import cv2
import numpy as np

from t3common import CLIPS, INDEX, WIDTHS, clip_path

WORK_SIDE = 1280  # frames are downscaled to this long side while reading; model inputs are 518 / 504 wide


def target_height(w_in, h_in, W, patch=14):
    return max(patch, int(round(W * h_in / w_in / patch)) * patch)


def read_frames(path, idx):
    """Read the frames with the given (sorted) indices by decoding the video sequentially."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path} (try converting it: ffmpeg -i in.mov -c:v libx264 out.mp4)")
    want, out, i = set(idx.tolist()), {}, 0
    last = int(idx.max())
    while i <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if i in want:
            h, w = frame.shape[:2]
            if max(h, w) > WORK_SIDE:  # keep memory small for 4K video (512 4K frames would be ~12 GB)
                s = WORK_SIDE / max(h, w)
                frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            out[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    missing = sorted(want - set(out))
    if missing:
        raise SystemExit(f"could only decode {i} frames; missing {len(missing)} requested frames "
                         f"(first {missing[:5]}). Lower --end or re-encode the video.")
    return [out[j] for j in idx]


def sharpness(img):
    g = cv2.cvtColor(cv2.resize(img, (640, 360)), cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def build(frames, idx, fps):
    h_in, w_in = frames[0].shape[:2]
    clip = {"names": np.array([f"frame-{j:06d}" for j in idx]), "frame_idx": np.asarray(idx),
            "time_s": np.asarray(idx) / fps, "fps": np.float64(fps)}
    for W in WIDTHS:
        H = target_height(w_in, h_in, W)
        clip[f"img_{W}"] = np.stack([cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) for f in frames])
    return clip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--name", required=True, help="short scene name, letters/digits/underscore, e.g. atrium")
    ap.add_argument("--fps", type=float, default=5.0, help="frames per second to take from the video")
    ap.add_argument("--max-frames", type=int, default=512, help="cap for the full clip (memory: see E2)")
    ap.add_argument("--subset", type=int, default=64, help="frames in the small clip")
    ap.add_argument("--start", type=float, default=0.0, help="seconds to drop at the start")
    ap.add_argument("--end", type=float, default=0.0, help="seconds to drop at the end")
    ap.add_argument("--allow-portrait", action="store_true")
    args = ap.parse_args()
    if not args.name.replace("_", "").isalnum():
        raise SystemExit("--name: use letters, digits and underscores only")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w_in, h_in = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    print(f"{args.video}: {w_in}x{h_in}, {fps:.2f} fps, {n_total} frames ({n_total / fps:.1f} s)", flush=True)
    if n_total <= 0:
        raise SystemExit("frame count unknown; re-encode the video with ffmpeg first")

    first = int(round(args.start * fps))
    last = n_total - 1 - int(round(args.end * fps))
    if last - first < 2 * fps:
        raise SystemExit("less than 2 s left after --start/--end")
    n_full = min(args.max_frames, int((last - first) / fps * args.fps) + 1)
    idx = np.unique(np.round(np.linspace(first, last, n_full)).astype(int))
    frames = read_frames(args.video, idx)
    h, w = frames[0].shape[:2]  # decoded size (rotation metadata may already be applied)
    if h > w and not args.allow_portrait:
        raise SystemExit(f"decoded frames are portrait ({w}x{h}). Film in landscape, or pass --allow-portrait "
                         "(about 3x more tokens per frame, slower and more memory).")

    sharp = np.array([sharpness(f) for f in frames])
    blurry = sharp < 0.3 * np.median(sharp)
    print(f"taken {len(idx)} frames ({len(idx) / ((last - first) / fps):.2f} per s), "
          f"{blurry.sum()} look blurry (Laplacian var < 0.3 x median); kept anyway", flush=True)

    index = json.load(open(INDEX)) if os.path.exists(INDEX) else []
    index = [c for c in index if not (c["dataset"] == "own" and c["seq"].split("/")[0] == args.name)]
    sub = np.unique(np.round(np.linspace(0, len(idx) - 1, min(args.subset, len(idx)))).astype(int))
    for tag, sel in (("full", np.arange(len(idx))), (f"n{len(sub):03d}", sub)):
        seq = f"{args.name}/{tag}"
        clip = build([frames[i] for i in sel], idx[sel], fps)
        path = clip_path("own", seq)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, **clip)
        index.append({"dataset": "own", "seq": seq, "path": path, "n": int(len(sel)),
                      "video": os.path.abspath(args.video)})
        shapes = ", ".join(f"img_{W} {clip[f'img_{W}'].shape[2]}x{clip[f'img_{W}'].shape[1]}" for W in WIDTHS)
        print(f"own/{seq}: {len(sel)} frames, {shapes} -> {path}", flush=True)
    os.makedirs(CLIPS, exist_ok=True)
    with open(INDEX, "w") as f:
        json.dump(index, f, indent=1)

    # contact sheet of the small clip, to eyeball the frames before spending GPU time
    sheet_dir = f"{CLIPS}/own"
    small = [cv2.resize(frames[i], (256, int(256 * h / w))) for i in sub[:64]]
    cols = 8
    rows = [np.concatenate(small[r:r + cols] + [np.zeros_like(small[0])] * (cols - len(small[r:r + cols])), 1)
            for r in range(0, len(small), cols)]
    out = f"{sheet_dir}/{args.name}_contact.jpg"
    cv2.imwrite(out, cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
    print("contact sheet:", out, flush=True)


if __name__ == "__main__":
    main()
