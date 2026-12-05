"""Smoke test: load each Task 3 model from the local HF cache and run it on a few frames.

Usage: python smoke_models.py --video <mp4> --out <dir> [--frames 8] [--models a,b,...]
Writes <out>/smoke_summary.json and prints one line per model.
"""

import argparse
import json
import os
import time
import traceback

import cv2
import torch

from mapanything.models import MapAnything, init_model_from_config
from mapanything.utils.image import load_images

# name -> (config name or None for MapAnything native, resolution, norm type)
MODELS = {
    "mapanything": (None, 518, "dinov2"),
    "vggt": ("vggt", 518, "identity"),
    "pi3": ("pi3", 518, "identity"),
    "pi3x": ("pi3x", 518, "identity"),
    "da3_nested": ("da3_nested", 504, "dinov2"),
}


def extract_frames(video, out_dir, n):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    paths = []
    for i, idx in enumerate(torch.linspace(0, total - 1, n).long().tolist()):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        p = os.path.join(out_dir, f"frame_{i:03d}.png")
        cv2.imwrite(p, frame)
        paths.append(p)
    cap.release()
    return paths


def describe(preds):
    p0 = preds[0]
    info = {k: list(v.shape) for k, v in p0.items() if torch.is_tensor(v)}
    depth = None
    for key in ("depth_z", "depth_along_ray"):
        if key in p0:
            d = torch.stack([p[key].float() for p in preds])
            depth = {"key": key, "min": d.min().item(), "median": d.median().item(), "max": d.max().item()}
            break
    return info, depth


def run_native_mapanything(paths, device):
    model = MapAnything.from_pretrained("facebook/map-anything").to(device).eval()
    views = load_images(paths)
    torch.cuda.synchronize()
    t0 = time.time()
    preds = model.infer(views, memory_efficient_inference=True, use_amp=True, amp_dtype="bf16")
    torch.cuda.synchronize()
    return preds, time.time() - t0


def run_wrapper(cfg, paths, res, norm, device):
    model = init_model_from_config(cfg, device=device).eval()
    views = load_images(paths, resolution_set=res, norm_type=norm, patch_size=14)
    for v in views:
        for k, val in v.items():
            if torch.is_tensor(val):
                v[k] = val.to(device)
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda"):
        preds = model(views)
    torch.cuda.synchronize()
    return preds, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--models", default=",".join(MODELS))
    args = ap.parse_args()

    device = "cuda"
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, flush=True)
    paths = extract_frames(args.video, os.path.join(args.out, "frames"), args.frames)
    print(f"{len(paths)} frames extracted", flush=True)

    summary = {"gpu": torch.cuda.get_device_name(0), "frames": len(paths), "models": {}}
    for name in args.models.split(","):
        cfg, res, norm = MODELS[name]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        entry = {}
        try:
            t_load = time.time()
            if cfg is None:
                preds, t_inf = run_native_mapanything(paths, device)
            else:
                preds, t_inf = run_wrapper(cfg, paths, res, norm, device)
            entry["status"] = "ok"
            entry["load_plus_infer_s"] = round(time.time() - t_load, 1)
            entry["infer_s"] = round(t_inf, 2)
            entry["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            entry["outputs"], entry["depth"] = describe(preds)
        except Exception as e:  # keep going so one broken model does not hide the others
            entry["status"] = "error"
            entry["error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        summary["models"][name] = entry
        print(name, json.dumps({k: v for k, v in entry.items() if k != "outputs"}), flush=True)
        # free outputs before loading the next model (the model itself is freed when its function returns)
        preds = None
        torch.cuda.empty_cache()

    with open(os.path.join(args.out, "smoke_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
