"""Smoke test for the new paradigm models (DVLT, ZipMap, LingBot-Map).

Each model lives in its own venv, so run this once per model:
  python smoke_paradigms.py --model dvlt|zipmap|lingbot --video <mp4> --out <dir> [--frames 8,32]
Writes <out>/smoke_<model>.json.
"""

import argparse
import glob
import json
import os
import sys
import time

import cv2
import torch

T = "/proj/uppmax2026-1-299/jimcai/task3"


def hf_file(repo, name):
    """Path of a file in the local HF cache (weights are downloaded beforehand)."""
    hits = glob.glob(f"{T}/hf_cache/hub/models--{repo.replace('/', '--')}/snapshots/*/{name}")
    if not hits:
        raise FileNotFoundError(f"{name} of {repo} not in HF cache")
    return hits[0]


def extract_frames(video, out_dir, n):
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    paths = []
    for i, idx in enumerate(torch.linspace(0, total - 1, n).long().tolist()):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            p = os.path.join(out_dir, f"frame_{i:04d}.png")
            cv2.imwrite(p, frame)
            paths.append(p)
    cap.release()
    return paths


def amp_dtype():
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


# ---------------------------------------------------------------- DVLT
def load_dvlt():
    from accelerate import Accelerator
    from dvlt.model.dvlt.model import DVLT

    acc = Accelerator(mixed_precision="bf16" if amp_dtype() == torch.bfloat16 else "fp16")
    model = DVLT(img_size=504)
    model.load_pretrained(os.path.dirname(hf_file("nvidia/dvlt", "config.json")), strict=True)
    model.setup_test(acc)
    return (model, acc)


def run_dvlt(state, paths):
    from PIL import Image
    from dvlt.util.preprocess import preprocess_images

    model, acc = state
    frames = [Image.open(p).convert("RGB") for p in paths]
    batch = preprocess_images(frames, img_size=504, patch_size=14, device=acc.device)
    with torch.no_grad(), acc.autocast():
        preds = model.predict(batch, acc)
    return preds["depths"][0].float()


# ---------------------------------------------------------------- ZipMap
ZIPMAP_CFG = {
    "img_size": 518, "patch_size": 14, "embed_dim": 1024,
    "enable_camera": True, "enable_local_point": True, "enable_depth": True,
    "ttt_config": {"ttt_mode": True, "params": {"bias": True, "head_dim": 1024, "inter_multi": 2,
                                                  "base_lr": 0.01, "muon_update_steps": 5, "use_gate_fn": True}},
    "other_config": {"use_gradient_checkpointing_local_point": False,
                     "use_gradient_checkpointing_depth": False, "affine_invariant": True},
}


def load_zipmap():
    from zipmap.models.ZipMap import ZipMap

    model = ZipMap(**ZIPMAP_CFG)
    ckpt = torch.load(hf_file("coast01/ZipMap", "checkpoint_aff_inv.pt"), map_location="cpu", weights_only=True)
    sd = ckpt.get("model", ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"zipmap: missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    return model.to("cuda").eval()


def run_zipmap(model, paths):
    from zipmap.utils.load_fn import load_and_preprocess_images

    images = load_and_preprocess_images(paths).to("cuda")
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype()):
        preds = model(images)
    return preds["depth"].float()


# ---------------------------------------------------------------- LingBot-Map
def load_lingbot():
    from lingbot_map.models.gct_stream import GCTStream

    # FlashInfer JIT-compiles kernels on first use and hung on a T4; default to PyTorch SDPA.
    use_sdpa = os.environ.get("LINGBOT_FLASHINFER", "0") != "1"
    model = GCTStream(img_size=518, patch_size=14, enable_3d_rope=True, max_frame_num=1024,
                      kv_cache_sliding_window=64, kv_cache_scale_frames=8,
                      kv_cache_cross_frame_special=True, kv_cache_include_scale_frames=True,
                      use_sdpa=use_sdpa, camera_num_iterations=4)
    ckpt = torch.load(hf_file("robbyant/lingbot-map", "lingbot-map.pt"), map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt.get("model", ckpt), strict=False)
    print(f"lingbot: sdpa={use_sdpa} missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    model = model.to("cuda").eval()
    if getattr(model, "aggregator", None) is not None:
        model.aggregator = model.aggregator.to(dtype=amp_dtype())
    return model


def run_lingbot(model, paths):
    from lingbot_map.utils.load_fn import load_and_preprocess_images

    images = load_and_preprocess_images(paths, image_size=518, patch_size=14).to("cuda")
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype()):
        preds = model.inference_streaming(images, num_scale_frames=min(8, len(paths) - 1), keyframe_interval=1)
    return preds["depth"].float()


MODELS = {"dvlt": (load_dvlt, run_dvlt), "zipmap": (load_zipmap, run_zipmap), "lingbot": (load_lingbot, run_lingbot)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="8,32")
    args = ap.parse_args()

    load, run = MODELS[args.model]
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, flush=True)
    t0 = time.time()
    state = load()
    result = {"model": args.model, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "load_s": round(time.time() - t0, 1), "runs": {}}
    for n in [int(x) for x in args.frames.split(",")]:
        paths = extract_frames(args.video, os.path.join(args.out, f"frames_{n}"), n)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        entry = {}
        try:
            run(state, paths[:2])  # warm-up so the timing excludes kernel compilation
            torch.cuda.synchronize()
            t = time.time()
            depth = run(state, paths)
            torch.cuda.synchronize()
            entry = {"status": "ok", "infer_s": round(time.time() - t, 2),
                     "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                     "depth_shape": list(depth.shape),
                     "depth_median": round(depth.median().item(), 3)}
        except Exception as e:  # report and continue with the next frame count
            import traceback
            traceback.print_exc()
            entry = {"status": "error", "error": f"{type(e).__name__}: {str(e)[:300]}"}
        result["runs"][n] = entry
        print(args.model, n, json.dumps(entry), flush=True)
    with open(os.path.join(args.out, f"smoke_{args.model}.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    sys.exit(main())
