"""Run one model on evaluation clips and save its predictions.

Each model has its own venv, so run once per model:
  python predict.py --model pi3|dvlt|zipmap|lingbot --out <dir> [--datasets eth3d,7scenes] [--only seq,...]
Writes <out>/<dataset>/<seq>.npz with
  depth (N,H,W) float32, world (N,H,W,3) float16, c2w (N,4,4), K (N,3,3) (NaN if the model has none),
  conf (N,H,W) float16, infer_s, peak_mem_gb
and <out>/timing.json. All models get the same frames (from the clip), resized to their input width.

World points: pi3 from its global point head (as in the DVLT paper's baseline protocol); the others by
unprojecting predicted depth with predicted cameras.
"""

import argparse
import json
import os
import time

import numpy as np
import torch

from t3common import MODEL_WIDTH, load_index, to_4x4, unproject


def amp_dtype():
    return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16


def hf_snapshot(repo):
    import glob
    from t3common import ROOT
    hits = glob.glob(f"{ROOT}/hf_cache/hub/models--{repo.replace('/', '--')}/snapshots/*")
    if not hits:
        raise FileNotFoundError(repo)
    return hits[0]


# Each loader returns run(imgs) where imgs is a float tensor (N,3,H,W) in [0,1] on the GPU and run returns
# dict(depth (N,H,W), c2w (N,4,4) or (N,3,4), K (N,3,3) or None, world (N,H,W,3) or None, conf (N,H,W) or None).

def load_pi3():
    from pi3.models.pi3 import Pi3
    model = Pi3.from_pretrained("yyfz233/Pi3").cuda().eval()

    def run(imgs):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype()):
            r = model(imgs[None])
        return {"depth": r["local_points"][0, ..., 2], "c2w": r["camera_poses"][0], "K": None,
                "world": r["points"][0], "conf": torch.sigmoid(r["conf"][0, ..., 0])}
    return run


def load_dvlt(steps=None):
    from accelerate import Accelerator
    from PIL import Image
    from dvlt.common.rays import rays_to_pose
    from dvlt.model.dvlt.model import DVLT
    from dvlt.util.preprocess import preprocess_images

    acc = Accelerator(mixed_precision="bf16" if amp_dtype() == torch.bfloat16 else "fp16")
    model = DVLT(img_size=504)
    model.load_pretrained(hf_snapshot("nvidia/dvlt"), strict=True)
    model.setup_test(acc)
    core = model.model  # the DVLT wrapper is not an nn.Module; DVLTModel is
    # The ray/depth heads are per-frame; decoding in slices of 64 frames gives the same output and keeps
    # the head's conv input under torch's 32-bit index limit (256 frames fails without it).
    core.decode_chunk_size = 64
    print(f"dvlt: k_sampling={core.k_sampling} default inference_steps={core.inference_steps}", flush=True)
    if steps:
        # inference_steps is only read by the linspace solver; other modes run every block's full range
        assert core.k_sampling == "linspace", f"K cannot be set at inference with k_sampling={core.k_sampling}"
        model.inference_steps = steps
        n = 0
        for m in core.modules():
            if hasattr(m, "inference_steps"):
                m.inference_steps = steps
                n += 1
        print(f"dvlt: inference_steps={steps} set on {n} modules", flush=True)

    def run(imgs):
        pil = [Image.fromarray((x.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)) for x in imgs]
        batch = preprocess_images(pil, img_size=504, patch_size=14, device=acc.device)
        assert batch["images"].shape[-2:] == imgs.shape[-2:], (batch["images"].shape, imgs.shape)
        with torch.no_grad(), acc.autocast():
            raw = model.model(batch)
        H, W = imgs.shape[-2:]
        with torch.no_grad():
            conf = raw["depth_conf"].float()
            pose_conf = conf if model.use_depth_conf_for_pose else torch.ones_like(conf)
            c2w, K = rays_to_pose(raw["rays"].float(), pose_conf, H, W, model.patch_size)
        return {"depth": raw["depth"].float().squeeze(-1)[0], "c2w": c2w[0], "K": K[0], "world": None,
                "conf": conf[0]}
    return run


ZIPMAP_CFG = {
    "img_size": 518, "patch_size": 14, "embed_dim": 1024,
    "enable_camera": True, "enable_local_point": True, "enable_depth": True,
    "ttt_config": {"ttt_mode": True, "params": {"bias": True, "head_dim": 1024, "inter_multi": 2,
                                                  "base_lr": 0.01, "muon_update_steps": 5, "use_gate_fn": True}},
    "other_config": {"use_gradient_checkpointing_local_point": False,
                     "use_gradient_checkpointing_depth": False, "affine_invariant": True},
}


def load_zipmap(ckpt=None, use_ema=True):
    from zipmap.models.ZipMap import ZipMap
    from zipmap.utils.pose_enc import pose_encoding_to_extri_intri

    model = ZipMap(**ZIPMAP_CFG)
    path = ckpt or f"{hf_snapshot('coast01/ZipMap')}/checkpoint_aff_inv.pt"
    sd = torch.load(path, map_location="cpu", weights_only=True)
    # our fine-tuned checkpoints (ZipMap trainer) hold "model" and, once EMA has started, "ema"
    key = "ema" if use_ema and "ema" in sd else "model"
    sd = sd.get(key, sd)
    sd = {k.removeprefix("module."): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"zipmap: {path} [{key}] missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    model = model.cuda().eval()

    def run(imgs):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype()):
            p = model(imgs)
        w2c, K = pose_encoding_to_extri_intri(p["pose_enc"].float(), imgs.shape[-2:])  # w2c (B,S,3,4)
        c2w = torch.linalg.inv(torch.from_numpy(to_4x4(w2c[0].cpu().numpy())))
        return {"depth": p["depth"][0, ..., 0], "c2w": c2w, "K": K[0], "world": None,
                "conf": p["depth_conf"][0]}
    return run


def load_lingbot(window=64, kf=1):
    from lingbot_map.models.gct_stream import GCTStream
    from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri

    use_sdpa = os.environ.get("LINGBOT_FLASHINFER", "0") != "1"
    model = GCTStream(img_size=518, patch_size=14, enable_3d_rope=True, max_frame_num=1024,
                      kv_cache_sliding_window=window, kv_cache_scale_frames=8,
                      kv_cache_cross_frame_special=True, kv_cache_include_scale_frames=True,
                      use_sdpa=use_sdpa, camera_num_iterations=4)
    ckpt = torch.load(f"{hf_snapshot('robbyant/lingbot-map')}/lingbot-map.pt", map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt.get("model", ckpt), strict=False)
    print(f"lingbot: window={window} keyframe_interval={kf} sdpa={use_sdpa} missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    model = model.cuda().eval()
    if getattr(model, "aggregator", None) is not None:
        model.aggregator = model.aggregator.to(dtype=amp_dtype())

    def run(imgs):
        n = imgs.shape[0]
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype()):
            p = model.inference_streaming(imgs, num_scale_frames=min(8, n - 1), keyframe_interval=kf)
        c2w, K = pose_encoding_to_extri_intri(p["pose_enc"].float(), imgs.shape[-2:])  # camera-to-world (demo.py)
        d = p["depth"][0]
        return {"depth": d[..., 0] if d.ndim == 4 else d, "c2w": c2w[0], "K": K[0], "world": None,
                "conf": p["depth_conf"][0] if "depth_conf" in p else None}
    return run


LOADERS = {"pi3": load_pi3, "dvlt": load_dvlt, "zipmap": load_zipmap, "lingbot": load_lingbot}


def np32(x):
    return None if x is None else (x.float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(LOADERS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", default="eth3d,7scenes")
    ap.add_argument("--only", default="")
    ap.add_argument("--dvlt-steps", type=int, default=None)
    ap.add_argument("--lingbot-window", type=int, default=64, help="KV-cache sliding window (frames)")
    ap.add_argument("--lingbot-kf", type=int, default=1, help="keyframe interval")
    ap.add_argument("--zipmap-ckpt", default=None, help="fine-tuned checkpoint (default: released weights)")
    ap.add_argument("--zipmap-no-ema", action="store_true", help="use raw instead of EMA weights")
    args = ap.parse_args()

    clips = load_index(args.datasets.split(","))
    only = set(filter(None, args.only.split(",")))
    if only:
        clips = [c for c in clips if c["seq"] in only]
    W = MODEL_WIDTH[args.model]
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| clips", len(clips), flush=True)
    t0 = time.time()
    if args.model == "dvlt":
        run = load_dvlt(args.dvlt_steps)
    elif args.model == "zipmap":
        run = load_zipmap(args.zipmap_ckpt, not args.zipmap_no_ema)
    elif args.model == "lingbot":
        run = load_lingbot(args.lingbot_window, args.lingbot_kf)
    else:
        run = LOADERS[args.model]()
    print(f"loaded in {time.time() - t0:.1f}s", flush=True)

    timing = []
    warm = False
    for c in clips:
        clip = np.load(c["path"])
        imgs = torch.from_numpy(clip[f"img_{W}"]).permute(0, 3, 1, 2).float().div(255).cuda()
        if not warm:  # exclude one-off kernel setup from the timing
            run(imgs[:2])
            warm = True
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t = time.time()
        try:
            r = run(imgs)
            torch.cuda.synchronize()
        except Exception as e:  # OOM shows up as OutOfMemoryError or as a RuntimeError from a kernel
            if "out of memory" not in str(e).lower():
                raise
            print(f"{c['dataset']}/{c['seq']}: OOM ({len(imgs)} frames)", flush=True)
            timing.append({"dataset": c["dataset"], "seq": c["seq"], "n": len(imgs), "status": "oom",
                           "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
            del e
            torch.cuda.empty_cache()
            continue
        dt, mem = time.time() - t, torch.cuda.max_memory_allocated() / 1e9
        depth, c2w, K = np32(r["depth"]), to_4x4(np32(r["c2w"])), np32(r["K"])
        if K is None:
            K = np.full((len(depth), 3, 3), np.nan)
        world = np32(r["world"]) if r["world"] is not None else unproject(depth, K.astype(np.float64), c2w)
        conf = np32(r["conf"])
        out = f"{args.out}/{c['dataset']}/{c['seq'].replace('/', '__')}.npz"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, depth=depth, world=world.astype(np.float16), c2w=c2w, K=K,
                 conf=(conf if conf is not None else np.ones_like(depth)).astype(np.float16),
                 infer_s=dt, peak_mem_gb=mem)
        timing.append({"dataset": c["dataset"], "seq": c["seq"], "n": len(imgs), "status": "ok",
                       "infer_s": round(dt, 3), "peak_mem_gb": round(mem, 2)})
        print(f"{c['dataset']}/{c['seq']}: n={len(imgs)} {dt:.2f}s {mem:.1f}GB depth{depth.shape} "
              f"median {np.median(depth):.3f}", flush=True)
    meta = {"model": args.model, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
            "dvlt_steps": args.dvlt_steps, "lingbot_window": args.lingbot_window, "lingbot_kf": args.lingbot_kf, "zipmap_ckpt": args.zipmap_ckpt, "clips": timing}
    os.makedirs(args.out, exist_ok=True)
    with open(f"{args.out}/timing_{args.datasets.replace(',', '_')}.json", "w") as f:
        json.dump(meta, f, indent=1)


if __name__ == "__main__":
    main()
