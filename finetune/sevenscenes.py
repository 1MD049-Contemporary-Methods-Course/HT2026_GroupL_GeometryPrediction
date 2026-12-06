"""7-Scenes training data for ZipMap's trainer (modelled on its ScanNet dataset class).

Used from ZipMap/training (cwd), with this folder on PYTHONPATH, as `_target_: sevenscenes.SevenScenesDataset`.
Reads the raw 7-Scenes layout: <scene>/seq-XX/frame-NNNNNN.{color.png,depth.png,pose.txt}; the split files
<scene>/TrainSplit.txt / TestSplit.txt list "sequenceN". Poses are camera-to-world; depth is uint16 mm with
65535 (and 0) as invalid; intrinsics are the dataset's nominal 525/525/320/240 (same as our evaluation).
Only the train split is meant for training; the test split is what E1 evaluates on.
"""

import glob
import logging
import os
import os.path as osp
import random
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from data.base_dataset import BaseDataset
from data.dataset_util import closed_form_inverse_se3, imread_cv2, threshold_depth_map

SCENES = ["chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs"]
K_7SCENES = np.array([[525.0, 0, 320.0], [0, 525.0, 240.0], [0, 0, 1]], np.float32)


def split_sequences(root, split):
    out = []
    for sc in SCENES:
        with open(osp.join(root, sc, "TrainSplit.txt" if split == "train" else "TestSplit.txt")) as f:
            for line in f:
                line = line.strip().lower()
                if line.startswith("sequence"):
                    out.append(f"{sc}/seq-{int(line[len('sequence'):]):02d}")
    return out


def load_meta(root, split):
    """Frame names and c2w poses per sequence, cached in <root>/meta_<split>.npz (reading ~26k pose files is slow)."""
    cache = osp.join(root, f"meta_{split}.npz")
    if osp.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return list(d["seqs"]), list(d["frames"]), list(d["poses"])
    seqs, frames, poses = [], [], []
    for s in split_sequences(root, split):
        names = sorted(osp.basename(p)[: -len(".color.png")] for p in glob.glob(osp.join(root, s, "*.color.png")))
        with ThreadPoolExecutor(32) as ex:  # many small files on Lustre: latency-bound, so read in parallel
            P = np.stack(list(ex.map(lambda n: np.loadtxt(osp.join(root, s, n + ".pose.txt")), names)))
        P = P.astype(np.float32)
        seqs.append(s)
        frames.append(np.array(names))
        poses.append(P)
    tmp = cache + f".tmp{os.getpid()}"
    np.savez(tmp, seqs=np.array(seqs), frames=np.array(frames, dtype=object), poses=np.array(poses, dtype=object))
    os.replace(tmp + ".npz", cache)
    return seqs, frames, poses


class SevenScenesDataset(BaseDataset):
    def __init__(self, common_conf, split="train", SEVENSCENES_DIR="", min_num_images=24, len_train=20000,
                 len_test=200, max_interval=40, video_prob=1.0):
        super().__init__(common_conf=common_conf)
        self.debug = common_conf.debug
        self.training = common_conf.training
        self.inside_random = common_conf.inside_random
        self.root = SEVENSCENES_DIR
        self.max_interval = max_interval
        self.video_prob = video_prob
        self.min_num_images = min_num_images
        self.is_metric = True
        self.len_train = len_train if split == "train" else len_test

        seqs, frames, poses = load_meta(self.root, split)
        # finite, rigid poses only (7-Scenes has a few frames with NaN/inf poses)
        self.seqs, self.frames, self.poses, self.seq_ids, self.start = [], [], [], [], []
        for s, f, P in zip(seqs, frames, poses):
            ok = np.all(np.isfinite(P.reshape(len(P), -1)), 1)
            f, P = f[ok], P[ok]
            if len(f) < min_num_images:
                continue
            j = len(self.seqs)
            self.seqs.append(s)
            self.frames.append(f)
            self.poses.append(P)
            self.start.extend((j, i) for i in range(len(f) - min_num_images + 1))
        self.sequence_list_len = len(self.start)
        logging.info(f"7-Scenes {split}: {len(self.seqs)} sequences, {sum(len(f) for f in self.frames)} frames, "
                     f"{self.sequence_list_len} start frames")

    def get_data(self, seq_index=None, img_per_seq=None, seq_name=None, ids=None, aspect_ratio=1.0):
        if self.inside_random and self.training:
            seq_index = random.randint(0, self.sequence_list_len - 1)
        j, i0 = self.start[seq_index % self.sequence_list_len]
        all_ids = list(range(len(self.frames[j])))
        pos, _ = self.get_seq_from_start_id(img_per_seq, i0, all_ids, max_interval=self.max_interval,
                                            video_prob=self.video_prob, fix_interval_prob=0.6, block_shuffle=24)
        ids = np.array(all_ids)[pos]
        target_image_shape = self.get_target_shape(aspect_ratio)
        out = {k: [] for k in ["images", "depths", "extrinsics", "intrinsics", "cam_points", "world_points",
                               "point_masks", "original_sizes"]}
        for i in ids:
            base = osp.join(self.root, self.seqs[j], self.frames[j][i])
            image = imread_cv2(base + ".color.png")
            depth = imread_cv2(base + ".depth.png", cv2.IMREAD_UNCHANGED).astype(np.float32)
            depth[depth >= 65535] = 0
            depth /= 1000.0
            depth[(depth > 10) | ~np.isfinite(depth)] = 0  # same 10 m cut as the evaluation
            depth = threshold_depth_map(depth, min_percentile=-1, max_percentile=98)
            extri = closed_form_inverse_se3(self.poses[j][i][None])[0][:3]  # w2c, OpenCV
            original_size = np.array(image.shape[:2])
            image, depth, extri, intri, wpts, cpts, mask, _ = self.process_one_image(
                image, depth, extri, K_7SCENES.copy(), original_size, target_image_shape, filepath=base)
            if not np.array_equal(image.shape[:2], target_image_shape):
                logging.error(f"Wrong shape for {base}: {image.shape[:2]} vs {target_image_shape}")
                continue
            for k, v in zip(out, [image, depth, extri, intri, cpts, wpts, mask, original_size]):
                out[k].append(v)
        name = self.seqs[j].replace("/", "_")
        return {"seq_name": "7scenes_" + name, "dataset_name": "7scenes", "ids": ids,
                "frame_num": len(out["extrinsics"]), **out}
