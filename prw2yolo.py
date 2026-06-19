"""
prw_to_yolo.py
==============
Convert PRW (Person Re-identification in the Wild) dataset to YOLO format
for training a person detector.

PRW structure:
    prw/
        frames/              *.jpg   (all scene images)
        annotations/         *.jpg.mat  (one per image, key='box_new')
        frame_train.mat      img_index_train  (5704 stems)
        frame_test.mat       img_index_test   (6112 stems)

Annotation format (box_new): each row = [person_id, x1, y1, w, h]
    - Pixel coordinates, top-left origin
    - person_id = -2 → unlabeled person (still a valid person for detection)

Output YOLO structure:
    yolo_prw/
        images/
            train/  *.jpg
            val/    *.jpg
        labels/
            train/  *.txt   (class cx cy w h — normalised)
            val/    *.txt
        data.yaml

Only the TRAINING split (frame_train.mat) is used, split into train/val.
The test split (frame_test.mat) is held out for evaluation.

Usage:
    python3 prw_to_yolo.py \\
        --prw_root  prw \\
        --output    yolo_prw \\
        [--val_frac 0.1] \\
        [--min_area 400] \\
        [--seed     42]
"""

import argparse
import os
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import scipy.io as sio
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_frame_list(mat_path):
    """
    Load image stem list from frame_train.mat or frame_test.mat.
    Returns list of str stems (no extension), e.g. ['c1s1_000151', ...]
    """
    mat  = sio.loadmat(str(mat_path))
    key  = [k for k in mat.keys() if not k.startswith("__")][0]
    arr  = mat[key]           # shape (N, 1), dtype object
    stems = []
    for i in range(arr.shape[0]):
        val = arr[i, 0]
        if hasattr(val, "item"):
            val = val.item()
        stems.append(str(val).strip())
    return stems


def load_boxes(ann_path):
    """
    Load bounding boxes from a per-image .mat annotation file.
    Returns numpy array shape (N, 5): [person_id, x1, y1, w, h]
    Returns empty array if file missing or empty.
    """
    if not ann_path.exists():
        return np.zeros((0, 5), dtype=np.float32)
    mat = sio.loadmat(str(ann_path))
    if "box_new" not in mat:
        return np.zeros((0, 5), dtype=np.float32)
    boxes = mat["box_new"].astype(np.float32)
    if boxes.ndim == 1:
        boxes = boxes.reshape(1, -1)
    return boxes  # [pid, x1, y1, w, h]


def xyxy_to_yolo(x1, y1, w, h, img_w, img_h):
    """
    Convert [x1, y1, w, h] (pixel, top-left) to YOLO [cx, cy, w, h] (normalised).
    Clips to [0, 1].
    """
    cx = (x1 + w / 2.0) / img_w
    cy = (y1 + h / 2.0) / img_h
    nw = w / img_w
    nh = h / img_h
    # Clip to valid range
    cx = float(np.clip(cx, 0.0, 1.0))
    cy = float(np.clip(cy, 0.0, 1.0))
    nw = float(np.clip(nw, 0.0, 1.0))
    nh = float(np.clip(nh, 0.0, 1.0))
    return cx, cy, nw, nh


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(args):
    prw_root   = Path(args.prw_root)
    out_root   = Path(args.output)
    frames_dir = prw_root / "frames"
    ann_dir    = prw_root / "annotations"

    # ── Validate inputs ───────────────────────────────────────────────────────
    for p in [prw_root, frames_dir, ann_dir]:
        if not p.exists():
            raise FileNotFoundError(f"Not found: {p}")

    # ── Load training stems ───────────────────────────────────────────────────
    train_stems = load_frame_list(prw_root / "frame_train.mat")
    test_stems  = load_frame_list(prw_root / "frame_test.mat")
    print(f"[PRW] Train images (frame_train.mat): {len(train_stems)}")
    print(f"[PRW] Test  images (frame_test.mat):  {len(test_stems)}  (held out, not processed)")

    # ── Train / val split ─────────────────────────────────────────────────────
    rng = random.Random(args.seed)
    shuffled = list(train_stems)
    rng.shuffle(shuffled)
    n_val   = max(1, int(len(shuffled) * args.val_frac))
    val_set = set(shuffled[:n_val])

    splits = {
        "train": [s for s in train_stems if s not in val_set],
        "val":   [s for s in train_stems if s in val_set],
    }
    print(f"[Split] train={len(splits['train'])}  val={len(splits['val'])}")

    # ── Create output directories ─────────────────────────────────────────────
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    # ── Process each split ────────────────────────────────────────────────────
    stats = {
        "total_imgs": 0,
        "imgs_with_boxes": 0,
        "imgs_no_ann": 0,
        "imgs_no_boxes": 0,
        "total_boxes": 0,
        "discarded_area": 0,
        "discarded_oob": 0,
    }

    for split, stems in splits.items():
        img_out_dir = out_root / "images" / split
        lbl_out_dir = out_root / "labels" / split

        print(f"\n[{split.upper()}] Processing {len(stems)} images …")
        for stem in tqdm(stems, unit="img"):
            stats["total_imgs"] += 1

            src_img = frames_dir / (stem + ".jpg")
            if not src_img.exists():
                continue

            # ── Read image dimensions ─────────────────────────────────────
            img = cv2.imread(str(src_img))
            if img is None:
                continue
            img_h, img_w = img.shape[:2]

            # ── Load annotation boxes ─────────────────────────────────────
            ann_path = ann_dir / (stem + ".jpg.mat")
            boxes    = load_boxes(ann_path)   # shape (N, 5)

            if not ann_path.exists():
                stats["imgs_no_ann"] += 1

            # ── Convert boxes to YOLO format ──────────────────────────────
            yolo_lines = []
            for row in boxes:
                _pid, x1, y1, w, h = row

                # Clip box to image bounds
                x1 = max(0.0, x1)
                y1 = max(0.0, y1)
                w  = min(w, img_w - x1)
                h  = min(h, img_h - y1)

                # Filter out-of-bound / degenerate boxes
                if w <= 0 or h <= 0:
                    stats["discarded_oob"] += 1
                    continue

                # Filter tiny boxes by pixel area
                if w * h < args.min_area:
                    stats["discarded_area"] += 1
                    continue

                cx, cy, nw, nh = xyxy_to_yolo(x1, y1, w, h, img_w, img_h)
                if nw <= 0 or nh <= 0:
                    stats["discarded_oob"] += 1
                    continue

                yolo_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                stats["total_boxes"] += 1

            # ── Write label file (even if empty — YOLO needs it) ──────────
            lbl_path = lbl_out_dir / (stem + ".txt")
            with open(lbl_path, "w") as f:
                f.write("\n".join(yolo_lines))

            # ── Copy / symlink image ──────────────────────────────────────
            dst_img = img_out_dir / (stem + ".jpg")
            if not dst_img.exists():
                shutil.copy2(str(src_img), str(dst_img))

            if yolo_lines:
                stats["imgs_with_boxes"] += 1
            else:
                stats["imgs_no_boxes"] += 1

    # ── Write data.yaml ───────────────────────────────────────────────────────
    data_yaml = out_root / "data.yaml"
    yaml_content = (
        f"path: {out_root.resolve()}\n"
        f"train: images/train\n"
        f"val:   images/val\n"
        f"\n"
        f"nc: 1\n"
        f"names: ['person']\n"
    )
    with open(data_yaml, "w") as f:
        f.write(yaml_content)

    # ── Print summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"  Total images processed  : {stats['total_imgs']}")
    print(f"  Images with boxes       : {stats['imgs_with_boxes']}")
    print(f"  Images with no ann file : {stats['imgs_no_ann']}")
    print(f"  Images with no valid box: {stats['imgs_no_boxes']}")
    print(f"  Total YOLO boxes written: {stats['total_boxes']}")
    print(f"  Discarded — tiny area   : {stats['discarded_area']}")
    print(f"  Discarded — out-of-bound: {stats['discarded_oob']}")
    print(f"  data.yaml               : {data_yaml.resolve()}")
    print(f"  Output root             : {out_root.resolve()}")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Convert PRW dataset to YOLO person-detection format."
    )
    p.add_argument("--prw_root", default="prw",
        help="Root directory of the PRW dataset (default: prw).")
    p.add_argument("--output", default="yolo_prw",
        help="Output directory for the YOLO dataset (default: yolo_prw).")
    p.add_argument("--val_frac", type=float, default=0.1,
        help="Fraction of training images to use for validation (default: 0.1).")
    p.add_argument("--min_area", type=float, default=400.0,
        help="Minimum pixel area for a box to be kept (default: 400 = 20×20).")
    p.add_argument("--seed", type=int, default=42,
        help="Random seed for reproducible train/val split (default: 42).")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)
