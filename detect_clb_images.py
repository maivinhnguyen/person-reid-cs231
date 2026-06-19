"""
detect_clb_images.py
====================
Run YOLO detection on all images in the **pstr_dataset_only_clb** dataset
across the train / val / test splits, producing one JSON file per split.

Output directory structure (inside --output_dir):
    detections_train.json
    detections_val.json
    detections_test.json

Each JSON has the format:
  {
    "<image_stem>": [
        {"xyxy": [x1, y1, x2, y2], "conf": 0.87},
        ...
    ],
    ...
  }

Usage (from DoAnCV/ dir):
    python3 detect_clb_images.py \\
        --dataset_root  pstr_dataset_only_clb \\
        --yolo          <path/to/best.pt> \\
        --output_dir    pstr_dataset_only_clb/detections \\
        --splits        train val test \\
        --conf          0.3 \\
        --imgsz         640 \\
        --batch         16 \\
        --device        0
"""

import argparse
import json
import os
from pathlib import Path

from tqdm import tqdm
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# Per-split detection
# ---------------------------------------------------------------------------

def detect_split(model, split_dir: Path, out_path: Path, args):
    """
    Run detection on every .jpg in split_dir.
    Resumes from an existing out_path JSON if present.
    """
    # ── Resume support ──────────────────────────────────────────────────────
    detections = {}
    if out_path.exists():
        with open(out_path) as f:
            detections = json.load(f)
        print(f"  [resume] Loaded {len(detections)} already-processed images "
              f"from {out_path.name}")

    # ── Collect images to process ───────────────────────────────────────────
    all_imgs = sorted(split_dir.glob("*.jpg"))
    todo     = [p for p in all_imgs if p.stem not in detections]

    print(f"  Total images   : {len(all_imgs)}")
    print(f"  Already done   : {len(detections)}")
    print(f"  Remaining      : {len(todo)}")

    if not todo:
        print("  Nothing to do — all images already processed.")
        return detections

    # ── Batch detection ─────────────────────────────────────────────────────
    save_every = 500
    batch_size = args.batch

    pbar = tqdm(total=len(todo), unit="img", desc=f"  Detecting [{split_dir.name}]")

    for start in range(0, len(todo), batch_size):
        batch_paths = todo[start : start + batch_size]
        batch_strs  = [str(p) for p in batch_paths]

        results = model(
            batch_strs,
            conf    = args.conf,
            imgsz   = args.imgsz,
            device  = args.device,
            verbose = False,
        )

        for img_path, result in zip(batch_paths, results):
            boxes = []
            if result.boxes is not None:
                for box in result.boxes:
                    if int(box.cls.item()) == 0:   # person class only
                        xyxy = [round(v, 1) for v in box.xyxy[0].tolist()]
                        conf = round(float(box.conf.item()), 4)
                        boxes.append({"xyxy": xyxy, "conf": conf})
            # Always store an entry (even empty list) so the stem is marked done
            detections[img_path.stem] = boxes

        pbar.update(len(batch_paths))

        # Periodic checkpoint
        processed_so_far = start + len(batch_paths)
        if processed_so_far % save_every < batch_size:
            with open(out_path, "w") as f:
                json.dump(detections, f)
            pbar.set_postfix({"saved": len(detections), "ckpt": "✓"})

    pbar.close()

    # ── Final save ───────────────────────────────────────────────────────────
    with open(out_path, "w") as f:
        json.dump(detections, f)

    n_with_det = sum(1 for v in detections.values() if v)
    print(f"  ✅ Done — images with detections: {n_with_det} / {len(all_imgs)}")
    print(f"     Saved → {out_path.resolve()}")

    return detections


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(args):
    dataset_root = Path(args.dataset_root)
    out_dir      = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load YOLO model once ─────────────────────────────────────────────────
    print(f"[YOLO] Loading weights: {args.yolo}")
    model = YOLO(args.yolo)

    splits = args.splits  # e.g. ["train", "val", "test"]

    summary = {}
    for split in splits:
        split_dir = dataset_root / "images" / split
        if not split_dir.exists():
            print(f"\n⚠️  Split directory not found, skipping: {split_dir}")
            continue

        out_path = out_dir / f"detections_{split}.json"
        print(f"\n{'='*60}")
        print(f"[{split.upper()}]  {split_dir}")
        print(f"{'='*60}")

        dets = detect_split(model, split_dir, out_path, args)
        summary[split] = {
            "total":   len(dets),
            "with_det": sum(1 for v in dets.values() if v),
            "output":  str(out_path.resolve()),
        }

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for split, info in summary.items():
        print(f"  [{split:5s}]  total={info['total']:5d}  "
              f"with_det={info['with_det']:5d}  → {info['output']}")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="YOLO detection on pstr_dataset_only_clb (train/val/test)."
    )
    p.add_argument("--dataset_root",
        default="pstr_dataset_only_clb",
        help="Root directory of the dataset "
             "(expects images/{train,val,test}/ subdirs).")
    p.add_argument("--yolo",
        required=True,
        help="Path to YOLO weights (.pt).")
    p.add_argument("--output_dir",
        default="pstr_dataset_only_clb/detections",
        help="Directory to write detections_train/val/test.json into.")
    p.add_argument("--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Which splits to process (default: train val test).")
    p.add_argument("--conf",   type=float, default=0.3,
        help="YOLO confidence threshold (default: 0.3).")
    p.add_argument("--imgsz",  type=int,   default=640,
        help="YOLO inference image size (default: 640).")
    p.add_argument("--batch",  type=int,   default=16,
        help="Images per YOLO batch (default: 16, lower if OOM).")
    p.add_argument("--device", default="0",
        help="CUDA device index, e.g. '0' or 'cpu'.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)
