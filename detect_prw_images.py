"""
detect_prw_images.py
====================
Run YOLO detection on PRW **training** frames
(those listed in frame_train.mat).

Output: detections_prw_train.json
  {
    "<frame_stem>": [
        {"xyxy": [x1, y1, x2, y2], "conf": 0.87},
        ...
    ],
    ...
  }

Usage (from DoAnCV/ dir):
    python3 detect_prw_images.py \\
        --prw_root   prw \\
        --yolo       <path/to/best.pt> \\
        --output     prw/detections_prw_train.json \\
        --conf       0.3 \\
        --imgsz      640 \\
        --batch      16 \\
        --device     0
"""

import argparse
import json
from pathlib import Path

import scipy.io as sio
from tqdm import tqdm
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# Load training frame list from frame_train.mat
# ---------------------------------------------------------------------------

def load_train_stems(prw_root: Path):
    mat  = sio.loadmat(str(prw_root / "frame_train.mat"))
    arr  = mat["img_index_train"]       # shape (N, 1)
    return [str(arr[i, 0][0]) for i in range(arr.shape[0])]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(args):
    prw_root  = Path(args.prw_root)
    img_dir   = prw_root / "frames"
    out_path  = Path(args.output)

    # ── Resume support ────────────────────────────────────────────────────────
    detections = {}
    if out_path.exists():
        with open(out_path) as f:
            detections = json.load(f)
        print(f"[resume] Loaded {len(detections)} already-processed frames "
              f"from {out_path.name}")

    # ── Collect training frames ───────────────────────────────────────────────
    train_stems = load_train_stems(prw_root)
    all_paths   = [img_dir / (s + ".jpg") for s in train_stems]
    all_paths   = [p for p in all_paths if p.exists()]
    todo        = [p for p in all_paths if p.stem not in detections]

    print(f"Training frames (from mat) : {len(train_stems)}")
    print(f"Images found on disk       : {len(all_paths)}")
    print(f"Already processed          : {len(detections)}")
    print(f"Remaining                  : {len(todo)}")

    if not todo:
        print("Nothing to do — all training frames already processed.")
        return

    # ── Load YOLO ─────────────────────────────────────────────────────────────
    model = YOLO(args.yolo)

    # ── Batch detection ───────────────────────────────────────────────────────
    save_every = 500
    batch_size = args.batch

    pbar = tqdm(total=len(todo), unit="img", desc="Detecting")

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
                    if int(box.cls.item()) == 0:   # person only
                        xyxy = [round(v, 1) for v in box.xyxy[0].tolist()]
                        conf = round(float(box.conf.item()), 4)
                        boxes.append({"xyxy": xyxy, "conf": conf})
            # Store even if empty so stem is marked done
            detections[img_path.stem] = boxes

        pbar.update(len(batch_paths))

        processed = start + len(batch_paths)
        if processed % save_every < batch_size:
            with open(out_path, "w") as f:
                json.dump(detections, f)
            pbar.set_postfix({"saved": len(detections), "ckpt": "✓"})

    pbar.close()

    # ── Final save ────────────────────────────────────────────────────────────
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(detections, f)

    n_with = sum(1 for v in detections.values() if v)
    print(f"\n✅  Done.")
    print(f"   Frames scanned          : {len(all_paths)}")
    print(f"   Frames with detections  : {n_with}")
    print(f"   Frames with no person   : {len(detections) - n_with}")
    print(f"   Output                  : {out_path.resolve()}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="YOLO detection on PRW training frames."
    )
    p.add_argument("--prw_root", default="prw",
        help="Root directory of the PRW dataset.")
    p.add_argument("--yolo", required=True,
        help="Path to YOLO weights (.pt).")
    p.add_argument("--output", default="prw/detections_prw_train.json",
        help="Output JSON file.")
    p.add_argument("--conf",   type=float, default=0.3,
        help="YOLO confidence threshold (default: 0.3).")
    p.add_argument("--imgsz",  type=int,   default=640,
        help="YOLO inference image size (default: 640).")
    p.add_argument("--batch",  type=int,   default=16,
        help="Images per batch (default: 16).")
    p.add_argument("--device", default="0",
        help="CUDA device, e.g. '0' or 'cpu'.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)
