"""
detect_train_images.py
======================
Run YOLO detection on CUHK-SYSU **training** images only
(i.e. all images NOT in pool.mat, the test gallery).

Output: detections_train.json  (same format as detections.json)
  {
    "<image_stem>": [
        {"xyxy": [x1,y1,x2,y2], "conf": 0.87},
        ...
    ],
    ...
  }

Usage (inside container, from DoAnCV/ dir):
    python3 detect_train_images.py \\
        --pool        cuhk_sysu/annotation/pool.mat \\
        --images      cuhk_sysu/Image/SSM \\
        --yolo        pipeline-baseline-bad/yolo_detect/runs/detect/yolo11m_cuhk_sysu/weights/best.pt \\
        --output      detections_train.json \\
        --conf        0.3 \\
        --imgsz       640 \\
        --batch       16 \\
        --device      0
"""

import argparse
import json
import os
from pathlib import Path

import scipy.io as sio
from tqdm import tqdm
from ultralytics import YOLO


def load_pool_names(pool_mat_path):
    mat  = sio.loadmat(str(pool_mat_path))
    pool = mat["pool"]
    names = set()
    for i in range(pool.shape[0]):
        name = str(pool[i, 0].item())          # e.g. "s15535.jpg"
        names.add(name)                         # keep with .jpg
        names.add(name.replace(".jpg", ""))     # and without
    return names


def run(args):
    out_path = Path(args.output)
    img_dir  = Path(args.images)

    # ── Load existing progress if resuming ───────────────────────────────────
    detections = {}
    if out_path.exists():
        with open(out_path) as f:
            detections = json.load(f)
        print(f"[resume] Loaded {len(detections)} already-processed images from {out_path}")

    # ── Identify train images (non-pool) ─────────────────────────────────────
    pool_names = load_pool_names(args.pool)
    all_images = sorted(img_dir.glob("*.jpg"))
    train_imgs = [p for p in all_images if p.name not in pool_names]

    # Filter out already processed
    todo = [p for p in train_imgs if p.stem not in detections]

    print(f"Pool (test) images    : {len(pool_names)//2}")   # set has both formats
    print(f"Total CUHK images     : {len(all_images)}")
    print(f"Train images          : {len(train_imgs)}")
    print(f"Already processed     : {len(detections)}")
    print(f"Remaining             : {len(todo)}")
    print()

    if not todo:
        print("Nothing to do — all train images already processed.")
        return

    # ── Load YOLO ─────────────────────────────────────────────────────────────
    model = YOLO(args.yolo)

    # ── Run detection in batches ──────────────────────────────────────────────
    save_every = 500           # checkpoint to disk every N images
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
                    if int(box.cls.item()) == 0:   # person class only
                        xyxy = [round(v, 1) for v in box.xyxy[0].tolist()]
                        conf = round(float(box.conf.item()), 4)
                        boxes.append({"xyxy": xyxy, "conf": conf})
            if boxes:
                detections[img_path.stem] = boxes

        pbar.update(len(batch_paths))

        # Periodic checkpoint save
        processed_so_far = start + len(batch_paths)
        if processed_so_far % save_every < batch_size:
            with open(out_path, "w") as f:
                json.dump(detections, f)
            pbar.set_postfix({"saved": len(detections), "checkpoint": "✓"})

    pbar.close()

    # ── Final save ────────────────────────────────────────────────────────────
    with open(out_path, "w") as f:
        json.dump(detections, f)

    print(f"\n✅  Done.")
    print(f"   Train images scanned  : {len(train_imgs)}")
    print(f"   Images with detections: {len(detections)}")
    print(f"   Images with no person : {len(train_imgs) - len(detections)}")
    print(f"   Output                : {out_path.resolve()}")


def parse_args():
    p = argparse.ArgumentParser(
        description="YOLO detection on CUHK-SYSU train images (non-pool)."
    )
    p.add_argument("--pool",
        default="cuhk_sysu/annotation/pool.mat",
        help="Path to pool.mat (defines test/gallery images to exclude).")
    p.add_argument("--images",
        default="cuhk_sysu/Image/SSM",
        help="Directory containing all CUHK-SYSU images.")
    p.add_argument("--yolo",
        default="pipeline-baseline-bad/yolo_detect/runs/detect/yolo11m_cuhk_sysu/weights/best.pt",
        help="YOLO weights (.pt).")
    p.add_argument("--output",
        default="detections_train.json",
        help="Output JSON file.")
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
