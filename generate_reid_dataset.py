"""
generate_reid_dataset.py
========================
Preprocessing pipeline to generate a Market1501-style ReID training dataset
from CUHK-SYSU ground-truth annotations (.mat) and YOLO detection results (.json).

Usage:
    python generate_reid_dataset.py \
        --cuhk_root   cuhk_sysu \
        --detections  pipeline-baseline-bad/output/detections.json \
        --images      cuhk_sysu/Image/SSM \
        --output      reid_dataset \
        [--conf_thr   0.5] \
        [--iou_thr    0.5] \
        [--min_area   400] \
        [--expand     1.15] \
        [--max_ratio  4.0] \
        [--blur_thr   50.0] \
        [--max_per_id 20]
"""

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import scipy.io as sio
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Geometry utilities
# ---------------------------------------------------------------------------

def compute_iou(boxA, boxB):
    """Compute IoU between two boxes in [x1, y1, x2, y2] format."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0.0, xB - xA)
    interH = max(0.0, yB - yA)
    inter  = interW * interH

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    union = areaA + areaB - inter

    return inter / union if union > 0 else 0.0


def center_distance(boxA, boxB):
    """Euclidean distance between box centres (xyxy format)."""
    cxA = (boxA[0] + boxA[2]) / 2
    cyA = (boxA[1] + boxA[3]) / 2
    cxB = (boxB[0] + boxB[2]) / 2
    cyB = (boxB[1] + boxB[3]) / 2
    return math.hypot(cxA - cxB, cyA - cyB)


def xywh_to_xyxy(box):
    """Convert [x, y, w, h] → [x1, y1, x2, y2]."""
    x, y, w, h = box
    return [float(x), float(y), float(x + w), float(y + h)]


def expand_box(box, scale=1.15, img_w=None, img_h=None):
    """
    Expand a bounding box [x1,y1,x2,y2] symmetrically by *scale* factor.
    Clips to image boundaries when img_w / img_h are provided.
    """
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w = (x2 - x1) * scale
    h = (y2 - y1) * scale
    nx1, ny1 = cx - w / 2, cy - h / 2
    nx2, ny2 = cx + w / 2, cy + h / 2
    if img_w is not None:
        nx1, nx2 = max(0.0, nx1), min(float(img_w), nx2)
    if img_h is not None:
        ny1, ny2 = max(0.0, ny1), min(float(img_h), ny2)
    return [nx1, ny1, nx2, ny2]


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def match_detections_to_gt(gt_boxes, det_boxes, iou_thr=0.5, img_w=None, img_h=None):
    """
    Greedy IoU-based matching of YOLO detections → GT boxes.

    Parameters
    ----------
    gt_boxes  : list of dict  {'box': [x1,y1,x2,y2], 'person_id': str, 'ishard': int}
    det_boxes : list of dict  {'box': [x1,y1,x2,y2], 'conf': float}
    iou_thr   : float         minimum IoU required for a match
    img_w, img_h : image dimensions for centre-distance normalisation

    Returns
    -------
    matches : list of (gt_idx, det_idx, iou)  — one match per GT (at most)
    """
    diag = math.hypot(img_w or 1, img_h or 1)

    n_gt  = len(gt_boxes)
    n_det = len(det_boxes)

    iou_matrix = np.zeros((n_gt, n_det), dtype=np.float32)
    dist_matrix = np.zeros((n_gt, n_det), dtype=np.float32)

    for i, gt in enumerate(gt_boxes):
        for j, det in enumerate(det_boxes):
            iou_matrix[i, j]  = compute_iou(gt['box'], det['box'])
            dist_matrix[i, j] = center_distance(gt['box'], det['box']) / diag

    # Max allowed centre distance = half the diagonal
    max_dist = 0.5

    matched_det = set()
    matches = []

    # Sort GT by best available IoU (descending) so high-confidence GTs are
    # matched first.
    if n_det == 0:
        return []
    gt_order = sorted(range(n_gt),
                      key=lambda i: float(iou_matrix[i].max()) if n_det > 0 else 0.0,
                      reverse=True)

    for i in gt_order:
        best_iou = -1.0
        best_j   = -1
        for j in range(n_det):
            if j in matched_det:
                continue
            iou = iou_matrix[i, j]
            if iou < iou_thr:
                continue
            if dist_matrix[i, j] > max_dist:
                continue
            if iou > best_iou:
                best_iou = iou
                best_j   = j

        if best_j >= 0:
            matched_det.add(best_j)
            matches.append((i, best_j, best_iou))

    return matches


# ---------------------------------------------------------------------------
# Crop utilities
# ---------------------------------------------------------------------------

def is_blurry(crop, threshold=50.0):
    """Return True if the Laplacian variance of the crop is below threshold."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold


def has_extreme_ratio(box, max_ratio=4.0):
    """Return True if w/h or h/w exceeds max_ratio."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return True
    ratio = max(w / h, h / w)
    return ratio > max_ratio


def crop_and_save(image, box, output_path, expand=1.15):
    """
    Expand box, crop from image, and save to output_path.
    Returns the crop (or None on failure).
    """
    h_img, w_img = image.shape[:2]
    ebox = expand_box(box, scale=expand, img_w=w_img, img_h=h_img)
    x1, y1, x2, y2 = [int(round(v)) for v in ebox]
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(w_img, x2); y2 = min(h_img, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = image[y1:y2, x1:x2]
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, crop)
    return crop


# ---------------------------------------------------------------------------
# CUHK-SYSU annotation loading
# ---------------------------------------------------------------------------

def load_cuhk_annotations(cuhk_root):
    """
    Parse Person.mat (preferred — has explicit person IDs) and pool.mat.

    Returns
    -------
    gt_by_image : dict  image_name (no ext) → list of
                  {'person_id': str, 'box': [x1,y1,x2,y2], 'ishard': int}
    pool_names  : set of image names (no ext) that belong to the gallery pool
    """
    ann_dir = Path(cuhk_root) / "annotation"

    # ---- pool ---------------------------------------------------------------
    pool_mat   = sio.loadmat(str(ann_dir / "pool.mat"))
    pool_arr   = pool_mat["pool"]
    pool_names = set()
    for i in range(pool_arr.shape[0]):
        name = str(pool_arr[i, 0].item())
        pool_names.add(os.path.splitext(name)[0])   # strip .jpg

    # ---- person → appearances -----------------------------------------------
    person_mat = sio.loadmat(str(ann_dir / "Person.mat"))
    Person     = person_mat["Person"]

    gt_by_image = {}          # image_stem → list[dict]
    n_persons   = Person.shape[1]

    for pi in range(n_persons):
        entry    = Person[0, pi]
        idname   = str(entry["idname"][0])           # e.g. 'p1'
        nAppear  = int(entry["nAppear"].item())
        scene    = entry["scene"][0]

        for si in range(nAppear):
            sc       = scene[si]
            img_name = str(sc[0].item())             # e.g. 's14.jpg'
            bbox_raw = sc[1].flatten().tolist()      # [x, y, w, h]
            ishard   = int(sc[2].item())

            img_stem = os.path.splitext(img_name)[0]
            box_xyxy = xywh_to_xyxy(bbox_raw)

            if img_stem not in gt_by_image:
                gt_by_image[img_stem] = []
            gt_by_image[img_stem].append({
                "person_id": idname,
                "box":       box_xyxy,
                "ishard":    ishard,
            })

    print(f"[CUHK] Loaded {n_persons} persons across {len(gt_by_image)} images.")
    print(f"[CUHK] Pool (gallery) images: {len(pool_names)}")
    return gt_by_image, pool_names


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(args):
    out_dir     = Path(args.output) / "bounding_box_train"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- load inputs --------------------------------------------------------
    print("[1/5] Loading CUHK-SYSU annotations …")
    gt_by_image, pool_names = load_cuhk_annotations(args.cuhk_root)

    print("[2/5] Loading YOLO detections …")
    with open(args.detections) as f:
        detections = json.load(f)                    # key: image stem (no ext)
    print(f"      {len(detections)} images with YOLO detections.")

    # ---- statistics counters ------------------------------------------------
    stats = {
        "total_gt":        0,
        "matched":         0,
        "unmatched":       0,
        "discard_blurry":  0,
        "discard_ratio":   0,
        "discard_area":    0,
        "discard_conf":    0,
        "saved":           0,
    }
    id_counts = {}          # person_id → sample count
    metadata  = []          # (relative_path, person_id)

    image_dir = Path(args.images)

    # ---- iterate over images that have both GT and detections ---------------
    common_images = sorted(set(gt_by_image.keys()) & set(detections.keys()))
    print(f"[3/5] Processing {len(common_images)} images with both GT and detections …")

    for img_stem in tqdm(common_images, unit="img"):
        img_path = image_dir / (img_stem + ".jpg")
        if not img_path.exists():
            continue

        image = cv2.imread(str(img_path))
        if image is None:
            continue
        h_img, w_img = image.shape[:2]

        # --- filter detections ---
        raw_dets = detections[img_stem]
        filtered_dets = []
        for d in raw_dets:
            if d["conf"] < args.conf_thr:
                stats["discard_conf"] += 1
                continue
            x1, y1, x2, y2 = d["xyxy"]
            area = (x2 - x1) * (y2 - y1)
            if area < args.min_area:
                stats["discard_area"] += 1
                continue
            filtered_dets.append({"box": d["xyxy"], "conf": d["conf"]})

        gt_entries = gt_by_image[img_stem]
        stats["total_gt"] += len(gt_entries)

        # --- match ---
        matches = match_detections_to_gt(
            gt_entries, filtered_dets,
            iou_thr=args.iou_thr,
            img_w=w_img, img_h=h_img,
        )
        matched_gt_indices = {m[0] for m in matches}

        # --- save matched-detection crops + GT crops -------------------------
        def save_crop(box, person_id, suffix, cam_id=1):
            """Helper: quality-filter and save one crop."""
            if has_extreme_ratio(box, args.max_ratio):
                stats["discard_ratio"] += 1
                return False

            # area check on the expanded box
            ebox = expand_box(box, args.expand, img_w=w_img, img_h=h_img)
            ex1, ey1, ex2, ey2 = [int(round(v)) for v in ebox]
            ex1 = max(0, ex1); ey1 = max(0, ey1)
            ex2 = min(w_img, ex2); ey2 = min(h_img, ey2)
            crop_area = (ex2 - ex1) * (ey2 - ey1)
            if crop_area < args.min_area:
                stats["discard_area"] += 1
                return False

            # derive a numeric ID for the filename
            pid_num = int(person_id.lstrip("p"))
            count   = id_counts.get(person_id, 0)
            fname   = f"{pid_num:05d}_c{cam_id:02d}_{img_stem}_{suffix}_{count:03d}.jpg"
            out_path = str(out_dir / fname)

            crop = crop_and_save(image, box, out_path, expand=args.expand)
            if crop is None:
                return False

            if is_blurry(crop, args.blur_thr):
                os.remove(out_path)
                stats["discard_blurry"] += 1
                return False

            id_counts[person_id] = count + 1
            metadata.append((os.path.join("bounding_box_train", fname), person_id))
            stats["saved"] += 1
            return True

        for gi, di, iou in matches:
            gt    = gt_entries[gi]
            det   = filtered_dets[di]
            pid   = gt["person_id"]

            # Save detection crop (primary training sample)
            save_crop(det["box"], pid, "det")
            # Save GT crop (anchor / stability sample)
            save_crop(gt["box"], pid, "gt")
            stats["matched"] += 1

        # unmatched GTs
        for gi, gt in enumerate(gt_entries):
            if gi not in matched_gt_indices:
                stats["unmatched"] += 1

    # ---- data-balancing check -----------------------------------------------
    print("[4/5] Data balancing …")
    if args.max_per_id > 0:
        # Remove excess samples per identity
        id_files = {}
        for rel_path, pid in metadata:
            id_files.setdefault(pid, []).append(rel_path)

        removed = 0
        for pid, paths in id_files.items():
            if len(paths) > args.max_per_id:
                # Keep max_per_id; remove the rest
                excess = paths[args.max_per_id:]
                for p in excess:
                    full = Path(args.output) / p
                    if full.exists():
                        full.unlink()
                    removed += 1
                id_files[pid] = paths[:args.max_per_id]
        print(f"      Removed {removed} excess samples (max_per_id={args.max_per_id}).")

        # Rebuild metadata after trimming
        metadata = [
            (p, pid)
            for pid, paths in id_files.items()
            for p in paths
        ]

    # ---- write metadata CSV -------------------------------------------------
    meta_path = Path(args.output) / "metadata.csv"
    with open(meta_path, "w") as f:
        f.write("image_path,person_id\n")
        for rel_path, pid in metadata:
            f.write(f"{rel_path},{pid}\n")
    print(f"      Metadata written to {meta_path}")

    # ---- print matching statistics ------------------------------------------
    print("\n[5/5] ── Matching Statistics ─────────────────────────────────")
    match_rate = (stats["matched"] / stats["total_gt"] * 100) if stats["total_gt"] else 0
    print(f"  Total GT boxes          : {stats['total_gt']}")
    print(f"  Matched (det ↔ GT)      : {stats['matched']}  ({match_rate:.1f}%)")
    print(f"  Unmatched GT boxes      : {stats['unmatched']}")
    print(f"  Discarded — low conf    : {stats['discard_conf']}")
    print(f"  Discarded — small area  : {stats['discard_area']}")
    print(f"  Discarded — bad ratio   : {stats['discard_ratio']}")
    print(f"  Discarded — blurry      : {stats['discard_blurry']}")
    print(f"  ─────────────────────────────────────────────────────────────")
    print(f"  Saved crops             : {stats['saved']}")
    unique_ids = len(id_counts)
    print(f"  Unique identities       : {unique_ids}")
    if unique_ids:
        counts = list(id_counts.values())
        print(f"  Samples/identity  min={min(counts)}  max={max(counts)}  "
              f"mean={sum(counts)/len(counts):.1f}")
    print(f"  Output directory        : {Path(args.output).resolve()}")
    print("─────────────────────────────────────────────────────────────\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Generate Market1501-style ReID dataset from CUHK-SYSU + YOLO detections."
    )
    p.add_argument("--cuhk_root",   required=True,
                   help="Root directory of CUHK-SYSU dataset (contains Image/ and annotation/).")
    p.add_argument("--detections",  required=True,
                   help="Path to YOLO detections JSON (image_stem → list of {xyxy, conf}).")
    p.add_argument("--images",      required=True,
                   help="Directory containing CUHK-SYSU images (Image/SSM).")
    p.add_argument("--output",      required=True,
                   help="Output directory for the ReID dataset.")

    # thresholds
    p.add_argument("--conf_thr",  type=float, default=0.5,
                   help="Minimum detection confidence (default: 0.5).")
    p.add_argument("--iou_thr",   type=float, default=0.5,
                   help="Minimum IoU for GT ↔ detection match (default: 0.5).")
    p.add_argument("--min_area",  type=float, default=400.0,
                   help="Minimum bounding-box pixel area (default: 400 = 20×20).")
    p.add_argument("--expand",    type=float, default=1.15,
                   help="Box expansion factor for cropping (default: 1.15).")
    p.add_argument("--max_ratio", type=float, default=4.0,
                   help="Max allowed w/h or h/w ratio (default: 4.0).")
    p.add_argument("--blur_thr",  type=float, default=50.0,
                   help="Laplacian variance threshold for blur detection (default: 50).")
    p.add_argument("--max_per_id", type=int,  default=20,
                   help="Max samples per identity for balancing (0 = no limit, default: 20).")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)
