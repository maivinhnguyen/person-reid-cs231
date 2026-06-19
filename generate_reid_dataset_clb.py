"""
generate_reid_dataset_clb.py
============================
Preprocessing pipeline to generate a Market1501-style ReID dataset
from **pstr_dataset_only_clb** COCO JSON annotations and YOLO detection
results produced by detect_clb_images.py.

For each split (train / val / test):
  1. Load COCO GT annotations  (bbox [x,y,w,h]  +  person_id int)
  2. Load YOLO detections JSON  (image_stem → [{xyxy, conf}])
  3. IoU-match detections → GT boxes
  4. Quality-filter and crop both detection box and GT box
  5. Save crops to  bounding_box_{split}/

Output layout:
    <output>/
        bounding_box_train/   *.jpg   (Market1501-style filenames)
        bounding_box_val/     *.jpg
        bounding_box_test/    *.jpg
        metadata_train.csv
        metadata_val.csv
        metadata_test.csv
        pid_map.json          name → sequential_id (1-based)

Filename format:
    {seq_id:05d}_c01_{img_stem}_{suffix}_{count:03d}.jpg

Usage:
    python3 generate_reid_dataset_clb.py \\
        --dataset_root   pstr_dataset_only_clb \\
        --detections_dir pstr_dataset_only_clb/detections \\
        --output         reid_dataset_clb \\
        [--splits        train val test] \\
        [--conf_thr      0.5] \\
        [--iou_thr       0.5] \\
        [--min_area      400] \\
        [--expand        1.15] \\
        [--max_ratio     4.0] \\
        [--blur_thr      50.0] \\
        [--max_per_id    20]
"""

import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Geometry utilities  (identical to generate_reid_dataset.py)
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
    gt_boxes  : list of dict  {'box': [x1,y1,x2,y2], 'person_id': int}
    det_boxes : list of dict  {'box': [x1,y1,x2,y2], 'conf': float}
    iou_thr   : float
    img_w, img_h : image dimensions for centre-distance normalisation

    Returns
    -------
    matches : list of (gt_idx, det_idx, iou)
    """
    diag = math.hypot(img_w or 1, img_h or 1)

    n_gt  = len(gt_boxes)
    n_det = len(det_boxes)

    if n_det == 0:
        return []

    iou_matrix  = np.zeros((n_gt, n_det), dtype=np.float32)
    dist_matrix = np.zeros((n_gt, n_det), dtype=np.float32)

    for i, gt in enumerate(gt_boxes):
        for j, det in enumerate(det_boxes):
            iou_matrix[i, j]  = compute_iou(gt['box'], det['box'])
            dist_matrix[i, j] = center_distance(gt['box'], det['box']) / diag

    max_dist    = 0.5
    matched_det = set()
    matches     = []

    gt_order = sorted(range(n_gt),
                      key=lambda i: float(iou_matrix[i].max()),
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
# COCO annotation loading
# ---------------------------------------------------------------------------

def load_coco_annotations(json_path):
    """
    Parse a COCO-format annotation JSON.

    Returns
    -------
    gt_by_image : dict  image_stem → list of
                  {'person_id': int, 'box': [x1,y1,x2,y2]}
    """
    with open(json_path) as f:
        data = json.load(f)

    # Build id → file_stem map
    id_to_stem = {}
    for img in data["images"]:
        stem = os.path.splitext(img["file_name"])[0]
        id_to_stem[img["id"]] = stem

    gt_by_image = {}
    for ann in data["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        img_id    = ann["image_id"]
        person_id = ann["person_id"]          # large int (e.g. 613771217)
        box_xywh  = ann["bbox"]               # [x, y, w, h]
        box_xyxy  = xywh_to_xyxy(box_xywh)

        stem = id_to_stem.get(img_id)
        if stem is None:
            continue

        if stem not in gt_by_image:
            gt_by_image[stem] = []
        gt_by_image[stem].append({
            "person_id": person_id,
            "box":       box_xyxy,
        })

    return gt_by_image


# ---------------------------------------------------------------------------
# Build / load person-ID → sequential-int mapping
# ---------------------------------------------------------------------------

def build_pid_map(dataset_root: Path, splits):
    """
    Load person_id_mapping.json (name → large_int) and produce:

      seq_map : large_int → sequential_int  (1-based, sorted by name)
      name_map: large_int → name_str

    Falls back to scanning annotation JSONs if person_id_mapping.json is absent.
    """
    pid_mapping_path = dataset_root / "annotations" / "person_id_mapping.json"

    if pid_mapping_path.exists():
        with open(pid_mapping_path) as f:
            name_to_int = json.load(f)  # {'day1_anhan': 613771217, ...}

        # Sort names alphabetically for deterministic sequential IDs
        sorted_names = sorted(name_to_int.keys())
        seq_map  = {}   # large_int → seq_id (1-based)
        name_map = {}   # large_int → name
        for idx, name in enumerate(sorted_names, start=1):
            pid_int = name_to_int[name]
            seq_map[pid_int]  = idx
            name_map[pid_int] = name

        print(f"[PID map] Loaded {len(seq_map)} identities from "
              f"{pid_mapping_path.name}")
    else:
        # Fallback: collect all person_ids from annotation JSONs
        print("[PID map] person_id_mapping.json not found — "
              "scanning annotation JSONs …")
        all_pids = set()
        for split in splits:
            ann_path = dataset_root / "annotations" / f"{split}.json"
            if not ann_path.exists():
                continue
            with open(ann_path) as f:
                data = json.load(f)
            for ann in data["annotations"]:
                all_pids.add(ann["person_id"])

        sorted_pids = sorted(all_pids)
        seq_map  = {pid: idx for idx, pid in enumerate(sorted_pids, start=1)}
        name_map = {pid: str(pid) for pid in sorted_pids}
        print(f"[PID map] Built map for {len(seq_map)} identities.")

    return seq_map, name_map


# ---------------------------------------------------------------------------
# Per-split pipeline
# ---------------------------------------------------------------------------

def process_split(split, dataset_root, detections_dir, out_dir, seq_map, name_map, args):
    """
    Run the full crop-generation pipeline for one split.
    Returns per-split statistics dict.
    """
    ann_path = dataset_root / "annotations" / f"{split}.json"
    det_path = detections_dir / f"detections_{split}.json"
    img_dir  = dataset_root / "images" / split
    crop_dir = out_dir / f"bounding_box_{split}"
    meta_path = out_dir / f"metadata_{split}.csv"

    # ── Validate inputs ───────────────────────────────────────────────────────
    if not ann_path.exists():
        print(f"  ⚠️  Annotation file not found: {ann_path} — skipping.")
        return None
    if not det_path.exists():
        print(f"  ⚠️  Detections file not found: {det_path} — skipping.")
        return None
    if not img_dir.exists():
        print(f"  ⚠️  Image directory not found: {img_dir} — skipping.")
        return None

    crop_dir.mkdir(parents=True, exist_ok=True)

    # ── Load inputs ───────────────────────────────────────────────────────────
    print(f"  Loading annotations: {ann_path.name}")
    gt_by_image = load_coco_annotations(ann_path)
    print(f"  → {len(gt_by_image)} annotated images")

    print(f"  Loading detections:  {det_path.name}")
    with open(det_path) as f:
        detections = json.load(f)
    print(f"  → {len(detections)} images with YOLO detections")

    # ── Statistics counters ───────────────────────────────────────────────────
    stats = {
        "total_gt":       0,
        "matched":        0,
        "unmatched":      0,
        "discard_blurry": 0,
        "discard_ratio":  0,
        "discard_area":   0,
        "discard_conf":   0,
        "saved":          0,
    }
    id_counts = {}   # large_int person_id → sample count
    metadata  = []   # (relative_path, large_int_pid, seq_id, name)

    # ── Process common images ─────────────────────────────────────────────────
    common_images = sorted(set(gt_by_image.keys()) & set(detections.keys()))
    print(f"  Processing {len(common_images)} images with both GT and detections …")

    for img_stem in tqdm(common_images, unit="img", desc=f"  [{split}]"):
        img_path = img_dir / (img_stem + ".jpg")
        if not img_path.exists():
            continue

        image = cv2.imread(str(img_path))
        if image is None:
            continue
        h_img, w_img = image.shape[:2]

        # ── Filter detections by confidence and area ──────────────────────────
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

        # ── Match detections → GT ─────────────────────────────────────────────
        matches = match_detections_to_gt(
            gt_entries, filtered_dets,
            iou_thr=args.iou_thr,
            img_w=w_img, img_h=h_img,
        )
        matched_gt_indices = {m[0] for m in matches}

        # ── Crop helper ───────────────────────────────────────────────────────
        def save_crop(box, pid_int, suffix):
            """Quality-filter and save one crop. Returns True on success."""
            if has_extreme_ratio(box, args.max_ratio):
                stats["discard_ratio"] += 1
                return False

            ebox = expand_box(box, args.expand, img_w=w_img, img_h=h_img)
            ex1, ey1, ex2, ey2 = [int(round(v)) for v in ebox]
            ex1 = max(0, ex1); ey1 = max(0, ey1)
            ex2 = min(w_img, ex2); ey2 = min(h_img, ey2)
            crop_area = (ex2 - ex1) * (ey2 - ey1)
            if crop_area < args.min_area:
                stats["discard_area"] += 1
                return False

            seq_id = seq_map.get(pid_int, 0)
            count  = id_counts.get(pid_int, 0)
            fname  = f"{seq_id:05d}_c01_{img_stem}_{suffix}_{count:03d}.jpg"
            out_path = str(crop_dir / fname)

            crop = crop_and_save(image, box, out_path, expand=args.expand)
            if crop is None:
                return False

            if is_blurry(crop, args.blur_thr):
                os.remove(out_path)
                stats["discard_blurry"] += 1
                return False

            id_counts[pid_int] = count + 1
            rel = os.path.join(f"bounding_box_{split}", fname)
            metadata.append((rel, pid_int, seq_id, name_map.get(pid_int, str(pid_int))))
            stats["saved"] += 1
            return True

        # ── Save matched crops (det + GT) ─────────────────────────────────────
        for gi, di, iou in matches:
            gt  = gt_entries[gi]
            det = filtered_dets[di]
            pid = gt["person_id"]
            save_crop(det["box"], pid, "det")
            save_crop(gt["box"],  pid, "gt")
            stats["matched"] += 1

        # ── Count unmatched GT ────────────────────────────────────────────────
        for gi, gt in enumerate(gt_entries):
            if gi not in matched_gt_indices:
                stats["unmatched"] += 1

    # ── Data balancing ────────────────────────────────────────────────────────
    if args.max_per_id > 0:
        id_files = {}
        for rel_path, pid_int, seq_id, name in metadata:
            id_files.setdefault(pid_int, []).append((rel_path, seq_id, name))

        removed = 0
        for pid_int, entries in id_files.items():
            if len(entries) > args.max_per_id:
                excess = entries[args.max_per_id:]
                for rel_path, _, _ in excess:
                    full = out_dir / rel_path
                    if full.exists():
                        full.unlink()
                    removed += 1
                id_files[pid_int] = entries[:args.max_per_id]
        if removed:
            print(f"  Removed {removed} excess samples (max_per_id={args.max_per_id}).")

        metadata = [
            (rel_path, pid_int, seq_id, name)
            for pid_int, entries in id_files.items()
            for rel_path, seq_id, name in entries
        ]

    # ── Write metadata CSV ────────────────────────────────────────────────────
    with open(meta_path, "w") as f:
        f.write("image_path,person_id_int,seq_id,person_name\n")
        for rel_path, pid_int, seq_id, name in metadata:
            f.write(f"{rel_path},{pid_int},{seq_id},{name}\n")

    # ── Print stats ───────────────────────────────────────────────────────────
    match_rate = (stats["matched"] / stats["total_gt"] * 100) if stats["total_gt"] else 0
    print(f"\n  ── [{split}] Statistics ─────────────────────────────────────────")
    print(f"  Total GT boxes          : {stats['total_gt']}")
    print(f"  Matched (det ↔ GT)      : {stats['matched']}  ({match_rate:.1f}%)")
    print(f"  Unmatched GT boxes      : {stats['unmatched']}")
    print(f"  Discarded — low conf    : {stats['discard_conf']}")
    print(f"  Discarded — small area  : {stats['discard_area']}")
    print(f"  Discarded — bad ratio   : {stats['discard_ratio']}")
    print(f"  Discarded — blurry      : {stats['discard_blurry']}")
    print(f"  ─────────────────────────────────────────────────────────────────")
    print(f"  Saved crops             : {stats['saved']}")
    unique_ids = len(id_counts)
    print(f"  Unique identities       : {unique_ids}")
    if unique_ids:
        counts = list(id_counts.values())
        print(f"  Samples/identity  min={min(counts)}  max={max(counts)}  "
              f"mean={sum(counts)/len(counts):.1f}")
    print(f"  Output dir              : {crop_dir.resolve()}")
    print(f"  Metadata CSV            : {meta_path.resolve()}")
    print()

    return stats


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(args):
    dataset_root    = Path(args.dataset_root)
    detections_dir  = Path(args.detections_dir)
    out_dir         = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = args.splits

    # ── Build person-ID mapping ───────────────────────────────────────────────
    seq_map, name_map = build_pid_map(dataset_root, splits)

    # Save the sequential map for reference
    pid_map_out = out_dir / "pid_map.json"
    with open(pid_map_out, "w") as f:
        json.dump(
            {name: {"large_int": pid, "seq_id": seq_map[pid]}
             for pid, name in name_map.items()},
            f, indent=2
        )
    print(f"[PID map] Written → {pid_map_out}")

    # ── Process each split ────────────────────────────────────────────────────
    all_stats = {}
    for split in splits:
        print(f"\n{'='*64}")
        print(f"  SPLIT: {split.upper()}")
        print(f"{'='*64}")
        stats = process_split(
            split, dataset_root, detections_dir, out_dir,
            seq_map, name_map, args,
        )
        if stats:
            all_stats[split] = stats

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*64}")
    print("OVERALL SUMMARY")
    print(f"{'='*64}")
    for split, s in all_stats.items():
        total_gt   = s["total_gt"]
        matched    = s["matched"]
        saved      = s["saved"]
        match_pct  = matched / total_gt * 100 if total_gt else 0
        print(f"  [{split:5s}]  GT={total_gt:5d}  "
              f"matched={matched:5d} ({match_pct:.0f}%)  "
              f"saved={saved:5d}")
    print(f"\n  Output root: {out_dir.resolve()}")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Generate Market1501-style ReID dataset from "
            "pstr_dataset_only_clb COCO annotations + YOLO detections."
        )
    )
    p.add_argument("--dataset_root",
        default="pstr_dataset_only_clb",
        help="Root of pstr_dataset_only_clb "
             "(expects annotations/ and images/ subdirs).")
    p.add_argument("--detections_dir",
        default="pstr_dataset_only_clb/detections",
        help="Directory containing detections_train/val/test.json "
             "(output of detect_clb_images.py).")
    p.add_argument("--output",
        default="reid_dataset_clb",
        help="Output directory for the ReID dataset.")
    p.add_argument("--splits",
        nargs="+",
        default=["train", "val", "test"],
        help="Which splits to process (default: train val test).")

    # Thresholds
    p.add_argument("--conf_thr",   type=float, default=0.5,
        help="Min detection confidence (default: 0.5).")
    p.add_argument("--iou_thr",    type=float, default=0.5,
        help="Min IoU for GT ↔ detection match (default: 0.5).")
    p.add_argument("--min_area",   type=float, default=400.0,
        help="Min bounding-box pixel area (default: 400 = 20×20).")
    p.add_argument("--expand",     type=float, default=1.15,
        help="Box expansion factor for cropping (default: 1.15).")
    p.add_argument("--max_ratio",  type=float, default=4.0,
        help="Max allowed w/h or h/w ratio (default: 4.0).")
    p.add_argument("--blur_thr",   type=float, default=50.0,
        help="Laplacian variance blur threshold (default: 50).")
    p.add_argument("--max_per_id", type=int,   default=20,
        help="Max samples per identity for balancing "
             "(0 = no limit, default: 20).")

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)
