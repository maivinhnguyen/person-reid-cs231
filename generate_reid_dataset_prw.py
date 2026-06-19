"""
generate_reid_dataset_prw.py
============================
Preprocessing pipeline to generate a Market1501-style ReID training dataset
from the PRW dataset using per-frame .mat annotations + YOLO detections.

PRW annotation format (per-frame .mat → box_new):
    Each row: [person_id, x, y, w, h]
    person_id == -2  → unlabelled person (skipped)
    person_id >  0   → labelled training identity

Camera ID is extracted from the frame stem:
    c1s1_000151  →  cam = 1   (from the 'c{N}' prefix)

Output layout:
    <output>/
        bounding_box_train/
            {pid:05d}_c{cam:02d}_{frame_stem}_{suffix}_{count:03d}.jpg
        metadata.csv
        pid_map.json    (original PRW pid → sequential label)

Usage:
    python3 generate_reid_dataset_prw.py \\
        --prw_root    prw \\
        --detections  prw/detections_prw_train.json \\
        --output      reid_dataset_prw \\
        [--conf_thr   0.4] \\
        [--iou_thr    0.4] \\
        [--min_area   400] \\
        [--expand     1.15] \\
        [--max_ratio  4.0] \\
        [--blur_thr   50.0] \\
        [--max_per_id 0]
"""

import argparse
import json
import math
import os
import re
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
    xA = max(boxA[0], boxB[0]);  yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2]);  yB = min(boxA[3], boxB[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    union = areaA + areaB - inter
    return inter / union if union > 0 else 0.0


def center_distance(boxA, boxB):
    cxA = (boxA[0] + boxA[2]) / 2;  cyA = (boxA[1] + boxA[3]) / 2
    cxB = (boxB[0] + boxB[2]) / 2;  cyB = (boxB[1] + boxB[3]) / 2
    return math.hypot(cxA - cxB, cyA - cyB)


def xywh_to_xyxy(box):
    x, y, w, h = box
    return [float(x), float(y), float(x + w), float(y + h)]


def expand_box(box, scale=1.15, img_w=None, img_h=None):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w = (x2 - x1) * scale;  h = (y2 - y1) * scale
    nx1, ny1 = cx - w / 2, cy - h / 2
    nx2, ny2 = cx + w / 2, cy + h / 2
    if img_w is not None: nx1, nx2 = max(0.0, nx1), min(float(img_w), nx2)
    if img_h is not None: ny1, ny2 = max(0.0, ny1), min(float(img_h), ny2)
    return [nx1, ny1, nx2, ny2]


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def match_detections_to_gt(gt_boxes, det_boxes, iou_thr=0.4, img_w=None, img_h=None):
    diag  = math.hypot(img_w or 1, img_h or 1)
    n_gt  = len(gt_boxes)
    n_det = len(det_boxes)
    if n_det == 0:
        return []

    iou_mat  = np.zeros((n_gt, n_det), np.float32)
    dist_mat = np.zeros((n_gt, n_det), np.float32)
    for i, gt in enumerate(gt_boxes):
        for j, det in enumerate(det_boxes):
            iou_mat[i, j]  = compute_iou(gt["box"], det["box"])
            dist_mat[i, j] = center_distance(gt["box"], det["box"]) / diag

    matched_det = set()
    matches     = []
    gt_order = sorted(range(n_gt), key=lambda i: float(iou_mat[i].max()), reverse=True)

    for i in gt_order:
        best_iou, best_j = -1.0, -1
        for j in range(n_det):
            if j in matched_det: continue
            iou = iou_mat[i, j]
            if iou < iou_thr or dist_mat[i, j] > 0.5: continue
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0:
            matched_det.add(best_j)
            matches.append((i, best_j, best_iou))
    return matches


# ---------------------------------------------------------------------------
# Crop utilities
# ---------------------------------------------------------------------------

def is_blurry(crop, thr=50.0):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < thr


def has_extreme_ratio(box, max_ratio=4.0):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0: return True
    return max(w / h, h / w) > max_ratio


def crop_and_save(image, box, out_path, expand=1.15):
    h_img, w_img = image.shape[:2]
    ebox = expand_box(box, expand, img_w=w_img, img_h=h_img)
    x1, y1, x2, y2 = [int(round(v)) for v in ebox]
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(w_img, x2); y2 = min(h_img, y2)
    if x2 <= x1 or y2 <= y1: return None
    crop = image[y1:y2, x1:x2]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, crop)
    return crop


# ---------------------------------------------------------------------------
# PRW annotation loading
# ---------------------------------------------------------------------------

def load_prw_annotations(prw_root: Path):
    """
    Parse frame_train.mat + per-frame annotation .mat files.

    Returns
    -------
    gt_by_frame : dict  frame_stem → list of {'person_id': int, 'box': [x1,y1,x2,y2]}
    train_pids  : set   of valid training person IDs (from ID_train.mat)
    """
    # ── Training frame list ───────────────────────────────────────────────────
    ft  = sio.loadmat(str(prw_root / "frame_train.mat"))
    arr = ft["img_index_train"]
    train_stems = [str(arr[i, 0][0]) for i in range(arr.shape[0])]

    # ── Training person IDs ───────────────────────────────────────────────────
    id_mat   = sio.loadmat(str(prw_root / "ID_train.mat"))
    id_key   = [k for k in id_mat if not k.startswith("__")][0]
    train_pids = set(int(v) for v in id_mat[id_key].flatten())

    # ── Per-frame annotations ─────────────────────────────────────────────────
    ann_dir    = prw_root / "annotations"
    gt_by_frame = {}

    for stem in train_stems:
        mat_path = ann_dir / (stem + ".jpg.mat")
        if not mat_path.exists():
            continue

        ann = sio.loadmat(str(mat_path))
        if "box_new" not in ann:
            continue

        box_new = ann["box_new"]   # shape (N, 5): [pid, x, y, w, h]
        entries = []
        for row in box_new:
            pid = int(row[0])
            if pid <= 0:           # -2 = unlabelled, 0 or negative = skip
                continue
            x, y, w, h = float(row[1]), float(row[2]), float(row[3]), float(row[4])
            entries.append({
                "person_id": pid,
                "box":       xywh_to_xyxy([x, y, w, h]),
                "in_train":  pid in train_pids,
            })
        if entries:
            gt_by_frame[stem] = entries

    print(f"[PRW] Training frames with annotations : {len(gt_by_frame)}")
    print(f"[PRW] Training person IDs (ID_train)  : {len(train_pids)}")
    return gt_by_frame, train_pids


def cam_from_stem(stem: str) -> int:
    """Extract camera number from frame stem, e.g. 'c1s1_000151' → 1."""
    m = re.match(r"c(\d+)", stem)
    return int(m.group(1)) if m else 1


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(args):
    prw_root = Path(args.prw_root)
    out_dir  = Path(args.output) / "bounding_box_train"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load inputs ───────────────────────────────────────────────────────────
    print("[1/5] Loading PRW annotations …")
    gt_by_frame, train_pids = load_prw_annotations(prw_root)

    print("[2/5] Loading YOLO detections …")
    with open(args.detections) as f:
        detections = json.load(f)
    print(f"      {len(detections)} frames with YOLO detections.")

    # ── Build sequential PID map (original PRW pid → 1-based int) ────────────
    sorted_pids = sorted(train_pids)
    seq_map     = {pid: idx for idx, pid in enumerate(sorted_pids, start=1)}

    # Save pid_map.json
    pid_map_path = Path(args.output) / "pid_map.json"
    with open(pid_map_path, "w") as f:
        json.dump({str(pid): seq_map[pid] for pid in sorted_pids}, f, indent=2)
    print(f"      PID map written → {pid_map_path}")

    # ── Statistics ────────────────────────────────────────────────────────────
    stats = dict(total_gt=0, matched=0, unmatched=0,
                 discard_blurry=0, discard_ratio=0,
                 discard_area=0, discard_conf=0, saved=0)
    id_counts = {}   # pid → count
    metadata  = []   # (rel_path, pid, seq_id)

    img_dir = prw_root / "frames"
    common  = sorted(set(gt_by_frame.keys()) & set(detections.keys()))
    print(f"[3/5] Processing {len(common)} frames with both GT and detections …")

    for stem in tqdm(common, unit="frame"):
        img_path = img_dir / (stem + ".jpg")
        if not img_path.exists():
            continue
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        h_img, w_img = image.shape[:2]
        cam_id = cam_from_stem(stem)

        # ── Filter detections ─────────────────────────────────────────────────
        raw_dets = detections[stem]
        filtered_dets = []
        for d in raw_dets:
            if d["conf"] < args.conf_thr:
                stats["discard_conf"] += 1; continue
            x1, y1, x2, y2 = d["xyxy"]
            if (x2 - x1) * (y2 - y1) < args.min_area:
                stats["discard_area"] += 1; continue
            filtered_dets.append({"box": d["xyxy"], "conf": d["conf"]})

        # Only GT entries that belong to training identities
        gt_entries = [e for e in gt_by_frame[stem] if e["in_train"]]
        stats["total_gt"] += len(gt_entries)

        if not gt_entries:
            continue

        # ── Match GT ↔ detections ─────────────────────────────────────────────
        matches = match_detections_to_gt(
            gt_entries, filtered_dets,
            iou_thr=args.iou_thr, img_w=w_img, img_h=h_img,
        )
        matched_gt_idx = {m[0] for m in matches}

        # ── Crop & save helper ────────────────────────────────────────────────
        def save_crop(box, pid, suffix):
            if has_extreme_ratio(box, args.max_ratio):
                stats["discard_ratio"] += 1; return False
            ebox = expand_box(box, args.expand, w_img, h_img)
            ex1, ey1, ex2, ey2 = [int(round(v)) for v in ebox]
            ex1 = max(0, ex1); ey1 = max(0, ey1)
            ex2 = min(w_img, ex2); ey2 = min(h_img, ey2)
            if (ex2 - ex1) * (ey2 - ey1) < args.min_area:
                stats["discard_area"] += 1; return False

            seq_id = seq_map.get(pid, 0)
            count  = id_counts.get(pid, 0)
            fname  = "%05d_c%02d_%s_%s_%03d.jpg" % (seq_id, cam_id, stem, suffix, count)
            out_path = str(out_dir / fname)

            crop = crop_and_save(image, box, out_path, expand=args.expand)
            if crop is None: return False

            if is_blurry(crop, args.blur_thr):
                os.remove(out_path); stats["discard_blurry"] += 1; return False

            id_counts[pid] = count + 1
            metadata.append((os.path.join("bounding_box_train", fname), pid, seq_id))
            stats["saved"] += 1
            return True

        for gi, di, iou in matches:
            pid = gt_entries[gi]["person_id"]
            save_crop(filtered_dets[di]["box"], pid, "det")
            save_crop(gt_entries[gi]["box"],    pid, "gt")
            stats["matched"] += 1

        for gi in range(len(gt_entries)):
            if gi not in matched_gt_idx:
                stats["unmatched"] += 1

    # ── Data balancing ────────────────────────────────────────────────────────
    print("[4/5] Data balancing …")
    if args.max_per_id > 0:
        id_files = {}
        for rel, pid, seq_id in metadata:
            id_files.setdefault(pid, []).append((rel, seq_id))
        removed = 0
        for pid, entries in id_files.items():
            if len(entries) > args.max_per_id:
                for rel, _ in entries[args.max_per_id:]:
                    full = Path(args.output) / rel
                    if full.exists(): full.unlink()
                    removed += 1
                id_files[pid] = entries[:args.max_per_id]
        print(f"      Removed {removed} excess samples (max_per_id={args.max_per_id}).")
        metadata = [(rel, pid, seq_id)
                    for pid, entries in id_files.items()
                    for rel, seq_id in entries]

    # ── Write metadata CSV ────────────────────────────────────────────────────
    meta_path = Path(args.output) / "metadata.csv"
    with open(meta_path, "w") as f:
        f.write("image_path,person_id,seq_id\n")
        for rel, pid, seq_id in metadata:
            f.write(f"{rel},{pid},{seq_id}\n")
    print(f"      Metadata → {meta_path}")

    # ── Statistics ────────────────────────────────────────────────────────────
    match_rate = stats["matched"] / stats["total_gt"] * 100 if stats["total_gt"] else 0
    print("\n[5/5] ── Statistics ───────────────────────────────────────────")
    print(f"  Total GT boxes (train IDs)  : {stats['total_gt']}")
    print(f"  Matched (det ↔ GT)          : {stats['matched']}  ({match_rate:.1f}%)")
    print(f"  Unmatched GT boxes          : {stats['unmatched']}")
    print(f"  Discarded — low conf        : {stats['discard_conf']}")
    print(f"  Discarded — small area      : {stats['discard_area']}")
    print(f"  Discarded — bad ratio       : {stats['discard_ratio']}")
    print(f"  Discarded — blurry          : {stats['discard_blurry']}")
    print(f"  ───────────────────────────────────────────────────────────")
    print(f"  Saved crops                 : {stats['saved']}")
    unique_ids = len(id_counts)
    print(f"  Unique identities           : {unique_ids}")
    if unique_ids:
        counts = list(id_counts.values())
        print(f"  Samples/id  min={min(counts)}  max={max(counts)}  "
              f"mean={sum(counts)/len(counts):.1f}")
    print(f"  Output directory            : {Path(args.output).resolve()}")
    print("────────────────────────────────────────────────────────────\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Generate Market1501-style ReID dataset from PRW + YOLO detections."
    )
    p.add_argument("--prw_root",   default="prw",
        help="Root directory of PRW dataset.")
    p.add_argument("--detections", required=True,
        help="Path to YOLO detections JSON (from detect_prw_images.py).")
    p.add_argument("--output",     default="reid_dataset_prw",
        help="Output directory for the ReID dataset.")
    p.add_argument("--conf_thr",   type=float, default=0.4,
        help="Min detection confidence (default: 0.4).")
    p.add_argument("--iou_thr",    type=float, default=0.4,
        help="Min IoU for GT↔detection match (default: 0.4).")
    p.add_argument("--min_area",   type=float, default=400.0,
        help="Min bounding-box pixel area (default: 400).")
    p.add_argument("--expand",     type=float, default=1.15,
        help="Box expansion factor (default: 1.15).")
    p.add_argument("--max_ratio",  type=float, default=4.0,
        help="Max allowed w/h or h/w ratio (default: 4.0).")
    p.add_argument("--blur_thr",   type=float, default=50.0,
        help="Laplacian variance blur threshold (default: 50).")
    p.add_argument("--max_per_id", type=int,   default=0,
        help="Max crops per identity (0 = no limit, default: 0).")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)
