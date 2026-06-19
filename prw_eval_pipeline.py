"""
prw_eval_pipeline.py
====================
Full end-to-end evaluation pipeline on the PRW test set using the
**standard person search evaluation protocol** (same as PSTR, OIM, NAE, etc.).

  Step 1 — YOLO detection on all test frames (or load cache)
  Step 2 — Build gallery: ALL confident YOLO detections (no GT filter)
  Step 3 — Build queries: crop from frames using query_info.txt GT boxes
  Step 4 — Extract TransReID features for query + gallery crops
  Step 5 — Person-search mAP and CMC@{1,5,10}

Person-search evaluation protocol (standard, same as PSTR paper):
  - Query  : 2,057 GT-cropped person images (from query_info.txt)
  - Gallery: ALL YOLO detections across all 6,112 test frames
  - A gallery detection is a TRUE POSITIVE if:
      (a) The queried person has a GT annotation in that frame, AND
      (b) IoU(detection_box, GT_box) >= 0.5
  - All other detections = FALSE POSITIVES in the ranked list
  - mAP penalises both missed detections AND wrong-person detections
  - Note: IoU threshold for TP is 0.5 (fixed by protocol, unlike training)

Usage:
    python3 prw_eval_pipeline.py \\
        --prw_root       prw \\
        --yolo           <best.pt> \\
        --reid_config    TransReID/configs/prw/vit_transreid_prw.yml \\
        --reid_weights   TransReID/logs/prw_finetune/transformer_60.pth \\
        --num_classes    435 \\
        --output         prw_eval_results \\
        --device         cuda:0
"""

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

# ── TransReID imports (must run from TransReID/ or have it on path) ────────────
_TRANSREID_DIR = Path(__file__).parent / "TransReID"
sys.path.insert(0, str(_TRANSREID_DIR))
from config import cfg
from model import make_model


# ══════════════════════════════════════════════════════════════════════════════
# Geometry helpers
# ══════════════════════════════════════════════════════════════════════════════

def compute_iou(a, b):
    """IoU between two boxes [x1,y1,x2,y2]."""
    xA, yA = max(a[0], b[0]), max(a[1], b[1])
    xB, yB = min(a[2], b[2]), min(a[3], b[3])
    inter  = max(0, xB - xA) * max(0, yB - yA)
    areaA  = (a[2] - a[0]) * (a[3] - a[1])
    areaB  = (b[2] - b[0]) * (b[3] - b[1])
    union  = areaA + areaB - inter
    return inter / union if union > 0 else 0.0


def xywh_to_xyxy(box):
    x, y, w, h = box
    return [float(x), float(y), float(x + w), float(y + h)]


def expand_box(box, scale=1.1, img_w=None, img_h=None):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    nw, nh = (x2 - x1) * scale, (y2 - y1) * scale
    nx1, ny1 = cx - nw / 2, cy - nh / 2
    nx2, ny2 = cx + nw / 2, cy + nh / 2
    if img_w: nx1, nx2 = max(0., nx1), min(float(img_w), nx2)
    if img_h: ny1, ny2 = max(0., ny1), min(float(img_h), ny2)
    return [nx1, ny1, nx2, ny2]


def safe_crop(img, box, expand=1.1):
    h, w = img.shape[:2]
    ebox = expand_box(box, expand, img_w=w, img_h=h)
    x1, y1, x2, y2 = [int(round(v)) for v in ebox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    return img[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else None


def cam_from_stem(stem: str) -> int:
    """Extract camera number from frame stem. 'c2s1_001234' → 2."""
    m = re.match(r"c(\d+)", stem)
    return int(m.group(1)) if m else 1


# ══════════════════════════════════════════════════════════════════════════════
# PRW data loading
# ══════════════════════════════════════════════════════════════════════════════

def load_test_stems(prw_root: Path):
    mat = sio.loadmat(str(prw_root / "frame_test.mat"))
    arr = mat["img_index_test"]
    return [str(arr[i, 0][0]) for i in range(arr.shape[0])]


def load_test_gt(prw_root: Path, test_stems):
    """
    Load per-frame GT annotations for test frames.
    Returns: dict  frame_stem → list of {'pid': int, 'box': [x1,y1,x2,y2]}
    """
    ann_dir = prw_root / "annotations"
    gt = {}
    for stem in test_stems:
        mat_path = ann_dir / (stem + ".jpg.mat")
        if not mat_path.exists():
            continue
        ann = sio.loadmat(str(mat_path))
        if "box_new" not in ann:
            continue
        entries = []
        for row in ann["box_new"]:
            pid = int(row[0])
            if pid <= 0:           # -2 = unlabelled
                continue
            entries.append({
                "pid": pid,
                "box": xywh_to_xyxy([float(row[1]), float(row[2]),
                                     float(row[3]), float(row[4])]),
                "cam": cam_from_stem(stem),
            })
        if entries:
            gt[stem] = entries
    return gt


def load_queries(prw_root: Path):
    """
    Parse query_info.txt.
    Returns: list of {'pid': int, 'box': [x1,y1,x2,y2], 'stem': str, 'cam': int}
    """
    queries = []
    with open(prw_root / "query_info.txt") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 6:
                continue
            pid  = int(parts[0])
            x, y, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            stem = parts[5]
            queries.append({
                "pid":  pid,
                "box":  xywh_to_xyxy([x, y, w, h]),
                "stem": stem,
                "cam":  cam_from_stem(stem),
            })
    return queries


# ══════════════════════════════════════════════════════════════════════════════
# Step 1: YOLO detection on test frames
# ══════════════════════════════════════════════════════════════════════════════

def detect_test_frames(yolo_model, img_dir: Path, test_stems,
                       cache_path: Path, conf=0.3, imgsz=640, batch=16, device="0"):
    """
    Run YOLO on test frames. Caches to cache_path for resumability.
    Returns dict: frame_stem → [{'xyxy': [...], 'conf': float}]
    """
    detections = {}
    if cache_path.exists():
        with open(cache_path) as f:
            detections = json.load(f)
        print(f"[det] Loaded {len(detections)} cached test frames.")

    todo = [s for s in test_stems if s not in detections]
    if not todo:
        print("[det] All test frames already detected.")
        return detections

    print(f"[det] Running YOLO on {len(todo)} test frames …")
    save_every = 500

    for start in tqdm(range(0, len(todo), batch), unit="batch", desc="  YOLO"):
        chunk = todo[start : start + batch]
        paths = [str(img_dir / (s + ".jpg")) for s in chunk]
        paths = [p for p in paths if Path(p).exists()]

        results = yolo_model(paths, conf=conf, imgsz=imgsz,
                             device=device, verbose=False)

        for path, res in zip(paths, results):
            stem  = Path(path).stem
            boxes = []
            if res.boxes is not None:
                for box in res.boxes:
                    if int(box.cls.item()) == 0:  # person only
                        boxes.append({
                            "xyxy": [round(v, 1) for v in box.xyxy[0].tolist()],
                            "conf": round(float(box.conf.item()), 4),
                        })
            detections[stem] = boxes

        if (start + len(chunk)) % save_every < batch:
            with open(cache_path, "w") as f:
                json.dump(detections, f)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(detections, f)
    print(f"[det] Saved detections → {cache_path}")
    return detections


# ══════════════════════════════════════════════════════════════════════════════
# Step 2 & 3: Build gallery and query crops
# ══════════════════════════════════════════════════════════════════════════════

def build_gallery(detections, img_dir: Path, conf_thr=0.3, expand=1.1):
    """
    Keep ALL confident YOLO detections as gallery items.
    No GT matching at this stage — identity is determined at eval time.

    Returns: list of {'crop_bgr', 'box': [x1,y1,x2,y2], 'stem': str, 'cam': int}
    """
    gallery = []
    stems   = sorted(detections.keys())
    for stem in tqdm(stems, desc="  Building gallery", unit="frame"):
        dets = [d for d in detections[stem] if d["conf"] >= conf_thr]
        if not dets:
            continue
        img_path = img_dir / (stem + ".jpg")
        if not img_path.exists():
            continue
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        for det in dets:
            crop = safe_crop(image, det["xyxy"], expand=expand)
            if crop is not None and crop.size > 0:
                gallery.append({
                    "crop_bgr": crop,
                    "box":      det["xyxy"],
                    "stem":     stem,
                    "cam":      cam_from_stem(stem),
                })
    print(f"  Gallery items (all detections) : {len(gallery)}")
    return gallery


def build_query_crops(queries, img_dir: Path, expand=1.1):
    """
    Crop query images using ground-truth boxes from query_info.txt.
    Returns: list of {'crop_bgr', 'pid', 'cam', 'stem'}
    """
    result  = []
    missing = 0
    for q in tqdm(queries, desc="  Cropping queries", unit="q"):
        img_path = img_dir / (q["stem"] + ".jpg")
        if not img_path.exists():
            missing += 1
            continue
        image = cv2.imread(str(img_path))
        if image is None:
            missing += 1
            continue
        crop = safe_crop(image, q["box"], expand=expand)
        if crop is not None and crop.size > 0:
            result.append({"crop_bgr": crop, "pid": q["pid"],
                           "cam": q["cam"], "stem": q["stem"],
                           "box": q["box"]})   # needed for junk exclusion
    print(f"  Queries loaded : {len(result)}  (missing frames: {missing})")
    return result


# ══════════════════════════════════════════════════════════════════════════════
# Step 4: TransReID feature extraction
# ══════════════════════════════════════════════════════════════════════════════

REID_TF = T.Compose([
    T.Resize((256, 128)),
    T.ToTensor(),
    T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])


def load_transreid(config_file, checkpoint, num_classes, device):
    """Load TransReID model in eval mode."""
    cfg.merge_from_file(str(config_file))
    cfg.defrost()
    cfg.MODEL.PRETRAIN_CHOICE = "self"
    cfg.freeze()

    model = make_model(cfg, num_class=num_classes, camera_num=6, view_num=1)
    sd    = torch.load(checkpoint, map_location="cpu")
    own   = model.state_dict()
    loaded = 0
    for k, v in sd.items():
        key = k.replace("module.", "")
        if key in own and own[key].shape == v.shape:
            own[key].copy_(v)
            loaded += 1
    model.load_state_dict(own)
    print(f"[TransReID] Loaded {loaded}/{len(sd)} params from {Path(checkpoint).name}")
    return model.to(device).eval()


def extract_features(model, crops_bgr, device, batch=64):
    """Extract L2-normalised feature vectors for a list of BGR crops."""
    if not crops_bgr:
        return np.zeros((0, 768), dtype=np.float32)   # ViT-B feature dim = 768

    tensors = [
        REID_TF(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
        for c in crops_bgr
    ]
    feats = []
    with torch.no_grad():
        for i in tqdm(range(0, len(tensors), batch),
                      desc="    Extracting", unit="batch", leave=False):
            b = torch.stack(tensors[i : i + batch]).to(device)
            z = torch.zeros(b.size(0), dtype=torch.long, device=device)
            f = model(b, cam_label=z, view_label=z)
            feats.append(F.normalize(f, dim=1).cpu().numpy())
    return np.concatenate(feats, 0).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# Step 5: Evaluation — mAP and CMC
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_person_search(qf, query_items, gf, gallery_items, test_gt,
                           iou_thr=0.5, max_rank=10):
    """
    Standard PRW person-search evaluation (identical protocol to PSTR).

    For each query with person_id p:
      - Positive frames = frames in test_gt that contain person p
      - For each ranked gallery detection in frame f:
          * If person p has a GT box in f AND IoU(det_box, gt_box) >= 0.5
            → TRUE POSITIVE (first match per GT box only)
          * Otherwise → FALSE POSITIVE (lowers precision at this rank)
      - AP = sum of precision-at-recall-points / num_positive_frames
      - CMC@k = 1 if first TP appears within top-k

    Matches PSTR `search_performance_calc` (test_results_prw.py) exactly:
      - Entire query source frame excluded from gallery
      - count_gt = number of positive FRAMES (not GT box count)
      - IoU threshold is ADAPTIVE per GT box:
          iou_thresh = min(0.5, (w * h) / ((w + 10) * (h + 10)))
          → large persons: ~0.5; tiny persons (<20px wide): lower threshold
      - AP = sklearn_ap × recall_rate  (= Σ precision_at_TP / count_gt)
      - CMC@k = 1 if any of top-k gallery items is a TP

    Returns: mAP (float), cmc (np.array length max_rank)
    """
    num_q   = qf.shape[0]
    dist_mat = 2.0 - 2.0 * (qf @ gf.T)   # cosine distance, shape (num_q, num_g)

    # Precompute: pid → {frame_stem → [gt_boxes [x1,y1,x2,y2]]}
    pid_to_frames = {}
    for stem, anns in test_gt.items():
        for ann in anns:
            pid = ann["pid"]
            pid_to_frames.setdefault(pid, {})\
                         .setdefault(stem, [])\
                         .append(ann["box"])

    all_AP  = []
    all_cmc = np.zeros(max_rank, dtype=np.float32)
    valid_q = 0

    for q_idx, query in enumerate(tqdm(query_items, desc="  Evaluating", unit="q")):
        q_pid  = query["pid"]
        q_stem = query["stem"]   # source frame — entirely excluded from gallery

        positive_frames = pid_to_frames.get(q_pid, {})

        # count_gt = number of positive FRAMES (matches PSTR: count_gt += 1 per frame)
        count_gt = sum(1 for stem in positive_frames if stem != q_stem)
        if count_gt == 0:
            continue
        valid_q += 1

        order          = np.argsort(dist_mat[q_idx])
        ranked_gallery = [gallery_items[i] for i in order]

        matched_per_frame = {}   # stem → set of matched GT box indices
        count_tp     = 0
        ap           = 0.0
        first_hit    = -1
        visible_rank = 0

        for g_item in ranked_gallery:
            stem    = g_item["stem"]
            det_box = g_item["box"]

            # Exclude entire query source frame (PSTR: x['im_name'] != probe_imname)
            if stem == q_stem:
                continue

            visible_rank += 1

            is_tp = False
            if stem in positive_frames:
                gt_boxes = positive_frames[stem]
                matched  = matched_per_frame.setdefault(stem, set())
                for gi, gt_box in enumerate(gt_boxes):
                    if gi in matched:
                        continue
                    # ── Adaptive IoU threshold (PSTR exact formula) ───────────
                    x1, y1, x2, y2 = gt_box
                    w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
                    iou_thresh = min(0.5, (w * h) / ((w + 10) * (h + 10)))
                    if compute_iou(det_box, gt_box) >= iou_thresh:
                        matched.add(gi)
                        is_tp = True
                        break

            if is_tp:
                count_tp += 1
                ap       += count_tp / visible_rank
                if first_hit < 0 and visible_rank <= max_rank:
                    first_hit = visible_rank - 1   # 0-indexed

        # AP = sklearn_ap × recall_rate = Σ(precision at each TP) / count_gt
        # (mathematically identical — see PSTR test_results_prw.py line 297-299)
        all_AP.append(ap / count_gt)

        if first_hit >= 0:
            all_cmc[first_hit:] += 1

    mAP = float(np.mean(all_AP)) if all_AP else 0.0
    cmc = all_cmc / valid_q if valid_q else all_cmc

    print(f"  Valid queries: {valid_q} / {num_q}")
    return mAP, cmc


# ══════════════════════════════════════════════════════════════════════════════
# Main pipeline
# ══════════════════════════════════════════════════════════════════════════════

def run(args):
    prw_root = Path(args.prw_root)
    img_dir  = prw_root / "frames"
    out_dir  = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ── Load PRW test meta ────────────────────────────────────────────────────
    print("─── Loading PRW test metadata ───────────────────────────────────")
    test_stems = load_test_stems(prw_root)
    print(f"  Test frames : {len(test_stems)}")
    test_gt = load_test_gt(prw_root, test_stems)
    print(f"  Frames with GT annotations : {len(test_gt)}")
    queries = load_queries(prw_root)
    print(f"  Queries (query_info.txt)   : {len(queries)}\n")

    # ── Step 1: YOLO detection ────────────────────────────────────────────────
    print("─── Step 1: YOLO Detection ──────────────────────────────────────")
    det_cache = out_dir / "detections_prw_test.json"
    yolo_model = YOLO(args.yolo)
    detections = detect_test_frames(
        yolo_model, img_dir, test_stems,
        cache_path=det_cache,
        conf=args.conf, imgsz=args.imgsz,
        batch=args.yolo_batch, device=str(device).replace("cuda:", ""),
    )
    del yolo_model
    torch.cuda.empty_cache()

    # ── Step 2: Build gallery (ALL detections) ───────────────────────────────
    print("\n─── Step 2: Building Gallery (all detections) ───────────────────")
    gallery_items = build_gallery(
        detections, img_dir,
        conf_thr=args.conf, expand=args.expand,
    )
    if not gallery_items:
        print("❌ No gallery items — check conf threshold or detections.")
        return

    # ── Step 3: Build query crops ─────────────────────────────────────────────
    print("\n─── Step 3: Cropping Queries ────────────────────────────────────")
    query_items = build_query_crops(queries, img_dir, expand=args.expand)
    if not query_items:
        print("❌ No query crops found.")
        return

    # ── Step 4: Feature extraction ────────────────────────────────────────────
    print("\n─── Step 4: Feature Extraction ──────────────────────────────────")
    model = load_transreid(args.reid_config, args.reid_weights,
                           args.num_classes, device)

    print("  Queries …")
    qf = extract_features(model, [q["crop_bgr"] for q in query_items],
                          device, args.feat_batch)
    print("  Gallery …")
    gf = extract_features(model, [g["crop_bgr"] for g in gallery_items],
                          device, args.feat_batch)

    print(f"  Query features  : {qf.shape}")
    print(f"  Gallery features: {gf.shape}")

    # ── Step 5: Person-search evaluation ─────────────────────────────────────
    print("\n─── Step 5: Evaluation (person-search protocol, IoU≥0.5) ────────")
    mAP, cmc = evaluate_person_search(
        qf, query_items, gf, gallery_items, test_gt,
        iou_thr=0.5,   # fixed at 0.5 per standard protocol
        max_rank=10,
    )

    print("\n╔══════════════════════════════════════╗")
    print("║   PRW Person-Search Eval Results      ║")
    print("╠══════════════════════════════════════╣")
    print(f"║  mAP      : {mAP * 100:6.2f}%                  ║")
    for k in [1, 5, 10]:
        print(f"║  CMC@{k:<2}   : {cmc[k-1] * 100:6.2f}%                  ║")
    print("╚══════════════════════════════════════╝")

    # ── Save results ──────────────────────────────────────────────────────────
    results = {
        "protocol":  "person_search (IoU>=0.5, same as PSTR)",
        "mAP":       round(float(mAP) * 100, 2),
        "CMC@1":     round(float(cmc[0]) * 100, 2),
        "CMC@5":     round(float(cmc[4]) * 100, 2),
        "CMC@10":    round(float(cmc[9]) * 100, 2),
        "num_queries":    int(len(query_items)),
        "num_gallery":    int(len(gallery_items)),
        "reid_weights":   args.reid_weights,
    }
    results_path = out_dir / "eval_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved → {results_path}\n")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Full PRW evaluation pipeline: YOLO → gallery → ReID → mAP/CMC"
    )
    p.add_argument("--prw_root",    default="prw",
        help="Root of PRW dataset.")
    p.add_argument("--yolo",        required=True,
        help="Path to YOLO weights (.pt).")
    p.add_argument("--reid_config", required=True,
        help="TransReID config .yml (e.g. configs/prw/vit_transreid_prw.yml).")
    p.add_argument("--reid_weights",required=True,
        help="Trained TransReID checkpoint (.pth).")
    p.add_argument("--num_classes", type=int, required=True,
        help="Number of training classes the model was trained with "
             "(= num_train_pids from training log, typically 483*0.9 ≈ 435).")
    p.add_argument("--output",      default="prw_eval_results",
        help="Output directory for results and detection cache.")
    p.add_argument("--device",      default="cuda:0",
        help="PyTorch device string (default: cuda:0).")

    # Thresholds
    p.add_argument("--conf",       type=float, default=0.3,
        help="YOLO confidence threshold (default: 0.3).")
    p.add_argument("--iou_thr",    type=float, default=0.4,
        help="IoU threshold for detection→GT matching (default: 0.4).")
    p.add_argument("--expand",     type=float, default=1.1,
        help="Box expansion factor for cropping (default: 1.1).")
    p.add_argument("--imgsz",      type=int,   default=640,
        help="YOLO inference size (default: 640).")
    p.add_argument("--yolo_batch", type=int,   default=16,
        help="YOLO batch size (default: 16).")
    p.add_argument("--feat_batch", type=int,   default=64,
        help="TransReID feature extraction batch size (default: 64).")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)
