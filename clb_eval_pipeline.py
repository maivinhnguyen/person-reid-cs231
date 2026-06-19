"""
clb_eval_pipeline.py
====================
Person-search evaluation pipeline on the pstr_dataset_only_clb test split.
Adapted from prw_eval_pipeline.py — same PSTR eval protocol.

Steps:
  1  YOLO detection on all test frames (cached)
  2  Build gallery: ALL confident detections across test frames
  3  Build queries: every labeled GT annotation in test.json (person_id > 0)
  4  TransReID feature extraction for queries + gallery
  5  mAP + CMC@{1,5,10} using PSTR person-search protocol

Evaluation protocol (identical to prw_eval_pipeline.py):
  - Query source frame excluded entirely from gallery
  - count_gt = positive frames (excluding query frame)
  - IoU threshold adaptive: min(0.5, (w*h)/((w+10)*(h+10)))
  - AP = Σ(precision at each TP) / count_gt   (= sklearn_ap × recall_rate)
  - CMC@k = 1 if first TP within top-k

Usage:
    python3 clb_eval_pipeline.py \\
        --dataset        pstr_dataset_only_clb \\
        --yolo           runs/detect/yolo11m_day1_finetune-2/weights/last.pt \\
        --reid_config    TransReID/configs/clb/vit_transreid_clb.yml \\
        --reid_weights   TransReID/logs/clb_finetune/transformer_10.pth \\
        --num_classes    33 \\
        --output         clb_eval_results \\
        --device         cuda:0
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

# ── TransReID imports ─────────────────────────────────────────────────────────
_TRANSREID_DIR = Path(__file__).parent / "TransReID"
sys.path.insert(0, str(_TRANSREID_DIR))
from config import cfg
from model import make_model


# ══════════════════════════════════════════════════════════════════════════════
# Geometry helpers  (identical to prw_eval_pipeline.py)
# ══════════════════════════════════════════════════════════════════════════════

def compute_iou(a, b):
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


def cam_from_filename(fname: str) -> int:
    """Try to extract camera ID from filename. Falls back to 1."""
    m = re.search(r"[cC](\d+)", Path(fname).stem)
    return int(m.group(1)) if m else 1


# ══════════════════════════════════════════════════════════════════════════════
# CLB data loading  (COCO-format JSON)
# ══════════════════════════════════════════════════════════════════════════════

def load_coco_annotations(ann_path: Path):
    """
    Load a COCO-format annotation file.
    Returns:
      images  : list of image dicts  {'id', 'file_name', ...}
      test_gt : dict  filename_stem → [{'pid': int, 'box': [x1,y1,x2,y2]}]
      queries : list of {'pid', 'box', 'stem', 'cam', 'file_name'}
                one entry per labeled annotation (person_id > 0)
    """
    with open(ann_path) as f:
        data = json.load(f)

    # id → file_name mapping
    id_to_img = {img["id"]: img for img in data["images"]}

    # Build test_gt and queries simultaneously
    test_gt = {}
    queries = []

    for ann in data["annotations"]:
        pid = ann.get("person_id", 0)
        if pid <= 0:
            continue   # unlabelled / crowd — ignore for both query and GT

        img_info  = id_to_img[ann["image_id"]]
        file_name = img_info["file_name"]          # may include subdir, e.g. "test/xxx.jpg"
        stem      = Path(file_name).stem           # just the filename without extension
        box_xyxy  = xywh_to_xyxy(ann["bbox"])

        # Add to test_gt
        test_gt.setdefault(stem, []).append({"pid": pid, "box": box_xyxy})

        # Each annotation becomes a query
        queries.append({
            "pid":       pid,
            "box":       box_xyxy,
            "stem":      stem,
            "file_name": file_name,
            "cam":       cam_from_filename(file_name),
        })

    return data["images"], test_gt, queries


# ══════════════════════════════════════════════════════════════════════════════
# Step 1: YOLO detection
# ══════════════════════════════════════════════════════════════════════════════

def detect_test_frames(yolo_model, img_dir: Path, stems,
                       cache_path: Path, conf=0.3, imgsz=640,
                       batch=16, device="0"):
    detections = {}
    if cache_path.exists():
        with open(cache_path) as f:
            detections = json.load(f)
        print(f"[det] Loaded {len(detections)} cached frames.")

    todo = [s for s in stems if s not in detections]
    if not todo:
        print("[det] All frames already detected.")
        return detections

    print(f"[det] Running YOLO on {len(todo)} frames …")

    for start in tqdm(range(0, len(todo), batch), unit="batch", desc="  YOLO"):
        chunk = todo[start : start + batch]
        # Try both direct path and with .jpg extension
        paths = []
        for s in chunk:
            for ext in [".jpg", ".png", ".jpeg"]:
                p = img_dir / (s + ext)
                if p.exists():
                    paths.append(str(p))
                    break

        if not paths:
            continue

        results = yolo_model(paths, conf=conf, imgsz=imgsz,
                             device=device, verbose=False)

        for path, res in zip(paths, results):
            stem  = Path(path).stem
            boxes = []
            if res.boxes is not None:
                for box in res.boxes:
                    if int(box.cls.item()) == 0:   # person only
                        boxes.append({
                            "xyxy": [round(v, 1) for v in box.xyxy[0].tolist()],
                            "conf": round(float(box.conf.item()), 4),
                        })
            detections[stem] = boxes

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(detections, f)
    print(f"[det] Saved → {cache_path}")
    return detections


# ══════════════════════════════════════════════════════════════════════════════
# Step 2: Build gallery (all detections, no GT filter)
# ══════════════════════════════════════════════════════════════════════════════

def build_gallery(detections, img_dir: Path, conf_thr=0.3, expand=1.1):
    gallery = []
    for stem in tqdm(sorted(detections.keys()), desc="  Gallery", unit="frame"):
        dets = [d for d in detections[stem] if d["conf"] >= conf_thr]
        if not dets:
            continue
        img_path = None
        for ext in [".jpg", ".png", ".jpeg"]:
            p = img_dir / (stem + ext)
            if p.exists():
                img_path = p
                break
        if img_path is None:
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
                    "cam":      cam_from_filename(stem),
                })
    print(f"  Gallery items: {len(gallery)}")
    return gallery


# ══════════════════════════════════════════════════════════════════════════════
# Step 3: Build query crops from GT annotations
# ══════════════════════════════════════════════════════════════════════════════

def build_query_crops(queries, img_dir: Path, expand=1.1):
    result  = []
    missing = 0
    for q in tqdm(queries, desc="  Queries", unit="q"):
        stem = q["stem"]
        img_path = None
        for ext in [".jpg", ".png", ".jpeg"]:
            p = img_dir / (stem + ext)
            if p.exists():
                img_path = p
                break
        if img_path is None:
            missing += 1
            continue
        image = cv2.imread(str(img_path))
        if image is None:
            missing += 1
            continue
        crop = safe_crop(image, q["box"], expand=expand)
        if crop is not None and crop.size > 0:
            result.append({
                "crop_bgr": crop,
                "pid":      q["pid"],
                "cam":      q["cam"],
                "stem":     q["stem"],
                "box":      q["box"],
            })
    print(f"  Queries loaded: {len(result)}  (missing: {missing})")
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
    cfg.merge_from_file(str(config_file))
    cfg.defrost()
    cfg.MODEL.PRETRAIN_CHOICE = "self"
    cfg.freeze()

    model = make_model(cfg, num_class=num_classes, camera_num=1, view_num=1)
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
    if not crops_bgr:
        return np.zeros((0, 768), dtype=np.float32)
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
# Step 5: Evaluation — PSTR person-search protocol
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_person_search(qf, query_items, gf, gallery_items, test_gt,
                           max_rank=10):
    """
    Identical protocol to prw_eval_pipeline.py / PSTR test_results_prw.py:
      - Entire query source frame excluded from gallery
      - count_gt = number of positive frames (excluding query frame)
      - IoU adaptive: min(0.5, (w*h)/((w+10)*(h+10)))
      - AP = Σ(precision at each TP) / count_gt
      - CMC@k = 1 if first TP in top-k
    """
    num_q    = qf.shape[0]
    dist_mat = 2.0 - 2.0 * (qf @ gf.T)

    # pid → {stem → [gt_boxes]}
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
        q_stem = query["stem"]

        positive_frames = pid_to_frames.get(q_pid, {})
        count_gt = sum(1 for s in positive_frames if s != q_stem)
        if count_gt == 0:
            continue
        valid_q += 1

        order          = np.argsort(dist_mat[q_idx])
        ranked_gallery = [gallery_items[i] for i in order]

        matched_per_frame = {}
        count_tp     = 0
        ap           = 0.0
        first_hit    = -1
        visible_rank = 0

        for g_item in ranked_gallery:
            stem    = g_item["stem"]
            det_box = g_item["box"]

            if stem == q_stem:
                continue   # exclude entire query source frame

            visible_rank += 1

            is_tp = False
            if stem in positive_frames:
                gt_boxes = positive_frames[stem]
                matched  = matched_per_frame.setdefault(stem, set())
                for gi, gt_box in enumerate(gt_boxes):
                    if gi in matched:
                        continue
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
                    first_hit = visible_rank - 1

        all_AP.append(ap / count_gt)
        if first_hit >= 0:
            all_cmc[first_hit:] += 1

    mAP = float(np.mean(all_AP)) if all_AP else 0.0
    cmc = all_cmc / valid_q if valid_q else all_cmc
    print(f"  Valid queries: {valid_q} / {num_q}")
    return mAP, cmc


# ══════════════════════════════════════════════════════════════════════════════
# Step 6: Visualization
# ══════════════════════════════════════════════════════════════════════════════

def visualize_retrieval(qf, query_items, gf, gallery_items, test_gt, out_dir,
                        top_k=5, num_visualize=10):
    vis_dir = Path(out_dir) / "visualizations"
    vis_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n─── Step 6: Visualizing {num_visualize} random queries ──────────")

    # Pick random indices from queries that have at least one match in gallery
    # (to make visualization interesting)
    dist_mat = 2.0 - 2.0 * (qf @ gf.T)
    indices = np.random.choice(len(query_items), size=min(num_visualize * 2, len(query_items)), replace=False)
    
    selected_indices = []
    for idx in indices:
        q_pid = query_items[idx]["pid"]
        q_stem = query_items[idx]["stem"]
        if any(stem != q_stem and q_pid in [ann["pid"] for ann in test_gt.get(stem, [])] 
               for stem in test_gt):
            selected_indices.append(idx)
            if len(selected_indices) >= num_visualize:
                break
    
    if not selected_indices:
        selected_indices = indices[:num_visualize]

    for q_idx in selected_indices:
        query = query_items[q_idx]
        q_pid = query["pid"]
        q_stem = query["stem"]
        
        # Rank gallery
        dist = dist_mat[q_idx]
        order = np.argsort(dist)
        
        # Prepare montage
        # Query on the left, top_k on the right
        q_crop = cv2.resize(query["crop_bgr"], (128, 256))
        # Add blue border to query
        q_crop = cv2.copyMakeBorder(q_crop, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=[255, 0, 0])
        cv2.putText(q_crop, f"ID:{q_pid}", (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        results_crops = []
        visible_rank = 0
        positive_frames = {}
        for stem, anns in test_gt.items():
            for ann in anns:
                if ann["pid"] == q_pid:
                    positive_frames.setdefault(stem, []).append(ann["box"])

        matched_per_frame = {}
        
        for g_idx in order:
            g_item = gallery_items[g_idx]
            stem = g_item["stem"]
            if stem == q_stem: continue
            
            visible_rank += 1
            if visible_rank > top_k: break
            
            g_crop = cv2.resize(g_item["crop_bgr"], (128, 256))
            
            # Check if TP
            is_tp = False
            if stem in positive_frames:
                gt_boxes = positive_frames[stem]
                matched = matched_per_frame.setdefault(stem, set())
                for gi, gt_box in enumerate(gt_boxes):
                    if gi in matched: continue
                    x1, y1, x2, y2 = gt_box
                    w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
                    iou_thresh = min(0.5, (w * h) / ((w + 10) * (h + 10)))
                    if compute_iou(g_item["box"], gt_box) >= iou_thresh:
                        matched.add(gi)
                        is_tp = True
                        break
            
            # Border: Green for TP, Red for FP
            color = (0, 255, 0) if is_tp else (0, 0, 255)
            g_crop = cv2.copyMakeBorder(g_crop, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=color)
            cv2.putText(g_crop, f"d:{dist[g_idx]:.2f}", (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            results_crops.append(g_crop)

        # Combine
        montage = np.hstack([q_crop] + results_crops)
        save_path = vis_dir / f"query_{q_idx}_pid{q_pid}.jpg"
        cv2.imwrite(str(save_path), montage)

    print(f"  Visualizations saved to {vis_dir}")


# ══════════════════════════════════════════════════════════════════════════════
# Main pipeline
# ══════════════════════════════════════════════════════════════════════════════

def run(args):
    dataset_root = Path(args.dataset)
    img_dir      = dataset_root / "images" / "test"
    ann_path     = dataset_root / "annotations" / "test.json"
    out_dir      = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ── Load CLB test annotations ─────────────────────────────────────────────
    print("─── Loading CLB test annotations ────────────────────────────────")
    images, test_gt, queries = load_coco_annotations(ann_path)
    test_stems = [Path(img["file_name"]).stem for img in images]
    print(f"  Test frames   : {len(test_stems)}")
    print(f"  GT frames     : {len(test_gt)}")
    print(f"  Total queries : {len(queries)}")
    unique_pids = len(set(q["pid"] for q in queries))
    print(f"  Unique pids   : {unique_pids}\n")

    # ── Step 1: YOLO detection ────────────────────────────────────────────────
    print("─── Step 1: YOLO Detection ──────────────────────────────────────")
    det_cache  = out_dir / "detections_clb_test.json"
    yolo_model = YOLO(args.yolo)
    detections = detect_test_frames(
        yolo_model, img_dir, test_stems,
        cache_path=det_cache,
        conf=args.conf, imgsz=args.imgsz,
        batch=args.yolo_batch,
        device=str(device).replace("cuda:", ""),
    )
    del yolo_model
    torch.cuda.empty_cache()

    # ── Step 2: Build gallery ─────────────────────────────────────────────────
    print("\n─── Step 2: Building Gallery (all detections) ───────────────────")
    gallery_items = build_gallery(detections, img_dir,
                                  conf_thr=args.conf, expand=args.expand)
    if not gallery_items:
        print("❌ No gallery items — check conf threshold or detections.")
        return

    # ── Step 3: Query crops ───────────────────────────────────────────────────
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

    # ── Step 5: Evaluation ────────────────────────────────────────────────────
    print("\n─── Step 5: Evaluation (person-search protocol, adaptive IoU) ───")
    mAP, cmc = evaluate_person_search(
        qf, query_items, gf, gallery_items, test_gt,
        max_rank=10,
    )

    print("\n╔══════════════════════════════════════╗")
    print("║   CLB Person-Search Eval Results      ║")
    print("╠══════════════════════════════════════╣")
    print(f"║  mAP      : {mAP * 100:6.2f}%                  ║")
    for k in [1, 5, 10]:
        print(f"║  CMC@{k:<2}   : {cmc[k-1] * 100:6.2f}%                  ║")
    print("╚══════════════════════════════════════╝")

    results = {
        "protocol":       "person_search (adaptive IoU, same as PSTR)",
        "mAP":            round(float(mAP) * 100, 2),
        "CMC@1":          round(float(cmc[0]) * 100, 2),
        "CMC@5":          round(float(cmc[4]) * 100, 2),
        "CMC@10":         round(float(cmc[9]) * 100, 2),
        "num_queries":    int(len(query_items)),
        "num_gallery":    int(len(gallery_items)),
        "num_unique_pids": int(unique_pids),
        "reid_weights":   args.reid_weights,
    }
    results_path = out_dir / "eval_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved → {results_path}\n")

    # ── Step 6: Visualization ─────────────────────────────────────────────────
    if args.visualize:
        visualize_retrieval(qf, query_items, gf, gallery_items, test_gt, 
                            out_dir, top_k=5, num_visualize=args.num_vis)


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Person-search evaluation on pstr_dataset_only_clb test split."
    )
    p.add_argument("--dataset",     default="pstr_dataset_only_clb",
        help="Root of the CLB dataset (default: pstr_dataset_only_clb).")
    p.add_argument("--yolo",        required=True,
        help="YOLO weights (.pt).")
    p.add_argument("--reid_config", required=True,
        help="TransReID config .yml.")
    p.add_argument("--reid_weights",required=True,
        help="TransReID checkpoint (.pth).")
    p.add_argument("--num_classes", type=int, default=33,
        help="Number of training IDs the TransReID model was trained with (default: 33).")
    p.add_argument("--output",      default="clb_eval_results",
        help="Output directory.")
    p.add_argument("--device",      default="cuda:0")

    p.add_argument("--conf",       type=float, default=0.3)
    p.add_argument("--expand",     type=float, default=1.1)
    p.add_argument("--imgsz",      type=int,   default=640)
    p.add_argument("--yolo_batch", type=int,   default=16)
    p.add_argument("--feat_batch", type=int,   default=64)
    p.add_argument("--visualize",  action="store_true", help="Generate retrieval visualizations.")
    p.add_argument("--num_vis",    type=int,   default=10, help="Number of queries to visualize.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)
