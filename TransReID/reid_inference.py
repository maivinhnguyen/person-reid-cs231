"""
reid_folder_inference.py
========================
A version of reid_inference.py that processes a generic image folder.
It detects all persons, extracts ReID features, and visualizes retrieval 
results for a few random queries from the folder.

Usage:
    python reid_folder_inference.py \
        --input       /path/to/your/images \
        --config      configs/CUHK/vit_transreid_finetune.yml \
        --checkpoint  logs/cuhk_finetune/transformer_10.pth \
        --yolo        ../pipeline-baseline-bad/yolo_detect/runs/detect/yolo11m_cuhk_sysu/weights/best.pt \
        --output      reid_folder_results
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm

# Add current dir to path to import TransReID modules
sys.path.insert(0, str(Path(__file__).parent))
from config import cfg
from model import make_model

# ══════════════════════════════════════════════════════════════════════════════
# Utilities
# ══════════════════════════════════════════════════════════════════════════════

def safe_crop(img, box, expand=1.1):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    if expand != 1.:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        bw, bh = (x2 - x1) * expand, (y2 - y1) * expand
        x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
    x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(min(w, x2)), int(min(h, y2))
    return img[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else None

import re as _re
_CAM_PAT = _re.compile(r'cam(\d+)', _re.IGNORECASE)

def get_cam_id(path):
    """Parse camera index from filename (e.g. cam0 -> 0, cam1 -> 1). Returns -1 if not found."""
    m = _CAM_PAT.search(Path(path).stem)
    return int(m.group(1)) if m else -1

# ══════════════════════════════════════════════════════════════════════════════
# Model loading
# ══════════════════════════════════════════════════════════════════════════════

REID_TF = T.Compose([
    T.Resize((256, 128)),
    T.ToTensor(),
    T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

def load_transreid(config_file, checkpoint, num_classes, device):
    cfg.merge_from_file(config_file)
    cfg.defrost()
    cfg.MODEL.PRETRAIN_CHOICE = 'self'
    cfg.freeze()
    model = make_model(cfg, num_class=num_classes, camera_num=1, view_num=1)
    sd = torch.load(checkpoint, map_location='cpu')
    own = model.state_dict()
    loaded = sum(1 for k, v in sd.items()
                 if k.replace('module.', '') in own
                 and own[k.replace('module.', '')].shape == v.shape
                 and not own[k.replace('module.', '')].copy_(v) is None)
    model.load_state_dict(own)
    print(f"[TransReID] Loaded {loaded}/{len(sd)} params from {checkpoint}")
    return model.to(device).eval()

def extract_features(model, crops_bgr, device, batch=64):
    if not crops_bgr:
        return np.zeros((0,), dtype=np.float32)
    tensors = [REID_TF(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)))
               for c in crops_bgr]
    feats = []
    with torch.no_grad():
        for i in range(0, len(tensors), batch):
            b = torch.stack(tensors[i:i + batch]).to(device)
            z = torch.zeros(b.size(0), dtype=torch.long, device=device)
            f = model(b, cam_label=z, view_label=z)
            feats.append(F.normalize(f, dim=1).cpu().numpy())
    return np.concatenate(feats, 0).astype(np.float32)

# ══════════════════════════════════════════════════════════════════════════════
# Detection
# ══════════════════════════════════════════════════════════════════════════════

def batch_detect(yolo, img_paths, det_vis_dir=None, batch=32, conf=0.35, imgsz=640):
    cache = {}
    paths = list(img_paths)
    for i in tqdm(range(0, len(paths), batch), desc="  YOLO batches", unit="batch"):
        chunk = paths[i:i + batch]
        results = yolo([str(p) for p in chunk], conf=conf, imgsz=imgsz, verbose=False)
        for p, res in zip(chunk, results):
            # Save YOLO visualization if dir provided
            if det_vis_dir:
                annotated = res.plot()
                cv2.imwrite(str(det_vis_dir / Path(p).name), annotated)

            boxes = []
            if res.boxes is not None:
                for box in res.boxes:
                    if int(box.cls.item()) == 0: # person
                        boxes.append(box.xyxy[0].tolist())
            cache[str(p)] = boxes
    return cache

# ══════════════════════════════════════════════════════════════════════════════
# Visualisation
# ══════════════════════════════════════════════════════════════════════════════

CELL_H, CELL_W, BORDER = 192, 96, 4

def _cell(crop):
    if crop is None:
        return np.zeros((CELL_H, CELL_W, 3), np.uint8)
    return cv2.resize(crop, (CELL_W, CELL_H))

def make_strip(q_crop, q_info, ranked_crops, ranked_sims, top_k=10):
    n = min(top_k, len(ranked_crops))
    label_h = 22
    H = CELL_H + label_h + BORDER * 2
    W = (CELL_W + BORDER * 2) * (n + 1) + 12
    canvas = np.full((H, W, 3), 25, np.uint8)
    
    # Query
    qi = _cell(q_crop)
    cv2.rectangle(qi, (0, 0), (CELL_W - 1, CELL_H - 1), (255, 200, 0), BORDER)
    x = BORDER
    canvas[BORDER:BORDER + CELL_H, x:x + CELL_W] = qi
    cv2.putText(canvas, f"Query", (x, BORDER + CELL_H + 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    
    x += CELL_W + BORDER * 2 + 12
    for k, (gc, sim) in enumerate(zip(ranked_crops[:n], ranked_sims[:n])):
        gi = _cell(gc)
        # Use a neutral blue color for results since we don't have GT
        cv2.rectangle(gi, (0, 0), (CELL_W - 1, CELL_H - 1), (220, 150, 40), BORDER)
        canvas[BORDER:BORDER + CELL_H, x:x + CELL_W] = gi
        cv2.putText(canvas, f"#{k+1} {sim:.3f}", (x, BORDER + CELL_H + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, (200, 200, 200), 1)
        x += CELL_W + BORDER * 2
    return canvas

# ══════════════════════════════════════════════════════════════════════════════
# Main Logic
# ══════════════════════════════════════════════════════════════════════════════

def run(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output)
    vis_dir = out_dir / "vis"
    det_vis_dir = out_dir / "det"
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)
    det_vis_dir.mkdir(parents=True, exist_ok=True)

    # 1. Models
    print("\n[1/4] Loading Models …")
    reid = load_transreid(args.config, args.checkpoint, args.num_classes, device)
    from ultralytics import YOLO
    yolo = YOLO(args.yolo)

    # 2. Collect Images
    input_path = Path(args.input)
    if input_path.is_file():
        img_paths = [input_path]
    else:
        img_paths = sorted([p for p in input_path.rglob("*") if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".webp"]])
    
    if not img_paths:
        print(f"[Error] No images found in {args.input}")
        return
    print(f"  Found {len(img_paths)} images.")

    # 3. Detection & Cropping
    print("[2/4] Phase 1 — YOLO detection …")
    det_cache = batch_detect(yolo, img_paths, det_vis_dir=det_vis_dir, 
                             batch=args.yolo_batch, conf=args.conf)

    all_crops = []
    crop_metadata = [] # stores (img_path, box)

    print("[3/4] Phase 2 — Cropping and Feature Extraction …")
    for p in img_paths:
        boxes = det_cache.get(str(p), [])
        if not boxes: continue
        
        img_bgr = cv2.imread(str(p))
        if img_bgr is None: continue
        
        for box in boxes:
            crop = safe_crop(img_bgr, box, expand=1.1)
            if crop is not None:
                all_crops.append(crop)
                crop_metadata.append({"path": p, "box": box, "cam": get_cam_id(p)})

    if not all_crops:
        print("[Error] No persons detected in any images.")
        return
    print(f"  Extracted {len(all_crops)} person crops.")

    # Feature Extraction
    all_feats = extract_features(reid, all_crops, device, batch=args.reid_batch)

    # 4. Retrieval & Visualisation
    print("[4/4] Phase 3 — Retrieval & Visualisation …")
    
    # Similarity matrix (N x N)
    sim_matrix = all_feats @ all_feats.T
    
    # Pick some random indices to use as queries
    n_queries = min(args.n_vis, len(all_crops))
    query_indices = random.sample(range(len(all_crops)), n_queries)

    for i, q_idx in enumerate(tqdm(query_indices, desc="Visualizing")):
        q_feat = all_feats[q_idx]
        q_meta = crop_metadata[q_idx]
        q_crop = all_crops[q_idx]
        
        sims = sim_matrix[q_idx]
        q_cam = q_meta["cam"]
        # Sort indices by similarity descending
        order = np.argsort(-sims)
        
        # Exclude: (1) the exact same crop, (2) crops from the same camera as the query
        order = [
            idx for idx in order
            if idx != q_idx and crop_metadata[idx]["cam"] != q_cam
        ]
        
        top_indices = order[:args.top_k]
        ranked_crops = [all_crops[idx] for idx in top_indices]
        ranked_sims = [sims[idx] for idx in top_indices]
        
        strip = make_strip(q_crop, q_meta, ranked_crops, ranked_sims, args.top_k)
        
        q_stem = q_meta["path"].stem
        out_name = f"query_{i:03d}_{q_stem}.jpg"
        cv2.imwrite(str(vis_dir / out_name), strip)

    print(f"\n[Done] Results saved to {out_dir}")
    print(f"  Visualizations: {vis_dir} ({n_queries} strips)")

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input",       required=True, help="Path to image folder or single image")
    p.add_argument("--config",      default="configs/CUHK/vit_transreid_finetune.yml")
    p.add_argument("--checkpoint",  default="logs/cuhk_finetune/transformer_10.pth")
    p.add_argument("--yolo",        default="../pipeline-baseline-bad/yolo_detect/runs/detect/yolo11m_cuhk_sysu/weights/best.pt")
    p.add_argument("--output",      default="reid_folder_results")
    p.add_argument("--num_classes", type=int, default=6789)
    p.add_argument("--device",      default="cuda:0")
    p.add_argument("--top_k",       type=int, default=10)
    p.add_argument("--n_vis",       type=int, default=20, help="Number of random queries to visualize")
    p.add_argument("--conf",        type=float, default=0.35, help="YOLO confidence threshold")
    p.add_argument("--yolo_batch",  type=int, default=32)
    p.add_argument("--reid_batch",  type=int, default=64)
    p.add_argument("--seed",        type=int, default=42)
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    run(args)
