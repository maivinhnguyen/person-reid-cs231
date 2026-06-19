"""
detect_and_retrieve.py
======================
Full pipeline: YOLO person detection → CLIP-ReID feature extraction → ReID retrieval
on the CUHK-SYSU val set.

Usage
-----
    cd /workingspace_aiclub/WorkingSpace/Personal/nguyenmv/NoLeMaiBel/DoAnCV
    python detect_and_retrieve.py

Outputs (written to ./output/):
    detections.json       – raw YOLO boxes per image
    gallery_feats.npz     – feature vectors for all gallery crops
    results.json          – ranked retrieval for each query
    vis/                  – optional visualisation images
"""

import os, sys, json, glob, argparse
import numpy as np
from pathlib import Path
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms as T

# ── paths (edit if needed) ───────────────────────────────────────────────────
BASE_DIR      = Path("/workingspace_aiclub/WorkingSpace/Personal/nguyenmv/NoLeMaiBel/DoAnCV")
YOLO_WEIGHTS  = BASE_DIR / "yolo_detect/runs/detect/yolo11m_cuhk_sysu/weights/best.pt"
REID_WEIGHTS  = BASE_DIR / "CLIP-ReID/Market1501_clipreid_RN50_120.pth"
CLIPREID_DIR  = BASE_DIR / "CLIP-ReID"
VAL_IMG_DIR   = BASE_DIR / "cuhk_sysu/yolo/images/val"
OUTPUT_DIR    = BASE_DIR / "output"
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

# ReID config choices (must match the pretrained checkpoint)
REID_CONFIG   = CLIPREID_DIR / "configs/person/cnn_clipreid.yml"

# ── detection params ─────────────────────────────────────────────────────────
YOLO_CONF     = 0.25
YOLO_IOU      = 0.45
YOLO_IMGSZ    = 640

# ── ReID params ──────────────────────────────────────────────────────────────
REID_IMG_H    = 256
REID_IMG_W    = 128
REID_BATCH    = 32        # reduce if OOM

# ─────────────────────────────────────────────────────────────────────────────

def build_reid_transform():
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    return T.Compose([
        T.Resize((REID_IMG_H, REID_IMG_W)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])


def load_reid_model():
    """Load CNN-CLIP-ReID (RN50) model from checkpoint."""
    sys.path.insert(0, str(CLIPREID_DIR))
    from config.defaults import _C
    from model.make_model_clipreid import make_model

    # Build config manually — skip merge_from_file because the yml has
    # 'DATASETS:' as an empty (null) block which causes a type mismatch
    # against the CfgNode defined in defaults.py.
    cfg = _C.clone()
    cfg.defrost()
    cfg.MODEL.NAME          = 'RN50'
    cfg.MODEL.PRETRAIN_CHOICE = 'imagenet'
    cfg.MODEL.METRIC_LOSS_TYPE = 'triplet'
    cfg.MODEL.IF_LABELSMOOTH = 'on'
    cfg.MODEL.IF_WITH_CENTER = 'no'
    cfg.MODEL.NECK          = 'bnneck'
    cfg.MODEL.COS_LAYER     = False
    cfg.MODEL.SIE_CAMERA    = False
    cfg.MODEL.SIE_VIEW      = False
    cfg.MODEL.STRIDE_SIZE   = [16, 16]
    cfg.INPUT.SIZE_TRAIN    = [256, 128]
    cfg.INPUT.SIZE_TEST     = [256, 128]
    cfg.INPUT.PIXEL_MEAN    = [0.485, 0.456, 0.406]
    cfg.INPUT.PIXEL_STD     = [0.229, 0.224, 0.225]
    cfg.TEST.NECK_FEAT      = 'before'   # return raw features (pre-BN)
    cfg.TEST.FEAT_NORM      = 'yes'
    cfg.MODEL.DEVICE_ID     = '0'
    cfg.OUTPUT_DIR          = str(OUTPUT_DIR / "reid_log")
    cfg.freeze()

    # Market-1501 checkpoint was trained with 751 IDs, 6 cameras
    num_classes = 751
    camera_num  = 6
    view_num    = 1

    model = make_model(cfg, num_class=num_classes,
                       camera_num=camera_num, view_num=view_num)
    model.load_param(str(REID_WEIGHTS))
    model.eval()
    model.to(DEVICE)
    print(f"[ReID] Loaded model from {REID_WEIGHTS}")
    return model, cfg


@torch.no_grad()
def extract_features(model, crops, transform, batch_size=32):
    """Return L2-normalised feature vectors for a list of PIL Images.

    We call model(x, get_image=True) to get CLIP visual projection features
    (1024-d for RN50) – these are the same features used for retrieval in
    the official CLIP-ReID test pipeline.
    """
    feats = []
    for start in range(0, len(crops), batch_size):
        batch_imgs = crops[start : start + batch_size]
        tensors = torch.stack([transform(img) for img in batch_imgs]).to(DEVICE)
        feat = model(tensors, get_image=True)   # (B, 1024) for RN50
        feat = F.normalize(feat, dim=1)
        feats.append(feat.cpu())
    return torch.cat(feats, dim=0) if feats else torch.zeros(0)


def run_yolo_detection(val_img_dir, output_dir):
    """Run YOLO on all val images; return dict {img_stem: [boxes_xyxy]}."""
    from ultralytics import YOLO
    model = YOLO(str(YOLO_WEIGHTS))
    print(f"[YOLO] Running detection on {val_img_dir}…")

    det_dict = {}
    # Passing the whole folder and using internal batching for "normal" inference
    results = model.predict(
        source=str(val_img_dir),
        conf=YOLO_CONF,
        iou=YOLO_IOU,
        imgsz=YOLO_IMGSZ,
        device=DEVICE,
        verbose=True, # Show standard YOLO progress bar
        batch=16      # batched inference
    )
    for r in results:
        stem = Path(r.path).stem
        boxes = []
        if r.boxes is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy().tolist()
            confs = r.boxes.conf.cpu().numpy().tolist()
            for box, conf in zip(xyxy, confs):
                boxes.append({
                    "xyxy": [round(v, 1) for v in box],
                    "conf": round(conf, 4),
                })
        det_dict[stem] = boxes

    det_path = output_dir / "detections.json"
    with open(det_path, "w") as f:
        json.dump(det_dict, f)
    print(f"[YOLO] Detections saved → {det_path}")
    return det_dict


def crop_persons(image_path, boxes_xyxy, margin=0.05):
    """Crop detected person regions from an image."""
    img = Image.open(image_path).convert("RGB")
    W, H = img.size
    crops = []
    for box in boxes_xyxy:
        x1, y1, x2, y2 = box
        # optional small margin
        dw = (x2 - x1) * margin
        dh = (y2 - y1) * margin
        x1 = max(0,  int(x1 - dw))
        y1 = max(0,  int(y1 - dh))
        x2 = min(W, int(x2 + dw))
        y2 = min(H, int(y2 + dh))
        if x2 > x1 and y2 > y1:
            crops.append(img.crop((x1, y1, x2, y2)))
    return crops


def build_gallery(det_dict, val_img_dir, model, transform):
    """
    Build a gallery of (img_stem, box_idx, feature) for every detected person.
    Returns:
        gallery_feats  – (N, D) torch tensor
        gallery_meta   – list of {"img": stem, "box_idx": i, "box": xyxy}
    """
    gallery_feats = []
    gallery_meta  = []

    print("[Gallery] Cropping and extracting features…")
    for stem, boxes in det_dict.items():
        if not boxes:
            continue
        img_path = val_img_dir / f"{stem}.jpg"
        xyxy_list = [b["xyxy"] for b in boxes]
        crops = crop_persons(img_path, xyxy_list)
        if not crops:
            continue
        feats = extract_features(model, crops, transform, REID_BATCH)
        for i, (box, feat) in enumerate(zip(boxes, feats)):
            gallery_meta.append({"img": stem, "box_idx": i, "box": box["xyxy"]})
            gallery_feats.append(feat)

    if gallery_feats:
        gallery_feats = torch.stack(gallery_feats)   # (N, D)
    else:
        gallery_feats = torch.zeros(0)
    print(f"[Gallery] {len(gallery_meta)} person crops indexed.")
    return gallery_feats, gallery_meta


def retrieve(query_feat, gallery_feats, top_k=10):
    """Cosine-similarity retrieval. Returns sorted indices (best first)."""
    sims = (gallery_feats @ query_feat.unsqueeze(1)).squeeze(1)  # (N,)
    ranked = torch.argsort(sims, descending=True)[:top_k]
    return ranked.tolist(), sims[ranked].tolist()


# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="YOLO + CLIP-ReID pipeline on CUHK-SYSU val")
    parser.add_argument("--query_img",  type=str, default=None,
                        help="Optional: stem name of a specific query image (e.g. s101)")
    parser.add_argument("--query_box",  type=float, nargs=4, default=None,
                        metavar=("X1","Y1","X2","Y2"),
                        help="Optional: bounding box for the query person in --query_img")
    parser.add_argument("--top_k",      type=int, default=10)
    parser.add_argument("--skip_det",   action="store_true",
                        help="Skip detection (reuse existing detections.json)")
    parser.add_argument("--visualise",  action="store_true",
                        help="Save visualisation images for top retrievals")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "reid_log").mkdir(exist_ok=True)

    # ── 1. YOLO detection ────────────────────────────────────────────────────
    det_path = OUTPUT_DIR / "detections.json"
    if args.skip_det and det_path.exists():
        with open(det_path) as f:
            det_dict = json.load(f)
        print(f"[YOLO] Loaded existing detections from {det_path} ({len(det_dict)} images)")
    else:
        det_dict = run_yolo_detection(VAL_IMG_DIR, OUTPUT_DIR)

    # ── 2. Load ReID model ───────────────────────────────────────────────────
    reid_model, reid_cfg = load_reid_model()
    transform = build_reid_transform()

    # ── 3. Build gallery ─────────────────────────────────────────────────────
    npz_path = OUTPUT_DIR / "gallery_feats.npz"
    if args.skip_det and npz_path.exists():
        data = np.load(npz_path, allow_pickle=True)
        gallery_feats = torch.tensor(data["feats"])
        gallery_meta  = data["meta"].tolist()
        print(f"[Gallery] Loaded {len(gallery_meta)} cached gallery features.")
    else:
        gallery_feats, gallery_meta = build_gallery(
            det_dict, VAL_IMG_DIR, reid_model, transform)
        np.savez(npz_path,
                 feats=gallery_feats.numpy(),
                 meta=np.array(gallery_meta, dtype=object))
        print(f"[Gallery] Features saved → {npz_path}")

    if gallery_feats.numel() == 0:
        print("[ERROR] No gallery features. Check detections.")
        return

    # ── 4. Retrieval ─────────────────────────────────────────────────────────
    results_list = []

    if args.query_img is not None:
        # ── Custom query ─────────────────────────────────────────────────────
        q_img_path = VAL_IMG_DIR / f"{args.query_img}.jpg"
        if args.query_box:
            q_crops = crop_persons(q_img_path, [args.query_box])
        else:
            # If no box given, use the first detected box in that image
            q_boxes = [b["xyxy"] for b in det_dict.get(args.query_img, [])]
            if not q_boxes:
                print(f"[ERROR] No detections in {args.query_img}. "
                      f"Provide --query_box or choose another image.")
                return
            print(f"[Query] Using detected box {q_boxes[0]} as query.")
            q_crops = crop_persons(q_img_path, [q_boxes[0]])

        if not q_crops:
            print("[ERROR] Could not crop query person.")
            return
        q_feat = extract_features(reid_model, q_crops, transform).squeeze(0)
        ranked_idx, ranked_scores = retrieve(q_feat, gallery_feats, top_k=args.top_k)
        result = {
            "query": args.query_img,
            "query_box": args.query_box or det_dict.get(args.query_img, [{}])[0].get("xyxy"),
            "top_k": [
                {**gallery_meta[i], "score": round(s, 4)}
                for i, s in zip(ranked_idx, ranked_scores)
            ],
        }
        results_list.append(result)
        print(f"\n[Result] Top-{args.top_k} for query {args.query_img}:")
        for rank, entry in enumerate(result["top_k"], 1):
            print(f"  #{rank:2d}  img={entry['img']}  box={entry['box']}  score={entry['score']:.4f}")

        if args.visualise:
            save_visualisation(result, VAL_IMG_DIR, OUTPUT_DIR / "vis")
    else:
        # ── Use ALL gallery images as self-queries (demo mode) ──────────────
        # Pick a small random subset to demonstrate retrieval
        n_demo = min(5, len(gallery_meta))
        import random
        random.seed(42)
        query_indices = random.sample(range(len(gallery_meta)), n_demo)
        print(f"\n[Demo] Running retrieval for {n_demo} random gallery persons…")
        for qi in query_indices:
            q_meta = gallery_meta[qi]
            q_feat = gallery_feats[qi]
            ranked_idx, ranked_scores = retrieve(q_feat, gallery_feats, top_k=args.top_k + 1)
            # exclude self (same image + box)
            filtered = [(i, s) for i, s in zip(ranked_idx, ranked_scores)
                        if not (gallery_meta[i]["img"] == q_meta["img"] and
                                gallery_meta[i]["box_idx"] == q_meta["box_idx"])]
            filtered = filtered[:args.top_k]
            result = {
                "query": q_meta["img"],
                "query_box": q_meta["box"],
                "top_k": [
                    {**gallery_meta[i], "score": round(s, 4)}
                    for i, s in filtered
                ],
            }
            results_list.append(result)
            print(f"  Query {q_meta['img']} → "
                  f"Top-1: img={result['top_k'][0]['img']}  score={result['top_k'][0]['score']:.4f}")

        if args.visualise:
            for res in results_list:
                save_visualisation(res, VAL_IMG_DIR, OUTPUT_DIR / "vis")

    # ── 5. Save results ───────────────────────────────────────────────────────
    res_path = OUTPUT_DIR / "results.json"
    with open(res_path, "w") as f:
        json.dump(results_list, f, indent=2)
    print(f"\n[Done] Results saved → {res_path}")


# ─────────────────────────────────────────────────────────────────────────────

def save_visualisation(result, val_img_dir, vis_dir):
    """Draw query + top retrieved results side-by-side."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    vis_dir.mkdir(parents=True, exist_ok=True)

    q_img_path = val_img_dir / f"{result['query']}.jpg"
    q_img = Image.open(q_img_path).convert("RGB")
    q_box = result["query_box"]

    top_k = result["top_k"][:5]
    n_cols = 1 + len(top_k)
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 5))

    def draw_img_box(ax, img, box, title):
        ax.imshow(img)
        if box:
            x1, y1, x2, y2 = box
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                      linewidth=2, edgecolor="lime", facecolor="none")
            ax.add_patch(rect)
        ax.set_title(title, fontsize=8)
        ax.axis("off")

    draw_img_box(axes[0], q_img, q_box, f"Query\n{result['query']}")

    for ax, entry in zip(axes[1:], top_k):
        r_img = Image.open(val_img_dir / f"{entry['img']}.jpg").convert("RGB")
        draw_img_box(ax, r_img, entry["box"], f"#{entry.get('rank','')} {entry['img']}\nscore={entry['score']:.3f}")

    plt.tight_layout()
    fname = vis_dir / f"query_{result['query']}.png"
    plt.savefig(fname, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"[Vis] Saved → {fname}")


if __name__ == "__main__":
    main()
