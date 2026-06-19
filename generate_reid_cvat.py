#!/usr/bin/env python3
"""
generate_reid_cvat.py
======================
Generate a Market1501-style ReID training dataset from CVAT COCO annotations.
Only annotations with the "identity_id" attribute are used for training.

Usage:
    python generate_reid_cvat.py \
        --annotations dataset_cvat/day1/annotations/cvat.json \
        --img_dir     dataset_cvat/day1 \
        --output      reid_dataset_cvat \
        [--expand     1.15] \
        [--min_area   400] \
        [--blur_thr   50.0]
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path
from tqdm import tqdm
import cv2
import numpy as np

def xywh_to_xyxy(bbox):
    """[x, y, w, h] -> [x1, y1, x2, y2]"""
    x, y, w, h = bbox
    return [float(x), float(y), float(x + w), float(y + h)]

def expand_box(box, scale=1.15, img_w=None, img_h=None):
    """Expand box symmetrically by scale factor."""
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

def is_blurry(crop, threshold=50.0):
    if crop is None or crop.size == 0:
        return True
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold

def get_cam_id(filename):
    """Extract camera ID from filename (e.g. cam0 -> 1)."""
    match = re.search(r'cam(\d+)', filename)
    if match:
        return int(match.group(1)) + 1
    return 1

def main(args):
    out_dir = Path(args.output) / "bounding_box_train"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading annotations from {args.annotations}...")
    with open(args.annotations, 'r') as f:
        data = json.load(f)

    # Map images by ID
    images = {img['id']: img for img in data['images']}
    
    # Identify unique identities and create mapping
    identity_map = {} # string -> numeric ID
    next_id = 1

    # Filter annotations with identity_id
    valid_anns = []
    for ann in data['annotations']:
        attrs = ann.get('attributes', {})
        ident = attrs.get('identity_id')
        if ident and str(ident).strip():
            valid_anns.append(ann)
            if ident not in identity_map:
                identity_map[ident] = next_id
                next_id += 1

    print(f"Found {len(valid_anns)} annotations with identity_id.")
    print(f"Total unique identities: {len(identity_map)}")

    # Save identity mapping for reference
    with open(Path(args.output) / "id_mapping.json", 'w') as f:
        json.dump(identity_map, f, indent=4)

    stats = {
        "saved": 0,
        "discard_area": 0,
        "discard_blurry": 0,
        "discard_ratio": 0,
    }

    # Process annotations
    for ann in tqdm(valid_anns, desc="Processing crops"):
        img_info = images.get(ann['image_id'])
        if not img_info:
            continue

        img_path = Path(args.img_dir) / img_info['file_name']
        if not img_path.exists():
            continue

        # Load image (cached or on demand)
        # For simplicity we load each time, but we could group by image
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h_img, w_img = img.shape[:2]

        bbox = ann['bbox'] # [x, y, w, h]
        xyxy = xywh_to_xyxy(bbox)
        
        # Area check
        if (bbox[2] * bbox[3]) < args.min_area:
            stats["discard_area"] += 1
            continue

        # Ratio check
        ratio = max(bbox[2]/bbox[3], bbox[3]/bbox[2]) if bbox[2]>0 and bbox[3]>0 else 99
        if ratio > args.max_ratio:
            stats["discard_ratio"] += 1
            continue

        # Expand and crop
        ebox = expand_box(xyxy, args.expand, img_w=w_img, img_h=h_img)
        ex1, ey1, ex2, ey2 = [int(round(v)) for v in ebox]
        crop = img[ey1:ey2, ex1:ex2]

        if is_blurry(crop, args.blur_thr):
            stats["discard_blurry"] += 1
            continue

        # Prepare Market-1501 filename
        # Format: [pid:04d]_c[cam]s1_[timestamp]_[ann_id:06d].jpg
        pid = identity_map[ann['attributes']['identity_id']]
        cam = get_cam_id(img_info['file_name'])
        
        # Use filename stem as timestamp/identifier
        timestamp = Path(img_info['file_name']).stem
        # Ensure timestamp is safe for filename parts
        timestamp = timestamp.replace(" ", "_")
        
        fname = f"{pid:04d}_c{cam}s1_{timestamp}_{ann['id']:06d}.jpg"
        cv2.imwrite(str(out_dir / fname), crop)
        stats["saved"] += 1

    print("\n--- Statistics ---")
    print(f"Saved crops:      {stats['saved']}")
    print(f"Discarded (area):  {stats['discard_area']}")
    print(f"Discarded (blur):  {stats['discard_blurry']}")
    print(f"Discarded (ratio): {stats['discard_ratio']}")
    print(f"Output directory: {args.output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--img_dir", required=True, help="Base directory for images")
    parser.add_argument("--output", required=True)
    parser.add_argument("--expand", type=float, default=1.15)
    parser.add_argument("--min_area", type=float, default=400.0)
    parser.add_argument("--max_ratio", type=float, default=4.0)
    parser.add_argument("--blur_thr", type=float, default=50.0)
    args = parser.parse_args()
    main(args)
