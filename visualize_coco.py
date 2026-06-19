import os
import json
import argparse
import cv2
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
from functools import partial

def visualize_single_image(img_info, annotations, image_dir, output_dir, img_map):
    """Visualizes a single image with its annotations."""
    filename = img_info['file_name']
    
    # Resolve image path
    img_path = img_map.get(filename)
    if not img_path or not os.path.exists(img_path):
        # Fallback to direct join if not found in map
        img_path = os.path.join(image_dir, filename)
        if not os.path.exists(img_path):
            return False

    # Load image
    img = cv2.imread(img_path)
    if img is None:
        return False

    # Draw annotations
    for ann in annotations:
        bbox = ann['bbox'] # [x, y, w, h]
        x, y, w, h = map(int, bbox)
        
        # Draw thin border (thickness=1 or 2)
        # Using a bright color (e.g., Green or Cyan) for visibility
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 1)

    # Save to output directory
    # Maintain subfolder structure if filename contains it, otherwise flat
    out_path = os.path.join(output_dir, filename)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, img)
    return True

def main():
    parser = argparse.ArgumentParser(description="Visualize COCO JSON detections on images.")
    parser.add_argument("--json-path",   required=True,             help="Path to COCO JSON file")
    parser.add_argument("--image-dir",   required=True,             help="Root directory of images")
    parser.add_argument("--output-dir",  default="visualizations",  help="Directory to save output")
    parser.add_argument("--workers",     type=int, default=8,       help="Number of parallel workers")
    args = parser.parse_args()

    # 1. Load COCO Data
    print(f"Loading annotations from {args.json_path}...")
    with open(args.json_path, 'r') as f:
        coco = json.load(f)

    images = coco['images']
    annotations = coco['annotations']
    
    # 2. Group annotations by image_id
    print("Grouping annotations...")
    ann_by_img = {}
    for ann in annotations:
        img_id = ann['image_id']
        if img_id not in ann_by_img:
            ann_by_img[img_id] = []
        ann_by_img[img_id].append(ann)

    # 3. Build image file map (handles subfolders like cam_*)
    print(f"Indexing images in {args.image_dir}...")
    img_map = {}
    for root, dirs, files in os.walk(args.image_dir):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                # Store full path for each basename
                # Note: If duplicate basenames exist in different folders, the last one wins.
                # In most cases, filenames are unique timestamps.
                img_map[f] = os.path.join(root, f)

    os.makedirs(args.output_dir, exist_ok=True)

    # 4. Multiprocessing Visualization
    print(f"Processing {len(images)} images with {args.workers} workers...")
    
    # Prepare arguments for Pool
    worker_args = []
    for img_info in images:
        img_id = img_info['id']
        img_anns = ann_by_img.get(img_id, [])
        worker_args.append((img_info, img_anns, args.image_dir, args.output_dir, img_map))

    # Use Pool to process in parallel
    process_func = partial(visualize_single_image_wrapper)
    
    success_count = 0
    with Pool(processes=args.workers) as pool:
        # Using imap_unordered for better progress bar updates
        for result in tqdm(pool.imap_unordered(process_func, worker_args), total=len(worker_args), desc="Visualizing"):
            if result:
                success_count += 1

    print(f"\n✓ Done!")
    print(f"  Total images processed: {success_count}/{len(images)}")
    print(f"  Visualizations saved to → {args.output_dir}")

def visualize_single_image_wrapper(args):
    """Unpacks arguments for the worker function."""
    return visualize_single_image(*args)

if __name__ == "__main__":
    main()
