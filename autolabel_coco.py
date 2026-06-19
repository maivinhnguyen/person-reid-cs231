import os
import glob
import json
import argparse
import cv2
import numpy as np
from datetime import datetime
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser(description="SAM3 autolabeler → COCO JSON")
    parser.add_argument("--image-dir",     default="./images/cam_1",       help="Image folder")
    parser.add_argument("--output-json",   default="./coco_annotations.json", help="Output JSON")
    parser.add_argument("--checkpoint",    default="./coco_annotations_checkpoint.json", help="Checkpoint path")
    parser.add_argument("--conf",          type=float, default=0.6,         help="Confidence threshold")
    parser.add_argument("--all-cams",      action="store_true",             help="Process all cam_* subdirs")
    parser.add_argument("--test",          action="store_true",             help="Run on sample")
    parser.add_argument("--test-count",    type=int, default=5,             help="Sample size")
    parser.add_argument("--min-area",      type=int, default=400,           help="Minimum box area")
    args = parser.parse_args()

    # Update output JSON filename if it's the default
    if args.output_json == "./coco_annotations.json":
        if args.all_cams:
            dir_name = os.path.basename(os.path.abspath(args.image_dir))
            args.output_json = f"images_{dir_name}_all_cams.json" if dir_name else "images_all_cams.json"
        else:
            cam_name = os.path.basename(args.image_dir.rstrip("/"))
            args.output_json = f"images_{cam_name}.json"
    
    # Update checkpoint to match output name
    if args.checkpoint == "./coco_annotations_checkpoint.json":
        args.checkpoint = f"./{os.path.splitext(os.path.basename(args.output_json))[0]}_checkpoint.json"

    # 1. Collect Images
    if args.all_cams:
        image_paths = sorted(glob.glob(os.path.join(args.image_dir, "cam_*", "*.jpg")))
    else:
        image_paths = sorted(glob.glob(os.path.join(args.image_dir, "*.jpg")))

    # 2. Handle Resume/Checkpoint
    coco = {
        "info": {"description": "SAM3 autolabel", "date_created": datetime.now().isoformat()},
        "images": [], 
        "annotations": [], 
        "categories": [{"id": 1, "name": "human", "supercategory": "person"}]
    }
    done_files = set()
    next_ann_id = 1
    
    if not args.test and os.path.exists(args.checkpoint):
        try:
            with open(args.checkpoint, 'r') as f:
                checkpoint_data = json.load(f)
                coco["images"] = checkpoint_data.get("images", [])
                coco["annotations"] = checkpoint_data.get("annotations", [])
            done_files = {img["file_name"] for img in coco["images"]}
            next_ann_id = max((ann["id"] for ann in coco["annotations"]), default=0) + 1
            print(f"Resuming: {len(done_files)} images already labeled.")
        except Exception as e:
            print(f"Could not load checkpoint, starting fresh: {e}")

    todo = [p for p in image_paths if os.path.basename(p) not in done_files]
    
    if args.test:
        todo = todo[:args.test_count]
        print(f"TEST MODE: Processing {len(todo)} images. Visualizations will be saved to './visualizations_sam3'.")
        os.makedirs("visualizations_sam3", exist_ok=True)

    if not todo:
        print("Nothing to process.")
        if not done_files:
            return
    else:
        # 3. Init Model
        from autodistill_sam3 import SegmentAnything3
        from autodistill.detection import CaptionOntology

        print("\nLoading SAM3 model ...")
        base_model = SegmentAnything3(ontology=CaptionOntology({"person": "human"}))
        print("Model ready.\n")

        img_id = max((img["id"] for img in coco["images"]), default=0) + 1
        
        with tqdm(total=len(todo), desc="Labeling") as pbar:
            for i, img_path in enumerate(todo):
                filename = os.path.basename(img_path)
                
                img = cv2.imread(img_path)
                if img is None:
                    pbar.write(f"[WARN] Skipped (unreadable): {img_path}")
                    continue
                
                h, w = img.shape[:2]
                
                # Inference
                detections = base_model.predict(img_path, confidence=args.conf)
                
                coco["images"].append({
                    "id": img_id, 
                    "file_name": filename, 
                    "width": w, 
                    "height": h
                })

                # Visualizations in test mode
                if args.test:
                    vis_img = img.copy()
                    for j in range(len(detections)):
                        x1, y1, x2, y2 = map(int, detections.xyxy[j])
                        cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    cv2.imwrite(os.path.join("visualizations_sam3", filename), vis_img)

                # Detections
                for j in range(len(detections)):
                    x1, y1, x2, y2 = detections.xyxy[j].tolist()
                    conf = float(detections.confidence[j])
                    bw, bh = x2 - x1, y2 - y1
                    area = bw * bh

                    if area < args.min_area:
                        continue

                    coco["annotations"].append({
                        "id": next_ann_id,
                        "image_id": img_id,
                        "category_id": 1,
                        "bbox": [round(float(x1), 1), round(float(y1), 1), round(float(bw), 1), round(float(bh), 1)],
                        "area": round(float(area), 1),
                        "score": round(float(conf), 4),
                        "iscrowd": 0
                    })
                    next_ann_id += 1
                
                img_id += 1
                pbar.update(1)

                # Periodic Checkpoint
                if not args.test and (i + 1) % 50 == 0:
                    with open(args.checkpoint, 'w') as f:
                        json.dump(coco, f)

    # 4. Save Final
    if not args.test:
        with open(args.output_json, 'w') as f:
            json.dump(coco, f, indent=2)
        
        if os.path.exists(args.checkpoint):
            os.remove(args.checkpoint)
        
        print(f"\n✓ Done!")
        print(f"  Images     : {len(coco['images'])}")
        print(f"  Annotations: {len(coco['annotations'])}")
        print(f"  Saved → {args.output_json}")
    else:
        print(f"\n✓ TEST Done!")
        print(f"  Images processed: {len(coco['images'])}")
        print(f"  Visualizations saved to → ./visualizations_sam3")

if __name__ == "__main__":
    main()
