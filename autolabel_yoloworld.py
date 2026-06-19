import os
import glob
import json
import argparse
import cv2
from datetime import datetime
from tqdm import tqdm
from ultralytics import YOLOWorld

def main():
    parser = argparse.ArgumentParser(description="YOLO-World autolabeler → COCO JSON")
    parser.add_argument("--image-dir",     default="./images/cam_1",       help="Image folder")
    parser.add_argument("--model-path",    default="yolov8x-worldv2.pt",   help="Path to YOLO-World weights")
    parser.add_argument("--output-json",   default="./coco_annotations.json", help="Output JSON")
    parser.add_argument("--checkpoint",    default="./coco_yolo_checkpoint.json", help="Checkpoint path")
    parser.add_argument("--conf",          type=float, default=0.35,         help="Confidence threshold")
    parser.add_argument("--all-cams",      action="store_true",             help="Process all cam_* subdirs")
    parser.add_argument("--test",          action="store_true",             help="Run on sample")
    parser.add_argument("--test-count",    type=int, default=5,             help="Sample size")
    parser.add_argument("--imgsz",         type=int,   default=1280,        help="Inference resolution")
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
    if args.checkpoint == "./coco_yolo_checkpoint.json":
        args.checkpoint = f"./{os.path.splitext(os.path.basename(args.output_json))[0]}_checkpoint.json"

    # 1. Load Model & Set Classes (Optimizes vocab for speed/accuracy)
    # Check for an optimized version first to avoid redundant text-projection
    optimized_path = f"optimized_{os.path.basename(args.model_path)}"
    
    if os.path.exists(optimized_path):
        print(f"Loading optimized YOLO-World from {optimized_path}...")
        model = YOLOWorld(optimized_path)
    else:
        if not os.path.exists(args.model_path):
            print(f"Error: Model file {args.model_path} not found.")
            return
        print(f"Loading base YOLO-World from {args.model_path}...")
        model = YOLOWorld(args.model_path)
        # Define classes to detect - this makes the model faster than generic zero-shot
        print("Setting custom classes: ['person']")
        model.set_classes(["person"]) 
        # Save for future use
        model.save(optimized_path)
        print(f"Saved optimized model to {optimized_path}")

    # 2. Collect Images
    if args.all_cams:
        image_paths = sorted(glob.glob(os.path.join(args.image_dir, "cam_*", "*.jpg")))
        print(f"Found {len(image_paths)} images")
        print(image_paths[:5])
    else:
        image_paths = sorted(glob.glob(os.path.join(args.image_dir, "*.jpg")))

    # 3. Handle Resume/Checkpoint
    coco = {
        "info": {"description": "YOLO-World autolabel", "date_created": datetime.now().isoformat()},
        "images": [], 
        "annotations": [], 
        "categories": [{"id": 1, "name": "human", "supercategory": "person"}]
    }
    done_files = set()
    next_ann_id = 1
    
    # Only load checkpoint if NOT in test mode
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
        print(f"TEST MODE: Processing {len(todo)} images. Visualizations will be saved to './visualizations'.")
        os.makedirs("visualizations", exist_ok=True)

    if not todo:
        print("Nothing to process.")
        if not done_files:
            return
    else:
        # 4. Inference Loop
        # We process images one by one to avoid the 'autocast_list' bottleneck 
        # that happens when passing a large list of paths to model.predict.
        img_id = max((img["id"] for img in coco["images"]), default=0) + 1
        
        with tqdm(total=len(todo), desc="Labeling") as pbar:
            for i, img_path in enumerate(todo):
                filename = os.path.basename(img_path)
                
                # Inference on single image
                res = model.predict(img_path, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
                
                # Image info
                h, w = res.orig_shape
                coco["images"].append({
                    "id": img_id, 
                    "file_name": filename, 
                    "width": w, 
                    "height": h
                })

                # Visualizations in test mode
                if args.test:
                    annotated_frame = res.plot()
                    cv2.imwrite(os.path.join("visualizations", filename), annotated_frame)

                # Detections
                if res.boxes:
                    boxes = res.boxes.xywh.cpu().numpy()
                    confs = res.boxes.conf.cpu().numpy()
                    
                    for box, conf in zip(boxes, confs):
                        x_center, y_center, bw, bh = box
                        x1 = x_center - bw/2
                        y1 = y_center - bh/2
                        
                        coco["annotations"].append({
                            "id": next_ann_id,
                            "image_id": img_id,
                            "category_id": 1,
                            "bbox": [round(float(x1), 1), round(float(y1), 1), round(float(bw), 1), round(float(bh), 1)],
                            "area": round(float(bw * bh), 1),
                            "score": round(float(conf), 4),
                            "iscrowd": 0
                        })
                        next_ann_id += 1
                
                img_id += 1
                pbar.update(1)

                # Periodic Checkpoint (only if NOT in test mode)
                if not args.test and (i + 1) % 100 == 0:
                    with open(args.checkpoint, 'w') as f:
                        json.dump(coco, f)

    # 5. Save Final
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
        print(f"  Visualizations saved to → ./visualizations")

if __name__ == "__main__":
    main()
