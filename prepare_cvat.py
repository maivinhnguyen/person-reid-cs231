import os
import json
import glob
import cv2
import argparse
from datetime import datetime
from tqdm import tqdm
from multiprocessing import Pool
import functools

def process_image(task):
    """Worker function to resize image and update annotations."""
    img_record, annotations, src_path, target_img_path = task
    
    # Load image
    img = cv2.imread(src_path)
    if img is None:
        return None
        
    h, w = img.shape[:2]
    max_w = 1280
    
    scale = 1.0
    new_h, new_w = h, w
    
    if w > max_w:
        scale = max_w / w
        new_w = max_w
        new_h = int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # Save image
    os.makedirs(os.path.dirname(target_img_path), exist_ok=True)
    cv2.imwrite(target_img_path, img)
    
    # Update image record
    new_img_record = img_record.copy()
    new_img_record['file_name'] = os.path.basename(target_img_path)
    new_img_record['width'] = new_w
    new_img_record['height'] = new_h
    
    # Update annotations
    new_annotations = []
    for ann in annotations:
        new_ann = ann.copy()
        x, y, bw, bh = ann['bbox']
        new_ann['bbox'] = [
            round(x * scale, 1),
            round(y * scale, 1),
            round(bw * scale, 1),
            round(bh * scale, 1)
        ]
        new_ann['area'] = round(new_ann['bbox'][2] * new_ann['bbox'][3], 1)
        new_annotations.append(new_ann)
        
    return new_img_record, new_annotations

def match_json_to_paths(json_data, root_dir):
    """Matches JSON image entries to actual filesystem paths."""
    # Get all paths in root_dir, sorted like the autolabel script does
    all_paths = sorted(glob.glob(os.path.join(root_dir, "cam_*", "*.jpg")))
    
    matched = []
    path_idx = 0
    num_paths = len(all_paths)
    
    for img_entry in json_data['images']:
        basename = img_entry['file_name']
        found = False
        
        # We expect the order to be mostly consistent, but we'll scan forward just in case
        start_idx = path_idx
        while path_idx < num_paths:
            if os.path.basename(all_paths[path_idx]) == basename:
                matched.append((img_entry, all_paths[path_idx]))
                path_idx += 1
                found = True
                break
            path_idx += 1
            
        if not found:
            # If not found after scanning, we might have skipped too far or it's missing
            # Reset and do a full search for this one (expensive but safe for rare cases)
            for p in all_paths:
                if os.path.basename(p) == basename:
                    matched.append((img_entry, p))
                    found = True
                    break
            # Reset path_idx to start_idx to continue sequential search for next
            path_idx = start_idx
            if not found:
                print(f"[WARN] Could not find path for {basename} in {root_dir}")
                
    return matched

def main():
    parser = argparse.ArgumentParser(description="Prepare dataset for CVAT.")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--output-root", default="dataset_cvat")
    args = parser.parse_args()

    json_configs = [
        {"path": "images_all_cams.json", "root": "images_day1", "day": "day1"},
        {"path": "images3p_all_cams.json", "root": "images_day2", "day": "day2"}
    ]

    all_tasks = []
    
    # 1. Collect and Map Data
    print("Collecting data and matching paths...")
    for config in json_configs:
        if not os.path.exists(config['path']):
            print(f"[ERROR] JSON not found: {config['path']}")
            continue
            
        with open(config['path'], 'r') as f:
            data = json.load(f)
            
        # Group annotations by image_id
        ann_by_img = {}
        for ann in data['annotations']:
            if ann['category_id'] == 1: # human/person
                img_id = ann['image_id']
                if img_id not in ann_by_img:
                    ann_by_img[img_id] = []
                ann_by_img[img_id].append(ann)
        
        # Match images
        matches = match_json_to_paths(data, config['root'])
        
        for img_entry, src_path in matches:
            img_id = img_entry['id']
            img_anns = ann_by_img.get(img_id, [])
            
            # Requirement 6: Remove images with no person annotations
            if not img_anns:
                continue
                
            # Determine new filename: camX_original.jpg
            # src_path is images_dayX/cam_Y/filename.jpg
            parts = src_path.split(os.sep)
            cam_dir = [p for p in parts if p.startswith("cam_")][0]
            cam_str = cam_dir.replace("_", "") # cam_0 -> cam0
            
            new_filename = f"{cam_str}_{img_entry['file_name']}"
            target_img_path = os.path.join(args.output_root, config['day'], "images", new_filename)
            
            all_tasks.append({
                "img_info": img_entry,
                "annotations": img_anns,
                "src_path": src_path,
                "target_img_path": target_img_path,
                "day": config['day']
            })

    print(f"Total images to process: {len(all_tasks)}")

    # 2. Parallel Processing
    worker_tasks = [
        (t['img_info'], t['annotations'], t['src_path'], t['target_img_path'])
        for t in all_tasks
    ]
    
    results = []
    with Pool(processes=args.workers) as pool:
        for res in tqdm(pool.imap(process_image, worker_tasks), total=len(worker_tasks), desc="Processing"):
            if res:
                results.append(res)

    # 3. Re-index and Group by Day
    print("Re-indexing and saving JSONs...")
    day_data = {}
    
    for i, (new_img, new_anns) in enumerate(results):
        # We need the day from the original task
        day = all_tasks[i]['day']
        if day not in day_data:
            day_data[day] = {
                "info": {"description": f"CVAT Export {day}", "date_created": datetime.now().isoformat()},
                "categories": [{"id": 1, "name": "person", "supercategory": ""}],
                "images": [],
                "annotations": []
            }
        
        # Unique IDs per day
        img_id = len(day_data[day]['images']) + 1
        new_img['id'] = img_id
        day_data[day]['images'].append(new_img)
        
        for ann in new_anns:
            ann_id = len(day_data[day]['annotations']) + 1
            ann['id'] = ann_id
            ann['image_id'] = img_id
            ann['category_id'] = 1
            day_data[day]['annotations'].append(ann)

    # 4. Write Final JSONs
    for day, data in day_data.items():
        ann_dir = os.path.join(args.output_root, day, "annotations")
        os.makedirs(ann_dir, exist_ok=True)
        out_path = os.path.join(ann_dir, "instances_default.json")
        
        with open(out_path, 'w') as f:
            json.dump(data, f, indent=2)
            
        print(f"  {day}: {len(data['images'])} images, {len(data['annotations'])} annotations → {out_path}")

if __name__ == "__main__":
    from datetime import datetime
    main()
