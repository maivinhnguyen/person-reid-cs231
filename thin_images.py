import os
import argparse
import sys
import json
from collections import defaultdict

def thin_images(image_dir, interval, coco_file=None, dry_run=False):
    """
    Thins the number of images in a directory and optionally updates COCO annotations.
    
    Args:
        image_dir (str): Directory containing images (filenames prefixed with camX_).
        interval (int): The number of images to skip between kept ones.
        coco_file (str, optional): Path to COCO annotation JSON file.
        dry_run (bool): If True, only prints what would be done.
    """
    if not os.path.isdir(image_dir):
        print(f"Error: Directory '{image_dir}' does not exist.")
        return

    # Get all image files
    all_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    if not all_files:
        print(f"No images found in '{image_dir}'.")
        return

    # Group images by camera prefix
    cam_groups = defaultdict(list)
    for f in all_files:
        prefix = f.split('_')[0] if '_' in f else 'unknown'
        cam_groups[prefix].append(f)

    kept_set = set()
    deleted_set = set()

    print(f"Starting thinning in '{image_dir}' with interval {interval}...")
    if dry_run:
        print("NOTE: Running in DRY RUN mode. No files will be deleted and COCO file will not be updated.")

    for cam, images in sorted(cam_groups.items()):
        images.sort()
        # Logic: keep every (interval + 1)-th image
        step = interval + 1
        to_keep = images[::step]
        
        cam_kept = set(to_keep)
        cam_deleted = [f for f in images if f not in cam_kept]
        
        kept_set.update(cam_kept)
        deleted_set.update(cam_deleted)
        
        print(f"  [ {cam} ] Total: {len(images)} | Keep: {len(to_keep)} | Delete: {len(cam_deleted)}")

    # Update COCO annotations if provided
    if coco_file:
        if not os.path.isfile(coco_file):
            print(f"Error: COCO file '{coco_file}' does not exist.")
        else:
            print(f"Updating COCO annotations in '{coco_file}'...")
            try:
                with open(coco_file, 'r') as f:
                    data = json.load(f)
                
                original_images_count = len(data.get('images', []))
                original_annotations_count = len(data.get('annotations', []))
                
                # Filter images
                new_images = [img for img in data.get('images', []) if img.get('file_name') in kept_set]
                kept_ids = {img['id'] for img in new_images}
                
                # Filter annotations
                new_annotations = [ann for ann in data.get('annotations', []) if ann.get('image_id') in kept_ids]
                
                print(f"  COCO Images: {original_images_count} -> {len(new_images)}")
                print(f"  COCO Annotations: {original_annotations_count} -> {len(new_annotations)}")
                
                if not dry_run:
                    data['images'] = new_images
                    data['annotations'] = new_annotations
                    with open(coco_file, 'w') as f:
                        json.dump(data, f, indent=2)
                    print(f"  Successfully updated COCO file.")
            except Exception as e:
                print(f"  Error processing COCO file: {e}")

    # Delete files
    total_deleted = 0
    for f in sorted(deleted_set):
        file_path = os.path.join(image_dir, f)
        try:
            if not dry_run:
                os.remove(file_path)
            total_deleted += 1
        except Exception as e:
            print(f"    Error deleting {file_path}: {e}")

    print("-" * 30)
    if dry_run:
        print(f"Dry run summary: Would delete {total_deleted} images, keeping {len(kept_set)} images.")
    else:
        print(f"Success: Deleted {total_deleted} images, kept {len(kept_set)} images.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Thin images in a directory and update COCO annotations.")
    parser.add_argument("interval", type=int, help="Number of images to skip between kept ones (e.g., 10 means keep 1, skip 10)")
    parser.add_argument("--image-dir", type=str, required=True, help="Directory containing images")
    parser.add_argument("--coco", type=str, help="Path to COCO annotation file")
    parser.add_argument("--dry-run", action="store_true", help="Perform a dry run without deleting files or updating COCO")

    args = parser.parse_args()
    
    thin_images(args.image_dir, args.interval, args.coco, args.dry_run)
