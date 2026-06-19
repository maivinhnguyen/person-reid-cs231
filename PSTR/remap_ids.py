import json
import os

data_dir = '/workspace/nguyenmv/CV/dataset/pstr_dataset_only_clb/annotations'
files = ['train.json', 'val.json', 'test.json']

# Step 1: Collect all unique IDs
print("Collecting unique IDs...")
all_ids = set()
for file in files:
    path = os.path.join(data_dir, file)
    if not os.path.exists(path):
        print(f"Warning: {path} not found.")
        continue
    with open(path, 'r') as f:
        data = json.load(f)
    for ann in data.get('annotations', []):
        pid = ann.get('person_id')
        if pid is not None:
            all_ids.add(pid)

# Let's check if there are common background IDs like -1 or 5555
background_ids = { -1, 5555 }
valid_ids = sorted(list(all_ids - background_ids))

# Step 2: Create mapping
id_map = {}
new_id = 1
for old_id in valid_ids:
    id_map[old_id] = new_id
    new_id += 1

print(f"Found {len(valid_ids)} unique valid IDs.")
print(f"Mapping them to 1 -> {len(valid_ids)}")

# Step 3: Apply mapping and save
for file in files:
    path = os.path.join(data_dir, file)
    if not os.path.exists(path):
        continue
    with open(path, 'r') as f:
        data = json.load(f)
        
    mapped_count = 0
    bg_count = 0
    for ann in data.get('annotations', []):
        pid = ann.get('person_id')
        if pid in background_ids:
            # keep background as is, or you can map it to 5555 if required by PSTR
            ann['person_id'] = 5555
            bg_count += 1
        elif pid is not None:
            ann['person_id'] = id_map[pid]
            mapped_count += 1
            
    out_path = os.path.join(data_dir, file.replace('.json', '_mapped.json'))
    with open(out_path, 'w') as f:
        json.dump(data, f)
        
    print(f"Saved {out_path} (Mapped: {mapped_count}, Background: {bg_count})")

print("Done! You can now use train_mapped.json, val_mapped.json, and test_mapped.json")
