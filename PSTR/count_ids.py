import json

try:
    with open('/AIClub_NAS/nguyenmv/CV/dataset/pstr_dataset_prw_clb/annotations/train.json', 'r') as f:
        data = json.load(f)
        
    print("Keys in JSON:", data.keys())
    if 'annotations' in data:
        print("Number of annotations:", len(data['annotations']))
        if len(data['annotations']) > 0:
            print("First annotation keys:", data['annotations'][0].keys())
            
        ids = []
        for ann in data['annotations']:
            if 'gt_ids' in ann:
                ids.append(ann['gt_ids'])
            elif 'person_id' in ann:
                ids.append(ann['person_id'])
            elif 'id' in ann:
                ids.append(ann['id'])
                
        valid_ids = [i for i in ids if i is not None and i != -1 and i != 5555] # 5555 is background in some datasets
        unique_ids = set(valid_ids)
        print("Total valid IDs extracted:", len(valid_ids))
        print("Number of unique IDs:", len(unique_ids))
        if valid_ids:
            print("Max ID:", max(valid_ids))
            print("Min ID:", min(valid_ids))
except Exception as e:
    print("Error:", e)
