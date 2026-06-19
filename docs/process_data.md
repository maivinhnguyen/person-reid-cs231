You are helping build a data preprocessing pipeline for person re-identification fine-tuning.

## 🎯 Goal

Generate high-quality ReID training annotations for TransReID using:

* CUHK-SYSU dataset (with ground-truth bounding boxes and person IDs)
* YOLO detection outputs (bounding boxes + confidence)

The objective is to simulate realistic detection conditions while preserving correct identity labels.

---

## 📂 Inputs

1. CUHK-SYSU annotations in .mat format:

   * Image path
   * Ground-truth bounding boxes
   * Person IDs

2. YOLO detection results (.json):

   * Image names
   * Detected bounding boxes (x1, y1, x2, y2)
   * Confidence scores

---

## 📦 Output

Generate a ReID training dataset in the following format:

Option A (preferred, Market1501-style):

```
dataset/
  bounding_box_train/
    {personID}_c{camID}_{frameID}.jpg
```

Option B (metadata file):

```
image_path, person_id
```

---

## ⚙️ Matching Strategy (IMPORTANT)

Implement a **high-precision matching pipeline**:

### Step 1 — Pre-filter detections

* Keep detections with confidence ≥ 0.5
* Remove very small boxes (area threshold)

---

### Step 2 — Match detections to GT boxes

For each GT box:

* Compute IoU with all detections
* Select detection with:

  * IoU ≥ 0.5
  * highest IoU

Additional constraints:

* Center distance between boxes must be small
* Each detection can match only ONE GT (greedy matching)

Discard:

* ambiguous matches (multiple GT competing)
* low IoU matches

---

### Step 3 — Crop generation

For each matched detection:

* Expand bounding box by 10–20% (clip to image boundaries)
* Crop image region
* Save as ReID training sample

Also include:

* original GT crop (for stability)

---

### Step 4 — Assign labels

* Use GT person ID for matched detections
* Ignore unmatched detections (do NOT assign fake IDs)

---

### Step 5 — Data balancing

* Ensure each identity has multiple samples
* Optionally limit max samples per ID to avoid imbalance

---

## 🧠 Quality Improvements (IMPORTANT)

Implement the following:

1. Remove blurry or extremely small crops
2. Filter extreme aspect ratios
3. Log matching statistics:

   * total GT boxes
   * matched boxes
   * discarded boxes
   * match rate

---

## 🔁 Optional (if time permits)

Add a second-stage refinement:

* Use a pretrained ReID model
* Compute embedding similarity
* Remove mismatched pairs (low similarity)

---

## 🧪 Deliverables

1. Python script:

   * `generate_reid_dataset.py`

2. Functions:

   * `compute_iou(boxA, boxB)`
   * `match_detections_to_gt(gt_boxes, det_boxes)`
   * `crop_and_save(image, box, output_path)`
   * `expand_box(box, scale=1.2)`

3. CLI usage:

```
python generate_reid_dataset.py \
  --cuhk_annotations path/to/gt.json \
  --detections path/to/yolo.json \
  --images path/to/images \
  --output path/to/reid_dataset
```

---

## 🚫 Important constraints

* DO NOT assign IDs to unmatched detections
* DO NOT use low-confidence detections
* PRIORITIZE precision over recall
* Avoid label noise at all costs

---

## ✅ Success criteria

* Clean ReID dataset with minimal label noise
* Compatible with TransReID training pipeline
* Improved retrieval performance vs raw pretrained model

---

Focus on correctness, clarity, and robustness.
