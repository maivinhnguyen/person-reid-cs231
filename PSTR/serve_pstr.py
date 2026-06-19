import os
import torch
import mmcv
import numpy as np
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet.models import build_detector
from mmdet.datasets.pipelines import Compose
from mmcv.parallel import collate, scatter

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== Configuration ====================
# PSTR_ROOT = "/AIClub_NAS/nguyenmv/NoLeMaiBel/DoAnCV/PSTR"
# CONFIG_PATH = os.path.join(PSTR_ROOT, "configs/pstr/pstr_pvtv2b2_24e_custom.py")
# CHECKPOINT_PATH = os.path.join(PSTR_ROOT, "pstr_pvt_prw-aa868261.pth")

PSTR_ROOT = "/AIClub_NAS/nguyenmv/CS231/PSTR"
CONFIG_PATH = os.path.join(PSTR_ROOT, "configs/pstr/pstr_solider_swin_tiny_10e_only_clb_ft.py")
CHECKPOINT_PATH = os.path.join(PSTR_ROOT, "work_dirs/pstr_solider_swin_tiny_prw/pstr_pvt_prw-aa868261.pth")

UPLOADS_ROOT = "/AIClub_NAS/nguyenmv/ui-ux-pro-max/backend/uploads"

# ==================== Model Initialization ====================
print("Initializing PSTR Model...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
cfg = Config.fromfile(CONFIG_PATH)
cfg.model.pretrained = None
model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
checkpoint = load_checkpoint(model, CHECKPOINT_PATH, map_location='cpu')
model.to(device)
model.eval()

# Prepare test pipeline
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(1000, 600),
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'),
            dict(type='Normalize', mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True),
            dict(type='Pad', size_divisor=32),
            dict(type='ImageToTensor', keys=['img']),
            dict(type='Collect', keys=['img'])
        ])
]
test_pipeline = Compose(test_pipeline)

# ==================== Cache ====================
# gallery_id -> { filename -> results }
# results: list of {bbox, score, feature}
feature_cache = {}

# ==================== Helper Functions ====================

def run_inference(img_path):
    """Run PSTR inference on a single image and return results with features."""
    data = dict(img_info=dict(filename=img_path), img_prefix=None)
    data = test_pipeline(data)
    data = collate([data], samples_per_gpu=1)
    
    if next(model.parameters()).is_cuda:
        data = scatter(data, [device])[0]
    else:
        for k, v in data.items():
            data[k] = v[0]

    with torch.no_grad():
        # DETRReID.simple_test returns bbox_results
        # which is a list of [x1, y1, x2, y2, score, reid_features...]
        result = model(return_loss=False, rescale=True, **data)
    
    # result is list (images) of list (classes) of np.array
    # For PSTR, usually list[0][0] is the person class array (N, 773)
    return result[0][0]

def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

def cosine_similarity(q_feat, g_feats):
    # q_feat: (1, 768), g_feats: (N, 768)
    norm_q = np.linalg.norm(q_feat, axis=1, keepdims=True)
    norm_g = np.linalg.norm(g_feats, axis=1, keepdims=True)
    sim = np.dot(q_feat, g_feats.T) / (norm_q * norm_g.T + 1e-6)
    return sim[0]

# ==================== API Endpoints ====================

@app.post("/api/search")
async def search(request: Request):
    try:
        data = await request.json()
        gallery_id = str(data.get('gallery_id'))
        query_image_name = data.get('query_image_name')
        bbox_yolo = data.get('bounding_box') # {x_center, y_center, width, height}

        print(f"--- New Search Request ---")
        print(f"Gallery: {gallery_id}, Query: {query_image_name}")

        gallery_dir = os.path.join(UPLOADS_ROOT, gallery_id)
        if not os.path.exists(gallery_dir):
            return {"status": "error", "message": "Gallery directory not found"}

        # 1. Ensure gallery features are cached
        if gallery_id not in feature_cache:
            print(f"Caching features for gallery {gallery_id}...")
            feature_cache[gallery_id] = {}
            img_files = [f for f in os.listdir(gallery_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            for img_file in img_files:
                path = os.path.join(gallery_dir, img_file)
                try:
                    feature_cache[gallery_id][img_file] = run_inference(path)
                except Exception as e:
                    print(f"Error processing {img_file}: {e}")

        # 2. Find query feature
        if query_image_name not in feature_cache[gallery_id]:
            # Maybe it was just uploaded? Run inference now
            path = os.path.join(gallery_dir, query_image_name)
            feature_cache[gallery_id][query_image_name] = run_inference(path)

        query_results = feature_cache[gallery_id][query_image_name]
        # Get image size to convert YOLO bbox
        img_mm = mmcv.imread(os.path.join(gallery_dir, query_image_name))
        h, w, _ = img_mm.shape
        
        qx = bbox_yolo['x_center'] * w
        qy = bbox_yolo['y_center'] * h
        qw = bbox_yolo['width'] * w
        qh = bbox_yolo['height'] * h
        q_box = [qx - qw/2, qy - qh/2, qx + qw/2, qy + qh/2]

        best_iou = -1
        query_feat = None
        for det in query_results:
            iou = calculate_iou(q_box, det[:4])
            if iou > best_iou:
                best_iou = iou
                query_feat = det[5:]

        if query_feat is None or best_iou < 0.1:
            return {"status": "error", "message": "Query person not matched in PSTR detections"}

        query_feat = query_feat.reshape(1, -1)

        # 3. Search in all gallery images
        all_matches = []
        for img_name, detections in feature_cache[gallery_id].items():
            if len(detections) == 0: continue
            
            # Filter by confidence
            valid_dets = detections[detections[:, 4] > 0.3]
            if len(valid_dets) == 0: continue
            
            feats = valid_dets[:, 5:]
            similarities = cosine_similarity(query_feat, feats)
            
            for i in range(len(valid_dets)):
                # Skip the exact same box in the query image
                if img_name == query_image_name:
                    iou = calculate_iou(q_box, valid_dets[i, :4])
                    if iou > 0.8: continue

                # Get image size for frontend visualization
                img_path = os.path.join(gallery_dir, img_name)
                img_mm = mmcv.imread(img_path)
                gh, gw, _ = img_mm.shape

                all_matches.append({
                    "image_name": img_name,
                    "similarity": float(similarities[i]),
                    "bbox": valid_dets[i, :4].tolist(),
                    "image_size": [gw, gh]
                })

        all_matches.sort(key=lambda x: x['similarity'], reverse=True)
        top_matches = all_matches[:12]

        return {
            "status": "success",
            "mock_results": {
                "inference_time_ms": 50,
                "top_matches": top_matches
            }
        }

    except Exception as e:
        print(f"Search Error: {e}")
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=50000)
