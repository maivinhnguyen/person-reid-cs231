import sys
import os
import os.path as osp
import json
import pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from scipy.io import loadmat
from sklearn.preprocessing import normalize
from iou_utils import get_max_iou

def compute_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter * 1.0 / union

def get_string(obj):
    if isinstance(obj, str):
        return obj
    elif isinstance(obj, np.ndarray):
        while obj.size > 0 and isinstance(obj[0], np.ndarray):
            obj = obj[0]
        return str(obj[0]) if obj.size > 0 else ""
    return str(obj)

if __name__ == "__main__":
    root_dir = '/workspace/nguyenmv/CV/dataset/pstr_dataset_prw_clb/'
    images_dir = osp.join(root_dir, 'images')
    vis_dir = 'work_dirs/visualizations/'
    os.makedirs(vis_dir, exist_ok=True)

    with open(root_dir + 'annotations/test_mapped.json', 'r') as fid:
        test_det = json.load(fid)

    results_path = sys.argv[1]
    with open(results_path, 'rb') as fid:
        all_dets = pickle.load(fid)

    gallery_dicts = {}
    for i, dets in enumerate(all_dets):
        td = test_det['images'][i]
        im_name = td['file_name'].split('/')[-1]
        gallery_dicts[im_name] = dict()
        gallery_dicts[im_name]['bbox'] = dets[0][:, :4]
        gallery_dicts[im_name]['scores'] = dets[0][:, 4]
        gallery_dicts[im_name]['feats'] = dets[0][:, 5:]

    thresh = 0.25
    gallery_size = 91
    test = loadmat(osp.join(root_dir, "annotations/TestG{:d}.mat".format(gallery_size)))
    test = test["TestG{:d}".format(gallery_size)].squeeze()

    num_visualize = 30  # number of queries to visualize
    
    for index, item in enumerate(test):
        if index >= num_visualize:
            break
            
        q = item["Query"][0, 0].ravel()
        im_name = get_string(q[0])
        query_gt_box = q[1].squeeze().astype(np.int32)
        query_gt_box[2:] += query_gt_box[:2]
        
        if im_name not in gallery_dicts:
            print(f"Query image {im_name} not found in detections")
            continue
            
        query_dict = gallery_dicts[im_name]
        query_boxes = query_dict['bbox']
        
        if (query_boxes.shape[0] > 0 and query_gt_box.shape[0] > 0):
            iou, iou_max, nmax = get_max_iou(query_boxes, query_gt_box)
        else:
            continue

        query_feat = query_dict['feats'][nmax]
        query_feat = normalize(query_feat[np.newaxis,:], axis=1).ravel()

        gallery = item["Gallery"][0, 0]
        
        gallery_results = []
        for gal_item in gallery:
            gal_im_name, box, _ = gal_item
            gallery_imname = get_string(gal_im_name)
            
            # Exclude the query image from the gallery (PRW protocol)
            if gallery_imname == im_name:
                continue
                
            gt = box.ravel().astype(np.int32)
            
            if gallery_imname not in gallery_dicts:
                continue
                
            det = np.asarray(gallery_dicts[gallery_imname]['bbox'])
            scores = np.asarray(gallery_dicts[gallery_imname]['scores'])
            keep_inds = np.where(scores >= thresh)
            scores = scores[keep_inds]
            det = det[keep_inds]

            gallery_feat = gallery_dicts[gallery_imname]['feats'][keep_inds]
            if gallery_feat.shape[0] > 0:
                gallery_feat = normalize(gallery_feat, axis=1)
            else:
                continue

            sim = gallery_feat.dot(query_feat).ravel()
            
            # Sort detected boxes by sim to handle True Positive marking exactly like AP calculation
            inds = np.argsort(sim)[::-1]
            sim = sim[inds]
            det = det[inds]
            
            found_tp = False
            if gt.size > 0:
                w, h = gt[2], gt[3]
                gt[2:] += gt[:2]
                iou_thresh = min(0.5, (w * h * 1.0) / ((w + 10) * (h + 10)))
                
                for j, roi in enumerate(det[:, :4]):
                    correct = False
                    if not found_tp and compute_iou(roi, gt) >= iou_thresh:
                        correct = True
                        found_tp = True
                    gallery_results.append({
                        'im_name': gallery_imname,
                        'box': roi,
                        'sim': sim[j],
                        'correct': correct
                    })
            else:
                for j, roi in enumerate(det[:, :4]):
                    gallery_results.append({
                        'im_name': gallery_imname,
                        'box': roi,
                        'sim': sim[j],
                        'correct': False
                    })
                    
        # Sort by similarity globally across all gallery images
        gallery_results = sorted(gallery_results, key=lambda x: x['sim'], reverse=True)
        top_k = gallery_results[:10]
        
        # Plotting
        fig, axes = plt.subplots(1, 11, figsize=(33, 3))
        
        # Query image
        q_img = Image.open(osp.join(images_dir, im_name))
        axes[0].imshow(q_img)
        rect = patches.Rectangle((query_gt_box[0], query_gt_box[1]), query_gt_box[2]-query_gt_box[0], query_gt_box[3]-query_gt_box[1], linewidth=3, edgecolor='blue', facecolor='none')
        axes[0].add_patch(rect)
        axes[0].set_title(f"Query\n{im_name}", fontsize=10)
        axes[0].axis('off')
        
        # Top-10 gallery
        for i, res in enumerate(top_k):
            g_img = Image.open(osp.join(images_dir, res['im_name']))
            axes[i+1].imshow(g_img)
            color = '#00FF00' if res['correct'] else '#FF0000' # Green for Correct, Red for Incorrect
            bbox = res['box']
            rect = patches.Rectangle((bbox[0], bbox[1]), bbox[2]-bbox[0], bbox[3]-bbox[1], linewidth=3, edgecolor=color, facecolor='none')
            axes[i+1].add_patch(rect)
            axes[i+1].set_title(f"Top {i+1} (Sim: {res['sim']:.3f})\n{res['im_name']}\n{'Correct' if res['correct'] else 'Wrong'}", color=color, fontsize=10)
            axes[i+1].axis('off')
            
        plt.tight_layout()
        save_path = osp.join(vis_dir, f'query_{index:03d}_{im_name}')
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
        
    print(f"Saved {num_visualize} visualizations to {vis_dir}")
