import sys
import os.path as osp
import json
import pickle
import numpy as np
from scipy.io import loadmat
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import normalize
from iou_utils import get_max_iou, get_good_iou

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
    db_name = "custom"
    # change to your own path
    root_dir = '/AIClub_NAS/nguyenmv/CV/dataset/pstr_dataset_only_clb/'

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

    all_thresh = [0.25]
    for thresh in all_thresh:
        gallery_size = 91
        test_mat = loadmat(osp.join(root_dir, "annotations/TestG{:d}.mat".format(gallery_size)))

        # Determine number of queries from flat keys: Query_0_image, Query_1_image, ...
        num_queries = 0
        while f'Query_{num_queries}_image' in test_mat:
            num_queries += 1
        print(f"Found {num_queries} queries in TestG{gallery_size}.mat")

        aps = []
        accs = []
        topk = [1, 5, 10]
        for index in range(num_queries):
            # query
            y_true, y_score = [], []
            count_gt, count_tp = 0, 0

            im_name = get_string(test_mat[f'Query_{index}_image'])
            query_gt_box = test_mat[f'Query_{index}_bbox'].squeeze().astype(np.float64)
            # bbox is [x, y, w, h], convert to [x1, y1, x2, y2]
            query_gt_box_xyxy = np.array([
                query_gt_box[0], query_gt_box[1],
                query_gt_box[0] + query_gt_box[2],
                query_gt_box[1] + query_gt_box[3]
            ]).astype(np.int32)
            
            if im_name not in gallery_dicts:
                print(f"Query image {im_name} not found in detections")
                continue
                
            query_dict = gallery_dicts[im_name]
            query_boxes = query_dict['bbox']
            
            if (query_boxes.shape[0] > 0 and query_gt_box_xyxy.shape[0] > 0):
                iou, iou_max, nmax = get_max_iou(query_boxes, query_gt_box_xyxy)
            else:
                continue

            query_feat = query_dict['feats'][nmax]
            query_feat = normalize(query_feat[np.newaxis,:], axis=1).ravel()

            # gallery
            g_imgs = test_mat[f'Gallery_{index}_images']   # (91, 1) object array
            g_boxes = test_mat[f'Gallery_{index}_boxes']    # (91, 1) object array
            for gi in range(g_imgs.shape[0]):
                gallery_imname = get_string(g_imgs[gi, 0])
                
                # Exclude the query image from the gallery
                if gallery_imname == im_name:
                    continue

                box_data = g_boxes[gi, 0]
                if isinstance(box_data, np.ndarray) and box_data.size > 0:
                    gt = box_data.ravel().astype(np.int32)
                else:
                    gt = np.array([], dtype=np.int32)
                    
                count_gt += gt.size > 0
                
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
                label = np.zeros(len(sim), dtype=np.int32)

                if gt.size > 0:
                    w, h = gt[2], gt[3]
                    gt[2:] += gt[:2]
                    iou_thresh = min(0.5, (w * h * 1.0) / ((w + 10) * (h + 10)))
                    inds = np.argsort(sim)[::-1]
                    sim = sim[inds]
                    det = det[inds]
                    # only set the first matched det as true positive
                    for j, roi in enumerate(det[:, :4]):
                        if compute_iou(roi, gt) >= iou_thresh:
                            label[j] = 1
                            count_tp += 1
                            break
                y_true.extend(list(label))
                y_score.extend(list(sim))

            y_score = np.asarray(y_score)
            y_true = np.asarray(y_true)
            assert count_tp <= count_gt
            recall_rate = count_tp * 1.0 / count_gt if count_gt > 0 else 0
            ap = 0 if count_tp == 0 else average_precision_score(y_true, y_score) * recall_rate
            aps.append(ap)
            inds = np.argsort(y_score)[::-1]
            y_score = y_score[inds]
            y_true = y_true[inds]
            accs.append([min(1, sum(y_true[:k])) for k in topk])

        print("threshold: ", thresh)
        print("  mAP = {:.2%}".format(np.mean(aps)))
        accs = np.mean(accs, axis=0)
        for i, k in enumerate(topk):
            print("  Top-{:2d} = {:.2%}".format(k, accs[i]))
