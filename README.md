# CS231.Q22 - Nhập môn Thị giác máy tính

## GIỚI THIỆU MÔN HỌC

* **Tên môn học:** Nhập môn Thị giác máy tính
* **Giảng viên hướng dẫn:** TS. Mai Tiến Dũng
* **Đề tài đồ án:** Tìm kiếm người (Person Search) sử dụng YOLO và TransReID

## THÀNH VIÊN NHÓM

| STT | Họ tên | MSSV |
| :---: | :--- | :---: |
| 1 | Nguyễn Hoàng Nguyên | 24521188 |
| 2 | Lương Sĩ Nguyên | 24521184 |
| 3 | Mai Vĩnh Nguyên | 24521184 |
| 4 | Tô Vĩnh An | 24520073 |
| 5 | Đỗ Quốc Duy | 24520368 |

---

## MÔ TẢ ĐỒ ÁN

Đồ án tập trung giải quyết bài toán Tìm kiếm người (Person Search) trên hệ thống camera giám sát. Bài toán kết hợp hai tác vụ cốt lõi: Phát hiện người (Person Detection) sử dụng mô hình YOLO và Định danh người qua ảnh (Person Re-Identification) sử dụng mô hình TransReID dựa trên kiến trúc Vision Transformer (ViT). Hệ thống cho phép tự động phát hiện và truy vết các cá thể qua nhiều góc máy camera khác nhau một cách nhanh chóng và chính xác.

### 1. Tập dữ liệu (Dataset)
* **pstr_dataset_only_clb**: Tập dữ liệu nội bộ được đóng gói và gán nhãn theo định dạng COCO JSON.
* **reid_dataset_clb**: Tập dữ liệu ReID theo định dạng cấu trúc Market1501 sinh ra tự động thông qua pipeline kết hợp giữa GT Box và YOLO Detection Box.

### 2. Phương pháp tiếp cận
* **Phát hiện đối tượng (Person Detection)**: Sử dụng và fine-tune mô hình **YOLO11m** trên tập dữ liệu gán nhãn.
* **Định danh đối tượng (Person Re-Identification)**: Áp dụng kiến trúc **TransReID (ViT-Base/16 + JPM)**, chuyển giao tri thức từ pre-trained Market1501 và fine-tune trên tập dữ liệu CLB.

### 3. Kết quả thực nghiệm

Dưới đây là bảng tổng hợp kết quả hiệu năng của các mô hình trên hai tập dữ liệu thử nghiệm:

| Tập dữ liệu | Mô hình kết hợp | mAP | CMC@1 | CMC@5 | CMC@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PRW (IoU >= 0.5)** | YOLO + TransReID | 58.66% | 88.72% | 95.14% | 96.69% |
| **CLB (Adaptive IoU)** | YOLO + TransReID | 29.20% | 66.67% | 83.48% | 89.97% |

---

## HƯỚNG DẪN HUẤN LUYỆN VÀ CHẠY PIPELINE

Thực hiện tuần tự các bước sau đây để chuẩn bị dữ liệu, huấn luyện mô hình và đánh giá hiệu năng:

### Bước 1: Trích xuất và xây dựng tập dữ liệu ReID
Sinh tập dữ liệu ReID theo cấu trúc Market1501 từ các chú thích COCO và kết quả phát hiện của YOLO:
```bash
python3 generate_reid_dataset_clb.py \
    --dataset_root pstr_dataset_only_clb \
    --detections_dir pstr_dataset_only_clb/detections \
    --output reid_dataset_clb \
    --splits train val test
```

### Bước 2: Huấn luyện / Fine-tune YOLO
Tiến hành huấn luyện YOLO detector trên tập dữ liệu đã gán nhãn:
```bash
python3 finetune_yolo_day1.py
```

### Bước 3: Huấn luyện / Fine-tune TransReID
Huấn luyện mô hình TransReID sử dụng cấu hình tối ưu cho tập dữ liệu CLB:
```bash
cd TransReID
CUDA_VISIBLE_DEVICES=0 python3 train.py \
    --config_file configs/clb/vit_transreid_clb.yml
```

### Bước 4: Chạy Đánh giá & Suy luận (Inference)
Chạy pipeline đánh giá Person Search tích hợp (YOLO + TransReID) trên tập kiểm thử CLB:
```bash
python3 clb_eval_pipeline.py \
    --dataset pstr_dataset_only_clb \
    --yolo runs/detect/yolo11m_day1_finetune/weights/best.pt \
    --reid_config TransReID/configs/clb/vit_transreid_clb.yml \
    --reid_weights TransReID/logs/clb_finetune/transformer_10.pth \
    --num_classes 33 \
    --output clb_eval_results \
    --device cuda:0 \
    --visualize
```
