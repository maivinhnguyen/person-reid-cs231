from ultralytics import YOLO
import os
from pathlib import Path

# =========================================================
# CONFIG
# =========================================================

# Path to the pretrained model (weights from previous training)
PRETRAINED_MODEL = "./pipeline-baseline-bad/yolo_detect/runs/detect/yolo11m_cuhk_sysu/weights/best.pt"

# Path to the newly created dataset.yaml
DATASET_YAML = "dataset_cvat/day1/yolo/dataset.yaml"

# Training parameters (Optimized for Fine-tuning)
EPOCHS = 50          # 50 is usually enough for fine-tuning
IMGSZ = 640
BATCH_SIZE = 16      # Adjust based on VRAM (GPU 7)
LR0 = 0.001          # Lower LR to preserve CUHK-SYSU features
LRF = 0.01           # Final learning rate factor
DEVICE = "7" 
NAME = "yolo11m_day1_finetune"

# =========================================================
# FINE-TUNE
# =========================================================

def main():
    # Load the model
    print(f"Loading pretrained model from: {PRETRAINED_MODEL}")
    model = YOLO(PRETRAINED_MODEL)

    # Start fine-tuning
    print(f"Starting training on dataset: {DATASET_YAML}")
    results = model.train(
        data=DATASET_YAML,
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH_SIZE,
        device=DEVICE,
        name=NAME,
        lr0=LR0,
        lrf=LRF,
        warmup_epochs=3.0,
        weight_decay=0.0005,
        cache=True,
        # Maintain some settings from original reference
        multi_scale=0.25,
        close_mosaic=10, # slightly lower for faster convergence on small sets
    )

    print("Training completed.")
    print(f"Best weights saved to: runs/detect/{NAME}/weights/best.pt")

if __name__ == "__main__":
    main()
