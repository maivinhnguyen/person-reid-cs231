#!/usr/bin/env python3
"""Plot training curves from MMDetection json logs for PRW experiments."""

import argparse
import glob
import json
import os
from typing import Dict, List

import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot PRW training curves from MMDetection *.log.json files")
    parser.add_argument(
        "--work-dir",
        required=True,
        help="Path to work_dir containing *.log.json")
    parser.add_argument(
        "--output",
        default=None,
        help="Output PNG path (default: <work-dir>/training_curves.png)")
    parser.add_argument(
        "--smooth",
        type=int,
        default=20,
        help="Moving-average window for train curves (default: 20, 1 disables)")
    return parser.parse_args()


def moving_average(values: List[float], window: int) -> List[float]:
    if window <= 1 or len(values) < window:
        return values
    out = []
    prefix = [0.0]
    for v in values:
        prefix.append(prefix[-1] + v)
    for i in range(len(values)):
        l = max(0, i - window + 1)
        s = prefix[i + 1] - prefix[l]
        out.append(s / (i - l + 1))
    return out


def load_records(work_dir: str) -> List[Dict]:
    log_files = sorted(glob.glob(os.path.join(work_dir, "*.log.json")))
    if not log_files:
        raise FileNotFoundError(f"No .log.json files found in: {work_dir}")

    records = []
    for path in log_files:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                obj["_source"] = os.path.basename(path)
                records.append(obj)
    return records


def build_train_series(records: List[Dict]):
    train = [r for r in records if r.get("mode") == "train" and "loss" in r]
    train.sort(key=lambda r: (r.get("epoch", -1), r.get("iter", -1), r.get("time", "")))

    step = list(range(1, len(train) + 1))
    loss = [r["loss"] for r in train]
    grad = [r.get("grad_norm") for r in train]
    lr = [r.get("lr") for r in train]
    return step, loss, grad, lr


def build_val_series(records: List[Dict]):
    val = [r for r in records if r.get("mode") == "val" and "bbox_mAP" in r]
    val.sort(key=lambda r: (r.get("epoch", -1), r.get("iter", -1), r.get("time", "")))
    epoch = [r["epoch"] for r in val]
    m_ap = [r["bbox_mAP"] for r in val]
    return epoch, m_ap


def main():
    args = parse_args()
    work_dir = os.path.abspath(args.work_dir)
    output = args.output or os.path.join(work_dir, "training_curves.png")

    records = load_records(work_dir)
    step, loss, grad, lr = build_train_series(records)
    val_epoch, val_map = build_val_series(records)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax_loss, ax_grad, ax_lr, ax_map = axes.flatten()

    loss_sm = moving_average(loss, args.smooth)
    ax_loss.plot(step, loss, alpha=0.25, label="loss(raw)")
    ax_loss.plot(step, loss_sm, label=f"loss(ma{args.smooth})")
    ax_loss.set_title("Train Loss")
    ax_loss.set_xlabel("Train log step")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()

    valid_grad = [(s, g) for s, g in zip(step, grad) if g is not None]
    if valid_grad:
        gx, gy = zip(*valid_grad)
        gy_sm = moving_average(list(gy), args.smooth)
        ax_grad.plot(gx, gy, alpha=0.25, label="grad_norm(raw)")
        ax_grad.plot(gx, gy_sm, label=f"grad_norm(ma{args.smooth})")
        ax_grad.set_title("Grad Norm")
        ax_grad.set_xlabel("Train log step")
        ax_grad.grid(True, alpha=0.3)
        ax_grad.legend()
    else:
        ax_grad.set_title("Grad Norm (not found)")

    valid_lr = [(s, v) for s, v in zip(step, lr) if v is not None]
    if valid_lr:
        lx, ly = zip(*valid_lr)
        ax_lr.plot(lx, ly)
        ax_lr.set_title("Learning Rate")
        ax_lr.set_xlabel("Train log step")
        ax_lr.grid(True, alpha=0.3)
    else:
        ax_lr.set_title("Learning Rate (not found)")

    if val_epoch:
        ax_map.plot(val_epoch, val_map, marker="o")
        ax_map.set_title("Validation bbox_mAP")
        ax_map.set_xlabel("Epoch")
        ax_map.set_ylabel("bbox_mAP")
        ax_map.grid(True, alpha=0.3)
    else:
        ax_map.set_title("Validation bbox_mAP (not found)")

    fig.suptitle(f"Training Curves: {os.path.basename(work_dir)}", fontsize=14)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    print(f"[OK] Saved: {output}")


if __name__ == "__main__":
    main()
