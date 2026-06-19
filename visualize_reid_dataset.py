"""
visualize_reid_dataset.py
=========================
Visualise the Market1501-style ReID dataset created by generate_reid_dataset.py.

Plots produced (saved under --output_dir):
  1. sample_grid.png        – random identity gallery (N identities × M crops)
  2. det_gt_pairs.png       – side-by-side det vs GT crop pairs
  3. stats_bar.png          – per-identity sample-count distribution (bar chart)
  4. stats_summary.png      – overall stats summary panel (4 sub-plots):
        a. histogram of samples/identity
        b. crop width distribution
        c. crop height distribution
        d. aspect-ratio (h/w) distribution

Usage:
    python visualize_reid_dataset.py \
        --dataset   reid_dataset \
        --output_dir reid_dataset/visualizations \
        [--n_ids    16] \
        [--n_crops  6]
"""

import argparse
import os
import random
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from tqdm import tqdm


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

PALETTE = plt.get_cmap("tab20")


def load_metadata(dataset_root: Path):
    """
    Returns dict: person_id → {'det': [paths], 'gt': [paths]}
    """
    meta_path = dataset_root / "metadata.csv"
    id_to_files = defaultdict(lambda: {"det": [], "gt": []})

    with open(meta_path) as f:
        next(f)  # skip header
        for line in f:
            line = line.strip()
            if not line:
                continue
            rel_path, pid = line.rsplit(",", 1)
            full = dataset_root / rel_path
            if not full.exists():
                continue
            kind = "det" if "_det_" in rel_path else "gt"
            id_to_files[pid][kind].append(str(full))

    return id_to_files


def load_bgr(path, target_h=128):
    """Load image and resize to target_h while keeping aspect ratio."""
    img = cv2.imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return None
    scale = target_h / h
    nw = max(1, int(w * scale))
    img = cv2.resize(img, (nw, target_h))
    return img


def pad_to_width(img, width, color=(30, 30, 30)):
    """Right-pad or centre-crop image to given width."""
    h, w = img.shape[:2]
    if w >= width:
        return img[:, :width]
    pad = np.full((h, width - w, 3), color, dtype=np.uint8)
    return np.concatenate([img, pad], axis=1)


def make_label_strip(text, width, height=20, bg=(20, 20, 20), fg=(220, 220, 220)):
    strip = np.full((height, width, 3), bg, dtype=np.uint8)
    cv2.putText(strip, text, (4, height - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, fg, 1, cv2.LINE_AA)
    return strip


# ──────────────────────────────────────────────────────────────────────────────
# Plot 1 – sample grid
# ──────────────────────────────────────────────────────────────────────────────

def plot_sample_grid(id_to_files, dataset_root, out_path,
                     n_ids=16, n_crops=6, cell_h=128, cell_w=80):
    """
    Grid layout:  n_ids rows  ×  n_crops columns.
    Each cell shows one crop (det preferred, gt as fallback).
    Row header = person ID coloured band.
    """
    # pick IDs with enough samples
    valid_ids = [pid for pid, v in id_to_files.items()
                 if len(v["det"]) + len(v["gt"]) >= 2]
    random.shuffle(valid_ids)
    chosen = valid_ids[:n_ids]

    gap = 3
    header_w = 55
    total_w = header_w + n_crops * (cell_w + gap)
    total_h = n_ids * (cell_h + gap + 20)   # 20px label strip per row

    canvas = np.full((total_h, total_w, 3), 15, dtype=np.uint8)

    for row, pid in enumerate(chosen):
        crops_all = id_to_files[pid]["det"] + id_to_files[pid]["gt"]
        random.shuffle(crops_all)
        crops_all = crops_all[:n_crops]

        y0 = row * (cell_h + gap + 20)

        # coloured side header
        colour_rgb = [int(c * 255) for c in PALETTE(row % 20)[:3]]
        colour_bgr = colour_rgb[::-1]
        canvas[y0: y0 + cell_h + 20, :header_w] = colour_bgr
        cv2.putText(canvas, pid, (2, y0 + cell_h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1, cv2.LINE_AA)

        for col, cpath in enumerate(crops_all):
            img = load_bgr(cpath, target_h=cell_h)
            if img is None:
                continue
            img = pad_to_width(img, cell_w)

            kind = "det" if "_det_" in cpath else "gt"
            label = make_label_strip(kind, cell_w)

            cell = np.concatenate([img, label], axis=0)   # (cell_h+20, cell_w)
            x0 = header_w + col * (cell_w + gap)
            canvas[y0: y0 + cell_h + 20, x0: x0 + cell_w] = cell

    fig, ax = plt.subplots(figsize=(total_w / 80, total_h / 80))
    ax.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    ax.axis("off")
    ax.set_title("Sample Grid  —  random identities × crops\n"
                 "(blue band = det crop, green = gt crop shown in label)",
                 fontsize=10, pad=8)
    fig.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Plot 2 – det vs GT pairs
# ──────────────────────────────────────────────────────────────────────────────

def plot_det_gt_pairs(id_to_files, out_path, n_pairs=20, cell_h=160, cell_w=80):
    """
    Two columns per pair: left = det crop, right = GT crop.
    """
    valid = [(pid, d, g)
             for pid, v in id_to_files.items()
             for d, g in zip(v["det"], v["gt"])]
    random.shuffle(valid)
    valid = valid[:n_pairs]

    cols = 2
    rows = len(valid)
    gap = 4
    mid_gap = 10

    total_w = cols * cell_w + mid_gap + (cols - 1) * gap
    total_h = rows * (cell_h + gap + 20)
    canvas = np.full((total_h, total_w, 3), 20, dtype=np.uint8)

    for row, (pid, dpath, gpath) in enumerate(valid):
        y0 = row * (cell_h + gap + 20)

        for col, (cpath, label_txt, border_bgr) in enumerate([
            (dpath, f"{pid} det", (60, 120, 220)),
            (gpath, f"{pid} gt",  (60, 180,  80)),
        ]):
            img = load_bgr(cpath, target_h=cell_h)
            if img is None:
                continue
            img = pad_to_width(img, cell_w)
            cv2.rectangle(img, (0, 0), (cell_w - 1, cell_h - 1), border_bgr, 2)

            label = make_label_strip(label_txt, cell_w)
            cell = np.concatenate([img, label], axis=0)

            x0 = col * (cell_w + gap) + (mid_gap if col == 1 else 0)
            canvas[y0: y0 + cell_h + 20, x0: x0 + cell_w] = cell

    fig, ax = plt.subplots(figsize=(total_w / 80, total_h / 80))
    ax.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    ax.axis("off")

    det_patch = mpatches.Patch(color=(60/255, 120/255, 220/255), label="Detection crop")
    gt_patch  = mpatches.Patch(color=(60/255, 180/255,  80/255), label="GT crop")
    ax.legend(handles=[det_patch, gt_patch], loc="upper right",
              fontsize=8, framealpha=0.8)
    ax.set_title("Detection crop  ↔  Ground-Truth crop  (same identity)",
                 fontsize=10, pad=8)

    fig.tight_layout(pad=0.3)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Plot 3 – per-identity sample count bar chart
# ──────────────────────────────────────────────────────────────────────────────

def plot_stats_bar(id_to_files, out_path, top_n=60):
    """Bar chart of samples per identity (top-N + bottom-N)."""
    counts = {pid: len(v["det"]) + len(v["gt"])
              for pid, v in id_to_files.items()}
    sorted_pids = sorted(counts, key=counts.get, reverse=True)

    # show top_n/2 richest + bottom_n/2 poorest
    half = top_n // 2
    show = sorted_pids[:half] + sorted_pids[-half:]
    vals = [counts[p] for p in show]
    colours = (["#4C9BE8"] * half) + (["#E8854C"] * half)

    fig, ax = plt.subplots(figsize=(16, 4))
    bars = ax.bar(range(len(show)), vals, color=colours, width=0.8, edgecolor="none")

    ax.axvline(half - 0.5, color="#888", linestyle="--", linewidth=1)
    ax.text(half / 2, max(vals) * 0.95, "Top richest", ha="center",
            fontsize=8, color="#4C9BE8")
    ax.text(half + half / 2, max(vals) * 0.95, "Bottom (fewest)", ha="center",
            fontsize=8, color="#E8854C")

    ax.set_xticks(range(len(show)))
    ax.set_xticklabels(show, rotation=90, fontsize=6)
    ax.set_ylabel("Number of crops")
    ax.set_xlabel("Person ID")
    ax.set_title(f"Samples per Identity  (top {half} richest  +  bottom {half} poorest "
                 f"out of {len(counts)} total IDs)")
    ax.grid(axis="y", alpha=0.3)

    # summary text
    all_counts = list(counts.values())
    ax.text(0.99, 0.97,
            f"Total identities: {len(counts)}\n"
            f"Total crops: {sum(all_counts)}\n"
            f"Min: {min(all_counts)}  Max: {max(all_counts)}  "
            f"Mean: {sum(all_counts)/len(all_counts):.1f}",
            transform=ax.transAxes, va="top", ha="right",
            fontsize=8, bbox=dict(boxstyle="round", fc="white", alpha=0.8))

    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Plot 4 – summary stats (4-panel)
# ──────────────────────────────────────────────────────────────────────────────

def plot_stats_summary(id_to_files, out_path, sample_limit=5000):
    """
    4-panel figure:
      a. samples/identity histogram
      b. crop width distribution
      c. crop height distribution
      d. aspect-ratio (h/w) distribution
    """
    counts = [len(v["det"]) + len(v["gt"]) for v in id_to_files.values()]

    # Gather image dims from a random sample
    all_paths = [p for v in id_to_files.values()
                 for p in v["det"] + v["gt"]]
    random.shuffle(all_paths)
    sample_paths = all_paths[:sample_limit]

    widths, heights, ratios = [], [], []
    print(f"  Measuring {len(sample_paths)} crops for size distribution …")
    for p in tqdm(sample_paths, leave=False):
        img = cv2.imread(p)
        if img is None:
            continue
        h, w = img.shape[:2]
        widths.append(w)
        heights.append(h)
        if w > 0:
            ratios.append(h / w)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("ReID Dataset — Quality & Distribution Statistics", fontsize=13, y=1.01)

    style = dict(color="#4C9BE8", edgecolor="white", linewidth=0.4)

    # a) samples/identity
    ax = axes[0, 0]
    ax.hist(counts, bins=30, **style)
    ax.axvline(np.mean(counts), color="#E85C4C", linestyle="--",
               label=f"Mean: {np.mean(counts):.1f}")
    ax.set_xlabel("Samples per identity")
    ax.set_ylabel("# Identities")
    ax.set_title("Samples per Identity Distribution")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # b) width
    ax = axes[0, 1]
    ax.hist(widths, bins=40, **style)
    ax.axvline(np.mean(widths), color="#E85C4C", linestyle="--",
               label=f"Mean: {np.mean(widths):.0f}px")
    ax.set_xlabel("Crop width (px)")
    ax.set_ylabel("# Crops")
    ax.set_title("Crop Width Distribution")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # c) height
    ax = axes[1, 0]
    ax.hist(heights, bins=40, color="#52B788", edgecolor="white", linewidth=0.4)
    ax.axvline(np.mean(heights), color="#E85C4C", linestyle="--",
               label=f"Mean: {np.mean(heights):.0f}px")
    ax.set_xlabel("Crop height (px)")
    ax.set_ylabel("# Crops")
    ax.set_title("Crop Height Distribution")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # d) aspect ratio h/w
    ax = axes[1, 1]
    clipped = [r for r in ratios if r < 8]
    ax.hist(clipped, bins=40, color="#E8A24C", edgecolor="white", linewidth=0.4)
    ax.axvline(np.mean(clipped), color="#E85C4C", linestyle="--",
               label=f"Mean: {np.mean(clipped):.2f}")
    ax.axvline(2.0, color="#888", linestyle=":", label="h/w = 2 (typical person)")
    ax.set_xlabel("Aspect ratio (h / w)")
    ax.set_ylabel("# Crops")
    ax.set_title("Crop Aspect-Ratio Distribution  (h/w, clipped at 8)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Annotation box
    summary = (
        f"Total identities : {len(id_to_files)}\n"
        f"Total crops      : {sum(counts)}\n"
        f"Det crops        : {sum(len(v['det']) for v in id_to_files.values())}\n"
        f"GT crops         : {sum(len(v['gt'])  for v in id_to_files.values())}\n"
        f"Median h/w       : {np.median(clipped):.2f}"
    )
    fig.text(0.5, -0.04, summary, ha="center", va="top",
             fontsize=9, family="monospace",
             bbox=dict(boxstyle="round", fc="#F0F0F0", ec="#CCCCCC"))

    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Plot 5 – identity coverage heatmap (per-image)
# ──────────────────────────────────────────────────────────────────────────────

def plot_scene_coverage(id_to_files, out_path):
    """
    Scatter: x = numeric person ID, y = scene index extracted from filename.
    Shows the distribution of identities across scenes.
    """
    pid_nums, scene_nums = [], []
    for pid, v in id_to_files.items():
        try:
            p_num = int(pid.lstrip("p"))
        except ValueError:
            continue
        for path in v["det"] + v["gt"]:
            fname = Path(path).stem          # e.g. 07503_c01_s10015_det_000
            parts = fname.split("_")
            # scene field: s10015 → 10015
            scene_part = next((x for x in parts if x.startswith("s") and x[1:].isdigit()), None)
            if scene_part:
                scene_nums.append(int(scene_part[1:]))
                pid_nums.append(p_num)

    if not pid_nums:
        print("  [skip] scene coverage — could not parse scene numbers.")
        return

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.scatter(scene_nums, pid_nums, s=1, alpha=0.15, color="#4C9BE8", linewidths=0)
    ax.set_xlabel("Scene number")
    ax.set_ylabel("Person ID (numeric)")
    ax.set_title("Identity × Scene Coverage  (each dot = one crop)")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] {out_path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Visualise the ReID dataset created by generate_reid_dataset.py."
    )
    p.add_argument("--dataset",     default="reid_dataset",
                   help="Root directory of the ReID dataset.")
    p.add_argument("--output_dir",  default="reid_dataset/visualizations",
                   help="Directory to save generated figures.")
    p.add_argument("--n_ids",       type=int, default=20,
                   help="Number of random identities to show in the sample grid.")
    p.add_argument("--n_crops",     type=int, default=6,
                   help="Max crops per identity in the sample grid.")
    p.add_argument("--n_pairs",     type=int, default=24,
                   help="Number of det/GT pairs to show.")
    p.add_argument("--seed",        type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    dataset_root = Path(args.dataset)
    out_dir      = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Dataset  : {dataset_root.resolve()}")
    print(f"  Output   : {out_dir.resolve()}")
    print(f"{'='*60}\n")

    print("Loading metadata …")
    id_to_files = load_metadata(dataset_root)
    print(f"  {len(id_to_files)} identities found.\n")

    print("1/5  Sample grid …")
    plot_sample_grid(id_to_files, dataset_root, out_dir / "sample_grid.png",
                     n_ids=args.n_ids, n_crops=args.n_crops)

    print("2/5  Det ↔ GT pairs …")
    plot_det_gt_pairs(id_to_files, out_dir / "det_gt_pairs.png",
                      n_pairs=args.n_pairs)

    print("3/5  Per-identity sample count bar chart …")
    plot_stats_bar(id_to_files, out_dir / "stats_bar.png")

    print("4/5  Summary statistics (4-panel) …")
    plot_stats_summary(id_to_files, out_dir / "stats_summary.png")

    print("5/5  Scene coverage scatter …")
    plot_scene_coverage(id_to_files, out_dir / "scene_coverage.png")

    print(f"\n✅  All plots saved to: {out_dir.resolve()}\n")


if __name__ == "__main__":
    main()
