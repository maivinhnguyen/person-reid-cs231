"""
build_filename_cam_map.py
=========================
Scan image directories (images_day1, images_day2, imagesd3, imagesd4)
and build a JSON mapping:

    { "<filename.jpg>": <cam_number>, ... }

where cam_number is extracted from the subfolder name (e.g. "cam_3" → 3).

For duplicates (same filename in multiple cam folders), a warning is printed
and ALL occurrences are recorded in a separate "conflicts" section.

Output: filename_cam_map.json  (and optionally a conflicts report)

Usage:
    python3 build_filename_cam_map.py \\
        --roots images_day1 images_day2 imagesd3 imagesd4 \\
        --output filename_cam_map.json \\
        [--include_day_prefix]   # prefix key with day folder name
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def cam_number_from_dir(dir_name: str) -> int:
    """
    Extract integer cam number from a directory name.
    Accepts formats: 'cam_3', 'cam3', '3', etc.
    """
    m = re.search(r"(\d+)", dir_name)
    return int(m.group(1)) if m else -1


def scan_root(root: Path, include_day_prefix: bool):
    """
    Scan one root directory (e.g. images_day1).
    Returns:
        records  : list of (key, cam_num)
        conflicts: list of (key, [cam_num, ...])  — keys found in >1 cam
    """
    cam_dirs = sorted([d for d in root.iterdir() if d.is_dir()])

    # filename → list of cam numbers it appears in
    fname_to_cams = defaultdict(list)

    for cam_dir in cam_dirs:
        cam_num = cam_number_from_dir(cam_dir.name)
        for img in sorted(cam_dir.glob("*.jpg")):
            key = f"{root.name}/{img.name}" if include_day_prefix else img.name
            fname_to_cams[key].append(cam_num)

    records   = []
    conflicts = []

    for key, cams in fname_to_cams.items():
        if len(cams) == 1:
            records.append((key, cams[0]))
        else:
            # Duplicate: report conflict, use the first (lowest cam number)
            conflicts.append((key, sorted(cams)))
            records.append((key, sorted(cams)[0]))   # keep lowest cam

    return records, conflicts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(args):
    mapping   = {}   # key → cam_num  (primary output)
    all_conflicts = []

    for root_str in args.roots:
        root = Path(root_str)
        if not root.exists():
            print(f"⚠️  Directory not found, skipping: {root}")
            continue

        records, conflicts = scan_root(root, args.include_day_prefix)
        all_conflicts.extend([(root.name, k, cams) for k, cams in conflicts])

        added = 0
        for key, cam_num in records:
            if key in mapping and mapping[key] != cam_num:
                # Cross-day conflict (same bare filename in different day dirs)
                # Only possible when include_day_prefix=False
                print(f"  ⚠️  Cross-day conflict: '{key}' "
                      f"cam {mapping[key]} (existing) vs cam {cam_num} ({root.name})")
            else:
                mapping[key] = cam_num
                added += 1

        print(f"  [{root.name}]  "
              f"files={len(records):5d}  "
              f"conflicts={len(conflicts)}")

    # ── Write primary mapping ─────────────────────────────────────────────────
    out_path = Path(args.output)
    with open(out_path, "w") as f:
        json.dump(mapping, f, indent=2)
    print(f"\n✅ Mapping written → {out_path.resolve()}")
    print(f"   Total entries  : {len(mapping)}")

    # ── Write conflict report ─────────────────────────────────────────────────
    if all_conflicts:
        conflict_path = out_path.with_suffix(".conflicts.json")
        conflict_data = [
            {"day_folder": day, "filename": k, "cams_found": cams}
            for day, k, cams in all_conflicts
        ]
        with open(conflict_path, "w") as f:
            json.dump(conflict_data, f, indent=2)
        print(f"\n⚠️  {len(all_conflicts)} conflict(s) found — details → "
              f"{conflict_path.resolve()}")
        for day, k, cams in all_conflicts:
            print(f"   [{day}] '{k}'  in cams: {cams}  → kept cam {min(cams)}")
    else:
        print("\n✅ No conflicts — all filenames are unique within each day folder.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Build filename → cam_number JSON mapping from cam subfolders."
    )
    p.add_argument(
        "--roots",
        nargs="+",
        default=["images_day1", "images_day2", "imagesd3", "imagesd4"],
        help="Root directories to scan (each must contain cam_N/ subfolders).",
    )
    p.add_argument(
        "--output",
        default="filename_cam_map.json",
        help="Output JSON file path (default: filename_cam_map.json).",
    )
    p.add_argument(
        "--include_day_prefix",
        action="store_true",
        help=(
            "If set, keys are 'images_day1/filename.jpg' instead of "
            "'filename.jpg'. Use this when the same filename exists across "
            "different day folders."
        ),
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)
