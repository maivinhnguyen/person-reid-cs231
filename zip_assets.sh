#!/usr/bin/env bash
# ==============================================================================
# zip_assets.sh
# Zips ignored dataset and checkpoint/weight directories for reproducibility.
# Run this script to package datasets and checkpoints into a single zip file.
# ==============================================================================

set -euo pipefail

ZIP_NAME="doancv_assets.zip"

echo "=========================================================="
echo " Packaging Datasets and Weights into ${ZIP_NAME}..."
echo "=========================================================="

# List of folders/files to zip
ASSETS=(
  "pstr_dataset_only_clb"
  "reid_dataset_clb"
  "runs"
  "TransReID/logs"
  "TransReID/data"
)

# Find root level .pt files
PT_FILES=( $(find . -maxdepth 1 -name "*.pt" -o -name "*.pth" | sed 's|^\./||') )

# Combine folders and individual weight files
ALL_TARGETS=( "${ASSETS[@]}" "${PT_FILES[@]}" )

# Verify targets exist and print warning if missing
VALID_TARGETS=()
for target in "${ALL_TARGETS[@]}"; do
  if [ -e "${target}" ]; then
    VALID_TARGETS+=( "${target}" )
  else
    echo "⚠️  Warning: Target '${target}' not found, skipping."
  fi
done

if [ ${#VALID_TARGETS[@]} -eq 0 ]; then
  echo "❌ Error: No valid assets or weights found to zip."
  exit 1
fi

echo "The following assets will be packaged:"
for t in "${VALID_TARGETS[@]}"; do
  echo "  - ${t}"
done

echo ""
echo "Creating zip archive (this may take a few minutes)..."
zip -r "${ZIP_NAME}" "${VALID_TARGETS[@]}"

echo "=========================================================="
echo " Done! Created ${ZIP_NAME}."
echo " To restore on another machine, run: unzip ${ZIP_NAME}"
echo "=========================================================="
