#!/usr/bin/env bash
# ============================================================
# run_finetune.sh
# Fine-tune TransReID (ViT-B/16 + JPM) on CUHK-SYSU ReID
# inside the 'opencubee' docker container, conda env 'transreid'.
#
# Usage (from the NAS host):
#   bash run_finetune.sh [GPU_ID]
#
# GPU_ID defaults to 0. Example on GPU 3:
#   bash run_finetune.sh 3
# ============================================================

set -euo pipefail

GPU_ID="${1:-0}"
CONTAINER="opencubee"
WORKSPACE="/workspace/nguyenmv/NoLeMaiBel/DoAnCV"
CONFIG="${WORKSPACE}/TransReID/configs/CUHK/vit_transreid_finetune.yml"
LOG_DIR="${WORKSPACE}/TransReID/logs/cuhk_finetune"

echo "=================================================="
echo "  TransReID fine-tune — CUHK-SYSU ReID"
echo "  Container : ${CONTAINER}"
echo "  GPU ID    : ${GPU_ID}"
echo "  Config    : ${CONFIG}"
echo "  Output    : ${LOG_DIR}"
echo "=================================================="

docker exec "${CONTAINER}" bash -c "
  source /opt/conda/etc/profile.d/conda.sh
  conda activate transreid

  # Create output directory
  mkdir -p '${LOG_DIR}'

  # Patch DEVICE_ID for the chosen GPU on the command line
  cd '${WORKSPACE}/TransReID'

  CUDA_VISIBLE_DEVICES=${GPU_ID} python3 train.py \
      --config_file '${CONFIG}' \
      MODEL.DEVICE_ID \"'${GPU_ID}'\"
"
