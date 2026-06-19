#!/bin/bash
# Install script for PSTR environment (pstr conda env, Python 3.7)
# Matches the training environment: PyTorch 1.8.1+cu111, MMCV 1.3.17, MMDet 2.18.1

set -e

echo "Installing PyTorch 1.8.1+cu111..."
pip install torch==1.8.1+cu111 torchvision==0.9.1+cu111 -f https://download.pytorch.org/whl/torch_stable.html

echo "Installing mmcv-full 1.3.17..."
pip install mmcv-full==1.3.17 -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.8/index.html

echo "Installing other dependencies..."
pip install numpy scipy scikit-learn matplotlib pillow opencv-python terminaltables

echo "Installing mmdet (local)..."
pip install -e .

echo "Done! Verify:"
python -c "import torch; print('torch', torch.__version__); import mmcv; print('mmcv', mmcv.__version__); import mmdet; print('mmdet', mmdet.__version__)"
