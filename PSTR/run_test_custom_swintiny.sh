#!/bin/bash

CONFIGPATH='./configs/pstr/pstr_solider_swin_tiny_24e_custom.py'
MODELPATH='/workspace/nguyenmv/CS231/PSTR/work_dirs/pstr_solider_swin_tiny_reid_tuned_prw_mixed/epoch_35.pth'
OUTPATH='work_dirs/pstr_results_solider_swin_tiny_custom.pkl'

echo "Running PSTR (SOLIDER Swin-Tiny) test on custom dataset..."

CUDA_VISIBLE_DEVICES=4 python ./tools/test.py ${CONFIGPATH} ${MODELPATH} --eval bbox --out ${OUTPATH}
echo '------------------------'
echo 'Evaluating custom results...'
python ./tools/test_results_custom.py ${OUTPATH} | tee work_dirs/pstr_results_solider_swin_tiny_custom.txt
