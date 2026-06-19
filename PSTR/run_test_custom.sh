#!/bin/bash

CONFIGPATH='./configs/pstr/pstr_pvtv2b2_24e_custom.py'
MODELPATH='./work_dirs/pstr_pvtv2b2_24e_custom/latest.pth'
OUTPATH='work_dirs/pstr_results_custom_clb.pkl'

echo "Running PSTR test on custom dataset..."

CUDA_VISIBLE_DEVICES=4 python ./tools/test.py ${CONFIGPATH} ${MODELPATH} --eval bbox --out ${OUTPATH}
echo '------------------------'
echo 'Evaluating custom results...'
python ./tools/test_results_custom.py ${OUTPATH} | tee work_dirs/pstr_results_custom_clb.txt
