#!/usr/bin/env bash
# Validation-tuned room-recovery post-processing (kfold_patch/room_postproc.py). Inference only.
# 1) val predictions of fold models 0-2 of each run on their own val folds, 2) official checkpoint on cubicasa5k_val,
# (official: PyTorch venv, see results/archive/HANDOVER_2026-11_fullres_boundary.md; TORCH_PY overrides), 3) grid on val -> test (CPU). Resumable. Env: GPU (default 3), FOLDS (default "0 1 2").
cd "$(dirname "$0")/.."
export TF_FORCE_GPU_ALLOW_GROWTH=true
GPU=${GPU:-3}; FOLDS=${FOLDS:-0 1 2}; LOGS=logs/room_postproc; mkdir -p $LOGS
for run in test_kfold_cab1_EfficientNetV2M_20261014-122132 test_kfold_cab2_EfficientNetV2M_20261014-120852 \
           test_kfold_cab1_EfficientNetB4_20261014-140050 test_kfold_cab2_EfficientNetB4_20260908-075647 \
           test_kfold_cubicasa5k_VGG16_20260908-072527 test_kfold_zeng_VGG16_20260908-071630; do
  CUDA_VISIBLE_DEVICES=$GPU python kfold_patch/room_postproc.py predict $run --folds $FOLDS > $LOGS/predict_$run.log 2>&1 \
    && echo "$(date +%F' '%T) predicted $run" || echo "$(date +%F' '%T) FAILED $run"
done
[ -f data/eval_cache/cubicasa_val.npz ] || python kfold_patch/room_postproc.py cache val > $LOGS/cache_val.log 2>&1
[ -f data/predictions/cubicasa_val/official_cubicasa5k/val.npz ] || CUDA_VISIBLE_DEVICES=$GPU ${TORCH_PY:-~/torchvenv/bin/python} kfold_patch/eval_official_cubicasa5k.py \
  --model-src data/cubicasa5k/official_src --save-pred --save-pred-set cubicasa_val > $LOGS/official_val.log 2>&1
python kfold_patch/room_postproc.py tune > $LOGS/tune.log 2>&1 && echo "summary: results/reconstruction/postproc/SUMMARY.md"
