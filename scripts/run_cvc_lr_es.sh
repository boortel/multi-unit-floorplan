#!/usr/bin/env bash
# CVC-FP fine-tuning with the training / early-stopping fix (2026-12): backbone unfrozen, Adam wrapped in a
# LossScaleOptimizer (the checkpoints compute in mixed_float16; without loss scaling fp16 gradients underflow and
# CAB2 B4 stalled at epoch 4-6, see logs/cvc_lr_es/diagnostic/), checkpoint / LR reduction / early stopping on val
# mean IoU (walls + openings) with patience 25 and no stop before epoch 20, max 300 epochs.
# Two LRs on the same protocol (1e-4 first, then 3e-5); the LR is chosen per model on pooled *validation* mIoU
# (kfold_patch/summarize_cvc_lr_es.py), not on test. Env: GPU_CAB1 / GPU_CAB2 (default 0 / 3), LRS.
cd "$(dirname "$0")/.."
export TF_FORCE_GPU_ALLOW_GROWTH=true UNFREEZE=1 DATASETS=cvc EPOCHS=300
export FT_ARGS="--monitor val_miou --loss_scale --min_epochs 20 --patience 25"
export GPU_CAB1=${GPU_CAB1:-0} GPU_CAB2=${GPU_CAB2:-3}
for lr in ${LRS:-1e-4 3e-5}; do
  echo "$(date +%F' '%T) start LR $lr"
  LR=$lr OUT=results/cvc_lr_es/lr$lr MODELS_OUT=models/cvc_lr_es/lr$lr bash scripts/run_finetune_cross.sh
done
python kfold_patch/summarize_cvc_lr_es.py > /dev/null && echo "summary: results/cvc_lr_es/SUMMARY.md"
