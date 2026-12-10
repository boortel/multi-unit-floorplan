#!/usr/bin/env bash
# Score fine-tuned models on the CubiCasa5k test set (forgetting check), kfold_patch/eval_finetuned_on_cubicasa.py.
# Fixed unfrozen runs at the selected LR first (R3D, CVC-FP, WAFFLE), then the frozen-backbone runs.
# LANES processes on GPU share the job list round-robin; finished models are skipped, so re-running resumes.
# Env: GPU (default 0), LANES (default 3). Output: results/finetune_on_cubicasa/, logs/finetune_on_cubicasa/.
cd "$(dirname "$0")/.."
export TF_FORCE_GPU_ALLOW_GROWTH=true
GPU=${GPU:-0}; LANES=${LANES:-3}; LOGS=logs/finetune_on_cubicasa; mkdir -p $LOGS
mapfile -t J < <(ls results/lossscale/r3d/lr1e-4/*.json results/cvc_lr_es/lr1e-4/*.json \
                    results/lossscale/waffle/lr1e-4/*.json results/finetune/{r3d,cvc,waffle}_*.json)
echo "$(date '+%F %T') ${#J[@]} models, $LANES lanes on GPU $GPU"
for l in $(seq 0 $((LANES - 1))); do
  sub=(); for i in "${!J[@]}"; do [ $((i % LANES)) -eq $l ] && sub+=("${J[$i]}"); done
  CUDA_VISIBLE_DEVICES=$GPU python -u kfold_patch/eval_finetuned_on_cubicasa.py "${sub[@]}" > $LOGS/lane$l.log 2>&1 &
  sleep 20
done
wait
echo "$(date '+%F %T') all done"
