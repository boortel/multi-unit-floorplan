#!/usr/bin/env bash
# Resolution diagnostics + boundary metrics (inference only, no retraining):
#   1. CubiCasa5k test, every fold model of the 6 reported k-fold runs (kfold_patch/eval_cubicasa_fullres.py:
#      std check, full-resolution scoring, anti-aliased input, tiled original size, boundary metrics; saves predictions)
#   2. zero-shot R3D / CVC-FP / WAFFLE boundary metrics (kfold_patch/eval_boundary_cross.py zeroshot)
#   3. fine-tuned runs (frozen, unfrozen, MLSTRUCT-FP s40) boundary metrics (eval_boundary_cross.py finetune)
# One queue served by LANES_PER_GPU lanes per GPU; finished jobs are skipped, so the script can be re-run.
# Env: GPUS (default "2 3"), LANES_PER_GPU (default 3), BOUNDARY_WORKERS (CPU processes per job, default 6),
#      SKIP (bash regex on the job name; matching jobs are left out, e.g. SKIP=zeng).
cd "$(dirname "$0")/.."
export TF_FORCE_GPU_ALLOW_GROWTH=true BOUNDARY_WORKERS=${BOUNDARY_WORKERS:-6}
GPUS=${GPUS:-2 3}; LANES_PER_GPU=${LANES_PER_GPU:-3}
OUT=results/fullres_boundary; LOGS=logs/fullres_boundary; mkdir -p $OUT $LOGS

RUNS="test_kfold_cab1_EfficientNetV2M_20261014-122132 test_kfold_cab2_EfficientNetV2M_20261014-120852
test_kfold_cab1_EfficientNetB4_20261014-140050 test_kfold_cab2_EfficientNetB4_20260908-075647
test_kfold_cubicasa5k_VGG16_20260908-072527 test_kfold_zeng_VGG16_20260908-071630"
Q=$LOGS/queue.txt; : > $Q
for r in $RUNS; do for k in 0 1 2 3 4 5 6 7 8 9; do
  echo "$OUT/cubicasa/${r}_fold$k.json|cubi_${r}_f$k|python kfold_patch/eval_cubicasa_fullres.py $r --folds $k --save-pred" >> $Q
done; done
for r in $RUNS; do  # done marker = last fold
  echo "$OUT/zeroshot/${r}_fold9.json|zs_$r|python kfold_patch/eval_boundary_cross.py zeroshot $r" >> $Q
done
for f in results/finetune/*.json results/finetune_unfrozen/*.json results/mlstruct/finetune/mlstruct-s40_*.json; do
  g=$(basename $(dirname $f)); [ $g = finetune ] && [[ $f == results/mlstruct/* ]] && g=mlstruct_s40
  echo "$OUT/$g/$(basename $f)|${g}_$(basename $f .json)|python kfold_patch/eval_boundary_cross.py finetune $f" >> $Q
done
echo "$(wc -l < $Q) jobs queued"

NEXT=$LOGS/queue.next; echo 0 > $NEXT
lane() { # gpu
  while true; do
    i=$(flock $NEXT -c "i=\$(cat $NEXT); echo \$((i+1)) > $NEXT; echo \$i")
    line=$(sed -n "$((i+1))p" $Q); [ -z "$line" ] && return
    IFS='|' read -r done name cmd <<< "$line"
    if [ -f "$done" ]; then echo "skip $name"; continue; fi
    if [ -n "$SKIP" ] && [[ $name =~ $SKIP ]]; then echo "skip (SKIP) $name"; continue; fi
    echo "$(date +%F' '%T) gpu$1 start $name"
    CUDA_VISIBLE_DEVICES=$1 $cmd > $LOGS/$name.log 2>&1 && st=ok || st=FAILED
    echo "$(date +%F' '%T) gpu$1 $st $name"
  done
}
for g in $GPUS; do for l in $(seq $LANES_PER_GPU); do lane $g & sleep 20; done; done
wait
echo "fullres/boundary finished"
