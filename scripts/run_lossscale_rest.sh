#!/usr/bin/env bash
# Rerun the backbone-unfrozen fine-tuning of WAFFLE, R3D and MLSTRUCT-FP (s40) with the training fix found on
# CVC-FP (2026-12, see scripts/run_cvc_lr_es.sh): Adam in a LossScaleOptimizer (the checkpoints compute in
# mixed_float16; without it fp16 gradients underflow), checkpoint / LR reduction / early stopping on val mean IoU
# (foreground classes), patience 25, no stop before epoch 20, max 300 epochs.
# LR candidates: WAFFLE 1e-4 / 3e-5, R3D 1e-4 / 1e-5, MLSTRUCT-FP 1e-4 / 3e-5. The LR is always chosen on
# validation (kfold_patch/pick_lr_on_val.py), never on test.
# MLSTRUCT-FP, cheaper protocol: phase A runs both LRs on split 0 only; phase B runs splits 1-4 with the LR that
# had the higher split-0 best val mean IoU (per model x backbone).
# One job queue served by LANES lanes on each GPU in GPUS; finished jobs (result JSON present) are skipped, so re-running the
# script resumes. A job that fails (e.g. OOM) is retried once at the end of its phase.
# Env: GPUS (space-separated, default "$GPU" or 2), LANES per GPU (default 2). Output: results/lossscale/<dataset>/lr<lr>/, models/lossscale/...,
# logs/lossscale/. Summary: python kfold_patch/summarize_lossscale.py
cd "$(dirname "$0")/.."
export TF_FORCE_GPU_ALLOW_GROWTH=true
GPUS=${GPUS:-${GPU:-2}}; LANES=${LANES:-2}
R=results/lossscale; M=models/lossscale; LOGS=logs/lossscale; mkdir -p $LOGS
FIX="--unfreeze --loss_scale --monitor val_miou --min_epochs 20 --patience 25 --epochs 300"
declare -A CK=(  # same starting checkpoints as run_finetune_cross.sh / run_mlstruct.sh
  [cab1:EfficientNetB4]="models/cab1_cab1_hpo_trial52_b4_EfficientNetB4_16,32,64,128,256_cubicasa5k_20261004-120619/9"
  [cab1:EfficientNetV2M]="models/cab1_cab1_hpo_trial21_v2m_EfficientNetV2M_16,32,64,128,256_cubicasa5k_20261005-034025/1"
  [cab2:EfficientNetB4]="models/cab2_cab2_eval_cubicasa_b4_EfficientNetB4_32,64,128,256,512_cubicasa5k_20260831-123736/3"
  [cab2:EfficientNetV2M]="models/cab2_cab2_hpo_trial32_v2m_EfficientNetV2M_16,32,64,128,256_cubicasa5k_20261012-201652/4"
)
KEYS="cab1:EfficientNetB4 cab1:EfficientNetV2M cab2:EfficientNetB4 cab2:EfficientNetV2M"

job() {  # ds lr model backbone split -> queue line "<done-glob>|<log name>|<command>"
  local ds=$1 lr=$2 m=$3 b=$4 k=$5 out=$R/$1/lr$2 pre=$1 extra=""
  [ $ds = mlstruct ] && { pre=mlstruct-s40; extra="--scale s40 --steps_per_epoch 500"; }
  echo "$out/${pre}_${m}_${b}_split${k}_*.json|${ds}_lr${lr}_${m}_${b}_split${k}|python kfold_patch/finetune_cross_dataset.py --model $m --backbone $b --checkpoint ${CK[$m:$b]} --dataset $ds --split $k --lr $lr --out $out --models_out $M/$ds/lr$lr $FIX $extra"
}

run_queue() {  # $1 = queue file; LANES lanes per GPU in $GPUS pull jobs in order
  local Q=$1 NEXT=$1.next; echo 0 > $NEXT
  lane() {  # $1 = GPU id
    local GPU=$1
    while true; do
      local i line done name cmd
      i=$(flock $NEXT -c "i=\$(cat $NEXT); echo \$((i+1)) > $NEXT; echo \$i")
      line=$(sed -n "$((i+1))p" $Q); [ -z "$line" ] && return
      IFS='|' read -r done name cmd <<< "$line"
      if compgen -G "$done" > /dev/null; then echo "skip $name"; continue; fi
      echo "$(date '+%F %T') gpu$GPU start $name"
      CUDA_VISIBLE_DEVICES=$GPU $cmd > $LOGS/$name.log 2>&1
      compgen -G "$done" > /dev/null && st=ok || st=FAILED
      echo "$(date '+%F %T') gpu$GPU $st $name"
    done
  }
  for l in $(seq $LANES); do for g in $GPUS; do lane $g & sleep 30; done; done
  wait
}

phase() {  # $1 = queue file: run it, then once more to retry failures (finished jobs are skipped)
  echo "$(date '+%F %T') phase $(basename $1): $(wc -l < $1) jobs"
  run_queue $1; run_queue $1
}

# Phase A: MLSTRUCT-FP split 0 at both LRs first (longest jobs), then R3D, then WAFFLE.
QA=$LOGS/queue_A.txt; : > $QA
for lr in 1e-4 3e-5; do for key in $KEYS; do job mlstruct $lr ${key%:*} ${key#*:} 0; done; done >> $QA
for lr in 1e-4 1e-5; do for key in $KEYS; do job r3d $lr ${key%:*} ${key#*:} 0; done; done >> $QA
for lr in 1e-4 3e-5; do for k in 0 1 2 3 4; do for key in $KEYS; do job waffle $lr ${key%:*} ${key#*:} $k; done; done; done >> $QA
phase $QA

# Phase B: MLSTRUCT-FP splits 1-4 at the LR chosen on split-0 validation, per model x backbone.
QB=$LOGS/queue_B.txt; : > $QB
for key in $KEYS; do m=${key%:*}; b=${key#*:}
  lr=$(python kfold_patch/pick_lr_on_val.py mlstruct $m $b --splits 0) || { echo "no LR choice for $key"; continue; }
  echo "$(date '+%F %T') mlstruct $key: LR $lr chosen on split-0 val"
  for k in 1 2 3 4; do job mlstruct $lr $m $b $k; done >> $QB
done
phase $QB
python kfold_patch/summarize_lossscale.py > /dev/null && echo "summary: $R/SUMMARY.md"
echo "$(date '+%F %T') all done"
