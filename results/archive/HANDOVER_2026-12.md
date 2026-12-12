# Handover: follow-up work of 2026-12-01 / 02 (before the container rebuild)

> **Archived 2026-12-12.** Historical handover, not maintained. Open work: [`TODO.md`](../../TODO.md); current results: [`OVERVIEW_all_datasets.md`](../OVERVIEW_all_datasets.md), [`COMPARISON_paper_sota.md`](../COMPARISON_paper_sota.md); run index: [`EXPERIMENT_REGISTRY.md`](../EXPERIMENT_REGISTRY.md).

Written 2026-12-02 ~13:30 UTC; updated 2026-12-03 ~13:00 UTC (rerun progress, docs, disk cleanup) and 2026-12-10 (MLSTRUCT-FP final, CubiCasa forgetting check, §4c; R2V image list; second container rebuild).
**The checklist for after the rebuild is [`TODO.md`](../../TODO.md)** (repo root). Covers the "suggested order of work" items 2, 3, 5, 7 and 8 of
`results/COMPARISON_paper_sota.md` §7b, and the retraining with the loss-scale fix that followed.
**Nothing below is committed yet** (see "Uncommitted files" at the end).

## 0. State at a glance

| Item | Status | Where |
|---|---|---|
| CVC-FP training / early-stopping fix + LR 1e-4 (items 2, 8) | ✅ done, written into the docs | `results/cvc_lr_es/SUMMARY.md` |
| Room recovery post-processing (item 5) | ✅ done, written into the docs | `results/reconstruction/postproc/SUMMARY.md` |
| Loss ablation, second seed (item 7) | ⏹ **stopped by user**, 4 of 20 runs complete, not evaluated | `models/cab*_lossabl_cab*_*_s2_*`, `logs/loss_ablation/` |
| MLSTRUCT-FP threshold tuning (item 3) | ⏹ **stopped by user**, 25 of 40 jobs (all 20 s40, 5 native); pre-fix models, documented as such | `results/threshold_tuning/mlstruct/`, `threshold_tuning/SUMMARY.md` |
| R3D + WAFFLE retraining with the fix | ✅ done (phase A, 48 runs), written into the docs 2026-12-03 | `results/lossscale/SUMMARY.md` |
| MLSTRUCT-FP s40 retraining with the fix | ✅ done 2026-12-04 09:15 UTC (24 runs, all OK), final 5-fold numbers written into the docs 2026-12-10 | `results/lossscale/mlstruct/`, `results/mlstruct/SUMMARY.md` §3c |
| CubiCasa forgetting check (§7b item 10) | ✅ done 2026-12-03 (88 models), written into the docs 2026-12-10 | `results/finetune_on_cubicasa/SUMMARY.md`, COMPARISON §7c |
| R2V / LIFULL image list (new dataset, access granted 2026-12-10) | ✅ list of the 1,279 annotated images prepared; images still to be copied, masks / split / runs to do (TODO.md §2) | `data/r2v/`, `docs/R2V_DATA.md`, `docs/r2v_lifull_images.txt` |
| Model cleanup | ✅ 79 superseded / orphaned model folders deleted 2026-12-03 (12 GB); unselected-LR and pre-fix MLSTRUCT-FP native models plus old training logs deleted 2026-12-10 (8.3 GB) | `logs/deleted_models_2026-12-03.txt`, `logs/deleted_2026-12-10.txt`, REGISTRY §6 |

## 1. The key finding: fp16 gradient underflow in all fine-tuning

The CubiCasa checkpoints compute in `mixed_float16`. `kfold_patch/finetune_cross_dataset.py` trained them with
plain Adam, without a `LossScaleOptimizer`, so small fp16 gradients underflowed to zero and training stalled.
That is why CAB2 B4 stopped at epoch 4–6 on CVC-FP. It was not an early-stopping problem. Diagnosis on CVC
split 0, best val mIoU: 65.9 @ ep 8 (old) vs 75.4 (fix, LR 3e-5) vs 76.7 (fix, LR 1e-4). Logs are in
`logs/cvc_lr_es/diagnostic/`.

**Every fine-tuning run in the repo before 2026-12-01 has this bug**: R3D, CVC-FP, WAFFLE and MLSTRUCT-FP, frozen
and unfrozen. WAFFLE (best epochs 3–70) and MLSTRUCT-FP CAB2 (best epochs 6–22) show the same stall pattern.

New flags in `finetune_cross_dataset.py`:
- `--loss_scale`: wraps Adam in `tf.keras.mixed_precision.LossScaleOptimizer`.
- `--monitor val_miou`: a new `ValMIoU` callback computes val mean IoU over the foreground classes. Checkpoint,
  ReduceLROnPlateau and EarlyStopping all follow it.
- `--min_epochs N`: `start_from_epoch` for EarlyStopping.
- The result JSON gains `best_epoch`, `monitor`, `loss_scale`, `min_epochs`, `patience` and `history`.

Also fixed: a `cc0a1df` regression. `subset()` now uses `tf.ensure_shape` because `augment()` needs a static mask
channel count; without it R3D, CVC and WAFFLE fine-tuning crashed.

The standard "fixed" protocol is: `--unfreeze --loss_scale --monitor val_miou --min_epochs 20 --patience 25
--epochs 300`, with the LR chosen on **validation** only.

## 2. Finished work

### 2a. CVC-FP (`scripts/run_cvc_lr_es.sh` → `results/cvc_lr_es/lr{1e-4,3e-5}/`, `kfold_patch/summarize_cvc_lr_es.py`)

Test mean IoU, pooled over the 5 splits (walls / openings):

| | CAB1 B4 | CAB1 V2M | CAB2 B4 | CAB2 V2M |
|---|---|---|---|---|
| Previous (LR 3e-5, no fix) | 76.7 | 79.8 | 66.3 | 77.1 |
| Fix only, LR 3e-5 | 78.0 | 79.9 | 79.4 | 80.8 |
| **Fix, LR 1e-4 (selected on val for all 4)** | **81.4** (84.0 / 78.9) | **82.6** (84.3 / 80.9) | **82.2** (84.2 / 80.2) | **82.7** (84.5 / 80.8) |

The walls gap to Kratochvila et al. is now −6.5 IoU (84.5 vs 91), down from −8.4. These results are already
written into `COMPARISON_paper_sota.md` (§3c, §6, §7, §7b items 2 and 8), `OVERVIEW_all_datasets.md` and
`EXPERIMENT_REGISTRY.md`.

### 2b. Room recovery (`kfold_patch/room_postproc.py`, `scripts/run_room_postproc.sh`)

The closing size and minimum room area are chosen per model on **validation** predictions only (fold models 0–2
on their own val folds; the official checkpoint on `cubicasa5k_val`), then applied once to test.

Test room F1, default → tuned:

| Model | Default | Tuned |
|---|---|---|
| Official checkpoint | 65.4 | 72.5 |
| CAB2 V2M | 46.8 | 70.0 ± 0.3 |
| CAB1 V2M | 57.3 | 68.8 ± 0.4 |
| CAB1 B4 | 47.5 | 65.4 ± 11.8 |
| CAB2 B4 | 25.3 | 53.0 ± 6.7 |

The gap to the official checkpoint shrinks from 8.1 to 2.5 F1. This is written into COMPARISON §1c, §6 and §7b
item 5, the REGISTRY (§5e) and `fullres_boundary/SUMMARY.md` §4. The generator
`kfold_patch/summarize_fullres_boundary.py` was also updated, so regenerating keeps the note.

The official model's val predictions need the PyTorch venv `~/torchvenv`. It lives outside the repo and **will be
gone after the rebuild**; the recipe is in `results/archive/HANDOVER_2026-11_fullres_boundary.md`. The predictions it produced
are already saved in `data/predictions/cubicasa_val/official_cubicasa5k/`.

## 3. Stopped work (by user request)

### 3a. Loss ablation, seed 2

**Dropped 2026-12-10 (user decision):** it will not be finished or evaluated. The notes below are kept as a record,
and all six model dirs are kept (≈ 0.5 GB). §7b item 7 (single-seed loss ablation) stays as a stated limitation.

`train_config.py` now honours `seed` in the config: seed + 1000 × fold. Before this, no training run was seeded.
The configs are `configs/kfold/loss_ablation/{cab1,cab2}_{auf,full}_s2.py`:
- `auf_s2` = L1, AUF loss only;
- `full_s2` = L3, the champion config;
- both use `seed=2`.

The runner is `VARIANTS="auf_s2 full_s2" GPU_A=.. GPU_B=.. bash scripts/run_loss_ablation.sh`.

- **Complete (100 epochs):** cab1 auf_s2 folds 0 and 1; cab2 auf_s2 fold 0; cab2 full_s2 fold 0.
- **Interrupted, but a `saved_model.pb` exists:**
  - cab1 full_s2 fold 1, stopped at epoch 67:
    `models/cab1_lossabl_cab1_full_s2_v2m_EfficientNetV2M_16,32,64,128,256_cubicasa5k_20261202-020707/1/`
  - cab2 auf_s2 fold 1, stopped at epoch 34:
    `models/cab2_lossabl_cab2_auf_s2_v2m_EfficientNetV2M_16,32,64,128,256_cubicasa5k_20261202-054743/1/`

  `done_already()` in the runner would wrongly skip these two, so **delete or rename them before resuming**.
- **Never trained:** cab1 full_s2 fold 0. It ran out of memory at startup because the GPU was shared;
  `models/..._20261201-201640/0/` is partial.
- Not evaluated yet. `kfold_patch/eval_loss_ablation.py` would need extending for the `_s2` variants. The only
  complete same-seed L1 vs L3 pair is CAB2 fold 0.
- About 5–6 h per run on a shared A100. The `full_s2` config needs more GPU memory than `auf`.

### 3b. MLSTRUCT-FP threshold tuning

**Done 2026-12-11 on the fixed models** (CVC-FP and MLSTRUCT-FP, 40/40, `results/threshold_tuning/fixed/`; REGISTRY §5c, COMPARISON §5b). The text below describes the earlier, pre-fix pass.

`scripts/run_threshold_tuning.sh` with `SRCS=...mlstruct...` completed 25 of 40 jobs into
`results/threshold_tuning/mlstruct/`. It was stopped because those MLSTRUCT-FP models predate the loss-scale fix.
The thresholds are model-specific, so the tuning must be **redone on the retrained models** (§4).

For the same reason, the CVC-FP threshold results in `results/threshold_tuning/SUMMARY.md` (+0.2 to +0.6) belong
to the old CVC runs, not to the fixed ones now reported.

## 4. Running: WAFFLE + R3D + MLSTRUCT-FP s40 with the fix (GPUs 2 + 3)

This started on GPU 2 only, two jobs at a time, with the cheaper MLSTRUCT-FP protocol. After the rebuild the user
asked for two GPUs: the runner now takes `GPUS="2 3"` (`LANES` per GPU, all lanes share one queue; `GPU=` still
works) and was restarted on GPUs 2 and 3 with 2 lanes each, i.e. 4 jobs at a time.

- Runner: `scripts/run_lossscale_rest.sh`, started 2026-12-02 07:45. Runner log `logs/lossscale_runner.log`, job
  logs `logs/lossscale/`.
- Output: `results/lossscale/<dataset>/lr<lr>/*.json`, with models in `models/lossscale/`.
- **Phase A (56 jobs):**
  - MLSTRUCT-FP s40 split 0 at LR 1e-4 and 3e-5 (8 jobs);
  - R3D at LR 1e-4 and 1e-5 (8 jobs);
  - WAFFLE at LR 1e-4 and 3e-5 on 5 splits (40 jobs).
- **Phase B (16 jobs):** MLSTRUCT-FP splits 1–4, each model × backbone at the LR with the higher split-0 best val
  mIoU, picked by `kfold_patch/pick_lr_on_val.py`.
- Failed jobs are retried once per phase. Jobs that have a result JSON are skipped, so the runner is resumable.
- Summary: `python kfold_patch/summarize_lossscale.py` → `results/lossscale/SUMMARY.md`. It shows previous,
  both LRs and the val-selected LR. Its "previous" rows reproduce the documented numbers.

**Progress at rebuild:** 1 job done; 2 in flight, which will be lost and rerun from scratch:
- mlstruct lr1e-4 cab1 V2M split 0, at epoch ~114, best val mIoU 0.820;
- mlstruct lr1e-4 cab2 B4 split 0, just started.

**First result**, MLSTRUCT-FP s40, CAB1 B4, split 0:

| | Wall IoU | mIoU (bg + wall) | Wall prec / rec | Best / last epoch | Run time |
|---|---|---|---|---|---|
| Old | 74.2 | 86.7 | 77.3 / 95.0 | 22 / 47 | 57 min |
| New (fix, LR 1e-4) | **81.2** | **90.3** | 82.8 / 97.7 | 93 / 118 | 309 min |

So most of the MLSTRUCT-FP over-segmentation (item 3) was the training bug, not the threshold.

**Restarted 2026-12-02 13:36** (it resumes and skips finished jobs; use the same command for any later restart):

```bash
cd /workspaces/multi-unit-floorplan
GPUS="2 3" LANES=2 setsid nohup bash scripts/run_lossscale_rest.sh >> logs/lossscale_runner.log 2>&1 < /dev/null &
```

After the rebuild the GPUs were visible again, TF 2.13.1 saw them, and `/workspaces` had 53 GB free.

**Time estimate (per job, shared GPUs; the original 1-GPU total was about 3 days, so roughly 1.5 days with 2 GPUs):**
- MLSTRUCT-FP s40: about 5 h per run;
- WAFFLE: about 35 min per run;
- R3D: about 1.2 h per run;

Four CVC-sized jobs on one GPU ran out of memory, so keep LANES=2. Two MLSTRUCT-FP jobs use about 34 of 40 GB.

Just before the rebuild, `nvidia-smi` failed with "Failed to initialize NVML: Unknown Error" while the jobs were
still running. Check that the GPUs are visible after the rebuild before restarting.

## 4b. Progress and docs update (2026-12-03)

- Phase A finished at 07:01 UTC, all 56 jobs OK. `pick_lr_on_val.py` chose LR 1e-4 for all four MLSTRUCT-FP models;
  phase B (16 jobs, ~4–5 h each, 4 at a time) should finish around early 2026-12-04.
- R3D (mean IoU 84.3–85.6, +1.8 to +3.8) and WAFFLE (58.4–61.6; CAB1 +2.8 / +5.8, CAB2 unchanged) are final and
  written into COMPARISON (§0 protocol note, §2b, §2c, §3c LR history, §4, §4b, §6, §7, §7b, Summary), OVERVIEW
  (new table "Fine-tuning with the training fix", R3D / WAFFLE SOTA tables, summary) and REGISTRY (§5).
- MLSTRUCT-FP is written in as **interim, split 0 only**, always compared on the same split: wall IoU 81.2–82.3
  for all four models (+2.6 to +18.2), precision 82.8–84.0. COMPARISON §5b has a split-0 table and §6 / §7 have
  rows marked interim; OVERVIEW §2 has italic interim rows; REGISTRY §5b has a paragraph.
- Generators changed so the summaries fill in as splits finish: `summarize_mlstruct.py` has a new §3c (fixed runs,
  with a "previous, same splits" row while incomplete, and 5-fold rows in §4 once complete);
  `summarize_lossscale.py` adds "previous, same splits" rows; `summarize_threshold.py` marks all its results as
  pre-fix. `threshold_tuning/SUMMARY.md` now also shows the stopped Dec 1–2 MLSTRUCT-FP pass: on the pre-fix models
  tuning gave +1.8 to +4.0 wall IoU on s40 (5/5 splits); the old "one split, +1.8" statements were corrected.
- `docs/ABLATION_PLAN.md` §14 documents the stopped seed-2 loss ablation.
- Not updated: `ALL_DATASETS_tables.md` (generated by `summarize_all_datasets.py`, still pre-fix unfrozen rows).

## 4c. Final MLSTRUCT-FP and CubiCasa forgetting (2026-12-10)

- Phase B finished 2026-12-04 09:15 UTC, no errors. MLSTRUCT-FP s40, 5-fold CV, LR 1e-4, pre-fix → fixed wall IoU:
  CAB1 B4 75.9 → 81.9, CAB1 V2M 76.6 → 82.1, CAB2 B4 65.9 → 83.1, CAB2 V2M 71.9 → 83.1; precision 83.8–84.9,
  recall 97.3–97.6, mIoU 90.7–91.3 (v1: 83 wall IoU; Paek: 92 mIoU). All "interim" entries were replaced:
  COMPARISON §5b (fixed rows in the main table, pre-fix → fixed table, comments), §6, §7, §7b item 3, Summary;
  OVERVIEW summary and §2; REGISTRY §5b.
- CubiCasa forgetting: `kfold_patch/eval_finetuned_on_cubicasa.py` + `scripts/run_finetune_on_cubicasa.sh`
  (GPU 0, 3 lanes, 88 models, 13:08–14:40 UTC on 2026-12-03), summary `kfold_patch/summarize_finetune_on_cubicasa.py`
  → `results/finetune_on_cubicasa/SUMMARY.md`. Mean change vs the starting checkpoint: walls IoU −11 to −18
  (frozen) and −15 to −27 (unfrozen, fixed), 6-class foreground mIoU −22 to −37, stairs → ~0. Written into
  COMPARISON §7b item 10 + new §7c + Summary, OVERVIEW summary, REGISTRY §5f.

## 4d. WAFFLE openings diagnosis and gap-aware score (2026-12-11/12)

The 40–46 openings IoU is mainly inconsistent opening labels in the benchmark (`results/waffle_openings/FINDINGS.md`).
A gap-aware score that forgives the extent of an opening where label and prediction mark the same wall breach
(`kfold_patch/waffle_gap_aware.py` → `GAP_AWARE.md`, CPU only) gives openings IoU 53.1–58.0 (T = 8) / 60.4–65.0
(T = 16) and opening-site F1 67–70. It is a diagnostic, not used in the result tables. REGISTRY §5h, COMPARISON §4.

## 5. What is left to do

(Superseded as a checklist by [`TODO.md`](../../TODO.md); kept for detail.)

1. ~~Replace the interim MLSTRUCT-FP numbers~~ (done 2026-12-10, §4c).
2. ~~Redo the threshold tuning on the fixed models~~ (done 2026-12-11, REGISTRY §5c): MLSTRUCT-FP (`results/lossscale/mlstruct/lr<chosen>/`) and
   CVC-FP (`results/cvc_lr_es/lr1e-4/`). `scripts/run_threshold_tuning.sh` takes `SRCS=`.
   `kfold_patch/tune_threshold.py` reads the `weights` path from the JSON.
3. Optional:
   - MLSTRUCT-FP native resolution with the fix (about 7 h per run);
   - the frozen-backbone rows (still pre-fix; leave them with a note or rerun);
   - CVC-FP without photometric augmentation.
4. ~~Loss ablation seed 2: finish or drop it (§3a).~~ Dropped 2026-12-10; §7b item 7 stays as a limitation.
5. Optionally extend `summarize_all_datasets.py` with the fixed runs and regenerate `ALL_DATASETS_tables.md`.
6. ~~Delete the unselected-LR checkpoints~~ (done 2026-12-10, REGISTRY §6 "Disk cleanup (Dec 10, 2026)"; also deleted: pre-fix MLSTRUCT-FP native models and the old CubiCasa training / HPO logs). Was: the unselected-LR checkpoints in `models/lossscale/` (WAFFLE 3e-5, R3D 1e-5,
   MLSTRUCT-FP 3e-5; about 5 GB) can be deleted.

## 6. Environment notes

- GPUs are shared with other users (often at 100% utilisation). Jobs slow down and can run out of memory when a
  GPU fills up.
- `/workspaces` is a 7 TB volume shared with other users and is at 100% use: 42 GB free on 2026-12-02, 15 GB on
  2026-12-03 even after we deleted 12 GB of models (REGISTRY §6, "Disk cleanup (Dec 3, 2026)"). The repo uses
  about 66 GB (models 33, data 32). The rest of phase B needs about 3 GB. On 2026-12-10 `/workspaces` showed as a 1.8 TB volume with 477 GB free, so disk is no longer tight.
- 2026-12-10: `nvidia-smi` fails with `Failed to initialize NVML: Unknown Error` (before the rebuild); check the GPUs first.
- `scripts/run_lossscale_rest.sh` now takes `GPUS="2 3"` (lanes per GPU, one shared queue); `GPU=` still works.
- Lost on rebuild:
  - `~/torchvenv`: recreate it with the recipe in `results/archive/HANDOVER_2026-11_fullres_boundary.md`;
  - the Claude memory note `~/.claude/projects/.../memory/followups-2026-12.md`; this file replaces it;
  - the scratchpad helper scripts in `/tmp`, which are no longer needed.
- Do not edit a bash runner while it is running: bash reads the script by offset.

## 7. Uncommitted files (commit before or after the rebuild; `/workspaces` is a persistent mount)

- **Modified:**
  - `kfold_patch/eval_official_cubicasa5k.py`: `--save-pred-set`;
  - `kfold_patch/finetune_cross_dataset.py`: the fix flags and the regression fix;
  - `kfold_patch/summarize_fullres_boundary.py`;
  - `train_config.py`: seed support;
  - `scripts/run_finetune_cross.sh`: `FT_ARGS`, log dir;
  - `scripts/run_loss_ablation.sh`: comment only;
  - `scripts/run_threshold_tuning.sh`: `SRCS`;
  - `kfold_patch/summarize_mlstruct.py`, `summarize_threshold.py` (2026-12-03);
  - the docs: `results/COMPARISON_paper_sota.md`, `EXPERIMENT_REGISTRY.md`, `OVERVIEW_all_datasets.md`,
    `fullres_boundary/SUMMARY.md`, `mlstruct/SUMMARY.md`, `threshold_tuning/SUMMARY.md`, `docs/ABLATION_PLAN.md`.
- **New:**
  - scripts: `scripts/run_cvc_lr_es.sh`, `run_lossscale_rest.sh`, `run_room_postproc.sh`, `run_finetune_on_cubicasa.sh`;
  - `kfold_patch/`: `summarize_cvc_lr_es.py`, `summarize_lossscale.py`, `pick_lr_on_val.py`, `room_postproc.py`,
    `eval_finetuned_on_cubicasa.py`, `summarize_finetune_on_cubicasa.py`;
  - `TODO.md`, `docs/R2V_DATA.md`, `docs/r2v_lifull_images.txt` (2026-12-10; `data/r2v/` itself is git-ignored);
  - configs: `configs/kfold/loss_ablation/*_s2.py` and `generated/*_s2_f*.py`;
  - results: `results/cvc_lr_es/`, `results/lossscale/`, `results/finetune_on_cubicasa/`, `results/archive/HANDOVER_2026-12.md`, `results/reconstruction/postproc/`,
    `results/threshold_tuning/mlstruct/*.json`;
  - logs: `logs/lossscale/`, `logs/cvc_lr_es/`, `logs/lr1e-4/`, `logs/lr3e-5/`, `logs/deleted_models_2026-12-03.txt`, `logs/deleted_2026-12-10.txt`, `logs/finetune_on_cubicasa/`.
