# Handover: official checkpoint, resolution, boundary and reconstruction experiments

> **Archived 2026-12-12** (was `results/fullres_boundary/HANDOVER.md`). Historical handover, not maintained; everything in it has been committed. Results: [`fullres_boundary/SUMMARY.md`](../fullres_boundary/SUMMARY.md), COMPARISON §1c; the `~/torchvenv` recipe below is still the one to use.

Status as of 2026-11-27, 23:45: **all experiments done, docs updated.** Nothing below is committed (`git status` shows the new scripts and result folders as untracked).

## 0. Why the work stopped

On 2026-11-26 at about 13:00 the container lost GPU access: `nvidia-smi` fails with `Failed to initialize NVML: Unknown Error`, although `/dev/nvidia*` still exist. The four Zeng VGG16 CubiCasa jobs that started at that point hung for ~32 h after loading their models. The queue and those jobs were killed on 2026-11-27 (noted in `logs/fullres_boundary/run.log`). No finished result is affected: every finished job wrote its JSON before the failure, and the queue skips finished jobs on relaunch.

**First step after the container restart:** check that `nvidia-smi` works, and that GPUs 2 and 3 are the free ones (0 and 1 are used by other people).

**Update 2026-11-27 21:35:** the GPUs are back. The queue was relaunched on GPUs 2 and 3 (2 lanes each), with its output appended to `run.log`. The original launch command sent it to `/dev/null`, but the script logs only to stdout; fixed in §2. Progress: `grep -v ^skip logs/fullres_boundary/run.log | tail`.

**The Zeng VGG16 hang was not the GPU failure** (stack dump: `logs/fullres_boundary/zeng_hang/zeng_gpu.log`, untracked; probe scripts: `results/archive/zeng_hang_probes/`). After the restart, the Zeng VGG16 jobs hung again, while the other models ran normally. A `faulthandler` stack shows that a Zeng job blocks in the tiled-inference forward pass (`tiled_inference.py:74`) with 8 tiles of 768² on the GPU. The same call takes 7 s on the CPU, and batch 1 or 2 works on the GPU (about 6 s per plan). Fix: `TILE_BATCH[('zeng', 'VGG16')] = 1` in `kfold_patch/tiled_inference.py`, as already done for CAB2 B4. The 2026-11-26 hang was probably this same bug; the Zeng jobs started at the same time the GPU failed.

Current run: the queue runs with `SKIP=zeng` (a new env option of `run_fullres_boundary.sh`: a bash regex on job names). A chained script (session scratchpad, not kept: `chain_zeng.sh`) then relaunches the queue without SKIP, so only the Zeng jobs are left. It then runs both Zeng reconstructions and finally writes `ALL DONE` to `run.log`. If the container restarts before that, run the queue without SKIP and then the two reconstruction commands below.

**Update 2026-11-27 23:10:** first pass finished (111 jobs ok). Reproduction diffs are all ≤ 0.052 % of pixels (zero-shot max 0.052 %, CAB1 V2M fold 9 R3D; fine-tune ≈ 0.0003 %; CubiCasa ≤ 0.0008 %), i.e. GPU non-determinism only. Two MLSTRUCT s40 jobs (CAB1 V2M split 3, CAB2 V2M split 2) failed with GPU out-of-memory: two V2M 8-tile jobs shared one GPU. The chained Zeng relaunch retries them (it runs every job not yet finished).

**Do not kill jobs with `pkill -f <pattern>` from an interactive shell:** the pattern also matches the shell's own command line, so the shell gets killed too. Use `kill` with exact PIDs.

## 1. Scope (user decisions)

The task was the "what else should be tested" list, items 3, 4a, 4b, 6, 9, inference only, on GPUs 2 and 3:

| Item | What | Status |
|---|---|---|
| 3 | Official CubiCasa5K checkpoint through our evaluation | **done** |
| 4a | Score at full resolution (prediction upsampled to `mask.png`) | **done** |
| 4b | Tiled inference at original size | **done** |
| 6 | Boundary metrics (Boundary IoU, BF score, clDice) | **done** (CubiCasa, official, zero-shot, fine-tune frozen / unfrozen, MLSTRUCT s40) |
| 9 | Reconstruction (rooms, wall-graph nodes) | **done** (+ close 7 / min 500 sensitivity) |
| 2 | Retrained AC / attention ablation | **deferred** (in `results/ABLATION_inference.md` §7 and `docs/ABLATION_PLAN.md`) |
| 4c, 4d | Retraining with anti-aliased / aspect-kept downscaling, or at ~1,600 px | **deferred** (in `results/LITERATURE_REVIEW.md` item 3) |

Constraints from the user: commit only on request; do not propose threshold tuning again; move rather than delete files.

## 2. How to resume

```bash
cd /workspaces/multi-unit-floorplan
nvidia-smi                                   # must work; GPUs 2 and 3 free

# 1) the GPU queue (174 jobs; the 50 finished ones are skipped -> 124 left, ~3 h on 2 GPUs x 2 lanes)
GPUS="2 3" LANES_PER_GPU=2 nohup bash scripts/run_fullres_boundary.sh >> logs/fullres_boundary/run.log 2>&1 &   # the script logs to stdout only
#    progress:  grep -c " ok " logs/fullres_boundary/run.log ; grep FAILED logs/fullres_boundary/run.log
#    done when: grep -q "fullres/boundary finished" logs/fullres_boundary/run.log
#    3 lanes per GPU ran out of GPU memory before; keep 2.

# 2) reconstruction for the last run (CPU, a few minutes; the other runs are done)
python kfold_patch/eval_reconstruction.py --workers 48 data/predictions/cubicasa/test_kfold_zeng_VGG16_20260908-071630
python kfold_patch/eval_reconstruction.py --workers 48 --close 7 --min-room 500 data/predictions/cubicasa/test_kfold_zeng_VGG16_20260908-071630

# 3) tables
python kfold_patch/summarize_fullres_boundary.py      # -> results/fullres_boundary/SUMMARY.md
```

Checks after the queue (each log prints the deviation from the stored confusion matrices; all finished jobs so far are ≤ 0.002 %):

```bash
grep -h "std vs stored" logs/fullres_boundary/cubi_*.log | sort -k8 | tail -3
grep -h "diff" logs/fullres_boundary/zs_*.log logs/fullres_boundary/finetune*.log | sort | tail
```

**Official checkpoint (only if it has to be rerun; all its results exist).** It runs in a separate PyTorch venv, which lived in the session scratchpad and will probably be gone after the restart. Recreate it:

```bash
python3.9 -m venv ~/torchvenv && ~/torchvenv/bin/pip install -U pip
~/torchvenv/bin/pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
~/torchvenv/bin/pip install opencv-python-headless scipy==1.13.1 scikit-image==0.24.0 numpy==2.0.2
CUDA_VISIBLE_DEVICES=3 ~/torchvenv/bin/python kfold_patch/eval_official_cubicasa5k.py \
    --model-src data/cubicasa5k/official_src [--sets cubicasa_test ...] [--protocols std orig stdfull] [--save-pred]
```

The official network definition (`hg_furukawa_original.py`, plus `eval.py`, `svg_loader.py`, `house.py`, `metrics.py` for reference) from the CubiCasa5k GitHub repository is copied to `data/cubicasa5k/official_src/` (under the git-ignored `/data`). The checkpoint is `data/cubicasa5k/model_best_val_loss_var.pkl`.

## 3. Files

| Path | What |
|---|---|
| `scripts/run_fullres_boundary.sh` | GPU queue (CubiCasa 6 runs × 10 folds, zero-shot 6 runs, fine-tune frozen + unfrozen 88 JSONs, MLSTRUCT s40 20 JSONs); env `GPUS`, `LANES_PER_GPU`, `BOUNDARY_WORKERS` |
| `kfold_patch/eval_cubicasa_fullres.py` | per fold: reported protocol check, full-resolution scoring, anti-aliased / aspect-kept input, tiled original, boundary sums; `--save-pred` |
| `kfold_patch/eval_boundary_cross.py` | `zeroshot <run>` (R3D / CVC-FP / WAFFLE), `finetune <json>` (incl. MLSTRUCT at 40 px/m) |
| `kfold_patch/eval_official_cubicasa5k.py` | official checkpoint, protocols `std`, `orig`, `stdfull`, each ± 4-rotation TTA (PyTorch venv) |
| `kfold_patch/boundary_metrics.py` | Boundary IoU (d = 1, 3 px, 2 % diagonal), BF (t = 2, 5 px), clDice; pooled sums; process pool |
| `kfold_patch/eval_reconstruction.py` | rooms vs `model.svg` (IoU ≥ 0.5, Hungarian), wall-graph nodes (5 / 10 px); CPU |
| `kfold_patch/dump_eval_inputs.py` | `data/eval_cache/*.npz` = the exact inputs / labels of the reported numbers (CubiCasa with the old squash) |
| `kfold_patch/summarize_fullres_boundary.py` | writes `SUMMARY.md` (§1 official, §2 resolution, §3 boundary, §4 reconstruction) |
| `kfold_patch/export_results_csv.py` | earlier CSV export (does not include these new results yet) |
| `results/official_cubicasa5k/*.json` | official model, all sets and protocols |
| `results/fullres_boundary/cubicasa/*.json` | per run and fold (50 / 60 done) |
| `results/fullres_boundary/{zeroshot,finetune,finetune_unfrozen,mlstruct_s40}/` | created by the queue (not yet) |
| `results/reconstruction/*.json` | oracle, official, 5 runs |
| `data/predictions/cubicasa/<run>/fold<k>.npz` | saved label maps (git-ignored) |
| `logs/fullres_boundary/` | queue log `run.log`, per-job logs |

## 4. Findings so far

### 4.1 The D-2 fix never reached the CubiCasa models

The CubiCasa TFRecords (12 Aug 2026) predate the D-2 fix (8 Sep 2026). All reported CubiCasa models were trained and tested on plans with each side clamped to 812 px independently (aspect ratio not kept; 342 / 400 test plans become 812 × 812), nearest-neighbour downscale, then resized to a multiple of 64 (812 → 768). Rebuilding the inputs this way reproduces the stored matrices to ≤ 0.002 % of pixels (ground-truth totals exactly). Recorded in `docs/CODEBASE_AUDIT.md` D-2 ("Update 2026-11-26"). Cross-dataset TFRecords are not affected. 99 % of test plans are downscaled (median × 0.52).

### 4.2 Official CubiCasa5K checkpoint (item 3)

Same 400 test plans (= the official test split; the official model was trained on the official train split). Mapping: Wall → walls, Railing → railings, Door → doors, Window → windows (icons over rooms); no stairs class, so "Mean 4" excludes stairs. Our models: 10 fold models pooled, no TTA. IoU in %.

**A. Our protocol (the inputs and labels of all reported numbers): main table for the paper**

| Model | Walls | Railings | Doors | Windows | Mean 4 |
|---|---|---|---|---|---|
| CubiCasa5K official | 69.4 | 29.8 | 56.9 | 65.9 | 55.5 |
| CubiCasa5K official + TTA | 70.4 | 30.5 | 58.4 | 66.7 | 56.5 |
| CAB1 V2M | **72.8** ± 0.4 | 27.5 | 56.2 | 67.3 | 55.9 |
| CAB2 V2M | 68.7 ± 1.3 | 28.0 | **59.2** | **69.9** | 56.4 |
| CAB1 B4 | 67.8 ± 7.8 | 27.5 | 53.5 | 63.0 | 53.0 |
| CAB2 B4 | 59.2 ± 5.0 | 7.5 | 19.3 | 47.8 | 33.5 |
| VGG16 (our retrain) | 63.5 ± 2.4 | 13.9 | 42.0 | 59.8 | 44.8 |

**B. Full-resolution ground truth (robustness check; identical ground-truth totals in every row)**

| Model | Walls | Railings | Doors | Windows | Mean 4 |
|---|---|---|---|---|---|
| Official, ≤ 812 px input → full | 64.7 | 24.9 | 51.8 | 61.0 | 50.6 |
| Official, ≤ 812 px input → full + TTA | 65.6 | 25.4 | 53.5 | 61.7 | 51.5 |
| Official, original-size input (its own setting) | 63.5 | 21.5 | 50.9 | 61.3 | 49.3 |
| Official, original-size input + TTA | 67.2 | 21.4 | 55.5 | 62.9 | 51.7 |
| CAB1 V2M → full | **68.6** | 23.3 | 54.2 | 64.4 | 52.6 |
| CAB1 V2M, anti-aliased → full | 70.5 | 25.1 | 54.8 | 65.3 | 53.9 |
| CAB2 V2M → full | 65.3 | 23.4 | **56.6** | **66.7** | 53.0 |
| CAB2 V2M, anti-aliased → full | 67.0 | 25.2 | 58.3 | 68.3 | 54.7 |

Claims:
- **Walls:** CAB1 V2M beats the official model (+3.4 on our protocol, +3.9 at full resolution; +1.4 against its TTA).
- **Doors and windows:** CAB2 V2M beats it (+2.3 / +4.0 on our protocol, +4.8 / +5.7 at full resolution).
- **Railings:** the official model is better by about 1.5–2 points. State this.
- **Mean of 4:** roughly equal on our protocol (+0.4 / +0.9; slightly behind its TTA), CAB2 V2M ahead by 2.4 at full resolution.
- **Only the V2M models** beat it; B4 and our VGG16 retrain are below. Our VGG16 retrain understates CubiCasa5K by 6–16 points per class, so report the official checkpoint as the CubiCasa5K baseline.
- Do not compare with the CubiCasa5K paper's own numbers (different taxonomy and resolution).

**Zero-shot, 3 classes (walls / openings IoU %)**

| Dataset | Official | Official + TTA | CAB1 V2M | CAB2 V2M |
|---|---|---|---|---|
| R3D test | 69.2 / 48.4 | 71.3 / 49.2 | 81.5 / 50.2 | 82.1 / 55.4 |
| CVC-FP | 57.5 / 17.9 | 58.2 / 17.0 | 64.2 / 27.1 | 66.5 / 27.3 |
| WAFFLE | 50.4 / 25.1 | 52.1 / 24.5 | 57.6 / 20.8 | 54.5 / 24.0 |

Our models transfer clearly better, except WAFFLE openings (roughly equal or the official model ahead).

### 4.3 Resolution (items 4a, 4b)

Walls IoU / mean foreground IoU (5 classes), %, all columns except the first scored on the full-resolution mask:

| Model | reported | same input → full | anti-aliased → full | aspect kept → full | tiled original |
|---|---|---|---|---|---|
| CAB1 V2M | 72.8 / 54.3 | 68.6 / 52.0 | 70.5 / 53.1 | 66.0 / 48.7 | 61.0 / 32.0 |
| CAB2 V2M | 68.7 / 55.1 | 65.3 / 52.7 | 67.0 / 54.2 | 63.4 / 50.2 | 56.7 / 31.2 |
| CAB1 B4 | 67.8 / 51.6 | 64.7 / 49.5 | 66.3 / 50.5 | 62.6 / 46.7 | 59.7 / 32.8 |
| VGG16 (ours) | 63.5 / 43.1 | 57.9 / 39.2 | 58.6 / 40.3 | 52.9 / 35.7 | 54.0 / 25.8 |

(CAB2 B4 complete in `SUMMARY.md` §2; same pattern.)

- Scoring at full resolution costs 3–6 walls points (the reported number is scored on a downscaled mask).
- Anti-aliased downscaling at inference gains 1–2 points for every model, without retraining.
- Keeping the aspect ratio costs 2.5–5 points: the models learned squashed plans; it needs retraining (4c, deferred).
- **Tiling at original size (4b) clearly harms** (walls −5 to −9, mean foreground −17 to −22 points vs the same ground truth): objects are ~2× larger than in training. Do not use it with the current models. The official model shows the same direction (69.4 → 63.5 at original size).
- Expected effect of retraining (4c / 4d, estimate): 4c about +1–3 walls on the full-resolution ground truth; 4d possibly +3–5, unproven, ~4× compute and ~80 GB of TFRecords. All downstream results would need rerunning (several hundred GPU-h). A fold-0 pilot (15–40 GPU-h) is the recommended first step if wanted.

### 4.4 Boundary metrics (item 6), CubiCasa, our protocol

Walls, %:

| Model | IoU | BIoU d=3 | BIoU 2 % diag | BF t=2 | BF t=5 | clDice |
|---|---|---|---|---|---|---|
| CubiCasa5K official | 69.4 | 40.2 | 69.2 | 75.7 | 85.9 | 79.1 |
| CAB1 V2M | 72.8 | **47.5** | 72.8 | **81.7** | 89.3 | **87.2** |
| CAB2 V2M | 68.7 | 43.5 | 68.6 | 78.7 | 89.4 | 78.7 |
| CAB1 B4 | 67.8 | 43.3 | 67.7 | 77.6 | 88.0 | 78.6 |
| CAB2 B4 | 59.2 | 34.0 | 59.2 | 66.0 | 78.2 | 72.3 |
| Zeng VGG16 (ours) | 59.3 | 28.5 | 59.3 | 67.4 | 84.8 | 82.0 |
| VGG16 (ours) | 63.5 | 32.2 | 63.4 | 72.7 | 87.8 | 84.6 |

- CAB1 V2M leads on every wall boundary metric, by more than its plain IoU lead (BIoU +7.3, clDice +8.1 over the official model: better wall connectivity).
- Doors and windows: CAB2 V2M best on boundaries (doors BIoU 40.4 vs 37.1 official; windows 38.5 vs 30.1).
- The 2 %-diagonal band equals plain IoU at this resolution (the band covers whole thin objects), so report d = 3 px.
- Zero-shot, fine-tuned and MLSTRUCT boundary metrics: not yet run.

### 4.5 Reconstruction (item 9), CubiCasa test, ≤ 812 px

| Model | Room prec | Room rec | Room F1 | Matched room IoU | Node F1 @5 | Node F1 @10 |
|---|---|---|---|---|---|---|
| Oracle (ground-truth labels) | 88.5 | 74.9 | 81.1 | 93.3 | 100.0 | 100.0 |
| CubiCasa5K official | 80.6 | 55.1 | **65.4** | 89.6 | 29.9 | 39.7 |
| CAB1 V2M | 72.2 | 47.6 | 57.3 ± 2.6 | 88.9 | **41.9** | 51.6 |
| CAB2 V2M | 42.7 | 52.1 | 46.8 ± 3.0 | 89.2 | 26.8 | 34.8 |
| CAB1 B4 | 48.2 | 46.9 | 47.5 ± 14.1 | 88.5 | 28.3 | 36.9 |
| CAB2 B4 | 33.1 | 20.8 | 25.3 ± 15.6 | 85.0 | 21.5 | 31.2 |
| VGG16 (ours) | 74.8 | 22.9 | 34.8 ± 6.5 | 89.1 | 41.7 | **53.7** |

- **The official model is best at room recovery** (F1 65.4 vs 57.3 for CAB1 V2M), despite lower pixel IoU. A small gap in a wall or a door breaks a room, so room recovery rewards closed separators more than pixel IoU does.
- CAB2 V2M has low room precision (42.7): many spurious small rooms, likely noise fragmenting free space. Not yet inspected; worth a visual check before reporting.
- Wall-graph nodes: CAB1 V2M and VGG16 best (~42 F1 @5 vs 30 official); node precision is limited by skeleton spurs for all models.
- The oracle ceiling (81.1) shows that the simple extraction cannot separate open-plan rooms.
- This is a negative result for our models at the reconstruction level; report it honestly or improve the post-processing (e.g. gap closing) before drawing conclusions.

**CAB2 V2M low room precision (checked 2026-11-27).** Its small predicted regions are not real rooms broken into pieces. They are *hollow wall outlines*: thick walls predicted as two thin parallel wall lines with background between them. 63 % of its unmatched predicted rooms are < 200 px (median 139 px), ~69 % of their pixels are ground-truth walls, and only 8 % lie inside a ground-truth room (fold 0: 2,553 such pockets, vs 240 for CAB1 V2M and 79 for the official model). Example: plan 5956 (`results/reconstruction/diagnostics/pockets_5956.png`; pocket statistics from `diagnostics/pockets.py`, the fold-0 sweep from `diagnostics/recon_sens.py` → `recon_sens.json`). The same effect explains part of its lower walls IoU.

**Post-processing sensitivity** (`eval_reconstruction.py --close K --min-room N`; non-default settings write to `results/reconstruction/close<K>_min<N>/`; table in `SUMMARY.md` §4). Fold-0 sweep, room F1 %:

| Model | close 3, min 50 (default) | close 3, min 500 | close 7, min 50 | close 7, min 500 |
|---|---|---|---|---|
| Oracle | 81.1 | 81.0 | 81.1 | 81.0 |
| Official | 65.4 | 66.4 | 68.2 | 69.5 |
| CAB1 V2M | 50.5 | 52.8 | 57.9 | 59.9 |
| CAB2 V2M | 42.3 | 61.5 | 52.7 | 65.2 |
| CAB1 B4 | 51.9 | 62.8 | 60.1 | 66.3 |
| VGG16 (ours) | 36.5 | 36.7 | 43.0 | 43.3 |

The oracle is insensitive to these settings, so they only remove prediction artefacts. A minimum room area mostly helps the models that produce hollow walls (CAB2 V2M, CAB1 B4). A larger closing kernel helps every model by bridging small gaps (CAB1 V2M recall). **All folds, close 7 / min 500** (`results/reconstruction/close7_min500/`), room F1 (prec / rec): official 69.5 (83.8 / 59.4), CAB2 V2M 65.9 ± 1.1 (79.1 / 56.5), CAB1 V2M 64.7 ± 1.8 (81.7 / 53.6), CAB1 B4 60.4 ± 16.5, VGG16 (ours) 41.7, CAB2 B4 34.0, oracle 81.0. The official model stays best under every setting. With this cleanup the gap to the V2M models shrinks from 8–19 points to 4–5 points, and CAB2 V2M moves from last of the V2M pair to first. Conclusion for the paper: at the room level, our models are close to, but below, the official checkpoint. The default-setting gap is mostly hollow-wall and small-gap artefacts, which simple post-processing removes. Report both settings.

## 5. Remaining work

Done 2026-11-27:
1. Queue relaunched and finished: 174 / 174 jobs. Zeng VGG16 reran with tile batch 1. One MLSTRUCT job (CAB1 V2M split 3) ran out of GPU memory twice while sharing a GPU, then ran alone on GPU 2.
2. Zeng VGG16 reconstruction, both settings. Its room F1 is 19.9 at the default setting and 26.3 at close 7 / min 500; node F1 at 5 px is 31.4. `SUMMARY.md` regenerated; all sections are complete.
3. Reproduction diffs: all ≤ 0.052 % of pixels.
4. CAB2 V2M room check and post-processing sensitivity (§4.5).
5. Docs updated:
   - `COMPARISON_paper_sota.md`: §1b row, new §1c, summary bullet.
   - `OVERVIEW_all_datasets.md`: summary, official-checkpoint rows in §1 and §2.
   - `LITERATURE_REVIEW.md`: §1.2 update, §2 row, items 2 / 3 / 4 / 7 marked done.
   - `EXPERIMENT_REGISTRY.md`: folders, §5e.
   - `README.md`: link and key finding.
6. Code changes:
   - `tiled_inference.py`: `TILE_BATCH` entry for Zeng VGG16.
   - `run_fullres_boundary.sh`: `SKIP` option.
   - `eval_reconstruction.py`: `--close` / `--min-room` options.
   - `summarize_fullres_boundary.py`: sensitivity table.

7. CSV export (2026-11-30): `export_results_csv.py` writes four new CSVs: `official_cubicasa5k_per_class.csv`, `fullres_cubicasa_per_fold.csv`, `boundary_metrics.csv` (with raw sums for pooling) and `reconstruction_per_fold.csv`. Their matrices are also in `confusion_matrices.csv`. Output: `results/results_csv_2026-11-30.zip`.

Still open:
- Deferred (needs retraining): the AC / attention ablation (item 2), and anti-aliased or aspect-kept or ~1,600 px retraining (4c / 4d).
- Commit only when asked.
