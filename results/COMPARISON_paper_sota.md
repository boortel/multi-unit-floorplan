# CAB1/CAB2 (EfficientNet B4 / V2M) vs. Kratochvila et al. and published methods

**Status:** living document, current results · **Last updated:** 2026-12-12 · Change log: [Document history](#document-history) at the end.

Original paper: Kratochvila et al., *Recognizing and Reconstructing a Multi-Unit Floor Plan*, arXiv:2408.01526 (v2, 2026), Tables III–IV.

For one comparable 3-class view of all datasets, see [`OVERVIEW_all_datasets.md`](OVERVIEW_all_datasets.md). For related work not cited by Kratochvila et al. (Knechtel 2024, MuraNet, MitUNet, SALI-FP, new datasets) and suggested experiments, see [`LITERATURE_REVIEW.md`](LITERATURE_REVIEW.md).

All numbers are pixel-wise and given in %. Rec = recall (equal to DeepFloorplan's "class accuracy"), F1, IoU.

## Read this first: what is comparable

| | This repo (k-fold, EfficientNet backbones) | Kratochvila et al. (CAB1/CAB2) |
|---|---|---|
| Training data | CubiCasa5k only: 4200 train + val, 10-fold CV, one model per fold | A separate model per dataset (60/20/20 split) |
| CubiCasa test set | CubiCasa5k official test (400 plans), pooled over the 10 fold models | "Cubicasa": a refined 560-plan subset of CubiCasa5k |
| R3D / CVC-FP / WAFFLE | **Zero-shot** (never trained on them), plus **fine-tuned** rows (§2c, §3c, §4): one CubiCasa fold model per combination, fine-tuned either decoder-only (backbone frozen) or with the encoder unfrozen | Trained and tested in-domain |
| MLSTRUCT-FP (§5b) | bg / wall only. Zero-shot (10 fold models) and fine-tuned with the encoder unfrozen; tiled inference, scored at native resolution | Only in v1 (Table 9, walls), dropped from v2 |
| Opening classes on R3D/CVC/WAFFLE | doors + windows → *openings* | not stated; "Mean" class set not defined |

So on R3D and CVC-FP the numbers of Kratochvila et al. (and the published results below) are an **in-domain upper bound** for our zero-shot rows, which measure **generalization**. The fine-tuned rows are in-domain and directly comparable in setting (R3D: 143 train / 36 val from the official 179 train plans, official 53-plan test; CVC-FP: 5-fold CV, 60/20/20, test confusion matrices pooled over folds). On CubiCasa the subsets differ. Kratochvila et al. themselves note that the full CubiCasa5k annotations are noisier, which lowers every metric on the full test set.

Our "Mean" on CubiCasa = mean over the 5 foreground classes (walls, railings, doors, windows, stairs), matching Table III of Kratochvila et al.. On R3D/CVC/WAFFLE it is the mean over walls + openings.

### Evaluation protocol and data splits for fine-tuning

The datasets differ in whether they ship a test split, so fine-tuning (§2c, §3c, §4) uses two protocols. The splits are defined in `split_indices()` in `kfold_patch/finetune_cross_dataset.py` and are deterministic (NumPy seed 0). They are the same for the frozen and unfrozen runs and for every model.

| Dataset | Official split? | Train | Validation | Test | Reported numbers |
|---|---|---|---|---|---|
| R3D | Yes: 179 train / 53 test (`data/r3d/train`, `data/r3d/test`), the split from DeepFloorplan (Zeng et al., ICCV 2019) that published R3D results use | 143 plans: a seeded random 80% of the official train set | 36 plans: the remaining 20% of the official train set | The 53 official test plans | One run per model on the official test set |
| CVC-FP | No: 122 plans in one folder (`data/cvc/ImagesGT`) | 3 of 5 folds (72–74 plans) | The next fold, *k*+1 mod 5 (24–25 plans) | Fold *k* (24–25 plans) | 5-fold cross-validation (60/20/20, the ratio Kratochvila et al. state). Test confusion matrices are pooled over the 5 runs, so each plan is tested exactly once, by a model that never trained on it |
| WAFFLE | No: 109 usable benchmark plans (110 minus one misaligned mask) | 3 of 5 folds (65–66 plans) | Next fold (21–22 plans) | Fold *k* (21–22 plans) | Same 5-fold protocol as CVC-FP |
| MLSTRUCT-FP | No (954 floors, 934 unique plan images; floors sharing an image are merged) | 3 of 5 folds (560–561 images) | Next fold (186–187) | Fold *k* (186–187) | Same 5-fold protocol; folds in `data/mlstruct_proc/folds.json` (`kfold_patch/mlstruct_data.py`). Inputs resampled to 40 px/m (`s40`) or native; training on random 512 crops, testing tiled |

Checked on 2026-11-13: within every run, train, validation and test are disjoint, and on CVC-FP and WAFFLE the five test folds cover every plan exactly once.

Rules within each run:
- Early stopping (patience 25), learning-rate reduction and the saved checkpoint use the **validation loss only** (the "fixed" runs of 2026-12: **validation mean IoU** only). The test set is evaluated once, at the end.
- AdaBN recomputes BatchNorm statistics on the **training** images only.
- The starting checkpoint is a CubiCasa5k fold model, chosen by its CubiCasa5k validation score. It has never seen R3D, CVC-FP or WAFFLE.

Comparability with Kratochvila et al.:
- **R3D** uses the same 53 official test plans, so the fine-tuned rows are directly comparable on test data. Kratochvila et al. do not say how they took validation data from the 179 training plans.
- **CVC-FP:** Kratochvila et al. report a 60/20/20 split but does not list which plans are in each part. Our 5-fold cross-validation matches the protocol and the ratio, but not their test plans. Pooling over all 122 plans also gives a less noisy estimate than a single 20% test split (about 24 plans).

Caveat on hyperparameter choice: the CVC-FP fine-tuning learning rate was raised from 1e-5 to 3e-5 after a first pass. The documented reason is training-side: those runs were still improving at the 150-epoch limit. However, both passes were also compared on pooled test scores (§3c, "Learning-rate history"), so this choice was not strictly blind to the test folds. WAFFLE and the unfrozen runs reused these settings without further tuning. The effect is probably small. A strictly clean protocol would choose the learning rate by validation loss alone, or use nested cross-validation. **Resolved for CVC-FP (2026-12-02):** the final CVC-FP rows (§3c, "fixed") come from LR 1e-4 and 3e-5 runs with the LR chosen per model on validation mean IoU only; 1e-4 wins for all four models. **Resolved for R3D and WAFFLE (2026-12-03):** the same fix and validation-only LR choice (R3D 1e-4 vs 1e-5, WAFFLE 1e-4 vs 3e-5; `results/lossscale/SUMMARY.md`); 1e-4 wins for all four models on both. MLSTRUCT-FP uses the same rule on split 0 (1e-4 for all four), with splits 1–4 still running.

---

## 1. CubiCasa5k

### 1a. Ours vs. Kratochvila et al. (Table III)

| Class | **Kratochvila et al. CAB1** Rec / F1 / IoU | **Kratochvila et al. CAB2** | Ours CAB1 B4 | Ours CAB1 V2M | Ours CAB2 B4 | **Ours CAB2 V2M** |
|---|---|---|---|---|---|---|
| Walls | 90 / 90 / 83 | 90 / 90 / 83 | 79.0 / 80.8 / 67.8 | **83.7 / 84.3 / 72.8** | 78.1 / 74.4 / 59.2 | 78.6 / 81.4 / 68.7 |
| Railings | 74 / 77 / 63 | 76 / 77 / 63 | 36.5 / 43.1 / 27.5 | 37.8 / 43.1 / 27.5 | 8.5 / 13.9 / 7.5 | 37.2 / **43.8 / 28.0** |
| Doors | 82 / 82 / 70 | 82 / 82 / 70 | 68.2 / 69.7 / 53.5 | **75.9** / 71.9 / 56.2 | 22.1 / 32.4 / 19.4 | 73.5 / **74.4 / 59.2** |
| Windows | 91 / 90 / 82 | 92 / 90 / 82 | 76.1 / 77.3 / 63.0 | **84.5** / 80.4 / 67.3 | 67.7 / 64.7 / 47.8 | 82.9 / **82.3 / 69.9** |
| Stairs | 87 / 89 / 81 | 86 / 89 / 81 | 54.6 / 63.1 / 46.1 | 56.3 / 64.8 / 47.9 | 11.1 / 18.0 / 9.9 | **58.4 / 66.6 / 49.9** |
| **Mean** | 85 / 86 / 76 | 85 / 86 / 76 | 62.9 / 66.8 / 51.6 | **67.6** / 68.9 / 54.3 | 37.5 / 40.7 / 28.7 | 66.1 / **69.7 / 55.1** |

Our baselines, re-implemented and trained on the same k-fold protocol (mean Rec / F1 / IoU): CubiCasa5k VGG16 46.4 / 57.9 / 43.1, DeepFloorplan (Zeng) VGG16 44.2 / 55.9 / 41.4.
Paper baselines on its 560-plan subset: DFPRβ 65 / 74 / 61, CubiCasa5kβ 65 / 74 / 60.

### 1b. Published results on CubiCasa5k (official test split, 400 plans)

| Method | Venue | Walls IoU | Windows IoU | Doors IoU | Railings IoU | Note |
|---|---|---|---|---|---|---|
| CubiCasa5k multi-task (Kalervo et al.) | SCIA 2019 | **73.0** | 66.8 | 53.6 | 23.6 | raw segmentation; 12 room + 11 icon classes |
| CubiCasa5K official checkpoint, **our evaluation** (§1c) | – | 69.4 | 65.9 | 56.9 | **29.8** | same 400 plans, inputs and labels as our rows; with 4-rotation TTA 70.4 / 66.7 / 58.4 / 30.5 |
| FGSSNet (Norrby et al.) | arXiv 2025 | **78.3** | – | – | – | walls only (binary), 64×64 crops, wall width normalized |
| **Ours CAB2 V2M** | – | 68.7 | **69.9** | **59.2** | **28.0** | 6 classes, full images, 10-fold pooled |
| Ours CAB1 V2M | – | 72.8 | 67.3 | 56.2 | 27.5 | |

Against the numbers in the CubiCasa5k paper, our best models are ahead on windows, doors and railings and 0.2–4.3 IoU behind on walls. The like-for-like comparison is the official checkpoint run through our evaluation (§1c): there **CAB1 V2M is ahead on walls (+3.4)**, **CAB2 V2M is ahead on doors (+2.3) and windows (+4.0)**, the official model is ahead on **railings (+1.8)**, and the mean of the four classes is about equal (55.9 / 56.4 vs 55.5). FGSSNet's wall IoU is higher, but it solves an easier task: walls only, on crops with normalized wall width.

### 1c. Official CubiCasa5K checkpoint through our evaluation (2026-11-27)

The public checkpoint (`model_best_val_loss_var.pkl`, official PyTorch network, trained on the official train split) is scored on the same 400 test plans as our models (`kfold_patch/eval_official_cubicasa5k.py`). Class mapping: Wall → walls, Railing → railings, Door / Window icons → doors / windows (icons over rooms). It has no stairs class, so "Mean 4" excludes stairs. Our models: 10 fold models pooled, no TTA. Full tables: [`fullres_boundary/SUMMARY.md`](fullres_boundary/SUMMARY.md).

**Our protocol** (the ≤ 812 px inputs and labels behind every reported CubiCasa number), IoU %:

| Model | Walls | Railings | Doors | Windows | Mean 4 |
|---|---|---|---|---|---|
| CubiCasa5K official | 69.4 | **29.8** | 56.9 | 65.9 | 55.5 |
| CubiCasa5K official + 4-rotation TTA | 70.4 | 30.5 | 58.4 | 66.7 | 56.5 |
| CAB1 V2M | **72.8** | 27.5 | 56.2 | 67.3 | 55.9 |
| CAB2 V2M | 68.7 | 28.0 | **59.2** | **69.9** | **56.4** |
| CAB1 B4 | 67.8 | 27.5 | 53.5 | 63.0 | 53.0 |
| CubiCasa5k VGG16 (our retrain) | 63.5 | 13.9 | 42.0 | 59.8 | 44.8 |
| DeepFloorplan (Zeng) VGG16 (our retrain) | 59.3 | 9.0 | 43.3 | 56.5 | 42.0 |

**Full-resolution ground truth** (robustness check; prediction upsampled to the original mask, identical ground truth in every row): official 64.7 / 24.9 / 51.8 / 61.0 (mean 4: 50.6; at its own original-size input 63.5 / 21.5 / 50.9 / 61.3), CAB1 V2M 68.6 / 23.3 / 54.2 / 64.4 (52.6), CAB2 V2M 65.3 / 23.4 / 56.6 / 66.7 (53.0). With an anti-aliased downscale of the input (no retraining), CAB2 V2M reaches a mean 4 of 54.7.

Conclusions:
- Only the V2M models beat the official checkpoint; CAB1 B4 and CAB2 B4 are below it.
- **Our VGG16 retrain of CubiCasa5K understates the original by 6–16 IoU per class**, so the official checkpoint, not our retrain, is the CubiCasa5K baseline to report.
- Do not compare with the CubiCasa5K paper's own numbers in the same table: different taxonomy and evaluation resolution.
- **Zero-shot** (3 classes, walls / openings IoU): official 69.2 / 48.4 (R3D), 57.5 / 17.9 (CVC-FP), 50.4 / 25.1 (WAFFLE); CAB2 V2M 82.1 / 55.4, 66.5 / 27.3, 54.5 / 24.0. Our models transfer clearly better, except WAFFLE openings (about equal).

**Boundary metrics** (CubiCasa walls, our protocol; Boundary IoU at 3 px, boundary F1 at 2 px, clDice): official 40.2 / 75.7 / 79.1, CAB1 V2M **47.5 / 81.7 / 87.2**, CAB2 V2M 43.5 / 78.7 / 78.7. CAB1 V2M's lead on walls is larger on boundaries and connectivity than on pixel IoU. On doors and windows CAB2 V2M has the best Boundary IoU (40.4 / 38.5 vs 37.1 / 30.1).

**Reconstruction** (rooms enclosed by the predicted separators vs the `model.svg` room polygons, IoU ≥ 0.5): the official checkpoint recovers rooms best (room F1 65.4 vs 57.3 for CAB1 V2M and 46.8 for CAB2 V2M; the ground-truth labels give 81.1). Part of this is due to artefacts that simple post-processing removes, such as small gaps and walls predicted as hollow double outlines. With a 7 × 7 closing and a 500 px minimum room area, the official model reaches 69.5, CAB2 V2M 65.9 and CAB1 V2M 64.7 (ground truth 81.0); that setting was picked on test. **Validation-tuned post-processing (2026-12-02, [`reconstruction/postproc/SUMMARY.md`](reconstruction/postproc/SUMMARY.md)):** closing size and minimum room area chosen per model on validation predictions only (grid close 3–39 × min area 50–4000), then applied once to test. Larger closings (27–31 px) and a 1000 px minimum win for the strong models. Test room F1: official 65.4 → **72.5**, CAB2 V2M 46.8 → **70.0 ± 0.3**, CAB1 V2M 57.3 → **68.8 ± 0.4** (CAB1 B4 65.4 ± 11.8, CAB2 B4 53.0 ± 6.7). The gap to the official checkpoint shrinks from 8.1 to 2.5 F1; it remains, at about the same precision (78–81) and slightly lower recall (63 vs 66). Wall-graph nodes: CAB1 V2M is best (node F1 at 5 px 41.9 vs 29.9).

**Resolution.** Every reported CubiCasa number is scored on the ≤ 812 px downscaled mask. Inputs were made with the pre-D-2-fix code: each side clamped independently, nearest-neighbour; see `docs/CODEBASE_AUDIT.md` D-2. Scoring at full resolution costs 3–6 walls IoU for every model, including the official one. An anti-aliased downscale at inference gains 1–2 points. Keeping the aspect ratio costs 2.5–5 points, because the models learned squashed plans. Tiled inference at the original size loses 5–9 walls IoU, because objects are then about 2× larger than in training.

---

## 2. R3D (official 53-image test split)

### 2a. Ours (zero-shot) vs. Kratochvila et al. (in-domain, Table IV)

| Model | Walls Rec / F1 / IoU | Openings Rec / F1 / IoU | Mean Rec / F1 / IoU |
|---|---|---|---|
| Kratochvila et al. CAB1 (trained on R3D) | 94 / 94 / 90 | – | 89 / 90 / 82 |
| Kratochvila et al. CAB2 (trained on R3D) | 94 / 94 / 90 | – | 89 / 90 / 82 |
| Ours CAB1 B4 (zero-shot) | 84.0 / 89.3 / 80.7 | 64.1 / 65.5 / 48.7 | 74.1 / 77.4 / 64.7 |
| Ours CAB1 V2M (zero-shot) | 84.9 / 89.8 / 81.5 | **70.3** / 66.9 / 50.2 | **77.6** / 78.4 / 65.9 |
| Ours CAB2 B4 (zero-shot) | **86.8** / 86.6 / 76.4 | 50.8 / 51.6 / 34.7 | 68.8 / 69.1 / 55.6 |
| **Ours CAB2 V2M (zero-shot)** | 85.1 / **90.2 / 82.1** | 68.9 / **71.3 / 55.4** | 77.0 / **80.7 / 68.7** |

On all 232 R3D images (train + test), CAB2 V2M gets: walls 86.9 / 91.0 / 83.5, mean 79.7 / 82.4 / 71.0.

### 2b. Published results on R3D (all trained on R3D train, 179 images)

The class accuracy below is per-class recall. mIoU in these papers also includes the room classes, so it is not comparable with ours.

| Method | Venue | Walls class acc | Door & window class acc | Overall acc | mIoU (incl. rooms) |
|---|---|---|---|---|---|
| DeepFloorplan (Zeng et al.) | ICCV 2019 | **98** | **83** | 89 | 63 |
| Offset-Guided Attention Net (Wang & Sun) | arXiv 2022 | 95 | **83** | 91 | **74** |
| Direction-aware additive kernels + GAN (Zhang et al.) | arXiv 2020 | 95 | 82 | **94** | **74** |
| Kratochvila et al. CAB1 / CAB2 (wall recall) | arXiv 2024/26 | 94 | – | – | – |
| Yang et al. (wall recall, as quoted by Kratochvila et al.) | 2022 | 89 | – | – | – |
| DeepLabV3+ (as reported by Zeng et al.) | ECCV 2018 | 93 | 60 | 85 | 50 |
| PSPNet (as reported by Zeng et al.) | CVPR 2017 | 91 | 54 | 84 | 50 |
| **Ours CAB2 V2M, zero-shot** | – | 85.1 | 68.9 | – | – |
| **Ours CAB1 V2M, zero-shot** | – | 84.9 | 70.3 | – | – |
| **Ours CAB2 V2M, fine-tuned, unfrozen (§2c)** | – | 97.2 | 86.8 | – | – |
| **Ours CAB1 B4, fine-tuned, unfrozen (§2c)** | – | 97.4 | 85.6 | – | – |
| Ours CAB1 B4, fine-tuned, frozen (§2c) | – | 97.4 | 83.4 | – | – |
| Ours CAB2 V2M, fine-tuned, frozen (§2c) | – | 96.6 | 81.5 | – | – |
| **Ours CAB2 V2M, fine-tuned, unfrozen, fixed (§2c)** | – | 97.5 | **89.0** | – | – |
| **Ours CAB1 V2M, fine-tuned, unfrozen, fixed (§2c)** | – | 97.7 | 88.7 | – | – |

Without ever seeing R3D, our V2M models beat in-domain DeepLabV3+ and PSPNet on door & window class accuracy (68.9–70.3 vs 54–60). They trail in-domain SOTA by about 10–13 points on walls and about 13 points on openings. After decoder-only fine-tuning (§2c), walls recall is 96.6–97.4 and openings recall 81.5–83.4, close to DeepFloorplan (98 / 83). With the backbone unfrozen, openings recall rises to 84.3–86.8, above DeepFloorplan, while walls recall stays at 96.7–97.4. With the training fix (§2c, 2026-12-03) openings recall is 87.0–89.0, 4–6 points above DeepFloorplan, and walls recall 97.5–97.7, 0.3–0.5 below it.

### 2c. Fine-tuned on R3D (in-domain, official 53-plan test)

"Fine-tuned, frozen" rows are from `results/finetune/SUMMARY.md`: decoder-only fine-tuning from the CubiCasa fold model with the best validation score, LR 1e-5, early stopping (patience 25, max 150 epochs), geometric + photometric/scan augmentation. Zero-shot here is that single fold model, so it differs slightly from §2a (pooled over 10 folds). AdaBN = BatchNorm statistics recomputed on the unlabelled R3D train images, no weight updates. "Fine-tuned, unfrozen" rows are from `results/finetune_unfrozen/SUMMARY.md`: the same checkpoint, data, augmentation and schedule, run with `--unfreeze`, so all encoder Conv/DepthwiseConv weights are trained too (BatchNorm stays frozen in inference mode because the batch size is 1; trainable parameters ~1.4M → ~10.9M for CAB2 V2M). **"Fine-tuned, unfrozen, fixed"** rows (2026-12-03, `results/lossscale/SUMMARY.md`): the same, plus Adam in a loss-scale optimizer, checkpoint / LR reduction / early stopping on val mean IoU (no stop before epoch 20, max 300 epochs), LR 1e-4 chosen on validation over 1e-5 (see §3c for the fix). Bold marks the best of our rows.

| Model | Setting | Walls Rec / F1 / IoU | Openings Rec / F1 / IoU | Mean Rec / F1 / IoU |
|---|---|---|---|---|
| Kratochvila et al. CAB1 / CAB2 (trained on R3D) | in-domain | 94 / 94 / 90 | – | 89 / 90 / 82 |
| Ours CAB1 B4 | zero-shot | 86.3 / 90.5 / 82.7 | 68.7 / 67.5 / 50.9 | 77.5 / 79.0 / 66.8 |
| | AdaBN | 64.2 / 67.9 / 51.4 | 54.2 / 50.5 / 33.7 | 59.2 / 59.2 / 42.6 |
| | **fine-tuned, frozen** | 97.4 / 96.6 / 93.4 | 83.4 / 81.3 / 68.5 | 90.4 / 88.9 / 80.9 |
| | fine-tuned, unfrozen | 97.4 / 96.7 / 93.7 | 85.6 / 83.2 / 71.2 | 91.5 / 90.0 / 82.5 |
| | **fine-tuned, unfrozen, fixed** | 97.5 / **97.1 / 94.4** | 87.0 / 85.2 / 74.2 | 92.3 / 91.1 / 84.3 |
| Ours CAB1 V2M | zero-shot | 86.6 / 90.6 / 82.8 | 71.1 / 65.9 / 49.1 | 78.8 / 78.2 / 65.9 |
| | AdaBN | 72.6 / 76.2 / 61.6 | 46.4 / 51.3 / 34.5 | 59.5 / 63.8 / 48.1 |
| | **fine-tuned, frozen** | 97.1 / 96.2 / 92.7 | 83.2 / 81.5 / 68.8 | 90.1 / 88.9 / 80.8 |
| | fine-tuned, unfrozen | 97.0 / 96.4 / 93.1 | 86.1 / 83.2 / 71.2 | 91.6 / 89.8 / 82.2 |
| | **fine-tuned, unfrozen, fixed** | **97.7** / 96.9 / 94.0 | 88.7 / 86.2 / 75.7 | 93.2 / 91.6 / 84.9 |
| Ours CAB2 B4 | zero-shot | 88.6 / 89.4 / 80.8 | 77.2 / 72.5 / 56.9 | 82.9 / 81.0 / 68.8 |
| | AdaBN | 63.3 / 67.1 / 50.5 | 57.2 / 57.8 / 40.6 | 60.2 / 62.4 / 45.6 |
| | **fine-tuned, frozen** | 96.8 / 95.4 / 91.2 | 83.2 / 81.6 / 68.9 | 90.0 / 88.5 / 80.1 |
| | fine-tuned, unfrozen | 96.7 / 95.7 / 91.7 | 84.3 / 82.7 / 70.6 | 90.5 / 89.2 / 81.1 |
| | **fine-tuned, unfrozen, fixed** | 97.5 / 97.0 / 94.2 | 88.0 / 86.2 / 75.8 | 92.8 / 91.6 / 85.0 |
| Ours CAB2 V2M | zero-shot | 85.4 / 90.6 / 82.8 | 67.2 / 70.9 / 55.0 | 76.3 / 80.8 / 68.9 |
| | AdaBN | 75.4 / 82.0 / 69.5 | 53.6 / 58.6 / 41.4 | 64.5 / 70.3 / 55.5 |
| | **fine-tuned, frozen** | 96.6 / 95.8 / 91.9 | 81.5 / 81.2 / 68.4 | 89.0 / 88.5 / 80.1 |
| | fine-tuned, unfrozen | 97.2 / 96.5 / 93.3 | 86.8 / 84.5 / 73.1 | 92.0 / 90.5 / 83.2 |
| | **fine-tuned, unfrozen, fixed** | 97.5 / 97.0 / 94.2 | **89.0 / 87.0 / 76.9** | **93.3 / 92.0 / 85.6** |

After fine-tuning, all four models beat Kratochvila et al. on R3D walls (frozen: IoU 91.2–93.4; unfrozen: 91.7–93.7; Kratochvila et al.: 90). Unfreezing the backbone raises mean IoU by 1.0–3.1 points for every model, mostly through openings (IoU +1.7 to +4.7). CAB2 V2M unfrozen is the best (mean IoU 83.2, above the 82 of Kratochvila et al., though their "Mean" class set is not defined). That is a single test split, so differences under about 1 point, and the ranking between models, are not meaningful. AdaBN hurts every model (walls IoU −13 to −31 points).

**Training fix (2026-12-03).** The R3D runs had the same fp16 gradient underflow as CVC-FP (§3c). With loss scaling, selection on val mean IoU and LR 1e-4 (chosen on validation: val mIoU 86.2–87.5 at 1e-4 vs 84.0–85.0 at 1e-5), mean IoU rises by +1.8 to +3.8 for every model (to 84.3–85.6), mostly through openings (IoU +3.0 to +5.2, to 74.2–76.9); walls IoU is 94.0–94.4 (+0.7 to +2.5). All four models are now within 1.3 mean IoU of each other, CAB2 V2M is still the best (85.6), and every model is above the 82 "Mean" and the 90 walls IoU of Kratochvila et al.. At LR 1e-5 the fix alone gives 81.9–83.0 (−0.4 to +1.5), so here the gain comes from the higher LR, which only pays off with loss scaling (an earlier CAB2 B4 run at 1e-4 without it was not better, §3c). Still a single test split.

---

## 3. CVC-FP (122 plans)

### 3a. Ours (zero-shot) vs. Kratochvila et al. (in-domain, Table IV)

| Model | Walls Rec / F1 / IoU | Openings Rec / F1 / IoU | Mean Rec / F1 / IoU |
|---|---|---|---|
| Kratochvila et al. CAB1 (trained on CVC-FP) | 95 / 94 / 88 | – | 87 / 86 / 77 |
| Kratochvila et al. CAB2 (trained on CVC-FP) | 96 / 95 / 91 | – | 91 / 90 / 82 |
| Ours CAB1 B4 (zero-shot) | 74.9 / 78.5 / 64.6 | 27.0 / 39.7 / 24.7 | 50.9 / 59.1 / 44.7 |
| Ours CAB1 V2M (zero-shot) | 76.2 / 78.2 / 64.2 | **30.5** / 42.6 / 27.1 | 53.4 / 60.4 / 45.7 |
| Ours CAB2 B4 (zero-shot) | **78.0** / 69.0 / 52.7 | 16.9 / 24.5 / 14.0 | 47.5 / 46.8 / 33.3 |
| **Ours CAB2 V2M (zero-shot)** | 76.9 / **79.9 / 66.5** | 30.1 / **42.9 / 27.3** | **53.5 / 61.4 / 46.9** |

### 3b. Published results on CVC-FP

| Method | Venue | Setting | Walls | Doors | Windows |
|---|---|---|---|---|---|
| Dodge et al. (FCN-2s) | MVA 2017 | in-domain | mean IoU 94.4 ¹ | – | – |
| U-Net (as reported in the Versailles-FP paper) | 2021 | in-domain | mean IoU 95.01, Dice 95.65 ¹ | – | – |
| Kratochvila et al. CAB2 | arXiv 2024/26 | in-domain | IoU 91, F1 95 | – | – |
| Zernike-moment GNN (Graumann et al.) | arXiv 2025 | **zero-shot from CubiCasa** | IoU 20.5–29.6, F1 34.0–45.7 | F1 1.9–3.0 | F1 3.7–12.7 |
| **Ours CAB2 V2M** | – | **zero-shot from CubiCasa5k** | **IoU 66.5, F1 79.9** | openings F1 42.9 | (merged) |
| **Ours CAB1 V2M, fine-tuned, unfrozen (§3c)** | – | in-domain, 5-fold CV | IoU 82.6, F1 90.5 | openings F1 87.0 | (merged) |
| Ours CAB1 B4, fine-tuned, frozen (§3c) | – | in-domain, 5-fold CV | IoU 80.9, F1 89.4 | openings F1 79.9 | (merged) |

¹ Cited from secondary sources (a survey and the Versailles-FP paper). I could not read the original Dodge et al. PDF, so I have not checked these figures against it. "Mean IoU" there is likely the wall/background average for binary wall segmentation, which is not directly comparable with our walls-class IoU.

The only other published zero-shot CubiCasa → CVC-FP result I found (Graumann et al. 2025) is far below ours: walls IoU 29.6 vs 66.5. CVC door labels include the area the door sweeps when it opens. That partly explains the low openings scores for every zero-shot model.

### 3c. Fine-tuned on CVC-FP (in-domain, 5-fold CV, all 122 plans tested once)

Same procedure as §2c, but with **LR 3e-5** and up to 300 epochs (patience 25). **Fixed** rows (2026-12-02, `results/cvc_lr_es/SUMMARY.md`): backbone unfrozen, Adam wrapped in a loss-scale optimizer, checkpoint / LR reduction / early stopping on val mean IoU (no stop before epoch 20), LR 1e-4 chosen on validation (see below). A first pass with LR 1e-5 / 150 epochs was still improving at the cap (see below). Each fold uses 60/20/20 train/val/test, and the test confusion matrices are pooled over the 5 folds. "±" is the std of mean IoU across folds. "Frozen" and "unfrozen" as in §2c. Bold marks the best of our rows.

| Model | Setting | Walls Rec / F1 / IoU | Openings Rec / F1 / IoU | Mean Rec / F1 / IoU |
|---|---|---|---|---|
| Kratochvila et al. CAB1 (trained on CVC-FP) | in-domain | 95 / 94 / 88 | – | 87 / 86 / 77 |
| Kratochvila et al. CAB2 (trained on CVC-FP) | in-domain | 96 / 95 / 91 | – | 91 / 90 / 82 |
| Ours CAB1 B4 | zero-shot | 75.0 / 78.8 / 65.0 | 29.2 / 42.4 / 26.9 | 52.1 / 60.6 / 46.0 |
| | AdaBN | 62.8 / 52.7 / 35.8 | 19.8 / 26.8 / 15.5 | 41.3 / 39.8 / 25.6 |
| | **fine-tuned, frozen** | 90.8 / 89.4 / 80.9 | 82.7 / 79.9 / 66.5 | 86.8 / 84.7 / 73.7 (± 2.0) |
| | fine-tuned, unfrozen | 91.2 / 90.1 / 81.9 | 85.5 / 83.4 / 71.6 | 88.3 / 86.7 / 76.7 (± 1.9) |
| | **fine-tuned, unfrozen, fixed** | **92.6** / 91.3 / 84.0 | 88.6 / 88.2 / 78.9 | 90.6 / 89.8 / 81.4 (± 1.4) |
| Ours CAB1 V2M | zero-shot | 77.3 / 79.0 / 65.3 | 31.6 / 43.8 / 28.0 | 54.4 / 61.4 / 46.7 |
| | AdaBN | 63.2 / 56.3 / 39.1 | 14.6 / 20.7 / 11.5 | 38.9 / 38.5 / 25.3 |
| | **fine-tuned, frozen** | 90.6 / 89.1 / 80.3 | 82.3 / 80.5 / 67.4 | 86.4 / 84.8 / 73.8 (± 1.7) |
| | fine-tuned, unfrozen | 92.0 / 90.5 / 82.6 | 88.2 / 87.0 / 77.0 | 90.1 / 88.8 / 79.8 (± 1.7) |
| | **fine-tuned, unfrozen, fixed** | **92.6** / 91.5 / 84.3 | 89.6 / **89.4 / 80.9** | **91.1** / 90.4 / 82.6 (± 1.3) |
| Ours CAB2 B4 | zero-shot | 77.3 / 75.6 / 60.8 | 31.3 / 43.8 / 28.0 | 54.3 / 59.7 / 44.4 |
| | AdaBN | 58.6 / 57.7 / 40.5 | 19.4 / 26.8 / 15.5 | 39.0 / 42.3 / 28.0 |
| | **fine-tuned, frozen** | 88.4 / 85.0 / 73.9 | 73.4 / 70.9 / 55.0 | 80.9 / 78.0 / 64.4 (± 4.4) |
| | fine-tuned, unfrozen | 88.8 / 85.2 / 74.3 | 78.0 / 73.7 / 58.4 | 83.4 / 79.5 / 66.3 (± 3.4) |
| | **fine-tuned, unfrozen, fixed** | 92.5 / 91.4 / 84.2 | 88.7 / 89.0 / 80.2 | 90.6 / 90.2 / 82.2 (± 1.5) |
| Ours CAB2 V2M | zero-shot | 77.4 / 80.6 / 67.5 | 30.2 / 43.2 / 27.6 | 53.8 / 61.9 / 47.6 |
| | AdaBN | 66.2 / 65.6 / 48.8 | 17.2 / 25.6 / 14.7 | 41.7 / 45.6 / 31.7 |
| | **fine-tuned, frozen** | 90.8 / 88.4 / 79.1 | 80.8 / 78.7 / 64.9 | 85.8 / 83.6 / 72.0 (± 2.9) |
| | fine-tuned, unfrozen | 91.7 / 90.0 / 81.8 | 87.1 / 84.0 / 72.4 | 89.4 / 87.0 / 77.1 (± 1.3) |
| | **fine-tuned, unfrozen, fixed** | 92.3 / **91.6 / 84.5** | **89.9** / **89.4** / 80.8 | **91.1 / 90.5 / 82.7** (± 1.2) |

Decoder-only fine-tuning more than doubles openings IoU (≈28 → 65–67) and raises walls IoU by 12–16 points. CAB1 B4, CAB1 V2M and CAB2 V2M are within the fold spread of each other (mean IoU 72.0–73.8, std 1.7–2.9). CAB2 B4 is clearly weaker: in 4 of 5 folds its validation loss is lowest at epoch 4, so early stopping keeps an almost un-adapted model.

Unfreezing the backbone helps every model, most on openings: openings IoU +3.4 to +9.6 (to 72–77 for all but CAB2 B4), walls IoU +0.4 to +2.7, mean IoU +1.9 to +6.0. CAB1 V2M gains the most and is now clearly the best (mean IoU 79.8 ± 1.7, walls IoU 82.6, openings IoU 77.0). Its mean Rec / F1 / IoU (90.1 / 88.8 / 79.8) is above CAB1 of Kratochvila et al. (87 / 86 / 77), though their "Mean" class set is not defined. On walls, the gap to Kratochvila et al. narrows but stays clear: IoU 82.6 vs 88 (CAB1) and 91 (CAB2); F1 90.5 vs 94–95. CAB2 B4 is still the weakest: with the backbone unfrozen its best epoch is again 4–6 in 4 of 5 folds.

**Training fix (2026-12-02).** The early stops were a training bug, not an early-stopping or data problem. The CubiCasa checkpoints compute in `mixed_float16`, but fine-tuning used plain Adam without loss scaling, so small fp16 gradients underflowed to zero and training stalled (worst for CAB2 B4; diagnosis on split 0: best val mIoU 65.9 at epoch 8 without loss scaling vs 75.4–76.7 at epoch 22–32+ with it, `logs/cvc_lr_es/diagnostic/`). The fixed runs add the loss-scale optimizer, select the checkpoint on val mean IoU instead of val loss, and were run at LR 3e-5 and 1e-4 (all 5 splits × 4 models each). LR 1e-4 has the higher val mean IoU for all four models (81.4 / 83.0 / 82.2 / 82.7 vs 78.3 / 80.6 / 79.4 / 81.1), so it is used, without looking at test.

| Mean IoU, pooled (walls / openings) | CAB1 B4 | CAB1 V2M | CAB2 B4 | CAB2 V2M |
|---|---|---|---|---|
| Unfrozen, LR 3e-5, val loss, no loss scaling (previous) | 76.7 (81.9 / 71.6) | 79.8 (82.6 / 77.0) | 66.3 (74.3 / 58.4) | 77.1 (81.8 / 72.4) |
| Fixed, LR 3e-5 | 78.0 (82.6 / 73.4) | 79.9 (82.7 / 77.2) | 79.4 (82.9 / 75.9) | 80.8 (83.6 / 78.0) |
| **Fixed, LR 1e-4 (selected on val)** | **81.4** (84.0 / 78.9) | **82.6** (84.3 / 80.9) | **82.2** (84.2 / 80.2) | **82.7** (84.5 / 80.8) |

The fix alone (same LR) adds +0.1 to +3.7 mean IoU, and +13.1 for CAB2 B4, whose best epochs move from 4–6 to 113–138. The higher LR adds another +1.9 to +3.4. All four models are now within 1.3 mean IoU of each other (std over splits 1.2–1.5), walls IoU is 84.0–84.5 and openings IoU 78.9–80.9. The walls gap to Kratochvila et al. shrinks from −8.4 to **−6.5 IoU** (84.5 vs 91) and −3.4 F1 (91.6 vs 95). Mean IoU 82.7 equals their CAB2 "Mean" (82), whose class set is not defined. Best epochs are now 80–160, so runs are about 2–3× longer.

**Learning-rate history (earlier runs, before the fix).** All runs converged (longest run 158 epochs, best epochs 43–133, with CAB2 B4 at 4).

| Setting (pooled over 5 folds) | CAB1 B4 | CAB1 V2M | CAB2 B4 | CAB2 V2M |
|---|---|---|---|---|
| LR 1e-5, max 150 ep. — mean IoU (walls / openings) | 71.9 (79.9 / 63.9) | 71.2 (78.7 / 63.7) | 62.4 (72.4 / 52.5) | 70.8 (78.6 / 63.0) |
| **LR 3e-5, max 300 ep.** — mean IoU (walls / openings) | **73.7** (80.9 / 66.5) | **73.8** (80.3 / 67.4) | **64.4** (73.9 / 55.0) | **72.0** (79.1 / 64.9) |

An earlier partial run with LR 1e-4 and geometric-only augmentation exists only for CVC split 2 (and CAB2 B4 split 3). On split 2 it is still 2–3 points higher on openings IoU (72.0–74.0 vs 69.8–71.1), with walls within ±1. That is one fold, so it doesn't decide the question, but it suggests the remaining CVC gap is not only under-training. A higher LR, or the photometric augmentation hurting the openings class, are both possible. (The full LR 1e-4 run with the training fix, above, confirms the higher LR; photometric augmentation was kept.) The runs are kept in `results/finetune/cvc_lr1e-5/` and `results/finetune/lr1e-4_geomaug/`. R3D was first fine-tuned only with LR 1e-5. There the 1e-4 run without loss scaling was not better (CAB2 B4: walls 91.4 vs 91.2, openings 66.9 vs 68.9); with the fix, LR 1e-4 is clearly better (§2c).

---

## 4. WAFFLE benchmark (109 plans)

WAFFLE (Ganon et al., *WAFFLE: Multimodal Floorplan Understanding in the Wild*, WACV 2025) is a set of floorplans collected from Wikimedia Commons. Its benchmark subset has 110 hand-segmented plans: mostly churches, castles, palaces and other historic or public buildings, drawn in many styles and often with filled ("poché") walls. That is far from CubiCasa's Finnish apartment plans. Kratochvila et al. do not evaluate on WAFFLE. The published results (zero-shot only) are compared per class in §4b.

Setup: identical to CVC-FP. Labels come from `segmented_descrete_pngs` (wall → walls; door + window → openings; background + interior → bg). One plan (`StephansdomBauHistorie`) is excluded because its mask is misaligned with the image. Zero-shot uses all 10 fold models, pooled. Fine-tuning uses the same checkpoint per combination as §2c/§3c, 5-fold CV 60/20/20, LR 3e-5, max 300 epochs, patience 25. **"Fine-tuned, unfrozen, fixed"** rows (2026-12-03): the training fix of §3c, LR 1e-4 chosen on validation over 3e-5. Openings are only 1.0% of pixels (CVC-FP 1.9%, R3D test 1.5%), so openings scores are noisy. Walls, by contrast, are 11.1% (CVC-FP 2.9%) because of the thick filled walls.

| Model | Setting | Walls Rec / F1 / IoU | Openings Rec / F1 / IoU | Mean Rec / F1 / IoU |
|---|---|---|---|---|
| Ours CAB1 B4 | zero-shot (10 folds) | – / – / 55.8 | – / – / 20.8 | – / – / 38.3 |
| | zero-shot (fine-tune checkpoint) | 70.1 / 74.9 / 59.9 | 50.5 / 33.7 / 20.3 | 60.3 / 54.3 / 40.1 |
| | AdaBN | 43.8 / 52.7 / 35.7 | 37.5 / 23.9 / 13.6 | 40.7 / 38.3 / 24.6 |
| | **fine-tuned, frozen** | 89.2 / 85.1 / 74.0 | 55.9 / 52.2 / 35.3 | 72.5 / 68.7 / 54.7 (± 2.4) |
| | fine-tuned, unfrozen | 89.6 / 84.8 / 73.6 | 57.3 / 55.9 / 38.8 | 73.4 / 70.4 / 56.2 (± 2.1) |
| | **fine-tuned, unfrozen, fixed** | **90.5 / 87.5 / 77.9** | 56.4 / 57.3 / 40.2 | 73.5 / 72.4 / 59.0 (± 2.9) |
| Ours CAB1 V2M | zero-shot (10 folds) | – / – / 57.6 | – / – / 20.8 | – / – / 39.2 |
| | zero-shot (fine-tune checkpoint) | 67.6 / 72.8 / 57.2 | 44.3 / 34.3 / 20.7 | 56.0 / 53.5 / 38.9 |
| | AdaBN | 60.4 / 66.6 / 49.9 | 31.7 / 24.0 / 13.6 | 46.0 / 45.3 / 31.7 |
| | **fine-tuned, frozen** | 88.9 / 85.2 / 74.3 | 58.3 / 55.4 / 38.3 | 73.6 / 70.3 / 56.3 (± 1.5) |
| | fine-tuned, unfrozen | 89.9 / 85.5 / 74.7 | 56.0 / 54.0 / 36.9 | 73.0 / 69.7 / 55.8 (± 2.2) |
| | **fine-tuned, unfrozen, fixed** | 89.3 / 87.3 / 77.5 | 61.2 / **62.7 / 45.7** | 75.2 / **75.0 / 61.6** (± 2.1) |
| Ours CAB2 B4 | zero-shot (10 folds) | – / – / 58.1 | – / – / 18.5 | – / – / 38.3 |
| | zero-shot (fine-tune checkpoint) | 72.8 / 75.2 / 60.2 | 47.3 / 36.4 / 22.2 | 60.1 / 55.8 / 41.2 |
| | AdaBN | 49.2 / 57.9 / 40.8 | 28.5 / 25.0 / 14.3 | 38.8 / 41.5 / 27.5 |
| | **fine-tuned, frozen** | 88.6 / 86.5 / 76.2 | 59.0 / 55.0 / 37.9 | 73.8 / 70.7 / 57.1 (± 2.7) |
| | fine-tuned, unfrozen | 89.4 / 87.3 / 77.4 | **61.3** / 57.8 / 40.6 | 75.4 / 72.5 / 59.0 (± 3.6) |
| | **fine-tuned, unfrozen, fixed** | 89.2 / 87.2 / 77.3 | 58.7 / 57.7 / 40.6 | 74.0 / 72.5 / 59.0 (± 4.1) |
| Ours CAB2 V2M | zero-shot (10 folds) | – / – / 54.5 | – / – / 24.0 | – / – / 39.3 |
| | zero-shot (fine-tune checkpoint) | 60.2 / 70.6 / 54.6 | 46.4 / 37.6 / 23.1 | 53.3 / 54.1 / 38.9 |
| | AdaBN | 54.9 / 65.2 / 48.4 | 37.8 / 30.1 / 17.7 | 46.3 / 47.7 / 33.1 |
| | **fine-tuned, frozen** | 90.4 / 86.2 / 75.7 | 59.0 / 54.2 / 37.2 | 74.7 / 70.2 / 56.5 (± 2.6) |
| | fine-tuned, unfrozen | 90.2 / 86.1 / 75.6 | 61.0 / 58.9 / 41.7 | **75.6** / 72.5 / 58.7 (± 2.6) |
| | **fine-tuned, unfrozen, fixed** | 89.8 / 86.3 / 76.0 | 58.1 / 57.9 / 40.8 | 74.0 / 72.1 / 58.4 (± 3.5) |

"Zero-shot (10 folds)" is from `cross_dataset/SUMMARY.md`, pooled over all fold models. The other rows are from `finetune/SUMMARY.md` (frozen), `finetune_unfrozen/SUMMARY.md` (unfrozen) and `lossscale/SUMMARY.md` (unfrozen, fixed), for the one checkpoint that is fine-tuned, pooled over the 5 test folds. Bold marks the best of the fine-tuned rows.

- WAFFLE is the hardest target so far. Zero-shot mean IoU is 38–39 for every combination (R3D 56–69, CVC-FP 44–48). The fold spread is small for V2M (± 0.5–0.9) and larger for B4 (± 3–9), as on the other datasets.
- Decoder-only fine-tuning lifts walls IoU by about 15–21 points (to 74–76) and openings IoU by about 15–18 points (to 35–38), giving mean IoU 54.7–57.1. All four combinations are within the fold spread of each other (std 1.5–2.7). Unlike on CVC-FP, CAB2 B4 is not weaker here.
- Unfreezing the backbone changes WAFFLE much less than CVC-FP: mean IoU −0.5 to +2.2 (55.8–59.0), openings IoU −1.4 to +4.5 (36.9–41.7), walls IoU 73.6–77.4. CAB1 V2M is slightly worse unfrozen. All changes are within about one fold std.
- Runs still stop early with the backbone unfrozen (best epochs 3–70; frozen: 3–47). So the frozen backbone was not the main limit, contrary to what the frozen runs suggested. The small training set (about 65 plans per fold) and the very diverse drawing styles are the more likely limits.
- AdaBN hurts every model again.
- **Training fix (2026-12-03, `results/lossscale/SUMMARY.md`).** Loss scaling, selection on val mean IoU and LR 1e-4 (chosen on validation: val mIoU 61.5–63.1 vs 59.6–60.9 at 3e-5) help CAB1 clearly: CAB1 B4 mean IoU 56.2 → 59.0 (walls IoU 73.6 → 77.9), CAB1 V2M 55.8 → **61.6** (openings IoU 36.9 → **45.7**, the first clear WAFFLE openings gain). CAB2 is unchanged (59.0 → 59.0, 58.7 → 58.4). Mean IoU is now 58.4–61.6 and walls IoU 76.0–77.9. Unlike CVC-FP and R3D, the runs still stop early (best epochs 9–53), and the fold std (2.1–4.1) is as large as most of the differences, so only the CAB1 V2M gain is clearly above noise. The small training set and the diverse drawing styles remain the more likely limits.
- **Openings error analysis (2026-12-11, [`waffle_openings/FINDINGS.md`](waffle_openings/FINDINGS.md)).** The low openings IoU comes mainly from inconsistent opening labels (embrasures labelled in one fort plan, unlabelled in another; window = thin strip vs. whole recess; one church with whole annexes labelled as windows), not from boundary noise (±2 px: +8–9 IoU) or wall / opening confusion (about 80% of errors are opening vs. bg). About 60% of labelled doors and 49–57% of windows are found. A **gap-aware score** (2026-12-12, [`waffle_openings/GAP_AWARE.md`](waffle_openings/GAP_AWARE.md)) forgives the extent of an opening wherever label and prediction mark the same wall breach. It raises openings IoU from 40.2–45.7 to 53.1–58.0 (sites within half a wall thickness) or 60.4–65.0 (one wall thickness). Opening-site F1 is 67–70 (recall 71–74, precision 61–70) whatever the zone width. Model ranking is unchanged (CAB1 V2M best). The reported tables keep plain pixel IoU.

### 4b. Published results on the WAFFLE benchmark (zero-shot, per class)

The WAFFLE paper evaluates only models trained on CubiCasa5k, with no training on WAFFLE: the official CubiCasa5K model (Table 4: walls, doors, windows, interior, background) and a ControlNet diffusion model trained to draw CubiCasa5k walls (Table 7, walls only). To match its classes, `kfold_patch/eval_waffle_perclass.py` re-scores all 10 fold models with doors and windows kept separate (`data/tfrecords/waffle/waffle5_all`, `scripts/run_waffle_perclass.sh`). It also scores our CubiCasa5k and Zeng VGG16 baselines, which were not run on WAFFLE before. Our rows are confusion matrices pooled over the 10 fold models; "±" is the IoU std across folds.

| Method | Trained on | Walls P / R / IoU | Doors P / R / IoU | Windows P / R / IoU |
|---|---|---|---|---|
| CubiCasa5K official model (ResNet-152), WAFFLE paper Table 4 | CubiCasa5k (zero-shot) | 73.7 / 59.0 / 48.8 | 20.1 / 16.3 / 9.9 | **33.9** / 33.4 / **20.2** |
| ControlNet wall model (SD 1.4), WAFFLE paper Table 7 | CubiCasa5k walls (zero-shot) | 74.6 / **80.5** / **63.2** | – | – |
| **CAB1 B4** (ours) | CubiCasa5k (zero-shot) | 83.0 / 63.0 / 55.8 (± 11.3) | 22.7 / 22.6 / 12.8 (± 4.2) | 17.0 / 35.6 / 13.0 (± 4.2) |
| **CAB1 V2M** (ours) | CubiCasa5k (zero-shot) | 80.4 / 67.1 / 57.6 (± 1.3) | 20.4 / 23.9 / 12.4 (± 1.3) | 17.4 / 40.0 / 13.8 (± 1.2) |
| **CAB2 B4** (ours) | CubiCasa5k (zero-shot) | 82.7 / 66.2 / 58.1 (± 5.8) | 18.4 / 6.2 / 4.9 (± 4.9) | 20.3 / 36.5 / 15.0 (± 1.5) |
| **CAB2 V2M** (ours) | CubiCasa5k (zero-shot) | 83.7 / 60.9 / 54.5 (± 2.1) | 24.9 / **24.7 / 14.2** (± 0.6) | 21.6 / **40.2** / 16.3 (± 1.2) |
| CubiCasa5k VGG16 (our k-fold retrain) | CubiCasa5k (zero-shot) | **95.0** / 36.6 / 35.9 (± 3.8) | **28.1** / 4.9 / 4.4 (± 1.7) | 28.3 / 20.6 / 13.6 (± 1.7) |
| Zeng VGG16 (our k-fold retrain) | CubiCasa5k (zero-shot) | 93.9 / 29.0 / 28.4 (± 3.6) | 23.5 / 5.1 / 4.4 (± 1.1) | 34.7 / 24.0 / 16.6 (± 1.4) |

Comparability caveats:
- The WAFFLE paper uses all 110 plans; we use 109 (one misaligned mask dropped). It does not state the evaluation resolution or whether metrics are pooled over pixels or averaged per image. We cap the longest side at 812 px and pool.
- The CubiCasa5k model rows are different checkpoints. The WAFFLE paper uses the official ResNet-152 model; ours is a VGG16 k-fold retrain (same as on R3D). Ours scores lower on walls (IoU 35.9 vs 48.8), with very high precision but low recall, so the two baselines are not interchangeable.
- The WAFFLE paper's background and interior columns cannot be compared. CubiCasa has no interior class in our 6-class head, so our models predict interior as background. Merged bg + interior IoU is 93.0–93.4 for CAB and 90.7–91.5 for the VGG16 baselines.
- Merging doors + windows into openings and interior into bg reproduces the 3-class `waffle_all` results to within a few dozen pixels per fold (GPU nondeterminism).

Findings:
- **Walls:** every CAB model beats the WAFFLE paper's CubiCasa5K model zero-shot (IoU 54.5–58.1 vs 48.8, precision 80–84 vs 74, recall 61–67 vs 59). The diffusion wall model is still better (63.2), almost entirely through recall (80.5). Our models are more precise but miss about a third of the wall pixels. Which wall types are missed has not been analysed; the WAFFLE paper's own examples point to pillars and curved walls.
- **Doors:** CAB IoU 12.4–14.2 (CAB2 B4: 4.9) vs 9.9. That is slightly better, but every model is poor.
- **Windows:** CAB IoU 13.0–16.3 vs 20.2, so lower than the official model. Recall is higher (36–40 vs 33) but precision is about half (17–22 vs 34).
- **After fine-tuning (§4)**, walls IoU is 74.0–76.2 (backbone frozen), 73.6–77.4 (unfrozen) or 76.0–77.9 (unfrozen, with the training fix), above every zero-shot model including the diffusion one. That is an in-domain result (5-fold CV on the benchmark itself), and no published method is fine-tuned on WAFFLE, so there is no like-for-like published comparison.

**Other published WAFFLE numbers.** Raster2Seq (Phung & Averbuch-Elor, arXiv:2602.09016, Table 6) reports zero-shot **interior** segmentation on the WAFFLE test set. Its models are trained on CubiCasa5K, with IoU / P / R: Raster2Seq 73.9 / 81.6 / 88.6, RoomFormer 60.5 / 65.7 / 88.3, FRI-Net 56.7 / 63.4 / 84.2. Its CubiCasa5K row (46.1 / 79.9 / 52.1) is the interior column of the WAFFLE paper's Table 4. That is room/interior polygon prediction; our models do not predict interior, so it is not comparable. A search (Nov 11, 2026) found no other wall, door or window results on the WAFFLE benchmark. FGSSNet, MitUNet and FloorplanVLM do not use WAFFLE.

---

## 5. Paek et al., patch-wise SegFormer-B5 (IEEE Access 2025)

Added 2026-11-19. Paek, Cho, Jeong, Park, *Patch-Wise Analysis and Reconstruction of Large-Scale Floorplan for Digital Twin Modeling*, IEEE Access 13:215031, 2025 (doi:10.1109/ACCESS.2025.3642914; PDF in `docs/`). They segment 256×256 patches (stride 192, softmax voting in the overlaps) with SegFormer-B5, after Real-ESRGAN upscaling of every image with a side ≤ 1000 px. Training: weighted cross-entropy, 50 epochs, a single run, checkpoint chosen by validation mIoU, official dataset splits. Datasets: R2V (Liu et al. 2017; **not** our R3D), CubiCasa5K (bg / wall / door / window) and MLSTRUCT-FP (bg / wall).

**Metrics.** Their mIoU **includes background**, "per-class accuracy" is recall, and "overall accuracy" is pixel accuracy including background. They report no per-class IoU.

**Only CubiCasa5K can be compared** (both use the official 400-plan test set). We have no R2V results; MLSTRUCT-FP is compared separately below (§5b, added 2026-11-24). To match their class set, our 6-class pooled 10-fold test confusion matrices were collapsed to 4 classes (railings and stairs → background), and the metrics were recomputed in their definitions (`results/official/test/*_fold_cms.npy`, rows = GT).

| Method | mIoU (4 cl., incl. bg) | Wall acc | Window acc | Door acc | Overall acc |
|---|---|---|---|---|---|
| **Paek et al. (patch-wise + SR)** | **0.96** | **0.98** | **0.95** | **0.98** | **0.98** |
| Paek et al., same model on the whole image (their Table 4) | 0.72 | – | – | – | 0.78 |
| R2V, as retrained by Paek et al. | 0.78 | 0.89 | 0.83 (doors and windows together) | | 0.85 |
| DeepFP, as retrained by Paek et al. | 0.77 | 0.88 | 0.79 | 0.81 | 0.82 |
| **Ours CAB2 V2M** | **0.736** | 0.786 | 0.829 | 0.735 | 0.967 |
| Ours CAB1 V2M | 0.733 | 0.837 | 0.844 | 0.759 | 0.969 |
| Ours CAB1 B4 | 0.702 | 0.790 | 0.761 | 0.682 | 0.964 |
| Ours CAB2 B4 | 0.554 | 0.781 | 0.677 | 0.221 | 0.949 |
| Our CubiCasa5k VGG16 (reimplementation) | 0.654 | 0.665 | 0.660 | 0.446 | 0.963 |
| Our DeepFP VGG16 (reimplementation) | 0.637 | 0.624 | 0.612 | 0.460 | 0.959 |

Our 4-class per-class IoU (bg / wall / door / window): CAB2 V2M 0.967 / 0.687 / 0.592 / 0.699; CAB1 V2M 0.970 / 0.728 / 0.562 / 0.673. Fold-to-fold standard deviation of the 4-class mIoU: V2M ≤ 0.005, B4 0.09–0.12.

Their MLSTRUCT-FP result (Table 3, bg + wall): mIoU 0.92, wall accuracy 0.85, background accuracy 0.99, overall accuracy 0.94. Their retrained R2V and DeepFP both score 0.84 mIoU, and the original MLSTRUCT-FP U-Net (Pizarro et al. 2023) 0.77.

### 5b. MLSTRUCT-FP (added 2026-11-24)

Full results, protocol and caveats are in [`mlstruct/SUMMARY.md`](mlstruct/SUMMARY.md). MLSTRUCT-FP defines no official split, so we use 5-fold CV over the 934 plan images (seed 0, 60/20/20 per split, the same as CVC-FP/WAFFLE). Inference is tiled (768 px tiles, 25% overlap) and is **scored at native plan resolution**. `s40` means plans resampled to 40 px/m; `native` means the original 112–286 px/m. The fine-tuning recipe matches the unfrozen CVC/WAFFLE runs. Values are % mean ± std over the 5 CV test folds.

| Method | Wall Rec (= wall acc) | Wall F1 | Wall IoU | mIoU (bg+wall) | bg acc | Overall acc |
|---|---|---|---|---|---|---|
| Paek et al. (patch-wise SegFormer-B5, native, single run) | 85 | – | – | **92** | 99 | 94 |
| R2V / DeepFP, retrained by Paek et al. | – | – | – | 84 | – | – |
| Pizarro et al. U-Net (via Paek et al.) | – | – | – | 77 | – | – |
| Kratochvila et al. v1 CAB1 / CAB2 B2 (Table 9, random 60/20/20) † | 92 / 92 | 89 / **90** | 81 / **83** | – | – | – |
| **Ours CAB2 V2M, fine-tuned, training fix, s40** | **97.6 ± 0.6** | **90.8 ± 0.6** | **83.1 ± 1.0** | 91.3 ± 0.5 | **99.5** | **99.5** |
| **Ours CAB2 B4, fine-tuned, training fix, s40** | 97.5 ± 0.5 | 90.7 ± 0.6 | **83.1 ± 1.0** | 91.3 ± 0.5 | 99.5 | 99.5 |
| Ours CAB1 V2M, fine-tuned, training fix, s40 | 97.5 ± 0.7 | 90.2 ± 0.5 | 82.1 ± 0.8 | 90.8 ± 0.4 | 99.5 | 99.4 |
| Ours CAB1 B4, fine-tuned, training fix, s40 | 97.3 ± 0.7 | 90.1 ± 0.5 | 81.9 ± 0.8 | 90.7 ± 0.4 | 99.5 | 99.4 |
| Ours CAB1 V2M, fine-tuned, s40 (pre-fix) | 95.8 ± 0.8 | 86.7 ± 1.1 | 76.6 ± 1.7 | 87.9 ± 0.9 | 99.3 | 99.2 |
| Ours CAB1 B4, fine-tuned, s40 (pre-fix) | 95.1 ± 1.3 | 86.3 ± 0.9 | 75.9 ± 1.4 | 87.5 ± 0.7 | 99.3 | 99.2 |
| Ours CAB2 V2M, fine-tuned, s40 (pre-fix) | 94.2 ± 1.5 | 83.7 ± 1.4 | 71.9 ± 2.1 | 85.5 ± 1.1 | 99.2 | 99.0 |
| Ours CAB2 B4, fine-tuned, s40 (pre-fix) | 88.1 ± 2.0 | 79.4 ± 1.7 | 65.9 ± 2.3 | 82.3 ± 1.2 | 99.1 | 98.8 |
| Ours CAB1 B4, fine-tuned, native (pre-fix) | 90.7 ± 3.3 | 83.9 ± 3.0 | 72.3 ± 4.5 | 85.7 ± 2.4 | 99.3 | 99.1 |
| Ours CAB1 V2M, zero-shot, s40 (10 CubiCasa folds) | 70.1 ± 1.1 | 53.0 ± 1.5 | 36.0 ± 1.4 | 66.3 ± 0.7 | 97.4 | 96.7 |
| Ours CAB2 V2M, zero-shot, s40 (10 CubiCasa folds) | 53.5 ± 1.7 | 46.4 ± 1.7 | 30.2 ± 1.4 | 63.4 ± 0.7 | 97.9 | 96.7 |
| Ours CAB1 B4, zero-shot, s40 (10 CubiCasa folds) | 54.5 ± 1.5 | 42.7 ± 1.5 | 27.2 ± 1.2 | 61.6 ± 0.6 | 97.3 | 96.1 |
| Ours CAB2 B4, zero-shot, s40 (10 CubiCasa folds) | 46.4 ± 1.5 | 39.6 ± 1.5 | 24.7 ± 1.2 | 60.5 ± 0.6 | 97.6 | 96.3 |

**Training fix, final (2026-12-10, `results/lossscale/SUMMARY.md`, `mlstruct/SUMMARY.md` §3c).** The pre-fix rows predate the fp16 loss-scaling fix of §3c. The fixed runs (loss scaling, selection on val mean IoU, max 300 epochs, s40) chose LR 1e-4 over 3e-5 on split-0 validation for all four models; splits 1–4 then ran at 1e-4 only. All 5 splits, same splits before and after:

| Model, s40, 5-fold CV | Wall Rec | Wall precision | Wall F1 | Wall IoU | mIoU (bg+wall) |
|---|---|---|---|---|---|
| CAB1 B4: pre-fix → fixed | 95.1 → 97.3 | 79.0 → 83.8 | 86.3 → 90.1 | 75.9 → **81.9** (+6.0) | 87.5 → 90.7 |
| CAB1 V2M: pre-fix → fixed | 95.8 → 97.5 | 79.3 → 83.9 | 86.7 → 90.2 | 76.6 → **82.1** (+5.5) | 87.9 → 90.8 |
| CAB2 B4: pre-fix → fixed | 88.1 → 97.5 | 72.3 → 84.9 | 79.4 → 90.7 | 65.9 → **83.1** (+17.2) | 82.3 → 91.3 |
| CAB2 V2M: pre-fix → fixed | 94.2 → 97.6 | 75.3 → 84.9 | 83.7 → 90.8 | 71.9 → **83.1** (+11.2) | 85.5 → 91.3 |

Fold std after the fix is 0.8–1.0 wall IoU (was 1.4–2.3). The native-resolution rows were not rerun with the fix.

**Comment.**
- **Wall recall is above both references:** 97.3–97.6 with the fix (95.8 before) against 92 (v1) and 85 (Paek).
- **With the training fix, overlap metrics reach v1 and approach Paek:**
  - Wall IoU is 81.9–83.1 against v1's 81–83 (CAB2: 83.1 vs 83; before the fix 76.6 at best).
  - mIoU (bg+wall) is 90.7–91.3 against Paek's 92 (87.9 before).
- **Before the fix the gap was precision (72–79%).** The models over-segmented rather than missed walls. Most of it was the fp16 training bug: with the fix, precision is 83.8–84.9 for all four models, without any threshold tuning. The asymmetric focal loss weights recall. All reported numbers use plain argmax (p_wall > 0.5). A validation-tuned cutoff (`threshold_tuning/SUMMARY.md`; all 5 s40 splits, pre-fix models) picks p_wall > 0.72–0.85. On test it gives wall IoU +1.8 to +4.0 (CAB1 V2M 76.6 → 80.6), mIoU +1.0 to +2.1, precision +6.3 to +8.1 and recall −4.1 to −5.1, in 5 of 5 splits for every model. That is the only dataset where tuning helps (see Summary). It closes most of the gap to v1 and about half the gap to Paek, but it is not used in the tables. **Re-tuned on the fixed models (2026-12-11, `threshold_tuning/SUMMARY.md`, all 20 s40 runs):** the cutoff is again p_wall > 0.88–0.90 and gives wall IoU +3.1 to +3.5 (to 85.0–86.6), mIoU (bg+wall) +1.6 to +1.8 (to 92.3–93.1), precision +6.0 to +6.7 (to 89.8–91.6) and recall −3.3 to −3.4 (to 94.0–94.2), in 5 of 5 splits for every model. Tuned, wall IoU is above v1 (81–83) and mIoU is level with or above Paek's 92. The tables still report argmax.
- **Paek's overall accuracy of 0.94 is not consistent with their own bg accuracy of 0.99.** With about 3% wall pixels, as in our masks, overall ≈ bg accuracy. The same problem as their CubiCasa table (§5).
- **Resampling to a fixed metric scale clearly beats native-resolution tiles:**
  - Fine-tuned wall IoU drops by 3.6 to 13.2 points at native for every model.
  - Zero-shot it drops by up to 10.
  - We therefore report s40 as the main setting.
- **Zero-shot is weak (wall IoU 25–38)** because MLSTRUCT-FP annotates only structural walls. Thin partition walls that the CubiCasa models segment count as false positives (precision 32–43%).
- **The model ranking after fine-tuning was CAB1 V2M ≈ CAB1 B4 > CAB2 V2M > CAB2 B4.** CAB1 was better here, unlike on R3D/CVC-FP. With the training fix all four are within 1.2 wall IoU (CAB2 83.1, CAB1 81.9–82.1), so the ranking was a training artefact, as on CVC-FP.
- **AdaBN hurts again** (−1 to −10 IoU).
- † v1's split and tiling are undocumented, so the comparison (level after the fix, 4–6 IoU behind before) is indicative only.

**Comment.**
- **At equal input handling we are on par with them.** Their own SegFormer-B5 on the resized whole image reaches 0.72 mIoU on CubiCasa5K, compared with our 0.733–0.736 (CAB1/CAB2 V2M), so our CNN models match a much larger transformer. Their reported gain comes almost entirely from the patch-wise + super-resolution input pipeline, not from the network.
- **Their headline numbers are hard to reconcile with other published results:**
  - A 4-class mean of 0.96 implies door and window IoU of about 0.95. The best door IoU published on this test set that we know of is 0.54–0.59 (Kalervo et al. 53.6; ours 59.2).
  - Overall accuracy of 0.82–0.85 for their baselines is below what predicting only background would give (bg is 87–90% of pixels). Every one of our models scores ≥ 0.95.
  - Their tables disagree with each other: R2V with patches is 0.87 mIoU in Table 2 but 0.92 in Table 4.
  - They report 0.99 wall accuracy on R2V, although they note themselves that R2V walls are single-line annotations without thickness.
  - Their retrained DeepFP (0.77 mIoU) is far above our reimplementation (0.64) on the same test set.
- **The labels are probably rasterised differently.** Their Table 1 (training set) gives wall / door / window pixel ratios of 9.7 / 1.03 / 2.16%. Our test set has 7.2 / 0.72 / 1.70%. Thicker masks make IoU easier to score.
- **The evaluation setup also differs:** they score at the super-resolved resolution, from a single run with no variance, against our 10 pooled fold models.
- **Conclusion:** the numbers cannot be compared directly. The only like-for-like comparison is their full-image ablation, and there we match it. A fair claim needs their code. On MLSTRUCT-FP, where we now evaluate our models ourselves (§5b), their numbers look more plausible: we are above them on wall recall and below them on mIoU.

## 6. Ours vs. the best other published results, all datasets (Kratochvila et al. excluded)

Added 2026-12-01; R3D and WAFFLE fine-tuned rows updated with the training fix 2026-12-03. One row per dataset and metric: our best model against the strongest published result **other than** Kratochvila et al. (their numbers are in §1a, §2a, §3a and §5b). All values are pixel-wise %. n/c = not comparable.

| Dataset | Metric | Setting | **Ours (best)** | Best published SOTA (excl. Kratochvila et al.) | Δ |
|---|---|---|---|---|---|
| **CubiCasa5k** (400 test) | Walls IoU | in-domain | 72.8 (CAB1 V2M) | 73.0 Kalervo et al. 2019 · 69.4 official ckpt (our eval) | −0.2 / **+3.4** |
| | Doors IoU | in-domain | **59.2** (CAB2 V2M) | 56.9 official ckpt · 53.6 Kalervo | **+2.3** |
| | Windows IoU | in-domain | **69.9** (CAB2 V2M) | 66.8 Kalervo · 65.9 official ckpt | **+3.1** |
| | Railings IoU | in-domain | 28.0 | 29.8 official ckpt | −1.8 |
| | Wall Boundary IoU / clDice | in-domain | **47.5 / 87.2** | 40.2 / 79.1 official ckpt | **+7.3 / +8.1** |
| | Room F1 (reconstruction, val-tuned post-processing) | in-domain | 70.0 (CAB2 V2M) | 72.5 official ckpt | −2.5 |
| **R3D** (53 test) | Walls Rec | fine-tuned | 97.7 (CAB1 V2M) | 98 DeepFloorplan · 95 Offset-Guided Attn (Wang & Sun 2022) · 95 Zhang et al. 2020 | −0.3 |
| | Openings Rec | fine-tuned | **89.0** (CAB2 V2M) | 83 DeepFloorplan · 83 Wang & Sun · 82 Zhang et al. | **+6.0** |
| | Walls IoU | fine-tuned | 94.4 (CAB1 B4) | none published ¹ | — |
| | Mean IoU | fine-tuned | 85.6 (CAB2 V2M) | 74 Wang & Sun / Zhang et al. ² | n/c ² |
| | Walls IoU | zero-shot | **82.1** | 69.2 official ckpt | **+12.9** |
| **CVC-FP** (122) | Walls IoU | fine-tuned | 84.5 (CAB2 V2M) | 95.0 U-Net (Versailles-FP paper) · 94.4 Dodge et al. 2017 ³ | n/c ³ |
| | Openings F1 / mean IoU | fine-tuned | 89.4 / 82.7 | none published | — |
| | Walls IoU | zero-shot | **66.5** (CAB2 V2M) | 57.5 official ckpt · 29.6 Graumann et al. 2025 | **+9.0 / +36.9** |
| **WAFFLE** (109) | Walls IoU | zero-shot | 57.6 (CAB1 V2M) | 63.2 ControlNet wall model · 48.8 CubiCasa (WAFFLE paper) | −5.6 / **+8.8** |
| | Doors / Windows IoU | zero-shot | **14.2** / 16.3 | 9.9 / 20.2 CubiCasa (WAFFLE paper) | **+4.3** / −3.9 |
| | Walls IoU / mean IoU | fine-tuned | 77.9 (CAB1 B4) / 61.6 (CAB1 V2M) | none published | — |
| **MLSTRUCT-FP** (934, bg/wall) | Wall Rec | fine-tuned | **97.6** (CAB2 V2M) | 85 Paek et al. 2025 | **+12.6** |
| | Wall IoU | fine-tuned | 83.1 (CAB2 V2M / B4) | none published | — |
| | mIoU (bg + wall) | fine-tuned | 91.3 (CAB2 V2M / B4) | 92 Paek et al. 2025 · 84 R2V / DeepFP (retrained by Paek) · 77 Pizarro et al. 2023 U-Net | −0.7 / **+7.3** / **+14.3** |
| | Wall IoU | zero-shot | 36.0 | none published | — |

¹ The other R3D papers report per-class recall ("class accuracy") only.
² Their mIoU includes the room classes; ours is walls + openings.
³ Secondary sources; probably the wall/background mean IoU of binary segmentation, so inflated compared with a walls-class IoU (§3b).
⁴ MLSTRUCT-FP fine-tuned rows use the training fix (§5b, 5-fold CV, s40; final 2026-12-10).

Without Kratochvila et al., the only remaining fine-tuned CVC-FP references are not comparable, and the R3D walls IoU and MLSTRUCT-FP wall IoU columns have no other published value. On CubiCasa5k and WAFFLE nothing changes, because Kratochvila et al. are not on the official 400-plan test set and did not evaluate WAFFLE.

## 7. Kratochvila et al. vs. this repo vs. the best other published result, and open weaknesses

Added 2026-12-01; updated 2026-12-03 (training fix for R3D and WAFFLE) and 2026-12-10 (final MLSTRUCT-FP with the fix, CubiCasa forgetting). FT = fine-tuned, ZS = zero-shot, n/c = not comparable. All values are pixel-wise %.

| Dataset | Metric | Kratochvila et al. (paper) | **This repo (best)** | Best other published | Repo vs. paper |
|---|---|---|---|---|---|
| **CubiCasa5k** | Walls / doors / windows IoU | 83 / 70 / 82 ᵃ | 72.8 / 59.2 / 69.9 | 73.0 / 56.9 / 66.8 | −10 / −11 / −12 ᵃ |
| | Railings / stairs IoU | 63 / 81 ᵃ | 28.0 / 49.9 | 29.8 / – | −35 / −31 ᵃ |
| | 5-class mean IoU | 76 ᵃ | 55.1 | – | −21 ᵃ |
| **R3D** | Walls recall | 94 | **97.7** FT · 85.1 ZS | 98 (DeepFloorplan) | **+3.7** |
| | Walls IoU | 90 | **94.4** FT · 82.1 ZS | – | **+4.4** |
| | Openings recall | – | **89.0** FT | 83 | new |
| | Mean IoU | 82 ᵇ | **85.6** FT | n/c | +3.6 ᵇ |
| **CVC-FP** | Walls IoU / F1 | **91 / 95** | 84.5 / 91.6 FT · 66.5 ZS | n/c | **−6.5 / −3.4** |
| | Mean IoU | 82 ᵇ | 82.7 FT | – | +0.7 ᵇ |
| **WAFFLE** | Walls IoU | – | 77.9 FT · 57.6 ZS | 63.2 ZS | new |
| **MLSTRUCT-FP** | Wall recall | 92 (v1) | **97.6** FT | 85 (Paek) | **+5.6** |
| | Wall F1 / IoU | 90 / 83 (v1) | **90.8 / 83.1** FT ᶜ | – | +0.8 / +0.1 |
| **Protocol** | Runs | 1 per dataset, splits not published | 10-fold CubiCasa; 5-fold CVC-FP / WAFFLE / MLSTRUCT-FP, with ± std | — | stronger |
| | Training | in-domain, one model per dataset | CubiCasa → zero-shot + fine-tuned | — | different |

ᵃ The paper scores a curated 560-plan subset; the repo scores the official 400-plan test set.
ᵇ The paper does not define its "Mean" class set.
ᶜ With the training fix, 5-fold CV (§5b); before the fix 86.7 / 76.6 (−3.3 / −6.4).

**In short:** the repo matches or beats the paper on R3D and on MLSTRUCT-FP wall recall. It adds WAFFLE, zero-shot transfer, boundary and reconstruction metrics, ablations and fold variance. It is behind the paper on CVC-FP walls (−6.5 IoU after the training fix) and by a wide, unexplained margin on CubiCasa. On MLSTRUCT-FP wall IoU the training fix brings it level with v1 (83.1 vs 83, 5-fold CV).

### 7a. Weaknesses of the paper (Kratochvila et al.)

- **Curated CubiCasa subset:** the headline 76 mean IoU comes from 560 refined plans, so it cannot be compared with any other CubiCasa result.
- **"Mean" undefined:** the classes behind the R3D and CVC-FP means are not stated.
- **No openings on R3D or CVC-FP:** so the standard comparison with DeepFloorplan's door and window class accuracy is missing.
- **Splits not published, single run:** the CVC-FP 60/20/20 split and the R3D validation split are not listed, and no variance is reported. B4 varies by ± 14 mean IoU across our folds.
- **MLSTRUCT-FP dropped in v2,** although it is the multi-unit benchmark and v1 leads there on wall recall and wall IoU.
- **No cross-dataset evaluation and no WAFFLE:** every dataset gets its own model.
- **R3D walls recall (94)** is below the DeepFloorplan family (95–98).

### 7b. Weaknesses of this repo

**Results gaps**
1. **CubiCasa gap to the paper is unexplained.** Walls are about 10 IoU behind, which the curated subset may explain, but railings (−35) and stairs (−31) are behind by far more than that plausibly accounts for. No evaluation on the 560-plan subset (or an approximation of it) exists, so the gap is attributed to the subset without evidence.
2. **CVC-FP walls are −6.5 behind the paper** (was −8.4). *Addressed 2026-12-02 (§3c):* the CAB2 B4 early stops were fp16 gradient underflow (no loss scaling); with the fix and the full LR 1e-4 run, all four models reach walls IoU 84.0–84.5 and mean IoU 81.4–82.7. The remaining walls gap is not a training failure; likely causes are the different test plans and in-domain training from scratch.
3. **MLSTRUCT-FP wall IoU was −6.4 behind v1,** due to over-segmentation (precision 75–79%). *Addressed 2026-12-10 (§5b):* the over-segmentation was largely the fp16 training bug; with the fix, 5-fold CV gives wall IoU 81.9–83.1 and precision 83.8–84.9 for all four models, level with v1. Re-tuned threshold on the fixed models (2026-12-11): wall IoU 85.0–86.6, precision 89.8–91.6 (not used in the tables).
4. **WAFFLE openings stay at 40–42 IoU for three of four models;** unfreezing did not help, and the training fix (§4, 2026-12-03) lifts only CAB1 V2M (36.9 → 45.7). *Diagnosed 2026-12-11 ([`waffle_openings/FINDINGS.md`](waffle_openings/FINDINGS.md)):* mostly label conventions, not the model. Openings are marked inconsistently across plans: whole embrasures in some plans, a thin strip at the wall face in others, unlabelled wall gaps in others, and one plan labels whole annexes as windows (9.6% of all errors). ±2 px tolerance adds only 8–9 IoU; about 80% of the errors are opening vs. bg, not opening vs. wall; the 10 worst plans hold 36% of all errors. Dropping the three clearly inconsistent plans gives +2 to +4 IoU. Openings differences under about 5 IoU on WAFFLE are not meaningful. A gap-aware score (2026-12-12, §4, [`waffle_openings/GAP_AWARE.md`](waffle_openings/GAP_AWARE.md)) that forgives the opening's extent within the same wall breach gives 53.1–58.0 IoU (T = 8) and opening-site F1 67–70; it is a diagnostic only.
5. **Room recovery trails the official CubiCasa5K checkpoint** by 2.5 room F1 (70.0 vs 72.5) after validation-tuned post-processing; before, 57 vs 65 (§1c). *Mostly addressed 2026-12-02.*

**Methodology risks**

6. **D-2 resolution bug:** the CubiCasa TFRecords squash plans to ≤ 812 px without keeping the aspect ratio. All CubiCasa numbers are scored on these masks, and full-resolution scoring costs 3–6 walls IoU. The data has not been rebuilt and the models have not been retrained.
7. **The loss ablation contradicts the paper** (focal loss + AWL alone is better), but it rests on one seed, and the champions come from a different training run. *Not pursued (2026-12-10):* a second seed was started (4 of 20 runs) and dropped; this stays a known limitation.
8. **Test leakage in hyperparameter choice:** the CVC-FP fine-tuning LR was chosen after seeing pooled test scores, and WAFFLE and the unfrozen runs reused it. *Fixed (2026-12-02/03): the LR is now chosen on validation only, for CVC-FP, R3D, WAFFLE and MLSTRUCT-FP (split 0).*
9. **Fine-tuned results rest on few runs:** one starting fold model per combination, and a single 53-plan R3D test split. Differences under about 1 point, and model rankings, are not meaningful.
10. **No like-for-like protocol with the paper:** no in-domain training from scratch per dataset and no ImageNet-only baseline. *Checked 2026-12-10 (§7c):* the fine-tuned models lose much of their CubiCasa accuracy (walls IoU −11 to −27, 6-class foreground mIoU −22 to −37 on average), so each fine-tuned model is a dataset-specific model, as in the paper, not a general one.
11. **B4 is unstable** (± 14 mean IoU across folds on CubiCasa), so B4 rows that win on R3D and WAFFLE may be lucky folds.
12. **Paek et al.'s 0.96 CubiCasa claim is not resolved;** it is argued down from inconsistencies in their tables (§5), not reproduced.

**Suggested order of work:** rebuild the CubiCasa data with the D-2 fix and evaluate on a curated subset (settles 1 and 6). Done: threshold tuning on the fixed MLSTRUCT-FP and CVC-FP models (3; 2026-12-11), the WAFFLE openings diagnosis (4; 2026-12-11), the MLSTRUCT-FP rerun with the fix (3), the CubiCasa forgetting check (10), the CVC-FP LR 1e-4 run and the early-stopping / loss-scaling fix (2, 8), the same fix for R3D and WAFFLE, and validation-tuned room post-processing (5).

### 7c. How much CubiCasa accuracy the fine-tuned models lose (added 2026-12-10)

All 88 fine-tuned models (frozen backbone: R3D, CVC-FP, WAFFLE; unfrozen with the training fix, LR 1e-4: same three datasets) and their four starting checkpoints, scored on the official CubiCasa5k test set (400 plans) with the k-fold evaluation loop. Full tables: [`finetune_on_cubicasa/SUMMARY.md`](finetune_on_cubicasa/SUMMARY.md) (`kfold_patch/eval_finetuned_on_cubicasa.py`, `kfold_patch/summarize_finetune_on_cubicasa.py`). MLSTRUCT-FP models were not included (wall-only head, weights of the pre-fix runs deleted). Mean change against the starting checkpoint over the four models, in IoU points:

| Fine-tuned on | Pixel acc | Walls IoU | Openings IoU (3-cl) | mIoU walls+openings (3-cl) | mIoU fg (6-cl) |
|---|---|---|---|---|---|
| R3D, frozen backbone | −2.3 | −17.8 | −13.2 | −15.5 | −22.4 |
| R3D, unfrozen, fixed | −3.8 | −27.2 | −25.8 | −26.5 | −34.7 |
| CVC-FP, frozen backbone | −3.7 | −11.2 | −32.7 | −22.0 | −32.5 |
| CVC-FP, unfrozen, fixed | −4.5 | −15.4 | −40.7 | −28.0 | −35.8 |
| WAFFLE, frozen backbone | −2.2 | −11.0 | −19.3 | −15.1 | −28.0 |
| WAFFLE, unfrozen, fixed | −3.3 | −17.7 | −35.5 | −26.6 | −37.2 |

The checkpoints start at walls IoU 69.8–72.7 and 5-class foreground mIoU 53.7–58.3.

- **Forgetting is large everywhere.** Walls IoU on CubiCasa falls to 43–65; the 3-class mean (walls + openings) to 41–59.
- **Unfreezing forgets more than decoder-only fine-tuning** (walls −15 to −27 against −11 to −18), consistent with the larger target-domain gains of unfrozen training. Frozen-backbone models keep more because the encoder is untouched, yet still lose 11–18 walls IoU through the decoder.
- **Classes not trained during fine-tuning collapse:** stairs IoU falls to about 0 in most models (railings + stairs count as bg in the 3-class fine-tuning), railings to 0–14. The doors / windows split also degrades (doors −8 to −53), since only their sum is supervised.
- **CVC-FP hurts openings most** (−33 to −41 IoU): its openings are drawn very differently from CubiCasa's.
- Practical consequence: one CubiCasa-generic model plus per-dataset fine-tuned copies, not a single model that covers all; joint or regularised fine-tuning (e.g. mixing CubiCasa batches) would be needed for that and has not been tried.

---

## Summary

- **Official CubiCasa5K checkpoint, same evaluation (§1c, 2026-11-27):** CAB1 V2M beats it on walls (72.8 vs 69.4), and CAB2 V2M beats it on doors (59.2 vs 56.9) and windows (69.9 vs 65.9). It is ahead on railings (29.8 vs 28.0), and the 4-class mean is about equal. Our models transfer zero-shot much better (R3D walls 82.1 vs 69.2), but the official model recovers more rooms from its predictions (room F1 65.4 vs 57.3; with post-processing tuned on validation 72.5 vs 70.0 for CAB2 V2M).
- **Best combination zero-shot: CAB2 + EfficientNetV2M.** It has the best mean IoU on every dataset (CubiCasa5k 55.1, R3D test 68.7, CVC-FP 46.9) and by far the smallest variance between folds on R3D and CVC-FP (mIoU std ≤ 0.4 points, against 4–11 for B4). CAB1 V2M is close and slightly better on CubiCasa walls. CAB2 B4 is consistently the weakest.
- **Against Kratochvila et al.:** our numbers are lower everywhere. On CubiCasa this mostly reflects the full, noisier test set (400 plans) against their curated 560-plan subset. On R3D and CVC-FP it is zero-shot against in-domain training. The R3D gap is small (walls IoU 82 vs 90). The CVC-FP gap is larger (66 vs 91), as expected given its scanned, stylistically different plans.
- **Against SOTA:** on CubiCasa5k, the openings and railing classes improve over the original CubiCasa5k model. On R3D, zero-shot performance beats in-domain DeepLabV3+/PSPNet on openings but stays below DeepFloorplan-family methods. On CVC-FP, ours is the strongest zero-shot result found, far above the only other one.
- **Fine-tuned (like-for-like, §2c/§3c):** decoder-only fine-tuning (frozen backbone) already closes the R3D gap. Walls IoU is 91.2–93.4 against the 90 of Kratochvila et al., and walls/openings recall (96.6–97.4 / 81.5–83.4) is close to DeepFloorplan (98 / 83). On CVC-FP, mean IoU rises from about 46 to 72–74 and openings IoU from about 28 to 65–67, but walls IoU (79.1–80.9) is still clearly below the 88–91 of Kratochvila et al.. After fine-tuning, CAB1 B4, CAB1 V2M and CAB2 V2M are within noise of each other, so the CAB2 V2M advantage seen zero-shot disappears. CAB2 B4 stays the weakest. AdaBN alone hurts every model on both datasets.
- **Backbone unfrozen (§2c/§3c/§4, Nov 13):** training the encoder too helps every model on R3D (mean IoU +1.0 to +3.1; best CAB2 V2M 83.2, openings recall 84–87, now above DeepFloorplan's 83) and on CVC-FP (mean IoU +1.9 to +6.0; best CAB1 V2M 79.8, openings IoU 77.0). CVC-FP walls IoU rises only to 81.8–82.6 (CAB2 B4: 74.3), so the gap to the 88–91 of Kratochvila et al. narrows but remains. **With the training fix (loss scaling, val-mIoU selection, LR 1e-4 chosen on val; 2026-12-02)** CVC-FP reaches mean IoU 81.4–82.7 and walls IoU 84.0–84.5 for all four models, CAB2 B4 included. On WAFFLE, unfreezing changes mean IoU by only −0.5 to +2.2. **The same fix on R3D and WAFFLE (2026-12-03):** R3D mean IoU 84.3–85.6 (+1.8 to +3.8; walls IoU 94.0–94.4, openings recall 87–89, all above the paper and DeepFloorplan's openings), WAFFLE 58.4–61.6 (CAB1 +2.8 / +5.8, CAB2 unchanged). On MLSTRUCT-FP (5-fold CV, 2026-12-10) wall IoU rises to 81.9–83.1 for all four models (+5.5 to +17.2).
- **WAFFLE (§4):** the hardest dataset. Zero-shot mean IoU is 38–39, and decoder-only fine-tuning reaches 54.7–57.1 (walls IoU 74–76, openings 35–38). The four combinations are tied after fine-tuning; unfreezing the backbone gives 55.8–59.0 (walls 74–77, openings 37–42). Against the WAFFLE paper (§4b, zero-shot), every CAB model beats the official CubiCasa5K model on walls (IoU 54.5–58.1 vs 48.8) and doors (12–14 vs 10, except CAB2 B4), but not on windows (13–16 vs 20). The ControlNet wall model (63.2) is still ahead zero-shot.
- **Against Paek et al. (IEEE Access 2025, §5):** their patch-wise SegFormer-B5 reports 0.96 4-class mIoU on CubiCasa5K, against 0.736 for ours. Their own whole-image ablation (0.72) is on par with ours, though, and their numbers are internally inconsistent, so the gap is not a like-for-like result. On MLSTRUCT-FP (§5b, 5-fold CV, tiled), before the training fix our best model (CAB1 V2M) reached wall recall 95.8 (theirs 85) but mIoU 87.9 (theirs 92) and wall IoU 76.6, below the 81–83 of v1; the gap was precision. With the fix (5-fold CV) all four models reach wall IoU 81.9–83.1, recall 97.3–97.6 and mIoU 90.7–91.3, level with v1 and 0.7 below Paek.
- **Decision threshold (2026-11-25):** every number in this document uses plain argmax. Validation-tuned per-class offsets were tried on the fine-tuned runs (`kfold_patch/tune_threshold.py`, results in [`threshold_tuning/SUMMARY.md`](threshold_tuning/SUMMARY.md); inference only, no retraining) and stopped after R3D, CVC-FP and most of WAFFLE:
  - R3D: about +0.1 test mIoU.
  - CVC-FP: +0.2 to +0.6, within the fold-to-fold spread.
  - WAFFLE: −0.6 to +0.2, so tuning often hurts there.
  - MLSTRUCT-FP: the only clear gain, +1.8 to +4.0 wall IoU (s40, 5/5 splits; a second pass on Dec 1–2, §5b).
  The tuned numbers are therefore not reported in the tables. All of these were tuned on the pre-fix models.
  - **Re-tuned on the fixed models (2026-12-11):** CVC-FP (`cvc_lr_es/lr1e-4/`) gains +0.0 to +0.1 mIoU (walls +0.1 to +0.3, openings ±0.0), i.e. nothing. MLSTRUCT-FP s40 (`lossscale/mlstruct/lr1e-4/`) again gains clearly: wall IoU +3.1 to +3.5 (to 85.0–86.6) and mIoU (bg+wall) +1.6 to +1.8 (to 92.3–93.1), by trading recall (−3.4) for precision (+6.0 to +6.7), in 5/5 splits for every model. MLSTRUCT-FP is the only dataset where a tuned cutoff is worth reporting. R3D and WAFFLE were not re-tuned, since pre-fix tuning gave them nothing.
- **CubiCasa forgetting (§7c, 2026-12-10):** every fine-tuned model loses much of its CubiCasa accuracy (walls IoU −11 to −27, 6-class foreground mIoU −22 to −37 on average); unfreezing forgets more than decoder-only training, and stairs / railings, which fine-tuning does not supervise, collapse to near 0.
- **Open follow-ups:** R2V / LIFULL (access granted 2026-12-10, image list in `data/r2v/`, `docs/R2V_DATA.md`), CVC-FP without photometric augmentation (the LR 1e-4 run and the CAB2 B4 early-stop fix are done, §3c), MLSTRUCT-FP native resolution with the fix, the frozen-backbone rows (still pre-fix), an ImageNet-only baseline (decoder trained from scratch on the target data), and fine-tuning that keeps CubiCasa accuracy (e.g. mixed CubiCasa batches), if one model for all datasets is wanted.


## Sources
- Kratochvila et al., arXiv:2408.01526 — https://arxiv.org/abs/2408.01526
- Kalervo et al., CubiCasa5K, SCIA 2019 — https://arxiv.org/abs/1904.01920
- Zeng et al., Deep Floor Plan Recognition Using a Multi-Task Network, ICCV 2019 — https://arxiv.org/abs/1908.11025
- Wang & Sun, Offset-Guided Attention Network, arXiv 2022 — https://arxiv.org/abs/2210.17411
- Zhang et al., Direction-Aware Learnable Additive Kernels, arXiv 2020 — https://arxiv.org/abs/2001.11194
- Ganon et al., WAFFLE: Multimodal Floorplan Understanding in the Wild, WACV 2025 — https://arxiv.org/abs/2412.00955
- Phung & Averbuch-Elor, Raster2Seq: Polygon Sequence Generation for Floorplan Reconstruction, arXiv 2026 — https://arxiv.org/abs/2602.09016
- Paek et al., Patch-Wise Analysis and Reconstruction of Large-Scale Floorplan for Digital Twin Modeling, IEEE Access 13, 2025 — https://doi.org/10.1109/ACCESS.2025.3642914
- Pizarro et al., Large-scale multi-unit floor plan dataset (MLSTRUCT-FP), Autom. Construct. 156, 2023 — https://github.com/MLSTRUCT/MLSTRUCT-FP
- Norrby et al., FGSSNet, arXiv 2025 — https://arxiv.org/abs/2507.10343
- Graumann et al., Rotation Invariance in Floor Plan Digitization using Zernike Moments, arXiv 2025 — https://arxiv.org/abs/2504.03241
- Dodge, Xu, Stenger, Parsing Floor Plan Images, MVA 2017 — https://bjornstenger.github.io/papers/dodge_mva2017.pdf
- Versailles-FP dataset paper (U-Net on CVC-FP) — https://www.researchgate.net/publication/350088184_Versailles-FP_dataset_Wall_Detection_in_Ancient

## Document history

- Compiled 2026-11-09.
- Fine-tuning sections (§2c, §3c) added 2026-11-09/10.
- WAFFLE (§4, §4b) added 2026-11-11.
- Backbone-unfrozen fine-tuning rows added 2026-11-13.
- MLSTRUCT-FP (§5b) added 2026-11-24.
- Official CubiCasa5K checkpoint, resolution, boundary and reconstruction metrics (§1b, §1c) added 2026-11-27.
- All-dataset table without Kratochvila et al. (§6) and paper vs. repo comparison with weaknesses (§7) added 2026-12-01.
- CVC-FP training fix with the LR chosen on validation (§3c) and validation-tuned room post-processing (§1c) added 2026-12-02.
- The same training fix for R3D (§2c) and WAFFLE (§4), with interim MLSTRUCT-FP results (§5b), added 2026-12-03.
- Final 5-fold MLSTRUCT-FP results with the fix (§5b, §6, §7) and the CubiCasa forgetting check (§7b item 10, §7c) added 2026-12-10.
- 2026-12-12: header and history reorganised; threshold re-tuning on the fixed models and WAFFLE openings diagnosis / gap-aware score added.
