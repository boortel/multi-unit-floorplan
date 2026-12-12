# TODO (written 2026-12-10, before the container rebuild)

Context: `results/archive/HANDOVER_2026-12.md` (state, what ran, file list). Results: `results/COMPARISON_paper_sota.md`,
`results/OVERVIEW_all_datasets.md`, `results/EXPERIMENT_REGISTRY.md`. `/workspaces` is a persistent mount, so
`models/`, `data/` and `results/` survive the rebuild; `~/` and `/tmp` (incl. Claude memory and scratchpad) do not.

## 1. Right after the rebuild

- [ ] **GPUs:** `nvidia-smi` failed on 2026-12-10 with `Failed to initialize NVML: Unknown Error`. Check it works
      and which GPUs are free (they are shared; earlier runs used GPU 0 and GPUs 2 + 3).
- [ ] **Commit:** nothing from 2026-12-01 on is committed (list in HANDOVER §7, plus `TODO.md`, `docs/R2V_DATA.md`,
      `docs/r2v_lifull_images.txt`, `kfold_patch/{eval,summarize}_finetuned_on_cubicasa.py`,
      `scripts/run_finetune_on_cubicasa.sh`, `results/finetune_on_cubicasa/`). Branch `simon_devcontainer`.
- [ ] `~/torchvenv` (PyTorch venv, only for the official CubiCasa5K checkpoint): recreate if needed with the recipe in
      `results/archive/HANDOVER_2026-11_fullres_boundary.md`.

## 2. R2V / LIFULL (new dataset; access granted 2026-12-10)

- [ ] Copy the images listed in `data/r2v/r2v_lifull_images.txt` (1,279; tracked copy `docs/r2v_lifull_images.txt`)
      from the LIFULL HOME'S archive to `data/r2v/images/<same relative path>`. Check a few against
      `data/r2v/annotations/` (same path, `.txt`) that the archive layout matches. Details: `docs/R2V_DATA.md`.
- [ ] Rasterise the vector annotations to 3-class masks (bg / walls / openings; R2V walls are single lines without
      thickness, so a wall width must be chosen, cf. DeepFloorplan's `_wall.png`), e.g. a
      `kfold_patch/prepare_r2v.py` in the style of `prepare_mlstruct.py`, then TFRecords via
      `create_cross_tfrecords.py`.
- [ ] Choose the split: Liu et al.'s split was never published. Either 5-fold CV over the 1,279 images (as CVC-FP /
      WAFFLE / MLSTRUCT-FP) or DeepFloorplan's 679 / 100 (`data/r2v/splits_deepfloorplan/`, renumbered images
      from their own download, no mapping to LIFULL IDs).
- [ ] Zero-shot all CAB models, then fine-tune with the fixed recipe (`--unfreeze --loss_scale --monitor val_miou
      --min_epochs 20 --patience 25 --epochs 300`, LR chosen on validation only). Report walls / openings recall
      (DeepFloorplan, Knechtel Table 4) and IoU. Literature: `results/LITERATURE_REVIEW.md` §3 item 5.

## 3. Open work from the fp16 fix

- [x] **Done 2026-12-11** (40/40, `results/threshold_tuning/fixed/`; MLSTRUCT-FP wall IoU +3.1 to +3.5, CVC-FP ±0.1). Threshold tuning on the fixed models: `SRCS=` in `scripts/run_threshold_tuning.sh` →
      `results/lossscale/mlstruct/lr1e-4/` and `results/cvc_lr_es/lr1e-4/`; then
      `python kfold_patch/summarize_threshold.py`, and update COMPARISON §5b and the MLSTRUCT notes.
- [ ] Optional: MLSTRUCT-FP native resolution with the fix (~7 h per run); the frozen-backbone rows (still pre-fix);
      CVC-FP without photometric augmentation; extend `summarize_all_datasets.py` and regenerate
      `results/ALL_DATASETS_tables.md`.
- [x] Deleted 2026-12-10: unselected-LR checkpoints (5.2 GB), pre-fix MLSTRUCT-FP native models (2.4 GB), old
      CubiCasa training / HPO logs (0.7 GB); list in `logs/deleted_2026-12-10.txt`.

## 4. Other open items (COMPARISON §7b)

- [x] Loss ablation, seed 2: **dropped 2026-12-10** (user decision). 4 / 20 runs complete, not evaluated; all
      model dirs kept, notes in HANDOVER §3a and REGISTRY §5d. §7b item 7 stays open as a known limitation.
- [ ] CubiCasa: rebuild the TFRecords with the D-2 resolution fix and evaluate on a curated subset (items 1, 6).
- [x] WAFFLE openings (40–46 IoU): **diagnosed 2026-12-11**, mainly inconsistent opening labels in the benchmark
      (`results/waffle_openings/FINDINGS.md`; item 4). Gap-aware score done 2026-12-12 (`GAP_AWARE.md`: IoU +13 at
      T = 8, site F1 67–70; diagnostic only). Optional follow-ups listed in FINDINGS.
- [ ] Forgetting (§7c): if one model for all datasets is wanted, try fine-tuning with mixed CubiCasa batches.
- [ ] ImageNet-only / from-scratch in-domain baseline (item 10).
- [ ] Decide: delete `data/tfrecords/cvc_legacy_colorY` (0.3 GB, unreferenced).

## 5. Long-term backlog (from the README)

- [x] Add Config environment - Done from [mmcv](https://github.com/open-mmlab/mmcv/tree/v1.7.1)
- [ ] Add [InternImage](https://github.com/OpenGVLab/InternImage/tree/master) backbone
- [ ] Add [FloorPlanCAD](https://floorplancad.github.io/) dataset, [model](https://arxiv.org/pdf/2105.07147v2.pdf)
- [x] Add [MLSTRUCT-FP](https://github.com/MLSTRUCT/MLSTRUCT-FP)
- [x] Add [CVC-FP](http://dag.cvc.uab.es/resources/floorplans/)
