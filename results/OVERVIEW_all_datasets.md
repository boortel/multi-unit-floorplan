# CAB1 / CAB2 across all datasets: overview and SOTA comparison

**Status:** living document, current results · **Last updated:** 2026-12-12 · Change log: [Document history](#document-history) at the end.

One comparable view of everything in `official/`, `cross_dataset/`, `finetune/` (decoder only, backbone frozen), `finetune_unfrozen/` (encoder trained too, pre-fix) and the fixed runs (`lossscale/`, `cvc_lr_es/`; fp16 loss-scaling fix, the reported fine-tuned results). Details and per-dataset discussion are in [`COMPARISON_paper_sota.md`](COMPARISON_paper_sota.md); the full generated tables (all models, Rec / F1 / IoU) are in [`ALL_DATASETS_tables.md`](ALL_DATASETS_tables.md), from `kfold_patch/summarize_all_datasets.py`.

## Summary

- **Best models:** the two **EfficientNetV2M** variants. **CAB2 V2M** is the best zero-shot model: mean IoU 51.6 over R3D, CVC-FP and WAFFLE, with the smallest fold-to-fold spread. **CAB1 V2M** is the best in-domain on CubiCasa5k (mean IoU 69.2). After fine-tuning with the backbone unfrozen, CAB2 V2M (73.0 over the three datasets) and CAB1 V2M (72.6) are the best. CAB2 B4 (68.8) is the weakest, mostly because of CVC-FP. **With the training fix (2026-12-02/03)** all four are within 1.5 points: CAB1 V2M 76.4, CAB2 V2M 75.6, CAB2 B4 75.4, CAB1 B4 74.9 (table "Fine-tuning with the training fix" below).
- **Against our own baselines** (the CubiCasa5k and DeepFloorplan/Zeng architectures, trained on the same folds): on CubiCasa5k the V2M models are +8 to +12 mean IoU ahead. CAB2 B4 (51.9) is below both baselines there. Zero-shot, every CAB model is ahead, by +8 to +20 averaged over the three datasets (V2M: +16 to +20), so the CAB models generalize much better.
- **CubiCasa5k:** against the official CubiCasa5K checkpoint run through the same evaluation (2026-11-27), CAB1 V2M is ahead on walls (IoU 72.8 vs 69.4) and CAB2 V2M on doors and windows (59.2 / 69.9 vs 56.9 / 65.9). The official model is ahead on railings (29.8 vs 28.0), and the 4-class mean is about equal. Zero-shot, the official checkpoint averages 44.8 mean IoU over R3D, CVC-FP and WAFFLE, against 51.6 for CAB2 V2M. Our VGG16 retrain of CubiCasa5K is 6–16 IoU per class below the official checkpoint, so the checkpoint is the baseline to cite. Both are below the numbers of Kratochvila et al., which come from a curated 560-plan subset rather than the full noisy test set. Resolution, boundary and reconstruction results: [`fullres_boundary/SUMMARY.md`](fullres_boundary/SUMMARY.md) and [`COMPARISON_paper_sota.md`](COMPARISON_paper_sota.md) §1c.
- **R3D:** fine-tuning reaches walls IoU 91–94, above Kratochvila et al. (90). With the backbone unfrozen, openings recall is 84–87, above DeepFloorplan's 83 (walls recall 97 vs 98), and CAB2 V2M reaches mean IoU 83.2 (decoder only: 80.1–80.9). Zero-shot, walls IoU is already 82.
  - **Training fix (2026-12-03):** with loss scaling, selection on val mean IoU and LR 1e-4 (chosen on val), mean IoU is 84.3–85.6 for all four models (+1.8 to +3.8), walls IoU 94.0–94.4 and openings recall 87.0–89.0 (best CAB2 V2M: 85.6 mean IoU, openings IoU 76.9).
- **CVC-FP:** CAB2 V2M is the strongest zero-shot result published (walls IoU 66.5 vs 29.6). After fine-tuning with the backbone unfrozen, walls IoU is 82–83 (CAB2 B4: 74), still about 8 below the in-domain 91 of Kratochvila et al.. The best model, CAB1 V2M, reaches mean IoU 79.8 and openings IoU 77.0 (decoder only: 73.8 and 67.4).
  - **Training fix (2026-12-02):** fine-tuning lacked fp16 loss scaling, which stalled CAB2 B4 at epoch 4–6. With loss scaling, checkpoint selection on val mean IoU and LR 1e-4 (chosen on val), all four models reach mean IoU 81.4–82.7 and walls IoU 84.0–84.5 (best CAB2 V2M: 82.7, walls F1 91.6, openings IoU 80.8). The walls gap to Kratochvila et al. is now 6.5 IoU. Details: `cvc_lr_es/SUMMARY.md`, `COMPARISON_paper_sota.md` §3c. The first three tables below show the earlier runs; the fixed runs have their own table.
- **WAFFLE (historic and public buildings):** the hardest dataset. Zero-shot, CAB beats the official CubiCasa5k model on walls (IoU 54.5–58.1 vs 48.8) but not the diffusion wall model (63.2). After fine-tuning, walls IoU is 74–77 and mean IoU 56–59. Unfreezing the backbone changes WAFFLE by only −0.5 to +2.2 mean IoU. With the training fix (2026-12-03), mean IoU is 58.4–61.6: CAB1 gains (+2.8, +5.8; CAB1 V2M openings IoU 45.7), CAB2 is unchanged. Nobody has published a fine-tuned result to compare against.
- **MLSTRUCT-FP (multi-unit, bg / wall only; Nov 24):**
  - Before the training fix: fine-tuned at 40 px/m with the backbone unfrozen, CAB1 V2M reached wall recall 95.8, wall IoU 76.6 and mIoU (bg + wall) 87.9 over 5-fold CV.
  - Recall is above both published references: Paek et al. 85, v1 of our paper 92.
  - IoU and mIoU are 4–6 points below them (v1 wall IoU 81–83, Paek mIoU 92). The gap is precision, 75–79%.
  - Zero-shot wall IoU is only 25–38, because the dataset labels structural walls only.
  - Before the fix CAB1 beat CAB2 on this dataset.
  - **Training fix (final 2026-12-10, 5-fold CV):** the over-segmentation was mostly the fp16 training bug. All four models reach wall IoU 81.9–83.1 (+5.5 to +17.2), precision 83.8–84.9, recall 97.3–97.6 and mIoU 90.7–91.3, i.e. level with v1 (83) and 0.7 below Paek (92). CAB2 (83.1) now edges CAB1 (81.9–82.1).
- **CubiCasa forgetting (2026-12-10, COMPARISON §7c):** fine-tuned models lose much of their CubiCasa5k accuracy: walls IoU −11 to −18 (frozen backbone) and −15 to −27 (unfrozen, fixed) on average, 6-class foreground mIoU −22 to −37; stairs and railings, not supervised in fine-tuning, drop to near 0. Each fine-tuned model is dataset-specific. Details: `finetune_on_cubicasa/SUMMARY.md`.
- **Unfreezing the backbone** (Nov 13) helps every model on R3D and CVC-FP: mean IoU +1.0 to +3.1 on R3D and +1.9 to +6.0 on CVC-FP, mostly through openings IoU (CVC-FP: +3.4 to +9.6). Walls IoU changes less (R3D +0.3 to +1.4, CVC-FP +0.4 to +2.7).
- **Main gap:** openings on WAFFLE. Zero-shot openings IoU drops from 68 on CubiCasa to 24–27 on CVC-FP and WAFFLE. Fine-tuning brings CVC-FP openings to 72–77, but WAFFLE openings stay at 37–42 even with the backbone unfrozen (with the training fix 40–41, CAB1 V2M 45.7), and WAFFLE runs still stop early (best epochs 3–70; with the fix 9–53). So the frozen backbone was not WAFFLE's main limit. *Diagnosed 2026-12-11:* the main limit is inconsistent opening labels in the benchmark (`waffle_openings/FINDINGS.md`); a gap-aware score that forgives an opening's extent gives 53.1–58.0 IoU and opening-site F1 67–70 (`waffle_openings/GAP_AWARE.md`).

## 1. Our models on all datasets (3-class, directly comparable)

All cells use the same classes, the same metric code and the same pooling. Classes are bg / walls / openings (doors + windows); railings, stairs and WAFFLE interior count as bg. The mean is over walls and openings. CubiCasa5k and zero-shot numbers come from 10 fold models; fine-tuned numbers come from one fold model per combination (R3D: official test split; CVC-FP and WAFFLE: 5-fold CV). The "±" is the std across folds or splits. The fine-tuned columns in these first two tables are decoder-only (backbone frozen); the backbone-unfrozen results are in the third table.

**Mean IoU (walls + openings)**

| Model | CubiCasa5k (in-domain) | R3D zero-shot | CVC-FP zero-shot | WAFFLE zero-shot | R3D fine-tuned | CVC-FP fine-tuned | WAFFLE fine-tuned | Avg zero-shot | Avg fine-tuned |
|---|---|---|---|---|---|---|---|---|---|
| CAB1 B4 | 64.7 ± 14.0 | 64.7 ± 10.8 | 44.7 ± 5.4 | 38.3 ± 9.0 | **80.9** | 73.7 ± 2.0 | 54.7 ± 2.4 | 49.2 | 69.8 |
| **CAB1 V2M** | **69.2 ± 0.3** | 65.9 ± 1.1 | 45.7 ± 0.7 | 39.2 ± 0.5 | 80.8 | **73.8 ± 1.7** | 56.3 ± 1.5 | 50.3 | **70.3** |
| CAB2 B4 | 51.9 ± 7.7 | 55.6 ± 5.3 | 33.3 ± 4.1 | 38.3 ± 3.3 | 80.1 | 64.4 ± 4.4 | **57.1 ± 2.7** | 42.4 | 67.2 |
| **CAB2 V2M** | 68.5 ± 0.8 | **68.7 ± 0.4** | **46.9 ± 0.3** | **39.3 ± 0.9** | 80.1 | 72.0 ± 2.9 | 56.5 ± 2.6 | **51.6** | 69.5 |
| CubiCasa5k VGG16 | 60.7 ± 2.7 | 43.5 ± 4.0 | 32.2 ± 2.4 | 27.1 ± 2.6 | – | – | – | 34.3 | – |
| DeepFloorplan (Zeng) VGG16 | 56.7 ± 2.1 | 42.3 ± 3.0 | 28.9 ± 1.7 | 23.7 ± 2.1 | – | – | – | 31.6 | – |
| CubiCasa5K official checkpoint ¹ | 67.4 | 58.8 | 37.7 | 37.8 | – | – | – | 44.8 | – |

**Walls IoU / openings IoU**

| Model | CubiCasa5k | R3D zero-shot | CVC-FP zero-shot | WAFFLE zero-shot | R3D fine-tuned | CVC-FP fine-tuned | WAFFLE fine-tuned |
|---|---|---|---|---|---|---|---|
| CAB1 B4 | 67.8 / 61.6 | 80.7 / 48.7 | 64.6 / 24.7 | 55.8 / 20.8 | **93.4** / 68.5 | **80.9** / 66.5 | 74.0 / 35.3 |
| CAB1 V2M | **72.8** / 65.5 | 81.5 / 50.2 | 64.2 / 27.1 | 57.6 / 20.8 | 92.7 / 68.8 | 80.3 / **67.4** | 74.3 / **38.3** |
| CAB2 B4 | 59.2 / 44.6 | 76.4 / 34.7 | 52.7 / 14.0 | **58.1** / 18.5 | 91.2 / **68.9** | 73.9 / 55.0 | **76.2** / 37.9 |
| CAB2 V2M | 68.7 / **68.3** | **82.1 / 55.4** | **66.5 / 27.3** | 54.5 / **24.0** | 91.9 / 68.4 | 79.1 / 64.9 | 75.7 / 37.2 |
| CubiCasa5k VGG16 | 63.5 / 58.0 | 54.3 / 32.8 | 48.8 / 15.7 | 35.9 / 18.2 | – | – | – |
| DeepFloorplan (Zeng) VGG16 | 59.3 / 54.1 | 50.3 / 34.3 | 45.9 / 11.9 | 28.4 / 19.0 | – | – | – |
| CubiCasa5K official checkpoint ¹ | 69.4 / 65.4 | 69.2 / 48.4 | 57.5 / 17.9 | 50.4 / 25.1 | – | – | – |

¹ The public checkpoint (trained on the official CubiCasa5K train split), one model, no TTA, run through the same inputs, labels and metric code (`kfold_patch/eval_official_cubicasa5k.py`, 2026-11-27). With 4-rotation TTA: CubiCasa5k 68.2 mean IoU.

**Fine-tuning: backbone frozen vs. unfrozen**

Same checkpoints, splits, augmentation and schedule; "unfrozen" also trains all encoder Conv weights (BatchNorm stays frozen). Mean IoU is frozen → unfrozen; walls and openings IoU are for the unfrozen runs.

| Model | R3D mean IoU | CVC-FP mean IoU | WAFFLE mean IoU | Avg of 3 | R3D walls / openings (unfrozen) | CVC-FP walls / openings (unfrozen) | WAFFLE walls / openings (unfrozen) |
|---|---|---|---|---|---|---|---|
| CAB1 B4 | 80.9 → 82.5 | 73.7 → 76.7 ± 1.9 | 54.7 → 56.2 ± 2.1 | 69.8 → 71.8 | **93.7** / 71.2 | 81.9 / 71.6 | 73.6 / 38.8 |
| CAB1 V2M | 80.8 → 82.2 | 73.8 → **79.8 ± 1.7** | 56.3 → 55.8 ± 2.2 | 70.3 → 72.6 | 93.1 / 71.2 | **82.6 / 77.0** | 74.7 / 36.9 |
| CAB2 B4 | 80.1 → 81.1 | 64.4 → 66.3 ± 3.4 | 57.1 → **59.0 ± 3.6** | 67.2 → 68.8 | 91.7 / 70.6 | 74.3 / 58.4 | **77.4** / 40.6 |
| CAB2 V2M | 80.1 → **83.2** | 72.0 → 77.1 ± 1.3 | 56.5 → 58.7 ± 2.6 | 69.5 → **73.0** | 93.3 / **73.1** | 81.8 / 72.4 | 75.6 / **41.7** |

**Fine-tuning with the training fix (backbone unfrozen; 2026-12-02/03)**

Same checkpoints, splits and augmentation as the unfrozen runs, plus Adam in a loss-scale optimizer (the checkpoints compute in fp16; without it small gradients underflowed and training stalled), checkpoint / LR reduction / early stopping on val mean IoU (no stop before epoch 20, max 300 epochs), and the LR chosen on validation only (1e-4 for every model and dataset). Mean IoU is unfrozen before → after the fix. Sources: `lossscale/SUMMARY.md` (R3D, WAFFLE), `cvc_lr_es/SUMMARY.md` (CVC-FP).

| Model | R3D mean IoU | CVC-FP mean IoU | WAFFLE mean IoU | Avg of 3 | R3D walls / openings | CVC-FP walls / openings | WAFFLE walls / openings |
|---|---|---|---|---|---|---|---|
| CAB1 B4 | 82.5 → 84.3 | 76.7 → 81.4 ± 1.4 | 56.2 → 59.0 ± 2.9 | 71.8 → 74.9 | **94.4** / 74.2 | 84.0 / 78.9 | **77.9** / 40.2 |
| CAB1 V2M | 82.2 → 84.9 | 79.8 → 82.6 ± 1.3 | 55.8 → **61.6 ± 2.1** | 72.6 → **76.4** | 94.0 / 75.7 | 84.3 / **80.9** | 77.5 / **45.7** |
| CAB2 B4 | 81.1 → 85.0 | 66.3 → 82.2 ± 1.5 | 59.0 → 59.0 ± 4.1 | 68.8 → 75.4 | 94.2 / 75.8 | 84.2 / 80.2 | 77.3 / 40.6 |
| CAB2 V2M | 83.2 → **85.6** | 77.1 → **82.7 ± 1.2** | 58.7 → 58.4 ± 3.5 | 73.0 → 75.6 | 94.2 / **76.9** | **84.5** / 80.8 | 76.0 / 40.8 |

The fix helps most where training had stalled (CAB2 B4 on CVC-FP, +15.9) and on openings (R3D +3.0 to +5.2 IoU, CVC-FP +3.9 to +21.8). On WAFFLE only CAB1 gains; the fold std there (2.1–4.1) is as large as most differences. The frozen-backbone rows above still predate the fix.

Notes:
- **CubiCasa5k:** these numbers are 3-class, so they differ from the 6-class tables in `COMPARISON_paper_sota.md` §1. Doors and windows are merged, and railings and stairs count as bg. The matrices were re-exported with `kfold_patch/export_cubicasa_cms.py` and reproduce the official 6-class IoUs to within 0.01 points.
- **Fine-tuning:** it starts from one CubiCasa fold model per combination, so its zero-shot baseline differs slightly from the 10-fold pooled column. The single-model zero-shot rows are in `finetune/SUMMARY.md`; the backbone-unfrozen runs are in `finetune_unfrozen/SUMMARY.md`.
- **CAB2 B4 on CVC-FP:** in 4 of 5 folds its best validation score comes at epoch 4–6, with the backbone frozen or not, so early stopping keeps an almost un-adapted model. That is why it trails the other three there by 8–9 mean IoU (frozen) and 10–14 (unfrozen). Cause found 2026-12-02: fp16 gradient underflow (no loss scaling). With the fix it reaches 82.2 mean IoU (`cvc_lr_es/SUMMARY.md`).
- **Baselines:** the VGG16 baselines were not fine-tuned. Their CVC-FP and WAFFLE zero-shot runs were added on 2026-11-11.
- **B4 spread:** the B4 models have a large fold-to-fold spread (CAB1 B4 ± 14 mean IoU on CubiCasa), so a single B4 fold is a gamble. The V2M models are stable (± 0.3–1.1).

## 2. Best models vs. SOTA

Only like-for-like metrics are compared; the setting column says whether a method was trained on the target dataset. All values are %. Rec = per-class recall (DeepFloorplan's "class accuracy"). Bold marks the best value within each setting.

### CubiCasa5k (official test, 400 plans, in-domain)

| Method | Walls IoU | Doors IoU | Windows IoU |
|---|---|---|---|
| CubiCasa5k multi-task (Kalervo et al., SCIA 2019) | **73.0** | 53.6 | 66.8 |
| CubiCasa5K official checkpoint, our evaluation (same inputs and labels as ours) | 69.4 | 56.9 | 65.9 |
| **Ours CAB1 V2M** | 72.8 | 56.2 | 67.3 |
| **Ours CAB2 V2M** | 68.7 | **59.2** | **69.9** |
| *Kratochvila et al. (560-plan curated subset, not the same test set)* | *83* | *70* | *82* |
| *FGSSNet (walls only, 64×64 crops, normalized wall width)* | *78.3* | – | – |

### R3D (official test, 53 plans)

| Method | Setting | Walls Rec | Openings Rec | Walls IoU | Mean IoU |
|---|---|---|---|---|---|
| DeepFloorplan (Zeng et al., ICCV 2019) | trained on R3D | **98** | 83 | – | – ¹ |
| Offset-guided attention (Wang & Sun, 2022) | trained on R3D | 95 | 83 | – | – ¹ |
| Kratochvila et al., CAB1 / CAB2 | trained on R3D | 94 | – | 90 | 82 ² |
| **Ours CAB2 V2M, fine-tuned, unfrozen, fixed** | CubiCasa → R3D | 97.5 | **89.0** | 94.2 | **85.6** |
| **Ours CAB1 B4, fine-tuned, unfrozen, fixed** | CubiCasa → R3D | 97.5 | 87.0 | **94.4** | 84.3 |
| Ours CAB2 V2M, fine-tuned, unfrozen (before the fix) | CubiCasa → R3D | 97.2 | 86.8 | 93.3 | 83.2 |
| Ours CAB1 B4, fine-tuned, frozen | CubiCasa → R3D | 97.4 | 83.4 | 93.4 | 80.9 |
| **Ours CAB2 V2M, zero-shot** | never saw R3D | 85.1 | 68.9 | 82.1 | 68.7 |
| DeepLabV3+ / PSPNet (as reported by Zeng et al.) | trained on R3D | 93 / 91 | 60 / 54 | – | – ¹ |

¹ Their mIoU includes the room classes, so it is not comparable. ² The "Mean" class set of Kratochvila et al. is not defined.

### CVC-FP (122 plans)

| Method | Setting | Walls F1 | Walls IoU | Openings F1 | Mean IoU |
|---|---|---|---|---|---|
| Kratochvila et al., CAB2 | trained on CVC-FP | **95** | **91** | – | 82 ² |
| Kratochvila et al., CAB1 | trained on CVC-FP | 94 | 88 | – | 77 ² |
| Dodge et al. (MVA 2017), U-Net (Versailles-FP paper) | trained on CVC-FP | – | 94.4 / 95.0 ³ | – | – |
| **Ours CAB2 V2M, fine-tuned, unfrozen, fixed (LR 1e-4)** | CubiCasa → CVC-FP | 91.6 | 84.5 | **89.4** | **82.7** |
| Ours CAB1 V2M, fine-tuned, unfrozen (before the fix) | CubiCasa → CVC-FP | 90.5 | 82.6 | 87.0 | 79.8 |
| Ours CAB1 V2M, fine-tuned, frozen | CubiCasa → CVC-FP | 89.1 | 80.3 | 80.5 | 73.8 |
| **Ours CAB2 V2M, zero-shot** | never saw CVC-FP | **79.9** | **66.5** | **42.9** | **46.9** |
| Zernike-moment GNN (Graumann et al., 2025) | zero-shot from CubiCasa | 45.7 | 29.6 | doors 3.0, windows 12.7 | – |

³ From secondary sources, and probably the mean of the wall and background IoU in binary segmentation, so higher than a walls-class IoU.

### WAFFLE benchmark (109–110 plans)

| Method | Setting | Walls Rec / IoU | Doors IoU | Windows IoU |
|---|---|---|---|---|
| ControlNet wall model (WAFFLE paper, Table 7) | zero-shot from CubiCasa | **80.5 / 63.2** | – | – |
| CubiCasa5k official model (WAFFLE paper, Table 4) | zero-shot from CubiCasa | 59.0 / 48.8 | 9.9 | **20.2** |
| **Ours CAB1 V2M** | zero-shot from CubiCasa | 67.1 / 57.6 | 12.4 | 13.8 |
| **Ours CAB2 V2M** | zero-shot from CubiCasa | 60.9 / 54.5 | **14.2** | 16.3 |
| **Ours CAB1 V2M, fine-tuned, unfrozen, fixed** | CubiCasa → WAFFLE (5-fold CV) | 89.3 / 77.5 | openings 45.7 | (merged) |
| **Ours CAB1 B4, fine-tuned, unfrozen, fixed** | CubiCasa → WAFFLE (5-fold CV) | 90.5 / 77.9 | openings 40.2 | (merged) |
| Ours CAB2 V2M, fine-tuned, unfrozen (before the fix) | CubiCasa → WAFFLE (5-fold CV) | 90.2 / 75.6 | openings 41.7 | (merged) |
| Ours CAB2 B4, fine-tuned, unfrozen (before the fix) | CubiCasa → WAFFLE (5-fold CV) | 89.4 / 77.4 | openings 40.6 | (merged) |
| Ours CAB2 V2M, fine-tuned, frozen | CubiCasa → WAFFLE (5-fold CV) | 90.4 / 75.7 | openings 37.2 | (merged) |

**Openings (2026-12-11/12):** the 40–46 openings IoU is limited mainly by inconsistent opening labels in the benchmark ([`waffle_openings/FINDINGS.md`](waffle_openings/FINDINGS.md)). A gap-aware score that forgives an opening's extent within the same wall breach gives 53.1–58.0 IoU (T = 8 px) and opening-site F1 67–70 ([`waffle_openings/GAP_AWARE.md`](waffle_openings/GAP_AWARE.md)); a diagnostic, not used in the table.

The WAFFLE paper does not state its evaluation resolution or pooling. Raster2Seq (arXiv:2602.09016) reports WAFFLE *interior* segmentation (IoU 73.9), which is a different task. There is no published fine-tuned WAFFLE result.

### MLSTRUCT-FP (multi-unit, 934 plan images, bg / wall)

Not in the 3-class tables of §1, because only structural walls are annotated. Ours: 5-fold CV, tiled inference, scored at native resolution, mean ± std over folds (full tables: [`mlstruct/SUMMARY.md`](mlstruct/SUMMARY.md), discussion: [`COMPARISON_paper_sota.md`](COMPARISON_paper_sota.md) §5b).

| Method | Setting | Wall Rec | Wall F1 | Wall IoU | mIoU (bg + wall) |
|---|---|---|---|---|---|
| Paek et al. 2025, patch-wise SegFormer-B5 | in-domain, single run, undefined "original split" | 85 | – | – | **92** |
| R2V / DeepFP, retrained by Paek et al. | in-domain | – | – | – | 84 |
| Pizarro et al. 2023 U-Net (via Paek et al.) | in-domain | – | – | – | 77 |
| Kratochvila et al. v1 CAB1 / CAB2 (EfficientNetB2, Table 9) | in-domain, random 60/20/20 | 92 / 92 | 89 / **90** | 81 / **83** | – |
| **Ours CAB2 V2M, fine-tuned, unfrozen, fixed, s40** | CubiCasa → MLSTRUCT-FP (5-fold CV) | **97.6 ± 0.6** | **90.8 ± 0.6** | **83.1 ± 1.0** | 91.3 ± 0.5 |
| **Ours CAB2 B4, fine-tuned, unfrozen, fixed, s40** | CubiCasa → MLSTRUCT-FP (5-fold CV) | 97.5 ± 0.5 | 90.7 ± 0.6 | **83.1 ± 1.0** | 91.3 ± 0.5 |
| Ours CAB1 V2M, fine-tuned, unfrozen, fixed, s40 | CubiCasa → MLSTRUCT-FP (5-fold CV) | 97.5 ± 0.7 | 90.2 ± 0.5 | 82.1 ± 0.8 | 90.8 ± 0.4 |
| Ours CAB1 B4, fine-tuned, unfrozen, fixed, s40 | CubiCasa → MLSTRUCT-FP (5-fold CV) | 97.3 ± 0.7 | 90.1 ± 0.5 | 81.9 ± 0.8 | 90.7 ± 0.4 |
| Ours CAB1 V2M, fine-tuned, unfrozen, s40 (pre-fix) | CubiCasa → MLSTRUCT-FP (5-fold CV) | 95.8 ± 0.8 | 86.7 ± 1.1 | 76.6 ± 1.7 | 87.9 ± 0.9 |
| Ours CAB1 B4, fine-tuned, unfrozen, s40 (pre-fix) | CubiCasa → MLSTRUCT-FP (5-fold CV) | 95.1 ± 1.3 | 86.3 ± 0.9 | 75.9 ± 1.4 | 87.5 ± 0.7 |
| Ours CAB2 V2M, fine-tuned, unfrozen, s40 (pre-fix) | CubiCasa → MLSTRUCT-FP (5-fold CV) | 94.2 ± 1.5 | 83.7 ± 1.4 | 71.9 ± 2.1 | 85.5 ± 1.1 |
| Ours CAB2 B4, fine-tuned, unfrozen, s40 (pre-fix) | CubiCasa → MLSTRUCT-FP (5-fold CV) | 88.1 ± 2.0 | 79.4 ± 1.7 | 65.9 ± 2.3 | 82.3 ± 1.2 |
| Ours CAB1 V2M | zero-shot from CubiCasa, s40 | 70.1 | 53.0 | 36.0 | 66.3 |

Comments:
- `s40` means plans resampled to 40 px/m. Fine-tuning at native resolution is 3.6–13 IoU worse for every model.
- A validation-tuned wall cutoff (p_wall > 0.72–0.85, all 5 s40 splits) would add +1.8 to +4.0 wall IoU (precision up, recall down). It is not used in this table, and it was tuned on the pre-fix models.
- "fixed" = rerun with the training fix (fp16 loss scaling, val-mIoU selection, LR 1e-4 chosen on split-0 val; final 2026-12-10). It adds +5.5 (CAB1 V2M) to +17.2 (CAB2 B4) wall IoU over the pre-fix rows on the same 5 splits. Native resolution was not rerun.
- Paek's overall accuracy (94) is inconsistent with their bg accuracy (99), and v1's split and tiling are undocumented, so the gaps are indicative only.
- No other published MLSTRUCT-FP segmentation results were found (search 2026-11-26).
- **Decision threshold (2026-12-11):** a cutoff tuned on validation (p_wall > 0.88–0.90) on the fixed models adds +3.1 to +3.5 wall IoU (to 85.0–86.6) and +1.6 to +1.8 mIoU (to 92.3–93.1) in 5/5 splits, trading recall (−3.4) for precision (+6.0 to +6.7) ([`threshold_tuning/SUMMARY.md`](threshold_tuning/SUMMARY.md)). The table keeps argmax.

## 3. Caveats

- **Settings differ:** the published in-domain methods train a separate model per dataset on 60–80% of it. Our fine-tuned rows start from CubiCasa5k and fine-tune either only the decoder ("frozen") or the decoder and the encoder Conv weights ("unfrozen"; BatchNorm stays frozen because the batch size is 1). Our zero-shot rows never see the target dataset.
- **Openings:** the published R3D and CVC-FP tables do not report openings IoU. CVC-FP door labels include the door swing area, which lowers every openings score.
- **MLSTRUCT-FP:** bg / wall only and scored at native plan resolution (6500–9600 px) with tiled inference, so its numbers are not comparable with the 3-class means of the other datasets. There is no official split and no building ID, so floors of one building can fall into different folds, as in both published references.
- **Test sets:** R3D fine-tuned results come from a single test split, so differences under about 1 point are noise. CVC-FP and WAFFLE have no official test split, so their results come from 5-fold cross-validation (60/20/20), pooled so that each plan is tested once. See "Evaluation protocol and data splits" in [`COMPARISON_paper_sota.md`](COMPARISON_paper_sota.md).

## Document history

- Compiled 2026-11-11.
- Fine-tuning with the backbone unfrozen added 2026-11-13.
- MLSTRUCT-FP (bg / wall, separate table in §2) added 2026-11-24.
- The official CubiCasa5K checkpoint added 2026-11-27.
- CVC-FP training fix (loss scaling, LR 1e-4 chosen on val) added 2026-12-02.
- The same fix for R3D and WAFFLE, and interim MLSTRUCT-FP results, added 2026-12-03 (`lossscale/SUMMARY.md`).
- Final MLSTRUCT-FP with the fix and the CubiCasa forgetting check added 2026-12-10.
- 2026-12-12: header and history reorganised; threshold re-tuning on the fixed models and WAFFLE openings diagnosis / gap-aware score added.
