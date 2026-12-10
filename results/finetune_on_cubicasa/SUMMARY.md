# CubiCasa5k accuracy after cross-dataset fine-tuning (forgetting)

Official CubiCasa5k test set (400 plans), same data, preprocessing and prediction loop as the k-fold evaluation (`evaluate_kfold.evaluate_fold`); `kfold_patch/eval_finetuned_on_cubicasa.py`. "checkpoint" = the CubiCasa model the fine-tuning started from; the other rows = the same network with the fine-tuned weights (mean ± std over CV splits; R3D: one run on the official split). IoU in %; "mIoU fg (6-cl)" averages the 5 foreground classes. Fine-tuning trains only bg / walls / openings (doors + windows summed, railings + stairs counted as bg), so the 6-class split of openings and the railings / stairs outputs are unconstrained during fine-tuning; the 3-class columns merge the 6-class argmax the same way. Unfrozen rows use the models with the training fix (LR 1e-4, val-mIoU selection; COMPARISON_paper_sota.md §3c).

## Starting checkpoints

| Model | n | Pixel acc | mIoU fg (6-cl) | Walls | Railings | Doors | Windows | Stairs | Openings (3-cl) | mIoU walls+openings (3-cl) |
|---|---|---|---|---|---|---|---|---|---|---|
| CAB1 B4 | 1 | 96.2 | 55.4 | 70.7 | 29.3 | 57.7 | 68.9 | 50.3 | 67.2 | 69.0 |
| CAB1 V2M | 1 | 96.4 | 53.7 | 72.7 | 24.9 | 55.4 | 66.8 | 48.4 | 65.0 | 68.9 |
| CAB2 B4 | 1 | 96.4 | 58.3 | 71.7 | 32.8 | 61.4 | 72.0 | 53.7 | 70.2 | 70.9 |
| CAB2 V2M | 1 | 96.2 | 55.5 | 69.8 | 27.8 | 59.5 | 70.3 | 50.0 | 68.6 | 69.2 |

## R3D, decoder only (frozen backbone)

| Model | n | Pixel acc | mIoU fg (6-cl) | Walls | Railings | Doors | Windows | Stairs | Openings (3-cl) | mIoU walls+openings (3-cl) |
|---|---|---|---|---|---|---|---|---|---|---|
| CAB1 B4 | 1 | 93.3 | 28.1 | 48.8 | 7.6 | 39.3 | 44.9 | 0.0 | 49.9 | 49.4 |
| Δ vs checkpoint | | -3.0 | -27.3 | -21.9 | -21.7 | -18.4 | -24.0 | -50.3 | -17.3 | -19.6 |
| CAB1 V2M | 1 | 93.8 | 30.5 | 52.3 | 7.0 | 43.6 | 49.6 | 0.1 | 51.9 | 52.1 |
| Δ vs checkpoint | | -2.5 | -23.1 | -20.4 | -18.0 | -11.7 | -17.2 | -48.4 | -13.1 | -16.7 |
| CAB2 B4 | 1 | 94.2 | 35.1 | 54.6 | 14.2 | 51.3 | 55.3 | 0.1 | 56.5 | 55.6 |
| Δ vs checkpoint | | -2.2 | -23.3 | -17.1 | -18.7 | -10.2 | -16.7 | -53.6 | -13.6 | -15.4 |
| CAB2 V2M | 1 | 94.7 | 39.4 | 57.8 | 12.7 | 51.7 | 59.0 | 15.9 | 59.9 | 58.8 |
| Δ vs checkpoint | | -1.6 | -16.1 | -12.0 | -15.1 | -7.8 | -11.4 | -34.1 | -8.7 | -10.3 |

## R3D, backbone unfrozen, training fix

| Model | n | Pixel acc | mIoU fg (6-cl) | Walls | Railings | Doors | Windows | Stairs | Openings (3-cl) | mIoU walls+openings (3-cl) |
|---|---|---|---|---|---|---|---|---|---|---|
| CAB1 B4 | 1 | 92.5 | 21.7 | 43.9 | 3.4 | 23.3 | 37.7 | 0.0 | 41.5 | 42.7 |
| Δ vs checkpoint | | -3.7 | -33.7 | -26.9 | -25.9 | -34.4 | -31.2 | -50.3 | -25.6 | -26.3 |
| CAB1 V2M | 1 | 92.5 | 20.6 | 44.8 | 0.0 | 25.8 | 32.4 | 0.0 | 37.9 | 41.4 |
| Δ vs checkpoint | | -3.9 | -33.1 | -27.9 | -24.9 | -29.6 | -34.4 | -48.4 | -27.1 | -27.5 |
| CAB2 B4 | 1 | 92.4 | 19.9 | 43.4 | 7.2 | 24.1 | 24.8 | 0.0 | 45.8 | 44.6 |
| Δ vs checkpoint | | -3.9 | -38.4 | -28.2 | -25.6 | -37.3 | -47.2 | -53.7 | -24.4 | -26.3 |
| CAB2 V2M | 1 | 92.6 | 21.8 | 44.0 | 4.9 | 21.8 | 37.6 | 0.5 | 42.6 | 43.3 |
| Δ vs checkpoint | | -3.6 | -33.7 | -25.7 | -22.9 | -37.7 | -32.7 | -49.5 | -26.0 | -25.9 |

## CVC-FP, decoder only (frozen backbone)

| Model | n | Pixel acc | mIoU fg (6-cl) | Walls | Railings | Doors | Windows | Stairs | Openings (3-cl) | mIoU walls+openings (3-cl) |
|---|---|---|---|---|---|---|---|---|---|---|
| CAB1 B4 | 5 | 92.2 ± 0.2 | 19.5 ± 1.6 | 58.1 ± 0.8 | 2.7 ± 5.0 | 4.7 ± 0.5 | 31.8 ± 3.3 | 0.0 ± 0.0 | 31.1 ± 3.5 | 44.6 ± 2.1 |
| Δ vs checkpoint | | -4.1 | -35.9 | -12.7 | -26.6 | -53.0 | -37.1 | -50.3 | -36.0 | -24.4 |
| CAB1 V2M | 5 | 91.9 ± 0.3 | 17.8 ± 2.1 | 56.9 ± 0.5 | 1.3 ± 1.3 | 11.6 ± 2.5 | 19.4 ± 12.3 | 0.0 ± 0.0 | 32.9 ± 1.1 | 44.9 ± 0.5 |
| Δ vs checkpoint | | -4.4 | -35.8 | -15.8 | -23.7 | -43.8 | -47.4 | -48.4 | -32.1 | -24.0 |
| CAB2 B4 | 5 | 93.6 ± 1.1 | 31.6 ± 9.2 | 64.6 ± 5.4 | 4.2 ± 3.3 | 21.6 ± 4.5 | 51.1 ± 25.6 | 16.4 ± 11.0 | 41.5 ± 4.0 | 53.1 ± 4.5 |
| Δ vs checkpoint | | -2.8 | -26.8 | -7.0 | -28.6 | -39.8 | -20.9 | -37.4 | -28.6 | -17.8 |
| CAB2 V2M | 5 | 92.9 ± 0.3 | 24.1 ± 2.0 | 60.6 ± 1.1 | 6.4 ± 3.9 | 14.4 ± 3.5 | 38.9 ± 4.3 | 0.0 ± 0.0 | 34.5 ± 2.2 | 47.5 ± 1.2 |
| Δ vs checkpoint | | -3.3 | -31.4 | -9.2 | -21.5 | -45.1 | -31.4 | -50.0 | -34.1 | -21.7 |

## CVC-FP, backbone unfrozen, training fix

| Model | n | Pixel acc | mIoU fg (6-cl) | Walls | Railings | Doors | Windows | Stairs | Openings (3-cl) | mIoU walls+openings (3-cl) |
|---|---|---|---|---|---|---|---|---|---|---|
| CAB1 B4 | 5 | 91.6 ± 0.2 | 18.3 ± 1.4 | 56.0 ± 0.4 | 3.1 ± 3.1 | 6.0 ± 1.4 | 26.4 ± 4.2 | 0.0 ± 0.0 | 25.5 ± 1.4 | 40.7 ± 0.8 |
| Δ vs checkpoint | | -4.6 | -37.1 | -14.8 | -26.2 | -51.8 | -42.5 | -50.3 | -41.7 | -28.2 |
| CAB1 V2M | 5 | 91.7 ± 0.2 | 18.8 ± 0.9 | 54.8 ± 0.9 | 3.2 ± 2.3 | 9.0 ± 1.9 | 26.8 ± 4.5 | 0.0 ± 0.0 | 26.2 ± 2.3 | 40.5 ± 1.6 |
| Δ vs checkpoint | | -4.7 | -34.9 | -18.0 | -21.8 | -46.4 | -40.0 | -48.4 | -38.8 | -28.4 |
| CAB2 B4 | 5 | 92.1 ± 0.2 | 22.2 ± 1.0 | 56.9 ± 1.1 | 6.8 ± 3.3 | 11.8 ± 1.1 | 34.6 ± 2.9 | 1.0 ± 1.8 | 28.9 ± 1.3 | 42.9 ± 1.1 |
| Δ vs checkpoint | | -4.3 | -36.1 | -14.7 | -26.0 | -49.6 | -37.4 | -52.7 | -41.3 | -28.0 |
| CAB2 V2M | 5 | 92.0 ± 0.2 | 20.4 ± 0.8 | 55.8 ± 1.0 | 8.3 ± 1.6 | 8.4 ± 0.9 | 29.4 ± 3.1 | 0.2 ± 0.2 | 27.4 ± 2.7 | 41.6 ± 1.8 |
| Δ vs checkpoint | | -4.3 | -35.1 | -13.9 | -19.6 | -51.1 | -40.9 | -49.8 | -41.2 | -27.6 |

## WAFFLE, decoder only (frozen backbone)

| Model | n | Pixel acc | mIoU fg (6-cl) | Walls | Railings | Doors | Windows | Stairs | Openings (3-cl) | mIoU walls+openings (3-cl) |
|---|---|---|---|---|---|---|---|---|---|---|
| CAB1 B4 | 5 | 93.8 ± 0.4 | 25.8 ± 5.8 | 57.7 ± 2.1 | 6.7 ± 5.6 | 34.2 ± 8.3 | 27.1 ± 11.8 | 3.4 ± 3.6 | 45.1 ± 5.3 | 51.4 ± 3.6 |
| Δ vs checkpoint | | -2.4 | -29.6 | -13.0 | -22.6 | -23.5 | -41.8 | -46.9 | -22.1 | -17.6 |
| CAB1 V2M | 5 | 93.9 ± 0.4 | 23.1 ± 4.6 | 60.3 ± 1.8 | 4.8 ± 2.7 | 26.5 ± 5.9 | 14.3 ± 13.5 | 9.6 ± 7.1 | 48.6 ± 3.5 | 54.5 ± 2.4 |
| Δ vs checkpoint | | -2.4 | -30.5 | -12.4 | -20.1 | -28.8 | -52.5 | -38.8 | -16.4 | -14.4 |
| CAB2 B4 | 5 | 94.1 ± 0.9 | 28.0 ± 13.0 | 60.4 ± 3.7 | 8.2 ± 10.4 | 35.7 ± 13.4 | 24.6 ± 24.4 | 11.0 ± 17.1 | 48.6 ± 8.2 | 54.5 ± 5.9 |
| Δ vs checkpoint | | -2.2 | -30.3 | -11.3 | -24.6 | -25.7 | -47.4 | -42.7 | -21.5 | -16.4 |
| CAB2 V2M | 5 | 94.6 ± 0.2 | 33.7 ± 4.8 | 62.7 ± 1.0 | 10.9 ± 5.2 | 39.0 ± 3.3 | 39.6 ± 5.6 | 16.5 ± 13.9 | 51.5 ± 5.6 | 57.1 ± 3.1 |
| Δ vs checkpoint | | -1.7 | -21.7 | -7.1 | -16.9 | -20.5 | -30.7 | -33.5 | -17.1 | -12.1 |

## WAFFLE, backbone unfrozen, training fix

| Model | n | Pixel acc | mIoU fg (6-cl) | Walls | Railings | Doors | Windows | Stairs | Openings (3-cl) | mIoU walls+openings (3-cl) |
|---|---|---|---|---|---|---|---|---|---|---|
| CAB1 B4 | 5 | 92.5 ± 0.2 | 13.6 ± 0.3 | 52.1 ± 1.8 | 0.1 ± 0.2 | 15.3 ± 0.8 | 0.7 ± 1.1 | 0.0 ± 0.0 | 29.1 ± 4.9 | 40.6 ± 2.6 |
| Δ vs checkpoint | | -3.7 | -41.7 | -18.7 | -29.2 | -42.4 | -68.2 | -50.3 | -38.1 | -28.4 |
| CAB1 V2M | 5 | 92.9 ± 0.3 | 15.6 ± 2.5 | 53.0 ± 1.5 | 1.4 ± 2.3 | 15.5 ± 2.5 | 8.3 ± 8.4 | 0.0 ± 0.0 | 30.3 ± 3.5 | 41.7 ± 2.3 |
| Δ vs checkpoint | | -3.5 | -38.0 | -19.7 | -23.5 | -39.9 | -58.5 | -48.4 | -34.7 | -27.2 |
| CAB2 B4 | 5 | 93.4 ± 0.4 | 22.1 ± 6.1 | 56.0 ± 1.9 | 5.1 ± 4.3 | 25.7 ± 5.9 | 15.5 ± 13.6 | 8.1 ± 7.2 | 37.4 ± 3.0 | 46.7 ± 2.2 |
| Δ vs checkpoint | | -3.0 | -36.3 | -15.7 | -27.7 | -35.7 | -56.5 | -45.7 | -32.8 | -24.2 |
| CAB2 V2M | 5 | 93.0 ± 0.3 | 22.7 ± 1.3 | 53.1 ± 1.0 | 3.2 ± 2.3 | 21.7 ± 7.1 | 23.7 ± 2.2 | 11.6 ± 7.0 | 32.2 ± 3.6 | 42.6 ± 2.1 |
| Δ vs checkpoint | | -3.2 | -32.8 | -16.7 | -24.6 | -37.8 | -46.6 | -38.4 | -36.4 | -26.5 |

## Overview: mean change vs checkpoint over the 4 models (percentage points)

| Setting | Pixel acc | Walls IoU | Openings IoU (3-cl) | mIoU walls+openings (3-cl) | mIoU fg (6-cl) |
|---|---|---|---|---|---|
| R3D, decoder only (frozen backbone) | -2.3 | -17.8 | -13.2 | -15.5 | -22.4 |
| R3D, backbone unfrozen, training fix | -3.8 | -27.2 | -25.8 | -26.5 | -34.7 |
| CVC-FP, decoder only (frozen backbone) | -3.7 | -11.2 | -32.7 | -22.0 | -32.5 |
| CVC-FP, backbone unfrozen, training fix | -4.5 | -15.4 | -40.7 | -28.0 | -35.8 |
| WAFFLE, decoder only (frozen backbone) | -2.2 | -11.0 | -19.3 | -15.1 | -28.0 |
| WAFFLE, backbone unfrozen, training fix | -3.3 | -17.7 | -35.5 | -26.6 | -37.2 |
