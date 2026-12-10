"""
Summarise results/finetune_on_cubicasa/ (eval_finetuned_on_cubicasa.py) into results/finetune_on_cubicasa/SUMMARY.md.

How much CubiCasa5k test accuracy (official 400-plan test set) the cross-dataset fine-tuned models keep.
"before" = the CubiCasa checkpoint the fine-tuning started from; "after" = the same network with the fine-tuned
weights. 3-class view: the 6x6 confusion matrix collapsed with the fine-tuning merge (walls; doors + windows =
openings; railings + stairs -> bg), i.e. argmax over 6 classes, then merged.
"""
import glob
import os

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_ROOT)
OUT = 'results/finetune_on_cubicasa'
AGG = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1], [1, 0, 0]])
C6 = ['walls', 'railings', 'doors', 'windows', 'stairs']
ORDER = [('cab1', 'EfficientNetB4'), ('cab1', 'EfficientNetV2M'), ('cab2', 'EfficientNetB4'), ('cab2', 'EfficientNetV2M')]
SHORT = {'EfficientNetB4': 'B4', 'EfficientNetV2M': 'V2M'}
GROUPS = [  # (title, sub-directory, dataset prefix)
    ('R3D, decoder only (frozen backbone)', 'finetune', 'r3d'),
    ('R3D, backbone unfrozen, training fix', 'lossscale_r3d_lr1e-4', 'r3d'),
    ('CVC-FP, decoder only (frozen backbone)', 'finetune', 'cvc'),
    ('CVC-FP, backbone unfrozen, training fix', 'cvc_lr_es_lr1e-4', 'cvc'),
    ('WAFFLE, decoder only (frozen backbone)', 'finetune', 'waffle'),
    ('WAFFLE, backbone unfrozen, training fix', 'lossscale_waffle_lr1e-4', 'waffle'),
]


def iou(cm):
    cm = np.asarray(cm, np.float64)
    tp = np.diag(cm)
    return tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)


def merge(cm):
    return AGG.T @ cm @ AGG


def stats(cm):
    i6, i3 = iou(cm), iou(merge(cm))
    return {'acc': np.trace(cm) / cm.sum(), 'fg6': i6[1:].mean(), **{c: i6[j + 1] for j, c in enumerate(C6)},
            'walls3': i3[1], 'open3': i3[2], 'fg3': i3[1:].mean()}


COLS = [('acc', 'Pixel acc'), ('fg6', 'mIoU fg (6-cl)')] + [(c, c.capitalize()) for c in C6] + \
       [('open3', 'Openings (3-cl)'), ('fg3', 'mIoU walls+openings (3-cl)')]


def fmt(v):
    v = 100 * np.asarray(v)
    return f'{v.mean():.1f} ± {v.std():.1f}' if len(v) > 1 else f'{v[0]:.1f}'


def main():
    base = {}
    for f in glob.glob(f'{OUT}/checkpoints/*.npz'):
        m, b = os.path.basename(f)[:-4].split('_')
        base[(m, b)] = stats(np.load(f)['cm'])
    hdr = '| Model | n | ' + ' | '.join(c for _, c in COLS) + ' |\n' + '|---' * (len(COLS) + 2) + '|'
    lines = ['# CubiCasa5k accuracy after cross-dataset fine-tuning (forgetting)', '',
             'Official CubiCasa5k test set (400 plans), same data, preprocessing and prediction loop as the k-fold '
             'evaluation (`evaluate_kfold.evaluate_fold`); `kfold_patch/eval_finetuned_on_cubicasa.py`. '
             '"checkpoint" = the CubiCasa model the fine-tuning started from; the other rows = the same network '
             'with the fine-tuned weights (mean ± std over CV splits; R3D: one run on the official split). '
             'IoU in %; "mIoU fg (6-cl)" averages the 5 foreground classes. Fine-tuning trains only bg / walls / '
             'openings (doors + windows summed, railings + stairs counted as bg), so the 6-class split of '
             'openings and the railings / stairs outputs are unconstrained during fine-tuning; the 3-class columns '
             'merge the 6-class argmax the same way. Unfrozen rows use the models with the training fix '
             '(LR 1e-4, val-mIoU selection; COMPARISON_paper_sota.md §3c).', '']
    lines += ['## Starting checkpoints', '', hdr]
    for m, b in ORDER:
        s = base[(m, b)]
        lines.append(f'| {m.upper()} {SHORT[b]} | 1 | ' + ' | '.join(fmt([s[k]]) for k, _ in COLS) + ' |')
    summary = []
    for title, sub, ds in GROUPS:
        files = sorted(glob.glob(f'{OUT}/{sub}/{ds}_*.npz'))
        if not files:
            continue
        lines += ['', f'## {title}', '', hdr]
        allrel = []
        for m, b in ORDER:
            ss = [stats(np.load(f)['cm']) for f in files if os.path.basename(f).startswith(f'{ds}_{m}_{b}_')]
            if not ss:
                continue
            lines.append(f'| {m.upper()} {SHORT[b]} | {len(ss)} | '
                         + ' | '.join(fmt([s[k] for s in ss]) for k, _ in COLS) + ' |')
            d = {k: np.mean([s[k] for s in ss]) - base[(m, b)][k] for k, _ in COLS}
            lines.append(f'| Δ vs checkpoint | | ' + ' | '.join(f'{100 * d[k]:+.1f}' for k, _ in COLS) + ' |')
            allrel.append(d)
        summary.append(f'| {title} | ' + ' | '.join(f'{100 * np.mean([d[k] for d in allrel]):+.1f}'
                                                     for k in ['acc', 'walls', 'open3', 'fg3', 'fg6']) + ' |')
    lines += ['', '## Overview: mean change vs checkpoint over the 4 models (percentage points)', '',
              '| Setting | Pixel acc | Walls IoU | Openings IoU (3-cl) | mIoU walls+openings (3-cl) | mIoU fg (6-cl) |',
              '|---|---|---|---|---|---|'] + summary
    text = '\n'.join(lines) + '\n'
    open(f'{OUT}/SUMMARY.md', 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
