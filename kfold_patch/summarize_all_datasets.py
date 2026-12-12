"""
One comparable view of CAB1/CAB2 (B4, V2M) and the VGG16 baselines over all four datasets.

Every number uses the same 3-class scheme and the same metric code:
    bg (incl. railings, stairs, WAFFLE interior) / walls / openings (doors + windows)
    Rec / F1 / IoU per class, "mean" = average over walls and openings, pixels pooled.

Sources (latest file wins):
    CubiCasa5k test (in-domain, 400 plans, 10 fold models pooled):
        results/official/test/<result>_fold_cms.npy  (6-class, from export_cubicasa_cms.py)
    Zero-shot (10 fold models pooled):
        results/cross_dataset/{r3d_test,cvc_all,waffle_all}_kfold_<model>_<backbone>_<ts>_fold_cms.npy
    Fine-tuned (one CubiCasa fold model per combination, test CMs pooled over splits):
        results/finetune/{r3d,cvc,waffle}_<model>_<backbone>_split<k>_<ts>.json            (decoder only, backbone frozen)
        results/finetune_unfrozen/{r3d,cvc,waffle}_<model>_<backbone>_split<k>_<ts>.json   (backbone unfrozen)
        results/{lossscale/r3d,cvc_lr_es,lossscale/waffle}/lr1e-4/*.json                     (backbone unfrozen, fp16
            loss-scaling fix, selection on val mIoU, LR 1e-4 chosen on validation; the reported "fixed" results)

    MLSTRUCT-FP (bg / wall only, so a separate table, not in the 3-class tables):
        results/mlstruct/zeroshot/s40_<model>_<backbone>_allfolds_<ts>.npz, results/mlstruct/finetune/*.json (pre-fix),
        results/lossscale/mlstruct/lr1e-4/*.json (fixed)

Usage:
    python kfold_patch/summarize_all_datasets.py > results/ALL_DATASETS_tables.md
"""
import glob
import json
import re
from collections import defaultdict

import numpy as np

MODELS = [('cab1', 'EfficientNetB4'), ('cab1', 'EfficientNetV2M'), ('cab2', 'EfficientNetB4'),
          ('cab2', 'EfficientNetV2M'), ('cubicasa5k', 'VGG16'), ('zeng', 'VGG16')]
NAMES = {'cab1': 'CAB1', 'cab2': 'CAB2', 'cubicasa5k': 'CubiCasa5k', 'zeng': 'Zeng (DeepFloorplan)'}
BB = {'EfficientNetB4': 'B4', 'EfficientNetV2M': 'V2M', 'VGG16': 'VGG16'}
CUBI_SOURCES = {
    ('cab1', 'EfficientNetB4'): 'test_kfold_cab1_EfficientNetB4_20261014-140050',
    ('cab1', 'EfficientNetV2M'): 'test_kfold_cab1_EfficientNetV2M_20261014-122132',
    ('cab2', 'EfficientNetB4'): 'test_kfold_cab2_EfficientNetB4_20260908-075647',
    ('cab2', 'EfficientNetV2M'): 'test_kfold_cab2_EfficientNetV2M_20261014-120852',
    ('cubicasa5k', 'VGG16'): 'test_kfold_cubicasa5k_VGG16_20260908-072527',
    ('zeng', 'VGG16'): 'test_kfold_zeng_VGG16_20260908-071630',
}
TO3 = np.array([0, 1, 0, 2, 2, 0])  # CubiCasa 6 classes -> bg / walls / openings
# (key, dataset, setting); key suffix: _zs zero-shot, _ft fine-tuned frozen backbone, _ftu fine-tuned unfrozen backbone
# (pre-fix), _fx fine-tuned unfrozen with the fp16 loss-scaling fix (current reported results)
COLS = [('cubi', 'CubiCasa5k test', 'in-domain'), ('r3d_zs', 'R3D test', 'zero-shot'), ('cvc_zs', 'CVC-FP', 'zero-shot'),
        ('waffle_zs', 'WAFFLE', 'zero-shot'), ('r3d_ft', 'R3D', 'fine-tuned frozen'),
        ('cvc_ft', 'CVC-FP', 'fine-tuned frozen'), ('waffle_ft', 'WAFFLE', 'fine-tuned frozen'),
        ('r3d_ftu', 'R3D', 'fine-tuned unfrozen'), ('cvc_ftu', 'CVC-FP', 'fine-tuned unfrozen'),
        ('waffle_ftu', 'WAFFLE', 'fine-tuned unfrozen'), ('r3d_fx', 'R3D', 'fine-tuned unfrozen, fixed'),
        ('cvc_fx', 'CVC-FP', 'fine-tuned unfrozen, fixed'), ('waffle_fx', 'WAFFLE', 'fine-tuned unfrozen, fixed')]
FT_DIRS = ((('results/finetune',), '_ft'), (('results/finetune_unfrozen',), '_ftu'),
           (('results/lossscale/r3d/lr1e-4', 'results/cvc_lr_es/lr1e-4', 'results/lossscale/waffle/lr1e-4'), '_fx'))
MEANS = (('_zs', 'Mean of 3 zero-shot'), ('_ft', 'Mean of 3 fine-tuned frozen'),
         ('_ftu', 'Mean of 3 fine-tuned unfrozen'), ('_fx', 'Mean of 3 fine-tuned unfrozen, fixed'))


def merge6(cm):
    out = np.zeros((3, 3), np.int64)
    for i in range(6):
        for j in range(6):
            out[TO3[i], TO3[j]] += cm[i, j]
    return out


def metrics(cm):
    tp = np.diag(cm).astype(float)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    rec, f1, iou = tp / np.maximum(tp + fn, 1), 2 * tp / np.maximum(2 * tp + fp + fn, 1), tp / np.maximum(tp + fp + fn, 1)
    r = {}
    for k, v in (('rec', rec), ('f1', f1), ('iou', iou)):
        r[f'walls_{k}'], r[f'open_{k}'], r[f'mean_{k}'] = v[1] * 100, v[2] * 100, v[1:].mean() * 100
    return r


def latest(pattern):
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


def collect():
    """{(model, backbone): {col: (pooled_cm, [per-fold/split cms])}}"""
    data = defaultdict(dict)
    for key, src in CUBI_SOURCES.items():
        f = f'results/official/test/{src}_fold_cms.npy'
        if glob.glob(f):
            cms = [merge6(c) for c in np.load(f)]
            data[key]['cubi'] = (sum(cms), cms)
    for m, b in MODELS:
        for ds, col in (('r3d_test', 'r3d_zs'), ('cvc_all', 'cvc_zs'), ('waffle_all', 'waffle_zs')):
            f = latest(f'results/cross_dataset/{ds}_kfold_{m}_{b}_*_fold_cms.npy')
            if f:
                cms = list(np.load(f))
                data[(m, b)][col] = (sum(cms), cms)
    for dirs, suffix in FT_DIRS:
        ft = defaultdict(dict)
        for p in sorted(sum((glob.glob(f'{d}/*.json') for d in dirs), [])):  # sorted by timestamp: latest run wins
            r = json.load(open(p))
            ft[(r['model'], r['backbone'], r['dataset'])][r['split']] = np.array(r['cm_finetuned'])
        for (m, b, ds), splits in ft.items():
            cms = [splits[k] for k in sorted(splits)]
            data[(m, b)][f'{ds}{suffix}'] = (sum(cms), cms)
    return data


def compact(data, key, title, with_std=False):
    hdr = ('| Model | ' + ' | '.join(f'{ds} {st}' for _, ds, st in COLS) + ' | '
           + ' | '.join(t for _, t in MEANS) + ' |')
    print(f'\n### {title}\n\n{hdr}\n|' + '---|' * (len(COLS) + len(MEANS) + 1))
    for mb in MODELS:
        cells, vals = [], defaultdict(list)
        for col, _, _ in COLS:
            if col not in data[mb]:
                cells.append('–')
                continue
            cm, parts = data[mb][col]
            v = metrics(cm)[key]
            s = f'{v:.1f}'
            if with_std and len(parts) > 1:
                s += f' ± {np.std([metrics(p)[key] for p in parts]):.1f}'
            cells.append(s)
            if col != 'cubi':
                vals['_' + col.rsplit('_', 1)[1]].append(v)
        means = [f'{np.mean(vals[sfx]):.1f}' if len(vals[sfx]) == 3 else '–' for sfx, _ in MEANS]
        print(f'| {NAMES[mb[0]]} {BB[mb[1]]} | ' + ' | '.join(cells + means) + ' |')


def full(data):
    print('\n### All results, Rec / F1 / IoU (%)\n')
    print('| Dataset | Setting | Model | Walls Rec / F1 / IoU | Openings Rec / F1 / IoU | Mean Rec / F1 / IoU | mIoU std |')
    print('|---|---|---|---|---|---|---|')
    for col, ds, setting in COLS:
        for mb in MODELS:
            if col not in data[mb]:
                continue
            cm, parts = data[mb][col]
            r = metrics(cm)
            std = np.std([metrics(p)['mean_iou'] for p in parts]) if len(parts) > 1 else float('nan')
            cell = lambda c: f"{r[c + '_rec']:.1f} / {r[c + '_f1']:.1f} / {r[c + '_iou']:.1f}"  # noqa: E731
            print(f'| {ds} | {setting} | {NAMES[mb[0]]} {BB[mb[1]]} | {cell("walls")} | {cell("open")} | '
                  f'{cell("mean")} | {"–" if np.isnan(std) else f"{std:.1f}"} |')


def mlstruct():
    """MLSTRUCT-FP, bg / wall: wall Rec / F1 / IoU and bg+wall mIoU, pixels pooled like the tables above."""
    def wall(cm):
        cm = np.asarray(cm, np.float64)
        tp = np.diag(cm)
        fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
        iou = tp / np.maximum(tp + fp + fn, 1)
        return (100 * tp[1] / max(tp[1] + fn[1], 1), 100 * 2 * tp[1] / max(2 * tp[1] + fp[1] + fn[1], 1),
                100 * iou[1], 100 * iou.mean())

    rows = []
    for m, b in MODELS[:4]:
        zs = latest(f'results/mlstruct/zeroshot/s40_{m}_{b}_allfolds_2*.npz')
        if zs:
            rows.append(('zero-shot, s40 (10 fold models)', (m, b), np.load(zs)['cms'].sum((0, 1)), None))
    for label, d, scale in (('fine-tuned unfrozen, fixed', 'results/lossscale/mlstruct/lr1e-4', 's40'),
                            ('fine-tuned unfrozen, pre-fix', 'results/mlstruct/finetune', 's40'),
                            ('fine-tuned unfrozen, pre-fix', 'results/mlstruct/finetune', 'native')):
        for m, b in MODELS[:4]:
            rs = [json.load(open(f)) for f in sorted(glob.glob(f'{d}/mlstruct-{scale}_{m}_{b}_split*.json'))]
            cms = [np.array(r['cm_finetuned']) for r in rs]
            if cms:
                rows.append((f'{label}, {scale} ({len(cms)}-fold CV)', (m, b), np.sum(cms, 0),
                             np.std([wall(c)[2] for c in cms])))
    if not rows:
        return
    print('\n### MLSTRUCT-FP (bg / wall only)\n')
    print('MLSTRUCT-FP annotates structural walls only, so it is not part of the 3-class tables above. 5-fold CV '
          'over 934 plan images, tiled inference, scored at native resolution; `s40` = plans resampled to 40 px/m. '
          'Pixels pooled over folds (fold-mean values and the comparison with published methods: '
          '`results/mlstruct/SUMMARY.md`, `COMPARISON_paper_sota.md` §5b).\n')
    print('| Setting | Model | Wall Rec / F1 / IoU | mIoU (bg + wall) | Wall IoU std |')
    print('|---|---|---|---|---|')
    for setting, (m, b), cm, std in rows:
        r = wall(cm)
        print(f'| {setting} | {NAMES[m]} {BB[b]} | {r[0]:.1f} / {r[1]:.1f} / {r[2]:.1f} | {r[3]:.1f} | '
              f'{"–" if std is None else f"{std:.1f}"} |')


def main():
    data = collect()
    print('Generated by `kfold_patch/summarize_all_datasets.py`. 3 classes everywhere: bg / walls / openings '
          '(doors + windows); railings, stairs and WAFFLE interior count as bg. Pixels pooled over fold models '
          '(CubiCasa, zero-shot: 10 folds) or test splits (fine-tuned: R3D 1 split, CVC-FP and WAFFLE 5-fold CV). '
          '"Fine-tuned frozen" trains only the decoder; "fine-tuned unfrozen" also trains the encoder '
          '(BatchNorm stays frozen). "Fixed" = backbone unfrozen with the fp16 loss-scaling fix, selection on val mIoU, '
          'LR 1e-4 chosen on validation: these are the reported fine-tuned results (`COMPARISON_paper_sota.md`); '
          'the frozen and unfrozen pre-fix columns are kept for reference. "±" = std across folds/splits.')
    compact(data, 'mean_iou', 'Mean IoU (walls + openings)', with_std=True)
    compact(data, 'walls_iou', 'Walls IoU')
    compact(data, 'open_iou', 'Openings IoU')
    full(data)
    mlstruct()


if __name__ == '__main__':
    main()
