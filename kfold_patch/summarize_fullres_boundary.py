"""
Summary of the official-checkpoint comparison, the resolution diagnostics, the boundary metrics and the
reconstruction evaluation -> results/fullres_boundary/SUMMARY.md.

Inputs: results/official_cubicasa5k/*.json (eval_official_cubicasa5k.py), results/fullres_boundary/** (eval_cubicasa_fullres.py,
eval_boundary_cross.py), results/reconstruction/*.json (eval_reconstruction.py), results/cross_dataset/*_fold_cms.npy.
Pixel metrics: pooled over folds / splits (sum of confusion matrices); "± x" = std of the per-fold value.
"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_ROOT)
import sys  # noqa: E402
sys.path.insert(0, 'kfold_patch')
from boundary_metrics import metrics_from_sums  # noqa: E402

FB = 'results/fullres_boundary'
RUNS = [('CAB1 V2M', 'test_kfold_cab1_EfficientNetV2M_20261014-122132'),
        ('CAB2 V2M', 'test_kfold_cab2_EfficientNetV2M_20261014-120852'),
        ('CAB1 B4', 'test_kfold_cab1_EfficientNetB4_20261014-140050'),
        ('CAB2 B4', 'test_kfold_cab2_EfficientNetB4_20260908-075647'),
        ('CubiCasa5k VGG16 (ours, retrained)', 'test_kfold_cubicasa5k_VGG16_20260908-072527'),
        ('Zeng VGG16 (ours, retrained)', 'test_kfold_zeng_VGG16_20260908-071630')]
C6 = ['bg', 'walls', 'railings', 'doors', 'windows', 'stairs_all']
L = []


def iou(cm):
    cm = np.asarray(cm, np.float64)
    tp = np.diag(cm)
    return tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)


def pct(v):
    return f'{100 * v:.1f}'


def ms(vals, pooled=None):
    v = 100 * np.asarray(vals, np.float64)
    head = f'{100 * pooled:.1f}' if pooled is not None else f'{v.mean():.1f}'
    return head + (f' ± {v.std():.1f}' if len(v) > 1 else '')


def table(hdr, rows):
    L.append('| ' + ' | '.join(hdr) + ' |')
    L.append('|' + '---|' * len(hdr))
    for r in rows:
        L.append('| ' + ' | '.join(map(str, r)) + ' |')
    L.append('')


def load(pattern):
    return [json.load(open(f)) for f in sorted(glob.glob(pattern))]


def cubi_runs():
    out = {}
    for name, run in RUNS:
        rs = load(f'{FB}/cubicasa/{run}_fold*.json')
        if rs:
            out[name] = rs
    return out


def official_section(cr):
    off = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob('results/official_cubicasa5k/*.json')}
    if not off:
        return
    L.append('## 1. Official CubiCasa5K checkpoint vs our models (CubiCasa5k test, 400 plans)\n')
    L.append('Official checkpoint: `data/cubicasa5k/model_best_val_loss_var.pkl` (hg_furukawa_original, epoch 430), run in '
             'PyTorch with the official network definition. Mapping: room Wall → walls, Railing → railings, icon Window → '
             'windows, Door → doors (icons over rooms); it has no stairs class. *std* = our protocol (the exact ≤ 812 px '
             'inputs and labels our models are scored on), *orig* = original-size image vs full-resolution mask (the '
             'official setting), *TTA* = the official 4-rotation averaging. Our models: 10 fold models, pooled, std '
             'protocol, no TTA. IoU in %; "Mean 4" = walls, railings, doors, windows (stairs excluded, since the official '
             'model cannot predict it).\n')
    rows = []
    for key, lab in (('cubicasa_test_std', 'std'), ('cubicasa_test_std_tta', 'std + TTA'),
                     ('cubicasa_test_orig', 'orig'), ('cubicasa_test_orig_tta', 'orig + TTA')):
        if key in off:
            v = iou(off[key]['cm'])
            rows.append([f'**CubiCasa5K official**, {lab}'] + [pct(x) for x in v[1:5]] + ['–', pct(v[1:5].mean())])
    for name, rs in cr.items():
        cm = sum(np.array(r['cm_std_own']) for r in rs)
        v = iou(cm)
        rows.append([f'{name}, std'] + [pct(x) for x in v[1:]] + [pct(v[1:5].mean())])
    table(['Model', 'Walls', 'Railings', 'Doors', 'Windows', 'Stairs', 'Mean 4'], rows)

    L.append('Scored on the **full-resolution mask** (same ground truth for every row; class totals verified identical). '
             '*std → full* = the ≤ 812 px std input, softmax upsampled bilinearly to the original size (the matched '
             'comparison); *anti-aliased → full* = same with an INTER_AREA downscale; *orig* = original-size input.\n')
    rows = []
    for key, lab in (('cubicasa_test_stdfull', 'std → full'), ('cubicasa_test_stdfull_tta', 'std → full + TTA'),
                     ('cubicasa_test_orig', 'orig'), ('cubicasa_test_orig_tta', 'orig + TTA')):
        if key in off:
            v = iou(off[key]['cm'])
            rows.append([f'**CubiCasa5K official**, {lab}'] + [pct(x) for x in v[1:5]] + ['–', pct(v[1:5].mean())])
    for name, rs in cr.items():
        for k, lab in (('cm_std_full', 'std → full'), ('cm_area_full', 'anti-aliased → full')):
            v = iou(sum(np.array(r[k]) for r in rs))
            rows.append([f'{name}, {lab}'] + [pct(x) for x in v[1:]] + [pct(v[1:5].mean())])
    table(['Model', 'Walls', 'Railings', 'Doors', 'Windows', 'Stairs', 'Mean 4'], rows)

    L.append('Zero-shot transfer, 3 classes (walls / openings IoU, %; our models pooled over the 10 fold models):\n')
    rows = []
    for ds, title in (('r3d_test', 'R3D test'), ('cvc_all', 'CVC-FP'), ('waffle_all', 'WAFFLE')):
        cells = [title]
        for t in ('std', 'std_tta'):
            k = f'{ds}_{t}'
            cells.append(' / '.join(pct(x) for x in iou(off[k]['cm'])[1:]) if k in off else '–')
        for name, run in RUNS[:2]:
            m, b = run.split('_')[2:4]
            f = sorted(glob.glob(f'results/cross_dataset/{ds}_kfold_{m}_{b}_*_fold_cms.npy'))
            cells.append(' / '.join(pct(x) for x in iou(np.load(f[-1]).sum(0))[1:]) if f else '–')
        rows.append(cells)
    table(['Dataset', 'Official', 'Official + TTA', 'CAB1 V2M', 'CAB2 V2M'], rows)


def resolution_section(cr):
    if not cr:
        return
    L.append('## 2. Resolution diagnostics (CubiCasa5k test, inference only)\n')
    L.append('The CubiCasa TFRecords all reported models were trained and tested on were written before the D-2 fix: '
             'each side clamped to 812 px independently (aspect ratio not kept; 342 / 400 test plans become 812 × 812), '
             'nearest-neighbour downscale. Input variants (same trained models): *std* = that reported protocol '
             '(reproduces the stored matrices, max deviation in the last column); *anti-aliased* = same geometry, '
             'INTER_AREA downscale; *aspect kept* = the D-2 fix (uniform scale to ≤ 812 px); *tiled* = original-size '
             'input, 768 px tiles (≈ 2× the training scale). Every variant is scored on the **full-resolution mask** '
             '(softmax upsampled bilinearly), so all columns share one ground truth; the first column is the reported '
             'number (scored on the downscaled mask). Walls IoU / mean foreground IoU (5 classes) in %, pooled ± fold std.\n')
    rows = []
    for name, rs in cr.items():
        cells = [name, len(rs)]
        for s in ('std_own', 'std_full', 'area_full', 'aspect_full', 'tiled_full'):
            if all(f'cm_{s}' in r and np.sum(r[f'cm_{s}']) > 0 for r in rs):
                pooled = iou(sum(np.array(r[f'cm_{s}']) for r in rs))
                per = [iou(r[f'cm_{s}']) for r in rs]
                cells.append(ms([p[1] for p in per], pooled[1]) + ' / ' + pct(pooled[1:].mean()))
            else:
                cells.append('–')
        dev = max(r.get('std_vs_stored_diff_frac', np.nan) for r in rs)
        cells.append(f'{100 * dev:.4f}%')
        rows.append(cells)
    table(['Model', 'folds', 'reported (std, downscaled mask)', 'std', 'anti-aliased', 'aspect kept', 'tiled original',
           'std vs stored'], rows)


def bmet(sums_list, cls):
    tot = defaultdict(int)
    for s in sums_list:
        for k, v in s.get(cls, {}).items():
            tot[k] += v
    return metrics_from_sums({cls: dict(tot)}).get(cls, {})


BCOLS = [('biou3', 'BIoU d=3'), ('bioudiag2', 'BIoU 2% diag'), ('bf2', 'BF t=2'), ('bf5', 'BF t=5'), ('cldice', 'clDice')]


def boundary_section(cr):
    L.append('## 3. Boundary metrics\n')
    L.append('Definitions in `kfold_patch/boundary_metrics.py`: Boundary IoU (Cheng et al. 2021) with a 3 px band and with '
             "Cheng's default band (2% of the image diagonal), boundary F1 at 2 and 5 px tolerance, clDice (Shit et al. "
             '2021, skeleton-based connectivity). Pooled over images and folds, in %. Distances are in pixels of the '
             'scoring resolution: CubiCasa / R3D / CVC-FP / WAFFLE ≤ 812 px as in the reported results, MLSTRUCT-FP '
             '40 px/m (1 px = 2.5 cm).\n')
    off = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob('results/official_cubicasa5k/*.json')}
    for cls in ('walls', 'doors', 'windows'):
        rows = []
        if 'cubicasa_test_std' in off:
            m = bmet([off['cubicasa_test_std']['boundary']], cls)
            rows.append(['CubiCasa5K official (std)', pct(iou(off['cubicasa_test_std']['cm'])[C6.index(cls)])]
                        + [pct(m.get(k, 0)) for k, _ in BCOLS])
        for name, rs in cr.items():
            m = bmet([r['boundary_std'] for r in rs], cls)
            rows.append([name, pct(iou(sum(np.array(r['cm_std_own']) for r in rs))[C6.index(cls)])]
                        + [pct(m.get(k, 0)) for k, _ in BCOLS])
        if rows:
            L.append(f'**CubiCasa5k test, {cls}** (std protocol)\n')
            table(['Model', 'IoU'] + [t for _, t in BCOLS], rows)
    rows = []
    for name, rs in cr.items():
        m = bmet([r['boundary_full_up'] for r in rs], 'walls')
        rows.append([name, pct(iou(sum(np.array(r['cm_std_full']) for r in rs))[1])] + [pct(m.get(k, 0)) for k, _ in BCOLS])
    if rows:
        L.append('**CubiCasa5k test, walls, scored at full resolution** (prediction upsampled; pixel distances at the '
                 'original plan size, ≈ 2× those above)\n')
        table(['Model', 'IoU'] + [t for _, t in BCOLS], rows)

    zs = defaultdict(list)
    for r in load(f'{FB}/zeroshot/*.json'):
        zs[(r['model'], r['backbone'])].append(r)
    if zs:
        L.append('**Zero-shot transfer** (10 fold models pooled; walls, then openings)\n')
        rows = []
        for ds, title in (('r3d_test', 'R3D test'), ('cvc_all', 'CVC-FP'), ('waffle_all', 'WAFFLE')):
            for (m, b), rs in sorted(zs.items()):
                cells = [title, f'{m} {b}']
                for cls in ('walls', 'openings'):
                    mm = bmet([r[f'boundary_{ds}'] for r in rs], cls)
                    cells += [pct(iou(sum(np.array(r[f'cm_{ds}']) for r in rs))[1 if cls == 'walls' else 2]),
                              pct(mm.get('biou3', 0)), pct(mm.get('bf2', 0)), pct(mm.get('cldice', 0))]
                if f'{ds}_std' in off and m == 'cab1' and b == 'EfficientNetV2M':
                    pass
                rows.append(cells)
            if f'{ds}_std' in off:
                cells = [title, 'CubiCasa5K official']
                for ci, cls in ((1, 'walls'), (2, 'openings')):
                    mm = bmet([off[f'{ds}_std']['boundary']], cls)
                    cells += [pct(iou(off[f'{ds}_std']['cm'])[ci]), pct(mm.get('biou3', 0)), pct(mm.get('bf2', 0)),
                              pct(mm.get('cldice', 0))]
                rows.append(cells)
        table(['Dataset', 'Model', 'Walls IoU', 'Walls BIoU3', 'Walls BF2', 'Walls clDice', 'Open. IoU', 'Open. BIoU3',
               'Open. BF2', 'Open. clDice'], rows)

    for g, title in (('finetune', 'fine-tuned, frozen backbone'), ('finetune_unfrozen', 'fine-tuned, unfrozen backbone')):
        grp = defaultdict(list)
        for r in load(f'{FB}/{g}/*.json'):
            grp[(r['dataset'], r['model'], r['backbone'])].append(r)
        if not grp:
            continue
        L.append(f'**R3D / CVC-FP / WAFFLE, {title}** (test splits pooled)\n')
        rows = []
        for (ds, m, b), rs in sorted(grp.items()):
            cells = [ds, f'{m} {b}', len(rs)]
            for ci, cls in ((1, 'walls'), (2, 'openings')):
                mm = bmet([r['boundary'] for r in rs], cls)
                cells += [pct(iou(sum(np.array(r['cm']) for r in rs))[ci]), pct(mm.get('biou3', 0)),
                          pct(mm.get('bf2', 0)), pct(mm.get('cldice', 0))]
            cells.append(f'{100 * max(r.get("vs_stored_diff_frac", 0) for r in rs):.4f}%')
            rows.append(cells)
        table(['Dataset', 'Model', 'splits', 'Walls IoU', 'Walls BIoU3', 'Walls BF2', 'Walls clDice', 'Open. IoU',
               'Open. BIoU3', 'Open. BF2', 'Open. clDice', 'cm vs stored'], rows)

    grp = defaultdict(list)
    for r in load(f'{FB}/mlstruct_s40/*.json'):
        grp[(r['model'], r['backbone'])].append(r)
    if grp:
        L.append('**MLSTRUCT-FP, fine-tuned (unfrozen), s40 input, scored at 40 px/m** (test splits pooled; wall IoU '
                 'here is at 40 px/m, not at native resolution as in the MLSTRUCT tables)\n')
        rows = []
        for (m, b), rs in sorted(grp.items()):
            mm = bmet([r['boundary'] for r in rs], 'wall')
            rows.append([f'{m} {b}', len(rs), pct(iou(sum(np.array(r['cm']) for r in rs))[1])]
                        + [pct(mm.get(k, 0)) for k, _ in BCOLS])
        table(['Model', 'splits', 'Wall IoU'] + [t for _, t in BCOLS], rows)


def reconstruction_section():
    rs = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob('results/reconstruction/*.json')}
    if not rs:
        return
    L.append('## 4. Reconstruction-level evaluation (CubiCasa5k test)\n')
    L.append('`kfold_patch/eval_reconstruction.py`. **Rooms**: enclosed free-space regions between predicted walls / '
             'railings / doors / windows vs the room polygons of `model.svg` (Outdoor excluded), matched at IoU ≥ 0.5. '
             '**Wall-graph nodes**: junctions and end points of the wall skeleton, matched within 5 / 10 px to the '
             'nodes of the ground-truth wall mask. ≤ 812 px scoring resolution. Mean ± std over fold models, in %. '
             'The *oracle* row runs the room extraction on the ground-truth labels: the ceiling of this procedure.\n')
    rows = []
    names = [('oracle_gt', 'Oracle (ground-truth labels)'), ('official_cubicasa5k', 'CubiCasa5K official')] + \
            [(run, name) for name, run in RUNS]
    for key, name in names:
        if key not in rs:
            continue
        ms_ = [f['metrics'] for f in rs[key]['folds'].values()]
        cells = [name, len(ms_)]
        for k in ('room_prec', 'room_rec', 'room_f1', 'room_miou_matched', 'node5_f1', 'node10_f1'):
            cells.append(ms([m[k] for m in ms_]))
        rows.append(cells)
    table(['Model', 'folds', 'Room prec', 'Room rec', 'Room F1', 'Matched room IoU', 'Node F1 @5', 'Node F1 @10'], rows)

    # post-processing sensitivity: results/reconstruction/close<K>_min<N>/ (eval_reconstruction.py --close --min-room)
    alt = {}
    for d in sorted(glob.glob('results/reconstruction/close*_min*/')):
        for f in glob.glob(f'{d}*.json'):
            r = json.load(open(f))
            alt.setdefault((r['close'], r['min_room']), {})[os.path.basename(f)[:-5]] = r
    if not alt:
        return
    L.append('**Post-processing sensitivity.** Room F1 (precision / recall) with a larger separator-closing kernel '
             'and minimum room area; the default (3 × 3, 50 px) is the table above. Mean over fold models, in %. '
             'Small enclosed regions in the predictions are mostly hollow wall outlines (two thin parallel wall '
             'lines with background between them; ~70 % of their pixels are ground-truth walls), not real rooms '
             'broken into pieces.\n')
    sets = [((3, 50), {k: rs[k] for k, _ in names if k in rs})] + sorted(alt.items())
    hdr = ['Model'] + [f'close {c}, min {m} px' for (c, m), _ in sets]
    rows = []
    for key, name in names:
        cells = [name]
        for _, d in sets:
            if key not in d:
                cells.append('–')
                continue
            m_ = [f['metrics'] for f in d[key]['folds'].values()]
            cells.append(f"{ms([m['room_f1'] for m in m_])} ({pct(np.mean([m['room_prec'] for m in m_]))} / "
                         f"{pct(np.mean([m['room_rec'] for m in m_]))})")
        rows.append(cells)
    table(hdr, rows)
    L.extend(['', '**Validation-tuned post-processing (2026-12-02).** The close 7 / min 500 setting above was picked on test. `kfold_patch/room_postproc.py` instead picks closing size and minimum room area per model on validation predictions only, then applies them once to test: official 72.5, CAB2 V2M 70.0 ± 0.3, CAB1 V2M 68.8 ± 0.4, CAB1 B4 65.4 ± 11.8, CAB2 B4 53.0 ± 6.7 room F1. Details: `results/reconstruction/postproc/SUMMARY.md`.'])


def main():
    cr = cubi_runs()
    L.extend(['# Official CubiCasa5K checkpoint, resolution diagnostics, boundary and reconstruction metrics', '',
              'Generated by `kfold_patch/summarize_fullres_boundary.py` (runs: `scripts/run_fullres_boundary.sh`, '
              '`kfold_patch/eval_official_cubicasa5k.py`, `kfold_patch/eval_reconstruction.py`). Inference only, no '
              'retraining.', ''])
    official_section(cr)
    resolution_section(cr)
    boundary_section(cr)
    reconstruction_section()
    os.makedirs(FB, exist_ok=True)
    open(f'{FB}/SUMMARY.md', 'w').write('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
