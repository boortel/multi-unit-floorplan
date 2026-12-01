"""
Export every result in results/ to flat CSV files + README.txt, packed as a ZIP.

Raw numbers come from the stored confusion matrices (npy / npz / json), so every metric is recomputed the same
way for all experiments. The markdown summary tables are additionally exported as-is (summary_tables/).
results/archive/ (superseded runs) is not exported.

Usage:
    python kfold_patch/export_results_csv.py            # -> results/csv_export/ + results/results_csv_<date>.zip
"""
import csv
import datetime
import glob
import json
import os
import re
import shutil
import textwrap
import zipfile
from collections import defaultdict

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_ROOT)
R = 'results'
OUT = f'{R}/csv_export'
C6 = ['bg', 'walls', 'railings', 'doors', 'windows', 'stairs_all']
C3 = ['bg', 'walls', 'openings']
C2 = ['bg', 'wall']
TS = re.compile(r'(\d{8}-\d{6})')
CUBI_REPORTED = {  # = kfold_patch/summarize_all_datasets.py CUBI_SOURCES
    'test_kfold_cab1_EfficientNetB4_20261014-140050', 'test_kfold_cab1_EfficientNetV2M_20261014-122132',
    'test_kfold_cab2_EfficientNetB4_20260908-075647', 'test_kfold_cab2_EfficientNetV2M_20261014-120852',
    'test_kfold_cubicasa5k_VGG16_20260908-072527', 'test_kfold_zeng_VGG16_20260908-071630'}
FILES = {}  # csv name -> (description, columns, n rows) for the README


def ts(path):
    m = TS.search(os.path.basename(path))
    return m.group(1) if m else ''


def rnd(v, n=6):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), n)


def class_rows(cm, classes):
    """Per-class pixel counts and metrics of a confusion matrix (rows = GT, cols = prediction)."""
    cm = np.asarray(cm, np.float64)
    tp = np.diag(cm)
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    tn = cm.sum() - tp - fp - fn
    out = []
    for i, c in enumerate(classes):
        out.append({'class': c, 'tp': int(tp[i]), 'fp': int(fp[i]), 'fn': int(fn[i]), 'tn': int(tn[i]),
                    'iou': rnd(tp[i] / max(tp[i] + fp[i] + fn[i], 1)), 'precision': rnd(tp[i] / max(tp[i] + fp[i], 1)),
                    'recall': rnd(tp[i] / max(tp[i] + fn[i], 1)), 'f1': rnd(2 * tp[i] / max(2 * tp[i] + fp[i] + fn[i], 1)),
                    'class_acc': rnd((tp[i] + tn[i]) / max(cm.sum(), 1))})
    return out


CM_COLS = ['class', 'tp', 'fp', 'fn', 'tn', 'iou', 'precision', 'recall', 'f1', 'class_acc']


def write(name, desc, rows, cols=None):
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    with open(f'{OUT}/{name}', 'w', newline='') as fh:
        w = csv.DictWriter(fh, cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: ('' if r.get(k) is None else r.get(k)) for k in cols})
    FILES[name] = (desc, cols, len(rows))


CMS = []  # long-format confusion matrices of every run (confusion_matrices.csv)


def add_cm(experiment, run_id, fold, stage, cm, classes):
    cm = np.asarray(cm)
    for i, g in enumerate(classes):
        for j, p in enumerate(classes):
            CMS.append({'experiment': experiment, 'run_id': run_id, 'fold': fold, 'stage': stage,
                        'gt_class': g, 'pred_class': p, 'pixels': int(cm[i, j])})


# ---------------------------------------------------------------- CubiCasa5k in-domain (10-fold)
def cubicasa():
    rows = []
    for f in sorted(glob.glob(f'{R}/official/test/*_fold_cms.npy')):
        rid = os.path.basename(f)[:-len('_fold_cms.npy')]
        _, _, model, bb, _ = rid.split('_', 4) if rid.count('_') >= 4 else (None,) * 5
        for k, cm in enumerate(np.load(f)):
            add_cm('cubicasa_test', rid, k, 'eval', cm, C6)
            for r in class_rows(cm, C6):
                rows.append({'run_id': rid, 'model': model, 'backbone': bb, 'eval_split': 'test', 'fold': k,
                             'reported': rid in CUBI_REPORTED, **r})
    write('cubicasa_test_kfold_per_fold.csv',
          'CubiCasa5k in-domain test, 10-fold CV, per fold and class (6 classes), from results/official/test/*_fold_cms.npy.',
          rows, ['run_id', 'model', 'backbone', 'eval_split', 'fold', 'reported'] + CM_COLS)

    # pooled metrics of every txt report (test + val, incl. runs without stored per-fold matrices)
    rows = []
    for f in sorted(glob.glob(f'{R}/official/*/*.txt')):
        txt = open(f).read()
        rid = os.path.basename(f)[:-4]
        meta = {k: (re.search(rf'^{k}: (.*)$', txt, re.M) or [None, None])[1] for k in ('Model', 'Backbone', 'Split')}
        accs = re.search(r"Per-fold accuracy: \[(.*?)\]", txt)
        base = {'run_id': rid, 'model': meta['Model'], 'backbone': meta['Backbone'], 'eval_split': meta['Split'],
                'timestamp': ts(f), 'reported': rid in CUBI_REPORTED,
                'per_fold_pixel_acc': ';'.join(a.strip(" '") for a in accs.group(1).split(',')) if accs else None}
        for line in txt.splitlines():
            m = re.match(r'^(Accuracy no bg|Accuracy|Mean no bg|Mean|[a-z_]+)\s{2,}([\d.]+)(.*)$', line)
            if not m:
                continue
            nums = re.findall(r'[\d.]+(?:e-?\d+)?', m.group(3))
            r = dict(base, row=m.group(1), class_acc=float(m.group(2)))
            for k, v in zip(['recall', 'precision', 'f1', 'iou', 'fw_recall', 'fw_iou'], nums):
                r[k] = float(v)
            rows.append(r)
    write('cubicasa_kfold_pooled_reports.csv',
          'CubiCasa5k in-domain test and val, metrics pooled over the 10 folds, parsed from every results/official/*/*.txt '
          'report (also older runs without per-fold matrices). `row` = class or summary row (Accuracy, Mean, Mean no bg).',
          rows, ['run_id', 'model', 'backbone', 'eval_split', 'timestamp', 'reported', 'row', 'class_acc', 'recall',
                 'precision', 'f1', 'iou', 'fw_recall', 'fw_iou', 'per_fold_pixel_acc'])


# ---------------------------------------------------------------- zero-shot cross-dataset (R3D / CVC-FP / WAFFLE)
def cross_dataset():
    rows, latest = [], {}
    files = sorted(glob.glob(f'{R}/cross_dataset/*_fold_cms.npy'))
    for f in files:
        rid = os.path.basename(f)[:-len('_fold_cms.npy')]
        ds, rest = rid.split('_kfold_')
        model, bb, _ = rest.rsplit('_', 2)
        latest[(ds, model, bb)] = rid  # sorted -> latest wins (= summarize_all_datasets.latest)
    for f in files:
        rid = os.path.basename(f)[:-len('_fold_cms.npy')]
        ds, rest = rid.split('_kfold_')
        model, bb, _ = rest.rsplit('_', 2)
        for k, cm in enumerate(np.load(f)):
            add_cm('zeroshot_cross_dataset', rid, k, 'eval', cm, C3)
            for r in class_rows(cm, C3):
                rows.append({'run_id': rid, 'dataset': ds, 'model': model, 'backbone': bb, 'cubicasa_fold_model': k,
                             'timestamp': ts(f), 'latest': latest[(ds, model, bb)] == rid, **r})
    write('zeroshot_cross_dataset_per_fold.csv',
          'Zero-shot transfer of the CubiCasa5k models to R3D / CVC-FP / WAFFLE, per CubiCasa fold model and class '
          '(bg / walls / openings), from results/cross_dataset/*_fold_cms.npy. dataset: r3d_test (official R3D test split, '
          'reported), r3d_all / r3d_train, cvc_all, waffle_all (reported), waffle5. latest = the run used in the tables.',
          rows, ['run_id', 'dataset', 'model', 'backbone', 'cubicasa_fold_model', 'timestamp', 'latest'] + CM_COLS)


# ---------------------------------------------------------------- fine-tuning on R3D / CVC-FP / WAFFLE
FT_DIRS = [('finetune', 'frozen_backbone', True), ('finetune_unfrozen', 'unfrozen_backbone', True),
           ('finetune/cvc_lr1e-5', 'frozen_backbone_lr1e-5_pilot', False),
           ('finetune/lr1e-4_geomaug', 'frozen_backbone_lr1e-4_geomaug_pilot', False)]
META = ['n_train', 'n_val', 'n_test', 'epochs_run', 'best_epoch', 'minutes', 'lr', 'aug', 'n_bn_adabn',
        'n_unfrozen_layers', 'n_trainable_params', 'steps_per_epoch']


def finetune():
    runs, rows = [], []
    for d, setting, main in FT_DIRS:
        latest = {}
        fs = sorted(glob.glob(f'{R}/{d}/*.json'))
        for f in fs:
            r = json.load(open(f))
            latest[(r['model'], r['backbone'], r['dataset'], r['split'])] = f
        for f in fs:
            r = json.load(open(f))
            rid = os.path.basename(f)[:-5]
            base = {'run_id': rid, 'setting': setting, 'dataset': r['dataset'], 'model': r['model'],
                    'backbone': r['backbone'], 'split': r['split'], 'timestamp': ts(f),
                    'reported': main and latest[(r['model'], r['backbone'], r['dataset'], r['split'])] == f}
            runs.append({**base, **{k: r.get(k) for k in META}, 'checkpoint': r['checkpoint'], 'weights': r.get('weights')})
            for stage in ('zeroshot', 'adabn', 'finetuned'):
                if f'cm_{stage}' not in r:  # pilots: no AdaBN stage
                    continue
                add_cm(f'finetune_{setting}', rid, r['split'], stage, r[f'cm_{stage}'], C3)
                for c in class_rows(r[f'cm_{stage}'], C3):
                    rows.append({**base, 'stage': stage, **c})
    write('finetune_runs.csv',
          'One row per fine-tuning run on R3D / CVC-FP / WAFFLE (training metadata). setting: frozen_backbone = decoder-only '
          '(results/finetune), unfrozen_backbone (results/finetune_unfrozen), *_pilot = early LR pilots, not reported.',
          runs)
    write('finetune_per_split.csv',
          'Fine-tuning on R3D / CVC-FP / WAFFLE, per test split, stage and class (bg / walls / openings). stage: zeroshot = '
          'CubiCasa checkpoint as-is on the same test split, adabn = after BatchNorm-statistics adaptation, finetuned = '
          'after fine-tuning (the reported number). R3D: single run on the official test split (split 0).',
          rows, ['run_id', 'setting', 'dataset', 'model', 'backbone', 'split', 'timestamp', 'reported', 'stage'] + CM_COLS)


# ---------------------------------------------------------------- MLSTRUCT-FP
def mlstruct():
    folds = json.load(open('data/mlstruct_proc/folds.json'))['folds'] if os.path.exists('data/mlstruct_proc/folds.json') else []
    fold_of = {i: k for k, ids in enumerate(folds) for i in ids}
    runs, rows, paek = [], [], []
    fs = sorted(glob.glob(f'{R}/mlstruct/finetune/*.json'))
    for f in fs:
        r = json.load(open(f))
        rid = os.path.basename(f)[:-5]
        base = {'run_id': rid, 'scale': r['scale'], 'model': r['model'], 'backbone': r['backbone'], 'split': r['split'],
                'timestamp': ts(f)}
        runs.append({**base, **{k: r.get(k) for k in META}, 'checkpoint': r['checkpoint'], 'weights': r.get('weights')})
        for stage in ('zeroshot', 'finetuned'):  # adabn not used for MLSTRUCT (all zeros)
            add_cm('mlstruct_finetune', rid, r['split'], stage, r[f'cm_{stage}'], C2)
            for c in class_rows(r[f'cm_{stage}'], C2):
                rows.append({**base, 'stage': stage, **c})
            paek.append({**base, 'stage': stage, **{k: rnd(v) for k, v in r[stage]['paek'].items()}})
    write('mlstruct_finetune_runs.csv', 'One row per MLSTRUCT-FP fine-tuning run (unfrozen backbone; training metadata).', runs)
    write('mlstruct_finetune_per_split.csv',
          'MLSTRUCT-FP fine-tuning, 5-fold CV, per test split, stage and class (bg / wall), scored at native GT resolution. '
          'scale: s40 = input resampled to 40 px/m, native = original pixels. stage: zeroshot = same checkpoint before '
          'fine-tuning, finetuned = reported. Default argmax decision (see threshold_tuning_* for the tuned threshold).',
          rows, ['run_id', 'scale', 'model', 'backbone', 'split', 'timestamp', 'stage'] + CM_COLS)
    write('mlstruct_finetune_paek_metrics.csv',
          'MLSTRUCT-FP fine-tuning, per split: metrics in the form of Paek et al. 2025 Table 3 (miou = mean of bg and wall IoU, '
          'wall acc = wall_rec, overall_acc = pixel accuracy).', paek)

    pooled, per_img = [], []
    for f in sorted(glob.glob(f'{R}/mlstruct/zeroshot/*.json')):
        r = json.load(open(f))
        rid = os.path.basename(f)[:-5]
        z = np.load(f[:-5] + '.npz')
        pooled.append({'run_id': rid, 'scale': r['scale'], 'model': r['model'], 'backbone': r['backbone'],
                       'checkpoints': 'all 10 CubiCasa fold models' if r['tag'] == 'allfolds' else 'single (fold 9) model',
                       'n_images': len(z['ids']), 'timestamp': ts(f), **{k: rnd(v) for k, v in r['pooled'].items()}})
        for ci, ck in enumerate(z['checkpoints']):
            fold_m = re.search(r'/(\d+)$', str(ck))
            for ii, iid in enumerate(z['ids']):
                cm = z['cms'][ci, ii]
                per_img.append({'run_id': rid, 'scale': r['scale'], 'model': r['model'], 'backbone': r['backbone'],
                                'cubicasa_fold_model': fold_m.group(1) if fold_m else '', 'image_id': str(iid),
                                'mlstruct_cv_fold': fold_of.get(str(iid), ''), 'bg_bg': int(cm[0, 0]),
                                'bg_wall': int(cm[0, 1]), 'wall_bg': int(cm[1, 0]), 'wall_wall': int(cm[1, 1])})
    write('mlstruct_zeroshot_pooled.csv',
          'MLSTRUCT-FP zero-shot (CubiCasa models, no training on MLSTRUCT), pooled over all 934 plans. scale: s30-s60 = '
          'px/m sweep (single checkpoint), s40 also with all 10 fold models, native = original pixels. Metrics as in Paek '
          'et al. 2025 (miou = mean of bg and wall IoU).', pooled)
    write('mlstruct_zeroshot_per_image.csv',
          'MLSTRUCT-FP zero-shot, raw 2x2 confusion matrix per plan and checkpoint (pixels at native GT resolution; '
          'bg_wall = GT bg predicted wall, etc.). mlstruct_cv_fold = the fold the plan belongs to in the 5-fold CV '
          '(test fold of split k = fold k).', per_img)


# ---------------------------------------------------------------- ablations
def ablations():
    rows, timing = [], []
    for f in sorted(glob.glob(f'{R}/loss_ablation/*.json')):
        r = json.load(open(f))
        rid = os.path.basename(f)[:-5]
        add_cm('loss_ablation', rid, r['fold'], 'eval', r['cm'], C6)
        for c in class_rows(r['cm'], C6):
            rows.append({'run_id': rid, 'model': r['model'], 'loss_variant': r['variant'], 'fold': r['fold'],
                         'epochs_trained': r.get('epochs_trained'), **c})
        timing.append({'run_id': rid, 'model': r['model'], 'loss_variant': r['variant'], 'fold': r['fold'],
                       'pixel_acc': rnd(r['pixel_acc']), 'mean_fg_iou': rnd(r['mean_fg_iou']),
                       'mean_fg_recall': rnd(r['mean_fg_recall']), **{k: rnd(v, 3) for k, v in r['timing'].items()},
                       'device': r.get('device'), 'checkpoint': r['checkpoint']})
    write('loss_ablation_per_fold.csv',
          'Loss ablation (retrained on CubiCasa5k folds 0-4, EfficientNetV2M), per fold and class (6 classes), CubiCasa '
          'test set (400 images). loss_variant: full = L3, focal + affinity field (AAF) + heatmap loss (the champion '
          'objective); auf = L1, focal (aUF) + automatic loss weighting (AWL); auf_aaf = L2, focal + AAF + AWL.', rows,
          ['run_id', 'model', 'loss_variant', 'fold', 'epochs_trained'] + CM_COLS)
    write('loss_ablation_summary.csv',
          'Loss ablation, per run: pixel accuracy, mean foreground IoU / recall (mean over the 5 non-bg classes) and '
          'inference timing (ms per 768x768 image).', timing)

    rows, summ = [], []
    for phase in ('main', 'screen', 'screen_nanstats', 'check', 'check_cpu', 'timing_idle/main', 'timing_idle/check'):
        for f in sorted(glob.glob(f'{R}/ablation_inference/{phase}/*.json')):
            r = json.load(open(f))
            rid = f'{phase}/{os.path.basename(f)[:-5]}'
            add_cm('ablation_inference', rid, r['fold'], 'eval', r['cm'], C6)
            base = {'phase': phase, 'model': r['model'], 'fold': r['fold'], 'variant': r['variant']}
            for c in class_rows(r['cm'], C6):
                rows.append({**base, **c})
            summ.append({**base, 'n_test_images': r.get('n_test_images'), 'pixel_acc': rnd(r.get('pixel_acc')),
                         'mean_fg_iou': rnd(r.get('mean_fg_iou')), 'mean_fg_recall': rnd(r.get('mean_fg_recall')),
                         **{k: rnd(v, 3) for k, v in (r.get('timing') or {}).items()},
                         'spec': json.dumps(r.get('spec')), 'device': r.get('device'), 'note': r.get('note'),
                         'checkpoint': r.get('checkpoint')})
    desc = ('Inference-time (mean-)ablation of the trained CubiCasa5k models (EfficientNetV2M, no retraining), CubiCasa '
            'test set. phase: main = reported (10 folds), screen / screen_nanstats = fold-0 screening, check / check_cpu = '
            'sanity checks, timing_idle/* = timing on an idle GPU. variant: S0_full = unmodified model, A* = attention, '
            'S* = skip wiring (see results/ABLATION_inference.md).')
    write('ablation_inference_per_fold.csv', desc + ' Per class (6 classes).', rows,
          ['phase', 'model', 'fold', 'variant'] + CM_COLS)
    write('ablation_inference_summary.csv', desc + ' Per run: summary metrics and timing (ms per image).', summ)

    ac = json.load(open(f'{R}/ablation_inference/ac_kernels.json'))
    rows = []
    for model, fs in ac.items():
        for fold, blocks in fs.items():
            for b in blocks:
                rows.append({'model': model, 'fold': fold, 'block': b['block'], 'fused_rel_err': b['fused_rel_err'],
                             **{f'energy_{k}': rnd(v) for k, v in b['branch_energy'].items()},
                             'cross_energy': rnd(b['cross_energy']), 'diag_offdiag_max': b['diag_offdiag_max']})
    write('ablation_ac_kernels.csv',
          'Asymmetric-convolution (AC) blocks: error of fusing the branches into one 3x3 kernel (fused_rel_err) and share of '
          'kernel energy per branch, per model / fold / block (results/ablation_inference/ac_kernels.json).', rows)

    rows = []
    for f in sorted(glob.glob(f'{R}/ablation/*.txt')):
        model, fold = re.search(r'ablation_(cab\d)_fold(\d)', f).groups()
        for line in open(f).read().splitlines()[2:]:
            p = line.split(None, 5)
            if len(p) >= 5:
                rows.append({'source': os.path.basename(f), 'model': model, 'fold': fold, 'variant': p[0],
                             'val_loss': p[1], 'val_acc': p[2], 'epochs': p[3], 'minutes': p[4],
                             'description': p[5] if len(p) > 5 else ''})
    write('ablation_legacy_2026-08.csv',
          'Early module ablation (Aug 2026, old EfficientNetB2 config, fold 0, 40 epochs, validation loss / accuracy only). '
          'Superseded by the inference and loss ablations; kept for completeness.', rows)


# ---------------------------------------------------------------- threshold tuning / HPO
def threshold():
    rows, cls = [], []
    for f in sorted(glob.glob(f'{R}/threshold_tuning/*/*.json')):
        r = json.load(open(f))
        sub = os.path.basename(os.path.dirname(f))
        rid = f'{sub}/{os.path.basename(f)[:-5]}'
        base = {'run_id': rid, 'group': sub, 'dataset': r['dataset'], 'scale': r.get('scale'), 'model': r['model'],
                'backbone': r['backbone'], 'split': r['split'], 'backbone_frozen': r['backbone_frozen']}
        rows.append({**base, 'offsets': ';'.join(f'{o:+.1f}' for o in r['offsets']),
                     'p_wall_threshold': rnd(r['p_wall_threshold']), 'val_miou_argmax': rnd(r['val_miou_argmax']),
                     'val_miou_tuned': rnd(r['val_miou_tuned']), 'test_miou_argmax': rnd(r['test_miou_argmax']),
                     'test_miou_tuned': rnd(r['test_miou_tuned']), 'repro_diff_frac': r['repro_diff_frac']})
        for stage in ('argmax', 'tuned'):
            add_cm('threshold_tuning', rid, r['split'], stage, r[f'cm_{stage}'], r['classes'])
            for c in class_rows(r[f'cm_{stage}'], r['classes']):
                cls.append({**base, 'decision': stage, **c})
    note = (' Stopped 2026-11-25 after 72/128 runs; only MLSTRUCT-FP gained, so tuned numbers are not used in the '
            'result tables. mIoU here = mean over all classes incl. bg.')
    write('threshold_tuning_runs.csv', 'Validation-tuned decision thresholds (log-odds offsets per foreground class, '
          'chosen on the val split), per fine-tuned run.' + note, rows)
    write('threshold_tuning_per_class.csv', 'Threshold tuning, test split per class: argmax vs tuned decision.' + note,
          cls, ['run_id', 'group', 'dataset', 'scale', 'model', 'backbone', 'split', 'backbone_frozen', 'decision'] + CM_COLS)


def hpo():
    rows = []
    for f in sorted(glob.glob(f'{R}/hpo/*.txt')):
        model = re.search(r'hpo_(cab\d)', f).group(1)
        for m in re.finditer(r'trial=(\d+)\s+val_loss=(\S+)\s+(\{.*\})', open(f).read()):
            params = eval(m.group(3), {'__builtins__': {}})  # python dict literal written by the HPO script
            rows.append({'source': os.path.basename(f), 'model': model, 'trial': int(m.group(1)),
                         'val_loss': float(m.group(2)), **{f'param_{k}': v for k, v in params.items()}})
    write('hpo_trials.csv', 'Optuna hyper-parameter search, every completed trial (validation loss, lower = better; '
          'param_backbone empty = backbone not searched in that trial).', rows)


# ---------------------------------------------------------------- official checkpoint, resolution, boundary, reconstruction
FULLRES_VARIANTS = {  # eval_cubicasa_fullres.py cm keys -> (input, scored on)
    'std_own': ('squash_nearest', 'input_resolution'), 'std_full': ('squash_nearest', 'full_resolution'),
    'area_own': ('squash_area', 'input_resolution'), 'area_full': ('squash_area', 'full_resolution'),
    'aspect_own': ('aspect_kept_nearest', 'input_resolution'), 'aspect_full': ('aspect_kept_nearest', 'full_resolution'),
    'tiled_full': ('tiled_original_size', 'full_resolution')}
OFFICIAL_PROTOCOLS = {'std': ('squash_nearest', 'input_resolution'), 'stdfull': ('squash_nearest', 'full_resolution'),
                      'orig': ('original_size', 'full_resolution')}


def _run_meta(rid):
    m = re.match(r'test_kfold_([a-z0-9]+)_([A-Za-z0-9]+)_', rid)
    return (m.group(1), m.group(2)) if m else (None, None)


def fullres_boundary():
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from boundary_metrics import metrics_from_sums
    brows = []  # boundary_metrics.csv

    def add_boundary(base, sums):
        mets = metrics_from_sums(sums)
        for c, d in sums.items():
            if not d:
                continue
            brows.append({**base, 'class': c, **{k: rnd(v) for k, v in mets[c].items()}, **{f'sum_{k}': v for k, v in d.items()}})

    # official CubiCasa5K checkpoint
    rows = []
    for f in sorted(glob.glob(f'{R}/official_cubicasa5k/*.json')):
        r = json.load(open(f))
        rid = os.path.basename(f)[:-5]
        inp, scored = OFFICIAL_PROTOCOLS.get(r['protocol'], (r['protocol'], ''))
        base = {'run_id': rid, 'dataset': r['dataset'], 'protocol': r['protocol'], 'input': inp, 'scored_on': scored,
                'tta_rotations': r['tta_rotations'], 'n_images': r['n_images'], 'checkpoint_epoch': r['checkpoint_epoch']}
        add_cm('official_cubicasa5k', rid, '', 'eval', r['cm'], r['classes'])
        for c in class_rows(r['cm'], r['classes']):
            rows.append({**base, **c})
        add_boundary({'source': 'official_cubicasa5k', 'run_id': rid, 'model': 'cubicasa5k_official',
                      'backbone': 'hg_furukawa_original', 'dataset': r['dataset'], 'fold_or_split': '',
                      'input': inp, 'scored_on': scored, 'tta_rotations': r['tta_rotations']}, r['boundary'])
    write('official_cubicasa5k_per_class.csv',
          'The public CubiCasa5K checkpoint (model_best_val_loss_var.pkl, official PyTorch network, trained on the official '
          'train split) run through our evaluation, per dataset / protocol / class. Mapping: Wall -> walls, Railing -> '
          'railings, Door / Window icons -> doors / windows (icons over rooms); no stairs class (stairs_all is never '
          'predicted). protocol: std = the <= 812 px inputs and labels of all our reported CubiCasa numbers (input = '
          'squash_nearest, scored at input resolution), stdfull = same input, softmax upsampled to the full-resolution '
          'mask, orig = original-size input (the official setting). tta_rotations 4 = official 4-rotation averaging. '
          'R3D / CVC-FP / WAFFLE: zero-shot, 3 classes.', rows,
          ['run_id', 'dataset', 'protocol', 'input', 'scored_on', 'tta_rotations', 'n_images', 'checkpoint_epoch'] + CM_COLS)

    # resolution variants, CubiCasa test, our fold models
    rows = []
    for f in sorted(glob.glob(f'{R}/fullres_boundary/cubicasa/*.json')):
        r = json.load(open(f))
        base = {'run_id': r['run'], 'model': r['model'], 'backbone': r['backbone'], 'fold': r['fold'],
                'reported': r['run'] in CUBI_REPORTED, 'std_vs_stored_diff_frac': r.get('std_vs_stored_diff_frac')}
        for key, (inp, scored) in FULLRES_VARIANTS.items():
            if f'cm_{key}' not in r:
                continue
            add_cm('fullres_cubicasa', r['run'], r['fold'], key, r[f'cm_{key}'], r['classes'])
            for c in class_rows(r[f'cm_{key}'], r['classes']):
                rows.append({**base, 'variant': key, 'input': inp, 'scored_on': scored, **c})
        for s, scored in (('std', 'input_resolution'), ('full_up', 'full_resolution')):
            add_boundary({'source': 'fullres_cubicasa', 'run_id': r['run'], 'model': r['model'], 'backbone': r['backbone'],
                          'dataset': 'cubicasa_test', 'fold_or_split': r['fold'], 'input': 'squash_nearest',
                          'scored_on': scored, 'tta_rotations': 1}, r[f'boundary_{s}'])
    write('fullres_cubicasa_per_fold.csv',
          'Resolution diagnostics, CubiCasa5k test (400 plans), every fold model of the 6 reported k-fold runs, per input '
          'variant and class (6 classes). Same trained models, inference only. input: squash_nearest = the reported '
          'protocol (each side clamped to 812 px independently, nearest-neighbour; the pre-D-2-fix TFRecords), '
          'squash_area = same geometry, anti-aliased (INTER_AREA) downscale, aspect_kept_nearest = uniform scale to '
          '<= 812 px (the D-2 fix), tiled_original_size = original-size input, 768 px tiles. scored_on: input_resolution '
          '= the downscaled mask (variant std_own = the reported numbers), full_resolution = softmax upsampled to the '
          'original mask (identical ground truth for every full_resolution row). std_vs_stored_diff_frac = share of '
          'pixels where std_own differs from the stored reported matrix.', rows,
          ['run_id', 'model', 'backbone', 'fold', 'reported', 'variant', 'input', 'scored_on', 'std_vs_stored_diff_frac']
          + CM_COLS)

    # boundary metrics of the zero-shot, fine-tuned and MLSTRUCT runs
    for f in sorted(glob.glob(f'{R}/fullres_boundary/zeroshot/*.json')):
        r = json.load(open(f))
        for ds in ('r3d_test', 'cvc_all', 'waffle_all'):
            if f'boundary_{ds}' in r:
                add_boundary({'source': 'zeroshot', 'run_id': r['run'], 'model': r['model'], 'backbone': r['backbone'],
                              'dataset': ds, 'fold_or_split': r['fold'], 'input': 'reported_protocol',
                              'scored_on': 'input_resolution', 'tta_rotations': 1,
                              'cm_vs_stored_diff_frac': r.get(f'{ds}_vs_stored_diff_frac')}, r[f'boundary_{ds}'])
    for sub, src in (('finetune', 'finetune_frozen'), ('finetune_unfrozen', 'finetune_unfrozen'),
                     ('mlstruct_s40', 'mlstruct_s40_finetune_unfrozen')):
        for f in sorted(glob.glob(f'{R}/fullres_boundary/{sub}/*.json')):
            r = json.load(open(f))
            add_boundary({'source': src, 'run_id': os.path.basename(f)[:-5], 'model': r['model'], 'backbone': r['backbone'],
                          'dataset': r['dataset'], 'fold_or_split': r['split'],
                          'input': 's40' if r.get('scale') == 's40' else 'reported_protocol',
                          'scored_on': '40_px_per_m' if r.get('scale') == 's40' else 'input_resolution', 'tta_rotations': 1,
                          'cm_vs_stored_diff_frac': r.get('vs_stored_diff_frac')}, r['boundary'])
    mcols = ['biou1', 'biou3', 'bioudiag2', 'bf2_prec', 'bf2_rec', 'bf2', 'bf5_prec', 'bf5_rec', 'bf5', 'cldice']
    scols = list(dict.fromkeys(k for r in brows for k in r if k.startswith('sum_')))
    write('boundary_metrics.csv',
          'Boundary-aware metrics (kfold_patch/boundary_metrics.py), one row per run / fold or split / class, pooled over '
          'the images of that test set. biou1 / biou3 / bioudiag2 = Boundary IoU (Cheng et al. 2021) with a 1 px, 3 px and '
          '2 %-of-diagonal band (the 2 % band equals plain IoU at these resolutions; report biou3); bf2 / bf5 = boundary F1 '
          'at 2 / 5 px tolerance (+ precision, recall); cldice = skeleton connectivity (Shit et al. 2021). Distances in '
          'pixels of the scoring resolution. sum_* = the raw pooled counts: to pool over folds, sum them and recompute '
          '(biouX = sum_biouX_i / sum_biouX_u; bfT_prec = sum_bfT_hitP / sum_bf_nP, bfT_rec = sum_bfT_hitG / sum_bf_nG; '
          'cldice from sum_cl_sP_in_G / sum_cl_sP and sum_cl_sG_in_P / sum_cl_sG). source: official_cubicasa5k, '
          'fullres_cubicasa (our CubiCasa fold models), zeroshot (R3D / CVC-FP / WAFFLE, per CubiCasa fold model), '
          'finetune_frozen / finetune_unfrozen (per test split), mlstruct_s40_finetune_unfrozen (scored at 40 px/m). '
          'cm_vs_stored_diff_frac = share of pixels where the recomputed confusion matrix differs from the stored one.',
          brows, ['source', 'run_id', 'model', 'backbone', 'dataset', 'fold_or_split', 'input', 'scored_on',
                  'tta_rotations', 'cm_vs_stored_diff_frac', 'class'] + mcols + scols)

    # reconstruction
    rows = []
    for f in sorted(glob.glob(f'{R}/reconstruction/*.json') + glob.glob(f'{R}/reconstruction/*/*.json')):
        r = json.load(open(f))
        rid = os.path.basename(f)[:-5]
        model, bb = ('oracle_gt_labels', '') if rid == 'oracle_gt' else \
            ('cubicasa5k_official', 'hg_furukawa_original') if rid == 'official_cubicasa5k' else _run_meta(rid)
        for fold, d in r['folds'].items():
            rows.append({'run_id': rid, 'model': model, 'backbone': bb, 'close_kernel': r.get('close', 3),
                         'min_room_px': r.get('min_room', 50), 'fold': fold.replace('fold', ''),
                         **{k: rnd(v) for k, v in d['metrics'].items()}, **{f'sum_{k}': rnd(v) for k, v in d['sums'].items()}})
    write('reconstruction_per_fold.csv',
          'Reconstruction-level evaluation, CubiCasa5k test (400 plans, <= 812 px scoring resolution), per run and fold '
          'model (kfold_patch/eval_reconstruction.py). Rooms = 4-connected free-space regions enclosed by the predicted '
          'walls / railings / doors / windows (separators closed with a close_kernel x close_kernel kernel; regions '
          'touching the border or < min_room_px dropped), matched one-to-one to the model.svg room polygons (Outdoor '
          'excluded) at IoU >= 0.5: room_prec / room_rec / room_f1, room_miou_matched = mean IoU of matched rooms. '
          'Wall-graph nodes = junctions and end points of the wall skeleton, matched within 5 / 10 px to those of the '
          'ground-truth wall mask (node5_*, node10_*). oracle_gt_labels = the same extraction on the ground-truth labels '
          '(the ceiling of the procedure). Default setting: close 3, min 50; close 7 / min 500 = sensitivity check. '
          'sum_* = raw counts for pooling.', rows)


# ---------------------------------------------------------------- markdown tables as reported
def md_tables():
    os.makedirs(f'{OUT}/summary_tables', exist_ok=True)
    mds = sorted(glob.glob(f'{R}/*.md') + glob.glob(f'{R}/*/SUMMARY*.md') + glob.glob(f'{R}/*/*/SUMMARY*.md'))
    index = []
    for md in mds:
        lines, heading, n = open(md).read().splitlines(), '', 0
        i = 0
        while i < len(lines):
            if lines[i].startswith('#'):
                heading = lines[i].lstrip('#').strip()
            if lines[i].lstrip().startswith('|') and i + 1 < len(lines) and re.match(r'^\s*\|[\s:|-]+\|\s*$', lines[i + 1]):
                tbl = []
                while i < len(lines) and lines[i].lstrip().startswith('|'):
                    if not re.match(r'^\s*\|[\s:|-]+\|\s*$', lines[i]):
                        tbl.append([c.strip().replace('**', '') for c in lines[i].strip().strip('|').split('|')])
                    i += 1
                n += 1
                stem = os.path.relpath(md, R)[:-3].replace('/', '__')
                name = f'summary_tables/{stem}__t{n:02d}.csv'
                with open(f'{OUT}/{name}', 'w', newline='') as fh:
                    csv.writer(fh).writerows(tbl)
                index.append({'file': name, 'source_md': os.path.relpath(md), 'section': heading,
                              'n_rows': len(tbl) - 1, 'header': ' | '.join(tbl[0])})
                continue
            i += 1
    write('summary_tables_index.csv',
          'Index of summary_tables/: every markdown table of results/*.md and results/*/SUMMARY*.md exported verbatim '
          '(as reported, incl. literature / SOTA reference numbers; values are text, often "mean ± std" in %).', index)


README_HEAD = """MULTI-UNIT FLOOR-PLAN SEGMENTATION (CAB1 / CAB2) - RESULTS EXPORT
Generated {date} by kfold_patch/export_results_csv.py from the results/ folder of the repository.

GENERAL CONVENTIONS
- One CSV per result type; UTF-8, comma-separated, header row, empty cell = not available.
- Raw numbers are recomputed from the stored pixel confusion matrices (rows = ground truth, cols = prediction),
  so all experiments use the same metric definitions:
    tp, fp, fn, tn   pixel counts for the class (one-vs-rest)
    iou       = tp / (tp + fp + fn)
    precision = tp / (tp + fp)
    recall    = tp / (tp + fn)          (= "class accuracy" / "wall acc" in Paek et al. 2025)
    f1        = 2 tp / (2 tp + fp + fn)
    class_acc = (tp + tn) / all pixels
  Metrics are fractions (0-1), not %. To get pooled ("all folds") metrics, sum tp/fp/fn over folds and recompute;
  to get mean +- std over folds, average the per-fold metric. confusion_matrices.csv holds every matrix cell.
- Models: cab1 / cab2 = our networks (backbone EfficientNetB4 or EfficientNetV2M), cubicasa5k / zeng = VGG16
  baselines (CubiCasa5k paper model, Zeng et al.), retrained by us. All CubiCasa5k models are 10-fold CV (fold k
  model). cubicasa5k_official = the public CubiCasa5K checkpoint (official_cubicasa5k_per_class.csv), one model.
- CubiCasa5k resolution: every reported CubiCasa number is scored on plans downscaled to <= 812 px per side, each
  side clamped independently (aspect ratio not kept), nearest-neighbour. fullres_cubicasa_per_fold.csv adds scoring
  at full resolution and other input variants; see its description.
- Class sets:
    6 classes (CubiCasa5k): bg, walls, railings, doors, windows, stairs_all
    3 classes (R3D, CVC-FP, WAFFLE): bg, walls, openings (= doors + windows; railings + stairs -> bg)
    2 classes (MLSTRUCT-FP): bg, wall (structural walls only)
  "mean foreground IoU" in the ablation files = mean IoU of the 5 non-bg CubiCasa classes.
  The comparison tables (summary_tables/) average walls + openings for R3D / CVC-FP / WAFFLE and bg + wall for
  MLSTRUCT-FP (as Paek et al. 2025).
- reported / latest = True marks the runs used in the result tables of the repository (results/*.md); other rows
  are older or pilot runs kept for completeness.
- results/archive/ (superseded runs) is not exported. Model weights / predictions are not included.

FILES
"""


def readme():
    txt = README_HEAD.format(date=datetime.date.today().isoformat())
    FILES['confusion_matrices.csv'] = (
        'Every confusion matrix used above in long format: one row per (run, fold/split, stage, GT class, predicted '
        'class) with the pixel count. experiment names the source CSV group; stage = eval / zeroshot / adabn / '
        'finetuned / argmax / tuned, or for fullres_cubicasa the variant (std_own, std_full, area_own, area_full, '
        'aspect_own, aspect_full, tiled_full).', ['experiment', 'run_id', 'fold', 'stage', 'gt_class', 'pred_class', 'pixels'],
        len(CMS))
    for name, (desc, cols, n) in sorted(FILES.items()):
        txt += f'\n{name}  ({n} rows)\n'
        txt += textwrap.fill(desc, 110, initial_indent='  ', subsequent_indent='  ') + '\n'
        txt += textwrap.fill('columns: ' + ', '.join(cols), 110, initial_indent='  ', subsequent_indent='    ') + '\n'
    txt += ('\nsummary_tables/*.csv\n  Markdown tables exported verbatim; see summary_tables_index.csv for the source '
            'document,\n  section heading and header of each.\n'
            '\nDOCUMENTATION\n  Protocols and discussion: results/OVERVIEW_all_datasets.md, results/COMPARISON_paper_sota.md,\n'
            '  results/ABLATION_inference.md, results/fullres_boundary/SUMMARY.md, results/EXPERIMENT_REGISTRY.md\n'
            '  (in the repository).\n')
    open(f'{OUT}/README.txt', 'w').write(txt)


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
    cubicasa(); cross_dataset(); finetune(); mlstruct(); ablations(); threshold(); hpo(); fullres_boundary(); md_tables()
    write('confusion_matrices.csv', '', CMS, ['experiment', 'run_id', 'fold', 'stage', 'gt_class', 'pred_class', 'pixels'])
    readme()
    zp = f'{R}/results_csv_{datetime.date.today().isoformat()}.zip'
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(glob.glob(f'{OUT}/**/*', recursive=True)):
            if os.path.isfile(f):
                z.write(f, os.path.join('results_csv', os.path.relpath(f, OUT)))
    for name, (_, _, n) in sorted(FILES.items()):
        print(f'{n:>8}  {name}')
    print(f'-> {zp} ({os.path.getsize(zp) / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
