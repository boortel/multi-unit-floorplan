"""
Validation-tuned post-processing for room recovery (CubiCasa5k). Room extraction as in eval_reconstruction.py:
free space between the predicted separators (walls, railings, doors, windows), separators closed with a k x k
kernel, 4-connected regions touching the image border dropped, regions < min_room px dropped, matched to the
model.svg room polygons at IoU >= 0.5. Added parameter: regions whose largest inscribed half-width (max of the
distance transform to the nearest separator) is < thin px are dropped. They are the hollow wall outlines
(two parallel wall lines with background between them) that make up most unmatched small regions.

The three parameters (close, min_room, thin) are chosen on **validation** predictions only (fold model k on its own
val fold cubicasa5k_fold_k.txt; the official checkpoint on cubicasa5k_val.txt), maximising pooled room F1, then
applied once to the stored test predictions (data/predictions/cubicasa/<run>/fold*.npz, all folds).
Setting (3, 50, 0) reproduces eval_reconstruction.py (checked by `tune`).

Steps (all std protocol, <= 812 px, as the reported numbers):
    CUDA_VISIBLE_DEVICES=0 python kfold_patch/room_postproc.py predict <run> --folds 0 1 2   (results/official/test/<run>.txt)
    python kfold_patch/room_postproc.py cache val       # uint8 inputs for eval_official_cubicasa5k.py --save-pred-set val
    python kfold_patch/room_postproc.py tune            # grid on val -> test, results/reconstruction/postproc/
"""
import argparse
import glob
import itertools
import json
import os
import sys
from multiprocessing import Pool

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

import eval_reconstruction as R  # noqa: E402  (chdirs to the repo root)

ANN = 'data/annotations/cubicasa5k'
VAL_PRED = 'data/predictions/cubicasa_val'
TEST_PRED = 'data/predictions/cubicasa'
OUT = 'results/reconstruction/postproc'
CLOSE = (3, 5, 7, 9, 11, 15, 19, 23, 27, 31, 39)
MIN_ROOM = (50, 100, 200, 500, 1000, 2000, 4000)
THIN = (0, 4, 10)
DEFAULT = (3, 50, 0)
TEST_PICKED = (7, 500, 0)  # the earlier sensitivity setting (chosen on test; reference only)
RUNS = {  # table name -> prediction dir name (test and val)
    'CubiCasa5K official': 'official_cubicasa5k',
    'CAB1 V2M': 'test_kfold_cab1_EfficientNetV2M_20261014-122132',
    'CAB2 V2M': 'test_kfold_cab2_EfficientNetV2M_20261014-120852',
    'CAB1 B4': 'test_kfold_cab1_EfficientNetB4_20261014-140050',
    'CAB2 B4': 'test_kfold_cab2_EfficientNetB4_20260908-075647',
    'CubiCasa5k VGG16 (ours, retrained)': 'test_kfold_cubicasa5k_VGG16_20260908-072527',
    'Zeng VGG16 (ours, retrained)': 'test_kfold_zeng_VGG16_20260908-071630',
}


def list_path(name):
    return f'{ANN}/cubicasa5k_{name}.txt'


def plan_dirs(name):
    out = {}
    for line in open(list_path(name)).read().splitlines():
        p = line.split('\t')[0]
        pid = p.split('/')[2]
        assert pid not in out, f'duplicate plan id {pid} in {name}'
        out[pid] = os.path.join('data', os.path.dirname(p))
    return out


# ------------------------------------------------------------------ inputs and predictions (GPU)
def std_items(name):
    """(pid, x float image, gt) of list `name`, exactly as eval_cubicasa_fullres.py builds the std protocol."""
    import eval_cubicasa_fullres as E
    E.LIST = list_path(name)
    for pid, img, mask in E.plans():
        x, gt = E.shape_adjust(*E.downscale(img, mask, cv2.INTER_NEAREST))
        yield pid, x, gt.astype(np.uint8)


def cmd_cache(args):
    """uint8 std inputs + gt of a list, like dump_eval_inputs.py (for the PyTorch official model)."""
    d = {}
    for pid, x, gt in std_items(args.name):
        d[f'{pid}_img'] = np.clip(np.round(x), 0, 255).astype(np.uint8)
        d[f'{pid}_gt'] = gt
    np.savez_compressed(f'data/eval_cache/cubicasa_{args.name}.npz', **d)
    print(args.name, len(d) // 2)


def cmd_predict(args):
    import eval_cubicasa_fullres as E
    import segmentation_models as sm
    import tensorflow as tf
    sm.set_framework('tf.keras')
    model_name, _, folds = E.fold_dirs(args.run)
    d = os.path.join(VAL_PRED, args.run)
    os.makedirs(d, exist_ok=True)
    for k in args.folds:
        out = f'{d}/fold{k}.npz'
        if os.path.exists(out):
            print('skip', out)
            continue
        base = tf.keras.models.load_model(folds[k], compile=False)
        model = E.Norm(base) if E.NORMALIZE[model_name] else base
        call = tf.function(lambda x: E.first(model(x, training=False))[..., :E.K], reduce_retracing=True)  # noqa: B023
        preds = {}
        for pid, x, gt in std_items(f'fold_{k}'):  # fold model k was validated on fold k
            preds[pid] = tf.argmax(call(tf.constant(x[None]))[0], -1).numpy().astype(np.uint8)
            preds[f'{pid}_gt'] = gt
        np.savez_compressed(out, **preds)
        print(f'{args.run} fold {k}: {len(preds) // 2} val plans -> {out}', flush=True)
        tf.keras.backend.clear_session()


# ------------------------------------------------------------------ grid scoring (CPU)
def score_plan(a):
    """Room counts for every (close, min_room, thin) on one plan -> {combo: (n_pred, n_matched, iou_sum)}, n_gt."""
    lab, gt, plan_dir = a
    full_hw = cv2.imread(os.path.join(plan_dir, 'F1_scaled.png'), cv2.IMREAD_GRAYSCALE).shape
    G = R.svg_rooms(plan_dir, full_hw, gt.shape)
    ag = np.array([g.sum() for g in G], np.float64)
    h, w = lab.shape
    out = {}
    for k in CLOSE:
        sep = cv2.morphologyEx(np.isin(lab, R.SEPARATORS).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        free = (1 - sep).astype(np.uint8)
        n, cc, st, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
        dt = cv2.distanceTransform(free, cv2.DIST_L2, 3)
        maxd = np.asarray(ndimage.maximum(dt, cc, np.arange(n)))
        x, y, bw, bh, area = st.T
        cand = (np.arange(n) > 0) & ~((x == 0) | (y == 0) | (x + bw >= w) | (y + bh >= h))
        inter = np.stack([np.bincount(cc[g], minlength=n) for g in G], 1).astype(np.float64) if G else None
        for mn, t in itertools.product(MIN_ROOM, THIN):
            keep = np.flatnonzero(cand & (area >= mn) & (maxd >= t))
            m, s = 0, 0.
            if len(keep) and G:
                I = inter[keep]
                iou = I / (area[keep][:, None] + ag[None] - I)
                r, c = linear_sum_assignment(-iou)
                ok = iou[r, c] >= R.IOU_THR
                m, s = int(ok.sum()), float(iou[r, c][ok].sum())
            out[(k, mn, t)] = (len(keep), m, s)
    return out, len(G)


def score_set(pool, items):
    """items: [(lab, gt, plan_dir)] -> {combo: [n_pred, n_gt, n_matched, iou_sum]} pooled."""
    tot = {}
    for res, ng in pool.imap_unordered(score_plan, items, chunksize=4):
        for c, (npd, m, s) in res.items():
            t = tot.setdefault(c, [0, 0, 0, 0.])
            t[0] += npd
            t[1] += ng
            t[2] += m
            t[3] += s
    return tot


def prf(t):
    p, r = t[2] / max(t[0], 1), t[2] / max(t[1], 1)
    return {'prec': p, 'rec': r, 'f1': 2 * p * r / max(p + r, 1e-12), 'miou_matched': t[3] / max(t[2], 1)}


def val_items(run):
    if run == 'official_cubicasa5k':
        z, dirs = np.load(f'{VAL_PRED}/{run}/val.npz'), plan_dirs('val')
        gz = np.load('data/eval_cache/cubicasa_val.npz')
        yield 'val', [(z[p], gz[f'{p}_gt'], d) for p, d in dirs.items()]
        return
    for f in sorted(glob.glob(f'{VAL_PRED}/{run}/fold*.npz')):
        k = int(os.path.basename(f)[4:-4])
        z, dirs = np.load(f), plan_dirs(f'fold_{k}')
        yield f'fold{k}', [(z[p], z[f'{p}_gt'], d) for p, d in dirs.items()]


def test_items(run):
    z = np.load(R.CACHE)
    gts, dirs = {k[:-3]: z[k] for k in z.files if k.endswith('_gt')}, plan_dirs('test')
    for f in sorted(glob.glob(f'{TEST_PRED}/{run}/fold*.npz')):
        p = np.load(f)
        yield os.path.basename(f)[:-4], [(p[k], gts[k], d) for k, d in dirs.items()]


def cmd_tune(args):
    os.makedirs(OUT, exist_ok=True)
    res = {}
    with Pool(args.workers) as pool:
        for name, run in RUNS.items():
            out = f'{OUT}/{run}.json'
            if os.path.exists(out):
                res[name] = json.load(open(out))
                continue
            val = {}
            for key, items in val_items(run):
                for c, t in score_set(pool, items).items():
                    v = val.setdefault(c, [0, 0, 0, 0.])
                    for i in range(4):
                        v[i] += t[i]
            if not val:
                print('no val predictions for', run)
                continue
            best = max(val, key=lambda c: (prf(val[c])['f1'], -c[0], -c[1], -c[2]))
            test = {key: score_set(pool, items) for key, items in test_items(run)}
            # check: the default setting must reproduce eval_reconstruction.py
            ref = json.load(open(f'results/reconstruction/{run}.json'))['folds']
            for key, t in test.items():
                s = ref[key]['sums']
                assert (t[DEFAULT][0], t[DEFAULT][1], t[DEFAULT][2]) == (s['rooms_pred'], s['rooms_gt'], s['rooms_matched']), (run, key)
            r = {'run': run, 'val_sets': sorted(k for k, _ in val_items(run)), 'grid': {'close': CLOSE, 'min_room': MIN_ROOM, 'thin': THIN},
                 'best': list(best), 'val_default': prf(val[DEFAULT]), 'val_best': prf(val[best]),
                 'val_top5': [[list(c), prf(val[c])['f1']] for c in sorted(val, key=lambda c: -prf(val[c])['f1'])[:5]],
                 'test': {key: {s: prf(t[c]) for s, c in (('default', DEFAULT), ('tuned', best), ('test_picked', TEST_PICKED))}
                          for key, t in test.items()}}
            json.dump(r, open(out, 'w'), indent=1)
            res[name] = r
            print(name, 'best', best, 'val F1 %.3f -> %.3f' % (r['val_default']['f1'], r['val_best']['f1']), flush=True)
    write_summary(res)


def write_summary(res):
    pc = lambda xs: (f'{100 * np.mean(xs):.1f} ± {100 * np.std(xs):.1f}' if len(xs) > 1 else f'{100 * xs[0]:.1f}')  # noqa: E731
    L = ['# Room recovery with validation-tuned post-processing (CubiCasa5k test)', '',
         'Generated by `kfold_patch/room_postproc.py tune`. Room extraction as in `eval_reconstruction.py` (separators = walls, railings, '
         'doors, windows; close k × k; border regions and regions < min px dropped; IoU ≥ 0.5 matching), plus one new filter: '
         'regions whose largest inscribed half-width (distance-transform max) is < thin px are dropped (hollow wall outlines). '
         f'Grid close {CLOSE} × min {MIN_ROOM} × thin {THIN}, chosen per model to maximise pooled room F1 on **validation** '
         'predictions only (fold model k on its own val fold; official checkpoint on cubicasa5k_val), then applied once to the test '
         'predictions of every fold. Default = (3, 50, 0) = §4 of fullres_boundary/SUMMARY.md (reproduced exactly). '
         '"close 7, min 500" is the earlier sensitivity setting, which was chosen on test and is shown for reference only. '
         'Test values: mean ± std over fold models, in %.', '',
         '| Model | val sets | chosen (close, min, thin) | val F1 default → tuned | Test F1 default | **Test F1 tuned** | Test prec / rec tuned | Matched IoU tuned | Test F1 close 7, min 500 (test-picked) |',
         '|---|---|---|---|---|---|---|---|---|']
    for name, r in res.items():
        t = r['test'].values()
        g = lambda s, m: [x[s][m] for x in t]  # noqa: E731
        L.append(f"| {name} | {', '.join(r['val_sets'])} | {tuple(r['best'])} | {100 * r['val_default']['f1']:.1f} → {100 * r['val_best']['f1']:.1f} | "
                 f"{pc(g('default', 'f1'))} | **{pc(g('tuned', 'f1'))}** | {100 * np.mean(g('tuned', 'prec')):.1f} / {100 * np.mean(g('tuned', 'rec')):.1f} | "
                 f"{100 * np.mean(g('tuned', 'miou_matched')):.1f} | {pc(g('test_picked', 'f1'))} |")
    open(f'{OUT}/SUMMARY.md', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('cache')
    p.add_argument('name', help="list suffix, e.g. 'val' or 'fold_0'")
    p = sub.add_parser('predict')
    p.add_argument('run')
    p.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2])
    p = sub.add_parser('tune')
    p.add_argument('--workers', type=int, default=24)
    args = ap.parse_args()
    {'cache': cmd_cache, 'predict': cmd_predict, 'tune': cmd_tune}[args.cmd](args)


if __name__ == '__main__':
    main()
