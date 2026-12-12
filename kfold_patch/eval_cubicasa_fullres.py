"""
CubiCasa5k test (400 plans): resolution diagnostics + boundary metrics for one k-fold run (all or some folds).

The test TFRecord holds no plan ids (and was shuffled when written), so every plan is rebuilt from its PNGs with the
preprocessing that produced the CubiCasa TFRecords (2026-08-12, i.e. *before* the D-2 fix of 2026-09-08, which was
never followed by a TFRecord rebuild): each side clamped to 812 px independently (aspect ratio not kept), nearest
neighbour, label compression, then shape_adjustment_transform to a multiple of 64. Input variants per fold model, each
scored on its own grid (*_own) and, after bilinear upsampling of the softmax, on the full-resolution mask (*_full):

  std         = the reported protocol (squash, nearest). std_own must equal the stored fold matrix
              (results/official/test/<run>_fold_cms.npy) -> checked. std_full = item 4a.
  area        squash with INTER_AREA (anti-aliased) instead of nearest -> effect of aliasing
  aspect      the D-2 fix (uniform scale to <= 812 px, nearest) -> effect of the aspect distortion
              (the models were trained on squashed plans)
  tiled_full  tiled inference (768 px tiles, 25% overlap) on the original-size image, full-res mask    [item 4b]

Boundary metrics (kfold_patch/boundary_metrics.py) for std (at the <= 812 px scoring resolution) and full_up
(at full resolution). With --save-pred the std label maps are written to <pred-dir>/<run>/fold<k>.npz.

Usage:
    CUDA_VISIBLE_DEVICES=2 python kfold_patch/eval_cubicasa_fullres.py test_kfold_cab1_EfficientNetV2M_20261014-122132 \
        --folds 0 1 --save-pred
"""
import argparse
import json
import os
import re
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(_ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import evaluate_kfold  # noqa: E402,F401  (preloads GPU libs)
import tensorflow as tf  # noqa: E402
import segmentation_models as sm  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

from boundary_metrics import PooledAcc  # noqa: E402

POOL = None  # process pool for the boundary metrics, created in main()
N_WORKERS = int(os.environ.get('BOUNDARY_WORKERS', 8))
from tiled_inference import predict_tiled, tile_batch  # noqa: E402

CLASSES = ['bg', 'walls', 'railings', 'doors', 'windows', 'stairs_all']
K = len(CLASSES)
LIST = 'data/annotations/cubicasa5k/cubicasa5k_test.txt'
NORMALIZE = {'cab1': False, 'cab2': False, 'cubicasa5k': True, 'zeng': True}  # = evaluate_kfold.MODEL_CONFIGS
OUT = 'results/fullres_boundary/cubicasa'


def compress(mask):
    """datasets/floorplans.write_record label compression (cubicasa5k)."""
    m = mask.copy()
    m[mask == 3], m[mask == 4], m[mask == 6], m[mask == 7] = 2, 3, 4, 5
    return m


def downscale(image, mask, interp, mode='squash'):
    """squash: each side clamped to 812 independently (aspect ratio NOT kept) -- the pre-D-2-fix code that produced the
    CubiCasa TFRecords (2026-08-12) all reported models were trained and tested on. aspect: the D-2 fix (uniform scale)."""
    if mode == 'squash':
        h, w = min(image.shape[0], 812), min(image.shape[1], 812)
    else:
        scale = min(812 / image.shape[0], 812 / image.shape[1], 1.0)
        h, w = int(image.shape[0] * scale), int(image.shape[1] * scale)
    return cv2.resize(image, (w, h), interpolation=interp), cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)


def shape_adjust(image, mask, n_up=6):
    """datasets/floorplans.shape_adjustment_transform (bilinear image, nearest mask) to a multiple of 2**n_up."""
    h, w = mask.shape
    hh, ww = h - h % 2 ** n_up, w - w % 2 ** n_up
    img = tf.cast(image, tf.float32)
    if (hh, ww) != (h, w):
        img = tf.image.resize(img, [hh, ww])
        mask = tf.image.resize(mask[..., None], [hh, ww], method='nearest')[..., 0].numpy()
    return img.numpy(), mask


def plans():
    for line in open(LIST).read().splitlines()[:int(os.environ.get('LIMIT', 10 ** 9))]:  # LIMIT: smoke tests
        p = line.split('\t')
        img = cv2.imread(os.path.join('data', p[0])).astype(np.uint8)
        mask = compress(cv2.imread(os.path.join('data', p[1]), 0).astype(np.uint8))
        assert img.shape[:2] == mask.shape, p[0]
        yield p[0].split('/')[2], img, mask


def cm_of(pred, gt):
    return np.bincount(gt.ravel().astype(np.int64) * K + pred.ravel(), minlength=K * K).reshape(K, K)


class Norm:
    """Wraps models trained on [0, 1] inputs so they can take raw 0-255 tiles (tiling pads with 255)."""

    def __init__(self, m):
        self.m = m

    def __call__(self, x, training=False):
        return self.m(x / 255., training=training)


def fold_dirs(run):
    text = open(f'results/official/test/{run}.txt').read()
    folds = {int(i): p for i, p in re.findall(r'Fold (\d+): (models/\S+)', text)}
    model = re.search(r'^Model: (\S+)', text, re.M).group(1)
    backbone = re.search(r'^Backbone: (\S+)', text, re.M).group(1)
    return model, backbone, folds


def first(y):
    return y[0] if isinstance(y, (tuple, list)) else y


def main():
    global POOL
    POOL = ProcessPoolExecutor(N_WORKERS)
    ap = argparse.ArgumentParser()
    ap.add_argument('run', help='results/official/test/<run>.txt (fold checkpoints are read from it)')
    ap.add_argument('--folds', type=int, nargs='*')
    ap.add_argument('--save-pred', action='store_true')
    ap.add_argument('--pred-dir', default='data/predictions/cubicasa')
    ap.add_argument('--no-tiled', action='store_true')
    args = ap.parse_args()
    sm.set_framework('tf.keras')
    model_name, backbone, folds = fold_dirs(args.run)
    stored = np.load(f'results/official/test/{args.run}_fold_cms.npy') \
        if os.path.exists(f'results/official/test/{args.run}_fold_cms.npy') else None
    os.makedirs(OUT, exist_ok=True)
    for k in (args.folds if args.folds is not None else sorted(folds)):
        out = f'{OUT}/{args.run}_fold{k}.json'
        if os.path.exists(out):
            print('skip', out)
            continue
        t0 = time.time()
        base = tf.keras.models.load_model(folds[k], compile=False)
        model = Norm(base) if NORMALIZE[model_name] else base
        call = tf.function(lambda x: first(model(x, training=False))[..., :K], reduce_retracing=True)
        variants = (('std', cv2.INTER_NEAREST, 'squash'), ('area', cv2.INTER_AREA, 'squash'),
                    ('aspect', cv2.INTER_NEAREST, 'aspect'))
        cms = {f'{v}_{g}': np.zeros((K, K), np.int64) for v, _, _ in variants for g in ('own', 'full')}
        cms['tiled_full'] = np.zeros((K, K), np.int64)
        bnd = {s: PooledAcc(CLASSES, POOL) for s in ('std', 'full_up')}
        preds = {}
        for pid, img, mask in plans():
            for v, interp, mode in variants:
                x, gt = shape_adjust(*downscale(img, mask, interp, mode))
                prob = call(tf.constant(x[None]))[0]
                pred = tf.argmax(prob, -1).numpy().astype(np.uint8)
                up = tf.argmax(tf.image.resize(prob, mask.shape), -1).numpy().astype(np.uint8)
                cms[f'{v}_own'] += cm_of(pred, gt)
                cms[f'{v}_full'] += cm_of(up, mask)
                if v == 'std':
                    bnd['std'].add(pred, gt)
                    bnd['full_up'].add(up, mask)
                    if args.save_pred:
                        preds[pid] = pred
            if not args.no_tiled:
                agg = np.eye(K, dtype=np.float32)
                pt = predict_tiled(model, img.astype(np.float32), agg=agg, batch=tile_batch(model_name, backbone))
                cms['tiled_full'] += cm_of(pt.argmax(-1), mask)
        res = {'run': args.run, 'model': model_name, 'backbone': backbone, 'fold': k, 'checkpoint': folds[k],
               'classes': CLASSES, 'n_plans': 400, 'seconds': round(time.time() - t0, 1),
               **{f'cm_{s}': c.tolist() for s, c in cms.items()},
               **{f'boundary_{s}': b.sums() for s, b in bnd.items()}}
        if stored is not None:
            res['std_vs_stored_diff_frac'] = float(np.abs(cms['std_own'] - stored[k]).sum() / stored[k].sum())
            print(f'fold {k}: std vs stored cm: {100 * res["std_vs_stored_diff_frac"]:.4f}% of pixels differ', flush=True)
        json.dump(res, open(out, 'w'))
        if args.save_pred:
            d = os.path.join(args.pred_dir, args.run)
            os.makedirs(d, exist_ok=True)
            np.savez_compressed(f'{d}/fold{k}.npz', **preds)
        print(f'fold {k} done in {res["seconds"]:.0f} s -> {out}', flush=True)
        tf.keras.backend.clear_session()


if __name__ == '__main__':
    main()
