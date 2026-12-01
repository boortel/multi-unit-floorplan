"""
Boundary metrics (kfold_patch/boundary_metrics.py) for the cross-dataset results, re-running the saved models.

  zeroshot  <run>    the 10 CubiCasa fold models of results/official/test/<run>.txt on R3D test, CVC-FP, WAFFLE
                     (inputs: data/eval_cache/*.npz from dump_eval_inputs.py = the TFRecords evaluate_cross_dataset
                     reads; 3 classes). The pixel confusion matrix is checked against results/cross_dataset/.
  finetune  <json>   one fine-tuning run (results/finetune*/ or results/mlstruct/finetune/), its test split.
                     R3D / CVC-FP / WAFFLE: as tune_threshold.iterate (scoring resolution of the reported numbers).
                     MLSTRUCT-FP: scored at 40 px/m (s40 input, s40 mask), not at native resolution, so the pixel
                     tolerances are physical (1 px = 2.5 cm); skeletons of native 9600 px plans are also too slow.
Output: results/fullres_boundary/<group>/<tag>.json (cm + raw boundary sums).
"""
import argparse
import glob
import json
import os
import re
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(_ROOT)

import numpy as np  # noqa: E402

import evaluate_kfold  # noqa: E402,F401  (preloads GPU libs)
import tensorflow as tf  # noqa: E402
import segmentation_models as sm  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

from boundary_metrics import PooledAcc  # noqa: E402

POOL = None  # process pool for the boundary metrics, created in main()
N_WORKERS = int(os.environ.get('BOUNDARY_WORKERS', 8))
from eval_cubicasa_fullres import NORMALIZE, Norm, first, fold_dirs  # noqa: E402

OUT = 'results/fullres_boundary'
C3 = ['bg', 'walls', 'openings']
PRED_MAP = np.array([0, 1, 0, 2, 2, 0], np.uint8)
SETS = {'r3d_test': 'r3d_test', 'cvc_all': 'cvc_all', 'waffle_all': 'waffle_all'}


def cm_of(pred, gt, k):
    return np.bincount(gt.ravel().astype(np.int64) * k + pred.ravel(), minlength=k * k).reshape(k, k)


def zeroshot(run):
    model_name, backbone, folds = fold_dirs(run)
    os.makedirs(f'{OUT}/zeroshot', exist_ok=True)
    caches = {s: np.load(f'data/eval_cache/{s}.npz') for s in SETS}
    for k in sorted(folds):
        out = f'{OUT}/zeroshot/{run}_fold{k}.json'
        if os.path.exists(out):
            print('skip', out)
            continue
        t0 = time.time()
        base = tf.keras.models.load_model(folds[k], compile=False)
        model = Norm(base) if NORMALIZE[model_name] else base
        call = tf.function(lambda x: first(model(x, training=False))[..., :6], reduce_retracing=True)
        res = {'run': run, 'model': model_name, 'backbone': backbone, 'fold': k, 'checkpoint': folds[k], 'classes': C3}
        for s, z in caches.items():
            cm, bnd = np.zeros((3, 3), np.int64), PooledAcc(C3, POOL)
            for key in sorted(f[:-4] for f in z.files if f.endswith('_img')):
                p = PRED_MAP[tf.argmax(call(tf.constant(z[f'{key}_img'][None].astype(np.float32)))[0], -1).numpy()]
                gt = z[f'{key}_gt']
                cm += cm_of(p, gt, 3)
                bnd.add(p, gt)
            res[f'cm_{s}'], res[f'boundary_{s}'] = cm.tolist(), bnd.sums()
            ref = sorted(glob.glob(f'results/cross_dataset/{s}_kfold_{model_name}_{backbone}_*_fold_cms.npy'))
            if ref:
                st = np.load(ref[-1])[k]
                res[f'{s}_vs_stored_diff_frac'] = float(np.abs(cm - st).sum() / st.sum())
        res['seconds'] = round(time.time() - t0, 1)
        json.dump(res, open(out, 'w'))
        print(f'{run} fold {k}: ' + ', '.join(f'{s} diff {100 * res.get(f"{s}_vs_stored_diff_frac", -1):.4f}%'
                                               for s in SETS) + f' ({res["seconds"]:.0f} s)', flush=True)
        tf.keras.backend.clear_session()


def finetune(path):
    import tune_threshold as T
    import mlstruct_data
    from tiled_inference import predict_tiled, tile_batch
    r = json.load(open(path))
    group = 'mlstruct_s40' if r['dataset'] == 'mlstruct' else os.path.basename(os.path.dirname(path))
    out = f'{OUT}/{group}/{os.path.basename(path)}'
    if os.path.exists(out):
        print('skip', out)
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t0 = time.time()
    model = T.build_model(r)
    if r['dataset'] == 'mlstruct':
        classes, k = ['bg', 'wall'], 2
        cm, bnd = np.zeros((2, 2), np.int64), PooledAcc(classes, POOL)
        bs = tile_batch(r['model'], r['backbone'])
        for i in mlstruct_data.split_ids(r['split'])['test']:
            p = predict_tiled(model, mlstruct_data.load_input('s40', i).astype(np.float32),
                              agg=np.eye(2, dtype=np.float32), batch=bs).argmax(-1).astype(np.uint8)
            gt = (mlstruct_data.load_mask('s40', i) > 0).astype(np.uint8)
            cm += cm_of(p, gt, 2)
            bnd.add(p, gt)
    else:
        classes, k = C3, 3
        cm, bnd = np.zeros((3, 3), np.int64), PooledAcc(classes, POOL)
        for prob, gt in T.iterate(model, r, 'test'):
            p = prob.argmax(-1).astype(np.uint8)
            cm += cm_of(p, gt, 3)
            bnd.add(p, gt)
        st = np.array(r['cm_finetuned'])
    res = {'source': path, 'dataset': r['dataset'], 'scale': 's40' if r['dataset'] == 'mlstruct' else None,
           'model': r['model'], 'backbone': r['backbone'], 'split': r['split'],
           'backbone_frozen': r.get('backbone_frozen', True), 'classes': classes, 'cm': cm.tolist(),
           'boundary': bnd.sums(), 'seconds': round(time.time() - t0, 1)}
    if r['dataset'] != 'mlstruct':
        res['vs_stored_diff_frac'] = float(np.abs(cm - st).sum() / st.sum())
    json.dump(res, open(out, 'w'))
    print(f'{out}: {res["seconds"]:.0f} s' + (f', diff {100 * res["vs_stored_diff_frac"]:.4f}%'
                                              if 'vs_stored_diff_frac' in res else ''), flush=True)


def main():
    global POOL
    POOL = ProcessPoolExecutor(N_WORKERS)
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['zeroshot', 'finetune'])
    ap.add_argument('target', nargs='+')
    args = ap.parse_args()
    sm.set_framework('tf.keras')
    for t in args.target:
        zeroshot(t) if args.mode == 'zeroshot' else finetune(t)
        tf.keras.backend.clear_session()


if __name__ == '__main__':
    main()
