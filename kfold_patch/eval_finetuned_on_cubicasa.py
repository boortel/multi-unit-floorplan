"""
How much CubiCasa5k accuracy do the fine-tuned models lose? (COMPARISON_paper_sota.md §7b item 10.)

For each fine-tuning result JSON (finetune_cross_dataset.py), rebuild the wrapped model (CubiCasa checkpoint +
fixed 6->3 merge layer), load the fine-tuned weights and score the inner 6-class model on the official
CubiCasa5k test set (400 plans), with the same data, preprocessing and prediction loop as the official k-fold
evaluation (evaluate_kfold.evaluate_fold). The starting checkpoint itself is scored too ("before"), so every
fine-tuned model has a paired baseline.

Fine-tuning trains on 3 classes (bg / walls / openings; railings and stairs count as bg), so the 6-class output
for railings, stairs and the doors / windows split is unconstrained there. Both views are saved: the 6x6
confusion matrix, from which the 3-class view is derived in the summary.

Output: results/finetune_on_cubicasa/<source>/<json name>.npz (cm, checkpoint, weights), one per model;
checkpoints (the "before" models) as results/finetune_on_cubicasa/checkpoints/<model>_<backbone>.npz.
Finished files are skipped, so the script is resumable.

Usage:
    CUDA_VISIBLE_DEVICES=0 python kfold_patch/eval_finetuned_on_cubicasa.py results/lossscale/r3d/lr1e-4/*.json ...
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import tensorflow as tf

import evaluate_kfold  # noqa: E402
from datasets import floorplans  # noqa: E402
from finetune_cross_dataset import AGG, unfreeze_backbone, wrap  # noqa: E402

OUT = 'results/finetune_on_cubicasa'


def cubicasa_test_cm(model, cfg):
    """6x6 CM on the CubiCasa5k test set; same loop as evaluate_kfold.evaluate_fold."""
    classes = cfg['classes']
    n = len(classes)
    ds = floorplans.load_test_data(classes, cfg['dataset_file'], normalize=cfg['normalize'],
                                   base_dir=cfg['data_root'], n_upsample=cfg['n_up_sample_block'])
    cm = np.zeros((n, n), np.int64)
    for img, mask in ds.batch(1):
        y = model(img, training=False)
        if isinstance(y, (tuple, list)):
            y = y[0]
        t = tf.math.argmax(mask[0, :, :, :n], -1).numpy().ravel()
        p = tf.math.argmax(y[0, :, :, :n], -1).numpy().ravel()
        cm += np.bincount(t * n + p, minlength=n * n).reshape(n, n)
    return cm


def source_tag(path):
    # results/lossscale/r3d/lr1e-4/x.json -> lossscale_r3d_lr1e-4 ; results/finetune/x.json -> finetune
    parts = os.path.normpath(os.path.dirname(path)).split(os.sep)[1:]
    return '_'.join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('jsons', nargs='+')
    args = ap.parse_args()
    for p in sorted(args.jsons):
        r = json.load(open(p))
        cfg = evaluate_kfold.MODEL_CONFIGS[r['model']]
        base_out = f'{OUT}/checkpoints/{r["model"]}_{r["backbone"]}.npz'
        out = f'{OUT}/{source_tag(p)}/{os.path.basename(p)[:-5]}.npz'
        if os.path.exists(out) and os.path.exists(base_out):
            print(f'skip {out}', flush=True)
            continue
        if not os.path.exists(r['weights']):
            print(f'MISSING weights {r["weights"]} ({p})', flush=True)
            continue
        tic = time.time()
        base = tf.keras.models.load_model(r['checkpoint'], compile=False)
        if not os.path.exists(base_out):
            os.makedirs(os.path.dirname(base_out), exist_ok=True)
            np.savez(base_out, cm=cubicasa_test_cm(base, cfg), checkpoint=r['checkpoint'])
            print(f'checkpoint {r["model"]} {r["backbone"]} done ({time.time() - tic:.0f} s)', flush=True)
        model = wrap(base, AGG)
        if not r.get('backbone_frozen', True):
            unfreeze_backbone(model)  # same trainable flags as at save time: h5 orders weights trainable-first
        model.load_weights(r['weights'])  # updates the variables of `base` in place
        cm = cubicasa_test_cm(base, cfg)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez(out, cm=cm, checkpoint=r['checkpoint'], weights=r['weights'], source=p)
        print(f'{out}: acc {np.trace(cm) / cm.sum():.4f} ({time.time() - tic:.0f} s)', flush=True)
        tf.keras.backend.clear_session()


if __name__ == '__main__':
    main()
