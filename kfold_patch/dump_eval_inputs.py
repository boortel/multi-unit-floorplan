"""
Dump the exact evaluation inputs (image as fed to our models, 0-255 BGR, and the integer ground truth) to
data/eval_cache/<set>.npz, so models outside TensorFlow (the official CubiCasa5K PyTorch checkpoint,
kfold_patch/eval_official_cubicasa5k.py) are scored on identical pixels.

  cubicasa_test : 400 plans, rebuilt from PNG like eval_cubicasa_fullres.py (std = squash protocol of the TFRecords, 6 classes), keyed by plan id
  r3d_test, cvc_all, waffle_all : the cross-dataset TFRecords as evaluate_cross_dataset.eval_model_on reads them
                  (3 classes bg / walls / openings), keyed by record index

Usage: CUDA_VISIBLE_DEVICES= python kfold_patch/dump_eval_inputs.py
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(_ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from datasets import floorplans  # noqa: E402
from eval_cubicasa_fullres import downscale, plans, shape_adjust  # noqa: E402
from evaluate_cross_dataset import DATASETS, TARGET_CLASSES  # noqa: E402

OUT = 'data/eval_cache'


def main():
    os.makedirs(OUT, exist_ok=True)
    d = {}
    for pid, img, mask in plans():
        x, gt = shape_adjust(*downscale(img, mask, cv2.INTER_NEAREST))
        d[f'{pid}_img'] = np.clip(np.round(x), 0, 255).astype(np.uint8)
        d[f'{pid}_gt'] = gt.astype(np.uint8)
    np.savez_compressed(f'{OUT}/cubicasa_test.npz', **d)
    print('cubicasa_test', len(d) // 2)
    for name in ('r3d_test', 'cvc_all', 'waffle_all'):
        ds = floorplans.load_dataset(DATASETS[name], normalize=False, classes=TARGET_CLASSES, n_upsample=6)
        d = {}
        for i, (img, mask) in enumerate(ds):
            d[f'{i:04d}_img'] = np.clip(np.round(img.numpy()), 0, 255).astype(np.uint8)
            d[f'{i:04d}_gt'] = tf.argmax(mask[..., :len(TARGET_CLASSES)], -1).numpy().astype(np.uint8)
        np.savez_compressed(f'{OUT}/{name}.npz', **d)
        print(name, len(d) // 2)


if __name__ == '__main__':
    main()
