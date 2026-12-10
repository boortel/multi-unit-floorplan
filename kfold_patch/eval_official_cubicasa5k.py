"""
Official CubiCasa5K checkpoint (Kalervo et al. 2019, hg_furukawa_original, 44 outputs = 21 heatmaps + 12 room +
11 icon classes; data/cubicasa5k/model_best_val_loss_var.pkl) through our evaluation. Runs in a separate PyTorch
environment; the network definition is the official floortrans/models/hg_furukawa_original.py (CubiCasa5k GitHub
repo), passed with --model-src.

Class mapping to our labels: rooms argmax Wall -> walls, Railing -> railings, everything else bg; icons argmax
Window -> windows, Door -> doors, drawn over the room map. CubiCasa5K has no stairs class (stairs_all is never
predicted). For R3D / CVC-FP / WAFFLE (3 classes): Wall -> walls, Window + Door -> openings (railings -> bg, as for
our models).

Protocols (input as the official loader: RGB, 2 * x / 255 - 1):
  std   our protocol: the exact images / ground truth our models are scored on (data/eval_cache/*.npz from
        kfold_patch/dump_eval_inputs.py; CubiCasa <= 812 px)
  orig  CubiCasa only: original-size F1_scaled.png scored against the full-resolution mask.png (official setting)
  stdfull  CubiCasa only: std input (<= 812 px), room / icon softmax upsampled bilinearly (half-pixel, on CPU) to the
        original size and scored against the full-resolution mask.png = our models' cm_std_full
        (eval_cubicasa_fullres.py); run with --protocols stdfull
each without and with the official 4-rotation test-time augmentation (--tta; logits averaged, as floortrans eval).

Usage (PyTorch env):
    CUDA_VISIBLE_DEVICES=3 <venv>/bin/python kfold_patch/eval_official_cubicasa5k.py --model-src <dir with hg_furukawa_original.py>
"""
import argparse
import importlib.util
import json
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(_ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from concurrent.futures import ProcessPoolExecutor  # noqa: E402

from boundary_metrics import PooledAcc  # noqa: E402

POOL = None  # process pool for the boundary metrics, created in main()
N_WORKERS = int(os.environ.get('BOUNDARY_WORKERS', 8))

CKPT = 'data/cubicasa5k/model_best_val_loss_var.pkl'
OUT = 'results/official_cubicasa5k'
C6 = ['bg', 'walls', 'railings', 'doors', 'windows', 'stairs_all']
C3 = ['bg', 'walls', 'openings']
ROOM6 = np.zeros(12, np.uint8); ROOM6[2], ROOM6[8] = 1, 2      # Wall, Railing
ICON6 = np.zeros(11, np.uint8); ICON6[1], ICON6[2] = 4, 3      # Window, Door
ROOM3 = np.zeros(12, np.uint8); ROOM3[2] = 1
ICON3 = np.zeros(11, np.uint8); ICON3[1] = ICON3[2] = 2
LIST = 'data/annotations/cubicasa5k/cubicasa5k_test.txt'


def load_model(src):
    code = open(os.path.join(src, 'hg_furukawa_original.py')).read()
    code = code.replace('from floortrans.models import model_1427\n', '')  # only used by init_weights (not called)
    spec = importlib.util.spec_from_loader('hg_furukawa_original', loader=None)
    mod = importlib.util.module_from_spec(spec)
    exec(compile(code, 'hg_furukawa_original.py', 'exec'), mod.__dict__)
    m = mod.hg_furukawa_original(n_classes=44)
    ck = torch.load(CKPT, map_location='cpu', weights_only=False)
    m.load_state_dict(ck['model_state'])
    return m.cuda().eval(), ck['epoch']


@torch.no_grad()
def predict(model, bgr, tta):
    x = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)).permute(2, 0, 1)[None].cuda()
    x = 2 * (x / 255.) - 1
    h, w = x.shape[2:]
    acc = None
    for k in ((0, 1, 2, 3) if tta else (0,)):
        y = model(torch.rot90(x, k, (2, 3)))[:, 21:]
        y = torch.rot90(y, -k, (2, 3))
        y = F.interpolate(y, size=(h, w), mode='bilinear', align_corners=True)
        acc = y if acc is None else acc + y
    rooms = acc[0, :12].argmax(0).cpu().numpy()
    icons = acc[0, 12:].argmax(0).cpu().numpy()
    return rooms, icons


def to_labels(rooms, icons, room_map, icon_map):
    lab = room_map[rooms]
    ic = icon_map[icons]
    return np.where(ic > 0, ic, lab)


def cm_of(pred, gt, k):
    return np.bincount(gt.ravel().astype(np.int64) * k + pred.ravel(), minlength=k * k).reshape(k, k)


def compress(mask):
    m = mask.copy()
    m[mask == 3], m[mask == 4], m[mask == 6], m[mask == 7] = 2, 3, 4, 5
    return m


def cache_items(name):
    z = np.load(f'data/eval_cache/{name}.npz')
    for key in sorted(k[:-4] for k in z.files if k.endswith('_img')):
        yield key, z[f'{key}_img'], z[f'{key}_gt']


def stdfull_items():
    z = np.load('data/eval_cache/cubicasa_test.npz')
    for line in open(LIST).read().splitlines():
        p = line.split('\t')
        yield p[0].split('/')[2], z[f"{p[0].split('/')[2]}_img"], \
            compress(cv2.imread(os.path.join('data', p[1]), 0).astype(np.uint8))


@torch.no_grad()
def predict_up(model, bgr, tta, size):
    """softmax of rooms and icons at the input size, then bilinear upsampling to size (as our *_full scores)."""
    x = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)).permute(2, 0, 1)[None].cuda()
    x = 2 * (x / 255.) - 1
    h, w = x.shape[2:]
    acc = None
    for k in ((0, 1, 2, 3) if tta else (0,)):
        y = torch.rot90(model(torch.rot90(x, k, (2, 3)))[:, 21:], -k, (2, 3))
        y = F.interpolate(y, size=(h, w), mode='bilinear', align_corners=True)
        acc = y if acc is None else acc + y
    prob = torch.cat([acc[:, :12].softmax(1), acc[:, 12:].softmax(1)], 1).cpu()
    up = F.interpolate(prob, size=size, mode='bilinear', align_corners=False)[0]
    return up[:12].argmax(0).numpy(), up[12:].argmax(0).numpy()


def orig_items():
    for line in open(LIST).read().splitlines():
        p = line.split('\t')
        yield p[0].split('/')[2], cv2.imread(os.path.join('data', p[0])), \
            compress(cv2.imread(os.path.join('data', p[1]), 0).astype(np.uint8))


def run(model, epoch, name, protocol, tta):
    out = f'{OUT}/{name}_{protocol}{"_tta" if tta else ""}.json'
    if os.path.exists(out):
        print('skip', out)
        return
    cubi = name == 'cubicasa_test'
    classes, rmap, imap = (C6, ROOM6, ICON6) if cubi else (C3, ROOM3, ICON3)
    k = len(classes)
    cm, bnd, t0, n = np.zeros((k, k), np.int64), PooledAcc(classes, POOL), time.time(), 0
    items = {'orig': orig_items, 'stdfull': stdfull_items}.get(protocol, lambda: cache_items(name))()
    for key, img, gt in items:
        if protocol == 'stdfull':
            rooms, icons = predict_up(model, img, tta, gt.shape)
            pred = to_labels(rooms, icons, rmap, imap)
            cm += cm_of(pred, gt, k)
            bnd.add(pred, gt)
            n += 1
            continue
        try:
            rooms, icons = predict(model, img, tta)
        except torch.cuda.OutOfMemoryError:  # very large originals: run on CPU
            torch.cuda.empty_cache()
            print('OOM on GPU, CPU fallback:', key, img.shape, flush=True)
            model.cpu()
            rooms, icons = predict_cpu(model, img, tta)
            model.cuda()
        pred = to_labels(rooms, icons, rmap, imap)
        cm += cm_of(pred, gt, k)
        bnd.add(pred, gt)
        n += 1
    res = {'model': 'CubiCasa5K official (hg_furukawa_original)', 'checkpoint': CKPT, 'checkpoint_epoch': epoch,
           'dataset': name, 'protocol': protocol, 'tta_rotations': 4 if tta else 1, 'classes': classes,
           'n_images': n, 'seconds': round(time.time() - t0, 1), 'cm': cm.tolist(), 'boundary': bnd.sums()}
    json.dump(res, open(out, 'w'))
    tp = np.diag(cm); iou = tp / np.maximum(cm.sum(0) + cm.sum(1) - tp, 1)
    print(f'{name} {protocol} tta={tta}: IoU ' + ' '.join(f'{c}={100 * v:.1f}' for c, v in zip(classes, iou))
          + f' ({res["seconds"]:.0f} s)', flush=True)


def predict_cpu(model, bgr, tta):
    x = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)).permute(2, 0, 1)[None]
    x = 2 * (x / 255.) - 1
    h, w = x.shape[2:]
    acc = None
    with torch.no_grad():
        for k in ((0, 1, 2, 3) if tta else (0,)):
            y = torch.rot90(model(torch.rot90(x, k, (2, 3)))[:, 21:], -k, (2, 3))
            y = F.interpolate(y, size=(h, w), mode='bilinear', align_corners=True)
            acc = y if acc is None else acc + y
    return acc[0, :12].argmax(0).numpy(), acc[0, 12:].argmax(0).numpy()


def save_pred(model, path, name='cubicasa_test'):
    """std protocol, no TTA: label maps for eval_reconstruction.py (or, for another cached set such as
    cubicasa_val from room_postproc.py cache, for the validation tuning of the room post-processing)."""
    preds = {}
    for key, img, gt in cache_items(name):
        preds[key] = to_labels(*predict(model, img, False), ROOM6, ICON6)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **preds)
    print('saved', path, flush=True)


def main():
    global POOL
    POOL = ProcessPoolExecutor(N_WORKERS)
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-src', required=True)
    ap.add_argument('--sets', nargs='*', default=['cubicasa_test', 'r3d_test', 'cvc_all', 'waffle_all'])
    ap.add_argument('--save-pred', action='store_true', help='only save std predictions (no TTA) and exit')
    ap.add_argument('--save-pred-set', default='cubicasa_test',
                    help='with --save-pred: data/eval_cache/<set>.npz; other than cubicasa_test -> data/predictions/cubicasa_val/')
    ap.add_argument('--protocols', nargs='*', default=['std', 'orig'], help='std, orig, stdfull (CubiCasa only)')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    model, epoch = load_model(args.model_src)
    if args.save_pred:
        if args.save_pred_set == 'cubicasa_test':
            return save_pred(model, 'data/predictions/cubicasa/official_cubicasa5k/fold0.npz')
        return save_pred(model, f'data/predictions/cubicasa_val/official_cubicasa5k/{args.save_pred_set[len("cubicasa_"):]}.npz',
                         args.save_pred_set)
    for name in args.sets:
        for tta in (False, True):
            for prot in args.protocols:
                if prot == 'std' or name == 'cubicasa_test':
                    run(model, epoch, name, prot, tta)


if __name__ == '__main__':
    main()
