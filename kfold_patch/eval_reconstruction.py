"""
Reconstruction-level evaluation of CubiCasa5k test predictions (CPU only; predictions saved by
eval_cubicasa_fullres.py --save-pred, or by eval_official_cubicasa5k.py --save-pred).

All at the scoring resolution of the reported numbers (<= 812 px, data/eval_cache/cubicasa_test.npz).

1. Room recovery. A room = a 4-connected free-space region enclosed by the predicted separators (walls, railings,
   doors, windows); separators are closed with a 3x3 kernel, regions touching the image border (exterior) and
   regions < MIN_ROOM px are dropped. Ground truth = the room polygons of model.svg ("Space <type>", excluding
   Outdoor), drawn at the same resolution. Matching at IoU >= 0.5 (one-to-one by construction) -> room precision,
   recall, F1 and the mean IoU of matched rooms. The same extraction on the *ground-truth* label map gives the
   oracle row: the ceiling of this simple procedure (open-plan rooms without walls cannot be separated).
2. Wall-graph nodes. Skeleton of the wall mask; nodes = junctions (>= 3 skeleton neighbours) and end points
   (1 neighbour), clustered within 2 px. Predicted and ground-truth nodes (from the ground-truth wall mask,
   same procedure) matched one-to-one within TOL px -> node precision / recall / F1.

Usage:
    python kfold_patch/eval_reconstruction.py data/predictions/cubicasa/<run>  [more dirs]   (also 'oracle')
    --close K --min-room N: post-processing sensitivity (default 3 / 50); non-default settings write to
    results/reconstruction/close<K>_min<N>/.
Output: results/reconstruction/<run>.json (per fold sums) .
"""
import argparse
import glob
import json
import os
import sys
import xml.etree.ElementTree as ET
from multiprocessing import Pool

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from skimage.morphology import skeletonize

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_ROOT)
LIST = 'data/annotations/cubicasa5k/cubicasa5k_test.txt'
CACHE = 'data/eval_cache/cubicasa_test.npz'
OUT = 'results/reconstruction'
SEPARATORS = (1, 2, 3, 4)  # walls, railings, doors, windows
MIN_ROOM = 50
IOU_THR = 0.5
TOLS = (5, 10)
_KC = np.ones((3, 3), np.uint8)  # separator closing kernel (--close)
SVG = '{http://www.w3.org/2000/svg}'


def svg_rooms(plan_dir, full_hw, hw):
    sy, sx = hw[0] / full_hw[0], hw[1] / full_hw[1]
    rooms = []
    for g in ET.parse(os.path.join(plan_dir, 'model.svg')).getroot().iter(f'{SVG}g'):
        cls = g.attrib.get('class', '')
        if not cls.startswith('Space ') or 'Outdoor' in cls:
            continue
        poly = g.find(f'{SVG}polygon')
        if poly is None:
            continue
        pts = [tuple(map(float, p.split(','))) for p in poly.attrib['points'].split() if ',' in p]
        if len(pts) < 3:
            continue
        m = np.zeros(hw, np.uint8)
        cv2.fillPoly(m, [np.round(np.array(pts) * [sx, sy]).astype(np.int32)], 1)
        if m.any():
            rooms.append(m.astype(bool))
    return rooms


def pred_rooms(lab):
    sep = np.isin(lab, SEPARATORS).astype(np.uint8)
    sep = cv2.morphologyEx(sep, cv2.MORPH_CLOSE, _KC)
    n, cc, stats, _ = cv2.connectedComponentsWithStats((1 - sep).astype(np.uint8), connectivity=4)
    h, w = lab.shape
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < MIN_ROOM or x == 0 or y == 0 or x + bw >= w or y + bh >= h:
            continue
        out.append(cc == i)
    return out


def match_rooms(P, G):
    if not P or not G:
        return 0, []
    inter = np.array([[np.logical_and(p, g).sum() for g in G] for p in P], np.float64)
    ap, ag = np.array([p.sum() for p in P]), np.array([g.sum() for g in G])
    iou = inter / (ap[:, None] + ag[None] - inter)
    r, c = linear_sum_assignment(-iou)
    ok = iou[r, c] >= IOU_THR
    return int(ok.sum()), iou[r, c][ok].tolist()


def nodes(wall):
    if not wall.any():
        return np.zeros((0, 2))
    sk = skeletonize(wall).astype(np.uint8)
    nb = cv2.filter2D(sk, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT) - sk
    cand = ((sk == 1) & ((nb >= 3) | (nb == 1))).astype(np.uint8)
    cand = cv2.dilate(cand, np.ones((5, 5), np.uint8))  # cluster within 2 px
    n, _, _, cen = cv2.connectedComponentsWithStats(cand, connectivity=8)
    return cen[1:]


def match_nodes(p, g, tol):
    if len(p) == 0 or len(g) == 0:
        return 0
    d = cdist(p, g)
    r, c = linear_sum_assignment(d)
    return int((d[r, c] <= tol).sum())


def plan_dirs():
    out = {}
    for line in open(LIST).read().splitlines():
        p = line.split('\t')[0]
        out[p.split('/')[2]] = os.path.join('data', os.path.dirname(p))
    return out


def score_plan(args):
    pid, lab, gt, plan_dir = args
    full_hw = cv2.imread(os.path.join(plan_dir, 'F1_scaled.png'), cv2.IMREAD_GRAYSCALE).shape
    G = svg_rooms(plan_dir, full_hw, gt.shape)
    P = pred_rooms(lab)
    m, ious = match_rooms(P, G)
    pn, gn = nodes(lab == 1), nodes(gt == 1)
    r = {'rooms_pred': len(P), 'rooms_gt': len(G), 'rooms_matched': m, 'rooms_iou_sum': float(sum(ious)),
         'nodes_pred': len(pn), 'nodes_gt': len(gn)}
    for t in TOLS:
        r[f'nodes_matched_{t}'] = match_nodes(pn, gn, t)
    return r


def summarize(s):
    out = {}
    p = s['rooms_matched'] / max(s['rooms_pred'], 1)
    rc = s['rooms_matched'] / max(s['rooms_gt'], 1)
    out.update(room_prec=p, room_rec=rc, room_f1=2 * p * rc / max(p + rc, 1e-12),
               room_miou_matched=s['rooms_iou_sum'] / max(s['rooms_matched'], 1))
    for t in TOLS:
        p = s[f'nodes_matched_{t}'] / max(s['nodes_pred'], 1)
        rc = s[f'nodes_matched_{t}'] / max(s['nodes_gt'], 1)
        out[f'node{t}_prec'], out[f'node{t}_rec'], out[f'node{t}_f1'] = p, rc, 2 * p * rc / max(p + rc, 1e-12)
    return out


def run(src, pool, cache, dirs):
    name = 'oracle_gt' if src == 'oracle' else os.path.basename(src.rstrip('/'))
    out = f'{OUT}/{name}.json'
    files = [None] if src == 'oracle' else sorted(glob.glob(f'{src}/fold*.npz'))
    res = {'source': src, 'close': int(_KC.shape[0]), 'min_room': MIN_ROOM, 'folds': {}}
    for f in files:
        preds = None if f is None else np.load(f)
        jobs = [(pid, cache[f'{pid}_gt'] if preds is None else preds[pid], cache[f'{pid}_gt'], d)
                for pid, d in dirs.items()]
        tot = {}
        for r in pool.imap_unordered(score_plan, jobs, chunksize=4):
            for k, v in r.items():
                tot[k] = tot.get(k, 0) + v
        key = 'gt' if f is None else os.path.basename(f)[:-4]
        res['folds'][key] = {'sums': tot, 'metrics': summarize(tot)}
        print(name, key, {k: round(v, 3) for k, v in summarize(tot).items()}, flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(out, 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sources', nargs='+', help="prediction dirs, or 'oracle'")
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--close', type=int, default=3)
    ap.add_argument('--min-room', type=int, default=50)
    args = ap.parse_args()
    global _KC, MIN_ROOM, OUT  # set before the pool forks
    _KC, MIN_ROOM = np.ones((args.close, args.close), np.uint8), args.min_room
    if (args.close, args.min_room) != (3, 50):
        OUT = f'{OUT}/close{args.close}_min{args.min_room}'
    z = np.load(CACHE)
    cache = {k: z[k] for k in z.files if k.endswith('_gt')}
    dirs = plan_dirs()
    with Pool(args.workers) as pool:
        for s in args.sources:
            run(s, pool, cache, dirs)


if __name__ == '__main__':
    main()
