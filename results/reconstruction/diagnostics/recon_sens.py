"""Reconstruction sensitivity (closing kernel, MIN_ROOM) + unmatched-room profile. Fold 0 per model + oracle."""
import json, os, sys
from multiprocessing import Pool
import cv2, numpy as np
sys.path.insert(0, '/workspaces/multi-unit-floorplan/kfold_patch')
import eval_reconstruction as R  # chdirs to repo root

KS = (3, 5, 7)
MINS = (50, 200, 500)
SRC = {'oracle': None, 'official': 'data/predictions/cubicasa/official_cubicasa5k',
       'cab1_v2m': 'data/predictions/cubicasa/test_kfold_cab1_EfficientNetV2M_20261014-122132',
       'cab2_v2m': 'data/predictions/cubicasa/test_kfold_cab2_EfficientNetV2M_20261014-120852',
       'cab1_b4': 'data/predictions/cubicasa/test_kfold_cab1_EfficientNetB4_20261014-140050',
       'vgg16': 'data/predictions/cubicasa/test_kfold_cubicasa5k_VGG16_20260908-072527'}


def rooms(lab, k, mn):
    sep = np.isin(lab, R.SEPARATORS).astype(np.uint8)
    sep = cv2.morphologyEx(sep, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats((1 - sep).astype(np.uint8), connectivity=4)
    h, w = lab.shape
    return [cc == i for i in range(1, n) if not (st[i, 4] < mn or st[i, 0] == 0 or st[i, 1] == 0
            or st[i, 0] + st[i, 2] >= w or st[i, 1] + st[i, 3] >= h)]


def plan(a):
    lab, gt, d = a
    full = cv2.imread(os.path.join(d, 'F1_scaled.png'), cv2.IMREAD_GRAYSCALE).shape
    G = R.svg_rooms(d, full, gt.shape)
    out = {'gt': len(G)}
    for k in KS:
        for mn in MINS:
            P = rooms(lab, k, mn)
            m, _ = R.match_rooms(P, G)
            out[f'{k}_{mn}'] = (len(P), m)
    # unmatched profile at default setting: sizes of unmatched preds, and whether they lie inside a GT room
    P = rooms(lab, 3, 50)
    if P and G:
        inter = np.array([[np.logical_and(p, g).sum() for g in G] for p in P], float)
        ap = np.array([p.sum() for p in P]); ag = np.array([g.sum() for g in G])
        iou = inter / (ap[:, None] + ag[None] - inter)
        r, c = R.linear_sum_assignment(-iou)
        matched = set(r[iou[r, c] >= 0.5])
        um = [i for i in range(len(P)) if i not in matched]
        cover = inter.max(1) / ap  # fraction of pred inside its best GT room
        out['um_area'] = ap[um].tolist(); out['um_inside'] = cover[um].tolist()
        # GT rooms split: a GT room overlapped >=20% of its area by >=2 preds each mostly inside it
        frag = ((inter / ag[None] >= 0.1) & (inter / ap[:, None] >= 0.8)).sum(0)
        out['gt_split'] = int((frag >= 2).sum())
    else:
        out['um_area'] = []; out['um_inside'] = []; out['gt_split'] = 0
    return out


def main():
    z = np.load(R.CACHE); cache = {k: z[k] for k in z.files if k.endswith('_gt')}
    dirs = R.plan_dirs(); res = {}
    with Pool(64) as pool:
        for name, src in SRC.items():
            preds = None
            if src:
                f = f'{src}/fold0.npz' if os.path.exists(f'{src}/fold0.npz') else sorted(
                    __import__('glob').glob(f'{src}/*.npz'))[0]
                preds = np.load(f)
            jobs = [(cache[f'{p}_gt'] if preds is None else preds[p], cache[f'{p}_gt'], d) for p, d in dirs.items()]
            rs = pool.map(plan, jobs, chunksize=4)
            gt = sum(r['gt'] for r in rs); row = {}
            for k in KS:
                for mn in MINS:
                    np_ = sum(r[f'{k}_{mn}'][0] for r in rs); m = sum(r[f'{k}_{mn}'][1] for r in rs)
                    p, rc = m / max(np_, 1), m / gt
                    row[f'k{k}_min{mn}'] = dict(prec=p, rec=rc, f1=2 * p * rc / max(p + rc, 1e-9), n_pred=np_)
            ua = np.concatenate([r['um_area'] for r in rs]) if any(r['um_area'] for r in rs) else np.zeros(0)
            ui = np.concatenate([r['um_inside'] for r in rs]) if len(ua) else np.zeros(0)
            row['unmatched'] = dict(n=int(len(ua)), median_area=float(np.median(ua)) if len(ua) else 0,
                                    frac_lt200=float((ua < 200).mean()) if len(ua) else 0,
                                    frac_inside_gt_room=float((ui >= 0.8).mean()) if len(ua) else 0)
            row['gt_rooms_split'] = sum(r['gt_split'] for r in rs); row['gt_rooms'] = gt
            res[name] = row
            print(name, {k: round(v['f1'] * 100, 1) for k, v in row.items() if k.startswith('k')},
                  row['unmatched'], 'split', row['gt_rooms_split'], flush=True)
    json.dump(res, open('results/reconstruction/diagnostics/recon_sens.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
