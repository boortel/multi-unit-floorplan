"""
Error analysis of the WAFFLE openings class (COMPARISON_paper_sota.md §7b item 4: openings IoU 40-46 after
fine-tuning, no diagnosis yet). Inference only: every given fine-tuning run (finetune_cross_dataset.py result JSON,
WAFFLE) is evaluated on its own test split, so 5 splits of one model cover all 109 plans once.

Per plan and per model it records, for the openings class (doors + windows merged, as in training):
  * pixel TP / FP / FN, and where the errors go: missed opening pixels predicted as wall or as bg, false opening
    pixels that are wall or bg in the label;
  * boundary tolerance: FP within R px of a labelled opening and FN within R px of a predicted opening
    (localisation errors) vs. the rest (detection errors), and the tolerant IoU that counts the former as correct;
  * instances: labelled opening components (8-connected; door / window from the 5-class mask) that are found
    (>= HIT of their pixels predicted as opening) and predicted components that hit a labelled opening;
  * false openings in plans with no labelled opening at all.
Writes results/waffle_openings/{per_image.csv, SUMMARY.md} and predictions/<model>.npz (argmax maps, for overlays).

Usage:
    CUDA_VISIBLE_DEVICES=0 python kfold_patch/diagnose_waffle_openings.py results/lossscale/waffle/lr1e-4/*.json
"""
import argparse
import collections
import csv
import glob
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_ROOT)
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import tune_threshold as T  # noqa: E402  (loads TF, segmentation_models, finetune_cross_dataset)
import create_cross_tfrecords as C  # noqa: E402
from tune_threshold import F, sm, tf  # noqa: E402

OUT = 'results/waffle_openings'
R = 2  # px at the model resolution
HIT = 0.5
ROOT = 'data/waffle/benchmark'


def stems():
    s = [os.path.splitext(os.path.basename(p))[0] for p in sorted(glob.glob(f'{ROOT}/pngs/*.png'))]
    return [x for x in s if x not in C.WAFFLE_SKIP]


def mask5(stem, hw):
    """5-class mask (0 bg, 1 wall, 2 door, 3 window, 4 interior) through the same resampling as the training data."""
    img, m = C.waffle_loader(f'{ROOT}/pngs/{stem}.png', f'{ROOT}/segmented_descrete_pngs/{stem}_seg_colors.png',
                             C.WAFFLE_COLORS5)()
    _, m = C.scale(img, m)
    return tf.image.resize(m[..., None], hw, method='nearest')[..., 0].numpy()


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def analyse(pred, gt3, gt5):
    o_t, o_p = gt3 == 2, pred == 2
    tp = int((o_t & o_p).sum())
    fn, fp = o_t & ~o_p, o_p & ~o_t
    near_t = cv2.dilate(o_t.astype(np.uint8), disk(R)).astype(bool)
    near_p = cv2.dilate(o_p.astype(np.uint8), disk(R)).astype(bool)
    d = dict(gt_px=int(o_t.sum()), pred_px=int(o_p.sum()), tp=tp, fp=int(fp.sum()), fn=int(fn.sum()),
             fn_as_wall=int((fn & (pred == 1)).sum()), fn_as_bg=int((fn & (pred == 0)).sum()),
             fp_on_wall=int((fp & (gt3 == 1)).sum()), fp_on_bg=int((fp & (gt3 == 0)).sum()),
             fp_near=int((fp & near_t).sum()), fn_near=int((fn & near_p).sum()))
    for name, cls in (('door', 2), ('win', 3)):
        n, lab = cv2.connectedComponents((gt5 == cls).astype(np.uint8), connectivity=8)
        cov = np.bincount(lab[o_p].ravel(), minlength=n)[1:] / np.maximum(np.bincount(lab.ravel(), minlength=n)[1:], 1)
        d[f'{name}_n'], d[f'{name}_hit'] = n - 1, int((cov >= HIT).sum())
        d[f'{name}_px'] = int((gt5 == cls).sum())
        d[f'{name}_tp'] = int(((gt5 == cls) & o_p).sum())
        d[f'{name}_fn_as_wall'] = int(((gt5 == cls) & (pred == 1)).sum())
    n, lab = cv2.connectedComponents(o_p.astype(np.uint8), connectivity=8)
    hit = np.bincount(lab[near_t].ravel(), minlength=n)[1:] > 0
    d['pred_n'], d['pred_hit'] = n - 1, int(hit.sum())
    return d


def run_model(files, names):
    rows, preds = [], {}
    for f in sorted(files):
        r = json.load(open(f))
        model = T.build_model(r)
        _, idx = F.split_indices('waffle', r['split'])['test']
        for i, (prob, gt3) in zip(idx, T.iterate(model, r, 'test')):
            pred = prob.argmax(-1).astype(np.uint8)
            gt5 = mask5(names[i], gt3.shape)
            agree = np.mean(np.select([gt5 == 1, (gt5 == 2) | (gt5 == 3)], [1, 2], 0) == gt3)
            assert agree > 0.999, (names[i], agree)
            preds[names[i]] = pred
            rows.append(dict(model=f"{r['model']}_{r['backbone']}", split=r['split'], stem=names[i],
                             h=gt3.shape[0], w=gt3.shape[1], **analyse(pred, gt3, gt5)))
        tf.keras.backend.clear_session()
    return rows, preds


def pct(a, b):
    return 100. * a / max(b, 1)


def summarise(rows):
    by_model = collections.defaultdict(list)
    for r in rows:
        by_model[r['model']].append(r)
    L = ['# WAFFLE openings: error analysis of the fine-tuned models', '',
         f'Generated by `kfold_patch/diagnose_waffle_openings.py` from the "unfrozen, fixed" runs '
         f'(`results/lossscale/waffle/lr1e-4/`), each plan scored once by the split that tests it, at the model '
         f'resolution (longest side ≤ 812 px, floored to a multiple of 64). Pooled over the 109 plans. Openings = '
         f'doors + windows. Tolerance R = {R} px; an instance is found if ≥ {int(HIT * 100)}% of its pixels are '
         f'predicted as opening; a predicted component is "on a label" if it touches a labelled opening (within R).', '']
    L += ['## Pixel errors', '',
          '| Model | IoU | P | R | IoU (± R px) | FN → wall | FN → bg | FN near pred | FP on wall | FP on bg | FP near label | FP in plans w/o labelled openings |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for m, rs in sorted(by_model.items()):
        s = {k: sum(r[k] for r in rs) for k in rs[0] if isinstance(rs[0][k], int)}
        fp_empty = sum(r['fp'] for r in rs if r['gt_px'] == 0)
        tol = (s['tp'] + s['fp_near'] + s['fn_near']) / max(s['tp'] + s['fp'] + s['fn'], 1)
        L.append(f"| {m} | {pct(s['tp'], s['tp'] + s['fp'] + s['fn']):.1f} | {pct(s['tp'], s['pred_px']):.1f} | "
                 f"{pct(s['tp'], s['gt_px']):.1f} | {100 * tol:.1f} | {pct(s['fn_as_wall'], s['fn']):.0f}% | "
                 f"{pct(s['fn_as_bg'], s['fn']):.0f}% | {pct(s['fn_near'], s['fn']):.0f}% | "
                 f"{pct(s['fp_on_wall'], s['fp']):.0f}% | {pct(s['fp_on_bg'], s['fp']):.0f}% | "
                 f"{pct(s['fp_near'], s['fp']):.0f}% | {pct(fp_empty, s['fp']):.0f}% |")
    L += ['', 'FN / FP columns are shares of all missed / all false opening pixels.', '',
          '## Doors vs. windows, and instances', '',
          '| Model | Door px recall | Door px → wall | Doors found | Window px recall | Window px → wall | Windows found | Pred. components on a label |',
          '|---|---|---|---|---|---|---|---|']
    for m, rs in sorted(by_model.items()):
        s = {k: sum(r[k] for r in rs) for k in rs[0] if isinstance(rs[0][k], int)}
        L.append(f"| {m} | {pct(s['door_tp'], s['door_px']):.1f} | {pct(s['door_fn_as_wall'], s['door_px']):.1f} | "
                 f"{s['door_hit']}/{s['door_n']} ({pct(s['door_hit'], s['door_n']):.0f}%) | "
                 f"{pct(s['win_tp'], s['win_px']):.1f} | {pct(s['win_fn_as_wall'], s['win_px']):.1f} | "
                 f"{s['win_hit']}/{s['win_n']} ({pct(s['win_hit'], s['win_n']):.0f}%) | "
                 f"{s['pred_hit']}/{s['pred_n']} ({pct(s['pred_hit'], s['pred_n']):.0f}%) |")
    # per-plan concentration (all models pooled)
    plan = collections.defaultdict(lambda: np.zeros(4))
    for r in rows:
        plan[r['stem']] += [r['tp'], r['fp'], r['fn'], r['gt_px']]
    tot = sum(plan.values())
    err = sorted(plan.items(), key=lambda kv: -(kv[1][1] + kv[1][2]))
    L += ['', '## Where the errors are (all models pooled)', '',
          f'Total FP + FN pixels: {int(tot[1] + tot[2])}. The 10 plans with most errors hold '
          f'{pct(sum(v[1] + v[2] for _, v in err[:10]), tot[1] + tot[2]):.0f}% of them.', '',
          '| Plan | labelled opening px (×4 models) | TP | FP | FN | IoU | share of all errors |', '|---|---|---|---|---|---|---|']
    for stem, v in err[:15]:
        L.append(f'| {stem} | {int(v[3])} | {int(v[0])} | {int(v[1])} | {int(v[2])} | {pct(v[0], v[0] + v[1] + v[2]):.1f} | '
                 f'{pct(v[1] + v[2], tot[1] + tot[2]):.1f}% |')
    ious = np.array([v[0] / (v[0] + v[1] + v[2]) for v in plan.values() if v[0] + v[1] + v[2] > 0])
    pooled = tot[0] / (tot[0] + tot[1] + tot[2])
    loo = []  # pooled IoU without the k worst plans
    for k in (0, 5, 10, 20):
        keep = [v for _, v in err[k:]]
        t = sum(keep)
        loo.append(f'{k}: {100 * t[0] / (t[0] + t[1] + t[2]):.1f}')
    L += ['', f'Pooled IoU {100 * pooled:.1f}; per-plan IoU median {100 * np.median(ious):.1f}. '
          f'Pooled IoU without the k worst plans (k: IoU): ' + ', '.join(loo) + '.', '']
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results', nargs='+', help='WAFFLE fine-tuning result JSONs (all 5 splits per model)')
    args = ap.parse_args()
    sm.set_framework('tf.keras')
    names = stems()
    assert len(names) == F.records('waffle')['all'][1]
    groups = collections.defaultdict(list)
    for f in args.results:
        r = json.load(open(f))
        assert r['dataset'] == 'waffle', f
        groups[f"{r['model']}_{r['backbone']}"].append(f)
    os.makedirs(f'{OUT}/predictions', exist_ok=True)
    rows = []
    for m, files in sorted(groups.items()):
        print(m, len(files), 'runs', flush=True)
        rs, preds = run_model(files, names)
        rows += rs
        np.savez_compressed(f'{OUT}/predictions/{m}.npz', **preds)
    with open(f'{OUT}/per_image.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    text = summarise(rows)
    open(f'{OUT}/SUMMARY.md', 'w').write(text)
    print(text)


if __name__ == '__main__':
    main()
