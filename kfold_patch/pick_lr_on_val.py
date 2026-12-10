"""
Pick the fine-tuning LR on validation for one dataset x model x backbone (results/lossscale/<ds>/lr<lr>/).
Criterion: mean over the given splits of the best val mean IoU (history['val_miou'], foreground classes).
Only LRs with a result for every given split compete. Prints the LR string (e.g. 1e-4); exit 1 if none.

Usage: python kfold_patch/pick_lr_on_val.py mlstruct cab1 EfficientNetV2M --splits 0
"""
import argparse
import glob
import json
import os
import sys

ROOT = 'results/lossscale'


def val_scores(ds, model, backbone, splits, root=ROOT):
    """{lr: mean best val mIoU} over LRs that have every split."""
    out = {}
    for d in sorted(glob.glob(f'{root}/{ds}/lr*')):
        best = {}
        for p in glob.glob(f'{d}/*.json'):
            r = json.load(open(p))
            if r['model'] == model and r['backbone'] == backbone and r['split'] in splits:
                best[r['split']] = max(r['history']['val_miou'])
        if set(best) == set(splits):
            out[os.path.basename(d)[2:]] = sum(best.values()) / len(best)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset'), ap.add_argument('model'), ap.add_argument('backbone')
    ap.add_argument('--splits', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    s = val_scores(a.dataset, a.model, a.backbone, a.splits)
    if not s:
        sys.exit(1)
    print(max(s, key=s.get))


if __name__ == '__main__':
    main()
