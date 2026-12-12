"""Overlays for results/waffle_openings/examples: image | label (walls grey, doors blue, windows yellow) | CAB1 V2M
prediction (openings blue, false openings red). Usage: python kfold_patch/waffle_openings_overlay.py <out_dir> <stem>..."""
import sys, numpy as np, cv2
sys.path.insert(0, 'kfold_patch')
import create_cross_tfrecords as C
ROOT = 'data/waffle/benchmark'
P = np.load('results/waffle_openings/predictions/cab1_EfficientNetV2M.npz')
out = sys.argv[1]
for stem in sys.argv[2:]:
    img, m = C.waffle_loader(f'{ROOT}/pngs/{stem}.png', f'{ROOT}/segmented_descrete_pngs/{stem}_seg_colors.png', C.WAFFLE_COLORS5)()
    img, m = C.scale(img, m)
    pr = P[stem]; h, w = pr.shape
    img = cv2.resize(img, (w, h)); m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    def paint(lbl, door, win):
        v = (img * 0.45 + 140).astype(np.uint8)
        v[lbl == 1] = (90, 90, 90)
        v[door] = (255, 0, 0); v[win] = (0, 200, 255)
        return v
    gt = paint(np.where(m == 1, 1, 0), m == 2, m == 3)
    pv = paint(np.where(pr == 1, 1, 0), pr == 2, np.zeros_like(pr, bool))
    pv[(pr == 2) & ~((m == 2) | (m == 3))] = (0, 0, 255)  # false openings red
    sep = np.full((h, 6, 3), 255, np.uint8)
    cv2.imwrite(f'{out}/{stem[:40]}.png', np.hstack([img, sep, gt, sep, pv]))
