"""
Boundary-aware segmentation metrics, accumulated over images (pooled sums, like the pixel confusion matrices).

Per class c (one-vs-rest binary masks G = gt == c, P = pred == c):

- Boundary IoU (Cheng et al., CVPR 2021): G_d = pixels of G within distance d of G's contour (inner band),
  P_d likewise; BIoU = sum |G_d & P_d| / sum |G_d | P_d|. Two band widths: a fixed `d` in px (BIOU_PX) and
  Cheng's default d = 2% of the image diagonal ('diag2').
- Boundary F1 (BF score, Csurka et al. 2013) at tolerance t px: B_G / B_P = contour pixels (mask minus its
  3x3 erosion); precision = share of B_P within t of B_G, recall = share of B_G within t of B_P.
- clDice (Shit et al., CVPR 2021): S = skeleton; Tprec = |S_P & G| / |S_P|, Tsens = |S_G & P| / |S_G|,
  clDice = 2 Tprec Tsens / (Tprec + Tsens). Measures connectivity / topology of thin structures (walls).

Distances are in pixels of the image the masks are given at (state the scoring resolution with the numbers).
Only numpy + OpenCV + scikit-image, so it runs in the TF and the PyTorch environment alike.
"""
import cv2
import numpy as np
from skimage.morphology import skeletonize

BIOU_PX = (1, 3)
BF_TOL = (2, 5)
_K3 = np.ones((3, 3), np.uint8)


def _dist_inside(m):
    """Distance of every foreground pixel to the nearest background pixel (0 on background)."""
    return cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3)


def _dist_to(b):
    """Distance of every pixel to the nearest pixel of b (b: bool)."""
    if not b.any():
        return np.full(b.shape, np.inf, np.float32)
    return cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 3)


def _contour(m):
    return m & ~cv2.erode(m.astype(np.uint8), _K3, borderType=cv2.BORDER_CONSTANT, borderValue=1).astype(bool)


class BoundaryAcc:
    def __init__(self, classes, cldice=True):
        self.classes = list(classes)
        self.cldice = cldice
        self.s = {c: {} for c in self.classes}

    def _add(self, c, k, v):
        self.s[c][k] = self.s[c].get(k, 0) + int(v)

    def add(self, pred, gt, skip=(0,)):
        """pred, gt: (H, W) integer class maps. Classes in `skip` (default bg) are not scored."""
        diag = float(np.hypot(*gt.shape))
        for ci, c in enumerate(self.classes):
            if ci in skip:
                continue
            G, P = gt == ci, pred == ci
            if not G.any() and not P.any():
                continue
            dG, dP = _dist_inside(G), _dist_inside(P)
            for d in BIOU_PX + ('diag2',):
                dd = 0.02 * diag if d == 'diag2' else d
                Gd, Pd = G & (dG <= dd), P & (dP <= dd)
                self._add(c, f'biou{d}_i', (Gd & Pd).sum())
                self._add(c, f'biou{d}_u', (Gd | Pd).sum())
            bG, bP = _contour(G), _contour(P)
            tG, tP = _dist_to(bG), _dist_to(bP)
            self._add(c, 'bf_nP', bP.sum())
            self._add(c, 'bf_nG', bG.sum())
            for t in BF_TOL:
                self._add(c, f'bf{t}_hitP', (bP & (tG <= t)).sum())
                self._add(c, f'bf{t}_hitG', (bG & (tP <= t)).sum())
            if self.cldice:
                sG = skeletonize(G) if G.any() else G
                sP = skeletonize(P) if P.any() else P
                self._add(c, 'cl_sP', sP.sum())
                self._add(c, 'cl_sP_in_G', (sP & G).sum())
                self._add(c, 'cl_sG', sG.sum())
                self._add(c, 'cl_sG_in_P', (sG & P).sum())

    def merge(self, other):
        for c, d in other.s.items():
            for k, v in d.items():
                self._add(c, k, v)
        return self

    def sums(self):
        return self.s


def metrics_from_sums(s):
    """{class: raw sums} -> {class: {metric: value}} (fractions)."""
    out = {}
    for c, d in s.items():
        if not d:
            continue
        r = {}
        for k in [k[:-2] for k in d if k.startswith('biou') and k.endswith('_i')]:
            r[k] = d[k + '_i'] / max(d[k + '_u'], 1)
        for t in BF_TOL:
            p = d.get(f'bf{t}_hitP', 0) / max(d.get('bf_nP', 0), 1)
            rc = d.get(f'bf{t}_hitG', 0) / max(d.get('bf_nG', 0), 1)
            r[f'bf{t}_prec'], r[f'bf{t}_rec'] = p, rc
            r[f'bf{t}'] = 2 * p * rc / max(p + rc, 1e-12)
        if 'cl_sP' in d:
            tp = d['cl_sP_in_G'] / max(d['cl_sP'], 1)
            ts = d['cl_sG_in_P'] / max(d['cl_sG'], 1)
            r['cldice'] = 2 * tp * ts / max(tp + ts, 1e-12)
        out[c] = r
    return out


def _one(classes, cldice, pred, gt):
    a = BoundaryAcc(classes, cldice)
    a.add(pred, gt)
    return a.s


class PooledAcc(BoundaryAcc):
    """BoundaryAcc whose per-image work runs in a process pool (the metrics are CPU-bound, the GPU would wait).
    The pending work is collected by sums()."""

    def __init__(self, classes, pool, cldice=True):
        super().__init__(classes, cldice)
        self.pool, self.futs = pool, []

    def add(self, pred, gt, skip=(0,)):
        self.futs.append(self.pool.submit(_one, self.classes, self.cldice, pred, gt))
        if len(self.futs) > 64:  # bound memory: fold in finished work
            self._collect(block=False)

    def _collect(self, block=True):
        keep = []
        for f in self.futs:
            if block or f.done():
                for c, d in f.result().items():
                    for k, v in d.items():
                        self._add(c, k, v)
            else:
                keep.append(f)
        self.futs = keep

    def sums(self):
        self._collect()
        return self.s
