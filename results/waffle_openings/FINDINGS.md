# WAFFLE openings: why IoU stays at 40–46 (2026-12-11)

Numbers: [`SUMMARY.md`](SUMMARY.md) (`kfold_patch/diagnose_waffle_openings.py`, the four "unfrozen, fixed" models,
`results/lossscale/waffle/lr1e-4/`, every plan scored once by its test split; it reproduces the reported openings
IoU 40.2 / 45.7 / 40.6 / 40.8 exactly). Examples: [`examples/`](examples/) (image | label: walls grey, doors blue,
windows yellow | CAB1 V2M prediction: correct-ish openings blue, false openings red; `kfold_patch/waffle_openings_overlay.py`).
Label statistics come from a one-off check of `data/waffle/benchmark/segmented_descrete_pngs`.

## Short answer

Mostly **the labels, not the model**. WAFFLE marks openings with no consistent convention, so a large part of the
"error" is the model following one convention while a plan's label follows another. Plain boundary noise is a minor
part, and walls vs. openings confusion is a smaller one still.

## Evidence

1. **The labels are clean pixel-wise but sparse and concentrated.** No anti-aliased or unknown colours (0.00% of
   pixels); openings are 0.49% of a plan's pixels (median); most labelled openings are about 11 px thick at the
   model resolution, so the ≤ 812 px downscale does not erase them. But **23 of 109 plans have no labelled opening**
   and 10 plans hold 43% of all opening pixels.
2. **Errors are about detection, not exact boundaries.** Accepting ±2 px raises IoU only by about 8–9 points
   (e.g. CAB1 V2M 45.7 → 54.8). Only 15–17% of missed pixels lie next to a predicted opening.
3. **Not walls vs. openings confusion.** About 80% of missed opening pixels are predicted as bg (not wall), and
   80–84% of false opening pixels are bg in the label. Only 5–9% of door or window pixels are predicted as wall.
4. **Instances:** about 60% of labelled doors and 49–57% of windows are found (≥ 50% of their pixels), and only
   about half the predicted opening components touch a labelled opening.
5. **Errors are concentrated in a few plans:** the 10 worst plans hold 36% of all FP + FN; one plan
   (Georgian_Church_Parekhia) alone holds 9.6%. The median IoU per plan is 28.0 (pooled 41.7). Without the 10 worst
   plans the pooled IoU is 46.0; without the 20 worst it is 48.6.
6. **The worst plans show inconsistent conventions** (see `examples/`):
   - *Georgian_Church_Parekhia*: whole annexes and apses (large solid regions) are labelled as windows. This is a
     label error, and it alone costs 9.6% of all errors.
   - *Embrasures / loopholes:* in *Device_fort_plans_Camber* the splayed gun ports are labelled as windows; in
     *Device_fort_plans_Calshot* the same kind of gaps are left unlabelled. Their walls are drawn without the gaps,
     and the model's openings there count as false. The model misses most Camber ports: that plan has
     colour-filled walls, which it also struggles with as walls.
   - *Window recesses:* in *GrundrissKircheWeldagroß* and *Akori_church_plan* only a thin strip at the outer wall
     face is labelled as the window. The recess behind it is labelled bg, while the model marks the whole recess.
     Most of these pixels count as false openings "on bg".
   - Unlabelled wall gaps (*Grundriss_Burg_Haneck*) produce further false openings that may well be real.
7. Without the three clearly inconsistent plans (Georgian_Church_Parekhia, Calshot, Camber), openings IoU is 42.3 /
   48.4 / 43.0 / 44.7 (CAB1 B4 / CAB1 V2M / CAB2 B4 / CAB2 V2M), i.e. +2 to +4. This is shown only to measure how
   large the effect is: the reported numbers keep all 109 plans.

## Gap-aware score (2026-12-12)

[`GAP_AWARE.md`](GAP_AWARE.md), `kfold_patch/waffle_gap_aware.py` (CPU, re-scores the saved predictions). An opening
site ("gap") is a connected piece of labelled or predicted opening within T px of a labelled wall, with label and
prediction pieces that touch merged. Where a site is both labelled and predicted, its extent is forgiven; missed sites,
false sites and everything away from the walls are scored as before.

| Model | plain IoU | gap-aware IoU, T = 8 | T = 16 | site recall (T = 8) | site precision (T = 8) | site F1 (T = 8) |
|---|---|---|---|---|---|---|
| CAB1 B4 | 40.2 | 53.1 | 60.4 | 70.5 | 64.3 | 67.2 |
| CAB1 V2M | 45.7 | **58.0** | **65.0** | 71.1 | **69.7** | **70.4** |
| CAB2 B4 | 40.6 | 54.2 | 62.3 | **74.3** | 62.3 | 67.7 |
| CAB2 V2M | 40.8 | 53.6 | 61.5 | 73.6 | 61.1 | 66.8 |

- Forgiving the extent is worth **+13 IoU at T = 8** (half a wall) and **+20 at T = 16** (one wall). The ranking is
  unchanged, and CAB1 V2M stays about 4 points ahead.
- Presence is the harder limit: about 70–74% of labelled opening sites are found, and 61–70% of predicted sites
  are labelled. Site F1 is 67–70 for every T from 4 to 16, so this number does not depend on the choice of T.
- Some error remains by construction: unlabelled wall breaches (e.g. Calshot's loopholes, drawn as solid wall in the
  label: 0.0 → 0.0) and labels the models miss entirely.
- Caveat: the pixel score rewards over-predicting along walls (merged sites). Our models predict about as many sites
  as are labelled (1,124–1,326 vs. 1,100 at T = 8), so this does not drive the numbers here, but site F1 is the
  robust figure to quote.

**Compared with the earlier corrections** (openings IoU, gain over plain in brackets):

| Model | plain | drop 3 mislabelled plans | ±2 px tolerance | first gap attempt (wall closing, k = 10) | gap-aware T = 8 | gap-aware T = 16 |
|---|---|---|---|---|---|---|
| CAB1 B4 | 40.2 | 42.3 (+2.1) | 48.6 (+8.4) | 42.2 (+2.0) | **53.1 (+12.9)** | **60.4 (+20.2)** |
| CAB1 V2M | 45.7 | 48.4 (+2.7) | 54.8 (+9.1) | 48.3 (+2.6) | **58.0 (+12.3)** | **65.0 (+19.3)** |
| CAB2 B4 | 40.6 | 43.0 (+2.4) | 49.4 (+8.8) | 42.9 (+2.3) | **54.2 (+13.6)** | **62.3 (+21.7)** |
| CAB2 V2M | 40.8 | 44.7 (+3.9) | 49.6 (+8.8) | 43.0 (+2.2) | **53.6 (+12.8)** | **61.5 (+20.7)** |

- The ±2 px tolerance forgives only thin borders; the gap-aware score also forgives the strip-vs-recess difference
  and recovers about 1.5× (T = 8) to 2.3× (T = 16) as much, keeping all 109 plans (unlike dropping plans).
- The first gap attempt (`close(wall, disk(k)) − wall`) saw only 6–36% of the labelled opening pixels, because door
  breaches are often wider than 2k and window strips sit on the outer wall face; it was replaced (see the script's docstring).
- Only the gap-aware approach also gives a detection score (site P / R / F1) that does not depend on the annotator's
  extent convention.

**How to use it:** as a diagnostic, not a headline metric. It has no published counterpart on WAFFLE, so the result
tables keep plain pixel IoU. When quoting it, give site F1 (robust) and the gap-aware IoU at T = 8 (conservative),
and name T. It also credits labels next to walls that are themselves wrong (Georgian_Church_Parekhia 31.8 → 54.4
for CAB1 B4), and it cannot fix breaches the label draws as solid wall.

## Consequences

- The WAFFLE openings IoU is capped well below CVC-FP / R3D levels by the annotation. More training or a bigger
  model is unlikely to fix it; the CAB1 V2M gain (+5) is the only clear model effect.
- With 109 plans and these conventions, openings differences under about 5 IoU between models are not meaningful.
- Done 2026-12-12: the gap-aware score (above). Possible follow-ups (not done): re-labelling the handful of inconsistent plans (deviates from the benchmark); reporting
  instance-level detection next to pixel IoU.
