# Loss ablation, second seed (2026-12): L3 = the champion config (focal + heatmap + AAF + AWL) retrained with an
# explicit seed, so L1 vs L3 is compared within one training run instead of against the older champion folds.
_base_ = ['../eval_cab2_hpo_v2m.py']
exp_name = 'lossabl_cab2_full_s2_v2m'
seed = 2
