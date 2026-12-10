# R2V (Raster-to-Vector, Liu et al. ICCV 2017) — image list for the LIFULL HOME'S data

Tracked copy of `data/r2v/README.md` (`data/` is git-ignored). Paths below are relative to `data/r2v/`.

Prepared 2026-12-10. The images belong to the LIFULL HOME'S dataset (NII-IDR licence) and are not redistributed
by the authors; only the vector annotations are public.

- `data/r2v/r2v_lifull_images.txt` (1,279 lines, tracked copy in `docs/r2v_lifull_images.txt`): relative path of every
  image that has an R2V annotation, `<2 hex>/<2 hex>/<28 hex>/<NNNN>.jpg`. The first three parts are the 32-hex
  property ID split as in the LIFULL archive; `NNNN` is the floor-plan image number of that property
  (0001: 691, 0002: 423, 0003: 89, 0004: 74, 0007: 1, 0018: 1). One annotated image per property.
  The path layout mirrors `annotations/` and is assumed to match the LIFULL archive; check a few files after copying.
- `annotations/`: the vector annotations from github.com/art-programmer/FloorplanTransformation
  (`data/floorplan_representation`, commit 929e7a3, 2019-06-28). Rows: x_min y_min x_max y_max category dump dump;
  walls / doors are line segments, icons are boxes, rooms are a point region inside the room (see that repo's README).
- `splits_deepfloorplan/`: DeepFloorplan's R2V lists (github.com/zlzeng/DeepFloorplan `dataset/`, commit 819db23):
  679 train / 100 test. They refer to **renumbered** files (`jp/train/<n>_input.jpg` + `_wall/_close/_rooms/
  _close_wall.png`) from DeepFloorplan's own download, with no mapping back to LIFULL IDs.

Split caveat: Liu et al.'s train / val / test lists (`train.txt` etc., expected by their Lua loader) were never
published. Papers report 715 / 100 (OGA, DLAK, Knechtel: 815 plans) or 870 plans; DeepFloorplan used 679 / 100.
1,279 > 870, so the public annotation set is larger than any published split. To compare with DeepFloorplan-family
numbers the DeepFloorplan test set (100 renumbered images) is the practical choice; otherwise define our own
5-fold CV over the 1,279 images, as for CVC-FP / WAFFLE / MLSTRUCT-FP.

Expected location for the images: `data/r2v/images/<same relative path>.jpg`.
