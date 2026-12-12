import faulthandler, sys, os, time
faulthandler.dump_traceback_later(180, repeat=False, exit=True)
sys.path.insert(0, 'kfold_patch'); os.environ['LIMIT'] = os.environ.get('LIM', '2'); os.environ['BOUNDARY_WORKERS'] = '2'
import tiled_inference as T; T.TILE_BATCH[('zeng', 'VGG16')] = int(os.environ.get('TB', 1))
import eval_cubicasa_fullres as E
E.OUT = '/tmp/claude-0/-workspaces-multi-unit-floorplan/00d845b0-531f-4f4c-a359-1577e2920bd0/scratchpad/zeng_out'
sys.argv = ['x', 'test_kfold_zeng_VGG16_20260908-071630', '--folds', '0', '--pred-dir', '/tmp/claude-0/-workspaces-multi-unit-floorplan/00d845b0-531f-4f4c-a359-1577e2920bd0/scratchpad/zeng_pred']
t = time.time(); E.main(); print('DONE', round(time.time() - t, 1))
