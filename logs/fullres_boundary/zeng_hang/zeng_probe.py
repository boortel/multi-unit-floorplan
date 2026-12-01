import os, time, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, 'kfold_patch'); sys.path.insert(0, '.')
import numpy as np, tensorflow as tf
import segmentation_models as sm; sm.set_framework('tf.keras')
t = time.time(); m = tf.keras.models.load_model('models/zeng_zeng_eval_cubicasa_vgg16__cubicasa5k_20260731-135429/0', compile=False)
print('load', round(time.time() - t, 1), type(m).__name__, flush=True)
for shape in [(768, 768), (512, 768), (768, 640)]:
    t = time.time(); y = m(tf.zeros((1,) + shape + (3,)), training=False)
    print('eager call', shape, round(time.time() - t, 1), flush=True)
f = tf.function(lambda x: m(x, training=False), reduce_retracing=True)
for shape in [(768, 768), (512, 768), (768, 640)]:
    t = time.time(); y = f(tf.zeros((1,) + shape + (3,)))
    print('tf.function', shape, round(time.time() - t, 1), flush=True)
from tiled_inference import predict_tiled
import cv2
p = open('data/annotations/cubicasa5k/cubicasa5k_test.txt').readline().split('\t')
img = cv2.imread(os.path.join('data', p[0])).astype(np.float32); print('plan', p[0], img.shape, flush=True)
class Norm:
    def __init__(s, m): s.m = m
    def __call__(s, x, training=False): return s.m(x / 255., training=training)
for b in (1, 8):
    t = time.time(); pt = predict_tiled(Norm(m), img, agg=np.eye(6, dtype=np.float32), batch=b)
    print('tiled batch', b, round(time.time() - t, 1), pt.shape, flush=True)
