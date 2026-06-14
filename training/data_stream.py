"""
Streaming COCO loader. this reads images from disk on demand, in batches, during
training. Peak RAM stays ~1-2 GB regardless of dataset size.

Key idea: we only build a lightweight index up front -
    (image_path, bbox, label)
for every annotation (a few hundred MB of Python objects at most).
The actual pixel reading happens inside the tf.data pipeline, parallel
across CPU cores, prefetched onto the GPU.
"""
import json
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from config import IMG_SIZE, LABEL_MAP


def build_index(split_dir):
    """Return parallel arrays: paths (str), bboxes (int32 Nx4), labels (int32)."""
    split_dir = Path(split_dir)
    with open(split_dir / "_annotations.coco.json") as f:
        coco = json.load(f)
    image_map = {img["id"]: img for img in coco["images"]}

    paths, bboxes, labels = [], [], []
    for ann in coco["annotations"]:
        if ann["category_id"] not in LABEL_MAP:
            continue
        info = image_map[ann["image_id"]]
        x, y, w, h = (int(v) for v in ann["bbox"])
        if w <= 0 or h <= 0:
            continue
        paths.append(str(split_dir / info["file_name"]))
        bboxes.append([x, y, w, h])
        labels.append(LABEL_MAP[ann["category_id"]])

    return (np.array(paths),
            np.array(bboxes, dtype=np.int32),
            np.array(labels, dtype=np.int32))


# Small LRU cache so consecutive crops from the same parking-lot image
# don't re-decode the file every time. Bounded -> memory stays flat.
class _ImageCache:
    def __init__(self, maxsize=32):
        self.maxsize = maxsize
        self.store = OrderedDict()

    def get(self, path):
        if path in self.store:
            self.store.move_to_end(path)
            return self.store[path]
        img = cv2.imread(path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.store[path] = img
        if len(self.store) > self.maxsize:
            self.store.popitem(last=False)
        return img


def make_dataset(split_dir, batch_size, training, augment_fn=None,
                 shuffle_buffer=8192):
    """
    Build a tf.data.Dataset that streams crops from disk.

    augment_fn: optional callable(uint8 HxWx3) -> uint8 HxWx3, applied
                only when training=True. Runs in a py_function (CPU).
    """
    paths, bboxes, labels = build_index(split_dir)
    n = len(labels)
    cache = _ImageCache(maxsize=64)

    def _read_crop(path_b, bbox, label):
        path = path_b.numpy().decode()
        x, y, w, h = bbox.numpy()
        img = cache.get(path)
        if img is None:
            crop = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8)
        else:
            crop = img[y:y + h, x:x + w]
            if crop.size == 0:
                crop = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.uint8)
            else:
                crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE))
        if training and augment_fn is not None:
            crop = augment_fn(crop)
        return crop.astype(np.float32) / 255.0, np.float32(label.numpy())

    def _map(path, bbox, label):
        crop, lab = tf.py_function(_read_crop, [path, bbox, label],
                                   [tf.float32, tf.float32])
        crop.set_shape((IMG_SIZE, IMG_SIZE, 3))
        lab.set_shape(())
        if training:
            crop = tf.image.random_flip_left_right(crop)
        return crop, lab

    ds = tf.data.Dataset.from_tensor_slices((paths, bboxes, labels))
    if training:
        ds = ds.shuffle(min(n, shuffle_buffer), reshuffle_each_iteration=True)
    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds, n, labels


# Backwards-compatible helper if other scripts still want arrays.
# (Used by compare_occlusion.py, which needs the crops in memory.)
def load_coco_crops(split_dir, max_items=None):
    paths, bboxes, labels = build_index(split_dir)
    if max_items and len(labels) > max_items:
        idx = np.random.RandomState(0).choice(len(labels), max_items, replace=False)
        paths, bboxes, labels = paths[idx], bboxes[idx], labels[idx]
    cache = _ImageCache(maxsize=64)
    X = np.empty((len(labels), IMG_SIZE, IMG_SIZE, 3), np.uint8)
    keep = []
    for i, (p, (x, y, w, h)) in enumerate(zip(paths, bboxes)):
        img = cache.get(p)
        if img is None:
            continue
        crop = img[y:y + h, x:x + w]
        if crop.size == 0:
            continue
        X[i] = cv2.resize(crop, (IMG_SIZE, IMG_SIZE))
        keep.append(i)
    keep = np.array(keep)
    return X[keep], labels[keep]
