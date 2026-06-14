"""
Synthetic foliage occlusion + light photometric augmentation.

"""
import cv2
import numpy as np
import tensorflow as tf

from config import IMG_SIZE, OCCLUSION_PROB, MAX_OCC_PATCHES


def _random_leaf_occlusion(img_u8: np.ndarray) -> np.ndarray:
    """Paste 1..N irregular foliage-coloured blobs onto a uint8 HxWx3 image."""
    img = img_u8.copy()
    h, w = img.shape[:2]
    n = np.random.randint(1, MAX_OCC_PATCHES + 1)

    for _ in range(n):
        # Random ellipse anywhere in the crop
        cx, cy = np.random.randint(0, w), np.random.randint(0, h)
        frac = np.random.uniform(0.05, 0.40)
        r = max(2, int(np.sqrt(frac * h * w / np.pi)))
        mask = np.zeros((h, w), np.uint8)
        cv2.ellipse(
            mask, (cx, cy),
            (r, int(r * np.random.uniform(0.5, 1.4))),
            np.random.randint(0, 180), 0, 360, 255, -1,
        )
        # Roughen the edges so the blob doesn't look like a clean ellipse
        noise = (np.random.rand(h, w) > 0.55).astype(np.uint8) * 255
        mask = cv2.bitwise_and(mask, cv2.GaussianBlur(noise, (5, 5), 0))

        # Foliage colour with per-pixel variation (RGB order)
        leaf = np.zeros_like(img, np.float32)
        leaf[..., 0] = np.random.uniform(20, 80)    # R
        leaf[..., 1] = np.random.uniform(60, 140)   # G
        leaf[..., 2] = np.random.uniform(20, 70)    # B
        leaf += np.random.normal(0, 12, leaf.shape)
        leaf = np.clip(leaf, 0, 255)

        m = (mask > 0)[..., None].astype(np.float32)
        alpha = np.random.uniform(0.7, 1.0)  # partial opacity sometimes
        img = (img.astype(np.float32) * (1 - alpha * m)
               + leaf * (alpha * m)).astype(np.uint8)
    return img


def _np_augment(img_u8: np.ndarray) -> np.ndarray:
    if np.random.rand() < OCCLUSION_PROB:
        img_u8 = _random_leaf_occlusion(img_u8)
    # Mild brightness jitter — helps with lighting variation across captures
    if np.random.rand() < 0.5:
        delta = np.random.uniform(-25, 25)
        img_u8 = np.clip(img_u8.astype(np.int16) + delta, 0, 255).astype(np.uint8)
    return img_u8


def tf_train_map(x, y):
    """tf.data pipeline step: numpy augmentation -> tf flip -> [0,1] float."""
    x = tf.py_function(lambda z: _np_augment(z.numpy()), [x], tf.uint8)
    x.set_shape((IMG_SIZE, IMG_SIZE, 3))
    x = tf.image.random_flip_left_right(x)
    x = tf.cast(x, tf.float32) / 255.0
    return x, y


def tf_eval_map(x, y):
    return tf.cast(x, tf.float32) / 255.0, y
