"""
Train the BASELINE CNN.

3-conv CNN, 64x64 input, trained on a PKLot-style COCO dataset.

Writes ../models/cnn_model.h5  (used by compare.py as the 'cnn' model).

Usage:
    # 1. point DATASET_DIR in config.py at your dataset
    python train_cnn.py
"""
import json
import sys

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tqdm import tqdm

import config as C

IMG_SIZE = C.CNN_IMG_SIZE   # 64


def process_split(split_dir):
    """Load every annotated spot crop from one split into (X, y)."""
    ann_path = split_dir / "_annotations.coco.json"
    if not ann_path.exists():
        sys.exit(f"ERROR: {ann_path} not found. Set DATASET_DIR in config.py.")
    with open(ann_path) as f:
        coco = json.load(f)
    image_map = {img["id"]: img for img in coco["images"]}

    X, y, cache = [], [], {}
    for ann in tqdm(coco["annotations"], desc=split_dir.name):
        cid = ann["category_id"]
        if cid not in C.LABEL_MAP:
            continue
        info = image_map[ann["image_id"]]
        path = split_dir / info["file_name"]
        if path not in cache:
            im = cv2.imread(str(path))
            cache[path] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im is not None else None
        img = cache[path]
        if img is None:
            continue
        x, yy, w, h = (int(v) for v in ann["bbox"])
        crop = img[yy:yy + h, x:x + w]
        if crop.size == 0:
            continue
        X.append(cv2.resize(crop, (IMG_SIZE, IMG_SIZE)))
        y.append(C.LABEL_MAP[cid])
    X = np.asarray(X, np.float32) / 255.0
    y = np.asarray(y, np.int32)
    return X, y


def build_cnn():
    return models.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.Conv2D(16, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])


def main():
    print(f"Loading from {C.DATASET_DIR}")
    X_tr, y_tr = process_split(C.DATASET_DIR / "train")
    X_va, y_va = process_split(C.DATASET_DIR / "valid")
    X_te, y_te = process_split(C.DATASET_DIR / "test")
    print(f"train={len(y_tr)} valid={len(y_va)} test={len(y_te)}")

    model = build_cnn()
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.summary()

    model.fit(X_tr, y_tr, validation_data=(X_va, y_va),
              epochs=C.CNN_EPOCHS, batch_size=C.CNN_BATCH)

    loss, acc = model.evaluate(X_te, y_te)
    print(f"test accuracy: {acc:.4f}")

    out = C.MODELS_DIR / "cnn_model.h5"
    model.save(out)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
