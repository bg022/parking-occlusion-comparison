"""
Train the OCCLUSION-AUGMENTED MobileNet.

MobileNetV3-Small (ImageNet pretrained) + occlusion augmentation,
96x96 input, trained on a PKLot-style COCO dataset. Uses a streaming
data loader so RAM stays low on large datasets.

Writes:
    ../models/parking_model.keras          (the trained model)
    ../models/parking_model.weights.h5      (weights, for cross-machine use)

compare.py loads ../models/parking_model_local.keras. If the .keras
above does not load on the comparison machine (Keras version mismatch),
rebuild it from the weights file with load_from_weights.py (see README).

Usage:
    # 1. point DATASET_DIR in config.py at your dataset
    python train_mobilenet.py
"""
import json

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

import config as C
# Ensure the shared modules see the MobileNet image size.
C.IMG_SIZE = C.MOBILENET_IMG_SIZE   # 96

from data_stream import make_dataset      # noqa: E402
from augment import _np_augment           # noqa: E402
from model import build_model             # noqa: E402

# let TF grow GPU memory rather than grabbing all of it
for _gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except Exception:
        pass

RUN_STAGE2 = False   # stage-1 alone reaches ~0.98 AUC; True also fine-tunes


def main():
    print(f"Loading from {C.DATASET_DIR}")
    train_ds, n_tr, y_tr = make_dataset(
        C.DATASET_DIR / "train", C.BATCH_SIZE, training=True, augment_fn=_np_augment)
    valid_ds, n_va, _ = make_dataset(
        C.DATASET_DIR / "valid", C.BATCH_SIZE, training=False)
    test_ds, n_te, y_te = make_dataset(
        C.DATASET_DIR / "test", C.BATCH_SIZE, training=False)
    print(f"train={n_tr} valid={n_va} test={n_te}")

    pos = int((y_tr == 1).sum()); neg = int((y_tr == 0).sum())
    total = pos + neg
    cw = {0: total / (2 * neg), 1: total / (2 * pos)}
    print(f"class weights: {cw}")

    # Stage 1: frozen backbone
    model = build_model(trainable_backbone=False)
    model.compile(optimizer=tf.keras.optimizers.Adam(C.LR_HEAD),
                  loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    print("\n=== Stage 1: head only ===")
    model.fit(train_ds, validation_data=valid_ds,
              epochs=C.EPOCHS_HEAD, class_weight=cw)

    # Save immediately (model + weights)
    model.save(C.MODELS_DIR / "parking_model.keras")
    model.save_weights(C.MODELS_DIR / "parking_model.weights.h5")
    print(f">>> saved model + weights to {C.MODELS_DIR}")

    if RUN_STAGE2:
        backbone = next(l for l in model.layers if isinstance(l, tf.keras.Model))
        backbone.trainable = True
        model.compile(optimizer=tf.keras.optimizers.Adam(C.LR_FT),
                      loss="binary_crossentropy",
                      metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(C.MODELS_DIR / "parking_model.keras"),
                monitor="val_auc", mode="max", save_best_only=True, verbose=1),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_auc", mode="max", patience=2,
                restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_auc", mode="max", factor=0.5, patience=2),
        ]
        print("\n=== Stage 2: fine-tune ===")
        model.fit(train_ds, validation_data=valid_ds,
                  epochs=C.EPOCHS_FT, callbacks=callbacks, class_weight=cw)
        model.save(C.MODELS_DIR / "parking_model.keras")
        model.save_weights(C.MODELS_DIR / "parking_model.weights.h5")

    print("\n=== Test set ===")
    loss, acc, auc = model.evaluate(test_ds, verbose=1)
    print(f"loss={loss:.4f} acc={acc:.4f} auc={auc:.4f}")
    probs = model.predict(test_ds, verbose=0).ravel()
    preds = (probs > 0.5).astype(int)
    print(classification_report(y_te, preds, target_names=C.CLASS_NAMES, digits=4))
    print(confusion_matrix(y_te, preds))


if __name__ == "__main__":
    main()
