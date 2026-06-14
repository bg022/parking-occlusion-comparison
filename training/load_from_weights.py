"""
Rebuild the model architecture from code and load weights from an
.weights.h5 file. This sidesteps the .keras deserialization problem
(the 'renorm' BatchNormalization error) that happens when the saving
and loading Keras versions differ.

Use this to produce a fresh, locally-compatible parking_model.keras:

    python load_from_weights.py \
        --weights artifacts/parking_model.weights.h5 \
        --out artifacts/parking_model_local.keras
"""
import argparse
from pathlib import Path

from model import build_model   # same architecture used for training


def main(weights_path, out_path):
    # Rebuild the exact architecture (MobileNetV3-Small + head).
    # weights=None style: we don't need ImageNet download, we overwrite
    # everything with the trained weights anyway.
    model = build_model(trainable_backbone=False)
    print("architecture rebuilt:", model.input_shape, "->", model.output_shape)

    model.load_weights(weights_path)
    print(f"weights loaded from {weights_path}")

    model.save(out_path)
    print(f"saved locally-compatible model -> {out_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--out", type=Path, default=Path("artifacts/parking_model_local.keras"))
    args = p.parse_args()
    main(args.weights, args.out)
