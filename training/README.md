# Training

Train the two models that the comparison (`compare.py`) uses:

- `train_cnn.py` — the **baseline CNN**: 3-conv, 64×64.
- `train_mobilenet.py` — the **occlusion-augmented MobileNet**:
  MobileNetV3-Small + synthetic foliage augmentation, 96×96.

> **You do not need to train to run the comparison.** Pre-trained models
> can be placed directly in `../models/`. Train only if you want to
> reproduce the models or train on your own dataset.

## Dataset format (required to train)

Both scripts train on a **PKLot-style COCO dataset** — not a single
image. You need a labelled dataset with this layout:

```
data/parking/
    train/  _annotations.coco.json + image files
    valid/  _annotations.coco.json + image files
    test/   _annotations.coco.json + image files
```

`category_id` 1 = empty, 2 = occupied (set in `config.py: LABEL_MAP`).
Point `DATASET_DIR` in `config.py` at this folder.


## Setup

Same environment as the comparison repo:

```bash
cd ..                     # repo root
. venv/bin/activate
pip install -r requirements.txt
cd training
```


## Train the baseline CNN

```bash
python train_cnn.py
```

- Loads the full dataset into memory.
- Trains 1 epoch.
- Writes `../models/cnn_model.h5`.

## Train the augmented MobileNet

```bash
python train_mobilenet.py
```

- Uses a **streaming loader** (`data_stream.py`) so RAM stays low even
  on a 500k-crop dataset.
- Stage 1 trains the head with a frozen ImageNet backbone (~10–15 min on
  GPU), then saves immediately.
- Stage 2 (full fine-tune) is **off by default** (`RUN_STAGE2 = False`);
  stage 1 already reaches ~0.98 validation AUC. Enable only if wanted.
- Writes both:
  - `../models/parking_model.keras` (the model)
  - `../models/parking_model.weights.h5` (weights, for portability)

### Cross-machine note (important)

`parking_model.keras` is sensitive to the Keras **version**. If you train
on one machine and run `compare.py` on another with a different Keras,
loading the `.keras` may fail with a `BatchNormalization ... renorm`
error. To avoid this, rebuild a locally-compatible model from the weights
on the **comparison** machine:

```bash
python load_from_weights.py \
    --weights ../models/parking_model.weights.h5 \
    --out ../models/parking_model_local.keras
```

`compare.py` loads `../models/parking_model_local.keras` by default, so
this rebuild makes the model portable across machines and Python/Keras
versions. (`load_from_weights.py` rebuilds the architecture from
`model.py` and loads the raw weights, sidestepping the version problem.)

## Files

| File | Purpose |
|------|---------|
| `config.py` | Dataset path, hyperparameters, image sizes. |
| `train_cnn.py` | Train the baseline CNN → `../models/cnn_model.h5`. |
| `train_mobilenet.py` | Train the augmented MobileNet → `../models/`. |
| `model.py` | MobileNetV3-Small + head. |
| `augment.py` | Foliage occlusion augmentation. |
| `data_stream.py` | Low-RAM streaming COCO loader. |
| `load_from_weights.py` | Rebuild a portable `.keras` from weights. |

## Train → compare flow

After training, both models are in `../models/`. Rebuild the portable
MobileNet (see cross-machine note), then run the comparison:

```bash
cd ..
python compare.py --data data/sample
```
