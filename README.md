# Parking Occupancy — Method Comparison

Compare parking-spot occupancy methods on a **single labelled dataset**,
scored by **accuracy against ground truth**. Drop in a new dataset, run
one script, get a table + chart.

## What it compares

The original project tried to handle trees blocking parking spots by
**inpainting** them out of the image before running a CNN classifier.
This repo measures whether that actually helps, by running a sparse grid
of (model × preprocessing) and scoring each against hand-labelled ground
truth:

| Model | Preprocessing | What it represents |
|-------|---------------|--------------------|
| Baseline CNN | none | classifier on the raw image |
| Baseline CNN | TELEA | classifier after OpenCV inpainting of trees |
| Baseline CNN | LaMa | classifier after deep (LaMa) inpainting of trees |
| Augmented MobileNet | none | occlusion-robust model, no preprocessing |

**Key point:** 
This repo compares *accuracy against ground truth*, so the comparison is
meaningful. Each combination is also split into **all spots** and
**visible spots** (excluding tree-occluded spots), because fully
occluded spots cannot be classified from a single image by any method.

## Result (sample lot)

On the bundled sample (114 spots, 5 tree-occluded), accuracy against
ground truth:

| Method | acc (all) | acc (visible) |
|--------|-----------|---------------|
| CNN + none | 0.904 | 0.927 |
| CNN + TELEA | 0.912 | 0.927 |
| CNN + LaMa | 0.912 | 0.927 |
| **MobileNet + none** | **0.930** | **0.954** |

Two findings: **inpainting does not help** — TELEA and LaMa leave visible
accuracy unchanged at 0.927, identical to the raw image, because they
fabricate pixels rather than reveal hidden cars. And the
**occlusion-augmented MobileNet wins** at 0.954 without any preprocessing
at all. (Your numbers will differ on a different lot; this is the sample.)

## Setup

```bash
cd parking-comparison
python -m venv venv
. venv/bin/activate          # Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Put the two model files in `models/`:
- `models/cnn_model.h5` — baseline CNN (64×64)
- `models/parking_model_local.keras` — augmented MobileNet (96×96)

> If loading the MobileNet errors with a `BatchNormalization ... renorm`
> message, that is a Keras version mismatch between the machine that
> trained it and this one. Use the weights-rebuild step from the main
> project (`load_from_weights.py`) to produce a locally-compatible
> `parking_model_local.keras`, and put that here.

## Run on the bundled sample

```bash
python compare.py --data data/sample
```

Prints a table, and writes `outputs/comparison_sample.csv` and
`outputs/comparison_sample.png`.

## Testing a new dataset

Provide a new dataset **folder** containing
exactly these four files (names are set in `config.py`):

```
my_new_dataset/
    image.jpg           the parking-lot photo
    spots.json          COCO: one bounding box per parking spot
    ground_truth.json   COCO: the same spots, labelled car / empty
    trees.json          COCO: tree polygons (drive inpainting + occlusion)
```

Then run:

```bash
python compare.py --data path/to/my_new_dataset
```


## Output

For each combination, accuracy against ground truth:

```
================================================================
COMPARISON  (accuracy vs ground truth)
================================================================
model      preprocess   acc(all)  acc(visible)
----------------------------------------------------------------
cnn        none           0.xxxx        0.xxxx
cnn        telea          0.xxxx        0.xxxx
cnn        lama           0.xxxx        0.xxxx
mobilenet  none           0.xxxx        0.xxxx
================================================================
```

Plus two figures in `outputs/`:
- `comparison_<dataset>.png` — bar chart of all/visible accuracy per method.
- `best_method_<dataset>.png` — the best method shown two ways side by
  side: **left** = predictions on visible spots (tree-occluded spots
  greyed, the model abstains) corresponding to acc(visible); **right** =
  predictions on all spots (the model is forced to guess the occluded
  ones too) corresponding to acc(all). Wrong predictions are outlined in
  yellow. The extra errors that appear on the right are exactly why
  acc(all) is lower than acc(visible).

## Interpreting results

- If **TELEA/LaMa do not beat CNN+none**, inpainting is not helping — it
  fabricates pixels rather than revealing hidden cars.
- If **MobileNet+none beats CNN+anything** on visible spots, the
  occlusion-augmented model is the stronger approach without needing any
  preprocessing.
- The **all vs visible** gap shows how much tree-occluded spots cost. If
  few spots are occluded, the two are close (small-sample caveat).

## Training the models (optional)

The comparison uses pre-trained models in `models/`. If you want to
**reproduce** them or **train on your own dataset**, see `training/`:

```bash
cd training
# point DATASET_DIR in training/config.py at a PKLot-style COCO dataset
python train_cnn.py          # -> models/cnn_model.h5
python train_mobilenet.py    # -> models/parking_model.keras + .weights.h5
```

Training requires a labelled PKLot-style dataset (train/valid/test COCO
folders), not a single image. Full instructions in `training/README.md`.
You do **not** need to train to run the comparison.

## Configuration (`config.py`)

- `THRESHOLD` — prob above which a spot is "occupied" (default 0.35).
- `TREE_OVERLAP_FRAC` — fraction of a spot a tree must cover to be
  "occluded" (default 0.35).
- `GRID` — which (model, preprocessing) combinations to run.
- `GT_OCCUPIED_IDS` / `GT_EMPTY_IDS` — ground-truth category mapping.

## Note on LaMa

The `lama` row needs `iopaint` (installed via requirements) and downloads
the LaMa model on first run. It runs on CPU and can take a minute on a
large image. If `iopaint` is not installed, the `lama` row raises a clear
error telling you to install it. TELEA needs only OpenCV and always runs.

