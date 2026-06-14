"""
Central configuration for the parking-method comparison.

Edit MODEL paths if your model files are elsewhere. Everything else
is read per-dataset from the --data folder.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

# --- Models -------------------------------------------------------------
# Baseline CNN (64x64 input).
CNN_MODEL = MODELS_DIR / "cnn_model.h5"
# Occlusion-augmented MobileNet (96x96 input). Use the locally-rebuilt
# .keras if you hit a cross-machine Keras version error (see README).
MOBILENET_MODEL = MODELS_DIR / "parking_model_local.keras"

# --- Per-dataset file names (inside each --data folder) -----------------
IMAGE_NAME       = "image.jpg"            # the parking-lot photo
SPOTS_NAME       = "spots.json"           # COCO: one box per parking spot
GROUND_TRUTH_NAME = "ground_truth.json"   # COCO: car/empty label per spot
TREES_NAME       = "trees.json"           # COCO: tree polygons (for inpainting + occlusion)

# --- Ground-truth label mapping ----------------------------------------
# In ground_truth.json, which category_id means occupied vs empty.
# Defaults match CVAT export with labels 'car' (id 2) and 'empty' (id 3).
GT_OCCUPIED_IDS = {2}     # category_ids that mean OCCUPIED
GT_EMPTY_IDS    = {1}     # category_ids that mean EMPTY
CLASS_NAMES = ["empty", "occupied"]

# --- Decision / occlusion thresholds -----------------------------------
THRESHOLD = 0.35           # prob > THRESHOLD => occupied
TREE_OVERLAP_FRAC = 0.35   # spot is "occluded" if a tree covers > this fraction

# --- Which combinations to run (sparse grid) ---------------------------
# Each entry: (model_key, preprocessing_key)
# model_key:        "cnn" | "mobilenet"
# preprocessing_key:"none" | "telea" | "lama"
GRID = [
    ("cnn",       "none"),
    ("cnn",       "telea"),
    ("cnn",       "lama"),
    ("mobilenet", "none"),
]
