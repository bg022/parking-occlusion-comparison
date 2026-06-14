"""
Training configuration. Edit DATASET_DIR to point at your PKLot-style
COCO dataset, then run train_cnn.py or train_mobilenet.py.

Trained models are written to ../models/ so they slot straight into the
comparison (compare.py).
"""
from pathlib import Path

TRAIN_ROOT = Path(__file__).resolve().parent
REPO_ROOT = TRAIN_ROOT.parent
MODELS_DIR = REPO_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

# --- Dataset ------------------------------------------------------------
# PKLot-style COCO export with train/ valid/ test/ subfolders, each
# containing _annotations.coco.json and the image files.
# EDIT THIS to your dataset location.
DATASET_DIR = TRAIN_ROOT / "data" / "parking"

# COCO category_id -> binary label (1=empty->0, 2=occupied->1)
LABEL_MAP = {1: 0, 2: 1}
CLASS_NAMES = ["empty", "occupied"]

# --- Shared image size per model ---------------------------------------
# The CNN trains at 64x64.
# The MobileNet trains at 96x96. Each training script sets its own.
CNN_IMG_SIZE = 64
MOBILENET_IMG_SIZE = 96

# IMG_SIZE is read by the shared modules (data_stream, augment, model).
# Each training script overrides it before importing those modules; the
# default here is the MobileNet size.
IMG_SIZE = MOBILENET_IMG_SIZE

# --- Training hyperparameters ------------------------------------------
BATCH_SIZE = 128
EPOCHS_HEAD = 5         # MobileNet stage-1 (frozen backbone)
EPOCHS_FT = 15           # MobileNet stage-2 (fine-tune) if enabled
LR_HEAD = 1e-3            # 1 × 10⁻³
LR_FT = 1e-4

CNN_EPOCHS = 1           # baseline CNN
CNN_BATCH = 32

# --- Augmentation (MobileNet) ------------------------------------------
OCCLUSION_PROB = 0.6
MAX_OCC_PATCHES = 4

ARTIFACTS = MODELS_DIR   # shared modules reference config.ARTIFACTS
