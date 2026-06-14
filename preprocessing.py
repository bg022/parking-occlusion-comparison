"""
Preprocessing methods. Each takes the original BGR image and the tree
mask, and returns a processed BGR image the classifier will run on.

  none  -> the original image unchanged
  telea -> OpenCV TELEA inpainting over the tree mask (pure OpenCV)
  lama  -> LaMa deep inpainting via iopaint (requires iopaint + torch)

The point of comparing these: inpainting tries to "remove" the trees
before classification. The repo measures whether that actually helps
accuracy against ground truth.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np


def tree_mask_from_polygons(trees_coco, img_shape):
    """Rasterise tree polygons into a binary mask (H x W, uint8 0/255)."""
    mask = np.zeros(img_shape[:2], np.uint8)
    for ann in trees_coco.get("annotations", []):
        for seg in ann.get("segmentation", []):
            pts = np.array(seg, dtype=np.int32).reshape(-1, 2)
            cv2.fillPoly(mask, [pts], 255)
    return mask


def preprocess_none(img_bgr, tree_mask):
    return img_bgr.copy()


def preprocess_telea(img_bgr, tree_mask):
    # Dilate the mask slightly so edges of foliage are covered too.
    kernel = np.ones((5, 5), np.uint8)
    dilated = cv2.dilate(tree_mask, kernel, iterations=2)
    return cv2.inpaint(img_bgr, dilated, inpaintRadius=5, flags=cv2.INPAINT_TELEA)


def preprocess_lama(img_bgr, tree_mask):
    """
    Run LaMa via the iopaint CLI. Downloads the LaMa weights on first run.
    Raises a clear error if iopaint is unavailable.
    """
    try:
        import iopaint  
    except ImportError as e:
        raise RuntimeError(
            "LaMa preprocessing requires the 'iopaint' package.\n"
            "Install it with:  pip install iopaint\n"
            "(LaMa also needs torch; see the README.)"
        ) from e

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        img_path = td / "image.png"
        mask_path = td / "mask.png"
        out_dir = td / "out"
        out_dir.mkdir()
        cv2.imwrite(str(img_path), img_bgr)
        cv2.imwrite(str(mask_path), tree_mask)

        cmd = [
            sys.executable, "-m", "iopaint", "run",
            "--model=lama", "--device=cpu",
            f"--image={img_path}",
            f"--mask={mask_path}",
            f"--output={out_dir}",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(
                "LaMa (iopaint) failed to run.\n"
                f"stderr:\n{proc.stderr[-1500:]}"
            )
        # iopaint writes <out_dir>/<input-name>
        produced = out_dir / img_path.name
        if not produced.exists():
            # fall back: take whatever single file landed in out_dir
            files = list(out_dir.glob("*"))
            if not files:
                raise RuntimeError("LaMa produced no output file.")
            produced = files[0]
        result = cv2.imread(str(produced))
        if result is None:
            raise RuntimeError("Could not read LaMa output image.")
        # LaMa may resize; make sure it matches the original.
        if result.shape[:2] != img_bgr.shape[:2]:
            result = cv2.resize(result, (img_bgr.shape[1], img_bgr.shape[0]))
        return result


PREPROCESSORS = {
    "none": preprocess_none,
    "telea": preprocess_telea,
    "lama": preprocess_lama,
}


def apply_preprocessing(key, img_bgr, tree_mask):
    if key not in PREPROCESSORS:
        raise ValueError(f"Unknown preprocessing '{key}'. "
                         f"Options: {list(PREPROCESSORS)}")
    return PREPROCESSORS[key](img_bgr, tree_mask)
