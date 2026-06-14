"""
Parking-method comparison.

Runs a sparse grid of (model x preprocessing) combinations on one
dataset and reports ACCURACY AGAINST GROUND TRUTH for each.

Grid:
    CNN        x  none / TELEA / LaMa
    MobileNet  x  none

Each combination is scored two ways:
    ALL spots      - every annotated spot
    VISIBLE spots  - excluding spots a tree polygon covers (>config.TREE_OVERLAP_FRAC)

Usage:
    python compare.py --data data/sample
    python compare.py --data /path/to/new_dataset

The dataset folder must contain (names set in config.py):
    image.jpg          the parking-lot photo
    spots.json         COCO with one box per parking spot
    ground_truth.json  COCO with car/empty label per spot
    trees.json         COCO with tree polygons
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix

import config as C
from preprocessing import apply_preprocessing, tree_mask_from_polygons


# ----------------------------------------------------------------------
# Dataset loading + validation
# ----------------------------------------------------------------------
def _load_json(path):
    with open(path) as f:
        return json.load(f)


def load_dataset(data_dir):
    data_dir = Path(data_dir)
    required = {
        "image": data_dir / C.IMAGE_NAME,
        "spots": data_dir / C.SPOTS_NAME,
        "ground_truth": data_dir / C.GROUND_TRUTH_NAME,
        "trees": data_dir / C.TREES_NAME,
    }
    missing = [f"{k} ({v.name})" for k, v in required.items() if not v.exists()]
    if missing:
        sys.exit(
            "ERROR: dataset folder is missing required files:\n  "
            + "\n  ".join(missing)
            + f"\n\nExpected these files inside: {data_dir}\n"
            "See README section 'Testing a new dataset'."
        )

    img_bgr = cv2.imread(str(required["image"]))
    if img_bgr is None:
        sys.exit(f"ERROR: could not read image at {required['image']}")

    spots = _load_json(required["spots"])
    gt = _load_json(required["ground_truth"])
    trees = _load_json(required["trees"])
    return img_bgr, spots, gt, trees


def build_truth_and_boxes(spots_coco, gt_coco):
    """
    Pair each spot box with its ground-truth label.

    Both files are expected to describe the SAME spots in the SAME order
    . We pair by annotation order. We read the label from gt, and
    the box geometry from gt as well (it carries bbox too), so a single
    file can serve as both if needed.
    """
    gt_anns = gt_coco["annotations"]
    boxes, labels = [], []
    skipped = 0
    for ann in gt_anns:
        cid = ann["category_id"]
        if cid in C.GT_OCCUPIED_IDS:
            lab = 1
        elif cid in C.GT_EMPTY_IDS:
            lab = 0
        else:
            skipped += 1
            continue
        x, y, w, h = (int(v) for v in ann["bbox"])
        boxes.append((x, y, w, h))
        labels.append(lab)
    return np.array(boxes), np.array(labels), skipped


def occluded_flags(boxes, tree_mask):
    flags = []
    for (x, y, w, h) in boxes:
        region = tree_mask[y:y + h, x:x + w]
        frac = 0.0 if region.size == 0 else float((region > 0).mean())
        flags.append(frac > C.TREE_OVERLAP_FRAC)
    return np.array(flags)


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------
def load_models():
    models = {}
    if not C.CNN_MODEL.exists():
        sys.exit(f"ERROR: CNN model not found at {C.CNN_MODEL}")
    if not C.MOBILENET_MODEL.exists():
        sys.exit(f"ERROR: MobileNet model not found at {C.MOBILENET_MODEL}")
    models["cnn"] = tf.keras.models.load_model(C.CNN_MODEL, compile=False)
    models["mobilenet"] = tf.keras.models.load_model(C.MOBILENET_MODEL, compile=False)
    return models


def model_hw(model):
    s = model.input_shape
    return int(s[1]), int(s[2])


def predict_spots(model, img_bgr, boxes):
    """Classify every spot box on a image."""
    h, w = model_hw(model)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    probs = np.empty(len(boxes), np.float32)
    for i, (x, y, bw, bh) in enumerate(boxes):
        crop = img_rgb[y:y + bh, x:x + bw]
        if crop.size == 0:
            probs[i] = 0.0
            continue
        crop = cv2.resize(crop, (w, h)).astype(np.float32) / 255.0
        probs[i] = float(model.predict(np.expand_dims(crop, 0), verbose=0)[0][0])
    return probs


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main(data_dir):
    img_bgr, spots, gt, trees = load_dataset(data_dir)
    tree_mask = tree_mask_from_polygons(trees, img_bgr.shape)
    boxes, y_true, skipped = build_truth_and_boxes(spots, gt)
    occ = occluded_flags(boxes, tree_mask)

    print(f"dataset: {data_dir}")
    print(f"  spots: {len(y_true)}  "
          f"(empty={int((y_true==0).sum())}, occupied={int((y_true==1).sum())})")
    print(f"  tree-occluded spots: {int(occ.sum())}")
    if skipped:
        print(f"  skipped {skipped} annotations with non-car/empty category")

    models = load_models()
    print(f"  CNN input {model_hw(models['cnn'])} | "
          f"MobileNet input {model_hw(models['mobilenet'])}")

    # Cache preprocessed images so we don't re-run LaMa per model.
    preprocessed = {}

    rows = []
    for model_key, prep_key in C.GRID:
        if prep_key not in preprocessed:
            print(f"\n[preprocess] {prep_key} ...")
            preprocessed[prep_key] = apply_preprocessing(prep_key, img_bgr, tree_mask)
        img_proc = preprocessed[prep_key]

        model = models[model_key]
        probs = predict_spots(model, img_proc, boxes)
        y_pred = (probs > C.THRESHOLD).astype(int)

        acc_all = accuracy_score(y_true, y_pred)
        vis = ~occ
        acc_vis = accuracy_score(y_true[vis], y_pred[vis]) if vis.any() else float("nan")

        rows.append({
            "model": model_key,
            "preprocess": prep_key,
            "acc_all": acc_all,
            "acc_visible": acc_vis,
            "n_all": len(y_true),
            "n_visible": int(vis.sum()),
            "cm_all": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
            "_y_pred": y_pred,   # kept for visualization, dropped before CSV
        })
        print(f"  {model_key:9s} x {prep_key:5s}  "
              f"acc(all)={acc_all:.4f}  acc(visible)={acc_vis:.4f}")

    print_table(rows)
    save_outputs(rows, data_dir)
    visualize_best(rows, img_bgr, boxes, y_true, occ, data_dir)


def print_table(rows):
    print("\n" + "=" * 64)
    print("COMPARISON  (accuracy vs ground truth)")
    print("=" * 64)
    print(f"{'model':10s} {'preprocess':11s} {'acc(all)':>9s} {'acc(visible)':>13s}")
    print("-" * 64)
    for r in rows:
        print(f"{r['model']:10s} {r['preprocess']:11s} "
              f"{r['acc_all']:>9.4f} {r['acc_visible']:>13.4f}")
    print("=" * 64)


def save_outputs(rows, data_dir):
    import csv
    name = Path(data_dir).name
    csv_path = C.OUTPUTS_DIR / f"comparison_{name}.csv"
    fields = ["model", "preprocess", "acc_all", "acc_visible",
              "n_all", "n_visible", "cm_all"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"\nsaved -> {csv_path}")

    # Bar chart
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [f"{r['model']}\n{r['preprocess']}" for r in rows]
    acc_all = [r["acc_all"] for r in rows]
    acc_vis = [r["acc_visible"] for r in rows]
    x = np.arange(len(rows))
    width = 0.38
    fig, ax = plt.subplots(figsize=(max(7, len(rows) * 1.6), 5))
    ax.bar(x - width / 2, acc_all, width, label="all spots", color="#5b8fb9")
    ax.bar(x + width / 2, acc_vis, width, label="visible spots", color="#2ecc71")
    ax.set_ylabel("Accuracy vs ground truth")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title(f"Method comparison — {name}", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, (a, v) in enumerate(zip(acc_all, acc_vis)):
        ax.text(i - width / 2, a + 0.01, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(i + width / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    png_path = C.OUTPUTS_DIR / f"comparison_{name}.png"
    fig.savefig(png_path, dpi=130, bbox_inches="tight")
    print(f"saved -> {png_path}")


def visualize_best(rows, img_bgr, boxes, y_true, occ, data_dir):
    """
    Auto-pick the best method by visible accuracy and draw a two-panel
    figure: predictions (left) vs ground truth (right). Tree-occluded
    spots are greyed in both. Wrong predictions get a yellow outline.
    """
    # pick best by visible accuracy (fall back to all if visible is nan)
    def key(r):
        v = r["acc_visible"]
        return v if v == v else r["acc_all"]   # nan check
    best = max(rows, key=key)
    y_pred = best["_y_pred"]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    GREEN, RED, GREY, WRONG = "#2ecc71", "#e74c3c", "#7f8c8d", "#f1c40f"

    fig, axes = plt.subplots(1, 2, figsize=(26, 9))
    # Both panels show the SAME model predictions. The only difference is
    # how occluded spots are treated:
    #   left  ("visible"): occluded spots greyed (model abstains) -> acc(visible)
    #   right ("all"):     occluded spots filled with the model's guess -> acc(all)
    for ax, mode in zip(axes, ["visible", "all"]):
        ax.imshow(img_rgb)
        for i, (x, y, w, h) in enumerate(boxes):
            if occ[i] and mode == "visible":
                color, edge, lw = GREY, GREY, 1.5
            else:
                color = RED if y_pred[i] == 1 else GREEN
                wrong = y_pred[i] != y_true[i]
                edge = WRONG if wrong else color
                lw = 3 if wrong else 1.5
            ax.add_patch(patches.Rectangle(
                (x, y), w, h, linewidth=lw, edgecolor=edge,
                facecolor=color, alpha=0.35))
        ax.axis("off")

    n_wrong_vis = int(((y_pred != y_true) & ~occ).sum())
    n_wrong_all = int((y_pred != y_true).sum())
    n_occ = int(occ.sum())
    axes[0].set_title(
        f"Predictions — visible spots only ({n_occ} \n"
        f"acc(visible)={best['acc_visible']:.3f}   ({n_wrong_vis} wrong)",
        fontsize=13, fontweight="bold")
    axes[1].set_title(
        f"Predictions — all {len(boxes)} spots\n"
        f"acc(all)={best['acc_all']:.3f}   ({n_wrong_all} wrong)",
        fontsize=13, fontweight="bold")
    fig.suptitle(
        f"Best method: {best['model']} + {best['preprocess']}   "
        f"(red=occupied, green=empty, grey=tree-occluded / model abstains, "
        f"yellow outline=wrong)",
        fontsize=14, fontweight="bold")
    fig.tight_layout()

    name = Path(data_dir).name
    out = C.OUTPUTS_DIR / f"best_method_{name}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"saved -> {out}  (best: {best['model']} + {best['preprocess']})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, type=Path,
                   help="Dataset folder (image + spots + ground_truth + trees).")
    args = p.parse_args()
    main(args.data)
