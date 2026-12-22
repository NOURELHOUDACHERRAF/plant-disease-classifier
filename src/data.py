"""PlantVillage loading, leaf-aware splitting and tf.data pipelines.

Why not a plain random split?
    PlantVillage contains several photos of the SAME physical leaf. A random split
    puts near-copies of training images in the test set ("data leakage"), so the
    test score looks better than it should. We split by leaf instead of by image.

Quick check from the command line:
    python src/data.py --data-dir data/PlantVillage-Dataset/raw/color [--quick]
"""

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 32
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
NUM_CLASSES = 38

# --quick: a tiny subset for checking that code runs on a laptop CPU.
QUICK_CLASSES = ("Potato___Early_blight", "Potato___Late_blight", "Potato___healthy")
QUICK_IMAGES = 100

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
LEAF_MAP_PATH = Path(__file__).resolve().parents[1] / "data" / "metadata" / "leaf-map.json"
# File numbers per block when the leaf is unknown (see fallback_group).
FALLBACK_BLOCK = 50


# --------------------------------------------------------------------------- #
# Finding the images
# --------------------------------------------------------------------------- #
def find_dataset_root(data_dir):
    """Return the folder that directly contains the `Crop___Disease` folders.

    Kaggle nests the images and also ships grayscale/segmented copies, so we search
    below `data_dir` and prefer a folder named `color`.
    """
    if not Path(data_dir).is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir}")
    candidates = []
    for folder, subdirs, _ in os.walk(data_dir):
        if any("___" in d for d in subdirs):
            candidates.append(Path(folder))
            subdirs[:] = []  # class folders found: no need to go deeper
    if not candidates:
        raise FileNotFoundError(f"No 'Crop___Disease' folders found under {data_dir}")
    color = [c for c in candidates if c.name.lower() == "color"]
    if len(color) == 1:
        return color[0]
    if len(candidates) > 1:
        raise ValueError(f"Several datasets found, pass one of: {[str(c) for c in candidates]}")
    return candidates[0]


def list_images(data_dir):
    """One row per image: relative path, class name."""
    root = find_dataset_root(data_dir)
    rows = []
    for class_dir in root.iterdir():
        if class_dir.is_dir() and "___" in class_dir.name:
            for entry in os.scandir(class_dir):
                if Path(entry.name).suffix.lower() in IMAGE_EXTENSIONS:
                    rows.append((f"{class_dir.name}/{entry.name}", class_dir.name))
    if not rows:
        raise FileNotFoundError(f"No images found under {root}")
    # Sort so the split is identical on Windows and on Kaggle (Linux).
    df = pd.DataFrame(rows, columns=["path", "class_name"])
    return root, df.sort_values("path", ignore_index=True)


# --------------------------------------------------------------------------- #
# Which photos show the same leaf?
# --------------------------------------------------------------------------- #
def image_key(filename):
    """'<uuid>___RS_HL 1757 copy.jpg' -> 'rs_hl 1757' (the key used by leaf-map.json)."""
    name = re.sub(r"\.(jpe?g|png)$", "", filename, flags=re.IGNORECASE)
    return name.split("___")[-1].split("copy")[0].strip().lower()


def fallback_group(key):
    """Approximate leaf group for images missing from the authors' map.

    Photos of one leaf were usually taken in a row, so they have neighbouring file
    numbers. Keeping blocks of 50 numbers together removes most of the leakage, but
    not all: a leaf can still sit across two blocks.
    """
    match = re.match(r"^(.*?)(\d+)(\.\d+)?( day \d+)?$", key)
    if not match:
        return key
    return f"{match[1]}#{int(match[2]) // FALLBACK_BLOCK}"


def add_leaf_groups(df, leaf_map_path=LEAF_MAP_PATH):
    """Add `group` (photos that must stay together) and `leaf_known` columns."""
    leaf_map = json.loads(Path(leaf_map_path).read_text(encoding="utf-8"))
    groups, known = [], []
    for path, class_name in zip(df["path"], df["class_name"]):
        key = image_key(path.rsplit("/", 1)[1])
        # Map entries look like 'Class_name:::leaf_number'.
        leaves = [e for e in leaf_map.get(key, []) if e.split(":::")[0] == class_name]
        known.append(bool(leaves))
        groups.append(leaves[0] if leaves else f"{class_name}:::~{fallback_group(key)}")
    return df.assign(group=groups, leaf_known=known)


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def assign_splits(df, seed=SEED, fractions=FRACTIONS):
    """Add a `split` column: whole groups go to train, val or test, class by class.

    Working class by class keeps ~70/15/15 inside every class (a stratified split).
    """
    split_of = {}
    for i, (_, rows) in enumerate(df.groupby("class_name", sort=True)):
        sizes = rows.groupby("group", sort=True).size()
        missing = {s: f * len(rows) for s, f in fractions.items()}  # images still wanted
        for g in np.random.default_rng([seed, i]).permutation(len(sizes)):
            split = max(missing, key=missing.get)  # the split furthest below target
            split_of[sizes.index[g]] = split
            missing[split] -= sizes.iloc[g]
    return df.assign(split=df["group"].map(split_of))


def check_no_leakage(df):
    """Raise if any leaf group appears in more than one split."""
    leaked = df.groupby("group")["split"].nunique()
    if (leaked > 1).any():
        raise ValueError(f"{(leaked > 1).sum()} leaf groups appear in several splits")


def split_fingerprint(df):
    """Short hash of the split. The same value locally and on Kaggle = same split."""
    text = "\n".join(sorted(df["path"] + "|" + df["split"]))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def take_quick_subset(df, classes=QUICK_CLASSES, n_images=QUICK_IMAGES, seed=SEED):
    """~100 images from 3 classes, keeping each image in its original split."""
    parts = []
    for name in classes:
        for split, fraction in FRACTIONS.items():
            rows = df[(df["class_name"] == name) & (df["split"] == split)]
            n = min(len(rows), max(1, round(n_images / len(classes) * fraction)))
            parts.append(rows.sample(n, random_state=seed))
    return pd.concat(parts).sort_values("path", ignore_index=True)


def load_splits(data_dir, quick=False, seed=SEED):
    """Main entry point. Returns (dataset_root, dataframe, class_names)."""
    root, df = list_images(data_dir)
    df = assign_splits(add_leaf_groups(df), seed=seed)
    check_no_leakage(df)
    if quick:
        df = take_quick_subset(df, seed=seed)
    class_names = sorted(df["class_name"].unique())
    df["label"] = df["class_name"].map({c: i for i, c in enumerate(class_names)})
    return root, df, class_names


# --------------------------------------------------------------------------- #
# tf.data pipeline
# --------------------------------------------------------------------------- #
def scale_to_unit(images):
    """Normalize pixels from [0, 255] to [0, 1] (used by the baseline CNN)."""
    return images / 255.0


def make_dataset(root, df, split, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
                 preprocess=scale_to_unit, seed=SEED, cache=True):
    """Build a batched tf.data.Dataset of (images, integer labels) for one split.

    `preprocess` receives a float32 batch in [0, 255]. Pretrained models will pass
    their own function here, or None if they normalize internally.

    Order matters: we cache AFTER the slow step (decode + resize) but BEFORE the
    conversion to float32, because uint8 needs 4x less memory.
    """
    import tensorflow as tf  # imported here so splitting works without TensorFlow

    rows = df[df["split"] == split]
    if rows.empty:
        raise ValueError(f"No images in split '{split}'")
    paths = [str(Path(root) / p) for p in rows["path"]]
    labels = rows["label"].to_numpy("int32")
    training = split == "train"

    def load(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, (image_size, image_size))
        return tf.cast(tf.clip_by_value(tf.round(image), 0, 255), tf.uint8), label

    def to_float(images, batch_labels):
        images = tf.cast(images, tf.float32)
        return (preprocess(images) if preprocess else images), batch_labels

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        # Files are sorted by class, so mix the (tiny) paths fully once.
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=False)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if cache:
        ds = ds.cache()
    if training:
        # Then use a different order every epoch.
        ds = ds.shuffle(min(len(paths), 2000), seed=seed)
    ds = ds.batch(batch_size)
    return ds.map(to_float, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


# --------------------------------------------------------------------------- #
# Command line check
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="Check the PlantVillage split and pipeline.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--quick", action="store_true", help="3 classes, ~100 images")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    root, df, class_names = load_splits(args.data_dir, quick=args.quick, seed=args.seed)
    print(f"Dataset: {root}")
    print(f"{len(df)} images, {len(class_names)} classes, split {split_fingerprint(df)}")
    if not args.quick and len(class_names) != NUM_CLASSES:
        print(f"WARNING: expected {NUM_CLASSES} classes")
    print(df["split"].value_counts().reindex(list(FRACTIONS)).to_string())

    for split in FRACTIONS:
        ds = make_dataset(root, df, split, args.image_size, args.batch_size,
                          seed=args.seed, cache=False)
        start = time.perf_counter()
        images, labels = next(iter(ds))
        print(f"{split}: first batch {tuple(images.shape)} {images.dtype.name}, "
              f"range [{float(images.numpy().min()):.2f}, {float(images.numpy().max()):.2f}], "
              f"{time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
