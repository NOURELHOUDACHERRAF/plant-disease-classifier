"""Fast tests on small synthetic images (no dataset needed)."""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data  # noqa: E402


@pytest.fixture
def dataset(tmp_path):
    """Three classes of numbered images, nested like the Kaggle dataset."""
    rng = np.random.default_rng(0)
    for kind in ("color", "grayscale"):
        for name in data.QUICK_CLASSES:
            folder = tmp_path / "plantvillage dataset" / kind / name
            folder.mkdir(parents=True)
            for n in range(60):
                pixels = rng.integers(0, 256, (32, 40, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(folder / f"id{n}___XX {n * 25}.JPG")
    return tmp_path


def test_finds_nested_color_folder(dataset):
    assert data.find_dataset_root(dataset).name == "color"


def test_missing_folder_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        data.find_dataset_root(tmp_path / "nope")


def test_image_key_removes_id_copy_and_extension():
    assert data.image_key("ab-12___RS_HL 1757 copy 2.jpg") == "rs_hl 1757"
    assert data.image_key("ab___Common_rust_/RS_Rust 18.JPG".split("/")[1]) == "rs_rust 18"


def test_fallback_keeps_neighbours_and_repeat_photos_together():
    assert data.fallback_group("a 101") == data.fallback_group("a 149")
    assert data.fallback_group("a 149") != data.fallback_group("a 150")
    assert data.fallback_group("gh_hl leaf 387") == data.fallback_group("gh_hl leaf 387.1")
    assert data.fallback_group("leaf 23.7 day 13") == data.fallback_group("leaf 23 day 9")


def test_split_is_grouped_reproducible_and_stratified(dataset):
    _, a, names = data.load_splits(dataset)
    _, b, _ = data.load_splits(dataset)
    _, c, _ = data.load_splits(dataset, seed=7)
    assert data.split_fingerprint(a) == data.split_fingerprint(b) != data.split_fingerprint(c)
    assert (a.groupby("group")["split"].nunique() == 1).all()
    shares = a.groupby("class_name")["split"].value_counts(normalize=True).unstack()
    assert np.allclose(shares[["train", "val", "test"]], [0.70, 0.15, 0.15], atol=0.05)
    assert len(names) == 3


def test_leakage_check_detects_a_shared_leaf(dataset):
    _, df, _ = data.load_splits(dataset)
    index = df.index[df["group"].duplicated(keep=False)][0]
    df.loc[index, "split"] = "test" if df.loc[index, "split"] != "test" else "train"
    with pytest.raises(ValueError):
        data.check_no_leakage(df)


def test_pipeline_shapes_range_and_labels(dataset):
    root, df, _ = data.load_splits(dataset, quick=True)
    ds = data.make_dataset(root, df, "train", image_size=64, batch_size=8)
    images, labels = next(iter(ds))
    assert images.shape == (8, 64, 64, 3) and images.dtype.name == "float32"
    assert 0 <= images.numpy().min() and 0.5 < images.numpy().max() <= 1
    seen = np.concatenate([y.numpy() for _, y in ds])
    expected = df.loc[df["split"] == "train", "label"]
    assert sorted(seen) == sorted(expected)


def test_images_stay_paired_with_their_labels(dataset):
    root, df, _ = data.load_splits(dataset, quick=True)
    for label, name in enumerate(data.QUICK_CLASSES):  # paint each class one flat colour
        for path in df.loc[df["class_name"] == name, "path"]:
            Image.new("RGB", (32, 32), (label * 100,) * 3).save(root / path)
    for images, labels in data.make_dataset(root, df, "train", 32, 8, preprocess=None):
        assert np.allclose(images.numpy().mean((1, 2, 3)), labels.numpy() * 100, atol=2)
