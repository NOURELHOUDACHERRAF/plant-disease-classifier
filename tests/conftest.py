"""Shared test setup: makes src/ importable and builds a tiny fake dataset."""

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
