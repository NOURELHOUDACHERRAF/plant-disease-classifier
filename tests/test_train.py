"""End-to-end training tests on the tiny fake dataset."""

import json

import keras
import pandas as pd
import pytest

import models
import train


def test_baseline_structure():
    model = models.build_baseline(38)
    assert model.output_shape == (None, 38)
    convs = [layer for layer in model.layers if isinstance(layer, keras.layers.Conv2D)]
    assert [c.filters for c in convs] == [32, 64, 128, 256]


def test_train_then_resume(dataset, tmp_path):
    args = ["--data-dir", str(dataset), "--output-dir", str(tmp_path / "out"), "--run-name", "r",
            "--quick", "--image-size", "32"]
    run = tmp_path / "out" / "r"

    train.main(args + ["--epochs", "1"])
    steps = int(keras.models.load_model(run / "last.keras").optimizer.iterations.numpy())
    train.main(args + ["--epochs", "2", "--resume"])

    # Resuming adds epoch 2 only, and keeps the optimizer state.
    assert pd.read_csv(run / "history.csv")["epoch"].tolist() == [1, 2]
    assert int(keras.models.load_model(run / "last.keras").optimizer.iterations.numpy()) == 2 * steps
    summary = json.loads((run / "run.json").read_text())
    assert summary["epochs_run"] == 2 and len(summary["class_names"]) == 3
    assert (run / "best.keras").exists() and (run / "curves.png").exists()


def test_early_stopping_remembers_past_epochs():
    callback = train.ResumableEarlyStopping([0.9, 0.5, 0.6, 0.7], patience=5)
    callback.set_model(models.build_baseline(3, 32))
    callback.on_train_begin()
    assert callback.best == 0.5 and callback.wait == 2


def test_full_training_refuses_to_run_without_gpu(dataset, monkeypatch):
    monkeypatch.setattr(train.tf.config, "list_physical_devices", lambda kind: [])
    with pytest.raises(SystemExit, match="No GPU"):
        train.main(["--data-dir", str(dataset)])
