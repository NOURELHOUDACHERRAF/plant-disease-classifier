"""Train a model and save everything needed to compare it later.

Local check (CPU, tiny subset):
    python src/train.py --data-dir data/PlantVillage-Dataset/raw/color --quick
Full training runs on Kaggle: see notebooks/train_kaggle.ipynb.

Files written to <output-dir>/<run-name>/:
    best.keras    model with the lowest validation loss (the one to use)
    last.keras    model after the last finished epoch (used by --resume)
    history.csv   metrics per epoch
    curves.png    learning curves
    run.json      hyperparameters, best results, parameter count, training time
"""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import keras
import matplotlib
matplotlib.use("Agg")  # save figures without needing a screen
import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf

import data
from models import MODELS


# --------------------------------------------------------------------------- #
# Callbacks
# --------------------------------------------------------------------------- #
class SaveProgress(keras.callbacks.Callback):
    """After every epoch, save the model (with optimizer state) and the history."""

    def __init__(self, run_dir, rows):
        super().__init__()
        self.run_dir, self.rows = run_dir, rows

    def on_epoch_begin(self, epoch, logs=None):
        self.start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.rows.append({"epoch": epoch + 1, **{k: float(v) for k, v in logs.items()},
                          "seconds": round(time.perf_counter() - self.start, 1)})
        # Write to a temporary file first: if the session dies while saving,
        # the previous checkpoint is still intact.
        temporary = self.run_dir / "last_tmp.keras"
        pd.DataFrame(self.rows).to_csv(self.run_dir / "history.csv", index=False)
        self.model.save(temporary)
        os.replace(temporary, self.run_dir / "last.keras")


class ResumableEarlyStopping(keras.callbacks.EarlyStopping):
    """EarlyStopping that remembers earlier epochs when training is resumed."""

    def __init__(self, past_losses, **kwargs):
        super().__init__(monitor="val_loss", mode="min", verbose=1, **kwargs)
        self.past_losses = past_losses

    def on_train_begin(self, logs=None):
        super().on_train_begin(logs)
        if self.past_losses:
            self.best = min(self.past_losses)
            self.best_epoch = self.past_losses.index(self.best)
            self.wait = len(self.past_losses) - 1 - self.best_epoch


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def load_progress(run_dir, steps_per_epoch):
    """Return (model, history rows) from an interrupted run."""
    model = keras.models.load_model(run_dir / "last.keras")
    epochs_done = int(model.optimizer.iterations.numpy()) // steps_per_epoch
    rows = pd.read_csv(run_dir / "history.csv").to_dict("records")
    # The history is written just before the model, so it can be one epoch ahead.
    return model, rows[:epochs_done]


def estimate_epoch_time(model, train_ds, val_ds, steps=30, warmup=5):
    """Time a few real training steps and extrapolate to one epoch."""
    steps = min(steps, len(train_ds) - 1)
    warmup = min(warmup, steps - 1)
    for i, (images, labels) in enumerate(train_ds.take(steps)):
        if i == warmup:  # the first steps include compilation, so don't count them
            start = time.perf_counter()
        model.train_on_batch(images, labels)
    per_step = (time.perf_counter() - start) / (steps - warmup)
    # Validation has no backward pass, so counting it at full cost is an upper bound.
    minutes = per_step * (len(train_ds) + len(val_ds)) / 60
    print(f"{per_step * 1000:.0f} ms/step -> about {minutes:.1f} min per epoch "
          "(first epoch; later ones read from the cache and should be faster)")


def plot_history(history, path, title):
    """Loss and accuracy, training vs validation, with the best epoch marked."""
    best = history.loc[history["val_loss"].idxmin(), "epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ("loss", "accuracy")):
        for column, label, color in ((metric, "Training", "#257de0"),
                                     (f"val_{metric}", "Validation", "#f47230")):
            ax.plot(history["epoch"], history[column], color=color, linewidth=2,
                    marker="o", markersize=5, label=label)
        ax.axvline(best, color="#666666", linewidth=1.5, linestyle=(0, (4, 3)),
                   label=f"Best epoch ({best:.0f})", zorder=0)
        ax.set_title(metric.capitalize(), loc="left", fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, colors="#666666")
    axes[0].legend(frameon=False)
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train a plant disease classifier.")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--model", choices=sorted(MODELS), default="baseline")
    p.add_argument("--output-dir", default="models")
    p.add_argument("--run-name", help="default: the model name")
    p.add_argument("--quick", action="store_true", help="3 classes, ~100 images, 1 epoch")
    p.add_argument("--resume", action="store_true", help="continue an interrupted run")
    p.add_argument("--estimate", action="store_true", help="only estimate the time per epoch")
    p.add_argument("--epochs", type=int, help="maximum epochs (default 30, or 1 with --quick)")
    p.add_argument("--batch-size", type=int, default=data.BATCH_SIZE)
    p.add_argument("--image-size", type=int, default=data.IMAGE_SIZE)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--patience", type=int, default=5, help="early stopping patience")
    p.add_argument("--seed", type=int, default=data.SEED)
    args = p.parse_args(argv)
    args.epochs = args.epochs or (1 if args.quick else 30)
    args.run_name = args.run_name or args.model + ("_quick" if args.quick else "")
    return args


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def main(argv=None):
    args = parse_args(argv)
    keras.utils.set_random_seed(args.seed)

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus and not (args.quick or args.estimate):
        raise SystemExit("No GPU found. Run full training on Kaggle, or add --quick.")
    # Mixed precision: compute in float16 (faster on GPU), keep weights in float32.
    precision = "mixed_float16" if gpus else "float32"
    keras.mixed_precision.set_global_policy(precision)

    run_dir = Path(args.output_dir) / args.run_name
    if not args.resume and not args.estimate and (run_dir / "history.csv").exists() and not args.quick:
        raise SystemExit(f"{run_dir} already has results. Use --resume or another --run-name.")

    root, df, class_names = data.load_splits(args.data_dir, quick=args.quick, seed=args.seed)
    fingerprint = data.split_fingerprint(df)
    print(f"{len(df)} images, {len(class_names)} classes, split {fingerprint}, "
          f"{len(gpus)} GPU(s), {precision}")
    train_ds, val_ds = (
        data.make_dataset(root, df, split, args.image_size, args.batch_size,
                          seed=args.seed, cache=not args.estimate)
        for split in ("train", "val"))

    rows = []
    if args.resume:
        model, rows = load_progress(run_dir, len(train_ds))
        print(f"Resuming after epoch {len(rows)}")
    else:
        model = MODELS[args.model](len(class_names), args.image_size, dropout=args.dropout)
        model.compile(optimizer=keras.optimizers.Adam(args.learning_rate),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    if args.estimate:
        estimate_epoch_time(model, train_ds, val_ds)
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    past_losses = [r["val_loss"] for r in rows]
    model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs, initial_epoch=len(rows), verbose=2,
        callbacks=[
            # Keep the best model, judged on validation data (never on the test set).
            keras.callbacks.ModelCheckpoint(
                run_dir / "best.keras", monitor="val_loss", mode="min", save_best_only=True,
                initial_value_threshold=min(past_losses, default=None)),
            # Lower the learning rate when validation loss stops improving...
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
            SaveProgress(run_dir, rows),
            # ...and stop if that does not help either.
            ResumableEarlyStopping(past_losses, patience=args.patience),
            keras.callbacks.TerminateOnNaN(),
        ])

    history = pd.DataFrame(rows)
    plot_history(history, run_dir / "curves.png", f"{args.run_name}: learning curves")
    best = history.loc[history["val_loss"].idxmin()]
    summary = {
        "args": vars(args),
        "class_names": class_names,
        "split_fingerprint": fingerprint,
        "parameters": model.count_params(),
        "epochs_run": len(history),
        "best_epoch": int(best["epoch"]),
        "best_val_loss": float(best["val_loss"]),
        "best_val_accuracy": float(best["val_accuracy"]),
        "training_minutes": round(float(history["seconds"].sum()) / 60, 2),
        "device": gpus and tf.config.experimental.get_device_details(gpus[0]).get("device_name") or "CPU",
        "versions": {"python": platform.python_version(), "tensorflow": tf.__version__,
                     "keras": keras.__version__},
    }
    (run_dir / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Best epoch {summary['best_epoch']}: val_loss {summary['best_val_loss']:.4f}, "
          f"val_accuracy {summary['best_val_accuracy']:.4f}. Saved to {run_dir}")


if __name__ == "__main__":
    main()
