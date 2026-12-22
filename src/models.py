"""Model definitions. Phase 2: the baseline CNN, trained from scratch."""

import keras
from keras import layers

BASELINE_FILTERS = (32, 64, 128, 256)


def build_baseline(num_classes, image_size=224, filters=BASELINE_FILTERS,
                   dense_units=128, dropout=0.5):
    """Convolution blocks with doubling filters, then a small dense head.

    Each block is Conv2D + ReLU (detect patterns) then MaxPool2D (halve the size).

    GlobalAveragePooling2D averages each feature map to one number. With Flatten, the
    first dense layer would need 14 * 14 * 256 * 128 = 6.4M weights and overfit easily.
    """
    inputs = keras.Input((image_size, image_size, 3))
    x = inputs
    for i, n in enumerate(filters, start=1):
        x = layers.Conv2D(n, 3, padding="same", activation="relu", name=f"block{i}_conv")(x)
        x = layers.MaxPool2D(name=f"block{i}_pool")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    # Softmax stays in float32: float16 is not precise enough for small probabilities.
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs, name="baseline")


MODELS = {"baseline": build_baseline}
