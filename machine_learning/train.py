"""Train one classifier and export its best validation checkpoint and labels."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import tensorflow as tf
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
MODELS = {name: getattr(keras.applications, name) for name in ("MobileNetV2", "ResNet50", "VGG16")}


def split_data(directory):
    rng = random.Random(42)
    folders = sorted(p for p in Path(directory).iterdir() if p.is_dir() and not p.name.startswith("."))
    if len(folders) < 2:
        raise ValueError("Provide at least two class folders")
    train, val, test = [], [], []
    for i, folder in enumerate(folders):
        files = sorted(str(p) for p in folder.rglob("*") if p.is_file()
                       and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if len(files) < 5:
            raise ValueError(f"Need at least five images in {folder}")
        rng.shuffle(files)
        n = max(1, round(len(files) * .15))
        test.extend((p, i) for p in files[:n])
        val.extend((p, i) for p in files[n:2*n])
        train.extend((p, i) for p in files[2*n:])
    return [p.name for p in folders], train, val, test


def dataset(rows, training=False):
    paths, labels = zip(*rows)
    ds = tf.data.Dataset.from_tensor_slices((list(paths), list(labels)))
    if training:
        ds = ds.shuffle(len(rows), seed=42)

    def decode(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, (128, 128), method="lanczos3", antialias=True)
        return tf.clip_by_value(image, 0., 255.) / 255., label

    return ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(1)


def build(name, count, weights="imagenet"):
    layers = keras.layers
    base = MODELS[name](include_top=False, weights=weights, input_shape=(128, 128, 3))
    base.trainable = False
    inputs = keras.Input((128, 128, 3))
    x = layers.RandomFlip("horizontal_and_vertical")(inputs)
    x = layers.RandomRotation(.08, fill_mode="reflect")(x)
    if name == "MobileNetV2":
        x = layers.Rescaling(2., offset=-1.)(x)
    else:
        # Frozen RGB-to-BGR transform with ImageNet mean subtraction.
        kernel = np.eye(3, dtype="float32")[:, ::-1].reshape(1, 1, 3, 3) * 255
        x = layers.Conv2D(3, 1, trainable=False,
                          kernel_initializer=keras.initializers.Constant(kernel),
                          bias_initializer=keras.initializers.Constant([-103.939, -116.779, -123.68]))(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation="relu")(x)
    outputs = layers.Dense(count, activation="softmax")(layers.Dropout(.5)(x))
    return keras.Model(inputs, outputs), base


def train(name, directory, epochs=20, fine_epochs=10):
    keras.utils.set_random_seed(42)
    labels, rows, valid, held = split_data(directory)
    train_ds, val_ds, test_ds = dataset(rows, True), dataset(valid), dataset(held)
    counts = np.bincount([i for _, i in rows])
    weights = {i: len(rows) / (len(labels) * int(n)) for i, n in enumerate(counts)}
    out = ROOT / "machine_learning" / "artifacts" / name
    out.mkdir(parents=True, exist_ok=True)
    path = out / "tea_leaf_disease_model.keras"
    model, base = build(name, len(labels))
    checkpoint = keras.callbacks.ModelCheckpoint(str(path), monitor="val_loss", save_best_only=True)
    histories = []
    for steps, rate in [(epochs, 1e-4), (fine_epochs, 1e-5)]:
        if histories:
            base.trainable = True
            for layer in base.layers[:int(.9 * len(base.layers))]:
                layer.trainable = False
        model.compile(keras.optimizers.Adam(rate), "sparse_categorical_crossentropy", metrics=["accuracy"])
        history = model.fit(train_ds, validation_data=val_ds, epochs=steps, class_weight=weights,
                            callbacks=[checkpoint, keras.callbacks.EarlyStopping(
                                monitor="val_loss", patience=5, restore_best_weights=True)])
        histories.append(history.history)
    best = keras.models.load_model(path, compile=False)
    (out / "class_names.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    from sklearn.metrics import classification_report, confusion_matrix
    truth = [i for _, i in held]
    predicted = best.predict(test_ds).argmax(axis=1)
    print(classification_report(truth, predicted, labels=list(range(len(labels))),
                                target_names=labels, zero_division=0))
    print("Exported to", out)
    return histories, labels, confusion_matrix(truth, predicted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=MODELS)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    train(args.name, args.directory)
