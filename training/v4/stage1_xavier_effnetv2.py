"""Stage 1: Pretrain EfficientNetV2B0 on Xavier Hass Avocado Ripening Dataset (5 stages).

Uses strict fruit-level (sample_id) splitting so zero fruit leaks between train and val.
Uses balanced per-epoch sampling across all 5 ripeness stages, AdamW + CosineDecay,
and label smoothing for stronger ripeness representations than the original notebook.
"""
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from common_v4 import V4_DIR, load_xavier_records

SEED = 42
tf.keras.utils.set_random_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
AUTOTUNE = tf.data.AUTOTUNE
OUT_MODEL = V4_DIR / "stage1_xavier_effnetv2b0.keras"
OUT_LOG = V4_DIR / "stage1_xavier_effnetv2b0.json"


def split_xavier_by_fruit(records, val_frac=0.15, seed=SEED):
    rng = random.Random(seed)
    by_group = defaultdict(set)
    for r in records:
        by_group[r["storage_group"]].add(r["sample_id"])

    val_samples = set()
    for grp, sids in sorted(by_group.items()):
        sids_list = sorted(sids)
        rng.shuffle(sids_list)
        n_val = max(1, int(round(len(sids_list) * val_frac)))
        val_samples.update(sids_list[:n_val])

    train_recs = [r for r in records if r["sample_id"] not in val_samples]
    val_recs = [r for r in records if r["sample_id"] in val_samples]
    assert set(r["sample_id"] for r in train_recs).isdisjoint(
        set(r["sample_id"] for r in val_recs)
    )
    return train_recs, val_recs


def make_balanced_epoch_paths(train_recs, per_class=700, seed=SEED):
    rng = random.Random(seed)
    by_cls = defaultdict(list)
    for r in train_recs:
        by_cls[r["stage"]].append(r)
    selected = []
    for cls in range(5):
        pool = by_cls[cls]
        if len(pool) >= per_class:
            selected.extend(rng.sample(pool, per_class))
        else:
            selected.extend(rng.choices(pool, k=per_class))
    rng.shuffle(selected)
    return [str(r["path"]) for r in selected], [r["stage"] for r in selected]


def build_tf_dataset(paths, labels, num_classes=5, shuffle=False, augment=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(paths), 4096), seed=SEED)

    def _load(path, label):
        raw = tf.io.read_file(path)
        img = tf.image.decode_jpeg(raw, channels=3)
        img = tf.image.resize(img, IMG_SIZE, method="bilinear")
        img = tf.cast(img, tf.float32)
        y_oh = tf.one_hot(label, num_classes)
        return img, y_oh

    ds = ds.map(_load, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE)

    if augment:
        aug = keras.Sequential(
            [
                layers.RandomFlip("horizontal_and_vertical"),
                layers.RandomRotation(0.15),
                layers.RandomZoom((-0.15, 0.10)),
                layers.RandomTranslation(0.08, 0.08),
                layers.RandomBrightness(0.12),
                layers.RandomContrast(0.15),
            ],
            name="xavier_aug",
        )
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)

    return ds.prefetch(AUTOTUNE)


def build_stage1_model(num_classes=5):
    inputs = keras.Input(shape=(224, 224, 3), name="input_rgb")
    backbone = keras.applications.EfficientNetV2B0(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
        include_preprocessing=True,
    )
    backbone.trainable = False
    x = backbone(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output_classes")(x)
    model = keras.Model(inputs, outputs, name="EfficientNetV2B0_Xavier_5cls")
    return model, backbone


def main():
    t_start = time.perf_counter()
    records = load_xavier_records()
    train_recs, val_recs = split_xavier_by_fruit(records, val_frac=0.15, seed=SEED)
    print(
        f"Xavier split: train={len(train_recs)} imgs ({len({r['sample_id'] for r in train_recs})} fruits), "
        f"val={len(val_recs)} imgs ({len({r['sample_id'] for r in val_recs})} fruits)",
        flush=True,
    )

    # Validation dataset (fixed 1,000 stratified images across unseen fruits for fast accurate monitoring)
    val_paths, val_labels = make_balanced_epoch_paths(val_recs, per_class=200, seed=SEED)
    ds_val = build_tf_dataset(val_paths, val_labels, shuffle=False, augment=False)
    ds_val_full = build_tf_dataset(
        [str(r["path"]) for r in val_recs],
        [r["stage"] for r in val_recs],
        shuffle=False,
        augment=False,
    )

    model, backbone = build_stage1_model(num_classes=5)
    loss_fn = keras.losses.CategoricalCrossentropy(label_smoothing=0.05)

    # Phase 1A: Warmup head (3 epochs, 3,500 balanced imgs/epoch)
    print("\n--- Stage 1A: EfficientNetV2B0 Warmup Head (3 epochs) ---", flush=True)
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=2e-3, weight_decay=1e-4),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    history = []
    for ep in range(1, 4):
        tr_paths, tr_labels = make_balanced_epoch_paths(train_recs, per_class=700, seed=SEED + ep)
        ds_tr = build_tf_dataset(tr_paths, tr_labels, shuffle=True, augment=True)
        h = model.fit(ds_tr, validation_data=ds_val, epochs=1, verbose=2)
        rec = {
            "phase": "1A",
            "epoch": ep,
            "loss": float(h.history["loss"][0]),
            "acc": float(h.history["accuracy"][0]),
            "val_loss": float(h.history["val_loss"][0]),
            "val_acc": float(h.history["val_accuracy"][0]),
        }
        history.append(rec)
        print(f"  [1A ep {ep}] acc={rec['acc']:.4f} val_acc={rec['val_acc']:.4f}", flush=True)

    # Phase 1B: Unfreeze top 60% of EfficientNetV2B0 (keep BatchNorm frozen)
    print("\n--- Stage 1B: EfficientNetV2B0 Fine-Tuning (8 epochs) ---", flush=True)
    backbone.trainable = True
    cut = int(len(backbone.layers) * 0.40)
    for layer in backbone.layers[:cut]:
        layer.trainable = False
    for layer in backbone.layers[cut:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    trainable_cnt = sum(1 for l in backbone.layers if l.trainable)
    print(f"Backbone trainable layers: {trainable_cnt} / {len(backbone.layers)}", flush=True)

    n_epochs = 8
    steps_per_epoch = math.ceil((700 * 5) / BATCH_SIZE)
    lr_sched = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=3e-4,
        decay_steps=n_epochs * steps_per_epoch,
        alpha=0.05,
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr_sched, weight_decay=1e-4),
        loss=loss_fn,
        metrics=["accuracy"],
    )

    best_val_acc = -1.0
    for ep in range(1, n_epochs + 1):
        tr_paths, tr_labels = make_balanced_epoch_paths(train_recs, per_class=700, seed=SEED + 100 + ep)
        ds_tr = build_tf_dataset(tr_paths, tr_labels, shuffle=True, augment=True)
        h = model.fit(ds_tr, validation_data=ds_val, epochs=1, verbose=2)
        rec = {
            "phase": "1B",
            "epoch": ep,
            "loss": float(h.history["loss"][0]),
            "acc": float(h.history["accuracy"][0]),
            "val_loss": float(h.history["val_loss"][0]),
            "val_acc": float(h.history["val_accuracy"][0]),
        }
        history.append(rec)
        if rec["val_acc"] > best_val_acc:
            best_val_acc = rec["val_acc"]
            model.save(OUT_MODEL)
            tag = " *BEST*"
        else:
            tag = ""
        print(f"  [1B ep {ep}/{n_epochs}] acc={rec['acc']:.4f} val_acc={rec['val_acc']:.4f}{tag}", flush=True)

    best_model = keras.models.load_model(OUT_MODEL)
    full_loss, full_acc = best_model.evaluate(ds_val_full, verbose=0)
    elapsed = time.perf_counter() - t_start
    summary = {
        "model": str(OUT_MODEL),
        "best_val_balanced_acc": best_val_acc,
        "full_val_loss": float(full_loss),
        "full_val_acc": float(full_acc),
        "val_n": len(val_recs),
        "elapsed_sec": elapsed,
        "history": history,
    }
    OUT_LOG.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\nStage 1 DONE in {elapsed/60:.1f} min | Full unseen-fruit Xavier val acc = {full_acc*100:.2f}% ({len(val_recs)} imgs)",
        flush=True,
    )


if __name__ == "__main__":
    main()
