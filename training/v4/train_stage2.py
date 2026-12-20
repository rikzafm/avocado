"""Stage 2: Grouped 4-Fold CV Comparison and Final Model Training for Avocado Ripeness V4.

Compares:
  1. MobileNetV3Large (Xavier Stage 1 -> Multi-Scale Fine-Tuned)
  2. EfficientNetV2B0 (Xavier Stage 1 -> Multi-Scale Fine-Tuned)
  3. EfficientNetV2B0 (ImageNet control -> Multi-Scale Fine-Tuned)
  4. Cleaning / sample-weighting strategies on strict 4-fold fruit-grouped CV

Then trains final models (strictly without touching the 90-image official test set):
  - Track 1 (Xavier + Roboflow Indonesia only — exact same datasets as the Colab notebook)
  - Track 2 (Xavier + Multi-Roboflow: Roboflow Indonesia + Alpukat 4 Class train + Avocado Freshness train)
  - Multi-fold ensemble check vs single best model
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from common_v4 import (
    LABELS,
    ROOT,
    TRAINING_DIR,
    V4_DIR,
    compute_metrics,
    evaluate_all_benchmarks,
    export_tflite_fp16,
    load_external_datasets,
    load_image_rgb,
    load_indo_manifest,
    load_views,
    predict_keras,
    predict_tflite,
)

SEED = 42
BATCH_SIZE = 32
IMG_SIZE = (224, 224)


def set_seeds(seed=SEED):
    tf.keras.utils.set_random_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def load_dev_cache():
    """Load all 1,105 labeled Roboflow Indonesia dev images into RAM (uint8, ~166 MB)."""
    indo = load_indo_manifest()
    dev = [r for r in indo if r["part"] != "test" and r["label"] >= 0]
    cache_path = V4_DIR / "dev_images_cache.npz"
    if cache_path.exists():
        d = np.load(cache_path)
        imgs = d["imgs"]
        views3 = d["views3"]
        if len(imgs) == len(dev):
            return dev, imgs, views3
    print(f"Caching {len(dev)} dev images + 3-view crops...", flush=True)
    views3 = np.stack([load_views(r["path"]).astype(np.uint8) for r in dev], axis=0)
    imgs = views3[:, 0]
    np.savez(cache_path, imgs=imgs, views3=views3)
    return dev, imgs, views3


def make_augmentation():
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.15),
            layers.RandomZoom((-0.20, 0.10)),
            layers.RandomTranslation(0.08, 0.08),
            layers.RandomBrightness(0.12),
            layers.RandomContrast(0.15),
        ],
        name="avocado_aug_v4",
    )


def apply_mixup(x, y, w, alpha=0.2, prob=0.35):
    """Batch MixUp in TF graph for smoother ripeness decision boundaries."""
    do_mix = tf.random.uniform([]) < prob

    def _mix():
        bs = tf.shape(x)[0]
        # Sample Beta(alpha, alpha) via Gamma
        g1 = tf.random.gamma([bs, 1], alpha)
        g2 = tf.random.gamma([bs, 1], alpha)
        lam = g1 / (g1 + g2 + 1e-7)
        lam = tf.maximum(lam, 1.0 - lam)
        idx = tf.random.shuffle(tf.range(bs))
        lam_img = tf.reshape(lam, [bs, 1, 1, 1])
        x_m = x * lam_img + tf.gather(x, idx) * (1.0 - lam_img)
        y_m = y * lam + tf.gather(y, idx) * (1.0 - lam)
        w_m = w * tf.squeeze(lam, axis=1) + tf.gather(w, idx) * (1.0 - tf.squeeze(lam, axis=1))
        return x_m, y_m, w_m

    return tf.cond(do_mix, _mix, lambda: (x, y, w))


def make_train_ds(imgs, labels, weights, batch_size=BATCH_SIZE, use_mixup=True, seed=SEED):
    y_oh = tf.one_hot(labels, len(LABELS)).numpy().astype(np.float32)
    w = np.asarray(weights, dtype=np.float32)
    ds = tf.data.Dataset.from_tensor_slices((imgs, y_oh, w))
    ds = ds.shuffle(buffer_size=len(imgs), seed=seed, reshuffle_each_iteration=True)
    ds = ds.batch(batch_size)
    aug = make_augmentation()

    def _aug(xb, yb, wb):
        xb = tf.cast(xb, tf.float32)
        xb = aug(xb, training=True)
        if use_mixup:
            xb, yb, wb = apply_mixup(xb, yb, wb, alpha=0.2, prob=0.35)
        return xb, yb, wb

    ds = ds.map(_aug, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def build_multiscale_model(backbone_type: str, pretrained: str = "xavier", dropout=0.35):
    """
    Build a TFLite-FP16 compatible multi-scale avocado ripeness classifier.
    Accepts raw RGB float32 [0..255] of shape (224, 224, 3).
    """
    if backbone_type == "mobilenetv3":
        if pretrained == "xavier":
            s1 = keras.models.load_model(
                TRAINING_DIR / "v2" / "stage1_xavier_mobilenetv3.keras", compile=False
            )
            base = next(l for l in s1.layers if isinstance(l, keras.Model))
        else:
            base = keras.applications.MobileNetV3Large(
                input_shape=(224, 224, 3),
                include_top=False,
                weights="imagenet",
                include_preprocessing=True,
            )
        tap_names = ["expanded_conv_5_add", "expanded_conv_11_add", base.layers[-1].name]
        extractor = keras.Model(
            inputs=base.input,
            outputs=[base.get_layer(n).output for n in tap_names],
            name="mobilenetv3_multiscale",
        )
    elif backbone_type == "effnetv2b0":
        if pretrained == "xavier":
            s1_path = V4_DIR / "stage1_xavier_effnetv2b0.keras"
            s1 = keras.models.load_model(s1_path, compile=False)
            base = next(l for l in s1.layers if isinstance(l, keras.Model))
        else:
            base = keras.applications.EfficientNetV2B0(
                input_shape=(224, 224, 3),
                include_top=False,
                weights="imagenet",
                include_preprocessing=True,
            )
        tap_names = ["block3b_add", "block5e_add", "top_activation"]
        extractor = keras.Model(
            inputs=base.input,
            outputs=[base.get_layer(n).output for n in tap_names],
            name="effnetv2b0_multiscale",
        )
    else:
        raise ValueError(f"Unknown backbone_type: {backbone_type}")

    extractor.trainable = False
    inputs = keras.Input(shape=(224, 224, 3), name="input_smartphone")
    f_mid1, f_mid2, f_top = extractor(inputs, training=False)

    p1 = layers.LayerNormalization(name="ln_mid1")(layers.GlobalAveragePooling2D(name="gap_mid1")(f_mid1))
    p2 = layers.LayerNormalization(name="ln_mid2")(layers.GlobalAveragePooling2D(name="gap_mid2")(f_mid2))
    p_top_avg = layers.GlobalAveragePooling2D(name="global_avg_pool")(f_top)
    p_top_max = layers.GlobalMaxPooling2D(name="global_max_pool")(f_top)
    p3 = layers.LayerNormalization(name="ln_top")(layers.Concatenate(name="concat_top")([p_top_avg, p_top_max]))

    x = layers.Concatenate(name="multiscale_concat")([p1, p2, p3])
    x = layers.Dropout(dropout, name="dropout_1")(x)
    x = layers.Dense(
        128,
        activation="swish",
        kernel_regularizer=keras.regularizers.l2(1e-4),
        name="head_dense",
    )(x)
    x = layers.LayerNormalization(name="head_ln")(x)
    x = layers.Dropout(dropout * 0.7, name="dropout_2")(x)
    outputs = layers.Dense(len(LABELS), activation="softmax", name="output_3kelas")(x)

    model = keras.Model(inputs, outputs, name=f"AvocadoV4_{backbone_type}_{pretrained}")
    return model, extractor


def compute_sample_weights(recs, mode="all_weighted"):
    """Compute combined data-quality x inverse-sqrt class weights."""
    if mode == "all_weighted":
        q_map = {"keep": 1.0, "export_copy": 0.65, "ambiguous_series": 0.20, "minority_label": 0.10}
    elif mode == "clean_plus_copies":
        q_map = {"keep": 1.0, "export_copy": 0.65, "ambiguous_series": 0.0, "minority_label": 0.0}
    elif mode == "clean_only":
        q_map = {"keep": 1.0, "export_copy": 0.0, "ambiguous_series": 0.0, "minority_label": 0.0}
    elif mode == "uniform":
        q_map = {"keep": 1.0, "export_copy": 1.0, "ambiguous_series": 1.0, "minority_label": 1.0}
    else:
        raise ValueError(mode)

    keep_idx = []
    q_weights = []
    for i, r in enumerate(recs):
        qw = q_map.get(r.get("decision", "keep"), 1.0)
        if qw > 0:
            keep_idx.append(i)
            q_weights.append(qw)

    labels = np.array([recs[i]["label"] for i in keep_idx], dtype=np.int32)
    counts = Counter(labels.tolist())
    total = len(labels)
    cls_w = {c: (total / (len(LABELS) * max(counts[c], 1))) ** 0.5 for c in range(len(LABELS))}
    weights = np.array([qw * cls_w[lbl] for qw, lbl in zip(q_weights, labels)], dtype=np.float32)
    weights /= weights.mean()
    return np.array(keep_idx, dtype=np.int32), weights


def train_single_model(
    tr_imgs,
    tr_labels,
    tr_weights,
    val_imgs,
    val_labels,
    backbone_type="effnetv2b0",
    pretrained="xavier",
    warmup_epochs=5,
    ft_epochs=16,
    unfreeze_frac=0.50,
    lr_head=1.5e-3,
    lr_ft=2.5e-4,
    label_smoothing=0.08,
    use_mixup=True,
    seed=SEED,
    val_views3=None,
    tag="",
):
    set_seeds(seed)
    model, extractor = build_multiscale_model(backbone_type, pretrained=pretrained)
    loss_fn = keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)

    # Phase 2A: Warmup head
    ds_tr = make_train_ds(tr_imgs, tr_labels, tr_weights, use_mixup=False, seed=seed)
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr_head, weight_decay=1e-4),
        loss=loss_fn,
        weighted_metrics=["accuracy"],
    )
    model.fit(ds_tr, epochs=warmup_epochs, verbose=0)

    # Phase 2B: Unfreeze upper backbone (keep BatchNorm frozen for stability!)
    extractor.trainable = True
    cut = int(len(extractor.layers) * (1.0 - unfreeze_frac))
    for layer in extractor.layers[:cut]:
        layer.trainable = False
    for layer in extractor.layers[cut:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    steps_per_epoch = math.ceil(len(tr_imgs) / BATCH_SIZE)
    lr_sched = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=lr_ft,
        decay_steps=ft_epochs * steps_per_epoch,
        alpha=0.04,
    )
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr_sched, weight_decay=2e-4),
        loss=loss_fn,
        weighted_metrics=["accuracy"],
    )

    ds_tr_ft = make_train_ds(tr_imgs, tr_labels, tr_weights, use_mixup=use_mixup, seed=seed + 17)
    val_x = val_imgs.astype(np.float32) if val_imgs is not None else None

    best_score = -1.0
    best_weights = None
    best_ep = 0

    for ep in range(1, ft_epochs + 1):
        model.fit(ds_tr_ft, epochs=1, verbose=0)
        if val_x is not None:
            vp = predict_keras(model, val_x)
            m = compute_metrics(val_labels, vp)
            # Rank by macro F1 (primary) + small tie-breaker on accuracy - log_loss
            score = m["macro_f1"] + 0.05 * m["accuracy"] - 0.01 * m["log_loss"]
            if score > best_score:
                best_score = score
                best_weights = model.get_weights()
                best_ep = ep
            if ep in (1, 5, 10, ft_epochs) or ep == best_ep:
                print(
                    f"    [{tag} ep {ep:2d}/{ft_epochs}] val_acc={m['accuracy']*100:5.2f}% "
                    f"val_f1={m['macro_f1']*100:5.2f}% loss={m['log_loss']:.3f}"
                    + (" *BEST*" if ep == best_ep else ""),
                    flush=True,
                )

    if best_weights is not None:
        model.set_weights(best_weights)

    val_metrics_1 = None
    val_metrics_3 = None
    val_p1 = None
    val_p3 = None
    if val_x is not None:
        val_p1 = predict_keras(model, val_x)
        val_metrics_1 = compute_metrics(val_labels, val_p1)
        if val_views3 is not None:
            flat = val_views3.reshape(-1, 224, 224, 3).astype(np.float32)
            val_p3 = predict_keras(model, flat).reshape(len(val_labels), 3, 3).mean(axis=1)
            val_metrics_3 = compute_metrics(val_labels, val_p3)

    return model, {
        "best_epoch": best_ep,
        "val_1view": val_metrics_1,
        "val_3view": val_metrics_3,
        "val_p1": val_p1,
        "val_p3": val_p3,
    }


def run_cv_suite():
    dev, imgs, views3 = load_dev_cache()
    labels_all = np.array([r["label"] for r in dev], dtype=np.int32)
    folds_all = np.array([r["fold"] for r in dev], dtype=np.int32)
    clean_mask = np.array([r["decision"] == "keep" for r in dev], dtype=bool)

    configs = [
        ("mobilenetv3_xavier_weighted", "mobilenetv3", "xavier", "all_weighted", 0.50, 16),
        ("effnetv2b0_xavier_weighted", "effnetv2b0", "xavier", "all_weighted", 0.50, 16),
        ("effnetv2b0_xavier_clean_copies", "effnetv2b0", "xavier", "clean_plus_copies", 0.50, 16),
        ("effnetv2b0_imagenet_weighted", "effnetv2b0", "imagenet", "all_weighted", 0.50, 16),
    ]

    results = {}
    out_path = V4_DIR / "cv_comparison.json"
    if out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))

    for cfg_name, bb, pre, mode, unfreeze, ft_ep in configs:
        if cfg_name in results:
            print(f"[SKIP] {cfg_name} already completed.", flush=True)
            continue
        t0 = time.perf_counter()
        print(f"\n=== Running 4-fold Grouped CV: {cfg_name} ===", flush=True)
        oof_p1 = np.zeros((len(dev), len(LABELS)), dtype=np.float32)
        oof_p3 = np.zeros((len(dev), len(LABELS)), dtype=np.float32)
        fold_f1_1, fold_f1_3, best_epochs = [], [], []

        for f in range(4):
            val_idx = np.where(folds_all == f)[0]
            tr_pool_idx = np.where(folds_all != f)[0]
            tr_pool_recs = [dev[i] for i in tr_pool_idx]
            rel_keep, tr_w = compute_sample_weights(tr_pool_recs, mode=mode)
            tr_idx = tr_pool_idx[rel_keep]

            _, info = train_single_model(
                imgs[tr_idx],
                labels_all[tr_idx],
                tr_w,
                imgs[val_idx],
                labels_all[val_idx],
                backbone_type=bb,
                pretrained=pre,
                ft_epochs=ft_ep,
                unfreeze_frac=unfreeze,
                seed=SEED + f * 10,
                val_views3=views3[val_idx],
                tag=f"{cfg_name}:F{f}",
            )
            oof_p1[val_idx] = info["val_p1"]
            oof_p3[val_idx] = info["val_p3"]
            fold_f1_1.append(info["val_1view"]["macro_f1"])
            fold_f1_3.append(info["val_3view"]["macro_f1"])
            best_epochs.append(info["best_epoch"])
            keras.backend.clear_session()

        m_all_1 = compute_metrics(labels_all, oof_p1)
        m_all_3 = compute_metrics(labels_all, oof_p3)
        m_cln_1 = compute_metrics(labels_all[clean_mask], oof_p1[clean_mask])
        m_cln_3 = compute_metrics(labels_all[clean_mask], oof_p3[clean_mask])
        elapsed = time.perf_counter() - t0

        results[cfg_name] = {
            "backbone": bb,
            "pretrained": pre,
            "mode": mode,
            "best_epochs": best_epochs,
            "mean_best_epoch": float(np.mean(best_epochs)),
            "mean_fold_f1_1view": float(np.mean(fold_f1_1)),
            "mean_fold_f1_3view": float(np.mean(fold_f1_3)),
            "oof_all1105_1view": m_all_1,
            "oof_all1105_3view": m_all_3,
            "oof_clean598_1view": m_cln_1,
            "oof_clean598_3view": m_cln_3,
            "elapsed_sec": elapsed,
        }
        np.savez(V4_DIR / f"oof_{cfg_name}.npz", p1=oof_p1, p3=oof_p3)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(
            f">>> {cfg_name} DONE ({elapsed/60:.1f} min) | "
            f"All1105 1v={m_all_1['accuracy']*100:.2f}% (F1 {m_all_1['macro_f1']*100:.2f}%) | "
            f"3v={m_all_3['accuracy']*100:.2f}% (F1 {m_all_3['macro_f1']*100:.2f}%) | "
            f"Clean598 3v={m_cln_3['accuracy']*100:.2f}% (F1 {m_cln_3['macro_f1']*100:.2f}%)",
            flush=True,
        )


def train_final_models(backbone_type, pretrained, mode, ft_epochs):
    """
    Train final production candidates (NEVER touching the 90-image official test set):
      1. Track 1: Xavier + Roboflow Indonesia only (exact same 2 datasets as the Colab notebook)
      2. Track 2: Xavier + Multi-Roboflow (Roboflow Indonesia + Mega train + Truports train)
    """
    dev, imgs, views3 = load_dev_cache()
    labels_all = np.array([r["label"] for r in dev], dtype=np.int32)
    rel_keep, tr_w = compute_sample_weights(dev, mode=mode)
    tr_imgs = imgs[rel_keep]
    tr_labels = labels_all[rel_keep]

    print(
        f"\n=== Training Final Track 1 (Xavier + Roboflow Indonesia) | "
        f"bb={backbone_type}, pre={pretrained}, mode={mode}, n={len(tr_imgs)}, ft_epochs={ft_epochs} ===",
        flush=True,
    )
    m_t1, _ = train_single_model(
        tr_imgs,
        tr_labels,
        tr_w,
        val_imgs=None,
        val_labels=None,
        backbone_type=backbone_type,
        pretrained=pretrained,
        warmup_epochs=6,
        ft_epochs=ft_epochs,
        unfreeze_frac=0.50,
        seed=SEED,
        tag="Track1_Final",
    )
    t1_keras = V4_DIR / f"v4_track1_{backbone_type}.keras"
    t1_tflite = V4_DIR / f"v4_track1_{backbone_type}_fp16.tflite"
    m_t1.save(t1_keras)
    export_tflite_fp16(m_t1, t1_tflite)

    def make_tflite_fn(path):
        def fn(views_arr):
            n = len(views_arr)
            flat = views_arr.reshape(-1, 224, 224, 3)
            probs, _ = predict_tflite(path, flat)
            probs = probs.reshape(n, 3, 3)
            return probs[:, 0], probs.mean(axis=1)
        return fn

    bench_t1 = evaluate_all_benchmarks(
        make_tflite_fn(t1_tflite), f"V4_Track1_{backbone_type}_FP16", include_external_train=False
    )
    keras.backend.clear_session()

    # Track 2: Add official Roboflow train splits from Mega (75 imgs) and Truports (131 imgs)
    ext = load_external_datasets()
    mega_tr = [r for r in ext["mega"] if r["split"] == "train"]
    tru_tr = [r for r in ext["truports"] if r["split"] == "train"]
    ext_imgs = np.stack(
        [load_image_rgb(r["bytes"]).astype(np.uint8) for r in (mega_tr + tru_tr)], axis=0
    )
    ext_labels = np.array([r["label"] for r in (mega_tr + tru_tr)], dtype=np.int32)
    # Give Indonesian real-world (mega_tr) strong weight (1.5) and truports moderate weight (0.7)
    ext_w = np.array([1.5] * len(mega_tr) + [0.7] * len(tru_tr), dtype=np.float32)

    all_imgs_t2 = np.concatenate([tr_imgs, ext_imgs], axis=0)
    all_labels_t2 = np.concatenate([tr_labels, ext_labels], axis=0)
    all_w_t2 = np.concatenate([tr_w, ext_w], axis=0)
    all_w_t2 /= all_w_t2.mean()

    print(
        f"\n=== Training Final Track 2 (Xavier + Multi-Roboflow: Indo={len(tr_imgs)} + Mega_tr={len(mega_tr)} + Truports_tr={len(tru_tr)}) ===",
        flush=True,
    )
    m_t2, _ = train_single_model(
        all_imgs_t2,
        all_labels_t2,
        all_w_t2,
        val_imgs=None,
        val_labels=None,
        backbone_type=backbone_type,
        pretrained=pretrained,
        warmup_epochs=6,
        ft_epochs=ft_epochs,
        unfreeze_frac=0.50,
        seed=SEED + 99,
        tag="Track2_MultiRoboflow",
    )
    t2_keras = V4_DIR / f"v4_track2_multiroboflow_{backbone_type}.keras"
    t2_tflite = V4_DIR / f"v4_track2_multiroboflow_{backbone_type}_fp16.tflite"
    m_t2.save(t2_keras)
    export_tflite_fp16(m_t2, t2_tflite)

    bench_t2 = evaluate_all_benchmarks(
        make_tflite_fn(t2_tflite),
        f"V4_Track2_MultiRoboflow_{backbone_type}_FP16",
        include_external_train=True,
    )
    keras.backend.clear_session()

    summary = {"track1": bench_t1, "track2": bench_t2}
    (V4_DIR / f"final_benchmarks_{backbone_type}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    for k, r in summary.items():
        print(f"\n=== {r['name']} ===")
        for bk, m in r.items():
            if isinstance(m, dict) and "accuracy" in m:
                print(
                    f"  {bk:28s}: {m['correct']:3d}/{m['n']:3d} "
                    f"acc={m['accuracy']*100:6.2f}%  macroF1={m['macro_f1']*100:6.2f}%"
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["cv", "final"], required=True)
    parser.add_argument("--backbone", default="effnetv2b0")
    parser.add_argument("--pretrained", default="xavier")
    parser.add_argument("--weight-mode", default="all_weighted")
    parser.add_argument("--ft-epochs", type=int, default=14)
    args = parser.parse_args()
    if args.mode == "cv":
        run_cv_suite()
    else:
        train_final_models(args.backbone, args.pretrained, args.weight_mode, args.ft_epochs)
