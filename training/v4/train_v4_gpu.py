"""GPU-accelerated V4 training pipeline using AMD ROCm PyTorch + Keras 3 (torch backend).

Runs 100% on AMD Radeon RX 9070 XT via PyTorch ROCm 7.2.1 while producing standard
Keras 3 (.keras) models that export with ~1e-6 numerical parity to TensorFlow Lite FP16
for direct drop-in compatibility with inference.py.

Modes:
  --mode stage1   : Pretrain backbone on Xavier 5-stage Hass dataset (fruit-level split)
  --mode cv       : Run strict 4-fold fruit-grouped CV on Roboflow Indonesia (1,105 dev imgs)
  --mode final    : Train final Track 1 (Xavier + Roboflow Indo) and Track 2 (Xavier + Multi-Roboflow)
"""
import argparse
import csv
import json
import math
import os
import random
import time
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

os.environ["KERAS_BACKEND"] = "torch"

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from torchvision.transforms.v2 import functional as TVF
import keras
from keras import layers

ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = ROOT / "training"
V4_DIR = TRAINING_DIR / "v4"
V4_DIR.mkdir(parents=True, exist_ok=True)

ROBOFLOW_INDO_DIR = ROOT / "dataset" / "roboflow_indonesia"
XAVIER_DIR = ROOT / "dataset" / "xavier_dataset"
XAVIER_IMG_DIR = XAVIER_DIR / "xavier_dataset"
XAVIER_XLSX = XAVIER_DIR / "Avocado Ripening Dataset.xlsx"
EXTERNAL_DIR = ROOT / "dataset" / "external"

LABELS = ["Matang", "Mentah", "TerlaluMatang"]
LABEL_TO_IDX = {name: i for i, name in enumerate(LABELS)}
IMG_SIZE = (224, 224)
SEED = 42


def get_device():
    assert torch.cuda.is_available(), "ROCm GPU not detected!"
    dev = torch.device("cuda")
    name = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[GPU] Using {name} ({vram:.1f} GB VRAM) | Torch {torch.__version__} | Keras {keras.__version__}", flush=True)
    return dev


def set_seeds(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    keras.utils.set_random_seed(seed)


def load_image_rgb(path_or_bytes, size=IMG_SIZE) -> np.ndarray:
    if isinstance(path_or_bytes, (bytes, bytearray)):
        import io
        src = Image.open(io.BytesIO(path_or_bytes))
    else:
        src = Image.open(path_or_bytes)
    with src:
        rgba = ImageOps.exif_transpose(src).convert("RGBA")
        img = Image.new("RGB", rgba.size, "white")
        img.paste(rgba, mask=rgba.getchannel("A"))
    return np.asarray(img.resize(size, Image.Resampling.BILINEAR), dtype=np.uint8)


def load_indo_manifest():
    manifest_path = TRAINING_DIR / "v2" / "manifest.csv"
    audit_path = ROOT / "dataset" / "indonesia_clean_v3" / "audit.csv"
    m_rows = list(csv.DictReader(manifest_path.open(encoding="utf-8")))
    a_rows = list(csv.DictReader(audit_path.open(encoding="utf-8")))
    assert len(m_rows) == len(a_rows) == 1200
    records = []
    for m, a in zip(m_rows, a_rows):
        cls = m["class"]
        records.append({
            "part": m["part"],
            "filename": m["filename"],
            "path": ROBOFLOW_INDO_DIR / m["part"] / m["filename"],
            "class": cls,
            "label": LABEL_TO_IDX[cls] if cls else -1,
            "group": int(m["group"]),
            "fold": int(m["fold"]),
            "decision": a["decision"],
            "series": a["series"],
            "sha256": m["sha256"],
        })
    return records


def load_dev_cache():
    indo = load_indo_manifest()
    dev = [r for r in indo if r["part"] != "test" and r["label"] >= 0]
    cache_path = V4_DIR / "dev_images_cache.npz"
    d = np.load(cache_path)
    imgs = d["imgs"]
    views3 = d["views3"]
    assert len(imgs) == len(dev)
    return dev, imgs, views3


def load_xavier_records():
    with zipfile.ZipFile(XAVIER_XLSX) as z:
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        ss = [
            "".join(t.text or "" for t in si.findall(".//s:t", ns))
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("s:si", ns)
        ]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        rows = []
        for row in sheet.findall(".//s:sheetData/s:row", ns):
            vals = []
            for c in row.findall("s:c", ns):
                v = c.find("s:v", ns)
                val = v.text if v is not None else ""
                if c.attrib.get("t") == "s" and val != "":
                    val = ss[int(val)]
                vals.append(val)
            rows.append(vals)
    records = []
    for r in rows[1:]:
        if len(r) < 6:
            continue
        fname, ts, group, sample, day, stage = r[:6]
        p = XAVIER_IMG_DIR / f"{fname}.jpg"
        if p.exists():
            records.append({
                "filename": fname,
                "path": p,
                "storage_group": group,
                "sample_id": int(sample),
                "day": int(day),
                "stage": int(stage) - 1,
            })
    return records


def load_external_train():
    """Load ONLY the official Roboflow train splits of Mega and Truports (never holdouts or Gery17!)."""
    mega_tr = []
    mega_dir = EXTERNAL_DIR / "mega_originals"
    for jf in sorted(mega_dir.glob("*.json")):
        meta = json.loads(jf.read_text(encoding="utf-8"))
        lbl = meta["annotation"]["boxes"][0]["label"]
        if meta["split"] == "train" and lbl in LABEL_TO_IDX:
            mega_tr.append({
                "source": "mega",
                "label": LABEL_TO_IDX[lbl],
                "bytes": jf.with_suffix(".jpg").read_bytes(),
            })

    tru_tr = []
    t_map = {"Ripe": "Matang", "Unripe": "Mentah", "Overripe": "TerlaluMatang"}
    with zipfile.ZipFile(EXTERNAL_DIR / "truports.zip") as z:
        for name in sorted(z.namelist()):
            if not name.lower().endswith(".jpg"):
                continue
            parts = name.split("/")
            split, cat = parts[0], parts[1]
            if split == "train" and cat in t_map:
                tru_tr.append({
                    "source": "truports",
                    "label": LABEL_TO_IDX[t_map[cat]],
                    "bytes": z.read(name),
                })
    return mega_tr, tru_tr


def compute_metrics(y_true, probs) -> dict:
    y_true = np.asarray(y_true, dtype=np.int32)
    probs = np.asarray(probs, dtype=np.float32)
    y_pred = probs.argmax(axis=1)
    cm = np.zeros((3, 3), dtype=np.int32)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_cnt = cm.sum(axis=0).astype(np.float64)
    present = support > 0
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    f1 = np.divide(2 * tp, support + pred_cnt, out=np.zeros_like(tp), where=(support + pred_cnt) > 0)
    acc = float(tp.sum() / max(len(y_true), 1))
    macro_f1 = float(f1[present].mean()) if present.any() else 0.0
    clipped = np.clip(probs, 1e-7, 1.0)
    nll = float(-np.mean(np.log(clipped[np.arange(len(y_true)), y_true])))
    return {
        "n": int(len(y_true)),
        "correct": int(tp.sum()),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "log_loss": nll,
        "per_class_recall": {LABELS[i]: float(recall[i]) for i in range(3) if present[i]},
        "per_class_f1": {LABELS[i]: float(f1[i]) for i in range(3) if present[i]},
        "matrix": cm.tolist(),
    }


def compute_sample_weights(recs, mode="all_weighted"):
    if mode == "all_weighted":
        q_map = {"keep": 1.0, "export_copy": 0.65, "ambiguous_series": 0.20, "minority_label": 0.10}
    elif mode == "clean_plus_copies":
        q_map = {"keep": 1.0, "export_copy": 0.65, "ambiguous_series": 0.0, "minority_label": 0.0}
    elif mode == "clean_only":
        q_map = {"keep": 1.0, "export_copy": 0.0, "ambiguous_series": 0.0, "minority_label": 0.0}
    else:
        raise ValueError(mode)
    keep_idx, q_weights = [], []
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


@torch.no_grad()
def gpu_augment_batch(x_nhwc: torch.Tensor, level: str = "standard") -> torch.Tensor:
    """Fast vectorized GPU augmentation on (B, H, W, 3) float32 [0..255] tensor."""
    B, H, W, C = x_nhwc.shape
    device = x_nhwc.device
    # Convert to NCHW in [0, 1] for torchvision/grid_sample ops
    x = x_nhwc.permute(0, 3, 1, 2) / 255.0

    # Random horizontal & vertical flips per image
    hflip = torch.rand(B, 1, 1, 1, device=device) < 0.5
    vflip = torch.rand(B, 1, 1, 1, device=device) < 0.5
    x = torch.where(hflip, torch.flip(x, dims=[3]), x)
    x = torch.where(vflip, torch.flip(x, dims=[2]), x)

    # Vectorized random affine (rotation + zoom/scale + translation) via grid_sample
    if level == "strong":
        max_angle = 35.0 * math.pi / 180.0
        scale_lo, scale_hi = 0.72, 1.12
        max_shift = 0.10
    else:
        max_angle = 27.0 * math.pi / 180.0
        scale_lo, scale_hi = 0.82, 1.10
        max_shift = 0.08

    angles = (torch.rand(B, device=device) * 2 - 1) * max_angle
    scales = torch.rand(B, device=device) * (scale_hi - scale_lo) + scale_lo
    tx = (torch.rand(B, device=device) * 2 - 1) * max_shift
    ty = (torch.rand(B, device=device) * 2 - 1) * max_shift

    cos_a = torch.cos(angles) * scales
    sin_a = torch.sin(angles) * scales
    theta = torch.zeros(B, 2, 3, device=device, dtype=x.dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    # Color / lighting jitter (preserving ripeness hue!)
    if level == "strong":
        b_delta = 0.18
        c_delta = 0.20
        s_delta = 0.18
    else:
        b_delta = 0.12
        c_delta = 0.15
        s_delta = 0.08

    # Brightness multiplicative + additive slight shift
    bf = 1.0 + (torch.rand(B, 1, 1, 1, device=device) * 2 - 1) * b_delta
    x = x * bf
    # Contrast around per-image mean
    cf = 1.0 + (torch.rand(B, 1, 1, 1, device=device) * 2 - 1) * c_delta
    mean_img = x.mean(dim=(2, 3), keepdim=True)
    x = (x - mean_img) * cf + mean_img
    # Saturation jitter
    sf = 1.0 + (torch.rand(B, 1, 1, 1, device=device) * 2 - 1) * s_delta
    gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
    x = (x - gray) * sf + gray

    # Mild white-balance / per-channel lighting gain in strong mode (simulates camera AWB shifts!)
    if level == "strong":
        wb = 1.0 + (torch.rand(B, 3, 1, 1, device=device) * 2 - 1) * 0.06
        x = x * wb
        # Random erasing / cutout on 25% of images
        erase_mask = torch.rand(B, device=device) < 0.25
        if erase_mask.any():
            for bi in torch.where(erase_mask)[0].tolist():
                eh = random.randint(16, 52)
                ew = random.randint(16, 52)
                y0 = random.randint(0, H - eh)
                x0 = random.randint(0, W - ew)
                x[bi, :, y0 : y0 + eh, x0 : x0 + ew] = x[bi].mean(dim=(1, 2), keepdim=True)

    x = torch.clamp(x, 0.0, 1.0) * 255.0
    return x.permute(0, 2, 3, 1).contiguous()


@torch.no_grad()
def predict_gpu(model, imgs_uint8: np.ndarray, device, batch_size: int = 64) -> np.ndarray:
    model.eval()
    preds = []
    for i in range(0, len(imgs_uint8), batch_size):
        xb = torch.from_numpy(imgs_uint8[i : i + batch_size]).to(device, dtype=torch.float32)
        p = model(xb, training=False)
        preds.append(p.detach().cpu().numpy())
    return np.concatenate(preds, axis=0)


def build_multiscale_model(backbone_type: str, pretrained: str = "xavier", dropout=0.35):
    """Build TFLite-FP16 compatible multi-scale classifier accepting raw RGB [0..255]."""
    if backbone_type == "mobilenetv3":
        if pretrained == "xavier":
            s1 = keras.models.load_model(TRAINING_DIR / "v2" / "stage1_xavier_mobilenetv3.keras", compile=False)
            base = next(l for l in s1.layers if isinstance(l, keras.Model))
        else:
            base = keras.applications.MobileNetV3Large(
                input_shape=(224, 224, 3), include_top=False, weights="imagenet", include_preprocessing=True
            )
        tap_names = ["expanded_conv_5_add", "expanded_conv_11_add", base.layers[-1].name]
    elif backbone_type == "effnetv2b0":
        if pretrained == "xavier":
            s1 = keras.models.load_model(V4_DIR / "stage1_xavier_effnetv2b0.keras", compile=False)
            base = next(l for l in s1.layers if isinstance(l, keras.Model))
        elif pretrained == "xavier_full":
            s1 = keras.models.load_model(V4_DIR / "stage1_xavier_effnetv2b0_full.keras", compile=False)
            base = next(l for l in s1.layers if isinstance(l, keras.Model))
        else:
            base = keras.applications.EfficientNetV2B0(
                input_shape=(224, 224, 3), include_top=False, weights="imagenet", include_preprocessing=True
            )
        tap_names = ["block3b_add", "block5e_add", "top_activation"]
    elif backbone_type == "effnetv2b2":
        if pretrained == "xavier":
            s1 = keras.models.load_model(V4_DIR / "stage1_xavier_effnetv2b2.keras", compile=False)
            base = next(l for l in s1.layers if isinstance(l, keras.Model))
        else:
            base = keras.applications.EfficientNetV2B2(
                input_shape=(224, 224, 3), include_top=False, weights="imagenet", include_preprocessing=True
            )
        tap_names = ["block3c_add", "block5f_add", "top_activation"]
    else:
        raise ValueError(f"Unknown backbone_type: {backbone_type}")

    extractor = keras.Model(
        inputs=base.input,
        outputs=[base.get_layer(n).output for n in tap_names],
        name=f"{backbone_type}_multiscale",
    )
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
    x = layers.Dense(128, activation="swish", kernel_regularizer=keras.regularizers.l2(1e-4), name="head_dense")(x)
    x = layers.LayerNormalization(name="head_ln")(x)
    x = layers.Dropout(dropout * 0.7, name="dropout_2")(x)
    outputs = layers.Dense(len(LABELS), activation="softmax", name="output_3kelas")(x)

    model = keras.Model(inputs, outputs, name=f"AvocadoV4_{backbone_type}_{pretrained}")
    return model, extractor


def soft_ce_loss(probs, target_oh, sample_weights):
    log_p = torch.log(torch.clamp(probs, 1e-7, 1.0))
    per_ex = -(target_oh * log_p).sum(dim=-1)
    return (per_ex * sample_weights).sum() / (sample_weights.sum() + 1e-7)


def train_single_gpu(
    tr_imgs,
    tr_labels,
    tr_weights,
    val_imgs,
    val_labels,
    device,
    backbone_type="effnetv2b0",
    pretrained="xavier",
    warmup_epochs=6,
    ft_epochs=18,
    unfreeze_frac=0.55,
    lr_head=1.5e-3,
    lr_ft=2.5e-4,
    batch_size=32,
    label_smoothing=0.08,
    use_mixup=True,
    aug_level="standard",
    use_ema=False,
    ema_decay=0.97,
    seed=SEED,
    val_views3=None,
    tag="",
):
    set_seeds(seed)
    model, extractor = build_multiscale_model(backbone_type, pretrained=pretrained)
    model.to(device)

    n_tr = len(tr_imgs)
    num_classes = len(LABELS)
    y_oh_all = np.eye(num_classes, dtype=np.float32)[tr_labels]
    y_oh_all = y_oh_all * (1.0 - label_smoothing) + label_smoothing / num_classes
    w_all = np.asarray(tr_weights, dtype=np.float32)

    def run_epoch(optimizer, scheduler, aug_lvl, do_mixup, ema_state=None):
        model.train()
        perm = np.random.permutation(n_tr)
        total_loss = 0.0
        n_steps = 0
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            xb = torch.from_numpy(tr_imgs[idx]).to(device, dtype=torch.float32)
            yb = torch.from_numpy(y_oh_all[idx]).to(device)
            wb = torch.from_numpy(w_all[idx]).to(device)

            xb = gpu_augment_batch(xb, level=aug_lvl)
            if do_mixup and len(idx) >= 4 and random.random() < 0.35:
                lam = np.random.beta(0.2, 0.2, size=(len(idx), 1)).astype(np.float32)
                lam = np.maximum(lam, 1.0 - lam)
                lam_t = torch.from_numpy(lam).to(device)
                ridx = torch.randperm(len(idx), device=device)
                xb = xb * lam_t.view(-1, 1, 1, 1) + xb[ridx] * (1.0 - lam_t.view(-1, 1, 1, 1))
                yb = yb * lam_t + yb[ridx] * (1.0 - lam_t)
                wb = wb * lam_t.squeeze(1) + wb[ridx] * (1.0 - lam_t.squeeze(1))

            optimizer.zero_grad(set_to_none=True)
            probs = model(xb, training=True)
            loss = soft_ce_loss(probs, yb, wb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [v.value for v in model.trainable_variables], max_norm=2.0
            )
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            if ema_state is not None:
                with torch.no_grad():
                    for k, v in enumerate(model.weights):
                        if v.value.is_floating_point():
                            ema_state[k].mul_(ema_decay).add_(v.value.data, alpha=1.0 - ema_decay)
                        else:
                            ema_state[k].copy_(v.value.data)
            total_loss += float(loss.item())
            n_steps += 1
        return total_loss / max(n_steps, 1)

    # Phase 2A: Warmup head only
    head_params = [v.value for v in model.trainable_variables]
    opt_head = torch.optim.AdamW(head_params, lr=lr_head, weight_decay=1e-4)
    for ep in range(1, warmup_epochs + 1):
        run_epoch(opt_head, None, aug_level, do_mixup=False)

    # Phase 2B: Unfreeze top of backbone (keep BatchNorm frozen!)
    extractor.trainable = True
    cut = int(len(extractor.layers) * (1.0 - unfreeze_frac))
    for layer in extractor.layers[:cut]:
        layer.trainable = False
    for layer in extractor.layers[cut:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    # Differential LR: backbone at lr_ft, head at 2.5 * lr_ft
    ext_ids = {id(v.value) for v in extractor.trainable_variables}
    bb_params = [v.value for v in model.trainable_variables if id(v.value) in ext_ids]
    hd_params = [v.value for v in model.trainable_variables if id(v.value) not in ext_ids]
    assert len(bb_params) > 0 and all(p.requires_grad for p in bb_params), "Backbone params must require grad!"
    assert len(hd_params) > 0 and all(p.requires_grad for p in hd_params), "Head params must require grad!"
    opt_ft = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": lr_ft, "weight_decay": 2e-4},
            {"params": hd_params, "lr": lr_ft * 2.5, "weight_decay": 2e-4},
        ]
    )
    steps_per_ep = math.ceil(n_tr / batch_size)
    total_steps = ft_epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=total_steps, eta_min=lr_ft * 0.03)

    ema_state = [v.value.data.clone() for v in model.weights] if use_ema else None
    best_score = -1.0
    best_weights = None
    best_ep = 0

    for ep in range(1, ft_epochs + 1):
        run_epoch(opt_ft, sched, aug_level, do_mixup=use_mixup, ema_state=ema_state)
        if val_imgs is not None:
            # Evaluate EMA weights if enabled, else current weights
            saved_cur = None
            if ema_state is not None:
                saved_cur = [v.value.data.clone() for v in model.weights]
                for v, ew in zip(model.weights, ema_state):
                    v.value.data.copy_(ew)
            vp = predict_gpu(model, val_imgs, device)
            m = compute_metrics(val_labels, vp)
            score = m["macro_f1"] + 0.05 * m["accuracy"] - 0.01 * m["log_loss"]
            if score > best_score:
                best_score = score
                best_weights = [w.copy() for w in model.get_weights()]
                best_ep = ep
            if saved_cur is not None:
                for v, cw in zip(model.weights, saved_cur):
                    v.value.data.copy_(cw)
            if ep in (1, 6, 12, ft_epochs) or ep == best_ep:
                print(
                    f"    [{tag} ep {ep:2d}/{ft_epochs}] val_acc={m['accuracy']*100:5.2f}% "
                    f"val_f1={m['macro_f1']*100:5.2f}% loss={m['log_loss']:.3f}"
                    + (" *BEST*" if ep == best_ep else ""),
                    flush=True,
                )

    if best_weights is not None:
        model.set_weights(best_weights)
    elif ema_state is not None:
        for v, ew in zip(model.weights, ema_state):
            v.value.data.copy_(ew)

    val_metrics_1 = val_metrics_3 = val_p1 = val_p3 = None
    if val_imgs is not None:
        val_p1 = predict_gpu(model, val_imgs, device)
        val_metrics_1 = compute_metrics(val_labels, val_p1)
        if val_views3 is not None:
            flat = val_views3.reshape(-1, 224, 224, 3)
            val_p3 = predict_gpu(model, flat, device).reshape(len(val_labels), 3, 3).mean(axis=1)
            val_metrics_3 = compute_metrics(val_labels, val_p3)

    return model, {
        "best_epoch": best_ep,
        "val_1view": val_metrics_1,
        "val_3view": val_metrics_3,
        "val_p1": val_p1,
        "val_p3": val_p3,
    }


def run_stage1_xavier_gpu(backbone_type: str, epochs: int = 14):
    """Fast GPU Stage 1 Xavier 5-stage pretraining with strict fruit-level split."""
    device = get_device()
    set_seeds(SEED)
    t_start = time.perf_counter()
    records = load_xavier_records()

    # Exact same fruit-level split
    rng = random.Random(SEED)
    by_group = defaultdict(set)
    for r in records:
        by_group[r["storage_group"]].add(r["sample_id"])
    val_samples = set()
    for grp, sids in sorted(by_group.items()):
        sids_list = sorted(sids)
        rng.shuffle(sids_list)
        n_val = max(1, int(round(len(sids_list) * 0.15)))
        val_samples.update(sids_list[:n_val])
    train_recs = [r for r in records if r["sample_id"] not in val_samples]
    val_recs = [r for r in records if r["sample_id"] in val_samples]
    print(f"Xavier GPU Stage1 ({backbone_type}): train={len(train_recs)}, val={len(val_recs)}", flush=True)

    # Cache all Xavier images resized to 224x224 uint8 (~2.2 GB RAM) once for super-fast GPU epochs!
    cache_path = V4_DIR / "xavier_224_cache.npz"
    if cache_path.exists():
        print("Loading cached Xavier 224x224 images...", flush=True)
        d = np.load(cache_path)
        tr_imgs, tr_y = d["tr_imgs"], d["tr_y"]
        val_imgs, val_y = d["val_imgs"], d["val_y"]
    else:
        print(f"Decoding & caching {len(train_recs)+len(val_recs)} Xavier images (one-time)...", flush=True)
        t_c = time.perf_counter()
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=12) as ex:
            tr_imgs = np.stack(list(ex.map(load_image_rgb, [r["path"] for r in train_recs])), axis=0)
            val_imgs = np.stack(list(ex.map(load_image_rgb, [r["path"] for r in val_recs])), axis=0)
        tr_y = np.array([r["stage"] for r in train_recs], dtype=np.int32)
        val_y = np.array([r["stage"] for r in val_recs], dtype=np.int32)
        np.savez(cache_path, tr_imgs=tr_imgs, tr_y=tr_y, val_imgs=val_imgs, val_y=val_y)
        print(f"Cached Xavier in {time.perf_counter()-t_c:.1f}s", flush=True)

    inputs = keras.Input(shape=(224, 224, 3), name="input_rgb")
    if backbone_type == "effnetv2b0":
        bb = keras.applications.EfficientNetV2B0(
            input_shape=(224, 224, 3), include_top=False, weights="imagenet", include_preprocessing=True
        )
        out_model = V4_DIR / "stage1_xavier_effnetv2b0_full.keras"
    elif backbone_type == "effnetv2b2":
        bb = keras.applications.EfficientNetV2B2(
            input_shape=(224, 224, 3), include_top=False, weights="imagenet", include_preprocessing=True
        )
        out_model = V4_DIR / "stage1_xavier_effnetv2b2.keras"
    else:
        raise ValueError(backbone_type)

    bb.trainable = False
    x = bb(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    outputs = layers.Dense(5, activation="softmax", name="output_classes")(x)
    model = keras.Model(inputs, outputs, name=f"Stage1_{backbone_type}_Xavier")
    model.to(device)

    by_cls = [np.where(tr_y == c)[0] for c in range(5)]
    per_cls = 1500  # 7,500 balanced images/epoch
    batch_size = 64

    def make_epoch_idx(ep_seed):
        r = np.random.default_rng(ep_seed)
        idxs = []
        for c in range(5):
            pool = by_cls[c]
            idxs.append(r.choice(pool, size=per_cls, replace=len(pool) < per_cls))
        idx = np.concatenate(idxs)
        r.shuffle(idx)
        return idx

    def train_ep(opt, sched, ep_seed):
        model.train()
        idx_all = make_epoch_idx(ep_seed)
        ones = torch.ones(batch_size, device=device)
        for s in range(0, len(idx_all), batch_size):
            idx = idx_all[s : s + batch_size]
            xb = torch.from_numpy(tr_imgs[idx]).to(device, dtype=torch.float32)
            xb = gpu_augment_batch(xb, level="standard")
            yb = F.one_hot(torch.from_numpy(tr_y[idx]).to(device, dtype=torch.long), 5).float()
            yb = yb * 0.95 + 0.01
            opt.zero_grad(set_to_none=True)
            probs = model(xb, training=True)
            loss = soft_ce_loss(probs, yb, ones[: len(idx)])
            loss.backward()
            torch.nn.utils.clip_grad_norm_([v.value for v in model.trainable_variables], 2.0)
            opt.step()
            if sched is not None:
                sched.step()

    def eval_val():
        p = predict_gpu(model, val_imgs, device, batch_size=128)
        return float((p.argmax(axis=1) == val_y).mean())

    # Warmup 3 epochs
    opt_w = torch.optim.AdamW([v.value for v in model.trainable_variables], lr=2e-3, weight_decay=1e-4)
    for ep in range(1, 4):
        train_ep(opt_w, None, SEED + ep)
        va = eval_val()
        print(f"  [S1-{backbone_type} 1A ep {ep}/3] val_acc={va*100:.2f}%", flush=True)

    # Fine-tune top 65% of backbone (BN frozen)
    bb.trainable = True
    cut = int(len(bb.layers) * 0.35)
    for l in bb.layers[:cut]:
        l.trainable = False
    for l in bb.layers[cut:]:
        if isinstance(l, layers.BatchNormalization):
            l.trainable = False

    steps_per_ep = math.ceil((per_cls * 5) / batch_size)
    opt_ft = torch.optim.AdamW([v.value for v in model.trainable_variables], lr=3.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=epochs * steps_per_ep, eta_min=1.5e-5)

    best_va = -1.0
    for ep in range(1, epochs + 1):
        train_ep(opt_ft, sched, SEED + 100 + ep)
        va = eval_val()
        tag = ""
        if va > best_va:
            best_va = va
            model.save(out_model)
            tag = " *BEST*"
        print(f"  [S1-{backbone_type} 1B ep {ep:2d}/{epochs}] full_unseen_val_acc={va*100:.2f}%{tag}", flush=True)

    elapsed = time.perf_counter() - t_start
    print(f">>> Stage 1 {backbone_type} DONE in {elapsed/60:.1f} min | Best full unseen val acc = {best_va*100:.2f}%", flush=True)
    log_path = out_model.with_suffix(".json")
    log_path.write_text(json.dumps({"model": str(out_model), "best_full_val_acc": best_va, "elapsed_sec": elapsed}, indent=2))


def run_cv_suite_gpu():
    device = get_device()
    dev, imgs, views3 = load_dev_cache()
    labels_all = np.array([r["label"] for r in dev], dtype=np.int32)
    folds_all = np.array([r["fold"] for r in dev], dtype=np.int32)
    clean_mask = np.array([r["decision"] == "keep" for r in dev], dtype=bool)

    configs = [
        # (name, backbone, pretrained, weight_mode, unfreeze_frac, ft_epochs, aug_level, use_ema)
        ("effnetv2b0_xavier_weighted_gpu", "effnetv2b0", "xavier", "all_weighted", 0.55, 18, "standard", False),
        ("effnetv2b0_xavier_strongaug_ema_gpu", "effnetv2b0", "xavier", "all_weighted", 0.55, 20, "strong", True),
        ("effnetv2b0_xavier_clean_copies_gpu", "effnetv2b0", "xavier", "clean_plus_copies", 0.55, 18, "standard", False),
        ("effnetv2b0_imagenet_weighted_gpu", "effnetv2b0", "imagenet", "all_weighted", 0.55, 18, "standard", False),
    ]
    if (V4_DIR / "stage1_xavier_effnetv2b0_full.keras").exists():
        configs.append(
            ("effnetv2b0_xavierfull_strongaug_ema_gpu", "effnetv2b0", "xavier_full", "all_weighted", 0.55, 20, "strong", True)
        )
    if (V4_DIR / "stage1_xavier_effnetv2b2.keras").exists():
        configs.append(
            ("effnetv2b2_xavier_strongaug_ema_gpu", "effnetv2b2", "xavier", "all_weighted", 0.55, 20, "strong", True)
        )

    out_path = V4_DIR / "cv_comparison.json"
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    for cfg_name, bb, pre, mode, unfreeze, ft_ep, aug_lvl, use_ema in configs:
        if cfg_name in results:
            print(f"[SKIP] {cfg_name} already completed.", flush=True)
            continue
        t0 = time.perf_counter()
        print(f"\n=== GPU 4-fold Grouped CV: {cfg_name} ===", flush=True)
        oof_p1 = np.zeros((len(dev), len(LABELS)), dtype=np.float32)
        oof_p3 = np.zeros((len(dev), len(LABELS)), dtype=np.float32)
        fold_f1_1, fold_f1_3, best_epochs = [], [], []

        for f in range(4):
            val_idx = np.where(folds_all == f)[0]
            tr_pool_idx = np.where(folds_all != f)[0]
            tr_pool_recs = [dev[i] for i in tr_pool_idx]
            rel_keep, tr_w = compute_sample_weights(tr_pool_recs, mode=mode)
            tr_idx = tr_pool_idx[rel_keep]

            _, info = train_single_gpu(
                imgs[tr_idx],
                labels_all[tr_idx],
                tr_w,
                imgs[val_idx],
                labels_all[val_idx],
                device=device,
                backbone_type=bb,
                pretrained=pre,
                ft_epochs=ft_ep,
                unfreeze_frac=unfreeze,
                aug_level=aug_lvl,
                use_ema=use_ema,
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
            torch.cuda.empty_cache()

        m_all_1 = compute_metrics(labels_all, oof_p1)
        m_all_3 = compute_metrics(labels_all, oof_p3)
        m_cln_1 = compute_metrics(labels_all[clean_mask], oof_p1[clean_mask])
        m_cln_3 = compute_metrics(labels_all[clean_mask], oof_p3[clean_mask])
        elapsed = time.perf_counter() - t0

        results[cfg_name] = {
            "backbone": bb,
            "pretrained": pre,
            "mode": mode,
            "aug_level": aug_lvl,
            "use_ema": use_ema,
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
            f">>> {cfg_name} DONE ({elapsed/60:.2f} min) | "
            f"All1105 1v={m_all_1['accuracy']*100:.2f}% (F1 {m_all_1['macro_f1']*100:.2f}%) | "
            f"3v={m_all_3['accuracy']*100:.2f}% (F1 {m_all_3['macro_f1']*100:.2f}%) | "
            f"Clean598 3v={m_cln_3['accuracy']*100:.2f}% (F1 {m_cln_3['macro_f1']*100:.2f}%)",
            flush=True,
        )


def train_final_gpu(backbone_type, pretrained, mode, ft_epochs, aug_level, use_ema, soup_seeds=3):
    """
    Train final production candidates on GPU (NEVER touching the 90 official test images!):
      - Track 1: Xavier + Roboflow Indonesia only (exact same 2 datasets as Colab notebook)
      - Track 2: Xavier + Multi-Roboflow (Roboflow Indo + Mega train + Truports train)
    Uses Uniform Model Soup (averaging weights from shared head init across multiple seeds)
    for zero-cost accuracy & calibration gains while keeping a single compact TFLite model.
    """
    device = get_device()
    dev, imgs, _ = load_dev_cache()
    labels_all = np.array([r["label"] for r in dev], dtype=np.int32)
    rel_keep, tr_w = compute_sample_weights(dev, mode=mode)
    tr_imgs = imgs[rel_keep]
    tr_labels = labels_all[rel_keep]

    def train_with_soup(x_data, y_data, w_data, save_single_path, save_soup_path, tag_prefix):
        # Train seed 0 and save single model; also build shared-warmup soup across soup_seeds!
        print(f"\n=== GPU Final {tag_prefix} (n={len(x_data)}, bb={backbone_type}, pre={pretrained}, aug={aug_level}, ema={use_ema}) ===", flush=True)
        t0 = time.perf_counter()
        # First train single model (seed 42)
        m0, _ = train_single_gpu(
            x_data, y_data, w_data, None, None, device=device,
            backbone_type=backbone_type, pretrained=pretrained,
            warmup_epochs=6, ft_epochs=ft_epochs, unfreeze_frac=0.55,
            aug_level=aug_level, use_ema=use_ema, seed=SEED, tag=f"{tag_prefix}_s0",
        )
        m0.save(save_single_path)
        print(f"  Saved single model -> {save_single_path.name} ({(time.perf_counter()-t0):.1f}s)", flush=True)

        if soup_seeds > 1:
            # Shared-head-init Model Soup (Wortsman et al., ICML 2022):
            # 1) Warm up head once so all soup ingredients live in the exact same loss basin!
            set_seeds(SEED + 1000)
            m_base, ext_base = build_multiscale_model(backbone_type, pretrained=pretrained)
            m_base.to(device)
            num_classes = len(LABELS)
            y_oh = np.eye(num_classes, dtype=np.float32)[y_data] * 0.92 + 0.08 / num_classes
            opt_w = torch.optim.AdamW([v.value for v in m_base.trainable_variables], lr=1.5e-3, weight_decay=1e-4)
            for _ in range(6):
                m_base.train()
                perm = np.random.permutation(len(x_data))
                for s in range(0, len(x_data), 32):
                    idx = perm[s : s + 32]
                    xb = gpu_augment_batch(torch.from_numpy(x_data[idx]).to(device, dtype=torch.float32), level=aug_level)
                    yb = torch.from_numpy(y_oh[idx]).to(device)
                    wb = torch.from_numpy(w_data[idx]).to(device)
                    opt_w.zero_grad(set_to_none=True)
                    loss = soft_ce_loss(m_base(xb, training=True), yb, wb)
                    loss.backward()
                    opt_w.step()
            init_weights = [w.copy() for w in m_base.get_weights()]
            keras.backend.clear_session()
            torch.cuda.empty_cache()

            soup_weights_list = []
            lr_variants = [2.0e-4, 2.5e-4, 3.0e-4][:soup_seeds]
            for si, lr_v in enumerate(lr_variants):
                set_seeds(SEED + 2000 + si * 37)
                ms, exts = build_multiscale_model(backbone_type, pretrained=pretrained)
                ms.set_weights(init_weights)
                ms.to(device)
                exts.trainable = True
                cut = int(len(exts.layers) * 0.45)
                for l in exts.layers[:cut]:
                    l.trainable = False
                for l in exts.layers[cut:]:
                    if isinstance(l, layers.BatchNormalization):
                        l.trainable = False
                ext_ids = {id(v.value) for v in exts.trainable_variables}
                bb_p = [v.value for v in ms.trainable_variables if id(v.value) in ext_ids]
                hd_p = [v.value for v in ms.trainable_variables if id(v.value) not in ext_ids]
                opt = torch.optim.AdamW([
                    {"params": bb_p, "lr": lr_v, "weight_decay": 2e-4},
                    {"params": hd_p, "lr": lr_v * 2.5, "weight_decay": 2e-4},
                ])
                steps = math.ceil(len(x_data) / 32) * ft_epochs
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_v * 0.03)
                ema = [v.value.data.clone() for v in ms.weights] if use_ema else None
                for ep in range(ft_epochs):
                    ms.train()
                    perm = np.random.permutation(len(x_data))
                    for s in range(0, len(x_data), 32):
                        idx = perm[s : s + 32]
                        xb = gpu_augment_batch(torch.from_numpy(x_data[idx]).to(device, dtype=torch.float32), level=aug_level)
                        yb = torch.from_numpy(y_oh[idx]).to(device)
                        wb = torch.from_numpy(w_data[idx]).to(device)
                        if len(idx) >= 4 and random.random() < 0.35:
                            lam = np.maximum(*((lambda a: (a, 1.0 - a))(np.random.beta(0.2, 0.2, size=(len(idx), 1)).astype(np.float32))))
                            lt = torch.from_numpy(lam).to(device)
                            ri = torch.randperm(len(idx), device=device)
                            xb = xb * lt.view(-1, 1, 1, 1) + xb[ri] * (1.0 - lt.view(-1, 1, 1, 1))
                            yb = yb * lt + yb[ri] * (1.0 - lt)
                            wb = wb * lt.squeeze(1) + wb[ri] * (1.0 - lt.squeeze(1))
                        opt.zero_grad(set_to_none=True)
                        loss = soft_ce_loss(ms(xb, training=True), yb, wb)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_([v.value for v in ms.trainable_variables], 2.0)
                        opt.step()
                        sched.step()
                        if ema is not None:
                            with torch.no_grad():
                                for k, v in enumerate(ms.weights):
                                    if v.value.is_floating_point():
                                        ema[k].mul_(0.97).add_(v.value.data, alpha=0.03)
                                    else:
                                        ema[k].copy_(v.value.data)
                if ema is not None:
                    for v, ew in zip(ms.weights, ema):
                        v.value.data.copy_(ew)
                soup_weights_list.append([w.copy() for w in ms.get_weights()])
                print(f"    Soup ingredient {si+1}/{soup_seeds} (lr={lr_v}) done", flush=True)
                keras.backend.clear_session()
                torch.cuda.empty_cache()

            avg_w = [np.mean([sw[i] for sw in soup_weights_list], axis=0) for i in range(len(soup_weights_list[0]))]
            m_soup, _ = build_multiscale_model(backbone_type, pretrained=pretrained)
            m_soup.set_weights(avg_w)
            m_soup.save(save_soup_path)
            print(f"  Saved Model Soup -> {save_soup_path.name}", flush=True)
            keras.backend.clear_session()
            torch.cuda.empty_cache()

    # Track 1: Xavier + Roboflow Indonesia ONLY
    train_with_soup(
        tr_imgs, tr_labels, tr_w,
        V4_DIR / f"v4_track1_{backbone_type}.keras",
        V4_DIR / f"v4_track1_{backbone_type}_soup.keras",
        "Track1_IndoOnly",
    )

    # Track 2: Xavier + Multi-Roboflow (Indo dev + Mega train + Truports train)
    mega_tr, tru_tr = load_external_train()
    ext_imgs = np.stack([load_image_rgb(r["bytes"]) for r in (mega_tr + tru_tr)], axis=0)
    ext_labels = np.array([r["label"] for r in (mega_tr + tru_tr)], dtype=np.int32)
    ext_w = np.array([1.5] * len(mega_tr) + [0.8] * len(tru_tr), dtype=np.float32)

    all_imgs_t2 = np.concatenate([tr_imgs, ext_imgs], axis=0)
    all_labels_t2 = np.concatenate([tr_labels, ext_labels], axis=0)
    all_w_t2 = np.concatenate([tr_w, ext_w], axis=0)
    all_w_t2 /= all_w_t2.mean()

    train_with_soup(
        all_imgs_t2, all_labels_t2, all_w_t2,
        V4_DIR / f"v4_track2_multiroboflow_{backbone_type}.keras",
        V4_DIR / f"v4_track2_multiroboflow_{backbone_type}_soup.keras",
        "Track2_MultiRoboflow",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["stage1", "cv", "final"], required=True)
    parser.add_argument("--backbone", default="effnetv2b0")
    parser.add_argument("--pretrained", default="xavier")
    parser.add_argument("--weight-mode", default="all_weighted")
    parser.add_argument("--ft-epochs", type=int, default=16)
    parser.add_argument("--aug-level", default="strong")
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument("--stage1-epochs", type=int, default=14)
    parser.add_argument("--soup-seeds", type=int, default=3)
    args = parser.parse_args()

    if args.mode == "stage1":
        run_stage1_xavier_gpu(args.backbone, epochs=args.stage1_epochs)
    elif args.mode == "cv":
        run_cv_suite_gpu()
    else:
        train_final_gpu(
            args.backbone, args.pretrained, args.weight_mode,
            args.ft_epochs, args.aug_level, args.use_ema, args.soup_seeds,
        )
