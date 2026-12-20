"""Shared data loading, preprocessing, metrics, and evaluation utilities for V4."""
import csv
import hashlib
import io
import json
import os
import random
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "12")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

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


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_image_rgb(path_or_bytes, size=IMG_SIZE) -> np.ndarray:
    """Exact PIL bilinear RGB resize matching inference.py."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        src = Image.open(io.BytesIO(path_or_bytes))
    else:
        src = Image.open(path_or_bytes)
    with src:
        rgba = ImageOps.exif_transpose(src).convert("RGBA")
        img = Image.new("RGB", rgba.size, "white")
        img.paste(rgba, mask=rgba.getchannel("A"))
    return np.asarray(img.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)


def load_views(path_or_bytes, scales=(1.0, 0.95, 0.90), size=IMG_SIZE) -> np.ndarray:
    """Load multiple center-crop views matching inference.py."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        src = Image.open(io.BytesIO(path_or_bytes))
    else:
        src = Image.open(path_or_bytes)
    with src:
        rgba = ImageOps.exif_transpose(src).convert("RGBA")
        img = Image.new("RGB", rgba.size, "white")
        img.paste(rgba, mask=rgba.getchannel("A"))
    w, h = img.size
    out = []
    for scale in scales:
        if scale == 1.0:
            view = img
        else:
            a, b = round(w * (1.0 - scale) / 2.0), round(h * (1.0 - scale) / 2.0)
            view = img.crop((a, b, w - a, h - b))
        out.append(np.asarray(view.resize(size, Image.Resampling.BILINEAR), dtype=np.float32))
    return np.stack(out, axis=0)


def compute_metrics(y_true, probs) -> dict:
    """Compute accuracy, macro F1, per-class recall/F1, and 3x3 confusion matrix."""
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
    precision = np.divide(tp, pred_cnt, out=np.zeros_like(tp), where=pred_cnt > 0)
    f1 = np.divide(
        2 * tp,
        support + pred_cnt,
        out=np.zeros_like(tp),
        where=(support + pred_cnt) > 0,
    )
    acc = float(tp.sum() / max(len(y_true), 1))
    macro_f1 = float(f1[present].mean()) if present.any() else 0.0

    # Cross-entropy log loss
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


def load_indo_manifest():
    """Load the 1,200 Roboflow Indonesia manifest + V3 cleaning audit metadata."""
    manifest_path = TRAINING_DIR / "v2" / "manifest.csv"
    audit_path = ROOT / "dataset" / "indonesia_clean_v3" / "audit.csv"
    test_clean_path = ROOT / "dataset" / "indonesia_test_clean_v3" / "manifest.csv"

    m_rows = list(csv.DictReader(manifest_path.open(encoding="utf-8")))
    a_rows = list(csv.DictReader(audit_path.open(encoding="utf-8")))
    t_rows = {
        r["filename"]: r
        for r in csv.DictReader(test_clean_path.open(encoding="utf-8"))
    }

    assert len(m_rows) == len(a_rows) == 1200
    records = []
    for m, a in zip(m_rows, a_rows):
        assert m["sha256"] == a["sha256"]
        part = m["part"]
        fname = m["filename"]
        cls = m["class"]
        rec = {
            "part": part,
            "filename": fname,
            "path": ROBOFLOW_INDO_DIR / part / fname,
            "class": cls,
            "label": LABEL_TO_IDX[cls] if cls else -1,
            "group": int(m["group"]),
            "fold": int(m["fold"]),
            "shared_with_test": m["shared_with_test"] == "True",
            "decision": a["decision"],
            "series": a["series"],
            "sha256": m["sha256"],
            "test_retained": False,
            "test_rep": False,
        }
        if part == "test" and fname in t_rows:
            tr = t_rows[fname]
            rec["test_retained"] = tr["retained"] == "1"
            rec["test_rep"] = tr["number"] == tr["representative_number"]
        records.append(rec)
    return records


def load_xavier_records():
    """Load Xavier et al. (2024) 5-stage dataset with fruit sample IDs."""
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
            records.append(
                {
                    "filename": fname,
                    "path": p,
                    "storage_group": group,
                    "sample_id": int(sample),
                    "day": int(day),
                    "stage": int(stage) - 1,  # 0..4
                }
            )
    return records


def load_external_datasets():
    """Load Gery17, Alpukat 4 Class (mega_originals), and Avocado Freshness (truports) with split info."""
    # 1. Gery17 (always strictly held-out zero-shot test!)
    gery_rows = []
    g_map = {"Matang": "Matang", "Mentah": "Mentah"}
    with zipfile.ZipFile(EXTERNAL_DIR / "gery17.zip") as z:
        for name in sorted(z.namelist()):
            if not name.lower().endswith(".jpg"):
                continue
            for k, v in g_map.items():
                if f"Alpukat ({k})/" in name:
                    gery_rows.append(
                        {
                            "source": "gery17",
                            "split": "test",
                            "name": name,
                            "label": LABEL_TO_IDX[v],
                            "bytes": z.read(name),
                        }
                    )
                    break

    # 2. Mega (Alpukat 4 Class, original images with official Roboflow split)
    mega_rows = []
    mega_dir = EXTERNAL_DIR / "mega_originals"
    for jf in sorted(mega_dir.glob("*.json")):
        meta = json.loads(jf.read_text(encoding="utf-8"))
        lbl = meta["annotation"]["boxes"][0]["label"]
        if lbl in LABEL_TO_IDX:
            mega_rows.append(
                {
                    "source": "mega",
                    "split": meta["split"],  # train / valid / test
                    "name": jf.with_suffix(".jpg").name,
                    "label": LABEL_TO_IDX[lbl],
                    "path": jf.with_suffix(".jpg"),
                    "bytes": jf.with_suffix(".jpg").read_bytes(),
                }
            )

    # 3. Truports (Avocado Freshness, with official Roboflow split)
    tru_rows = []
    t_map = {"Ripe": "Matang", "Unripe": "Mentah", "Overripe": "TerlaluMatang"}
    with zipfile.ZipFile(EXTERNAL_DIR / "truports.zip") as z:
        for name in sorted(z.namelist()):
            if not name.lower().endswith(".jpg"):
                continue
            parts = name.split("/")
            split, cat = parts[0], parts[1]
            if cat in t_map:
                tru_rows.append(
                    {
                        "source": "truports",
                        "split": split,  # train / valid / test
                        "name": name,
                        "label": LABEL_TO_IDX[t_map[cat]],
                        "bytes": z.read(name),
                    }
                )

    return {"gery17": gery_rows, "mega": mega_rows, "truports": tru_rows}


def predict_keras(model, images: np.ndarray, batch_size: int = 32) -> np.ndarray:
    preds = []
    for i in range(0, len(images), batch_size):
        p = model(images[i : i + batch_size], training=False).numpy()
        preds.append(p)
    return np.concatenate(preds, axis=0)


def predict_tflite(tflite_path: Path, images: np.ndarray, num_threads: int = 4):
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path), num_threads=num_threads)
    interpreter.allocate_tensors()
    in_idx = interpreter.get_input_details()[0]["index"]
    out_idx = interpreter.get_output_details()[0]["index"]
    preds = []
    t0 = time.perf_counter()
    for img in images:
        interpreter.set_tensor(in_idx, img[None].astype(np.float32))
        interpreter.invoke()
        preds.append(interpreter.get_tensor(out_idx)[0].copy())
    ms = (time.perf_counter() - t0) * 1000.0 / max(len(images), 1)
    return np.stack(preds, axis=0), ms


def evaluate_all_benchmarks(predict_fn_views, name: str, include_external_train: bool = False) -> dict:
    """
    Evaluate a model predictor across all standard benchmarks.
    predict_fn_views(views_array_N_3_224_224_3) -> (probs_1view_N_3, probs_3view_N_3)
    """
    indo = load_indo_manifest()
    test_recs = [r for r in indo if r["part"] == "test"]
    y_test = np.array([r["label"] for r in test_recs], dtype=np.int32)
    ret_mask = np.array([r["test_retained"] for r in test_recs], dtype=bool)
    rep_mask = np.array([r["test_rep"] for r in test_recs], dtype=bool)

    test_views = np.stack([load_views(r["path"]) for r in test_recs], axis=0)
    p1_test, p3_test = predict_fn_views(test_views)

    res = {
        "name": name,
        "indo_test_90_1view": compute_metrics(y_test, p1_test),
        "indo_test_90_3view": compute_metrics(y_test, p3_test),
        "indo_test_65clean_1view": compute_metrics(y_test[ret_mask], p1_test[ret_mask]),
        "indo_test_65clean_3view": compute_metrics(y_test[ret_mask], p3_test[ret_mask]),
        "indo_test_42dedup_1view": compute_metrics(y_test[rep_mask], p1_test[rep_mask]),
        "indo_test_42dedup_3view": compute_metrics(y_test[rep_mask], p3_test[rep_mask]),
    }

    ext = load_external_datasets()
    for key in ["gery17", "mega", "truports"]:
        rows = ext[key]
        if not include_external_train and key in ("mega", "truports"):
            # Evaluate BOTH all (for zero-shot models) and official valid+test holdout
            all_views = np.stack([load_views(r["bytes"]) for r in rows], axis=0)
            y_all = np.array([r["label"] for r in rows], dtype=np.int32)
            p1, p3 = predict_fn_views(all_views)
            res[f"{key}_all_1view"] = compute_metrics(y_all, p1)
            res[f"{key}_all_3view"] = compute_metrics(y_all, p3)
            hold = np.array([r["split"] != "train" for r in rows], dtype=bool)
            res[f"{key}_holdout_1view"] = compute_metrics(y_all[hold], p1[hold])
            res[f"{key}_holdout_3view"] = compute_metrics(y_all[hold], p3[hold])
        else:
            sub = [r for r in rows if key == "gery17" or r["split"] != "train"]
            views_arr = np.stack([load_views(r["bytes"]) for r in sub], axis=0)
            y_sub = np.array([r["label"] for r in sub], dtype=np.int32)
            p1, p3 = predict_fn_views(views_arr)
            tag = "all" if key == "gery17" else "holdout"
            res[f"{key}_{tag}_1view"] = compute_metrics(y_sub, p1)
            res[f"{key}_{tag}_3view"] = compute_metrics(y_sub, p3)

    return res


def export_tflite_fp16(model: tf.keras.Model, dest: Path) -> Path:
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_bytes = converter.convert()
    dest.write_bytes(tflite_bytes)
    return dest


if __name__ == "__main__":
    # Smoke-test the harness by evaluating the existing deployed model & V3 model!
    app_tflite = ROOT / "model" / "avocado_indonesia_fp16.tflite"
    v3_tflite = TRAINING_DIR / "v3" / "clean_fp16.tflite"

    def make_tflite_fn(path):
        def fn(views_arr):
            n = len(views_arr)
            flat = views_arr.reshape(-1, 224, 224, 3)
            probs, _ = predict_tflite(path, flat)
            probs = probs.reshape(n, 3, 3)
            return probs[:, 0], probs.mean(axis=1)
        return fn

    r_app = evaluate_all_benchmarks(make_tflite_fn(app_tflite), "Baseline_Notebook_App_FP16")
    r_v3 = evaluate_all_benchmarks(make_tflite_fn(v3_tflite), "V3_Clean_Linear_FP16")
    out = {"baseline_app": r_app, "v3_clean": r_v3}
    (V4_DIR / "baseline_benchmarks.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    for k, r in out.items():
        print(f"\n=== {r['name']} ===")
        for bk, m in r.items():
            if isinstance(m, dict) and "accuracy" in m:
                print(f"  {bk:28s}: {m['correct']:3d}/{m['n']:3d} acc={m['accuracy']*100:6.2f}%  macroF1={m['macro_f1']*100:6.2f}%")
