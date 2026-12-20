"""Export GPU-trained V4 Keras models to FP16 TFLite (using .venv TF 2.22) and run full benchmarks."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
import keras

from common_v4 import (
    V4_DIR,
    evaluate_all_benchmarks,
    export_tflite_fp16,
    load_indo_manifest,
    load_image_rgb,
    predict_tflite,
)


def export_and_eval(keras_paths, include_external_flags, out_json: Path):
    results = {}
    indo = load_indo_manifest()
    sample_imgs = np.stack([load_image_rgb(r["path"]) for r in indo[:8]], axis=0)

    for kp, inc_ext in zip(keras_paths, include_external_flags):
        kp = Path(kp)
        if not kp.exists():
            print(f"[MISSING] {kp}", flush=True)
            continue
        tflite_path = kp.with_name(kp.stem + "_fp16.tflite")
        print(f"\n=== Exporting & Evaluating {kp.name} ===", flush=True)
        m = keras.models.load_model(kp, compile=False)
        p_keras = m(sample_imgs, training=False).numpy()
        export_tflite_fp16(m, tflite_path)
        p_tfl, ms = predict_tflite(tflite_path, sample_imgs, num_threads=3)
        max_diff = float(np.max(np.abs(p_keras - p_tfl)))
        size_mb = tflite_path.stat().st_size / 1e6
        print(f"  Exported {tflite_path.name} ({size_mb:.2f} MB) | max_diff={max_diff:.5f} | latency={ms:.1f} ms/img", flush=True)

        def make_fn(path):
            def fn(views_arr):
                n = len(views_arr)
                flat = views_arr.reshape(-1, 224, 224, 3)
                probs, _ = predict_tflite(path, flat, num_threads=3)
                probs = probs.reshape(n, 3, 3)
                return probs[:, 0], probs.mean(axis=1)
            return fn

        bench = evaluate_all_benchmarks(make_fn(tflite_path), kp.stem, include_external_train=inc_ext)
        bench["tflite_path"] = str(tflite_path)
        bench["size_mb"] = size_mb
        bench["latency_ms_1view"] = ms
        bench["max_diff_keras_vs_tflite"] = max_diff
        results[kp.stem] = bench

        for bk, bm in bench.items():
            if isinstance(bm, dict) and "accuracy" in bm:
                print(
                    f"  {bk:28s}: {bm['correct']:3d}/{bm['n']:3d} "
                    f"acc={bm['accuracy']*100:6.2f}%  macroF1={bm['macro_f1']*100:6.2f}%  loss={bm['log_loss']:.3f}",
                    flush=True,
                )
        keras.backend.clear_session()

    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark results to {out_json}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--ext-flags", nargs="+", type=int, required=True)
    parser.add_argument("--out", default=str(V4_DIR / "final_benchmarks_v4_gpu.json"))
    args = parser.parse_args()
    export_and_eval(args.models, [bool(x) for x in args.ext_flags], Path(args.out))
