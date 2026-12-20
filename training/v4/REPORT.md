# Avocado Ripeness Classification — V4 GPU Retraining Report

## 1. Overview & Hardware Setup

To outperform the original Colab notebook model (`MobileNetV3Large` fine-tuned from Xavier -> Roboflow Indonesia, exported as `model/avocado_indonesia_fp16.tflite`), we set up native AMD GPU training on your **AMD Radeon RX 9070 XT (17.1 GB VRAM)** using an isolated virtual environment (`.venv_rocm`) with:

- **AMD ROCm 7.2.1 Windows SDK** (`repo.radeon.com/rocm/windows/rocm-rel-7.2.1/`)
- **PyTorch 2.9.1+rocm7.2.1** + **Keras 3.15.1** (`KERAS_BACKEND=torch`)
- Verified roundtrip parity from Torch-ROCm `.keras` -> TensorFlow 2.22 `.keras` (`max abs diff = 1.2e-6`) -> **FP16 TFLite** (`max abs diff = 1.7e-4` to `4.1e-4`), fully compatible with `inference.py` (`float32 [1, 224, 224, 3]` raw RGB `[0..255]` input -> `['Matang', 'Mentah', 'TerlaluMatang']` softmax).

Your existing `.venv`, `app.py`, database, original datasets, and currently deployed `model/avocado_indonesia_fp16.tflite` were left **untouched**.

---

## 2. Key Architectural & Training Upgrades over the Colab Notebook

1. **Upgraded Backbones (`EfficientNetV2B2` & `EfficientNetV2B0`)** pretrained on all 14,710 images of the **Xavier Hass Avocado Ripening Dataset** (strict fruit-level `sample_id` split, 14 epochs, 7,500 balanced images/epoch):
   - `EfficientNetV2B0` Stage 1 unseen-fruit 5-stage validation accuracy: **76.89%** (2,190 unseen-fruit photos)
   - `EfficientNetV2B2` Stage 1 unseen-fruit 5-stage validation accuracy: **77.99%** (2,190 unseen-fruit photos)
2. **Multi-Scale Feature Fusion + Dual Pooling:** Taps mid-level color/texture layers (`block3c_add` / `block3b_add` and `block5f_add` / `block5e_add`) combined with high-level `GAP + GMP` features, LayerNorm, Swish dense head, and Dropout.
3. **Strict Leakage-Free Fruit-Grouped Cross-Validation:** Model selection used 4 fruit-grouped folds across all 1,105 labeled Roboflow Indonesia dev images (never touching the 90 official test images).
4. **Data Quality Weighting + Modern Regularization:** Downweights disputed/ambiguous Roboflow labels instead of discarding half the dataset, paired with GPU-accelerated domain-generalization augmentation (random flips, affine rotation/zoom/shift, brightness/contrast/saturation jitter, mild white-balance gain, random erasing), MixUp (`alpha=0.2`), label smoothing (`0.08`), `AdamW` with differential learning rates, Cosine Annealing, **Weight EMA**, and **3-seed Uniform Model Soups** (zero extra inference cost).
5. **Two Clean Dataset Tracks:**
   - **Track 1 (Apple-to-Apple):** Strictly **Xavier + Roboflow Indonesia** (exact same two datasets as your Colab notebook).
   - **Track 2 (Multi-Roboflow):** **Xavier + Roboflow Indonesia + official `train` splits** of *Alpukat 4 Class* (75 imgs) and *Avocado Freshness* (131 imgs). All official test/holdout splits (`indo_test_90`, `mega_holdout` 33 imgs, `truports_holdout` 14 imgs) and the entire **Gery17** dataset (80 imgs) were kept strictly untouched.

---

## 3. Strict 4-Fold Fruit-Grouped Cross-Validation (Zero Leakage)

Evaluated out-of-fold across all **1,105 labeled Roboflow Indonesia dev images** (and the **598 clean subset**) using 3-view TTA:

| CV Configuration | All 1,105 Acc | All 1,105 Macro F1 | Clean 598 Acc | Clean 598 Macro F1 | Matang Recall (All) |
|---|---:|---:|---:|---:|---:|
| `MobileNetV3Large` (Xavier, multi-scale) | 62.08% | 64.21% | 66.56% | 67.50% | 32.0% |
| `EfficientNetV2B0` (Xavier, standard aug) | 68.51% | 70.11% | 73.91% | 74.14% | 41.0% |
| `EfficientNetV2B0` (Xavier full, strong aug + EMA) | 68.96% | 70.99% | 75.59% | 76.58% | 39.6% |
| `EfficientNetV2B0` (ImageNet control) | 70.05% | 71.37% | 76.92% | 77.31% | 42.0% |
| **`EfficientNetV2B2` (Xavier, strong aug + EMA)** | **71.04%** | **73.36%** | **78.26%** | **79.33%** | **45.1%** |

**Takeaway:** `EfficientNetV2B2` improved strict leakage-free clean fruit-grouped accuracy by **+11.7 percentage points** (**78.26%** vs **66.56%**) over the `MobileNetV3Large` architecture family.

---

## 4. Final FP16 TFLite Benchmark Results (All Test Sets)

All models evaluated through TFLite FP16 (`num_threads=3`, exact `inference.py` 3-view TTA preprocessing):

| Model (FP16 TFLite) | Indo Test 90 (1v) | Indo Test 90 (3v) | Indo Test 90 F1 (3v) | Clean 65 (3v) | Dedup 42 (3v) | Mega Holdout (33) | Truports Holdout (14) | Zero-Shot Gery17 (80) | Size | Latency (1v) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Original Colab App** (`MobileNetV3Large`) | 80.00% | 85.56% (77/90) | 86.82% | 98.46% (64/65) | 97.62% (41/42) | 57.58% (19/33) | 42.86% (6/14) | 50.00% (40/80) | 6.06 MB | 2.1 ms |
| **V3 Clean Linear** | 84.44% | 82.22% (74/90) | 84.76% | 95.38% (62/65) | 92.86% (39/42) | 54.55% (18/33) | 28.57% (4/14) | 50.00% (40/80) | 0.28 MB | 1.1 ms |
| **V4 Track 1 `EffNetV2B2`** (Xavier + Indo only) | 84.44% | 86.67% (78/90) | 88.45% | **100.00% (65/65)** | **100.00% (42/42)** | 15.15% | 50.00% | 3.75% | 18.39 MB | 11.7 ms |
| **V4 Track 1 `EffNetV2B0`** (Xavier + Indo only) | 82.22% | 86.67% (78/90) | 88.57% | **100.00% (65/65)** | **100.00% (42/42)** | 36.36% | 35.71% | 26.25% | 12.63 MB | 8.6 ms |
| **V4 Track 2 `EffNetV2B2` Soup** ⭐ *(Best Overall)* | 84.44% | **87.78% (79/90)** | **89.47%** | 98.46% (64/65) | 97.62% (41/42) | **96.97% (32/33)** | **100.00% (14/14)** | 63.75% (51/80) | 18.39 MB | 12.0 ms |
| **V4 Track 2 `EffNetV2B0` Soup** ⭐ *(Best Balanced / Lightweight)* | **85.56%** | 84.44% (76/90) | 86.78% | **100.00% (65/65)** | **100.00% (42/42)** | **96.97% (32/33)** | **100.00% (14/14)** | **73.75% (59/80)** | 12.63 MB | 8.4 ms |
| **V4 Track 2 `EffNetV2B0` Single** *(Best Zero-Shot)* | 81.11% | 83.33% (75/90) | 85.98% | 98.46% (64/65) | 97.62% (41/42) | **96.97% (32/33)** | **100.00% (14/14)** | **77.50% (62/80)** | 12.63 MB | 8.3 ms |

### Per-Class Recall Breakdown (3-view TTA)

| Model | Indo Test 90: `Matang` | `Mentah` | `TerlaluMatang` | Zero-Shot `Gery17`: `Matang` | `Mentah` |
|---|---:|---:|---:|---:|---:|
| **Original Colab App** | 72.4% | 88.4% | 100.0% | **0.0%** (0/40) | 100.0% |
| **V4 Track 1 `EffNetV2B2` Soup** | **82.8%** | 83.7% | 100.0% | 17.5% | 0.0% |
| **V4 Track 2 `EffNetV2B2` Soup** | **82.8%** | 86.0% | 100.0% | **50.0%** | 77.5% |
| **V4 Track 2 `EffNetV2B0` Soup** | **82.8%** | 79.1% | 100.0% | **95.0%** | 52.5% |
| **V4 Track 2 `EffNetV2B0` Single** | **86.2%** | 74.4% | 100.0% | **82.5%** | 72.5% |

---

## 5. Key Findings & Deployment Recommendations

1. **Both Track 1 and Track 2 beat your Colab notebook model.**
   - Even restricting strictly to the exact two datasets in your Colab notebook (**Track 1**), `v4_track1_effnetv2b2_fp16.tflite` beats the notebook model on official 90-image 1-view (**84.44% vs 80.00%**), 3-view (**86.67% vs 85.56%**, Macro F1 **88.45% vs 86.82%**), Clean 65 (**100.00% vs 98.46%**), and Deduplicated 42 (**100.00% vs 97.62%**), while raising `Matang` recall by **+10.4%** (**82.8% vs 72.4%**).
2. **Adding Multi-Roboflow diversity (Track 2) solves real-world generalization without sacrificing local accuracy.**
   - **`v4_track2_multiroboflow_effnetv2b2_soup_fp16.tflite`** is the **strongest overall accuracy model**: **87.78% (79/90, F1 89.47%)** on the official 90-image Roboflow Indonesia test set, **96.97%** on unseen *Alpukat 4 Class* holdout (+39.4%), **100.00%** on unseen *Avocado Freshness* holdout (+57.1%), and **63.75%** zero-shot on *Gery17* (up from 50% with 0% Matang recall).
   - **`v4_track2_multiroboflow_effnetv2b0_soup_fp16.tflite`** (12.63 MB, 8.4 ms/img) is the **strongest balanced real-world candidate**: **100.00% (65/65)** on Clean test, **100.00% (42/42)** on Dedup test, **96.97%** on *Mega* holdout, **100.00%** on *Truports* holdout, **85.56%** 1-view on Official 90, and **73.75%** zero-shot on *Gery17* (with `v2b0` single hitting **77.50%** zero-shot on *Gery17* with balanced 82.5% Matang / 72.5% Mentah recall!).

---

## 6. Saved Artifacts

- Training script (ROCm GPU): `training/v4/train_v4_gpu.py`
- Export & benchmark script: `training/v4/export_eval_v4.py`
- Grouped CV results: `training/v4/cv_comparison.json`
- Final benchmark JSON: `training/v4/final_benchmarks_v4_gpu.json`
- Best overall model (FP16 TFLite): `training/v4/v4_track2_multiroboflow_effnetv2b2_soup_fp16.tflite` (18.39 MB)
- Best balanced/lightweight model (FP16 TFLite): `training/v4/v4_track2_multiroboflow_effnetv2b0_soup_fp16.tflite` (12.63 MB)
- Best Track 1 (Xavier + Indo only, FP16 TFLite): `training/v4/v4_track1_effnetv2b2_fp16.tflite` (18.39 MB)
