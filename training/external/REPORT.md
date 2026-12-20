# External avocado ripeness evaluation

**Neither model reliably recognizes ripeness across these collections.** Across the three sources, 333 distinct full photos have compatible labels. The two binary diagnostics test only Matang and Mentah. The one three-class source is dominated by Mentah and includes many photos of crates and multiple fruit. Keep the results separate.

| Source and input | Matang / Mentah / TerlaluMatang | App correct | V3 correct | App / V3 macro F1 |
|---|---|---:|---:|---:|
| Gery17, whole photos | 40 / 40 / 0 | 40/80 (50.00%) | 40/80 (50.00%) | 50.00% / 33.33% |
| Alpukat 4 Class, whole photos | 43 / 65 / 0 | 55/108 (50.93%) | 62/108 (57.41%) | 42.85% / 59.56% |
| Alpukat 4 Class, same photos cropped | 43 / 65 / 0 | 51/108 (47.22%) | 53/108 (49.07%) | 43.01% / 52.01% |
| Avocado Freshness, whole photos | 32 / 108 / 5 | 66/145 (45.52%) | 30/145 (20.69%) | 27.54% / 15.49% |

## Interpretation

- **Gery17** — both models recognized all 40 Mentah examples. For every Matang photo, the app said TerlaluMatang and V3 said Mentah. Averaging class probabilities over the ten views in each of eight class-and-fruit-number groups gave 4/8 for both. Those numbers do not establish eight physically distinct fruit.
- **Alpukat 4 Class** — on whole photos V3 recognized 29/43 Matang and 33/65 Mentah. The app recognized 3/43 Matang and 52/65 Mentah. Always predicting Mentah would score 65/108 (60.19%). Both models lost accuracy when given tightly cropped fruit.
- **Avocado Freshness** — the app recognized 1/32 Matang, 63/108 Mentah and 2/5 TerlaluMatang. V3 recognized 29/32 Matang, 0/108 Mentah and 1/5 TerlaluMatang. Always predicting Mentah would score 108/145 (74.48%). The five overripe photos give an imprecise estimate. A scene with multiple fruit may be outside the intended single-fruit use case.

The earlier 98.46% and 95.38% scores were measured after filtering local label conflicts. That subset had extensive estimated overlap with V3 training. These external results show why those percentages should not be used to promise accuracy on new photos. This run did not change weights, tune thresholds, or install a model.

## Sources and exclusions

1. [Gery17, Classification nutritional levels in avocados](https://www.kaggle.com/datasets/gery17/classification-nutritional-levels-in-avocados). The 120 JPEGs include 40 intermediate-stage examples, which were excluded from scoring. The catalog license was unspecified. Keep the images local pending clarification.
2. [MegaPaninggahanAvocado, Alpukat 4 Class](https://universe.roboflow.com/megapaninggahanavocado/alpukat-4-class-ekiw9), CC BY 4.0. Used original images and their single annotated boxes. Of 167 sources, 108 had compatible labels. Excluded 39 Berjamur and 20 Busuk. The 401-image augmented export was not scored. The second pass used the exact box rounded to pixels without extra padding.
3. [Truports Workspace, Avocado Freshness](https://universe.roboflow.com/truports-workspace/avocado-freshness), version 2, CC BY 4.0. Used 145 of 154 images, excluding nine Defected. Ripe maps to Matang, Unripe to Mentah and Overripe to TerlaluMatang.

We used compatible photos across the external publishers' splits because the models were already frozen. Publisher training splits were never used to fit these models in this evaluation. None of the 333 scored full images had an exact SHA-256 match against 1,200 Indonesian and 14,710 Xavier files. A rotated and mirrored perceptual hash screen flagged 32 Gery17 images including 23 scored examples. Inspection of the nearest pairs showed different photos, so they were retained. This screening cannot establish that every fruit is independent or eliminate all possible reuse.

## Verification and files

The app averages the full image and 95% and 90% center crops. V3 uses one full view. Both use bilinear 224 × 224 RGB input, raw pixel values and the previous FP16 checksums. Every model keeps all three output choices, including on two-class datasets. Out-of-scope predictions count as errors. Macro F1 averages over classes present in the ground truth. Matrix order is Matang, Mentah, TerlaluMatang, with true classes by row. Scores are photo-level, with repeats likely correlated.

The combined predictions CSV includes excluded rows for traceability and a separate mega_crop entry for each paired crop. Filter to blank excluded and omit mega_crop to recover the 333 photos. The four metrics JSON files contain separate confusion matrices. Raw inputs and the comparison index are under dataset/external. The local models and original datasets were left unchanged.

From the project root, with the downloaded inputs in place, run the following in PowerShell to reproduce the individual results.

```powershell
.venv\Scripts\python.exe training/external_check.py
.venv\Scripts\python.exe training/external_eval.py
.venv\Scripts\python.exe training/verify_external.py gery17 truports mega_full mega_crop
```

For the next evaluation, reserve previously unseen Indonesian fruit, record a unique fruit ID and verify ripeness against physical observations at capture. Include variations in cultivar, lighting, background and camera distance. Keep all views of each fruit together. If these external photos inform further model development, use a new untouched collection for final testing.
