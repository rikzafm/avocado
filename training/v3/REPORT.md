# Cleaned dataset and retraining results

**Keep the existing app in place.** The new model made 76 correct predictions on the 90 historical photos. The previous retrained model made 74 and the deployed app made 77. The new model improved Matang recall but lost three correct Mentah predictions relative to the app. Its advantage over the previous retraining run was inconsistent across grouped validation splits.

## Historical regression check

| FP16 model | Full image | Three views | Selected macro F1 |
|---|---:|---:|---:|
| Original app weights, three views selected | 72/90 | 77/90 | 86.82% |
| Previous retraining, three views selected | 74/90 | 74/90 | 84.60% |
| Deduplicated control, three views selected | 75/90 | 75/90 | 85.48% |
| Cleaned model, full image selected | 76/90 | 74/90 | 86.67% |

The selected model uses the full image resized to 224 × 224, raw RGB float32 values and class order Matang, Mentah, TerlaluMatang. Averaging three crops as the app currently does would reduce its score. Keras and the FP16 export agreed on all 90 full-image predictions. The same 90 predictions were verified by uploading a batch to a temporary Flask app configured for single-image inference, with an isolated database. The deployed app and user history were left untouched.

| Actual class | Predicted Matang | Predicted Mentah | Predicted TerlaluMatang |
|---|---:|---:|---:|
| Matang | 23 | 6 | 0 |
| Mentah | 8 | 35 | 0 |
| TerlaluMatang | 0 | 0 | 18 |

The candidate fixed six errors by the app and introduced seven. None of the 90 files entered training. However, 83 belong to inferred groups also present in the cleaned training set, and earlier experiments used the same benchmark to choose app settings. New fruit with independently verified labels are needed to assess real-world accuracy.

## Cleaning and paired validation

All 1,200 Indonesian files decoded and matched the earlier SHA-256 manifest. Five missing labels and 90 test images were set aside. The 1,105 remaining rows represented 807 source filenames after removing Roboflow suffixes. One version per source counted toward consensus. P-series names grouped angle views. For augmented names, grouping required a common numbered prefix plus a chain of visual matches within the same validation group. Pairs were aligned using SIFT and an affine transform. Strong matches required at least 35 inliers, 85% foreground overlap and 0.65 correlation of high-pass grayscale texture. The process examined 2,683 development pairs and used no historical test labels.

The 75% consensus threshold was a conservative choice. It excluded 178 ambiguous views and 31 minority labels, leaving 598 images in 69 inferred series across 46 validation groups. These decisions are reversible. Some excluded examples may be correctly labeled. Distinct, visually similar fruit may be grouped together. The audit and review outcomes are in the cleaned dataset directory.

The comparison reused the previous four validation folds. Each model was scored on identical held-out rows, including the disputed ones. All label-based filtering occurred within groups that stayed together in each split. The original folds preserved the earlier model's confusion matrix exactly. The same procedure was repeated with three additional group assignments, using seeds 71, 321 and 9070.

| Training selection | First split, all 1,105 | Four-split mean, all 1,105 | Mean macro F1, all 1,105 | Four-split mean, retained 598 only |
|---|---:|---:|---:|---:|
| Previous model recipe | 64.80% | 65.07% | 68.18% | 69.40% |
| Export copies removed | 65.07% | 65.14% | 67.99% | 69.52% |
| Cleaned model with skin features | 62.99% | 65.41% | 67.06% | 71.49% |

Using exactly the old training settings after full filtering achieved 60.72% on the first split. Adding skin features and changing the training duration and inference settings produced the final candidate. Across four assignments, the candidate scored 61.63% to 70.32% on all labeled images. The split-to-split variation exceeds the small average gain. On the first fold it missed all 106 Matang examples. Retained-only scores describe a filtered subset and should not be compared with scores on the full dataset. These are development estimates because the first split influenced model selection.

## Training and artifacts

The RX 9070 XT trained the classifier heads through OpenCL. TensorFlow on CPU extracted features, exported the models and ran inference. The selected model combines 456 pooled features from four frozen Xavier-trained MobileNetV3Large blocks with fixed color and local contrast features. A new softmax head trained for 800 full-batch updates using inverse square-root class weights, horizontal flips and center crops. Selection used mean fold macro F1, then accuracy. For the final fit the script re-read the cleaned JPEGs and verified the computed features against the development cache. Xavier pretraining was reused. The separate control uses the previous architecture and all 807 labeled source representatives, including disputed examples.

The model files are clean.keras and clean_fp16.tflite. The deduplicated models are controls. The benchmark files contain per-image predictions and export checks. The paired_predictions file covers all 1,105 labeled development rows. The stability file contains all repeat results. The cv and skin files record the two model searches. The validation CSV refers to the initial texture-only search.

## Reproduction

Use the environment and v2 caches documented in the parent training README. Run from the project directory. Stop on any failed check. The scripts regenerate the v3 outputs and use the v2 manifest, match list, review queue, texture cache and frozen model.

```powershell
$py = '.venv\Scripts\python.exe'
foreach ($script in 'align','clean','retrain','skin','export_clean','verify_clean') {
    & $py "training/$script.py"
    if ($LASTEXITCODE -ne 0) { throw "Failed at $script" }
}
```
