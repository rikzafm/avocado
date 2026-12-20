# Avocado classifier retraining plan

Goal: reduce confusion between Matang and Mentah on new Indonesian avocado photos while preserving TerlaluMatang recall and compatibility with Alpukat Scan.

## Starting point

- The original MobileNetV3Large scored 72/90 (80.00%) in the earlier evaluation. The app averaged the full photo and 95% and 90% center crops and scored 77/90 (85.56%). The saved results match the Indonesian test filenames and labels. Eight Matang photos were called Mentah, four Mentah were called Matang, and one Mentah was called TerlaluMatang. All 18 TerlaluMatang photos were correct.
- The earlier work used the 90 photos to choose the crop strategy. Keep them as a historical benchmark only. Of these, 69 filenames start with aug_ and all 10 P-series identifiers in the other 21 photos also occur in training. This makes independence uncertain.
- The Indonesian data contains 930 training, 180 validation and 90 test images. Four training rows and one validation row have no class. Seven of the 12 P-series identifiers have both Matang and Mentah annotations across angles. Verify what the identifiers represent before interpreting these as label errors.
- The original archive at D:/Downloads/Avocado Model.zip contains both the five-class Xavier and three-class Indonesian Keras checkpoints. The Xavier workbook lists 14,722 names, of which 14,710 match available JPEGs. Ignore __MACOSX. Reuse the Xavier checkpoint first to avoid rebuilding its five-class task or inventing a mapping to Indonesian labels.

## Experiments

1. **Preserve and reproduce the baseline.** Record model checksums, label order, preprocessing, seeds and software versions. Verify the archived checkpoints load and reproduce the current app predictions. Keep all candidate files separate from the running app. Time a short local training run before estimating the full runtime.
2. **Audit and partition the data.** Use the Indonesian train and validation folders for development. Quarantine unlabeled rows, unreadable files and confirmed contradictory duplicates. Review mixed-label series using contact sheets. Link related views, flips, source filenames and visually verified near-duplicates across all splits. Exclude confirmed relatives of historical test images from development where feasible and document overlap. Keep one group in one split and apply new augmentation only to training. Report independent group counts per class and flag untraceable augmented images.
3. **Compare training strategies.** Use grouped, class-balanced folds if enough independent fruit groups remain. Fit a new three-class head on the frozen Xavier backbone, then fine-tune its upper layers at a low learning rate with early stopping. Compare with the same architecture starting from ImageNet weights. Use modest rotations, flips, crops and lighting changes while retaining ripeness color cues. Test class weighting only if the cleaned data warrants it. Keep the original Indonesian checkpoint as the deployed reference because it may have seen regrouped development images.
4. **Choose on validation data.** Compare single-image and three-crop inference separately. Select using mean macro F1 across groups or folds, then accuracy and per-class recall. Check stability across seeds and inspect Matang/Mentah errors. Freeze the model and inference settings before scoring the historical benchmark.
5. **Verify the exported model.** Export the selected Keras checkpoint to FP16 TFLite with 224 x 224 RGB input and the existing label order. Check prediction agreement, latency and batch uploads in an isolated copy of the app. Report accuracy, macro F1, confusion matrices, per-class recall and individual errors for both the current and candidate app pipelines.
6. **Decide on deployment.** For a reliable comparison, evaluate both frozen pipelines on the same independently labeled Indonesian fruit unseen by either model. If none are available, report grouped development estimates and historical scores separately and keep the candidate staged. Recommend replacement only if accuracy and macro F1 improve, Matang/Mentah confusions fall and TerlaluMatang recall holds up. Keep the existing FP16 model available for rollback.

## Deliverables

Reproducible training and evaluation scripts, a split manifest and label audit, versioned Keras and TFLite files, and an evaluation report with a deployment recommendation. Leave original datasets, scan history and existing weights intact.
