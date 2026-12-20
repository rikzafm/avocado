# Alpukat Scan retraining results

20 December 2026

**Keep the current app model.** The smaller candidate classified two additional photos correctly in single-view inference, but lost three correct predictions against the deployed three-view pipeline. Both models recognized all 18 historical TerlaluMatang photos. There is no independent evidence of a gain on new fruit.

## Historical comparison

| FP16 inference | Correct | Accuracy | Macro F1 | Matang recall | Mentah recall | TerlaluMatang recall |
|---|---:|---:|---:|---:|---:|---:|
| Original, full image | 72/90 | 80.00% | 82.47% | 19/29 | 35/43 | 18/18 |
| Current app, three views | 77/90 | 85.56% | 86.82% | 21/29 | 38/43 | 18/18 |
| Candidate, full image | 74/90 | 82.22% | 84.60% | 21/29 | 35/43 | 18/18 |
| Candidate, three views | 74/90 | 82.22% | 84.60% | 21/29 | 35/43 | 18/18 |

The candidate corrected five app errors and introduced eight. All 16 remaining mistakes involved Matang and Mentah. The two versions of the three-view candidate agreed on 88/90 labels after conversion from Keras to FP16. They both scored 74/90. The isolated Flask app returned the expected FP16 label for every upload and recorded 90 results in one temporary batch. The current app's predictions matched the saved earlier results on all 90 images.

The candidate file is 270,856 bytes versus 6,059,796 bytes for the deployed model. On the local CPU, average interpreter time per view was 1.11 ms versus 2.18 ms in a single run. This timing excludes decoding, resizing and network requests.

## Where the labels and splits limit the result

All 1,200 Indonesian files decoded and had distinct file hashes. Four training rows and one validation row had no class. The remaining 1,105 development images included 412 Matang, 443 Mentah and 250 TerlaluMatang. Of these, 866 had augmented filenames. The 90 historical test images were excluded from all fitting and normalization.

To keep related images together, the audit linked matching source names, P-series identifiers, and visually similar images with at least 12 geometrically consistent SIFT matches spanning 55 pixels at 320-pixel resolution. The resulting 50 development groups are estimates. Transitive links can combine distinct fruit and unknown augmentations can escape matching. These groups do not establish physical fruit identity.

All 90 historical images had group overlap with development. Excluding every overlapping group would leave only 222 development photos. The old test photos were also used to select the original app's crop settings. Treat that benchmark as a regression check only.

The review list contains 197 development pairs with differing labels and at least 25 consistent matches spanning 100 pixels. Similarity cannot establish the correct label. The first 15 pairs are shown in review.jpg. No labels were changed. Check conflicting series against the original fruit records before using them as ground truth.

## Validation and training

The Radeon RX 9070 XT ran the classifier training through OpenCL. Ten GPU weight updates agreed with a NumPy reference within 3.3 × 10⁻⁹. TensorFlow 2.22 detected only the CPU, which ran backbone extraction, convolution fine-tuning and conversion. The archive's existing five-class Xavier weights supplied the starting backbone. The Indonesian stage was retrained. Xavier pretraining was not repeated.

Each experiment trained on three groups of folds and predicted the fourth, rotating over four folds. Model selection used mean fold macro F1. Accuracy below pools the predictions for all 1,105 development images. These are development estimates because the same folds informed model choice. The older Indonesian model cannot be compared fairly on these folds because it may already have trained on their images.

| Selected setting per experiment | Pooled accuracy | Mean fold macro F1 |
|---|---:|---:|
| ImageNet backbone, frozen | 57.65% | 59.56% |
| Xavier backbone, frozen | 59.37% | 62.19% |
| Xavier, final convolution tuned for two epochs | 60.81% | 62.32% |
| Xavier, pooled intermediate features | 64.80% | 66.27% |
| Follow-up with prototype similarities | 62.81% | 63.81% |
| Follow-up with less weight on conflicting examples | 63.98% | 64.25% |

The selected model combines average-pooled activations from MobileNetV3Large expansion blocks 1, 3, 5 and 7 with a three-class softmax head. Training used full images, 90% crops and horizontal flips for 400 full-batch updates. The head was refitted on all labeled development rows. Three further assignments of the same groups yielded 64.52%, 65.43% and 65.52% accuracy. No follow-up replaced the selected candidate.

| Grouped validation, actual class | Predicted Matang | Predicted Mentah | Predicted TerlaluMatang |
|---|---:|---:|---:|
| Matang | 168 | 229 | 15 |
| Mentah | 121 | 314 | 8 |
| TerlaluMatang | 4 | 12 | 234 |

## Next decision

Prioritize independent Indonesian fruit with a stable fruit ID and ripeness verified at capture, especially at the Mentah to Matang transition. Retain all views of a fruit in one split. Reserve an untouched set before any further tuning, then compare both frozen app pipelines on those same fruit. The current data cannot establish a 90% accuracy claim.

The run directory contains the candidate weights, checksums and metrics in benchmark.json, per-photo predictions in benchmark.csv, the split manifest, the review queue and detailed validation results. Reproduction instructions are in the parent training directory.
