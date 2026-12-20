# Historical test set audit

The original Indonesian test folder contains 90 readable 640 × 640 JPEGs. All filenames match exactly one row with exactly one positive class. The SHA-256 checks match the previous audit. No two test files were identical by file bytes or decoded RGB pixels, and no test image was identical to a retained V3 training image. No source files or labels were modified.

## Reproduced predictions

| Original labels | Photos | App correct, three views | V3 correct, full image |
|---|---:|---:|---:|
| Matang | 29 | 21 | 23 |
| Mentah | 43 | 38 | 35 |
| TerlaluMatang | 18 | 18 | 18 |
| Total | 90 | 77 (85.56%) | 76 (84.44%) |

The two FP16 reruns matched the saved predictions individually. The 69 files named aug_ accounted for 61 correct results for each model. The app got 16 of 21 angle views right and V3 got 15.

## Independence and label uncertainty

The 90 images fall into 33 inferred related-image groups from the original audit. Of those 90 photos, 83 share a group with at least one of the 598 retained training photos. The other seven include three Matang and four Mentah photos, with no TerlaluMatang examples. They cannot support a three-class accuracy estimate.

Direct visual matching found 535 strong test-to-training pairs involving 69 test photos. Eight test photos matched at least one training image with another label. Within the test set, 56 strong pairs involved 51 photos. Nineteen pairs had different labels, involving 17 photos. An additional eight photos came from angle series P15, P16 and P19 with mixed labels. The eight test-to-training disagreements were already included among those 25 flagged photos.

All 25 flags concern Matang versus Mentah. The flags were based on images and annotations, independently of model errors. They account for 12 of the app's 13 errors and 11 of V3's 14 errors. The true ripeness cannot be inferred from similarity alone. Do not discard flagged examples to compute a higher accuracy or change labels to agree with predictions.

## Method and review files

The screen compared each test photo with every other test photo and each retained V3 photo, including reflections. It used SIFT keypoints, an initial geometric screen for different filename series, then affine alignment. Strong matches required at least 35 inliers, 85% foreground overlap and 0.65 aligned texture correlation. These criteria can miss relationships or conflate similar views. A group match can also arise indirectly through filenames and chains of matches.

Photo numbers start at one in test CSV order. The review sheet uses those numbers. The photos CSV records all predictions, match counts and references to conflicting examples. The strong pairs CSV contains individual match measurements. To repeat the numerical checks, use the project Python environment to run training/check_pairs.py followed by training/check_test.py from the project root.

Keep these photos for regression checks. For a final accuracy estimate, reserve independently labeled fruit from all three classes before tuning and keep every view and augmentation of each fruit in a single split.
