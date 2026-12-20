# Retesting after label review

The current app classified 64 of 65 retained photos correctly. V3 classified 62 correctly. Both FP16 models and their inference settings were unchanged. The higher scores reflect a different set of photos. They do not demonstrate improved generalization.

| Evaluation set | Current app, three views | V3, full image |
|---|---:|---:|
| Original 90 | 77/90 (85.56%) | 76/90 (84.44%) |
| After setting aside conflicting labels | 64/65 (98.46%) | 62/65 (95.38%) |
| One representative per matched series | 41/42 (97.62%) | 39/42 (92.86%) |
| Set aside for label review | 13/25 (52.00%) | 14/25 (56.00%) |

The original audit flagged 25 photos for conflicting annotations before this rerun. Filtering removes 12 of the app's 13 errors and 11 of V3's 14 errors. No replacement labels were inferred. The 65 retained photos still include 61 with estimated group overlap with V3 training. Removing those leaves four photos in two groups, one Matang and three Mentah. The app got four correct and V3 got three. No TerlaluMatang photo remains in that subset, and the original app's training independence is unverified.

## Retained photos by original class

| Actual label | App correct | V3 correct |
|---|---:|---:|
| Matang | 19/19 | 18/19 |
| Mentah | 27/28 | 26/28 |
| TerlaluMatang | 18/18 | 18/18 |
| Macro F1 | 98.49% | 95.62% |

The app classified photo 12 as TerlaluMatang instead of Mentah. V3 classified photos 2 and 27 as Matang instead of Mentah and photo 89 as Mentah instead of Matang. Numbers use the original test CSV order.

The script verified image checksums and model hashes, reran inference, and matched all original predictions. In the prediction files, app is the deployed model and clean is V3. The confusion matrices in metrics.json use actual rows and predicted columns in Matang, Mentah, TerlaluMatang order. Run `.venv\Scripts\python.exe training/clean_test.py` from the project root to reproduce the filtered copies, manifests and scores from the earlier audit.
