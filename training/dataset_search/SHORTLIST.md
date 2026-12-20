# External avocado ripeness datasets

The most useful immediate check is the difference between Mentah and Matang. The sources below do not establish an independent three-class accuracy estimate yet.

## Checked against local files

**[Gery17 on Kaggle](https://www.kaggle.com/datasets/gery17/classification-nutritional-levels-in-avocados)** contains 120 distinct JPEG files. The folders have 40 Matang, 40 Mentah and 40 Stengah Matang images. No SHA-256 hashes matched the project's 1,200 Indonesian or 14,710 Xavier images. The filenames repeat four fruit numbers with ten views per class and number. Do not count each view as an independent fruit. The collection's license is listed as unknown.

For a two-class diagnostic, use the 80 Matang and Mentah photos and report any TerlaluMatang output as an error. Keep the intermediate class separate. Review the photos for related views and potential reuse before drawing conclusions. Exact-file comparisons cannot rule out crops or edited copies.

**[Deivdf on Kaggle](https://www.kaggle.com/datasets/deivdf/avocado-ripeness-yolo-format)** contains 5,398 files under the image directories. Of these, 3,996 have a single ripeness annotation. Every one has a normalized filename matching a local Xavier photo, corresponding to 999 distinct source names. This includes all 401 individually ripeness-labeled test photos. There were also 34 exact byte matches across the splits. The other 1,402 images have generic avocado, multiple or empty annotations. Do not use this as an independent benchmark. See kaggle_inventory.csv for the file-level evidence. The source filename check removed export suffixes and retained the storage group, day, sample, side and final numeric index.

## Candidates from publisher listings

| Source | Published images | How to use it |
|---|---:|---|
| [Truports Avocado Freshness](https://universe.roboflow.com/truports-workspace/avocado-freshness) | 154 | Image classification with Unripe, Ripe, Overripe and Defected. Inspect provenance and counts, exclude Defected, then check for reuse before testing. |
| [MegaPaninggahanAvocado](https://universe.roboflow.com/megapaninggahanavocado/alpukat-4-class-ekiw9) | 167 | Indonesian labels. Use Matang and Mentah crops for a two-class check. Keep Busuk and Berjamur separate. |
| [Avocado Ripeness Prediction](https://universe.roboflow.com/avocado-ripeness-prediction-using-images/avocado-ripeness-prediction) | 999 | Ripe, Underripe and Overripe detection boxes. Check for Xavier reuse before cropping. The image count alone cannot establish provenance. |
| [Thanitas Workspace](https://universe.roboflow.com/thanitas-workspace/avocado-ncb3t) | 1,101 | Same three detection labels. Check provenance, object crops and duplicate views before testing. |
| [Kamat and colleagues, Mendeley Data](https://data.mendeley.com/datasets/zysvgmxcyz/1) | 1,333 originals across strawberries and avocados | Indian collection. Select only original avocado images. Unripe and ripe are relevant. Partially ripe and rotten should remain separate. |

The Roboflow and Mendeley listings above indicate CC BY 4.0. Their image contents have not been checked for overlap. The existing [Xavier collection](https://data.mendeley.com/datasets/3xd9n945v8/1) and [Wina Widiati export](https://universe.roboflow.com/wina-widiati-xufqc/kematangan-alpukat-otomatis) are already in the project. Neither is a new external test set.

Keep any selected evaluation fruit separate from training and tuning. Record the source and physical fruit identifier, use the same label mapping for both models, and report per-fruit results alongside per-image results where possible.
