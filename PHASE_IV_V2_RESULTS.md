# Phase IV v2 — Optimised custom CNN and final test result

Completed on 6 December 2026 on branch `cnn-training` (Niketh P), with team approval for the optimisation runs, external pretraining and one final test evaluation.

## Outcome

The final custom CNN is an equal-weight ensemble of three training seeds of configuration **E3** (optimised training, initialised from feature layers pretrained on an external potato leaf dataset). It was locked on validation results and then evaluated **once** on the 450 reserved test images.

| Model | Validation accuracy | Validation macro-F1 | Test accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|
| B1 InceptionV3 + SVM (v1) | 68.87% | 63.36% | not measured | not measured |
| v5 ConvNeXt-Tiny + RBF SVM | 82.12% | 80.04% | 83.11% (374/450) | 79.51% |
| C1 CNN, standard loss (24 Nov) | 79.03% | 73.02% | not measured | not measured |
| E1 optimised CNN, standard loss | 85.65% | 82.07% | – | – |
| E2 optimised CNN, square-root class weights | 83.00% | 80.04% | – | – |
| E3 optimised CNN + PLDD-UP pretraining (seed 42) | 87.64% | 83.84% | – | – |
| E3 seed 7 | 88.52% | 85.84% | – | – |
| E3 seed 21 | 87.86% | 83.77% | – | – |
| **Final: E3 three-seed ensemble** | **88.52%** (401/453) | **84.52%** | **84.89%** (382/450) | **81.81%** |

The drop from validation (88.5% → 84.9% accuracy) is expected, because validation chose the configuration, the checkpoint of every run and the final model. **The test score is the honest estimate**; validation scores of all models are optimistic. v5 was evaluated once on the same test images afterwards (see [CNN vs v5 on test](#cnn-vs-v5-on-the-test-partition)); v1–v4 have not been evaluated on test.

The final ensemble uses three 4.7 MB models (14.2 MB in total, 1.18 million parameters each), against about 112 MiB for the v5 bundle. Test inference for 450 images took 9 seconds on the RTX 3050 Ti, including test-time augmentation.

## CNN vs v5 on the test partition

v5 was evaluated once on the same 450 test images on 6 December 2026, using the published release bundle (`inference-models-v1`) and the interface's own `ImagePredictor` ([scripts/evaluate_svm_bundle.py](scripts/evaluate_svm_bundle.py)). Before the test run, the downloaded bundle reproduced all 453 recorded v5 validation predictions ([check](reports/v5-check-val/metrics.json)), confirming it is the same model.

| Model | Test correct | Test accuracy | Test macro-F1 | Bundle size |
|---|---:|---:|---:|---:|
| **CNN (E3 three-seed ensemble)** | **382 / 450** | **84.89%** | **81.81%** | 14.2 MB |
| v5 ConvNeXt-Tiny + RBF SVM | 374 / 450 | 83.11% | 79.51% | about 112 MiB |

| Category | Test images | CNN recall | v5 recall |
|---|---:|---:|---:|
| Bacteria | 85 | **94.12%** | 91.76% |
| Fungi | 109 | 85.32% | **87.16%** |
| Healthy | 29 | **82.76%** | 65.52% |
| Nematode | 12 | **58.33%** | 41.67% |
| Pest | 95 | **77.89%** | 70.53% |
| Phytophthora | 43 | 76.74% | **83.72%** |
| Virus | 77 | 92.21% | **96.10%** |

**Is the difference real?** On the same images, both models were right on 342, only the CNN was right on 40, only v5 on 32, and both were wrong on 36. An exact McNemar test on those 40 vs 32 disagreements gives p = 0.41, so **the 8-image accuracy gap is not statistically significant** on 450 images: the two models perform similarly overall. The clearer differences are per category: the CNN is better on healthy (+5 images), pest (+7) and nematode (+2), and v5 on phytophthora (+3) and virus (+3). v5 confuses pest with fungi more often (19 pest images predicted as fungi, against 8 for the CNN). The CNN is about 8 times smaller.

Reports: [v5 test metrics](reports/v5-final-test/metrics.json), [predictions](reports/v5-final-test/test_predictions.csv), [confusion matrix](reports/v5-final-test/confusion_matrix.csv), [run record](reports/v5-final-test/run.json).

## Smart check (confidence-based fallback)

Added on 7 December 2026 to the Streamlit app ([leaflab/fallback.py](leaflab/fallback.py), [INTERFACE.md](INTERFACE.md#smart-check-cnn--v5-fallback)). The CNN ensemble answers when its top probability is at least the threshold. Otherwise V5 is consulted: if both agree the answer is kept but flagged for checking; if they disagree, the answer comes from the model with the higher validation precision for the category it predicted, and the result is marked uncertain.

**Settings chosen on validation only** ([config](reports/fallback/config.json), [threshold search](reports/fallback/threshold_search_val.json)). Thresholds from 50% to 95% were compared by validation macro-F1, then accuracy, then the higher threshold. 50% was selected, but 50–70% differed by at most one validation image. The tie-break uses validation precision, not the test per-category results reported above. V5 does not output probabilities (its SVM was trained without them), so its answer, not a confidence, is used.

| Data | Accuracy | Macro-F1 | Confident | Agreed (flagged) | Uncertain (flagged) |
|---|---:|---:|---:|---:|---:|
| Validation (selection) | 88.96% | 84.97% | 411, 93.7% correct | 16, 37.5% correct | 26, 46.2% correct |
| Test (estimate) | **86.22%** (388/450) | **83.24%** | 390, 90.8% correct | 28, 75.0% correct | 32, 40.6% correct |

On test, the fallback changed 12 CNN answers: 8 became correct and 2 became incorrect. It is 6 images above the CNN alone and 14 above V5. Because both models' test results were known when the rule was designed, the test figure is an **estimate**: the settings were not tuned on test, but the idea was chosen after seeing test results. A confirmation needs new images.

The main benefit is the **flag**: confident answers were right about 91% of the time on test, while the 60 flagged photos were right about 57% of the time, so the flag points users to the photos that need an expert. Agreement between the models after a low-confidence CNN answer is not strong evidence on its own (37.5% correct on validation), so the app asks users to double-check those too.

**Nematode caution (7 December).** Nematode is the weakest category (6 of 12 correct on test, with misses mostly predicted as bacteria at 64–67% confidence). The dataset paper describes these photos as yellowing leaves with symptoms similar to water and nutrient deficiency ([Shabrina et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10733095/)), so leaf images alone may not identify nematode damage reliably. The app therefore adds a root-check advice note when nematode is the answer, V5's answer, or at least 10% of the CNN's probability (chosen on validation: 14 of 453 photos, covering 8 of 9 nematode photos). An online search found no independent nematode leaf-photo dataset: other listings were copies of this dataset, an apparently derived and augmented Kaggle set, or microscope images of the worms.

Reports: [validation](reports/fallback/validation_metrics.json) and [test](reports/fallback/test_metrics.json) metrics, with per-image decisions in `validation_decisions.csv` and `test_decisions.csv`.

## What changed from C1

The plan, including the selection rule and the single test evaluation, was written to [reports/cnn-v2-plan.json](reports/cnn-v2-plan.json) before any v2 training run. The architecture is unchanged (four convolution blocks, 32/64/128/256 filters). The training changes, all implemented in [leaflab/cnn.py](leaflab/cnn.py):

| Setting | C1 | v2 (E1–E3) | Why |
|---|---|---|---|
| Epochs / patience | 50 / 8 | 100 / 30 | C1 was still improving at epoch 49 |
| Optimiser | Adam | AdamW, weight decay 0.01 | Penalises large weights, reducing overfitting |
| Learning rate | constant 0.001 | 5-epoch linear warm-up, then cosine decay to 1% | Stable start, fine adjustment at the end |
| Loss | cross-entropy | cross-entropy with label smoothing 0.1 | Discourages over-confident predictions |
| Augmentation | crops, flips, rotation, colour jitter | the same plus RandAugment (2 operations, magnitude 9) and random erasing (p = 0.25) | More varied training images from the same 2,112 photos |
| Evaluation | single centre crop | test-time augmentation: average of original, horizontal flip and vertical flip | Steadier predictions |
| Initialisation | random | E3: feature layers copied from the PLDD-UP pretrained model; new 7-class output layer | Learn general leaf features from 15,265 extra images |

E2 used square-root class weights (milder than C2's full weights). It did not beat standard loss, so E3 used standard loss, as the plan specified.

## External pretraining data (PLDD-UP)

- Source: *PLDD-UP: Potato Leaf Disease Dataset from Uttar Pradesh, India*, Mendeley Data, version 1, [DOI 10.17632/3j4nfkvp2n.1](https://doi.org/10.17632/3j4nfkvp2n.1), licensed CC BY 4.0. Three classes: early blight, late blight, healthy. The three archives were verified against the published SHA-256 values.
- Used **only for pretraining**. The project's 7-category training, validation and test partitions are unchanged, and every reported score above is on project images.
- Duplicate audit ([audit.json](reports/external-pldd-up/audit.json), [manifest.csv](reports/external-pldd-up/manifest.csv)): every PLDD-UP image was compared with all 3,015 project images (train, validation **and** test) by file hash, pixel hash and difference hash (distance ≤ 4, also against the mirrored image). **No PLDD-UP image matched a project image**; the closest was at distance 7. 254 internal PLDD-UP duplicates were removed, leaving 15,265 images (early blight 4,748, healthy 4,448, late blight 6,069).
- Pretraining ([run](reports/cnn-pretrain-pldd/run.json)): 30 epochs on 14,503 images, 97 minutes. On a 762-image PLDD-UP hold-out it reached 95.14% accuracy and 95.22% macro-F1. That number only shows that the features were learned; it says nothing about the 7 project categories.

The raw archives (`data/external/pldd-up/`) and the image cache stay local under the existing Git exclusions.

## Results by category

| Category | Validation images | Validation recall | Validation F1 | Test images | Test recall | Test F1 |
|---|---:|---:|---:|---:|---:|---:|
| Bacteria | 82 | 96.34% | 95.76% | 85 | 94.12% | 91.95% |
| Fungi | 111 | 93.69% | 92.04% | 109 | 85.32% | 84.93% |
| Healthy | 31 | 83.87% | 80.00% | 29 | 82.76% | 81.36% |
| Nematode | 9 | 66.67% | 66.67% | 12 | 58.33% | 63.64% |
| Pest | 87 | 83.91% | 83.43% | 95 | 77.89% | 79.57% |
| Phytophthora | 47 | 76.60% | 83.72% | 43 | 76.74% | 82.50% |
| Virus | 86 | 89.53% | 90.06% | 77 | 92.21% | 88.75% |

Compared with C1 on validation, healthy recall rose from 51.6% to 83.9%, nematode from 44.4% to 66.7%, fungi from 87.4% to 93.7% and phytophthora from 63.8% to 76.6%.

**Remaining errors on test.** Fungi/pest confusion is still the largest: 9 fungi images were predicted as pest and 8 pest images as fungi. Four of 12 nematode images were predicted as bacteria. Six phytophthora images were predicted as fungi. The full matrix is in [confusion_matrix.csv](reports/cnn-final-test/confusion_matrix.csv).

## Limits

- Validation selected the configuration (E1/E2/E3), each run's best epoch and the use of three seeds, so validation scores are optimistic. The single test evaluation was run after the model was locked and nothing was changed afterwards.
- v1–v4 have no test scores. The CNN–v5 accuracy difference on test is not statistically significant (p = 0.41).
- Nematode has 9 validation and 12 test images, so its recall moves by 8–11 points per image.
- Seed results varied (validation macro-F1 83.8%–85.8%), which is why the final model averages three seeds.
- Exact numeric reproduction on other hardware or package versions is unverified; some CUDA operations are not fully deterministic.
- The published 62.6% used a different image selection and ten-fold protocol, so these results do not establish improvement over the paper.

## Verification and artifacts

All automated tests pass, including 12 new tests in [tests/test_cnn_options.py](tests/test_cnn_options.py): square-root weights, warm-up and cosine schedule, strong augmentation, test-time augmentation, pretrained-feature copying, ensemble averaging, the test-split confirmation guard, and the external-data duplicate exclusion. Smoke runs confirmed pretraining, `--init-from` and `cnn-evaluate` before the full runs.

- Plan and selection: [cnn-v2-plan.json](reports/cnn-v2-plan.json), [cnn-final-selection.json](reports/cnn-final-selection.json)
- Final test: [metrics](reports/cnn-final-test/metrics.json), [predictions](reports/cnn-final-test/test_predictions.csv), [confusion matrix](reports/cnn-final-test/confusion_matrix.csv), [run record with model hashes](reports/cnn-final-test/run.json)
- Ensemble on validation: [reports/cnn-final-ensemble-val](reports/cnn-final-ensemble-val/metrics.json)
- Individual runs: [E1](reports/cnn-opt-v2/run.json), [E2](reports/cnn-optsqrt-v2/run.json), [E3](reports/cnn-pre-v2/run.json), [E3 seed 7](reports/cnn-pre-v2-seed7/run.json), [E3 seed 21](reports/cnn-pre-v2-seed21/run.json), [pretraining](reports/cnn-pretrain-pldd/run.json); each folder also has `metrics.json`, `history.csv`, predictions and a confusion matrix.

Model bundles `runs/cnn-pre-v2`, `runs/cnn-pre-v2-seed7` and `runs/cnn-pre-v2-seed21` (each `model.pt` plus `metadata.json`) stay local under the existing Git exclusions.

## Reproduction

```powershell
# 1. Audit PLDD-UP against all project images (EB.zip, LB.zip, Healthy.zip in data/external/pldd-up)
& ./.venv/Scripts/python.exe -m leaflab external-prepare --archives data/external/pldd-up/EB.zip data/external/pldd-up/LB.zip data/external/pldd-up/Healthy.zip --out reports/external-pldd-up --cache runs/external-cache/pldd-up --workers 4
# 2. Run the declared plan (E2, pretraining, E3, extra seeds, validation ensemble); E1 is the same `cnn` command with --variant standard
& ./.venv/Scripts/python.exe scripts/run_cnn_v2_plan.py
# 3. The single final test evaluation
& ./.venv/Scripts/python.exe -m leaflab cnn-evaluate --models runs/cnn-pre-v2 runs/cnn-pre-v2-seed7 runs/cnn-pre-v2-seed21 --split test --confirm-final-test --report reports/cnn-final-test
# Predict one image with the ensemble
& ./.venv/Scripts/python.exe -m leaflab cnn-predict --model runs/cnn-pre-v2 runs/cnn-pre-v2-seed7 runs/cnn-pre-v2-seed21 --image 'path/to/leaf.jpg'
```

The three CNN bundles are published in the `inference-models-v1` GitHub release for Streamlit Cloud (see [STREAMLIT_CLOUD.md](STREAMLIT_CLOUD.md)).

**Next steps:** confirm the Smart check on newly collected images.
