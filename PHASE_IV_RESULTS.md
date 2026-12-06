# Phase IV — Custom CNN results

Completed on 24 November 2026. The optimised successor and the final test result are in [Phase IV v2 results](PHASE_IV_V2_RESULTS.md).

## Outcome

Two matched custom CNN variants were trained from scratch on the unchanged, hash-verified manifest and evaluated on the 453-image validation partition.

| Model | Correct | Accuracy | Macro-F1 | Selected epoch | Saved model |
|---|---:|---:|---:|---:|---:|
| B1 InceptionV3 + SVM (Phase III) | 312 | 68.87% | 63.36% | – | 105,739,860 bytes |
| **C1 CNN, standard cross-entropy** | **358** | **79.03%** | **73.02%** | 49 of 50 | 4,721,309 bytes |
| C2 CNN, class-weighted cross-entropy | 284 | 62.69% | 61.26% | 44 of 50 | 4,721,309 bytes |

On validation data, C1 exceeded the original baseline by 10.2 accuracy points and 9.7 macro-F1 points with a model about 22 times smaller.

**Update, 26 November 2026:** the optimized tri-backbone cascade SVM `baseline-v4` (see [Phase III results](PHASE_III_RESULTS.md)) reached 80.35% accuracy and 78.03% macro-F1 on the same 453 images, above C1 by 1.3 and 5.0 points. C1 still has higher recall for fungi (87.4% vs 83.8%) and pest (79.3% vs 65.5%); baseline-v4 is stronger on healthy, nematode, phytophthora and virus. Baseline-v4 selected settings, ensemble weights and a specialist threshold on this validation partition, and its model bundle is not yet in the shared checkout, so the final comparison should use the test partition once both models are locked. C2 improved minority-category recall but reduced overall performance. The **450 test images remain reserved**; they were not loaded by either run.

## Method

The architecture is defined in [leaflab/cnn.py](leaflab/cnn.py) and follows the Phase I proposal:

- Four blocks of two 3 × 3 convolution, batch normalization and ReLU layers, with 32, 64, 128 and 256 filters and 2 × 2 max pooling. Global average pooling, dropout 0.35 and a seven-output linear layer. 1,175,015 parameters, randomly initialized (no pretrained weights).
- Images receive EXIF orientation correction, RGB conversion, shorter-edge resizing to 256 pixels and a 256 × 256 center crop, cached locally. Validation uses a deterministic 224 × 224 center crop. Normalization uses per-channel mean and standard deviation from **training images only**.
- Training-only augmentation: random resized crop to 224 (scale 0.6–1.0), horizontal and vertical flips, rotation up to 15° and mild color jitter. These specific augmentations and the two-convolution block design are implementation choices not fixed in the Phase I plan; they are recorded in each `run.json`.
- Adam, learning rate 0.001, batch size 32, at most 50 epochs, early-stopping patience 8 on validation macro-F1, seed 42. The checkpoint with the highest validation macro-F1 (then accuracy, then earliest epoch) was kept.
- C2 differs from C1 only in its loss weights, N / (K × n_c) from training counts, which match the frozen audit: bacteria 0.751, fungi 0.580, healthy 2.171, nematode 6.559, pest 0.720, phytophthora 1.378, virus 0.822.

Training ran on an NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB) with PyTorch 2.9.1+cu128, at about 25 seconds per epoch: 21 minutes for C1 and 23 minutes for C2. Neither run stopped early.

## Validation results by category

| Category | Images | B1 recall | C1 recall | C1 F1 | C2 recall | C2 F1 |
|---|---:|---:|---:|---:|---:|---:|
| Bacteria | 82 | 92.68% | 92.68% | 91.57% | 98.78% | 76.78% |
| Fungi | 111 | 77.48% | 87.39% | 84.72% | 56.76% | 64.29% |
| Healthy | 31 | 54.84% | 51.61% | 55.17% | 54.84% | 54.84% |
| Nematode | 9 | 22.22% | 44.44% | 57.14% | 88.89% | 66.67% |
| Pest | 87 | 59.77% | 79.31% | 72.63% | 28.74% | 33.56% |
| Phytophthora | 47 | 46.81% | 63.83% | 67.42% | 57.45% | 60.67% |
| Virus | 86 | 66.28% | 76.74% | 82.50% | 73.26% | 72.00% |

**C1.** Fungi/pest confusion fell from 20/24 images (baseline) to 10 fungi predicted as pest and 6 pest predicted as fungi. Healthy remains weak, with 8 images predicted as pest and 4 as virus. Nine phytophthora images were predicted as fungi.

**C2.** Weighting raised nematode recall to 8 of 9 and bacteria recall to 98.8%, but pest recall fell to 28.7%, with pest images spread across every other category, and fungi recall fell to 56.8%. On this split, class weighting traded large losses in common categories for gains in the rarest, lowering macro-F1. This matches the Phase I caution that weighted loss can reduce other categories' performance.

## Interpretation and limits

- The validation partition chose each model's checkpoint, as it chose the baseline's SVM settings, so all three scores are somewhat optimistic. The comparison is like-for-like, but the final claim must come from the reserved test partition.
- Both CNNs reached their best validation scores near the 50-epoch limit (C1 at epoch 49) with validation loss still falling. Longer training may improve them. Any change must be a new, documented run (for example `cnn-standard-v2`) chosen before test evaluation.
- Validation scores fluctuated substantially between epochs (C1 dropped to 54.3% at epoch 40 before reaching 79.0%). A single seed was run; repeating seeds 7 and 21, as planned in Phase I, would show how stable these results are.
- Nematode has 9 validation images, so each changes its recall by 11 points.
- Exact numeric reproduction on other hardware or package versions is unverified. Some CUDA operations may not be fully deterministic.
- The published 62.6% used a different image selection and ten-fold protocol; these results do not establish improvement over the paper.

## Verification and artifacts

Fourteen automated tests passed, including checks that class weights match the frozen audit, validation uses a deterministic crop, and the best-scoring epoch is retained. Two smoke runs on reduced data confirmed the end-to-end pipeline and saved-model prediction before full training.

- C1: [metrics](reports/cnn-standard-v1/metrics.json), [per-epoch history](reports/cnn-standard-v1/history.csv), [predictions](reports/cnn-standard-v1/validation_predictions.csv), [confusion matrix](reports/cnn-standard-v1/confusion_matrix.csv), [run configuration](reports/cnn-standard-v1/run.json)
- C2: [metrics](reports/cnn-weighted-v1/metrics.json), [per-epoch history](reports/cnn-weighted-v1/history.csv), [predictions](reports/cnn-weighted-v1/validation_predictions.csv), [confusion matrix](reports/cnn-weighted-v1/confusion_matrix.csv), [run configuration](reports/cnn-weighted-v1/run.json)

Model bundles `runs/cnn-standard-v1/` and `runs/cnn-weighted-v1/` (each `model.pt` plus `metadata.json`) stay local under the existing Git exclusions.

## Reproduction

```powershell
& ./.venv/Scripts/python.exe -m leaflab cnn --variant standard --out runs/cnn-standard-v1 --report reports/cnn-standard-v1 --device cuda
& ./.venv/Scripts/python.exe -m leaflab cnn --variant weighted --out runs/cnn-weighted-v1 --report reports/cnn-weighted-v1 --device cuda
& ./.venv/Scripts/python.exe -m leaflab cnn-predict --model runs/cnn-standard-v1 --image 'path/to/leaf.jpg'
```

Use `--limit N` (N images per category) and `--epochs` for quick smoke tests.

**Update, 6 December 2026:** the optimised CNN (longer training, AdamW, cosine schedule, label smoothing, stronger augmentation, test-time augmentation and pretraining on the external PLDD-UP dataset) reached 88.52% validation accuracy and 84.52% macro-F1 as a three-seed ensemble. Evaluated once on the 450 test images, it scored **84.89% accuracy and 81.81% macro-F1**. See [Phase IV v2 results](PHASE_IV_V2_RESULTS.md).
