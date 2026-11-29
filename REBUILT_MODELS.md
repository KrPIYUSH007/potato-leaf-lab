# V2–V4 reconstruction and live prediction

The original teammate contribution supplied experiment scripts and validation predictions. Complete local image-prediction bundles are reconstructed from those recorded settings with `leaflab/rebuild.py`.

## Measured reconstruction results — 29 November 2026

| Version | Local validation accuracy | Local macro-F1 | Historical predictions matched |
|---|---:|---:|---:|
| V2 | 73.29% | 69.31% | 453/453 |
| V3 | 76.60% | 75.06% | 453/453 |
| V4 | 80.35% | 78.03% | 453/453 |

All three reconstruction runs reproduced every historical validation prediction. Each saved image bundle was checked through CPU inference on seven category samples, CUDA CLI inference and live browser comparison. All 21 project tests passed. The interface now discovers and runs all five versions.

The combined CPU sample check covered 35 predictions across V1–V5. The browser CSV check covered one shared image across all five versions. Verification reports are linked in [INTERFACE.md](INTERFACE.md).

## Reproduce the bundles

Run this command in the existing project training/application environment.

```powershell
& ./.venv/Scripts/python.exe -m leaflab.rebuild --versions 2 3 4 --device cuda
```

The command verifies the frozen manifest and image hashes, then reuses the provenance-keyed features generated during V5. If a required feature array is absent, the corresponding frozen extractor regenerates it. It fits the recorded classifiers on the 2,112 training images and evaluates the 453 validation images. It does not use test images for fitting, selection or inference.

Previously completed, compatible bundles are hash-checked and reused on a repeated command. Incomplete or incompatible output paths produce an error. For a deliberate separate reconstruction, provide new `--out-root` and `--report-root` directories.

## Recorded model recipes

| Version | Feature extraction | Classifier |
|---|---|---|
| V2 | Original/mirrored InceptionV3 features, 2,048 dimensions | StandardScaler → L2 normalization → balanced RBF SVM, C=1 |
| V3 | Original/mirrored InceptionV3 + ResNet-50, 4,096 dimensions; each backbone normalized before fusion | Joint StandardScaler/L2 normalization, then four probability-enabled SVMs with voting weights 0.5, 0.3, 0.1, 0.1 |
| V4 | Original/mirrored InceptionV3 + ResNet-50 + ConvNeXt-Tiny, 4,864 dimensions; each backbone normalized before fusion | Joint StandardScaler/L2 normalization, four calibrated SVMs with weights 0.35, 0.25, 0.25, 0.15, then fungi/pest and phytophthora/fungi specialists |

V3's members use RBF C=2 balanced, linear C=1 balanced, RBF C=3 ordinary weighting, and polynomial degree=2/C=1.5 balanced. V4 uses the recorded three-fold calibration procedure and the specialist thresholds stored in the original V4 report. Reconstruction preserves the original fitting/calibration choices, including training-set preprocessing before V4 calibration. The group-aware calibration protocol explored in V5 is documented separately in [V5.md](V5.md).

Reconstruction fits the recorded settings directly. It does not repeat the teammates' hyperparameter searches or select a new recipe.

## Files and score provenance

Each bundle under `runs/baseline-v2/`, `runs/baseline-v3/` or `runs/baseline-v4/` contains all required frozen extractor states, `classifier.joblib` and `metadata.json`. Metadata records class order, preprocessing presets, the source-manifest hash, artifact hashes, the environment and agreement with the historical validation predictions.

The local evaluation reports live under `reports/live-models/v2/`, `v3/` and `v4/`. The original teammate reports remain under `reports/baseline-v2/`, `baseline-v3/` and `baseline-v4/`. The interface displays locally measured rebuild scores when the corresponding runnable bundle is present.

## Live testing

```powershell
& ./.venv/Scripts/python.exe -m leaflab predict --model runs/baseline-v2 --image 'path/to/leaf.jpg'
& ./.venv/Scripts/python.exe -m leaflab predict --model runs/baseline-v3 --image 'path/to/leaf.jpg'
& ./.venv/Scripts/python.exe -m leaflab predict --model runs/baseline-v4 --image 'path/to/leaf.jpg'
```

The [Streamlit interface](INTERFACE.md) discovers completed bundles automatically. Select any available versions to compare predictions on the same photo and download the results as CSV. Models are cached during interface use. First-run processing time includes loading and artifact verification.

Model binaries and feature arrays follow the existing local-only Git exclusions. The source code, measured reconstruction reports and development tracker are synced to the existing repository.
