# Run and test all five versions

Run these commands in PowerShell from the original project folder.

```powershell
cd 'C:\Users\Lenovo\.codex\visualizations\2026\10\26\01a1786e-86f2-7302-8d81-eebdce12c1bb\potato-leaf-lab'
```

## Scripts

| Script | Purpose |
|---|---|
| [setup_app.bat](setup_app.bat) | Install the locked dependencies, creating a Python 3.12 environment if needed |
| [run_app.bat](run_app.bat) | Open the Streamlit interface for photo upload and model comparison |
| [run_models.bat](run_models.bat) | Check model availability or predict with any selection of V1–V5 |
| [test_models.bat](test_models.bat) | Verify saved/live predictions on validation samples or the full validation split |
| [run_tests.bat](run_tests.bat) | Run the project's automated software tests |
| [run_models.py](run_models.py) | Python implementation of the model-running and verification commands |

The trained bundles are already present on this laptop under `runs/baseline-v1/` through `runs/baseline-v5/`. GitHub contains the code and reports. A different computer needs the saved bundles or the reconstruction/training commands below, plus the dataset for validation testing.

## Setup, when needed

Python 3.12 is required. The setup launcher uses `py -3.12` when creating a new environment.

```powershell
.\setup_app.bat
```

## Launch the interface

```powershell
.\run_app.bat
```

Open http://127.0.0.1:8501 while the server is running. You can upload an image, choose one or more models and download their predictions.

## Check that the bundles are available

```powershell
.\run_models.bat status
```

## Run all five models on your image

Replace the example path with your photo's absolute path. Quote paths containing spaces.

```powershell
.\run_models.bat predict --image 'C:\Users\Lenovo\Downloads\leaf.jpg'
```

To use the CPU explicitly or select individual versions:

```powershell
.\run_models.bat predict --image 'C:\Users\Lenovo\Downloads\leaf.jpg' --device cpu
.\run_models.bat predict --image 'C:\Users\Lenovo\Downloads\leaf.jpg' --versions 1
.\run_models.bat predict --image 'C:\Users\Lenovo\Downloads\leaf.jpg' --versions 2
.\run_models.bat predict --image 'C:\Users\Lenovo\Downloads\leaf.jpg' --versions 3
.\run_models.bat predict --image 'C:\Users\Lenovo\Downloads\leaf.jpg' --versions 4
.\run_models.bat predict --image 'C:\Users\Lenovo\Downloads\leaf.jpg' --versions 5
```

`--device auto` is the default and selects CUDA when available. `--device cuda` explicitly requests the GPU.

The known Fungi/Pest error example can be reproduced with this command. V1/V2 predict Fungi, while V3/V4/V5 predict Pest on this photo. The output shows each result's agreement with the dataset label.

```powershell
.\run_models.bat predict --image 'data\raw\fungi\20230712_114552.jpg' --versions 1 2 3 4 5 --device cpu
```

## Quick live-model verification

```powershell
.\test_models.bat --device cpu
```

The default uses one validation image per category for each model, producing 35 predictions. Each model's summary gives two separate counts:

- **Saved/live match** counts agreement with the recorded prediction from that trained model.
- **Dataset correct** counts agreement with the image's dataset label.

A successful consistency check establishes that saved and live predictions agree. The quick check's classification-correct count describes its seven selected photos per model. The recorded validation scores use all 453 validation images.

Select more samples or fewer models using these options:

```powershell
.\test_models.bat --per-class 2 --device cpu
.\test_models.bat --versions 2 3 4 --device cuda
```

## Evaluate the entire validation split live

```powershell
.\test_models.bat --all-validation --device cuda
```

This runs 453 validation images through each of the five models, producing 2,265 predictions. It takes longer than the quick check and prints progress every 50 images. The final test split remains reserved.

## Run the software tests

```powershell
.\run_tests.bat
```

The current suite contains 27 tests. To target the runner tests:

```powershell
.\run_tests.bat tests/test_run_scripts.py
```

## Saved results

Prediction and verification commands create a timestamped folder under `runs/model-tests/`. Each contains `results.json` and `predictions.csv`, including predicted categories, available dataset labels, correctness checks, saved/live agreement and timing.

Use a new output directory to choose the destination:

```powershell
.\run_models.bat predict --image 'C:\Users\Lenovo\Downloads\leaf.jpg' --out 'runs\my-leaf-test'
.\test_models.bat --device cpu --out 'runs\my-model-verification'
```

Existing output directories produce an error so earlier results remain identifiable. Model errors or a saved/live mismatch give exit code 1. Invalid inputs or missing bundles give exit code 2. Successful prediction or consistency verification gives exit code 0. Classification correctness is recorded separately in the results.

## Direct Python commands for each version

```powershell
& ./.venv/Scripts/python.exe -m leaflab predict --model runs/baseline-v1 --image 'C:\Users\Lenovo\Downloads\leaf.jpg'
& ./.venv/Scripts/python.exe -m leaflab predict --model runs/baseline-v2 --image 'C:\Users\Lenovo\Downloads\leaf.jpg'
& ./.venv/Scripts/python.exe -m leaflab predict --model runs/baseline-v3 --image 'C:\Users\Lenovo\Downloads\leaf.jpg'
& ./.venv/Scripts/python.exe -m leaflab predict --model runs/baseline-v4 --image 'C:\Users\Lenovo\Downloads\leaf.jpg'
& ./.venv/Scripts/python.exe -m leaflab predict --model runs/baseline-v5 --image 'C:\Users\Lenovo\Downloads\leaf.jpg'
```

## Model creation scripts

These commands create model bundles when needed. V1/V5 use new output/report directories for a new experiment. The V2–V4 reconstruction command verifies and reuses completed compatible bundles.

| Versions | Source | Command |
|---|---|---|
| V1 | [leaflab/baseline.py](leaflab/baseline.py) | `python -m leaflab baseline --device cuda` |
| V2–V4 | [leaflab/rebuild.py](leaflab/rebuild.py) | `python -m leaflab.rebuild --versions 2 3 4 --device cuda` |
| V5 | [leaflab/v5.py](leaflab/v5.py) | `python -m leaflab.v5 --device cuda` |
| Shared image inference | [leaflab/inference.py](leaflab/inference.py) | Used by the interface and testing runner |

Use the project's `.venv/Scripts/python.exe` for those commands. Dataset setup is documented in [DATASET.md](DATASET.md), V1 training in [BASELINE.md](BASELINE.md), V2–V4 reconstruction in [REBUILT_MODELS.md](REBUILT_MODELS.md), and V5 training in [V5.md](V5.md).
