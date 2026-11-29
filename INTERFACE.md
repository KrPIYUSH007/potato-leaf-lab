# Model-testing interface

The local Streamlit application lets you upload a leaf photo, run the available models and compare their predictions. It uses the saved v1 and v5 model bundles in the original project folder.

## Open the app

Double-click `run_app.bat` in this repository, or run the following command from the project folder.

```powershell
& ./.venv/Scripts/python.exe -m streamlit run app.py
```

Open [the local interface](http://127.0.0.1:8501). The server must be running on this computer for that address to work.

To install the tested application dependencies into the existing Python 3.12 environment, use the following command.

```powershell
& ./.venv/Scripts/python.exe -m pip install -r requirements-app-lock.txt
```

## Test a photo

1. Upload a JPG, PNG or WebP image, or open **Try a validation sample** and choose a category and image.
2. Choose V1, V5 or both under **Models to test**.
3. Select **Analyse leaf**.
4. Read each predicted category and processing time. Use **Download predictions** to save a CSV.

The **Compare versions** tab shows all five versions' saved validation accuracy and macro-F1. These are dataset-level validation scores. An uploaded photo receives a predicted category.

**Processing options** supports Auto, CPU and, when available, GPU. Auto selects CUDA when available. The first prediction can take longer while the model loads. Processing time includes loading when needed and is a demonstration measurement.

## Available models

| Version | Live image testing | Recorded validation results |
|---|---|---|
| V1 | Available when `runs/baseline-v1/` contains its verified bundle | Available |
| V2 | Model files and prediction integration pending | Available |
| V3 | Model files and prediction integration pending | Available |
| V4 | Model files and prediction integration pending | Available |
| V5 | Available when `runs/baseline-v5/` contains its verified bundle | Available |

Raw model files follow the existing local-only Git exclusions. Cloning the repository supplies code and reports. Use the saved local bundles or reproduce training to enable live predictions on another computer.

## Verification

- All 17 automated tests passed, covering the existing project and interface regressions for invalid images, validation-only sample selection, artifact verification and stale-result clearing after a model change.
- The reusable predictor reproduced all 14 recorded predictions for one validation sample from every category on both V1 and V5, using CPU execution. See [the sample check report](reports/interface_smoke_check.json).
- Browser checks exercised real V1/V5 predictions, image upload, sample selection, CSV download and invalid-upload feedback.
- Desktop and 390-pixel mobile layouts were inspected. The mobile page had no horizontal document overflow.
- Validation sample selection uses only rows with `split=val`. The final test images remain reserved.
- Models are cached between predictions, checked against saved artifact hashes before loading and protected by per-model inference locks for shared application use.

The UI is in `app.py`. Reusable image prediction and model discovery are in `leaflab/inference.py`. The existing training and command-line prediction entry points remain available.
