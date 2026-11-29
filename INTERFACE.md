# Model-testing interface

The local Streamlit application lets you upload a leaf photo, run V1–V5 and compare their predictions. All five versions have complete saved image-prediction bundles in the original project folder.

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
2. Choose one or more versions from V1–V5 under **Models to test**.
3. Select **Analyse leaf**.
4. Read each predicted category and processing time. Use **Download predictions** to save a CSV.

The **Compare versions** tab shows all five versions' saved validation accuracy and macro-F1, with the source of each score. These are dataset-level validation scores. An uploaded photo receives a predicted category. Selecting three or more models displays their live predictions in a compact comparison table.

**Processing options** supports Auto, CPU and, when available, GPU. Auto selects CUDA when available. The first prediction can take longer while the model loads. Processing time includes loading when needed and is a demonstration measurement.

## Available models

| Version | Live image testing | Recorded validation results |
|---|---|---|
| V1 | Available when `runs/baseline-v1/` contains its verified bundle | Available |
| V2 | Available with the locally reconstructed bundle | Local rebuild and historical results available |
| V3 | Available with the locally reconstructed bundle | Local rebuild and historical results available |
| V4 | Available with the locally reconstructed bundle | Local rebuild and historical results available |
| V5 | Available when `runs/baseline-v5/` contains its verified bundle | Available |

Raw model files follow the existing local-only Git exclusions. Cloning the repository supplies code and reports. Use the saved local bundles or reproduce training to enable live predictions on another computer. V2–V4 reconstruction instructions and measured results are in [REBUILT_MODELS.md](REBUILT_MODELS.md).

## Verification

- All 21 automated tests passed, covering the existing project, reconstructed feature fusion, class-order alignment, cascade priority, complete-bundle discovery, invalid images, validation-only sample selection and stale-result clearing.
- The reusable predictor reproduced all 35 recorded predictions for one validation sample from every category across V1–V5, using CPU execution. See [the all-version sample check](reports/interface_all_versions_check.json).
- V2, V3 and V4 each reproduced all 453 teammate-submitted validation predictions exactly after local reconstruction.
- The V2–V4 CLI prediction commands passed CUDA checks. See [CLI verification](reports/interface_rebuild_cli_check.json).
- Browser checks exercised all five models together, image upload, sample selection, CSV download and invalid-upload feedback. The exported five-row CSV matched the recorded model predictions. See [browser verification](reports/interface_browser_all_versions_check.json).
- Desktop and 390-pixel mobile layouts were inspected. The mobile page had no horizontal document overflow.
- Validation sample selection uses only rows with `split=val`. The final test images remain reserved.
- Models are cached between predictions, checked against saved artifact hashes before loading and protected by per-model inference locks for shared application use.

The UI is in `app.py`. Reusable image prediction and model discovery are in `leaflab/inference.py`. The existing training and command-line prediction entry points remain available.
