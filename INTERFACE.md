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

## Smart check (CNN + V5 fallback)

When the custom CNN bundles (`runs/cnn-pre-v2`, `runs/cnn-pre-v2-seed7`, `runs/cnn-pre-v2-seed21`) and V5 are present locally or published, and `reports/fallback/config.json` exists, **Analyse your leaf** opens in **Smart check** mode:

1. The three-model CNN ensemble classifies the photo.
2. If it is at least **50%** sure, its answer is shown as a **confident result**.
3. Otherwise V5 also classifies the photo. If both agree, the answer is shown with a **please double-check** warning. If they disagree, the app shows the answer of the model that was more reliable on validation for the category it predicted, and marks the result **uncertain**.

**Nematode caution.** When the final answer or V5 is nematode, or the CNN gives nematode at least 10%, the app adds a note that nematodes attack the roots and cannot be confirmed from leaves, with advice to check roots for galls or cysts or request a soil test. Compare models shows the same note when any selected model predicts nematode. The 10% level was chosen on validation: the note appears on 14 of 453 validation photos and covers 8 of the 9 nematode photos. The dataset authors describe the nematode photos as yellowing leaves with symptoms similar to water and nutrient deficiency ([Shabrina et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10733095/)).

The result shows the CNN's top three category probabilities, which model decided and whether V5 was consulted. **Download result** saves these details as CSV. The threshold and tie-break were chosen on validation data only (`scripts/build_fallback.py select`); the rule is in [leaflab/fallback.py](leaflab/fallback.py) and its results are in [Phase IV v2 results](PHASE_IV_V2_RESULTS.md#smart-check-confidence-based-fallback). On a fresh server, such as Streamlit Cloud, the CNN bundles download from the project's GitHub release on first use (about 14 MB, hash-verified; see [STREAMLIT_CLOUD.md](STREAMLIT_CLOUD.md)).

## Test a photo

1. Upload a JPG, PNG or WebP image, or open **Try a validation sample** and choose a category and image.
2. Select **Compare models** (when Smart check is available), then choose one or more versions from V1–V5 under **Models to test**.
3. Select **Analyse leaf**.
4. Read each predicted category and processing time. Use **Download predictions** to save a CSV.

The **Compare versions** tab shows all five versions' saved validation accuracy and macro-F1, with the source of each score. Below it, **Final test results** lists the scores on the 450 test images for the Smart check, the CNN ensemble and V5. These are dataset-level validation scores. An uploaded photo receives a predicted category. Selecting three or more models displays their live predictions in a compact comparison table.

For a selected validation sample or an uploaded file whose exact bytes match a validation image, the interface also displays its dataset label and marks each prediction Correct or Incorrect. CSV exports include that reference label and match result. Predictions continue to come from the saved models. For other uploaded photos, a reference label is unavailable.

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

- All 22 automated tests passed, covering the existing project, reconstructed feature fusion, class-order alignment, cascade priority, complete-bundle discovery, invalid images, validation-only sample selection, byte-exact validation references and stale-result clearing.
- The reusable predictor reproduced all 35 recorded predictions for one validation sample from every category across V1–V5, using CPU execution. See [the all-version sample check](reports/interface_all_versions_check.json).
- V2, V3 and V4 each reproduced all 453 teammate-submitted validation predictions exactly after local reconstruction.
- The V2–V4 CLI prediction commands passed CUDA checks. See [CLI verification](reports/interface_rebuild_cli_check.json).
- Browser checks exercised all five models together, image upload, sample selection, CSV download and invalid-upload feedback. The exported five-row CSV matched the recorded model predictions. See [browser verification](reports/interface_browser_all_versions_check.json).
- Desktop and 390-pixel mobile layouts were inspected. The mobile page had no horizontal document overflow.
- Validation sample selection uses only rows with `split=val`. The final test images remain reserved.
- Models are cached between predictions, checked against saved artifact hashes before loading and protected by per-model inference locks for shared application use.

The UI is in `app.py`. Reusable image prediction and model discovery are in `leaflab/inference.py`. The existing training and command-line prediction entry points remain available.

## Confirmed model error

The validation image `fungi/20230712_114552.jpg` has dataset label Fungi. V1/V2 predict Fungi, while V3/V4/V5 predict Pest. Saved predictions, CPU inference and the browser reproduce this disagreement. V5 predicts Pest for 16 of the 111 Fungi validation images. See [the traced case](reports/diagnosis_20230712_114552.json).

The saved/live consistency checks establish correct model integration. Classification accuracy is measured separately against dataset labels, and individual models still make errors. Further Fungi/Pest error analysis and a controlled training experiment remain project work.
