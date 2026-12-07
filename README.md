# Potato Leaf Lab

Custom CNN, RegNetY-400MF, MobileNetV2 and frozen-feature SVM experiments for seven-category potato leaf classification.

## Current status---

**Latest locally verified result, v5:** ConvNeXt-Tiny features + RBF SVM achieved **82.12% validation accuracy** and **80.04% macro-F1**, or 372/453 correct predictions. The saved model supports CPU/CUDA image prediction. See [V5 results and commands](V5.md). Test result (6 December): 83.11% accuracy, 79.51% macro-F1.

Research and dataset preparation are complete. Earlier validation results were 68.87% accuracy / 63.36% macro-F1 for v1, 73.29% / 69.31% for v2, 76.60% / 75.06% for v3, and 80.35% / 78.03% for v4. V2–V4 have now been reconstructed locally, each matching all 453 teammate-submitted validation predictions. All five versions support live image prediction in the interface.

**Custom CNN, 6 December:** the optimised custom CNN, pretrained on the external PLDD-UP potato leaf dataset and combined as a three-seed ensemble, reached **88.52% validation accuracy** and **84.52% macro-F1**. Evaluated once on the 450 reserved test images, it scored **84.89% accuracy and 81.81% macro-F1**, the project's first test-set result. v5, evaluated once on the same test images, scored 83.11% and 79.51%; the accuracy difference is not statistically significant (McNemar p = 0.41), but the CNN is about 8 times smaller and stronger on healthy, pest and nematode (see [Phase IV v2 results](PHASE_IV_V2_RESULTS.md)). The earlier from-scratch CNNs C1 and C2 reached 79.03% / 73.02% and 62.69% / 61.26% on validation ([Phase IV results](PHASE_IV_RESULTS.md)). On 26 November the team decided not to train RegNetY-400MF and MobileNetV2.

- [Development tracker](DEVELOPMENT_TRACKER.md) covers milestones, completed work and pending tasks.
- [Model-testing interface](INTERFACE.md) provides upload, validation samples, the **Smart check** (custom CNN with a V5 second opinion and an uncertainty flag), V1–V5 live comparison and CSV export.
- [V2–V4 reconstruction](REBUILT_MODELS.md) documents the completed bundles, recorded recipes and verification.
- [Baseline results](PHASE_III_RESULTS.md) records the actual validation metrics, environment and remaining work.
- [V5 experiment](V5.md) records the latest locally trained model, feature-fusion comparison and deployment bundle.
- [Custom CNN results](PHASE_IV_RESULTS.md) compares both CNN variants with the baseline.
- [Optimised CNN and final test result](PHASE_IV_V2_RESULTS.md) covers the v2 training changes, PLDD-UP pretraining and its duplicate audit, and the single test evaluation.
- [Baseline setup and commands](BASELINE.md) explains training, saved models and image prediction.
- [Latest Review 1 presentation](docs/presentations/Plant_Leaf_Review1_Literature_Updated.pptx).
- [Research review document](docs/research/Potato_Leaf_Project_Research_Review.docx).
- [Phase I research and scope](PHASE_I_RESEARCH_AND_SCOPE.md): paper, objectives, proposed responsibilities and guide decisions.
- [Extended literature review](LITERATURE_REVIEW.md): additional potato-specific journal papers, stronger same-dataset references and proposed team reading assignments.
- [Dataset setup and audit procedure](DATASET.md): source attribution, downloads, duplicate handling and reproducible partitions.
- [Phase II results](PHASE_II_RESULTS.md): actual audit findings, split counts and remaining limits.
- [Frozen image manifest](reports/data-v1/manifest.csv) and [machine-readable audit](reports/data-v1/audit.json).

## Test models in the browser

Double-click `run_app.bat`, or run the following command from this project folder.

```powershell
& ./.venv/Scripts/python.exe -m streamlit run app.py
```

Open http://127.0.0.1:8501 while the server is running. All five versions support live predictions when their saved local bundles are present. Select three or more models for a compact prediction comparison table. Application dependency installation and verification are documented in [INTERFACE.md](INTERFACE.md).

## Quick start

Use Python 3.12 from the repository root:

```powershell
py -3.12 -m venv .venv
& ./.venv/Scripts/python.exe -m pip install -r requirements-data-lock.txt
& ./.venv/Scripts/python.exe -m leaflab download
& ./.venv/Scripts/python.exe -m leaflab validate --data data/raw
& ./.venv/Scripts/python.exe -m pytest -q
```

The published manifest is already prepared. To intentionally create a new audit,
run `python -m leaflab prepare --out reports/data-v2` and document why it changed.
Raw images remain local and are not included in Git. The download is about 754 MB.

## Planned model experiments

1. InceptionV3 features + SVM, based on the selected paper.
2. Fine-tuned RegNetY-400MF.
3. Fine-tuned MobileNetV2.
4. Custom CNN trained from scratch with ordinary loss.
5. The same CNN with class-weighted loss.

All use common partitions. The initial held-out evaluation and dataset exclusions
differ from the paper's protocol, so a score above its 62.6% does not alone establish
an improvement over the publication. The baseline has been implemented and evaluated on validation data.
Custom CNN training and the Streamlit demonstration follow.

## Additional pretrained model definitions

`leaflab/models.py` provides seven-category RegNetY-400MF and MobileNetV2 models. Both use explicit `IMAGENET1K_V2` weight presets and their matching validation transforms. Model definitions are ready; potato-dataset training remains pending.

```powershell
& ./.venv/Scripts/python.exe -m leaflab.models --device cuda
```

This command downloads the ImageNet weights into `runs/torch-hub`, verifies a seven-score output on a synthetic input and saves `reports/transfer_models.json`. It checks architecture readiness. Potato classification metrics will be recorded after dataset training.

For the forthcoming trainer, instantiate `TransferClassifier('regnet_y_400mf')` or `TransferClassifier('mobilenet_v2')`. The initial `head` stage trains the new output layer. Call `set_stage('fine_tune')` to enable RegNet's final backbone stage or MobileNet's final four feature blocks. Rebuild the optimizer with the currently trainable parameters when changing stages. Frozen batch-normalization statistics remain fixed when calling `train()`.

The model definitions follow the [RegNetY-400MF documentation](https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.regnet_y_400mf.html) and [MobileNetV2 documentation](https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.mobilenet_v2.html).

## Streamlit Cloud deployment

Deploy `app.py` with Python 3.12. Saved V1–V5 models download from the project's
GitHub release on first use. See [deployment details](STREAMLIT_CLOUD.md).
