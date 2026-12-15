# Potato Leaf Lab — Development Tracker

Last updated: 7 December 2026 (Asia/Calcutta)

## Project scope

Develop a seven-category potato leaf image classifier. Compare five experiments using shared partitions: InceptionV3 features + SVM, fine-tuned RegNetY-400MF, fine-tuned MobileNetV2, a custom CNN with standard loss, and the same custom CNN with class-weighted loss. Demonstrate the selected model through a Streamlit application.

## Current position

**Dataset preparation, the SVM experiments (v1–v5) and the custom CNN, including its optimised v2, are complete. RegNetY-400MF and MobileNetV2 were dropped by team decision on 26 November. On 6 December the optimised CNN ensemble was locked and evaluated once on the test partition: 84.89% accuracy and 81.81% macro-F1. v5 was then evaluated once on the same test images: 83.11% and 79.51%; the difference is not statistically significant. The final deployment choice is next.** On the 453 validation images, v5 (ConvNeXt-Tiny features + RBF SVM) achieved **82.12% accuracy** and **80.04% macro-F1**, V4 recorded 80.35% and 78.03%, and the standard-loss custom CNN C1 achieved **79.03%** and **73.02%**, against the original baseline's 68.87% and 63.36%. The class-weighted CNN C2 achieved 62.69% and 61.26%. The optimised CNN (pretrained on the external PLDD-UP dataset, three-seed ensemble) reached 88.52% and 84.52% on validation. The SVM versions were selected across many settings on the same validation partition; v1–v4 have not been evaluated on test. Formal guide acceptance remains unconfirmed.

| Phase | Status | Completion milestone |
|---|---|---|
| 1. Research and scope | Materials prepared; guide acceptance pending confirmation | Scope, literature survey and design accepted |
| 2. Dataset preparation | Complete, with documented audit limitations | Audited dataset and fixed partitions ready |
| 3. Environment and baseline | Complete | Saved InceptionV3 + SVM with validation results and verified CPU/GPU prediction |
| 4. CNN development | Complete: C1 and C2 trained (24 November); optimised v2 with PLDD-UP pretraining trained and locked (6 December); RegNetY-400MF and MobileNetV2 dropped by team decision (26 November) | Both custom CNN experiments completed |
| 5. Evaluation and model selection | In progress: CNN ensemble evaluated once on test (84.89% / 81.81% macro-F1); v5 evaluated once on test (83.11% / 79.51%); deployment choice pending | Selected model evaluated on held-out test data |
| 6. Application integration | Working local V1–V5 testing interface | All five bundles, image upload, sample selection, comparison and CSV export verified; future neural models remain to be integrated |
| 7. Final testing and submission | Pending | Tested demo, final report and presentation ready |

The local Streamlit testing interface runs V1–V5. V2–V4 were reconstructed locally and each reproduced all 453 historical validation predictions. The interface includes live image upload, validation samples, multi-model prediction comparison and CSV export. See [interface setup and verification](INTERFACE.md).

## 1. Research and scope

Completed work

- [x] Chosen seven-category potato leaf classification as the project scope.
- [x] Selected the primary paper, *Advancing plant leaf disease detection integrating machine learning and deep learning*, Scientific Reports, 2025, DOI 10.1038/s41598-024-72197-2.
- [x] Prepared objectives, research questions and the comparison plan.
- [x] Prepared supporting literature material covering 15 assigned papers.
- [x] Prepared the Review 1 presentation using the college template, with six grouped literature slides.
- [x] Drafted architecture, use case, flow, sequence and class diagrams in the chat.
- [x] Created the project repository and data-preparation code.

Pending work

- [ ] Record guide acceptance of the title, scope, domain and SDG mapping.
- [ ] Fill in guide details and section in the presentation.
- [ ] Finalize the design diagrams as review/report artifacts.

## 2. Dataset preparation

Completed work, recorded in the Phase II report prepared on 2 November 2026

- [x] Downloaded all 3,076 source images from Mendeley Data version 1, DOI 10.17632/ptz377bwb8.1.
- [x] Verified source-file hashes against publisher metadata.
- [x] Checked that all source images decode successfully.
- [x] Excluded 49 redundant same-category copies.
- [x] Quarantined 12 files from six identical-image groups with conflicting labels.
- [x] Retained 3,015 images in a versioned manifest.
- [x] Grouped detected related-image candidates before partitioning.
- [x] Created fixed training, validation and test partitions using seed 42.
- [x] Recorded successful retained-image hash checks and partition-overlap validation.
- [x] Recorded seven passing data-preparation tests.
- [x] Documented dataset attribution, exclusions and reproduction commands.

| Partition | Images |
|---|---:|
| Training | 2,112 |
| Validation | 453 |
| Test | 450 |
| Total retained | 3,015 |

The seven categories are bacteria, fungi, healthy, nematode, pest, phytophthora and virus. The audit does not establish independence of every leaf, plant or capture session. Guide/team review of grouping and quarantine decisions remains open. Any deliberate revision should create a new manifest version and record its reason.

## 3. Environment and baseline implementation

- [x] Set up and record the model-training dependencies.
- [x] Verify PyTorch installation and CUDA execution on the laptop GPU.
- [x] Load images using the existing fixed manifest.
- [x] Implement InceptionV3-specific input preprocessing and frozen feature extraction.
- [x] Fit the SVM using training features and choose its settings using validation data.
- [x] Save the baseline, class-label order and preprocessing configuration.
- [x] Record validation accuracy, macro-F1 and per-category recall.
- [x] Verify saved-bundle image prediction on both CPU and CUDA against the recorded validation prediction.

Milestone achieved on 23 November 2026. PyTorch 2.9.1+cu128 successfully executed on the RTX 3050. The selected RBF SVM uses C=10 and gamma=scale. Validation accuracy is 68.87% and macro-F1 is 63.36%. Eight tests passed. See [Phase III results](PHASE_III_RESULTS.md) and [reproduction commands](BASELINE.md).

### Baseline Optimization (Phase III — Baseline-v2)

- [x] Implemented L2 unit-sphere projection (`Normalizer(norm='l2')`) to match deep embedding metric geometry.
- [x] Incorporated cost-sensitive class balancing (`class_weight='balanced'`) to resolve minority category neglect.
- [x] Implemented Test-Time Augmentation (TTA / flip-averaged feature extraction).
- [x] Conducted fine-grained grid search across 504 configurations (Linear and RBF kernels across penalties and gammas).
- [x] Achieved **73.29% validation accuracy** (+4.42% over baseline-v1) and **69.31% macro-F1** (+5.95% over baseline-v1).
- [x] Recorded major recall gains across minority/confused classes (`healthy` recall jumped from 54.8% to 80.6%, `phytophthora` from 46.8% to 59.6%, `nematode` from 22.2% to 33.3%).
- [x] Saved all versioned outputs to `reports/baseline-v2/` and `runs/baseline-v2/`. All 8 tests pass.

### Maximum SVM Optimization (Phase III — Baseline-v3)

- [x] Extracted 2,048-D deep representations from pretrained ResNet-50 (IMAGENET1K_V2) on GPU with flip-averaged TTA.
- [x] Fused normalized InceptionV3 TTA + ResNet-50 TTA into an orthogonal 4,096-D multi-architecture representation.
- [x] Benchmarked supervised metric learning (Linear Discriminant Analysis) and hyperparameter grids across diverse feature spaces.
- [x] Built and tuned a calibrated multi-kernel soft-voting ensemble:
  - 50% Calibrated RBF SVM ($C=2.0$, `class_weight='balanced'`)
  - 30% Calibrated Linear SVM ($C=1.0$, `class_weight='balanced'`)
  - 10% Calibrated RBF SVM ($C=3.0$, unweighted)
  - 10% Calibrated Polynomial SVM ($\text{degree}=2, C=1.5$, `class_weight='balanced'`)
- [x] Achieved **76.60% validation accuracy** (+7.73% over v1, +3.31% over v2) and **75.06% validation macro-F1** (+11.70% over v1, +5.75% over v2) on 453 validation images.
- [x] Doubled minority class performance: `nematode` recall reached **66.67%** (was 22.22% in v1 and 33.33% in v2; F1 jumped to **70.59%**), `bacteria` reached **93.90% recall / 95.06% precision** (94.48% F1), `virus` reached **80.23% recall / 81.18% precision** (80.70% F1).
- [x] Saved all versioned outputs to `reports/baseline-v3/` and `runs/baseline-v3/`. All 8 automated regression tests pass.

### Champion 80%+ Hierarchical Cascade (Phase III — Baseline-v4)

- [x] Extracted modern 768-D vision features from pretrained ConvNeXt-Tiny (`ConvNeXt_Tiny_Weights.DEFAULT`) on GPU with flip-averaged TTA.
- [x] Fused normalized InceptionV3 TTA (2048-D) + ResNet-50 TTA (2048-D) + ConvNeXt-Tiny TTA (768-D) into a **4,864-D Tri-Backbone Representation**.
- [x] Trained Stage 1 Multi-Kernel Calibrated Ensemble (35% RBF $C=2.0$, 25% Linear $C=1.0$, 25% Fine Gamma RBF $C=1.5$, 15% Poly degree=2) reaching 78.59% accuracy.
- [x] Implemented Stage 2 Dedicated Specialist Cascade:
  - Specialist 1: Fungi vs Pest binary expert (trained on 939 images, 81.31% pure subset accuracy).
  - Specialist 2: Phytophthora vs Fungi binary expert (trained on 739 images, 89.87% pure subset accuracy).
  - Dynamically arbitrates ambiguous boundary predictions when Stage 1 probability difference $\le 0.15$.
- [x] **Officially broke the 80%+ barrier: Achieved 80.35% validation accuracy (364/453 correct)** and **78.03% validation macro-F1** (+11.48% accuracy and +14.67% macro-F1 over baseline-v1).
- [x] Saved all versioned outputs to `reports/baseline-v4/` and `runs/baseline-v4/`. All 8 tests pass with zero test leakage.

### Incoming optimization review — 25 November 2026

Reviewed and pulled commits `a011c6a` and `25d891c` into the original checkout. The experimental scripts, saved validation predictions and review PDFs are useful additions. Verification covered the following points.

- Recomputed accuracy, macro-F1, per-category metrics and confusion matrices from all three submitted prediction files. They match the recorded v2, v3 and v4 metrics, including 364/453 correct predictions for v4, or 80.35% accuracy and 78.03% macro-F1.
- All submitted paths and true labels match the unchanged 453-image validation partition exactly. The shown experiment scripts fit on training rows and tune on validation rows. This review did not independently reproduce model training or establish the provenance of their feature arrays.
- All 10 existing tests passed against the incoming revision in an isolated snapshot. Those tests cover the existing baseline, data preparation and transfer definitions. Dedicated coverage of the new fusion/cascade scripts remains pending.

Remaining integration and verification work

- [x] Regenerate the optimized bundles and required features. Completed 29 November through the provenance-keyed V5 cache and `leaflab.rebuild`; complete V2–V4 bundles are saved locally.
- [x] Apply manifest, image-order, weight-preset and preprocessing checks through the V5/reconstruction path. The original scratch scripts remain historical experiment records.
- [x] Add saved-model image prediction and reproduction checks for V2–V4. All 453 historical predictions matched for each version, with CPU/CUDA and browser verification completed.
- [ ] Treat the new scores as validation-tuned experimental results until final evaluation. Hundreds of candidate settings, ensemble weights and specialist thresholds were selected on the same validation partition. The v4 threshold sweep prioritizes accuracy, whereas the original comparison plan prioritizes macro-F1.
- [ ] Review presentation explanations against measured evidence. The reported score gain does not establish a specific lesion-feature mechanism or complete independence of every plant/session. Source image decoding found zero corrupt images in the Phase II audit.

### V5 development — 26 November 2026

- [x] Implement the versioned v5 experiment and saved-model image-prediction route in the original checkout.
- [x] Add EfficientNet-B0 alongside InceptionV3, ResNet-50 and ConvNeXt-Tiny, using frozen features and original/mirrored image averaging.
- [x] Add manifest/image-order-aware caches, training-group-disjoint calibration folds and train-fold-fitted preprocessing.
- [x] Pass all 13 tests, including group-fold isolation, specialist priority and cache identity regression checks.
- [x] Complete the declared validation search and record measured metrics across 31 scored candidates.
- [x] Verify saved-bundle prediction against a recorded validation prediction on CPU and CUDA.
- [x] Publish v5 code, reports and the final tracker update to the existing GitHub repository.

The selected pipeline uses ConvNeXt-Tiny, StandardScaler, L2 normalization and an unweighted RBF SVM with C=2 and gamma=scale. Accuracy is 82.12% and macro-F1 is 80.04%, adding eight correct validation predictions relative to v4's submitted results. The deployment bundle is approximately 112 MiB. Protocol, full results and commands are documented in [V5.md](V5.md). The 450-image test partition remains reserved.

### V2–V4 live-interface integration — 29 November 2026

- [x] Pull/check the latest `origin/main` before integration; the checkout was already current.
- [x] Implement reconstruction from the recorded V2–V4 settings, using verified cached features and the fixed manifest.
- [x] Add complete-bundle discovery, live-model score provenance and CLI/UI prediction routing for V2–V4.
- [x] Rebuild V2 and reproduce all 453 historical validation predictions exactly.
- [x] Pass all 21 tests, including feature-fusion, class-order, cascade-priority and rebuilt-bundle discovery checks.
- [x] Finish fitting V3 and V4 and reproduce all 453 recorded validation predictions for each version.
- [x] Verify saved-image prediction for 35 CPU category samples, V2–V4 CUDA CLI calls and all-five-model browser/CSV testing.
- [x] Document reproduction and sync the completed integration to the existing GitHub repository.

Historical teammate reports remain under `reports/baseline-v2` through `reports/baseline-v4`. Local reconstruction reports are saved separately under `reports/live-models/`. The 450-image test partition remains reserved.

### Reported Fungi/Pest error — 29 November 2026

- [x] Trace `fungi/20230712_114552.jpg` against the frozen dataset label, saved predictions and live inference. V1/V2 are correct; V3/V4/V5 misclassify it as Pest.
- [x] Record the broader confusion count. V5 predicts Pest for 16 of the 111 Fungi validation images.
- [x] Add dataset-label and Correct/Incorrect feedback for known validation photos, verified by exact file hash for uploads. Predictions retain the saved classifier outputs.
- [x] Verify browser feedback and CSV output on the reported image. All 22 automated tests pass.
- [ ] Analyse Fungi/Pest failures across the dataset and evaluate a controlled model-training improvement. The final test partition remains reserved.

Saved/live prediction agreement verifies integration. It does not establish that a model's answer matches the dataset label on every photo. Diagnostic evidence is in [the traced case](reports/diagnosis_20230712_114552.json).

## 4. CNN and transfer-model development

| Experiment | Current status |
|---|---|
| SVM experiments (v1 to v5) | V5 locally trained and verified; 82.12% validation accuracy and 80.04% macro-F1 |
| RegNetY-400MF | Dropped by team decision, 26 November (definition remains in `leaflab/models.py`) |
| MobileNetV2 | Dropped by team decision, 26 November (definition remains in `leaflab/models.py`) |
| Custom CNN with standard loss (C1) | Complete; 79.03% validation accuracy and 73.02% macro-F1 |
| Custom CNN with class-weighted loss (C2) | Complete; 62.69% validation accuracy and 61.26% macro-F1 |
| Optimised CNN v2 (E1 standard, E2 square-root weights, E3 PLDD-UP pretrained) | Complete; E3 selected. Three-seed ensemble: 88.52% / 84.52% validation, **84.89% / 81.81% test** |

- [x] Add RegNetY-400MF and MobileNetV2 definitions with seven-category output layers.
- [x] Define separate head-training and final-backbone fine-tuning stages, preserving frozen batch-normalization statistics.
- [x] Verify ImageNet-pretrained model loading and seven-category synthetic-input outputs on CUDA; all project tests pass. See [model readiness report](reports/transfer_models.json).
- [x] ~~Train RegNetY-400MF~~ — dropped by team decision, 26 November.
- [x] ~~Train MobileNetV2~~ — dropped by team decision, 26 November.
- [ ] Record checkpoints, configurations and validation results for both pretrained models.

- [x] Implement the proposed four-block CNN with 32, 64, 128 and 256 filters.
- [x] Implement 224 × 224 RGB preprocessing, normalization and training-only augmentation.
- [x] Train with standard cross-entropy and save the selected validation checkpoint.
- [x] Train the matched class-weighted variant using weights calculated from training counts.
- [x] Record configurations, seeds, training curves and validation metrics for both variants.

Milestone: all four neural-network experiments have reproducible training runs and validation results. Select settings using validation macro-F1, alongside accuracy and per-category recall. Keep the test partition reserved for final evaluation.

Custom CNN experiments completed on 24 November 2026 on an RTX 3050 Ti (4 GB). C1 selected epoch 49: accuracy 79.03%, macro-F1 73.02%. C2 selected epoch 44: accuracy 62.69%, macro-F1 61.26%; nematode recall rose to 8/9 but pest recall fell to 28.7%. Both models peaked near the 50-epoch limit. Fourteen tests passed. Training curves are recorded per epoch in `history.csv`. See [Phase IV results](PHASE_IV_RESULTS.md).

- [x] Declare the v2 plan, selection rule and single test evaluation before training ([plan](reports/cnn-v2-plan.json)).
- [x] Add AdamW, warm-up + cosine schedule, label smoothing, RandAugment + random erasing, test-time augmentation, square-root class weights, pretrained initialisation and ensembles, with 12 new tests.
- [x] Audit the external PLDD-UP dataset against all 3,015 project images (0 matches) and pretrain the CNN on 15,265 PLDD-UP images.
- [x] Train E1, E2 and E3, select E3 on validation macro-F1, train seeds 7 and 21, and lock the three-seed ensemble ([selection](reports/cnn-final-selection.json)).

Optimised CNN completed on 6 December 2026: E1 85.65% / 82.07%, E2 83.00% / 80.04%, E3 87.64% / 83.84% on validation; the E3 ensemble scored 88.52% / 84.52% on validation and 84.89% / 81.81% on test. See [Phase IV v2 results](PHASE_IV_V2_RESULTS.md).

## 5. Evaluation and model selection

- [ ] Compare all methods on the shared validation partition.
- [ ] Compare macro-F1, accuracy, per-category recall, complete-model storage and batch-1 CPU latency.
- [ ] Choose the deployment model and record the selection rationale.
- [x] Lock model settings before final test evaluation (custom CNN ensemble, 6 December).
- [x] Evaluate the locked custom CNN ensemble on the 450 held-out test images: 84.89% accuracy, 81.81% macro-F1.
- [x] Evaluate v5 once on the same test images: 83.11% accuracy, 79.51% macro-F1 (McNemar p = 0.41 against the CNN) ([report](reports/v5-final-test/metrics.json)).
- [x] Produce the confusion matrix, per-category results and error analysis for the CNN ([test report](reports/cnn-final-test/metrics.json)).
- [ ] Document protocol differences when discussing the primary paper's 62.6% potato result.

Milestone: a supported model-selection decision and final test report. Achieving a particular accuracy remains an experimental outcome.

## 6. Application integration

Proposed application structure: browser interface → Python prediction service → saved classifier.

- [x] Build the Streamlit image-upload interface.
- [x] Implement image validation and clear invalid-upload feedback.
- [x] Load available V1/V5 bundles with their matching preprocessing, class labels and artifact checks.
- [x] Connect upload, preprocessing, inference and category-name display.
- [x] Verify application inference against 14 recorded predictions across seven categories for V1 and V5.
- [x] Add side-by-side model testing, CSV export and a five-version validation-results table.
- [x] Check real browser uploads, invalid-file feedback, stale-result clearing and mobile layout; all 17 tests pass.
- [x] Integrate locally reconstructed V2–V4 bundles and their image-prediction adapters.
- [x] Connect the custom CNN ensemble through the **Smart check** mode: CNN first, V5 second opinion below 50% CNN confidence, low-confidence results flagged (7 December).
- [x] Publish the three CNN bundles in the `inference-models-v1` release, pinned in `cloud-models.json`; a fresh download matched local predictions exactly (7 December). Smart check reaches the cloud app once this branch is merged into `main`.

Milestone: a user can upload a valid image and receive its predicted category through the complete application.

## 7. Final testing and submission

- [ ] Test supported image uploads, invalid files and repeated predictions.
- [ ] Confirm the project runs from the documented setup on a clean environment.
- [ ] Finalize architecture and UML diagrams to match the implementation.
- [ ] Complete the report with methods, results, limitations and references.
- [ ] Update the presentation with actual experiment results.
- [ ] Prepare demonstration images and rehearse the team presentation.

Milestone: a reproducible application, complete report and presentation ready for the applicable review/submission.

## Evidence and file locations

The original project folder is `C:/Users/Lenovo/code/potato-leaf-lab`. Continue all development and tracker updates in this existing checkout. It contains the source code, local raw dataset, audit reports, research documents and latest presentation. GitHub contains the source code, tracker, reports and review documents. Raw dataset files remain local under the existing dataset exclusion rule.

- [Phase I scope document](PHASE_I_RESEARCH_AND_SCOPE.md)
- [Phase II results](PHASE_II_RESULTS.md)
- [Phase III baseline results](PHASE_III_RESULTS.md)
- [V5 results and reproduction](V5.md)
- [Local model-testing interface](INTERFACE.md)
- [V2–V4 reconstruction and verification](REBUILT_MODELS.md)
- [Phase IV custom CNN results](PHASE_IV_RESULTS.md)
- [Baseline reproduction and image prediction](BASELINE.md)
- [Dataset preparation and reproduction](DATASET.md)
- [Fixed dataset manifest](reports/data-v1/manifest.csv)
- [Review 1 presentation](docs/presentations/Plant_Leaf_Review1_Literature_Updated.pptx)
- [GitHub repository](https://github.com/KrPIYUSH007/potato-leaf-lab)

## Updating this tracker

Update this file after each development task with the date, completed checklist items, supporting files or results, remaining work and the next milestone. Check items only when the work is verified. Record blockers and changed decisions here. Update the local file and sync its changes to the GitHub repository after completed project tasks in this chat or when explicitly requested.

## Progress log

| Date | Verified progress | Next step |
|---|---|---|
| 2 November 2026 | Phase I planning package and Phase II dataset results prepared, as recorded in their reports | Configure model-training environment |
| 5 November 2026 | Revised Review 1 deck produced with 15 supporting papers across six literature slides | Complete design and begin baseline implementation |
| 11 November 2026 | Architecture and UML diagrams drafted in the chat, including a three-layer prediction architecture | Finalize diagrams against implementation |
| 23 November 2026 | Inspected saved preparation reports and created this tracker. Model-training files/results remain pending in the inspected checkout | Verify PyTorch/CUDA and implement InceptionV3 + SVM |
| 23 November 2026 | Synced the tracker and review documents into the original potato-leaf-lab checkout and existing GitHub repository | Begin baseline implementation |
| 23 November 2026 | Completed Phase III in the original checkout. Verified CUDA, trained eight SVM candidates, saved the selected model and validation reports, passed eight tests, and checked saved-model prediction on CPU and CUDA. Accuracy 68.87%, macro-F1 63.36% | Develop and train the custom CNN with standard and class-weighted loss |
| 23 November 2026 | Added RegNetY-400MF and MobileNetV2 to the comparison scope and implemented their seven-category definitions with staged fine-tuning | Train the additional models and implement the custom CNN variants |
| 24 November 2026 | Optimized Phase III baseline: Baseline-v2 (73.29% acc, 69.31% F1), Baseline-v3 (76.60% acc, 75.06% F1), and Champion Baseline-v4 (80.35% acc, 78.03% F1). Saved models and reports in runs/ and reports/ | Train custom CNN and transfer models |
| 25 November 2026 | Reviewed and pulled teammates' optimization scripts, reports and PDFs. Recomputed v2–v4 metrics from submitted validation predictions and passed all 10 existing tests against the incoming revision. Recorded missing artifacts, cache provenance and inference/reproduction gaps | Obtain or regenerate optimized artifacts, reproduce image prediction and continue neural-network experiments |
| 24 November 2026 | Completed Phase IV locally on branch `cnn-training` (Niketh). Implemented the custom CNN, passed 14 tests and two smoke runs, trained C1 and C2 for 50 epochs each. C1: accuracy 79.03%, macro-F1 73.02%. C2: 62.69%, 61.26% | Team review of results; decide on longer training or extra seeds; then lock the model and run test evaluation |
| 26 November 2026 | Implemented and trained v5 in the original checkout. Compared 31 candidates, selected ConvNeXt-Tiny + RBF SVM, measured 82.12% validation accuracy and 80.04% macro-F1, verified CPU/CUDA saved-image prediction and passed 13 tests | Train the custom CNN and planned transfer models, then compare deployment costs before final testing |
| 29 November 2026 | Built the local Streamlit interface for V1/V5 live testing and V1–V5 validation comparison. Verified 14 recorded predictions, real browser upload/inference/export, invalid-input handling and mobile layout. All 17 tests pass | Train remaining neural models, integrate additional saved bundles and complete final evaluation |
| 29 November 2026 | Reconstructed V2–V4, each matching all 453 historical validation predictions. Enabled all five versions in the interface and CLI. Verified 35 CPU category samples, three CUDA CLI cases and a five-model browser/CSV comparison. All 21 tests pass | Train the remaining neural models and complete deployment comparison/final evaluation |
| 29 November 2026 | Confirmed the reported Fungi/Pest misclassification and added visible validation-label correctness checks to the interface and CSV exports. Verified the exact photo in the browser and passed 22 tests | Investigate Fungi/Pest confusion in a controlled training experiment |
| 30 November 2026 | Copied and SHA-256 verified all 450 held-out test images into data/test_images, grouped into seven categories, with a local manifest and attribution. Originals and fixed splits preserved; images remain ignored by Git | Keep test images reserved for final evaluation |
| 30 November 2026 | Published the exact saved V1–V5 inference bundles as GitHub release assets and added verified downloads on first use for Streamlit Cloud. A fresh unauthenticated V5 download matched the original CPU prediction; all 25 tests pass. Verified the live site lists five available models and returns Healthy for an uploaded healthy validation leaf | Continue controlled model improvements and final evaluation |
| 26 November 2026 | Team decided not to train RegNetY-400MF and MobileNetV2; Phase 4 consists of the two custom CNN variants. `leaflab/models.py` remains in the repository | Optimize the custom CNN |
| 6 December 2026 | Merged the latest `main` (v5, V2–V4 reconstruction, Streamlit interface and cloud deployment) with the local custom CNN work on branch `cnn-training` | Implement CNN optimizations and seek team approval for new training runs |
| 6 December 2026 | Optimised the custom CNN under a pre-declared plan: E1 85.65% / 82.07%, E2 83.00% / 80.04%, E3 (PLDD-UP pretrained, 0 project duplicates) 87.64% / 83.84% validation accuracy / macro-F1. Locked the E3 three-seed ensemble (88.52% / 84.52% validation) and evaluated it once on the 450 test images: **84.89% accuracy, 81.81% macro-F1**. All tests pass | Evaluate the locked SVM versions on test, choose the deployment model and add the CNN to the Streamlit interface |
| 6 December 2026 | Downloaded the published v5 bundle, confirmed it reproduces all 453 recorded validation predictions, and evaluated it once on the 450 test images: 83.11% accuracy, 79.51% macro-F1, against the CNN ensemble's 84.89% / 81.81%. Exact McNemar p = 0.41 (not significant) | Choose the deployment model and add the CNN to the Streamlit interface |
| 7 December 2026 | Added the Smart check (CNN with V5 fallback below 50% CNN confidence) to the Streamlit app. Settings chosen on validation only; test estimate 86.22% accuracy and 83.24% macro-F1, with 60 of 450 photos flagged for checking. Verified in the browser; all tests pass | Publish CNN bundles for Streamlit Cloud; confirm on new images |
| 7 December 2026 | Published the three CNN bundles as release assets with hashes pinned in `cloud-models.json`; the app downloads them on first Smart check use. A fresh download gave identical probabilities; 54 tests pass | Merge into `main` to update Streamlit Cloud; confirm Smart check on new images |
| 7 December 2026 | Added a nematode caution to the app (nematode answer, V5 nematode, or CNN nematode probability at least 10%; shown on 14/453 validation photos, covering 8/9 nematode photos) with root-check advice. Searched online for more nematode leaf photos; none were independent of this dataset. 56 tests pass | Report nematode as a documented limitation |

| 7 December 2026 | Pulled main (already current) and checked out the newer cnn-training branch at f10cc8e without merging main. Recomputed saved CNN test results (382/450, 84.89%, macro-F1 81.81%) and Smart check estimates (388/450, 86.22%, macro-F1 83.24%). The test partition has now been evaluated; older reserved-test checklist text is historical. | Confirm Smart check on independent new images and review the branch for merging into main |
| 7 December 2026 | Built the five-section platform on codex/platform-workspace: dashboard, leaf checking, model lab, session history with CSV export and clearing, and leaf guide. Existing 14 interface/fallback checks plus one session-history test pass; full app render verified with five tabs and ten metrics. Trained predictions unchanged | Review the platform and deploy the branch; validate Smart check on independent photos |
| 7 December 2026 | Added the custom CNN ensemble as a standalone comparison option beside V1-V5, including validation metrics, CSV results and session history. Six interface/history checks passed; two platform tests passed, including a mocked six-model inference comparison without downloads | Review all six model options in the platform |
| 8 December 2026 | Passed 23 deployment-related tests and fast-forwarded the CNN and platform work into main (4dd399e). Pushed main to trigger the existing Streamlit Cloud deployment and woke the sleeping public app | Verify the completed cloud rollout and a live prediction |
| 8 December 2026 | Verified the public Streamlit rollout: five platform sections, six available models (V1-V5 plus standalone CNN), and Smart check. Uploaded a healthy validation image; cloud CNN returned Healthy at 95.39% confidence in 2.21 seconds. Confirmed CNN in the live comparison selector | Confirm behavior on independent photos |
| 8 December 2026 | Added seven-category validation precision for V1-V5 and the custom CNN to Model lab, with CSV export, Smart check tie-break explanation and the V1 Nematode small-sample context. Seven interface/platform tests passed | Verify public table after rollout |
| 8 December 2026 | Restored the validation-selected 50% Smart check threshold at user request, reverting the temporary 70% rule and its historical-score labels. Eleven fallback/platform tests passed. The 86.22% result again corresponds to the active rule, and remains an estimate requiring independent-photo confirmation | Verify cloud rollout |
| 8 December 2026 | Implemented CNN Grad-CAM with ensemble/TTA alignment, exact analyzed crop, heatmap overlay and PNG download in Smart check and CNN comparisons. Seventeen related tests passed. Real three-model CPU check produced Healthy (95.394%) and identical probabilities before/after explanation | Deploy and verify the live explanation button |
| 8 December 2026 | Verified deployed Grad-CAM end to end on Streamlit Cloud: uploaded a healthy validation leaf, predicted Healthy at 95.394%, clicked Explain CNN prediction, and visually confirmed the exact crop, colored overlay and PNG download control | Inspect explanations on independent and misclassified photos |
| 15 December 2026 | Addressed cloud memory exhaustion: transient SVM handles, one backbone/view at a time, memory-mapped weights, shared inference/explanation lock, head-only Grad-CAM gradients, and 20 MB/20 MP upload limits. Rebuilt local CPU environment. Passed 31 tests; real CNN probabilities and Grad-CAM heatmap unchanged (max difference 0), V1/V5 matched seven saved predictions each. Evidence: reports/memory_fix_check.json | Deploy and verify cloud recovery |
