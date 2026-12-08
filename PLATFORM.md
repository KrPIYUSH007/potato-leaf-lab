# Potato Leaf Lab platform

The platform serves both leaf-photo checking and team demonstrations. Start it with
`run_app.bat` or `.venv/Scripts/python.exe -m streamlit run app.py` from this repository.

## Workspaces

- **Overview:** dataset size, model availability, workflow and measured test results.
- **Check a leaf:** upload JPG/PNG/WebP, run Smart check or compare V1–V5, inspect uncertainty and export results.
- **Model lab:** validation comparisons and final test results with the Smart check estimate identified separately.
- **Session history:** latest 200 prediction rows from completed checks, CSV export and clear-history control.
- **Leaf guide:** seven category explanations, metric definitions and how to handle uncertain answers.

History belongs to the current Streamlit session. It is not shared between users,
does not retain uploaded image files, and can disappear when a session ends. CSV
exports allow users to keep their results. No login, persistent history database,
or photo storage has been added.

## Model behavior

This platform uses the existing trained bundles and decision rule. It does not
retrain models or change their predictions. Smart check downloads the three CNN
bundles on first use; it requests V5 when CNN confidence is below 50%. The existing
nematode caution and validation-reference checks remain available.

The dashboard reads saved reports. It does not rerun test evaluation. CNN and V5
have final test measurements; Smart check's later combination is an estimate
requiring confirmation on independent photos.

## Delivery

The platform and CNN work were fast-forwarded into `main` on 8 December 2026.
The Streamlit Cloud application tracks main at https://potatoleafdetection.streamlit.app/.
The predeployment interface, cloud, fallback and platform suite passed 23 tests.

Next product milestones: independent-photo verification, team review and deployment,
then authentication and persistent storage if shared accounts/history are required.

Custom CNN is also a standalone live comparison option beside V1-V5. It runs the three-seed CNN ensemble without consulting V5 and appears in the validation table, result exports and session history.

Grad-CAM: Smart check and standalone CNN results offer Explain CNN prediction. Heatmaps explain the CNN category, never V5's SVM answer. They use the final spatial feature layer and gradients of the chosen class probability, sum equally weighted ensemble/view contributions after reversing flips, and normalize positive evidence. The displayed 224x224 crop matches inference. PNG export is available; explanations do not retrain or modify model weights.
