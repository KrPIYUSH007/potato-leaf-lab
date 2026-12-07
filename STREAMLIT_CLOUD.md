# Streamlit Community Cloud

Deploy `app.py` from `main` using Python 3.12. The root `requirements.txt`
installs CPU inference dependencies; the CUDA lock files are for local training.

The saved V1–V5 bundles are published as GitHub release assets, rather than
committed to Git. `cloud-models.json` pins their metadata and SHA-256 hashes.
The app lists published models even on a fresh server and downloads a selected
bundle before its first prediction. It verifies every download before loading
the model. Shared backbone files are downloaded once and linked into each bundle.

The first prediction takes longer because of the download. Downloads survive
reruns on the same server, but a new cloud instance must download them again.
Only one predictor is cached at a time to reduce memory usage. V4 is the largest
bundle and takes more memory and time than V5. V5 is the default selection.

**Smart check.** The three custom CNN bundles used by the Smart check
(`runs/cnn-pre-v2`, `-seed7`, `-seed21`, 4.7 MB each) are published in the same
release and pinned under `cnn_models` in `cloud-models.json`. A fresh server
offers Smart check immediately and downloads the CNN files (about 14 MB) on the
first Analyse leaf; V5 is downloaded only if a photo needs its second opinion.
A fresh download was checked to give identical CNN probabilities to the local
bundles.

No dataset images are downloaded. Upload a photo to test the deployed app;
the validation sample picker appears only when local validation images exist.
The published files are the existing trained models, with unchanged predictions.

If an older deployment still reports no runnable bundles, confirm that it deploys
the latest `main` commit and reboot it from Manage app. Download failures appear
in the prediction panel and can be retried by clicking Analyse leaf again.
