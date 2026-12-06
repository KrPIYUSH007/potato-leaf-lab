"""Checks for the CNN optimisation options, ensembles and external-data pretraining."""

import io
import json
import math
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from PIL import Image

from leaflab import cnn, external
from leaflab.download import CLASSES


def small_training(**overrides):
    torch.manual_seed(0)
    images = torch.randint(0, 255, (14, 3, 256, 256), dtype=torch.uint8)
    labels = torch.arange(7).repeat(2)
    settings = dict(epochs=2, batch_size=7, learning_rate=1e-3, dropout=0.35, patience=8,
                    seed=42, mean=[0.5] * 3, std=[0.25] * 3)
    settings.update(overrides)
    return cnn.train_model(images, labels, images[:7], labels[:7], torch.device("cpu"), **settings)


def test_sqrt_weights_are_square_roots_of_balanced():
    labels = ["bacteria"] * 4 + list(CLASSES[1:])
    balanced = cnn.class_weights(labels, "balanced")
    assert cnn.class_weights(labels, "sqrt") == pytest.approx([math.sqrt(w) for w in balanced])
    with pytest.raises(ValueError):
        cnn.class_weights(labels, "cubic")


def test_learning_rate_warmup_then_cosine_decay():
    factors = [cnn.lr_factor(e, 20, "cosine", 5) for e in range(20)]
    assert factors[:5] == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])
    assert all(a >= b for a, b in zip(factors[4:], factors[5:]))
    assert 0.01 <= factors[-1] < 0.05
    assert cnn.lr_factor(10, 20) == 1.0


def test_strong_augmentation_keeps_image_format():
    image = torch.randint(0, 255, (3, 256, 256), dtype=torch.uint8)
    out = cnn.train_transform("strong")(image)
    assert out.shape == (3, 224, 224) and out.dtype == torch.uint8
    with pytest.raises(ValueError):
        cnn.train_transform("extreme")


def test_tta_returns_log_probabilities_and_averages_flips():
    model = cnn.LeafCNN().eval()
    images = torch.randint(0, 255, (3, 3, 256, 256), dtype=torch.uint8)
    plain = cnn.predict(model, images, [0.5] * 3, [0.25] * 3, torch.device("cpu"))
    tta = cnn.predict(model, images, [0.5] * 3, [0.25] * 3, torch.device("cpu"), tta=True)
    assert torch.allclose(plain.exp().sum(1), torch.ones(3), atol=1e-5)
    assert torch.allclose(tta.exp().sum(1), torch.ones(3), atol=1e-5)
    batch = cnn.normalize(cnn.eval_transform()(images), [0.5] * 3, [0.25] * 3)
    with torch.inference_mode():
        expected = torch.stack([model(v).softmax(1) for v in (batch, batch.flip(3), batch.flip(2))]).mean(0)
    assert torch.allclose(tta.exp(), expected, atol=1e-5)


def test_all_options_train_and_record_learning_rate():
    model, best, history, weights = small_training(
        loss_weighting="sqrt", optimizer="adamw", weight_decay=0.01, schedule="cosine",
        warmup_epochs=1, label_smoothing=0.1, augmentation="strong", tta=True, width=0.5)
    assert [h["learning_rate"] for h in history] == pytest.approx([1e-3, 1e-3 * cnn.lr_factor(1, 2, "cosine", 1)])
    assert cnn.scaled_filters(0.5) == (16, 32, 64, 128)
    assert model.classifier.in_features == 128
    assert weights is not None and best["pretrained"] is None
    with pytest.raises(TypeError):
        small_training(mixup=True)


def save_bundle(path, model, width=1.0):
    path.mkdir()
    torch.save(model.state_dict(), path / "model.pt")
    (path / "metadata.json").write_text(json.dumps({
        "model_sha256": cnn.sha256(path / "model.pt"),
        "architecture": {"filters": list(cnn.scaled_filters(width))}, "training_data": "synthetic"}))


def test_pretrained_features_are_copied_and_classifier_is_new(tmp_path):
    torch.manual_seed(1)
    source = cnn.LeafCNN(classes=3)
    save_bundle(tmp_path / "pre", source)
    target = cnn.LeafCNN()
    info = cnn.load_pretrained_features(target, tmp_path / "pre")
    for a, b in zip(source.features.state_dict().values(), target.features.state_dict().values()):
        assert torch.equal(a, b)
    assert target.classifier.out_features == 7 and info["pretraining_data"] == "synthetic"
    with pytest.raises(ValueError):
        cnn.load_pretrained_features(cnn.LeafCNN(filters=cnn.scaled_filters(0.5)), tmp_path / "pre")


def test_ensemble_of_identical_models_matches_single_model():
    model = cnn.LeafCNN().eval()
    metadata = {"preprocessing": {"mean": [0.5] * 3, "std": [0.25] * 3}, "evaluation": {"tta": True}}
    images = torch.randint(0, 255, (2, 3, 256, 256), dtype=torch.uint8)
    single = cnn.ensemble_log_probs([(model, metadata)], images, torch.device("cpu"))
    double = cnn.ensemble_log_probs([(model, metadata), (model, metadata)], images, torch.device("cpu"))
    assert torch.allclose(single, double, atol=1e-6)
    assert cnn.bundle_tta({}) is False


def test_test_split_requires_explicit_confirmation(tmp_path):
    args = SimpleNamespace(report=str(tmp_path / "r"), split="test", confirm_final_test=False)
    with pytest.raises(SystemExit):
        cnn.run_evaluate(args)


def test_chunked_statistics_match_direct_computation():
    images = torch.randint(0, 255, (9, 3, 8, 8), dtype=torch.uint8)
    mean, std = cnn.channel_statistics(images, chunk=4)
    values = images.double() / 255
    assert mean == pytest.approx(values.mean(dim=(0, 2, 3)).tolist())
    assert std == pytest.approx(values.std(dim=(0, 2, 3)).tolist())


def test_external_labels_and_hamming_distances():
    assert external.label_for("EB.zip", "EB/img1.jpg") == "early_blight"
    assert external.label_for("data.zip", "LB/x.png") == "late_blight"
    with pytest.raises(ValueError):
        external.label_for("misc.zip", "other/x.jpg")
    distance, index = external.hamming_to_project([0b1011, 0xFFFF], [0b1000, 0xFFFE, 0])
    assert distance.tolist() == [2, 1] and index.tolist() == [0, 1]


def jpeg_bytes(seed, size=(64, 48)):
    rng = np.random.default_rng(seed)
    image = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue(), image


def test_external_prepare_excludes_project_copies(tmp_path, monkeypatch):
    copy_bytes, copy_image = jpeg_bytes(0)
    archive = tmp_path / "Healthy.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("Healthy/copy.png", copy_bytes)
        bundle.writestr("Healthy/mirror.png", _png(copy_image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)))
        bundle.writestr("Healthy/new1.png", jpeg_bytes(1)[0])
        bundle.writestr("Healthy/new1-again.png", jpeg_bytes(1)[0])
        bundle.writestr("Healthy/broken.png", b"not an image")
    project = [{"path": "healthy/p.png", "file_sha256": "0" * 64,
                "pixel_sha256": external.hashlib.sha256(str(copy_image.size).encode() + copy_image.tobytes()).hexdigest(),
                "dhash": f"{external.difference_hash(copy_image):016x}"}]
    monkeypatch.setattr(external, "validate_manifest", lambda path: project)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("placeholder")
    args = SimpleNamespace(archives=[str(archive)], manifest=str(manifest), out=str(tmp_path / "audit"),
                           cache=str(tmp_path / "cache"), dhash_distance=4, workers=1)
    external.prepare_external(args)
    audit = json.loads((tmp_path / "audit" / "audit.json").read_text())
    assert audit["status_counts"] == {"excluded_exact_project_match": 1, "excluded_near_project_match": 1,
                                      "kept": 1, "excluded_external_duplicate": 1, "excluded_unreadable": 1}
    rows, images, _ = external.load_external(tmp_path / "audit")
    assert [r["member"] for r in rows] == ["Healthy/new1.png"] and images.shape == (1, 3, 256, 256)


def _png(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def test_light_dhash_matches_dataset_preparation_dhash():
    from leaflab import imaging, prepare
    _, image = jpeg_bytes(5, size=(40, 30))
    assert imaging.difference_hash(image) == prepare.difference_hash(image)
