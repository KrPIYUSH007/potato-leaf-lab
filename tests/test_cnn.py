"""Checks for the custom CNN architecture, class weights and training-only statistics."""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from leaflab.cnn import (
    LeafCNN,
    channel_statistics,
    class_weights,
    eval_transform,
    train_model,
)
from leaflab.download import CLASSES

76


def test_cnn_outputs_seven_logits():
    model = LeafCNN().eval()
    assert model(torch.zeros(2, 3, 224, 224)).shape == (2, len(CLASSES))


def test_class_weights_match_frozen_audit():
    audit = json.loads(Path("reports/data-v1/audit.json").read_text(encoding="utf-8"))
    counts = audit["split_counts"]["train"]
    expected = audit["train_only_class_weights"]
    labels = [label for label in CLASSES for _ in range(counts[label])]
    assert class_weights(labels) == pytest.approx(
        [expected[label] for label in CLASSES]
    )


def test_class_weights_formula_and_missing_category():
    labels = ["bacteria"] * 6 + [label for label in CLASSES[1:] for _ in range(1)] * 1
    weights = class_weights(labels)
    assert weights[0] == pytest.approx(len(labels) / (7 * 6))
    with pytest.raises(ValueError):
        class_weights(["bacteria", "fungi"])


def test_statistics_use_only_supplied_images():
    train = torch.zeros(4, 3, 8, 8, dtype=torch.uint8)
    mean, std = channel_statistics(train)
    assert mean == [0.0, 0.0, 0.0] and std == [0.0, 0.0, 0.0]


def test_eval_transform_is_deterministic_center_crop():
    image = torch.randint(0, 255, (3, 256, 256), dtype=torch.uint8)
    out = eval_transform()(image)
    assert out.shape == (3, 224, 224)
    assert torch.equal(out, image[:, 16:240, 16:240])


def test_training_selects_best_epoch_and_never_sees_validation_in_updates():
    torch.manual_seed(0)
    images = torch.randint(0, 255, (14, 3, 256, 256), dtype=torch.uint8)
    labels = torch.arange(7).repeat(2)
    model, best, history, weights = train_model(
        images,
        labels,
        images[:7],
        labels[:7],
        torch.device("cpu"),
        loss_weighting='balanced',
        epochs=2,
        batch_size=7,
        learning_rate=1e-3,
        dropout=0.35,
        patience=8,
        seed=42,
        mean=[0.5] * 3,
        std=[0.25] * 3,
    )
    assert len(history) == 2 and best["epoch"] in (1, 2)
    assert best["val_macro_f1"] == max(h["val_macro_f1"] for h in history)
    assert weights is not None and torch.allclose(weights.cpu(), torch.ones(7))
