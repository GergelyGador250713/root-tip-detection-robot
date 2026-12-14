import numpy as np
import pytest
import torch

from root_tip_robot.synth import make_plate
from root_tip_robot.train import f1_score, patch_batch, train


def test_patch_batch_shapes_and_values():
    x, y = patch_batch(np.random.default_rng(0), [make_plate(0, 512)], 4, patch=128)
    assert x.shape == y.shape == (4, 1, 128, 128) and x.dtype == y.dtype == torch.float32
    assert 0 <= x.min() and x.max() <= 1
    assert set(torch.unique(y).tolist()) <= {0.0, 1.0}


def test_patch_batch_matches_image_and_mask():
    plate = make_plate(0, 256)
    x, y = patch_batch(np.random.default_rng(1), [plate], 1, patch=256, root_fraction=0.0)
    image, mask = x[0, 0].numpy(), y[0, 0].numpy().astype(bool)
    flipped = not np.allclose(image, plate.image / 255)
    if flipped:
        image, mask = image[:, ::-1], mask[:, ::-1]
    assert np.allclose(image, plate.image / 255) and np.array_equal(mask, plate.mask)


def test_root_fraction_centres_patches_on_roots():
    x, y = patch_batch(np.random.default_rng(0), [make_plate(0, 512)], 50, patch=64, root_fraction=1.0)
    assert (y.flatten(1).amax(1) > 0).float().mean() > 0.9


def test_f1_score():
    a, b = np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 0], bool)
    assert f1_score(a, b) == pytest.approx(0.5)
    assert f1_score(np.zeros(4, bool), np.zeros(4, bool)) == 1.0


def test_train_smoke(tmp_path):
    result = train(tmp_path / "m.pt", epochs=1, steps_per_epoch=2, batch_size=2, train_plates=2, val_plates=1,
                   size=256, encoder_weights=None, device="cpu")
    assert (tmp_path / "m.pt").exists() and 0.0 <= result["best_val_f1"] <= 1.0
    assert result["best_epoch"] == 1 and len(result["history"]) == 1
