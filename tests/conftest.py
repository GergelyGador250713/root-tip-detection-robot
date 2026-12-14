import pytest
import torch


class Pointwise(torch.nn.Module):
    """A fixed 'model' for tests: logit = 10 × (pixel − 0.5), pixel by pixel."""

    def forward(self, x):
        return 10 * (x - 0.5)


@pytest.fixture
def pointwise_net():
    return Pointwise()


@pytest.fixture
def perfect_plate():
    """A 256 px plate whose image is its own true mask (roots 255, the rest 0), so the pointwise
    'model' segments it perfectly."""
    import numpy as np

    from root_tip_robot.synth import Plate, make_plate

    def build(seed=0):
        plate = make_plate(seed, 256)
        return Plate(plate.mask.astype(np.uint8) * 255, plate.mask, plate.plants, plate.mm_per_px)

    return build


@pytest.fixture
def model_file(tmp_path):
    """A checkpoint of an untrained model (for tests that check outputs, not accuracy)."""
    from root_tip_robot.model import build_model, save_checkpoint

    path = tmp_path / "untrained.pt"
    save_checkpoint(build_model(encoder_weights=None), path, {"encoder": "efficientnet-b0"}, {})
    return path
