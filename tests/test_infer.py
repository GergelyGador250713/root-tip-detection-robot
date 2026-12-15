import numpy as np

from root_tip_robot.infer import predict_mask, predict_probabilities


def test_tiles_cover_odd_sizes(pointwise_net):
    image = np.random.default_rng(0).integers(0, 256, (300, 450), dtype=np.uint8)
    probs = predict_probabilities(pointwise_net, image)
    assert probs.shape == (300, 450) and probs.dtype == np.float32
    assert np.allclose(probs, 1 / (1 + np.exp(-10 * (image / 255 - 0.5))), atol=1e-5)


def test_image_smaller_than_a_tile(pointwise_net):
    image = np.full((40, 70), 10, np.uint8)
    assert predict_probabilities(pointwise_net, image).shape == (40, 70)


def test_predict_mask_threshold(pointwise_net):
    assert predict_mask(pointwise_net, np.full((64, 64), 200, np.uint8)).all()
    assert not predict_mask(pointwise_net, np.full((64, 64), 50, np.uint8)).any()


def test_prediction_runs_in_eval_mode_and_restores_training():
    import torch

    class Recorder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.modes = []

        def forward(self, x):
            self.modes.append(self.training)
            return x

    net = Recorder().train()
    predict_probabilities(net, np.zeros((64, 64), np.uint8))
    assert net.modes and not any(net.modes)
    assert net.training
