"""Whole-plate prediction with overlapping tiles.

A plate is larger than the model's training patches, so it is cut into tiles of `tile` px that
overlap by `overlap` px. Each tile is predicted, and where tiles overlap their probabilities are
averaged, which smooths the seams. Edges are padded by reflection so every pixel is covered.
"""

import numpy as np
import torch


def _starts(length, tile, stride):
    """Tile start positions along one axis of `length` px (length >= tile), covering it fully."""
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def predict_probabilities(net, image: np.ndarray, tile: int = 256, overlap: int = 64, device: str = "cpu",
                          batch_size: int = 8) -> np.ndarray:
    """Root probability per pixel (float32, the image's shape) for a uint8 grey image."""
    height, width = image.shape
    padded = np.pad(image.astype(np.float32) / 255,
                    ((0, max(tile - height, 0)), (0, max(tile - width, 0))), mode="reflect")
    total = np.zeros(padded.shape, np.float32)
    count = np.zeros(padded.shape, np.float32)
    stride = tile - overlap
    corners = [(r, c) for r in _starts(padded.shape[0], tile, stride) for c in _starts(padded.shape[1], tile, stride)]
    net = net.to(device)
    was_training = net.training
    net.eval()  # batch norm uses its learned statistics, dropout is off
    try:
        with torch.no_grad():
            for i in range(0, len(corners), batch_size):
                batch = corners[i:i + batch_size]
                x = torch.from_numpy(np.stack([padded[r:r + tile, c:c + tile] for r, c in batch]))[:, None]
                probs = torch.sigmoid(net(x.to(device))).cpu().numpy()[:, 0]
                for (r, c), p in zip(batch, probs):
                    total[r:r + tile, c:c + tile] += p
                    count[r:r + tile, c:c + tile] += 1
    finally:
        net.train(was_training)
    return (total / count)[:height, :width]


def predict_mask(net, image: np.ndarray, threshold: float = 0.5, **kwargs) -> np.ndarray:
    """The root mask (bool) of a uint8 grey image; kwargs go to predict_probabilities."""
    return predict_probabilities(net, image, **kwargs) > threshold
