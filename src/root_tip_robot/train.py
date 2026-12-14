"""Train the root segmentation model on synthetic plates.

Training plates come from TRAIN_SEEDS and validation plates from VAL_SEEDS, so the test plates
(TEST_SEEDS) are never seen. Each step trains on a batch of patches: most are centred on a root
pixel (roots cover only a few percent of a plate), the rest are placed at random, and half are
mirrored left to right. The loss is binary cross-entropy plus soft Dice, the optimiser AdamW with
a cosine learning-rate decay. After every epoch the model segments the whole validation plates;
the epoch with the best mean F1 is saved.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from root_tip_robot.infer import predict_mask
from root_tip_robot.model import DEFAULT_MODEL, build_model, pick_device, save_checkpoint
from root_tip_robot.synth import IMAGE_SIZE, TRAIN_SEEDS, VAL_SEEDS, make_plate


def patch_batch(rng, plates, batch_size: int, patch: int = 256, root_fraction: float = 0.7):
    """A batch of (image, mask) patches as float tensors of shape (B, 1, patch, patch)."""
    images, masks = [], []
    for _ in range(batch_size):
        plate = plates[rng.integers(len(plates))]
        size = plate.image.shape[0]
        roots = np.argwhere(plate.mask)
        if rng.random() < root_fraction and len(roots):
            centre = roots[rng.integers(len(roots))]
            r0, c0 = (int(np.clip(v - patch // 2, 0, size - patch)) for v in centre)
        else:
            r0, c0 = (int(v) for v in rng.integers(0, size - patch + 1, 2))
        image = plate.image[r0:r0 + patch, c0:c0 + patch]
        mask = plate.mask[r0:r0 + patch, c0:c0 + patch]
        if rng.random() < 0.5:
            image, mask = image[:, ::-1], mask[:, ::-1]
        images.append(image.astype(np.float32) / 255)
        masks.append(mask.astype(np.float32))
    return torch.from_numpy(np.stack(images))[:, None], torch.from_numpy(np.stack(masks))[:, None]


def f1_score(pred: np.ndarray, truth: np.ndarray) -> float:
    """Pixel F1 of two boolean masks (1.0 when both are empty)."""
    tp = np.count_nonzero(pred & truth)
    wrong = np.count_nonzero(pred ^ truth)
    return 1.0 if tp + wrong == 0 else float(2 * tp / (2 * tp + wrong))


def _loss(logits, target):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    dice = 1 - (2 * (probs * target).sum() + 1) / (probs.sum() + target.sum() + 1)
    return bce + dice


def train(out: Path, epochs: int = 20, steps_per_epoch: int = 200, batch_size: int = 16, train_plates: int = 300,
          val_plates: int = 20, size: int = IMAGE_SIZE, lr: float = 1e-3, seed: int = 0,
          encoder_weights: str | None = "imagenet", device: str | None = None) -> dict:
    """Train, save the best epoch to `out`, and return best_val_f1, best_epoch and the history."""
    device = device or pick_device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    patch = min(256, size)
    print(f"Drawing {train_plates} training and {val_plates} validation plates ({size} px)...")
    train_set = [make_plate(s, size) for s in TRAIN_SEEDS[:train_plates]]
    val_set = [make_plate(s, size) for s in VAL_SEEDS[:val_plates]]
    net = build_model(encoder_weights=encoder_weights).to(device)
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs * steps_per_epoch)
    config = {"encoder": "efficientnet-b0", "encoder_weights": encoder_weights, "size": size, "patch": patch}
    best = {"best_val_f1": -1.0, "best_epoch": 0, "history": []}
    for epoch in range(1, epochs + 1):
        start, losses = time.perf_counter(), []
        net.train()
        for _ in range(steps_per_epoch):
            x, y = patch_batch(rng, train_set, batch_size, patch)
            loss = _loss(net(x.to(device)), y.to(device))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            losses.append(loss.item())
        net.eval()
        val_f1 = float(np.mean([f1_score(predict_mask(net, p.image, tile=patch, device=device), p.mask)
                                for p in val_set]))
        best["history"].append({"epoch": epoch, "loss": float(np.mean(losses)), "val_f1": val_f1})
        if val_f1 > best["best_val_f1"]:
            best.update(best_val_f1=val_f1, best_epoch=epoch)
            save_checkpoint(net, out, config, {"val_f1": val_f1, "epoch": epoch})
        print(f"epoch {epoch}/{epochs}: loss {np.mean(losses):.4f}, validation F1 {val_f1:.4f}"
              f"{' (best, saved)' if best['best_epoch'] == epoch else ''}, {time.perf_counter() - start:.0f} s")
    return best


def main():
    parser = argparse.ArgumentParser(description="Train the root segmentation model on synthetic plates.")
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--train-plates", type=int, default=300)
    parser.add_argument("--val-plates", type=int, default=20)
    parser.add_argument("--size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--encoder-weights", default="imagenet", help="'imagenet' or 'none'")
    parser.add_argument("--device", default=None, help="cuda, mps or cpu (default: the fastest available)")
    args = parser.parse_args()
    result = train(args.out, args.epochs, args.steps_per_epoch, args.batch_size, args.train_plates, args.val_plates,
                   args.size, args.lr, args.seed, None if args.encoder_weights == "none" else args.encoder_weights,
                   args.device)
    print(f"Best validation F1 {result['best_val_f1']:.4f} at epoch {result['best_epoch']}, saved to {args.out}")


if __name__ == "__main__":
    main()
