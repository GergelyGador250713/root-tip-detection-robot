"""The root segmentation model: a U-Net with an EfficientNet-B0 encoder, one grey input channel
and one output logit per pixel (segmentation-models-pytorch).

A checkpoint holds the weights in half precision (half the file size), the arguments of
build_model and the training metrics, so load_checkpoint rebuilds the model from the file alone.
Loading never downloads the ImageNet encoder weights: the trained weights replace them anyway.
"""

from pathlib import Path

import segmentation_models_pytorch as smp
import torch

from root_tip_robot import PROJECT_ROOT

DEFAULT_MODEL = PROJECT_ROOT / "models" / "root_unet.pt"

__all__ = ["PROJECT_ROOT", "DEFAULT_MODEL", "build_model", "save_checkpoint", "load_checkpoint", "pick_device"]


def build_model(encoder: str = "efficientnet-b0", encoder_weights: str | None = "imagenet") -> torch.nn.Module:
    """A U-Net for (N, 1, H, W) inputs in [0, 1] (H and W divisible by 32) giving (N, 1, H, W) logits."""
    return smp.Unet(encoder_name=encoder, encoder_weights=encoder_weights, in_channels=1, classes=1)


def save_checkpoint(net: torch.nn.Module, path: Path, config: dict, metrics: dict) -> None:
    """Save the weights (float16), the build_model arguments (config) and the metrics."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()
               for k, v in net.state_dict().items()}
    torch.save({"config": dict(config), "metrics": dict(metrics), "state_dict": weights}, path)


def load_checkpoint(path: Path = DEFAULT_MODEL, device: str = "cpu") -> torch.nn.Module:
    """The model saved at `path`, in float32 and evaluation mode, on `device`."""
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    net = build_model(encoder=checkpoint["config"].get("encoder", "efficientnet-b0"), encoder_weights=None)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in checkpoint["state_dict"].items()})
    return net.to(device).eval()


def pick_device() -> str:
    """The fastest device here: an NVIDIA GPU, an Apple GPU, or the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
