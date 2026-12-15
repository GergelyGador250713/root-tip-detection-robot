import torch

from root_tip_robot import find_project_root
from root_tip_robot.model import DEFAULT_MODEL, PROJECT_ROOT, build_model, load_checkpoint, pick_device, save_checkpoint


def test_model_output_shape():
    net = build_model(encoder_weights=None)
    assert net(torch.zeros(2, 1, 64, 64)).shape == (2, 1, 64, 64)


def test_checkpoint_round_trip(tmp_path):
    net = build_model(encoder_weights=None).eval()
    x = torch.rand(1, 1, 64, 64)
    save_checkpoint(net, tmp_path / "m.pt", {"encoder": "efficientnet-b0"}, {"val_f1": 0.5})
    loaded = load_checkpoint(tmp_path / "m.pt")
    assert not loaded.training
    with torch.no_grad():
        assert torch.allclose(loaded(x), net(x), atol=1e-2, rtol=1e-2)


def test_checkpoint_is_half_precision(tmp_path):
    save_checkpoint(build_model(encoder_weights=None), tmp_path / "m.pt", {"encoder": "efficientnet-b0"}, {})
    weights = torch.load(tmp_path / "m.pt", weights_only=True)["state_dict"]
    assert all(v.dtype == torch.float16 for v in weights.values() if v.is_floating_point())


def test_load_checkpoint_offline(tmp_path, monkeypatch):
    """Loading must not fetch encoder weights, not even from a local download cache."""
    import segmentation_models_pytorch.encoders as encoders

    def no_download(*args, **kwargs):
        raise AssertionError("load_checkpoint tried to fetch encoder weights")

    save_checkpoint(build_model(encoder_weights=None), tmp_path / "m.pt",
                    {"encoder": "efficientnet-b0", "encoder_weights": "imagenet"}, {})
    monkeypatch.setattr(encoders, "hf_hub_download", no_download)
    monkeypatch.setattr(encoders, "load_url", no_download)
    load_checkpoint(tmp_path / "m.pt")


def test_default_model_path_is_absolute():
    assert DEFAULT_MODEL.is_absolute() and DEFAULT_MODEL.parent.name == "models"
    assert (PROJECT_ROOT / "pyproject.toml").exists()


def test_pick_device_names_a_torch_device():
    assert pick_device() in {"cuda", "mps", "cpu"}


def test_find_project_root_from_an_installed_copy(tmp_path):
    project = tmp_path / "project"
    (project / ".venv/lib/site-packages/root_tip_robot").mkdir(parents=True)
    (project / "pyproject.toml").write_text('[project]\nname = "root-tip-detection-robot"\n', encoding="utf-8")
    installed = project / ".venv/lib/site-packages/root_tip_robot/__init__.py"
    assert find_project_root(installed) == project


def test_find_project_root_skips_other_projects_and_falls_back_to_cwd(tmp_path, monkeypatch):
    other = tmp_path / "other"
    (other / "pkg").mkdir(parents=True)
    (other / "pyproject.toml").write_text('[project]\nname = "something-else"\n', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert find_project_root(other / "pkg" / "__init__.py") == tmp_path
