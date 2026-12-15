from root_tip_robot import PROJECT_ROOT


def test_lock_installs_no_cuda_packages():
    """On Linux, PyTorch comes from its CPU-only index: no multi-gigabyte CUDA libraries."""
    lock = (PROJECT_ROOT / "uv.lock").read_text(encoding="utf-8")
    assert 'name = "nvidia-' not in lock
