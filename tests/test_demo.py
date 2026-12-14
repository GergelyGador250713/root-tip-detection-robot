from PIL import Image

from root_tip_robot.demo import run_demo


def test_demo_writes_outputs(model_file, tmp_path):
    result = run_demo(model_file, seed=20_000, out=tmp_path, size=256)
    gif = tmp_path / "demo.gif"
    assert gif.stat().st_size < 5_000_000 and (tmp_path / "summary.png").exists()
    assert Image.open(gif).n_frames >= 1 and len(result["rows"]) == 5


def test_demo_without_gif(model_file, tmp_path):
    run_demo(model_file, seed=20_001, out=tmp_path, gif=False, size=256)
    assert not (tmp_path / "demo.gif").exists() and (tmp_path / "summary.png").exists()
