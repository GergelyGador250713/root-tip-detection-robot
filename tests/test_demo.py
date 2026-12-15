from PIL import Image

import math

import pytest

from root_tip_robot.demo import main, per_plant_table, run_demo


def test_demo_writes_outputs(model_file, tmp_path):
    result = run_demo(model_file, seed=20_000, out=tmp_path, size=256)
    gif = tmp_path / "demo.gif"
    assert gif.stat().st_size < 5_000_000 and (tmp_path / "summary.png").exists()
    assert Image.open(gif).n_frames >= 1 and len(result["rows"]) == 5


def test_demo_without_gif(model_file, tmp_path):
    run_demo(model_file, seed=20_001, out=tmp_path, gif=False, size=256)
    assert not (tmp_path / "demo.gif").exists() and (tmp_path / "summary.png").exists()


def test_per_plant_table_columns_line_up():
    rows = [
        {"plant": 0, "has_root": True, "found": True, "tip_error_mm": 0.12, "drop_error_mm": 0.05,
         "reached": True, "time_s": 0.61},
        {"plant": 1, "has_root": False, "found": False, "tip_error_mm": math.nan, "drop_error_mm": math.nan,
         "reached": False, "time_s": math.nan},
    ]
    lines = per_plant_table(rows)
    assert len(lines) == 3 and len({len(line) for line in lines}) == 1


def test_demo_without_a_model_file_says_so_in_one_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["demo", "--model", str(tmp_path / "none.pt"), "--out", str(tmp_path)])
    with pytest.raises(SystemExit) as stop:
        main()
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert "no model" in err and "Traceback" not in err
