import math

import numpy as np
import pytest

from root_tip_robot.coords import pixel_to_robot
import root_tip_robot.evaluate as evaluate
from root_tip_robot.evaluate import evaluate_model, main, score_plate, summarise
from root_tip_robot.pipeline import Drop, PlateRun
from root_tip_robot.synth import Plant, Plate
from root_tip_robot.tips import Tip

MM = 120.0 / 256


def plate_with(plants):
    return Plate(np.zeros((256, 256), np.uint8), np.zeros((256, 256), bool), plants, MM)


def perfect_run(plate):
    tips = [Tip(p.index, p.tip_px, p.length_px) for p in plate.plants]
    drops = [Drop(p.index, pixel_to_robot(*p.tip_px, MM), pixel_to_robot(*p.tip_px, MM)[:2], True, 1.0)
             for p in plate.plants if p.tip_px]
    return PlateRun(plate.mask, tips, drops, np.zeros((1, 3)))


PLANTS = [Plant(0, (38, 26), (120, 30), 85.0), Plant(1, (38, 77), None, 0.0), Plant(2, (38, 128), (90, 120), 55.0),
          Plant(3, (38, 179), (150, 170), 115.0), Plant(4, (38, 230), (60, 228), 25.0)]


def test_score_plate_with_perfect_run():
    plate = plate_with(PLANTS)
    rows = score_plate(plate, perfect_run(plate))
    assert len(rows) == 5 and [r["plant"] for r in rows] == [0, 1, 2, 3, 4]
    assert all(r["tip_error_mm"] == 0 and r["drop_error_mm"] == 0 and r["hit"] for r in rows if r["has_root"])
    assert not rows[1]["has_root"] and not rows[1]["found"] and math.isnan(rows[1]["tip_error_mm"])


def test_score_plate_counts_missed_and_false_tips():
    plate = plate_with(PLANTS)
    run = perfect_run(plate)
    run.tips[0] = Tip(0, None, 0.0)  # a rooted plant missed
    run.drops = run.drops[1:]
    run.tips[1] = Tip(1, (80, 77), 40.0)  # a tip found on a plant without a root
    summary = summarise(score_plate(plate, run), [1.0])
    assert summary["tip_recall"] == 0.75 and summary["false_tips"] == 1


def test_tip_error_in_mm():
    plate = plate_with(PLANTS)
    run = perfect_run(plate)
    run.tips[2] = Tip(2, (90 + 3, 120 + 4), 55.0)  # 5 px off
    row = score_plate(plate, run)[2]
    assert abs(row["tip_error_mm"] - 5 * MM) < 1e-9


def test_summarise_percentiles():
    rows = [{"has_root": True, "found": True, "hit": True, "tip_error_mm": e, "drop_error_mm": e, "reached": True,
             "time_s": 1.0} for e in (0.1, 0.2, 0.3, 0.4, 0.5)]
    s = summarise(rows, [0.8, 0.9])
    assert s["mask_f1"] == pytest.approx(0.85) and s["tip_error_median_mm"] == pytest.approx(0.3)
    assert s["drop_error_median_mm"] == pytest.approx(0.3) and s["tip_error_p90_mm"] == pytest.approx(0.46)


def test_evaluate_model_writes_rows(model_file, tmp_path):
    rows, summary = evaluate_model(model_file, seeds=[20_000, 20_001], size=256, out=tmp_path / "r.csv")
    assert len(rows) == 10 and (tmp_path / "r.csv").read_text().count("\n") == 11
    assert 0.0 <= summary["mask_f1"] <= 1.0


def test_evaluate_without_a_model_file_says_so_in_one_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["evaluate", "--model", str(tmp_path / "none.pt")])
    with pytest.raises(SystemExit) as stop:
        main()
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert "no model" in err and "Traceback" not in err


@pytest.mark.parametrize("count", [0, -1, 51])
def test_evaluate_refuses_a_count_outside_the_test_set(count, model_file, monkeypatch, capsys):
    monkeypatch.setattr(evaluate, "evaluate_model", lambda *args, **kwargs: ([], summarise([], [])))
    monkeypatch.setattr("sys.argv", ["evaluate", "--model", str(model_file), "--count", str(count)])
    with pytest.raises(SystemExit) as stop:
        main()
    assert stop.value.code == 2 and "--count" in capsys.readouterr().err
