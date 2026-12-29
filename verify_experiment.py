"""Re-run an independent end-to-end check using the original measurement archive."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import pandas as pd
from network_prediction import (TARGET, load_examples, locate_archive, split_drives,
                                fit_model, model_scores, select_policies)
from reporting import save_report


def main():
    examples, audit = load_examples(locate_archive())
    assert len(examples) == 10508 and examples[TARGET].sum() == 376
    training, validation, test = split_drives(examples, audit.index)
    assert [len(training), len(validation), len(test)] == [6973, 2127, 1408]
    model = fit_model(training)
    validation_scores = model_scores(model, validation)
    policy, table, grid = select_policies(validation, validation_scores)
    assert policy == dict(power=-80, quality=-16, cutoff=.625, strict=.65, min_hits=26, budget=304)
    with TemporaryDirectory() as folder:
        result, ap = save_report(training, validation, test, model_scores(model, test),
                                 policy, table, grid, validation_scores, folder)
        assert result.hits.astype(int).tolist() == [0, 30, 34, 17, 31]
        assert result.false_alarms.astype(int).tolist() == [0, 287, 311, 144, 267]
        assert result.missed.astype(int).tolist() == [54, 24, 20, 37, 23]
        assert len(grid) == 63
        assert len(pd.read_csv(Path(folder)/"per_drive.csv")) == 25
        val = pd.read_csv(Path(folder)/"validation_metrics.csv")
        assert val.hits.tolist() == [0,14,28,29,27]
        assert val.false_alarms.tolist() == [0,304,295,292,250]
        for fname in ("joint_grid.csv","validation_metrics.csv","dashboard.html","comparison.png","drive_replay.png","split.csv",
                      "test_metrics.csv","validation_thresholds.csv","run_summary.json","per_drive.csv"):
            assert (Path(folder)/fname).stat().st_size > 0
        pd.testing.assert_frame_equal(pd.read_csv(Path(folder)/"test_metrics.csv"),
                                      pd.read_csv("results/test_metrics.csv"))
        stored = json.loads((Path(folder)/"run_summary.json").read_text())
        assert stored["policy"] == policy and abs(stored["test_average_precision"]-ap)<1e-10
    print("Real-data regression check passed (16 source drives, 10,508 points, fixed metrics).")


if __name__ == "__main__":
    main()
