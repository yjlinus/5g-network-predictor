import numpy as np
import pandas as pd
import pytest

from network_prediction import (FEATURES, TARGET, clean_trace, make_examples, split_drives,
                                fit_model, model_scores, signal_warning, score_warnings,
                                select_cutoff, evaluate, load_examples)


def trace(seconds, modes, signal=-90):
    return pd.DataFrame({"NetworkMode": modes, "RSRP": signal, "RSRQ": -12,
                         "Speed": 30, "DL_bitrate": 5000},
                        index=pd.Timestamp("2020-01-01") + pd.to_timedelta(seconds, unit="s"))


@pytest.mark.parametrize("seconds,modes,expected", [
    ([0, 5], ["5G", "LTE"], [1]),
    ([0, 5], ["5G", "5G"], [0]),
    ([0, 1, 5, 7], ["5G", "5G", "LTE", "5G"], [1]),
    ([0, 4], ["5G", "LTE"], []),
    ([0, 6], ["5G", "LTE"], []),
    ([0, 5], ["LTE", "5G"], []),
    ([0, 5], ["5G", None], []),
    ([0, 5], ["5G", "UNKNOWN"], []),
    ([0, 5], ["5G", "HSPA+"], [1]),
    ([0, 5, 10], ["5G", "5G", "LTE"], [0, 1]),
    ([0, 2, 5], ["5G", "LTE", "5G"], [0]),
])
def test_exact_future_label(seconds, modes, expected):
    assert make_examples(trace(seconds, modes))[TARGET].tolist() == expected


def test_future_features_never_used():
    readings = trace([0, 5], ["5G", "LTE"], [-80, -110])
    examples = make_examples(readings)
    assert list(examples.columns) == [*FEATURES, TARGET]
    assert examples.iloc[0]["RSRP"] == -80 and examples.iloc[0][TARGET] == 1


def test_different_drives_cannot_share_future():
    assert make_examples(trace([0], ["5G"])).empty
    assert make_examples(trace([5], ["LTE"])).empty


def test_duplicate_time_rejected_before_labeling():
    with pytest.raises(ValueError, match="unique"):
        make_examples(trace([0, 0, 5], ["5G", "5G", "LTE"]))


def test_cleaning_last_duplicate_sort_and_missing_numeric():
    raw = trace([5, 0, 5], [" LTE ", " 5G ", "5g"], [-110, -80, -85]).reset_index()
    raw["Timestamp"] = raw.pop("index").dt.strftime("%Y.%m.%d_%H.%M.%S")
    raw["RSRQ"] = ["bad", "-", "-12"]
    cleaned, audit = clean_trace(raw)
    assert cleaned.index.is_monotonic_increasing and cleaned.index.is_unique
    assert cleaned["NetworkMode"].tolist() == ["5G", "5G"]
    assert pd.isna(cleaned.iloc[0]["RSRQ"])
    assert audit == {"raw_rows": 3, "duplicates_removed": 1, "conflicting_seconds": 1}
    assert make_examples(cleaned)[TARGET].tolist() == [0]


def test_empty_and_unknown_modes_are_not_labels():
    raw = trace([0, 5], ["5G", "  "]).reset_index()
    raw["Timestamp"] = raw.pop("index").dt.strftime("%Y.%m.%d_%H.%M.%S")
    assert make_examples(clean_trace(raw)[0]).empty


def test_chronological_split_no_drive_overlap():
    names = [f"drive_{i:02}" for i in range(16)]
    frames = {name: make_examples(trace([i*60, i*60+5], ["5G", "LTE"])) for i, name in enumerate(names)}
    all_points = pd.concat(frames, names=["drive", "time"])
    train, val, test = split_drives(all_points, names)
    assert [len(train), len(val), len(test)] == [9, 2, 5]
    assert set(train.index.get_level_values("drive")).isdisjoint(test.index.get_level_values("drive"))
    assert train.index.get_level_values("time").max() < val.index.get_level_values("time").min()
    assert val.index.get_level_values("time").max() < test.index.get_level_values("time").min()


def test_overlap_is_rejected():
    names = [f"drive_{i:02}" for i in range(16)]
    all_points = pd.concat({n: make_examples(trace([0, 5], ["5G", "LTE"])) for n in names},
                           names=["drive", "time"])
    with pytest.raises(ValueError, match="overlap"):
        split_drives(all_points, names)


def sample():
    return pd.DataFrame({"RSRP": [-70, -80, -96, -104, -90, -100],
                         "RSRQ": [-8, -9, -15, -18, np.nan, -17],
                         "Speed": [10, 20, 40, 50, 20, 50],
                         "DL_bitrate": [40000, 30000, 9000, 3000, 15000, 4000],
                         TARGET: [0, 0, 1, 1, 0, 1]})


def test_pipeline_medians_and_feature_columns():
    training = sample()
    model = fit_model(training)
    medians = model.named_steps["simpleimputer"].statistics_
    assert medians == pytest.approx(training[FEATURES].median().to_numpy())
    assert list(model.feature_names_in_) == FEATURES
    future = training.copy()
    future["RSRP"] = -120
    future[TARGET] = 1 - future[TARGET]
    original_medians = medians.copy()
    assert np.isfinite(model_scores(model, future)).all()
    assert model.named_steps["simpleimputer"].statistics_ == pytest.approx(original_medians)


def test_missing_feature_imputed_and_score_bounded():
    frame = sample()
    model = fit_model(frame)
    inputs = frame.iloc[:1].copy()
    inputs["RSRQ"] = np.nan
    assert 0 <= model_scores(model, inputs)[0] <= 1


def test_model_requires_both_classes():
    frame = sample()
    with pytest.raises(ValueError, match="both"):
        fit_model(frame[frame[TARGET].eq(1)])


def test_score_known_counts():
    result = score_warnings([1, 0, 1, 0], [1, 1, 0, 0])
    assert (result["hits"], result["false_alarms"], result["missed"], result["true_negatives"]) == (1, 1, 1, 1)
    assert result["precision_pct"] == result["recall_pct"] == result["accuracy_pct"] == 50


def test_no_alerts_precision_undefined():
    result = score_warnings([1, 0], [0, 0])
    assert np.isnan(result["precision_pct"]) and result["recall_pct"] == 0


def test_no_positives_recall_undefined():
    assert np.isnan(score_warnings([0, 0], [0, 1])["recall_pct"])


@pytest.mark.parametrize("actual,warnings", [([], []), ([1], [1, 0]), ([2], [1]), ([1], [2]), ([[1]], [[1]])])
def test_invalid_flags_rejected(actual, warnings):
    with pytest.raises(ValueError):
        score_warnings(actual, warnings)


def test_signal_rule_includes_cutoff_and_missing_is_no_warning():
    assert signal_warning(pd.DataFrame({"RSRP": [-94, -95, -96, np.nan]})).tolist() == [False, True, True, False]


def test_threshold_budget_and_deterministic_tie_break():
    val = pd.DataFrame({"RSRP": [-99, -80, -80, -99], TARGET: [0, 1, 0, 1]})
    scores = np.array([.5, .99, .2, .95])
    cutoff, budget, table = select_cutoff(val, scores)
    eligible = table[table["false_alarms"].le(budget)]
    assert budget == 1
    assert score_warnings(val[TARGET], scores > cutoff)["false_alarms"] <= budget
    assert score_warnings(val[TARGET], scores > cutoff)["hits"] == eligible["hits"].max()
    assert cutoff == pytest.approx(.925)


def test_cutoff_one_when_budget_zero_and_scores_all_one():
    val = pd.DataFrame({"RSRP": [-80, -80], TARGET: [0, 1]})
    cutoff, budget, _ = select_cutoff(val, np.array([1., 1.]))
    assert cutoff == 1 and budget == 0


@pytest.mark.parametrize("scores", [[0.5], [0.5, np.nan], [0.5, 1.2], [0.5, -0.1]])
def test_invalid_validation_scores_rejected(scores):
    val = pd.DataFrame({"RSRP": [-80, -80], TARGET: [0, 1]})
    with pytest.raises(ValueError, match="finite"):
        select_cutoff(val, scores)


def test_all_methods_scored_on_same_rows():
    frame = sample()
    scores = model_scores(fit_model(frame), frame)
    metrics, flags = evaluate(frame, scores, .5)
    assert all(len(f) == len(frame) for f in flags.values())
    assert (metrics.hits + metrics.missed == frame[TARGET].sum()).all()
    assert (metrics.false_alarms + metrics.true_negatives == (1-frame[TARGET]).sum()).all()


def test_archive_mismatch_rejected(tmp_path):
    path = tmp_path / "fake.zip"
    path.write_bytes(b"wrong file")
    with pytest.raises(ValueError, match="checksum"):
        load_examples(path)


@pytest.mark.parametrize("power,quality,expected", [
    (-80, -16, True), (-90, -18, True), (-79, -16, False),
    (-80, -15, False), (np.nan, -20, False), (-99, np.nan, False)
])
def test_joint_rule(power, quality, expected):
    from network_prediction import joint_warning
    row = pd.DataFrame({"RSRP": [power], "RSRQ": [quality]})
    assert joint_warning(row, -80, -16).tolist() == [expected]


def test_strict_policy_retention_and_minimum_false_alerts():
    from network_prediction import select_policies, compare_policies
    val = sample()
    scores = np.array([.1, .2, .5, .8, .4, .9])
    policy, curve, grid = select_policies(val, scores)
    assert len(grid) == 63
    metrics, flags = compare_policies(val, scores, policy)
    assert len(flags) == 5
    assert policy["min_hits"] == np.ceil(.9 * metrics.loc["Logistic model","hits"])
    assert metrics.loc["Stricter model","hits"] >= policy["min_hits"]
    allowed = curve[(curve.hits >= policy["min_hits"]) & (curve.cutoff >= policy["cutoff"])]
    assert metrics.loc["Stricter model","false_alarms"] == allowed.false_alarms.min()
    assert not (flags["Stricter model"] & ~flags["Logistic model"]).any()
    assert metrics.loc["Joint rule","false_alarms"] <= policy["budget"]


def test_cutoffs_equality_and_target_independence():
    from network_prediction import compare_policies
    data = sample()
    scores = np.array([.625,.65,.651,.95,.1,.2])
    policy = dict(power=-80,quality=-16,cutoff=.625,strict=.65)
    _, flags = compare_policies(data, scores, policy)
    _, flipped = compare_policies(data.assign(**{TARGET:1-data[TARGET]}), scores, policy)
    assert flags["Stricter model"][:3].tolist() == [False,False,True]
    for key in flags:
        np.testing.assert_array_equal(flags[key], flipped[key])
