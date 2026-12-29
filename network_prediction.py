"""Reproducible five-second mobile network mode forecast."""
from pathlib import Path
from zipfile import ZipFile
import hashlib

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ARCHIVE = "5G-production-dataset.zip"
SOURCE_SHA256 = "abc729d696b5e0ba34a9c6ed35a851f2868d2b5071be5efb8a49691c23bb1a9b"
FEATURES = ["RSRP", "RSRQ", "Speed", "DL_bitrate"]
TARGET = "non5g_in_5s"
MODES = {"5G", "LTE", "HSPA+", "HSDPA", "HSUPA", "UMTS", "2G", "3G", "4G", "GSM", "EDGE"}
CUTOFFS = np.arange(2, 41) / 40  # 0.05, 0.075, ..., 1.00


def locate_archive():
    for path in (Path(ARCHIVE), Path.home() / "Downloads" / ARCHIVE, Path("/content") / ARCHIVE):
        if path.is_file():
            return path
    raise FileNotFoundError(f"Place {ARCHIVE} beside the notebook or upload it to /content in Colab.")


def clean_trace(rows):
    """Deduplicate within a single recording using the final row at each second."""
    data = rows[["Timestamp", "NetworkMode", *FEATURES]].copy()
    data["time"] = pd.to_datetime(data.pop("Timestamp"), format="%Y.%m.%d_%H.%M.%S", errors="raise")
    if data["time"].isna().any():
        raise ValueError("A measurement is missing its timestamp.")
    mode = data["NetworkMode"].astype("string").str.strip().str.upper()
    data["NetworkMode"] = mode.where(mode.isin(MODES))
    for feature in FEATURES:
        data[feature] = pd.to_numeric(data[feature], errors="coerce").replace([np.inf, -np.inf], np.nan)
    conflicts = int((data.groupby("time")["NetworkMode"].nunique() > 1).sum())
    trace = data.drop_duplicates("time", keep="last").set_index("time").sort_index()
    return trace, {"raw_rows": len(data), "duplicates_removed": len(data)-len(trace),
                   "conflicting_seconds": conflicts}


def make_examples(trace):
    """Pair a 5G reading with its known network mode exactly five seconds later."""
    if not isinstance(trace.index, pd.DatetimeIndex) or not trace.index.is_unique:
        raise ValueError("Expected unique datetime readings for one drive.")
    future = trace["NetworkMode"].shift(freq=-pd.Timedelta(seconds=5)).reindex(trace.index)
    keep = trace["NetworkMode"].eq("5G").fillna(False) & future.isin(MODES)
    examples = trace.loc[keep, FEATURES].copy()
    examples[TARGET] = future.loc[keep].ne("5G").astype(int)
    return examples


def load_examples(path):
    """Read only the original UCC archive's download/driving traces."""
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected archive checksum. Download the original UCC archive linked in README.md.")
    frames, audit = {}, []
    with ZipFile(path) as archive:
        files = sorted(n for n in archive.namelist()
                       if n.startswith("5G-production-dataset/Download/Driving/") and n.endswith(".csv"))
        if len(files) != 16:
            raise ValueError("Expected the 16 original download-driving recordings.")
        for name in files:
            with archive.open(name) as stream:
                raw = pd.read_csv(stream, usecols=["Timestamp", "NetworkMode", *FEATURES], na_values=["-"])
            trace, stats = clean_trace(raw)
            drive = Path(name).stem
            frames[drive] = make_examples(trace)
            audit.append({"drive": drive, **stats, "eligible": len(frames[drive])})
    examples = pd.concat(frames, names=["drive", "time"])
    return examples, pd.DataFrame(audit).set_index("drive")


def split_drives(examples, names):
    """Split the fixed 16-drive archive chronologically, never by random rows."""
    names = sorted(names)
    if len(set(names)) != 16 or len(names) != 16:
        raise ValueError("Expected 16 distinct source drives.")
    groups = [names[:9], names[9:11], names[11:]]
    frames = tuple(examples.loc[examples.index.get_level_values("drive").isin(g)].copy() for g in groups)
    if sum(map(len, frames)) != len(examples) or any(f.empty for f in frames):
        raise ValueError("Unexpected split size or unknown recording.")
    for earlier, later in zip(frames, frames[1:]):
        if earlier.index.get_level_values("time").max() >= later.index.get_level_values("time").min():
            raise ValueError("Time overlap across chronological splits.")
    return frames


def fit_model(training):
    """Fit the preprocessing and logistic regression only on training drives."""
    if set(training[TARGET].unique()) != {0, 1}:
        raise ValueError("Training requires both outcome classes.")
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
    model.fit(training[FEATURES], training[TARGET])
    return model


def model_scores(model, examples):
    """Class-balanced model scores rank risk but are not calibrated probabilities."""
    return model.predict_proba(examples[FEATURES])[:, 1]


def signal_warning(examples):
    return examples["RSRP"].le(-95).fillna(False).to_numpy(dtype=bool)


def score_warnings(actual, warnings):
    """Count alert outcomes at individual eligible timestamps."""
    actual, warnings = np.asarray(actual), np.asarray(warnings)
    if actual.ndim != 1 or warnings.ndim != 1 or actual.shape != warnings.shape or actual.size == 0:
        raise ValueError("Expected non-empty and aligned one-dimensional outcomes.")
    if not np.isin(actual, [0, 1]).all() or not np.isin(warnings, [0, 1]).all():
        raise ValueError("Outcome and warning flags must be binary.")
    a, w = actual.astype(bool), warnings.astype(bool)
    hits = int((a & w).sum())
    false = int((~a & w).sum())
    missed = int((a & ~w).sum())
    return {"hits": hits, "false_alarms": false, "missed": missed,
            "true_negatives": int((~a & ~w).sum()),
            "accuracy_pct": 100 * float((a == w).mean()),
            "precision_pct": 100 * hits / int(w.sum()) if w.any() else np.nan,
            "recall_pct": 100 * hits / int(a.sum()) if a.any() else np.nan}


def select_cutoff(validation, scores):
    """Choose highest validation hits at or below the signal-rule false-alarm budget."""
    scores = np.asarray(scores)
    if scores.shape != (len(validation),) or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Expected one finite score between zero and one per validation point.")
    budget = score_warnings(validation[TARGET], signal_warning(validation))["false_alarms"]
    rows = []
    for cutoff in CUTOFFS:
        metrics = score_warnings(validation[TARGET], scores > cutoff)
        rows.append({"cutoff": float(cutoff), **metrics})
    table = pd.DataFrame(rows)
    allowed = table[table["false_alarms"].le(budget)]
    # At cutoff 1, no warnings are possible, so a valid choice always exists.
    best = allowed.sort_values(["hits", "false_alarms", "cutoff"], ascending=[False, True, False]).iloc[0]
    return float(best["cutoff"]), budget, table


def evaluate(examples, scores, cutoff):
    """Score all methods on the same points with the fixed cutoff."""
    flags = {"No alerts": np.zeros(len(examples), dtype=bool),
             "Signal rule": signal_warning(examples),
             "Logistic model": np.asarray(scores) > cutoff}
    table = pd.DataFrame({name: score_warnings(examples[TARGET], warn)
                          for name, warn in flags.items()}).T
    return table, flags


def split_summary(training, validation, test):
    return pd.DataFrame([
        {"subset": name, "drives_with_points": frame.index.get_level_values("drive").nunique(),
         "points": len(frame), "positive_points": int(frame[TARGET].sum())}
        for name, frame in zip(["Training", "Validation", "Test"], [training, validation, test])
    ]).set_index("subset")


def joint_warning(frame, power, quality):
    """Warn when both reported signal power and quality are low."""
    weak = frame["RSRP"].le(power)
    poor = frame["RSRQ"].le(quality)
    return (weak & poor).fillna(False).to_numpy(dtype=bool)


def select_policies(validation, scores):
    """Use only validation outcomes to select all three alert policies."""
    cutoff, budget, curve = select_cutoff(validation, scores)
    grid = []
    for power in range(-110, -69, 5):
        for quality in range(-20, -7, 2):
            flags = joint_warning(validation, power, quality)
            grid.append({"power": power, "quality": quality,
                         **score_warnings(validation[TARGET], flags)})
    grid = pd.DataFrame(grid)
    feasible = grid.loc[grid.false_alarms <= budget]
    if feasible.empty:
        raise ValueError("No combined rule meets the validation budget.")
    best = feasible.sort_values(["hits", "false_alarms", "power", "quality"],
                                ascending=[False, True, True, True]).iloc[0]
    hits = int(curve.loc[curve.cutoff.eq(cutoff), "hits"].iloc[0])
    # Retain at least 90% of the original validation hits, rounded up.
    minimum = (9 * hits + 9) // 10
    options = curve.loc[(curve.cutoff >= cutoff) & (curve.hits >= minimum)]
    strict = options.sort_values(["false_alarms", "hits", "cutoff"],
                                 ascending=[True, False, False]).iloc[0]
    policy = dict(power=int(best.power), quality=int(best.quality),
                  cutoff=cutoff, strict=float(strict.cutoff), min_hits=minimum,
                  budget=int(budget))
    return policy, curve, grid


def compare_policies(frame, scores, policy):
    _, flags = evaluate(frame, scores, policy["cutoff"])
    flags["Joint rule"] = joint_warning(frame, policy["power"], policy["quality"])
    flags["Stricter model"] = np.asarray(scores) > policy["strict"]
    metrics = pd.DataFrame.from_dict(
        {name: score_warnings(frame[TARGET], warn) for name, warn in flags.items()},
        orient="index")
    return metrics, flags
