"""Assessment 2 - local hold-out evaluation and error analysis (member C).

Run from the repository root on Windows, macOS or Linux:

    python scripts/ass2_evaluate.py

The script evaluates the FIXED procedure recorded in config/assessment2.json:

1. Refit the final model recorded in config/assessment2.json (standalone
   logistic regression since 2026-11-30) on all inspections up to the end of
   the validation year in config/assessment1.json (2025-12-31). The model is
   retrained from the saved raw snapshot with its locked settings and random
   seed rather than loaded, so the result reproduces on any operating system.
2. Score the reserved local test period from config/assessment1.json
   (2026-01-01 to 2026-09-30) once. Every test row uses history from before
   2026-01-01, and the threshold locked on 2025 data is applied unchanged.
   2026 labels are used only to score this frozen procedure, never to tune it.
3. Write the tables and figure below to reports/assessment2/ (or --output).

    local_test_metrics.csv          Macro-F1, per-class precision/recall/F1,
                                    confusion counts, ROC-AUC and 95% intervals
                                    from an establishment-level bootstrap
    local_test_class_report.csv     the per-class table required by the brief
    local_test_baselines.csv        simple reference rules on the same rows
    error_analysis_groups.csv       metrics by known/unseen establishment,
                                    inspection type, risk, facility type and
                                    month; groups with n < 30 are pooled
    reinspection_diagnostic.csv     how frozen history affects re-inspections
    local_test_deciles.csv          Fail rate by predicted-risk decile
    local_test_threshold_check.csv  post-hoc threshold sweep (interpretation only)
    local_test_predictions.csv.gz   one row per scored inspection
    figures/local_test_confusion_matrix.png

The notebook notebooks/02_assessment2_final.ipynb imports the same functions.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from ass1_utils import clean_history, load_snapshot  # noqa: E402
from ass2_experiments import score  # noqa: E402
from ass2_final import (  # noqa: E402
    enrich_history, fit_candidate, load_model_config, predict_candidate,
)

# Only these pre-visit fields are passed to the model; labels, Results and
# Violations of the inspection being predicted never are.
PRE_VISIT_COLUMNS = [
    "inspection_id", "inspection_date", "dba_name", "license_number", "address",
    "city", "state", "zip", "facility_type", "risk", "inspection_type",
    "latitude", "longitude",
]
REINSPECTIONS = ("CANVASS RE-INSPECTION", "COMPLAINT RE-INSPECTION", "LICENSE RE-INSPECTION")
COMPLAINT_DRIVEN = ("COMPLAINT", "SUSPECTED FOOD POISONING")
GROUP_FIELDS = ("establishment", "inspection_type", "risk", "facility_type", "month")
GROUP_COLUMNS = [
    "n", "fails", "fail_rate", "flag_rate", "mean_probability", "precision_1",
    "recall_1", "f1_1", "macro_f1", "roc_auc", "tp", "fp", "fn", "tn",
]
MIN_GROUP_SIZE = 30
BOOTSTRAP_REPLICATES = 1000
CSV = {"index": False, "lineterminator": "\n"}   # identical bytes on every OS
GZIP = {"method": "gzip", "mtime": 0}            # reproducible .gz files

# Chart tokens: validated categorical slots, a one-hue sequential ramp, neutral ink.
INK, INK_2, MUTED, GRID, AXIS, SURFACE = (
    "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff")
BLUE, ORANGE = "#2a78d6", "#eb6834"
BLUE_RAMP = ("#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b")


# --------------------------------------------------------------------------- data
def read_json(path) -> dict:
    """Read a UTF-8 JSON file (explicit encoding: Windows defaults differ)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def display_path(path, root=ROOT) -> str:
    """Path relative to the repository root, with forward slashes on every OS."""
    path = Path(path).resolve()
    try:
        return path.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return str(path)


def load_data(root=ROOT) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (history, raw) from the saved snapshot after its SHA-256 check.

    history has one cleaned row per inspection with its label (Fail=1, Pass and
    Pass w/ Conditions=0, otherwise missing), establishment key and violation
    count; raw keeps the portal columns needed for earlier violation narratives.
    """
    raw, _, _ = load_snapshot(Path(root))
    cleaned, _ = clean_history(raw)
    return enrich_history(raw, cleaned), raw


def score_period(fitted, rows, history, raw, batch_start, threshold) -> pd.DataFrame:
    """Predict one batch with history frozen at batch_start, then attach labels.

    Only PRE_VISIT_COLUMNS reach the model. Labels are joined afterwards by
    Inspection ID and used for scoring only; unlabelled visits are dropped.
    """
    scored = predict_candidate(fitted, rows[PRE_VISIT_COLUMNS], raw, batch_start)
    info = history.set_index("inspection_id")
    scored["label"] = scored.inspection_id.map(info["label"])
    scored = scored.loc[scored["label"].notna()].copy()
    scored["label"] = scored["label"].astype(int)
    for column in ("inspection_type", "facility_type", "risk"):
        scored[column] = scored.inspection_id.map(info[column])
    scored["pred"] = (scored.probability >= threshold).astype(int)
    scored["establishment"] = np.where(scored.known_establishment, "known", "unseen")
    scored["month"] = pd.to_datetime(scored.inspection_date).dt.strftime("%Y-%m")
    return scored.reset_index(drop=True)


# ------------------------------------------------------------------------ metrics
def confusion_counts(y, pred) -> tuple[int, int, int, int]:
    """Return (tn, fp, fn, tp) for labels [0, 1]."""
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    return (int(((y == 0) & (pred == 0)).sum()), int(((y == 0) & (pred == 1)).sum()),
            int(((y == 1) & (pred == 0)).sum()), int(((y == 1) & (pred == 1)).sum()))


def metrics_from_counts(tn, fp, fn, tp) -> dict:
    """Metrics from (possibly weighted) confusion counts.

    F1 follows the leaderboard rule f1_score(..., zero_division=0). Precision
    and recall are NaN (undefined) when their denominator is zero.
    """
    def ratio(numerator, denominator):
        return float(numerator / denominator) if denominator > 0 else np.nan

    f1_0 = ratio(2 * tn, 2 * tn + fn + fp)
    f1_1 = ratio(2 * tp, 2 * tp + fp + fn)
    f1_0, f1_1 = (0.0 if np.isnan(value) else value for value in (f1_0, f1_1))
    n = tn + fp + fn + tp
    return {
        "n": n, "fail_rate": ratio(tp + fn, n), "flag_rate": ratio(tp + fp, n),
        "precision_0": ratio(tn, tn + fn), "recall_0": ratio(tn, tn + fp), "f1_0": f1_0,
        "precision_1": ratio(tp, tp + fp), "recall_1": ratio(tp, tp + fn), "f1_1": f1_1,
        "macro_f1": (f1_0 + f1_1) / 2, "accuracy": ratio(tn + tp, n),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def group_metrics(part: pd.DataFrame) -> dict:
    """Metrics for one subgroup of scored rows (needs label, probability, pred)."""
    y, probability = part["label"].to_numpy(), part.probability.to_numpy()
    row = metrics_from_counts(*confusion_counts(y, part.pred))
    row["fails"] = row["tp"] + row["fn"]
    row["mean_probability"] = float(probability.mean())
    row["roc_auc"] = float(roc_auc_score(y, probability)) if 0 < y.sum() < len(y) else np.nan
    return row


def metrics_by(scored: pd.DataFrame, by) -> pd.DataFrame:
    """One row of GROUP_COLUMNS per value of `by` (a column name or a list)."""
    by = [by] if isinstance(by, str) else list(by)
    rows = []
    for key, part in scored.groupby(by, sort=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), **group_metrics(part)})
    return pd.DataFrame(rows)[by + GROUP_COLUMNS]


def group_table(scored, fields=GROUP_FIELDS, min_n=MIN_GROUP_SIZE) -> pd.DataFrame:
    """Subgroup metrics for several fields; groups smaller than min_n are pooled."""
    tables = []
    for name in fields:
        values = scored[name].astype(str)
        sizes = values.value_counts()
        small = sizes.index[sizes < min_n]
        other = f"Other ({len(small)} groups with n < {min_n})"
        table = metrics_by(scored.assign(group=values.where(~values.isin(small), other)), "group")
        if name == "month":
            table = table.sort_values("group")
        else:
            table = table.assign(_pooled=table.group.eq(other)).sort_values(
                ["_pooled", "n"], ascending=[True, False]).drop(columns="_pooled")
        tables.append(table.assign(group_field=name))
    return pd.concat(tables, ignore_index=True)[["group_field", "group", *GROUP_COLUMNS]]


def class_report(metrics: dict) -> pd.DataFrame:
    """Precision, recall, F1 and support per class plus the macro average."""
    rows = [
        {"class": "0", "meaning": "non-Fail (Pass, Pass w/ Conditions)", "precision": metrics["precision_0"],
         "recall": metrics["recall_0"], "f1": metrics["f1_0"], "support": metrics["support_0"]},
        {"class": "1", "meaning": "Fail", "precision": metrics["precision_1"],
         "recall": metrics["recall_1"], "f1": metrics["f1_1"], "support": metrics["support_1"]},
    ]
    table = pd.DataFrame(rows)
    macro = {"class": "macro avg", "meaning": "unweighted mean of both classes (leaderboard score)",
             "precision": table.precision.mean(), "recall": table.recall.mean(),
             "f1": metrics["macro_f1"], "support": metrics["n"]}
    return pd.concat([table, pd.DataFrame([macro])], ignore_index=True)


def baseline_table(scored: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Score simple, untuned reference rules on exactly the same rows."""
    y = scored["label"].to_numpy()
    complaint = scored.inspection_type.isin(COMPLAINT_DRIVEN).to_numpy(dtype=int)
    rows = [
        {"rule": "Always predict non-Fail", "definition": "majority class for every row",
         **metrics_from_counts(*confusion_counts(y, np.zeros(len(y), dtype=int)))},
        {"rule": "Flag complaint-driven visits", "definition": "COMPLAINT or SUSPECTED FOOD POISONING -> Fail",
         **metrics_from_counts(*confusion_counts(y, complaint))},
    ]
    q, fails = scored.pred.mean(), y.sum()
    passes = len(y) - fails
    rows.append({"rule": "Random flags at the model's rate",
                 "definition": f"expected counts when {q:.1%} of rows are flagged at random",
                 **metrics_from_counts(passes * (1 - q), passes * q, fails * (1 - q), fails * q)})
    rows.append({"rule": "Locked model", "definition": f"{model_label()} probability >= {threshold:.2f}",
                 **metrics_from_counts(*confusion_counts(y, scored.pred))})
    columns = ["rule", "definition", "macro_f1", "f1_0", "f1_1", "precision_1", "recall_1",
               "flag_rate", "accuracy"]
    return pd.DataFrame(rows)[columns]


def cluster_bootstrap(scored, replicates=BOOTSTRAP_REPLICATES, seed=1001) -> dict:
    """95% percentile intervals that resample whole establishments.

    Inspections of the same establishment are not independent, so whole
    establishments are drawn with replacement. Confusion counts are summed per
    establishment once, so every replicate is a weighted sum of those counts.
    """
    codes, keys = pd.factorize(scored.establishment_key)
    cell = scored["label"].to_numpy(dtype=int) * 2 + scored.pred.to_numpy(dtype=int)  # TN FP FN TP
    per_key = np.zeros((len(keys), 4))
    np.add.at(per_key, (codes, cell), 1)
    rng = np.random.default_rng(seed)
    draws = pd.DataFrame([
        metrics_from_counts(*(np.bincount(rng.integers(0, len(keys), len(keys)),
                                          minlength=len(keys)) @ per_key))
        for _ in range(replicates)])
    interval = {"bootstrap_replicates": replicates, "bootstrap_unit": "establishment",
                "establishments": len(keys)}
    for name in ("macro_f1", "f1_1", "precision_1", "recall_1"):
        low, high = draws[name].quantile([0.025, 0.975]).to_numpy()
        interval[f"{name}_ci_low"], interval[f"{name}_ci_high"] = float(low), float(high)
    return interval


def decile_table(scored: pd.DataFrame) -> pd.DataFrame:
    """Fail rate by predicted-risk decile (1 = highest-scored 10% of rows)."""
    rank = scored.probability.rank(method="first", ascending=False)
    decile = np.ceil(rank * 10 / len(scored)).astype(int).rename("risk_decile")
    table = scored.groupby(decile).agg(
        n=("label", "size"), fails=("label", "sum"), fail_rate=("label", "mean"),
        min_probability=("probability", "min"), max_probability=("probability", "max"))
    table["lift"] = table.fail_rate / scored["label"].mean()
    table["cumulative_share_inspected"] = table.n.cumsum() / table.n.sum()
    table["cumulative_share_of_fails"] = table.fails.cumsum() / table.fails.sum()
    return table.reset_index()


def threshold_grid(config: dict) -> np.ndarray:
    """The locked selection grid (0.10 to 0.80 in steps of 0.05)."""
    rule = config["threshold_selection"]
    return np.round(np.arange(rule["min"], rule["max"] + rule["step"] / 2, rule["step"]), 2)


def threshold_sweep(scored: pd.DataFrame, grid) -> pd.DataFrame:
    """Macro-F1 and Fail precision/recall at each threshold of the grid."""
    y, probability = scored["label"].to_numpy(), scored.probability.to_numpy()
    rows = [{"threshold": float(t), **metrics_from_counts(*confusion_counts(y, probability >= t))}
            for t in grid]
    return pd.DataFrame(rows)[["threshold", "macro_f1", "precision_1", "recall_1", "flag_rate"]]


def previous_visit(targets: pd.DataFrame, history: pd.DataFrame) -> pd.Series:
    """Date of each target's latest visit in `history` strictly before its own date.

    targets needs establishment_key and inspection_date; history needs key and
    inspection_date. Visits with any outcome count. Keeps the order of targets.
    """
    left = pd.DataFrame({
        "key": targets.establishment_key.astype(object).to_numpy(),
        "date": pd.to_datetime(targets.inspection_date).astype("datetime64[ns]").to_numpy(),
        "row": np.arange(len(targets)),
    }).sort_values("date", kind="stable")
    right = pd.DataFrame({
        "key": history["key"].astype(object).to_numpy(),
        "previous_visit": pd.to_datetime(history.inspection_date).astype("datetime64[ns]").to_numpy(),
    }).drop_duplicates().sort_values("previous_visit", kind="stable")
    found = pd.merge_asof(left, right, left_on="date", right_on="previous_visit", by="key",
                          direction="backward", allow_exact_matches=False)
    return pd.Series(found.sort_values("row").previous_visit.to_numpy(), index=targets.index)


def days_since_last_visit(targets: pd.DataFrame, history: pd.DataFrame) -> pd.Series:
    """Days between each target and its latest earlier visit in `history` (NaN if none)."""
    dates = pd.to_datetime(targets.inspection_date).astype("datetime64[ns]")
    return (dates - previous_visit(targets, history)).dt.days


def reinspection_diagnostic(scored, history, batch_start) -> pd.DataFrame:
    """Why re-inspections are rarely flagged when history is frozen at batch_start.

    A re-inspection is triggered by a recent visit. That visit is looked up in
    the full saved history for diagnosis only; the model itself could only see
    visits before batch_start.
    """
    start = pd.Timestamp(batch_start)
    frame = scored.copy()
    frame["previous_visit"] = previous_visit(frame, history).to_numpy()
    dates = pd.to_datetime(frame.inspection_date).astype("datetime64[ns]")
    frame["days_since_previous_visit"] = (dates - frame.previous_visit).dt.days
    frame["days_since_last_visible_visit"] = days_since_last_visit(
        frame, history.loc[history.inspection_date.lt(start)]).to_numpy()
    reinspection = frame.inspection_type.isin(REINSPECTIONS)
    parts = [(name, frame.loc[frame.inspection_type.eq(name)]) for name in REINSPECTIONS]
    parts += [("All re-inspections", frame.loc[reinspection]),
              ("All other inspection types", frame.loc[~reinspection])]
    rows = []
    for name, part in parts:
        y, probability = part["label"].to_numpy(), part.probability.to_numpy()
        rows.append({
            "group": name, "n": len(part), "fail_rate": y.mean(), "flagged": int(part.pred.sum()),
            "flag_rate": part.pred.mean(), "max_probability": probability.max(),
            "roc_auc": roc_auc_score(y, probability) if 0 < y.sum() < len(y) else np.nan,
            "share_previous_visit_after_freeze": part.previous_visit.ge(start).mean(),
            "median_days_since_previous_visit": part.days_since_previous_visit.median(),
            "median_days_since_last_visible_visit": part.days_since_last_visible_visit.median(),
        })
    return pd.DataFrame(rows)


def expected_under_mix(scored: pd.DataFrame, mix: pd.Series) -> dict:
    """Re-weight local-test rows so that inspection types follow `mix` (shares).

    A rough what-if for another population: it assumes that behaviour within
    each inspection type carries over unchanged.
    """
    local = scored.inspection_type.value_counts(normalize=True)
    target = mix.reindex(local.index).fillna(0)
    weight = scored.inspection_type.map(target / local).to_numpy()
    y, pred = scored["label"].to_numpy(), scored.pred.to_numpy()
    counts = [weight[(y == a) & (pred == b)].sum() for a, b in ((0, 0), (0, 1), (1, 0), (1, 1))]
    result = metrics_from_counts(*counts)
    result["mix_coverage"] = float(target.sum())
    return result


# ------------------------------------------------------------------- evaluation
def ensure_locked(config: dict) -> None:
    """Refuse to score or predict unless the decision threshold has been locked."""
    if config.get("threshold_selection", {}).get("status") != "completed" or "final_threshold" not in config:
        raise ValueError("config/assessment2.json has no locked threshold; refusing to continue.")


def model_label(config=None) -> str:
    """Short name of the final model recorded in the configuration."""
    config = config or load_model_config()
    if config.get("model_kind") == "lr":
        return "logistic regression"
    return " + ".join(config["models"]) + " blend"


@dataclass
class Evaluation:
    """Everything the notebook needs from one local-test run."""
    threshold: float
    metrics: dict
    class_report: pd.DataFrame
    baselines: pd.DataFrame
    groups: pd.DataFrame
    reinspection: pd.DataFrame
    deciles: pd.DataFrame
    threshold_check: pd.DataFrame
    scored: pd.DataFrame
    training_log: pd.DataFrame
    files: list = field(default_factory=list)


def evaluate_local_test(root=ROOT, output=None, *, history=None, raw=None) -> Evaluation:
    """Refit the locked procedure, score the local test once and save the outputs.

    history and raw can be passed in (from load_data) to avoid reloading them.
    """
    root = Path(root).resolve()
    output = Path(output).resolve() if output else root / "reports" / "assessment2"
    config = load_model_config()
    ensure_locked(config)
    split = read_json(root / "config" / "assessment1.json")
    threshold = float(config["final_threshold"])
    if history is None or raw is None:
        history, raw = load_data(root)

    # Train only on inspections before the local test (2016 to 2025), whatever
    # refit_end the final all-history refit has since written to the config.
    train_end = split["validation_end"]
    start, end = split["local_test_start"], split["local_test_end"]
    if pd.Timestamp(train_end) >= pd.Timestamp(start):
        raise ValueError("The local-test model must be trained before the local test starts.")
    fitted = fit_candidate(history, raw, train_end, config=config)
    rows = history.loc[history.inspection_date.between(start, end)]
    scored = score_period(fitted, rows, history, raw, start, threshold)
    training_log = pd.DataFrame(fitted["training_log"])
    del fitted

    official = score(scored["label"].to_numpy(), scored.probability.to_numpy(), threshold)
    metrics = {key: value.item() if isinstance(value, np.generic) else value
               for key, value in official.items()}
    metrics.update(cluster_bootstrap(scored, seed=config["random_seed"]))
    metrics.update(model=model_label(config), train_end=train_end, test_start=start, test_end=end,
                   known_share=float(scored.known_establishment.mean()))

    result = Evaluation(
        threshold=threshold, metrics=metrics, class_report=class_report(metrics),
        baselines=baseline_table(scored, threshold), groups=group_table(scored),
        reinspection=reinspection_diagnostic(scored, history, start),
        deciles=decile_table(scored), threshold_check=threshold_sweep(scored, threshold_grid(config)),
        scored=scored, training_log=training_log)
    result.files = write_outputs(result, output)
    return result


def write_outputs(result: Evaluation, output: Path) -> list[Path]:
    """Save every table and the confusion-matrix figure; return the file paths."""
    (output / "figures").mkdir(parents=True, exist_ok=True)
    tables = {
        "local_test_metrics.csv": pd.DataFrame([result.metrics]),
        "local_test_class_report.csv": result.class_report,
        "local_test_baselines.csv": result.baselines,
        "error_analysis_groups.csv": result.groups,
        "reinspection_diagnostic.csv": result.reinspection,
        "local_test_deciles.csv": result.deciles,
        "local_test_threshold_check.csv": result.threshold_check,
    }
    files = []
    for name, table in tables.items():
        table.to_csv(output / name, **CSV)
        files.append(output / name)
    columns = ["inspection_id", "inspection_date", "establishment_key", "known_establishment",
               "inspection_type", "facility_type", "risk", "history_before", "probability",
               "pred", "label"]
    path = output / "local_test_predictions.csv.gz"
    result.scored[columns].to_csv(path, compression=GZIP, **CSV)
    files.append(path)
    figure = output / "figures" / "local_test_confusion_matrix.png"
    save_confusion_matrix(result.metrics, figure)
    files.append(figure)
    return files


def recheck_threshold(history, raw, root=ROOT) -> tuple[float, pd.DataFrame]:
    """Repeat the 2025 threshold selection without changing any saved file.

    Trains through 2024, predicts 2025 with history frozen at 2025-01-01 and
    returns the grid threshold with the highest Macro-F1 (lowest on ties).
    """
    config = load_model_config()
    split = read_json(Path(root) / "config" / "assessment1.json")
    fitted = fit_candidate(history, raw, split["train_end"], config=config)
    rows = history.loc[history.inspection_date.between(split["validation_start"], split["validation_end"])]
    scored = score_period(fitted, rows, history, raw, split["validation_start"],
                          float(config["final_threshold"]))
    sweep = threshold_sweep(scored, threshold_grid(config))
    return float(sweep.threshold.iloc[int(sweep.macro_f1.to_numpy().argmax())]), sweep


# ---------------------------------------------------------------------- figures
def _axes(ax, grid="y"):
    """Recessive axes: hairline grid, no top/right spines, muted ticks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, length=0, labelsize=9)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def draw_confusion_matrix(ax, metrics: dict):
    """Counts and row shares; colour encodes the share of each actual class."""
    from matplotlib.colors import LinearSegmentedColormap

    cells = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]], dtype=float)
    share = cells / cells.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap=LinearSegmentedColormap.from_list("blues", BLUE_RAMP), vmin=0, vmax=1)
    names = [["True negative", "False positive\n(unneeded priority visit)"],
             ["False negative\n(missed Fail)", "True positive"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cells[i, j]:,.0f}\n{share[i, j]:.1%} of actual class\n{names[i][j]}",
                    ha="center", va="center", fontsize=9, linespacing=1.35,
                    color=SURFACE if share[i, j] >= 0.5 else INK)
    ax.axhline(0.5, color=SURFACE, linewidth=3)
    ax.axvline(0.5, color=SURFACE, linewidth=3)
    ax.set_xticks([0, 1], ["Predicted non-Fail (0)", "Predicted Fail (1)"])
    ax.set_yticks([0, 1], ["Actual\nnon-Fail (0)", "Actual\nFail (1)"])
    ax.tick_params(length=0, colors=INK_2, labelsize=9.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    tp, fn = int(metrics["tp"]), int(metrics["fn"])
    ax.set_title(f"{tp:,} of {tp + fn:,} failures caught at threshold {metrics['threshold']:.2f}",
                 loc="left", color=INK, fontsize=11)


def save_confusion_matrix(metrics: dict, path):
    """Write the confusion matrix PNG without pyplot (the notebook backend is untouched)."""
    from matplotlib.figure import Figure

    figure = Figure(figsize=(6.4, 4.8), layout="constrained", facecolor=SURFACE)
    draw_confusion_matrix(figure.add_subplot(), metrics)
    figure.savefig(path, dpi=160, facecolor=SURFACE)


def draw_threshold_curves(ax, selection: pd.DataFrame, check: pd.DataFrame, locked: float):
    """2025 selection curve (B's saved table) against the post-hoc 2026 curve."""
    if "macro_f1" not in selection:
        selection = selection.rename(columns={"calibration_macro_f1": "macro_f1"})
    series = [(selection, BLUE, "2025 validation (used to choose)"),
              (check, ORANGE, "2026 local test (checked afterwards)")]
    for frame, color, label in series:
        ax.plot(frame.threshold, frame.macro_f1, color=color, linewidth=2, marker="o", markersize=5.5,
                markeredgecolor=SURFACE, markeredgewidth=1.2, label=label, zorder=3)
    top = max(selection.macro_f1.max(), check.macro_f1.max())
    bottom = min(selection.macro_f1.min(), check.macro_f1.min())
    ax.axvline(locked, color=MUTED, linewidth=1, zorder=1)
    ax.annotate(f"locked threshold {locked:.2f}", xy=(locked, top), xytext=(6, 4),
                textcoords="offset points", color=INK_2, fontsize=9)
    best = float(check.threshold.iloc[int(check.macro_f1.to_numpy().argmax())])
    title = ("The threshold chosen on 2025 is also the best one for 2026" if np.isclose(best, locked)
             else f"Best 2026 threshold {best:.2f} differs from the locked {locked:.2f}")
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel("Decision threshold on the predicted Fail probability")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(np.floor((bottom - 0.02) * 20) / 20, top + 0.04)
    _axes(ax, grid="y")
    ax.legend(frameon=False, loc="lower center", fontsize=9)


def draw_deciles(ax, deciles: pd.DataFrame, base_rate: float):
    """Actual Fail rate in each predicted-risk decile."""
    from matplotlib.ticker import PercentFormatter

    x = deciles.risk_decile.to_numpy()
    ax.bar(x, deciles.fail_rate, width=0.62, color=BLUE, zorder=2)
    ax.axhline(base_rate, color=INK_2, linewidth=1, zorder=3)
    ax.annotate(f"overall Fail rate {base_rate:.1%}", xy=(x.max() + 0.45, base_rate), xytext=(0, 4),
                textcoords="offset points", ha="right", va="bottom", color=INK_2, fontsize=9)
    for index in (0, len(x) - 1):
        value = deciles.fail_rate.iloc[index]
        ax.annotate(f"{value:.1%}", xy=(x[index], value), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", color=INK, fontsize=9)
    ax.set_xticks(x, [str(value) for value in x])
    ax.set_xlabel("Predicted-risk decile (1 = highest-scored 10% of inspections)")
    ax.set_ylabel("Actual Fail rate")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    lift = deciles.fail_rate.iloc[0] / base_rate
    ax.set_title(f"The highest-scored 10% fail {lift:.1f} times as often as average",
                 loc="left", color=INK, fontsize=11)
    _axes(ax, grid="y")


def draw_type_rates(ax, table: pd.DataFrame):
    """Actual Fail rate against the share flagged, one row per inspection type."""
    from matplotlib.ticker import PercentFormatter

    table = table.reset_index(drop=True)
    y = np.arange(len(table))[::-1]
    low = table[["fail_rate", "flag_rate"]].min(axis=1)
    high = table[["fail_rate", "flag_rate"]].max(axis=1)
    ax.hlines(y, low, high, color=AXIS, linewidth=1.5, zorder=1)
    ax.scatter(table.fail_rate, y, s=64, color=ORANGE, edgecolors=SURFACE, linewidths=1.5,
               zorder=3, label="Actual Fail rate")
    ax.scatter(table.flag_rate, y, s=64, color=BLUE, edgecolors=SURFACE, linewidths=1.5,
               zorder=3, label="Share flagged as Fail by the model")
    for position, row in zip(y, table.itertuples()):
        if row.flag_rate < 0.01:
            flagged = int(row.tp + row.fp)
            note = f"none of {int(row.n):,} flagged" if flagged == 0 else f"only {flagged} of {int(row.n):,} flagged"
            ax.annotate(note,
                        xy=(row.fail_rate, position), xytext=(9, 0), textcoords="offset points",
                        va="center", color=INK_2, fontsize=8.5)
    ax.set_yticks(y, [f"{row.group.title()}  (n={int(row.n):,})" for row in table.itertuples()])
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlim(-0.02, max(0.75, high.max() + 0.05))
    ax.set_xlabel("Share of inspections")
    ax.set_title("Complaint visits are over-flagged; re-inspections are almost never flagged",
                 loc="left", color=INK, fontsize=11)
    _axes(ax, grid="x")
    ax.legend(frameon=False, loc="lower right", fontsize=9)


def draw_ladder(ax, labels, values, highlight=-1, muted=()):
    """Development Macro-F1 for each step; the final model (index `highlight`) is orange
    and alternatives that were not selected (indices in `muted`) are grey."""
    y = np.arange(len(values))[::-1]
    colors = [BLUE] * len(values)
    for index in muted:
        colors[index] = MUTED
    colors[highlight] = ORANGE
    ax.scatter(values, y, s=70, color=colors, edgecolors=SURFACE, linewidths=1.5, zorder=3)
    for position, value in zip(y, values):
        ax.annotate(f"{value:.3f}", xy=(value, position), xytext=(9, 0), textcoords="offset points",
                    va="center", color=INK_2, fontsize=9)
    ax.set_yticks(y, labels)
    ax.set_xlim(0.40, 0.65)
    ax.set_xlabel("Mean Macro-F1 on 2023 and 2024 (threshold chosen on 2022)")
    ax.set_title("Visit fields give the biggest gain; history and text add smaller steps",
                 loc="left", color=INK, fontsize=11)
    _axes(ax, grid="x")


# -------------------------------------------------------------------------- CLI
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="repository root (default: the folder above scripts/)")
    parser.add_argument("--output", type=Path, default=Path("reports/assessment2"),
                        help="output folder, relative to --root unless absolute")
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    result = evaluate_local_test(root, output)

    m = result.metrics
    print(f"\nLocal test {m['test_start']} to {m['test_end']}: n = {m['n']:,}, "
          f"locked threshold {result.threshold:.2f}")
    print(f"  Macro-F1 {m['macro_f1']:.4f}  (95% CI {m['macro_f1_ci_low']:.4f}-{m['macro_f1_ci_high']:.4f}, "
          f"establishment bootstrap)")
    print(f"  non-Fail: precision {m['precision_0']:.4f}  recall {m['recall_0']:.4f}  "
          f"F1 {m['f1_0']:.4f}  n={m['support_0']:,}")
    print(f"  Fail    : precision {m['precision_1']:.4f}  recall {m['recall_1']:.4f}  "
          f"F1 {m['f1_1']:.4f}  n={m['support_1']:,}")
    print(f"  confusion [[TN, FP], [FN, TP]] = [[{m['tn']}, {m['fp']}], [{m['fn']}, {m['tp']}]]")
    for row in result.baselines.itertuples():
        print(f"  reference - {row.rule}: Macro-F1 {row.macro_f1:.4f}")
    print(f"Wrote {len(result.files)} files to {display_path(output, root)}")


if __name__ == "__main__":
    main()
