"""Development experiments only: no 2025 selection or 2026 test scoring.

Run from the repository: python scripts/ass2_experiments.py
Predictions are cached by source/data/spec/version fingerprint. No network calls.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "../tmp/matplotlib"))
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (BaggingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                            confusion_matrix, f1_score, log_loss,
                            precision_recall_fscore_support, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, SplineTransformer
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from ass2_features import (BASE_CATEGORICAL_FEATURES, BASE_NUMERIC_FEATURES,
                          build_features, establishment_keys, load_history)

SEED = 1001
YEARS = [2021, 2022, 2023, 2024]
THRESHOLDS = np.round(np.arange(0.10, 0.801, 0.05), 2)


def candidates():
    specs = []
    def add(name, family, features="history", **params):
        specs.append(dict(name=name, family=family, features=features,
                          identity="license", train_start="2016-01-01", params=params))
    for name in ["nonfail", "random50", "random_prior"]:
        add(name, "dummy")
    add("lr_base", "lr", "base", C=1.0)
    add("lr_history", "lr", C=1.0)
    add("lr_history_C01", "lr", C=0.1)
    add("lr_history_C10", "lr", C=10.0)
    add("lr_balanced", "lr", C=1.0, class_weight="balanced")
    add("lr_balanced_C01", "lr", C=0.1, class_weight="balanced")
    add("lr_balanced_C10", "lr", C=10.0, class_weight="balanced")
    add("lr_spline", "lr", C=1.0, splines=True)
    add("lr_rate_interaction", "lr", "rate_interaction", C=1.0)
    add("lr_previous_interaction", "lr", "interaction", C=1.0)
    add("lr_extended", "lr", "extended", C=1.0)
    add("tree_shallow", "tree", max_depth=5, min_samples_leaf=50)
    add("tree_deeper", "tree", max_depth=10, min_samples_leaf=50)
    add("bagging", "bag", n_estimators=100, max_samples=0.8)
    add("rf_original", "rf", n_estimators=200, max_depth=12,
        min_samples_leaf=20, max_features="sqrt")
    add("rf_flexible", "rf", n_estimators=200, max_depth=None,
        min_samples_leaf=5, max_features=0.7)
    add("hgb_original", "hgb", max_iter=200, max_leaf_nodes=15,
        min_samples_leaf=30, learning_rate=0.1, l2_regularization=1.0)
    add("hgb_regularized", "hgb", max_iter=400, max_leaf_nodes=15,
        min_samples_leaf=80, learning_rate=0.05, l2_regularization=10.0)
    add("hgb_extended", "hgb", "extended", max_iter=400, max_leaf_nodes=31,
        min_samples_leaf=50, learning_rate=0.05, l2_regularization=5.0)
    add("xgb_shallow", "xgb", n_estimators=400, max_depth=3,
        learning_rate=0.05, min_child_weight=20, reg_lambda=10,
        subsample=0.8, colsample_bytree=0.8)
    add("xgb_extended", "xgb", "extended", n_estimators=400, max_depth=5,
        learning_rate=0.05, min_child_weight=30, reg_lambda=10,
        subsample=0.8, colsample_bytree=0.8)
    add("xgb_native", "xgb_native", n_estimators=300, max_depth=4,
        learning_rate=0.05, min_child_weight=30, reg_lambda=10,
        subsample=0.8, colsample_bytree=0.8)
    add("xgb_onehot_matched", "xgb", n_estimators=300, max_depth=4,
        learning_rate=0.05, min_child_weight=30, reg_lambda=10,
        subsample=0.8, colsample_bytree=0.8)
    add("lgb_regularized", "lgb", n_estimators=400, num_leaves=15,
        learning_rate=0.05, min_child_samples=80, reg_lambda=10)
    add("lgb_extended", "lgb", "extended", n_estimators=400, num_leaves=31,
        learning_rate=0.05, min_child_samples=80, reg_lambda=10)
    add("lgb_conservative", "lgb", "extended", n_estimators=150, num_leaves=7,
        learning_rate=0.03, min_child_samples=200, reg_lambda=20)
    add("cat_history", "cat", iterations=500, depth=5,
        learning_rate=0.05, l2_leaf_reg=10)
    add("cat_extended", "cat", "extended", iterations=600, depth=6,
        learning_rate=0.05, l2_leaf_reg=10)
    add("cat_shallow", "cat", "extended", iterations=300, depth=4,
        learning_rate=0.05, l2_leaf_reg=10)
    alternate = dict(specs[4], name="lr_address", identity="license_address")
    recent = dict(next(s for s in specs if s["name"] == "lgb_extended"),
                  name="lgb_recent", train_start="2020-01-01")
    specs.extend([alternate, recent])
    return specs


def extra_features(targets, history, batch_start, identity):
    """Independent strict-date lookups; labels come only from allowed history.

    All visits on the target date are excluded. For evaluation the entire year
    shares the start-date cutoff. 365-day counts use [cutoff-365d, cutoff).
    """
    target = targets.reset_index(drop=True).copy()
    source = history.copy()
    cutoff = target.inspection_date if batch_start is None else pd.Series(
        pd.Timestamp(batch_start), index=target.index)
    cutoff = cutoff.astype("datetime64[ns]")
    if batch_start is not None:
        source = source.loc[source.inspection_date.lt(batch_start)].copy()
    target["key"] = establishment_keys(target, identity)
    source["key"] = establishment_keys(source, identity)
    result = pd.DataFrame(index=target.index)
    left = pd.DataFrame({"key": target.key.astype(object), "cutoff": cutoff,
                         "row": np.arange(len(target))})

    def lookup(daily, query):
        if daily.empty:
            return pd.DataFrame(index=target.index)
        daily = daily.copy()
        daily["key"] = daily["key"].astype(object)
        daily["inspection_date"] = daily["inspection_date"].astype("datetime64[ns]")
        found = pd.merge_asof(
            query.sort_values("cutoff"), daily.sort_values("inspection_date"),
            left_on="cutoff", right_on="inspection_date", by="key",
            direction="backward", allow_exact_matches=False)
        return found.sort_values("row").reset_index(drop=True)

    for suffix, mask in [
        ("visit", pd.Series(True, index=source.index)),
        ("judgement", source.label.notna()),
        ("fail", source.label.eq(1).fillna(False))
    ]:
        daily = source.loc[mask, ["key", "inspection_date"]].drop_duplicates()
        found = lookup(daily, left)
        result[f"days_since_last_{suffix}"] = (
            (cutoff - found.inspection_date).dt.days if not found.empty else np.nan)

    daily = source.groupby(["key", "inspection_date"]).agg(
        visits=("inspection_id", "size"), judgements=("label", "count"),
        failures=("label", "sum"))
    totals = ["visits", "judgements", "failures"]
    daily[totals] = daily[totals].groupby(level=0).cumsum()
    daily = daily.reset_index()
    current = lookup(daily, left)
    older = left.copy()
    older["cutoff"] -= pd.Timedelta(days=365)
    old = lookup(daily, older)
    for field in totals:
        result[f"recent_{field}"] = current[field].fillna(0) - old[field].fillna(0)
    result["recent_fail_rate"] = (
        result.recent_failures / result.recent_judgements.replace(0, np.nan))
    return result.astype(float)


def feature_pair(history, year, spec):
    start = f"{year}-01-01"
    past = history.loc[history.inspection_date.lt(start)].copy()
    targets = history.loc[history.inspection_date.between(start, f"{year}-12-31")].copy()
    train = build_features(past, history=past, identity=spec["identity"])
    valid = build_features(targets, history=past, batch_start=start, identity=spec["identity"])
    if spec["features"] == "base":
        columns = BASE_CATEGORICAL_FEATURES + BASE_NUMERIC_FEATURES
        train.X, valid.X = train.X[columns].copy(), valid.X[columns].copy()
    if spec["features"] in {"interaction", "rate_interaction", "extended"}:
        for obj in [train, valid]:
            if spec["features"] != "rate_interaction":
                obj.X["purpose_previous"] = obj.X.inspection_type + " | " + obj.X.previous_outcome
            rate = obj.X.prior_fail_rate.fillna(0)
            for purpose, name in [("CANVASS", "canvass_rate"),
                                  ("CANVASS RE-INSPECTION", "reinspection_rate")]:
                obj.X[name] = rate * obj.X.inspection_type.eq(purpose)
    if spec["features"] == "extended":
        for obj, rows, cutoff in [(train, past, None), (valid, targets, start)]:
            extras = extra_features(rows, past, cutoff, spec["identity"])
            obj.X = pd.concat([obj.X, extras], axis=1)
            obj.X["smoothed_fail_rate"] = (obj.X.prior_failures + 2) / (obj.X.prior_judgements + 10)
            for field in ["prior_visits", "prior_judgements", "prior_failures"]:
                obj.X[f"log_{field}"] = np.log1p(obj.X[field])
            obj.X["month_sin"] = np.sin(2 * np.pi * obj.X.inspection_month.astype(int) / 12)
            obj.X["month_cos"] = np.cos(2 * np.pi * obj.X.inspection_month.astype(int) / 12)
    train_keep = train.y.notna() & train.meta.inspection_date.ge(spec["train_start"])
    valid_keep = valid.y.notna()
    # A few essential checks: no target/identity columns and no row misalignment.
    assert not {"label", "results", "violations", "inspection_id", "license_number"}.intersection(train.X)
    assert train.meta.inspection_id.is_unique and valid.meta.inspection_id.is_unique
    return dict(
        X_train=train.X.loc[train_keep].reset_index(drop=True),
        y_train=train.y.loc[train_keep].astype(int).to_numpy(),
        train_dates=train.meta.loc[train_keep, "inspection_date"].to_numpy(),
        X_valid=valid.X.loc[valid_keep].reset_index(drop=True),
        y_valid=valid.y.loc[valid_keep].astype(int).to_numpy(),
        meta=valid.meta.loc[valid_keep].reset_index(drop=True))


def make_model(spec, X):
    family, params = spec["family"], dict(spec["params"])
    splines = params.pop("splines", False)
    cats = list(X.select_dtypes(include=["object", "string"]).columns)
    nums = [c for c in X if c not in cats]
    if family == "cat":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(
            **params, cat_features=cats, random_seed=SEED, thread_count=6,
            has_time=True, allow_writing_files=False, verbose=False)
    if family in {"hgb", "lgb", "xgb_native"}:
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                 min_frequency=20, max_categories=255)
        prep = ColumnTransformer([("category", encoder, cats), ("numeric", "passthrough", nums)])
        if family == "hgb":
            estimator = HistGradientBoostingClassifier(
                **params, categorical_features=list(range(len(cats))),
                early_stopping=False, random_state=SEED)
        elif family == "lgb":
            from lightgbm import LGBMClassifier
            estimator = LGBMClassifier(**params, random_state=SEED, n_jobs=6, verbosity=-1)
        else:
            from xgboost import XGBClassifier
            estimator = XGBClassifier(
                **params, tree_method="hist", enable_categorical=True,
                feature_types=["c"] * len(cats) + ["q"] * len(nums),
                eval_metric="logloss", random_state=SEED, n_jobs=6)
        return Pipeline([("preprocess", prep), ("classifier", estimator)])
    numeric = [("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))]
    if family == "lr":
        if splines:
            numeric.append(("spline", SplineTransformer(n_knots=4, degree=2, include_bias=False)))
        numeric.append(("scale", StandardScaler()))
    prep = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cats),
        ("numeric", Pipeline(numeric), nums)])
    if family == "lr":
        estimator = LogisticRegression(**params, max_iter=3000, random_state=SEED)
    elif family == "tree":
        estimator = DecisionTreeClassifier(**params, random_state=SEED)
    elif family == "bag":
        estimator = BaggingClassifier(
            estimator=DecisionTreeClassifier(min_samples_leaf=10),
            **params, random_state=SEED, n_jobs=6)
    elif family == "rf":
        estimator = RandomForestClassifier(**params, random_state=SEED, n_jobs=6)
    elif family == "xgb":
        from xgboost import XGBClassifier
        estimator = XGBClassifier(**params, tree_method="hist", eval_metric="logloss",
                                  random_state=SEED, n_jobs=6)
    else:
        raise ValueError(family)
    return Pipeline([("preprocess", prep), ("classifier", estimator)])


def cat_input(X):
    result = X.copy()
    for c in result.select_dtypes(include=["object", "string"]):
        result[c] = result[c].fillna("UNKNOWN").astype(str).astype(object)
    return result


def score(y, probability, threshold):
    pred = (probability >= threshold).astype(int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return dict(
        n=len(y), threshold=float(threshold), macro_f1=float(f1.mean()),
        precision_0=precision[0], recall_0=recall[0], f1_0=f1[0], support_0=int(support[0]),
        precision_1=precision[1], recall_1=recall[1], f1_1=f1[1], support_1=int(support[1]),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
        accuracy=float((pred == y).mean()), predicted_fail_rate=float(pred.mean()),
        actual_fail_rate=float(np.mean(y)),
        roc_auc=roc_auc_score(y, probability) if both else np.nan,
        average_precision=average_precision_score(y, probability) if both else np.nan,
        log_loss=log_loss(y, probability, labels=[0, 1]),
        brier=brier_score_loss(y, probability))


def choose_threshold(frame):
    scores = [f1_score(frame.label, frame.probability.ge(t).astype(int),
                       labels=[0, 1], average="macro", zero_division=0) for t in THRESHOLDS]
    return float(THRESHOLDS[int(np.argmax(scores))])


def run_fold(root, output, history, year, spec, versions, fingerprint):
    name = spec["name"]
    directory = output / "predictions"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{name}_{year}.csv.gz"
    metadata_path = directory / f"{name}_{year}.json"
    key = hashlib.sha256(json.dumps([spec, year, versions, fingerprint], sort_keys=True).encode()).hexdigest()
    if target.exists() and metadata_path.exists():
        record = json.loads(metadata_path.read_text(encoding="utf-8"))
        if record.get("key") == key:
            print(f"cached {name} {year}", flush=True)
            return
    feature_key = f'{spec["features"]}_{spec["identity"]}_{spec["train_start"]}_{year}_{fingerprint[:12]}'
    cache = output / "cache" / f"{feature_key}.joblib"
    cache.parent.mkdir(parents=True, exist_ok=True)
    data = joblib.load(cache) if cache.exists() else feature_pair(history, year, spec)
    if not cache.exists():
        joblib.dump(data, cache)
    X, y, V, truth = data["X_train"], data["y_train"], data["X_valid"], data["y_valid"]
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=6):
        warnings.simplefilter("always")
        if spec["family"] == "dummy":
            rng = np.random.default_rng(SEED + year)
            if name == "nonfail":
                probability = np.zeros(len(truth))
            else:
                prior = 0.5 if name == "random50" else float(y.mean())
                probability = rng.binomial(1, prior, len(truth)).astype(float)
            train_auc = np.nan
        else:
            model = make_model(spec, X)
            kwargs = {}
            if spec["family"] == "cat":
                order = np.argsort(data["train_dates"], kind="stable")
                X, y = X.iloc[order].reset_index(drop=True), y[order]
                X, V = cat_input(X), cat_input(V)
            if spec["family"] == "lgb":
                cats = list(X.select_dtypes(include=["object", "string"]).columns)
                kwargs["classifier__categorical_feature"] = list(range(len(cats)))
            model.fit(X, y, **kwargs)
            probability = model.predict_proba(V)[:, 1]
            train_auc = roc_auc_score(y, model.predict_proba(X)[:, 1])
    elapsed = time.perf_counter() - started
    frame = data["meta"].copy()
    frame["inspection_type"] = data["X_valid"].inspection_type.to_numpy()
    frame["label"] = truth
    frame["probability"] = probability
    frame.to_csv(target, index=False, compression="gzip")
    record = dict(key=key, spec=spec, year=year, train_rows=len(y), validation_rows=len(truth),
                  train_auc=train_auc, fit_predict_seconds=elapsed,
                  warnings=sorted(set(str(w.message) for w in caught)))
    metadata_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"done {name} {year}: AUC={roc_auc_score(truth, probability):.4f} "
          f"F1@.5={score(truth, probability, .5)['macro_f1']:.4f} {elapsed:.1f}s", flush=True)


def summarize(output, specs):
    rows, groups = [], []
    for spec in specs:
        previous = []
        for year in YEARS:
            path = output / "predictions" / f'{spec["name"]}_{year}.csv.gz'
            if not path.exists():
                continue
            frame = pd.read_csv(path, dtype={"inspection_id": str})
            meta = json.loads(path.with_suffix("").with_suffix(".json").read_text(encoding="utf-8"))
            if year >= 2022:
                for rule, threshold in [("default_05", 0.5),
                                        ("past_year_threshold", choose_threshold(pd.concat(previous)) if previous else 0.5)]:
                    row = dict(model=spec["name"], family=spec["family"], features=spec["features"],
                               year=year, rule=rule, **score(frame.label.to_numpy(), frame.probability.to_numpy(), threshold),
                               train_auc=meta["train_auc"], fit_predict_seconds=meta["fit_predict_seconds"],
                               warnings=" | ".join(meta["warnings"]))
                    rows.append(row)
                    if rule == "past_year_threshold":
                        partitions = [("known_establishment", key, part) for key, part in frame.groupby("known_establishment")]
                        partitions += [("inspection_type", key, part) for key, part in frame.groupby("inspection_type")]
                        for field, value, part in partitions:
                            groups.append(dict(model=spec["name"], year=year, group_field=field,
                                               group=str(value), **score(part.label.to_numpy(), part.probability.to_numpy(), threshold)))
            previous.append(frame)
    table = pd.DataFrame(rows)
    table.to_csv(output / "fold_metrics.csv", index=False)
    pd.DataFrame(groups).to_csv(output / "group_metrics.csv", index=False)
    if table.empty:
        return table
    summary = table.groupby(["model", "family", "features", "rule"]).agg(
        folds=("year", "nunique"), mean_macro_f1=("macro_f1", "mean"),
        std_macro_f1=("macro_f1", "std"), mean_auc=("roc_auc", "mean"),
        mean_average_precision=("average_precision", "mean"),
        mean_fail_precision=("precision_1", "mean"), mean_fail_recall=("recall_1", "mean"),
        mean_train_auc=("train_auc", "mean"), total_seconds=("fit_predict_seconds", "sum")
    ).reset_index().sort_values(["rule", "mean_macro_f1"], ascending=[True, False])
    summary.to_csv(output / "leaderboard.csv", index=False)
    return summary


def plots(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay
    table = pd.read_csv(output / "fold_metrics.csv")
    ranking = pd.read_csv(output / "leaderboard.csv")
    top = ranking.loc[(ranking.rule == "past_year_threshold") & (ranking.folds == 3)].head(4)
    if top.empty:
        return
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, len(top), figsize=(4.5 * len(top), 4))
    for ax, name in zip(np.atleast_1d(axes), top.model):
        f = pd.read_csv(output / "predictions" / f"{name}_2024.csv.gz")
        t = table.loc[(table.model == name) & (table.year == 2024) & (table.rule == "past_year_threshold"), "threshold"].iloc[0]
        ConfusionMatrixDisplay.from_predictions(f.label, f.probability.ge(t).astype(int),
                                               labels=[0, 1], display_labels=["non-Fail", "Fail"],
                                               colorbar=False, ax=ax)
        ax.set_title(f"{name}\n2024 development, threshold={t:.2f}")
    fig.tight_layout()
    fig.savefig(figures / "confusion_matrices_2024.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in top.model:
        f = pd.read_csv(output / "predictions" / f"{name}_2024.csv.gz")
        PrecisionRecallDisplay.from_predictions(f.label, f.probability, name=name, ax=ax)
    ax.axhline(f.label.mean(), color="gray", linestyle="--", label="Fail prevalence")
    ax.set_title("Precision-recall: 2024 development validation")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / "precision_recall_2024.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--models", nargs="*", help="Candidate names; default runs all")
    parser.add_argument("--years", nargs="*", type=int, default=YEARS, choices=YEARS)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    output = root / "reports/assessment2_experiments"
    output.mkdir(parents=True, exist_ok=True)
    specs = candidates()
    versions = {name: importlib.metadata.version(name) for name in
                ["numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "catboost"]}
    pin = json.loads((root / "config/assessment2_data.json").read_text(encoding="utf-8"))
    fingerprint = hashlib.sha256(
        Path(__file__).read_bytes() + (root / "scripts/ass2_features.py").read_bytes()
        + json.dumps(pin, sort_keys=True).encode()).hexdigest()
    (output / "experiment_manifest.json").write_text(json.dumps(dict(
        seed=SEED, versions=versions, source_fingerprint=fingerprint, data=pin,
        candidates=specs, threshold_grid=THRESHOLDS.tolist(), calibration_year=2021,
        evaluation_years=[2022, 2023, 2024],
        threshold_rule="Each validation year uses only prior out-of-time validation predictions to choose its threshold.",
        status="Development only. 2025 and all 2026 outcomes are not scored. Not an official course baseline."
    ), indent=2) + "\n", encoding="utf-8")
    if not args.summarize:
        history = load_history(root)
        history = history.loc[history.inspection_date.lt("2025-01-01")].copy()
        selected = [s for s in specs if args.models is None or s["name"] in args.models]
        if not selected:
            parser.error("No candidate names matched")
        for spec in selected:
            for year in args.years:
                run_fold(root, output, history, year, spec, versions, fingerprint)
            summary = summarize(output, specs)
            print(summary.loc[summary.rule.eq("past_year_threshold"),
                              ["model", "folds", "mean_macro_f1", "mean_auc"]].head(8).to_string(index=False), flush=True)
    summarize(output, specs)
    plots(output)


if __name__ == "__main__":
    main()
