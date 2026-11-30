"""Assessment 2 candidate pipeline, reused from the completed development trials."""
from pathlib import Path
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from ass2_features import build_features, establishment_keys, normalize_inspections
from ass2_experiments import extra_features, make_model, cat_input, choose_threshold, score
from prepare_data import RAW_TO_CLEAN


def enrich_history(raw, cleaned):
    history = normalize_inspections(cleaned)
    details = pd.DataFrame({
        "inspection_id": raw["Inspection ID"].astype(str),
        "result_detail": raw.Results.fillna("").str.upper(),
        "violation_items": raw.Violations.fillna("").map(
            lambda s: len(re.findall(r"(?:^|\|)\s*\d+\.", s)) if s.strip() else np.nan),
    })
    history = history.merge(details, on="inspection_id", validate="one_to_one")
    history["key"] = establishment_keys(history, "license")
    return history.sort_values(["inspection_date", "inspection_id"], kind="stable").reset_index(drop=True)

def rich_features(target, source, start=None, merchant=False):
    base = build_features(target, history=source, batch_start=start)
    extra = extra_features(target, source, start, "license")
    X = pd.concat([base.X, extra], axis=1)
    target = target.reset_index(drop=True)
    cutoff = (target.inspection_date.copy() if start is None else
              pd.Series(pd.Timestamp(start), index=target.index)).astype("datetime64[ns]")
    allowed = source if start is None else source.loc[source.inspection_date.lt(start)]
    src = allowed.copy()
    src["conditions"] = src.result_detail.eq("PASS W/ CONDITIONS").astype(int)
    src["passed"] = src.result_detail.eq("PASS").astype(int)
    src["failed"] = src.label.eq(1).fillna(False).astype(int)
    daily = src.groupby(["key", "inspection_date"]).agg(
        judgements=("label", "count"), failures=("failed", "sum"),
        conditions=("conditions", "sum"), passed=("passed", "sum"),
        violation_sum=("violation_items", "sum"), violation_observed=("violation_items", "count"),
        violation_last=("violation_items", "mean"),
    ).sort_index()
    totals = ["judgements", "failures", "conditions", "passed", "violation_sum", "violation_observed"]
    for c in totals:
        daily["total_" + c] = daily[c].groupby(level=0).cumsum()
    for n in [3, 5]:
        for c in ["judgements", "failures", "conditions", "violation_sum", "violation_observed"]:
            daily[f"last{n}_{c}"] = daily[c].groupby(level=0).rolling(
                n, min_periods=1).sum().droplevel(0)
    daily["last_conditions_rate"] = daily.conditions / daily.judgements.replace(0, np.nan)
    daily["last_failure_rate"] = daily.failures / daily.judgements.replace(0, np.nan)
    daily = daily.reset_index()
    left = pd.DataFrame({"key": target.key.astype(object), "cutoff": cutoff, "row": np.arange(len(target))})

    def lookup(right):
        right = right.copy()
        right["key"] = right.key.astype(object)
        right["inspection_date"] = right.inspection_date.astype("datetime64[ns]")
        return pd.merge_asof(left.sort_values("cutoff"), right.sort_values("inspection_date"),
                             left_on="cutoff", right_on="inspection_date", by="key",
                             direction="backward", allow_exact_matches=False).sort_values("row").reset_index(drop=True)

    previous = lookup(daily)
    X["prior_conditions_rate"] = previous.total_conditions / previous.total_judgements.replace(0, np.nan)
    X["prior_pass_rate"] = previous.total_passed / previous.total_judgements.replace(0, np.nan)
    X["historical_violation_mean"] = previous.total_violation_sum / previous.total_violation_observed.replace(0, np.nan)
    X["last_violation_count"] = previous.violation_last
    X["last_conditions_rate"] = previous.last_conditions_rate
    X["last_failure_rate"] = previous.last_failure_rate
    for n in [3, 5]:
        X[f"last{n}_failure_rate"] = previous[f"last{n}_failures"] / previous[f"last{n}_judgements"].replace(0, np.nan)
        X[f"last{n}_conditions_rate"] = previous[f"last{n}_conditions"] / previous[f"last{n}_judgements"].replace(0, np.nan)
        X[f"last{n}_violation_mean"] = previous[f"last{n}_violation_sum"] / previous[f"last{n}_violation_observed"].replace(0, np.nan)
    for purpose in ["CANVASS", "CANVASS RE-INSPECTION", "COMPLAINT"]:
        subset = src.loc[src.inspection_type.eq(purpose)]
        d = subset.groupby(["key", "inspection_date"]).agg(n=("label", "count"), f=("failed", "sum"))
        d[["n", "f"]] = d[["n", "f"]].groupby(level=0).cumsum()
        p = lookup(d.reset_index())
        X[purpose + "_prior_rate"] = p.f / p.n.replace(0, np.nan)
        X[purpose + "_prior_count"] = p.n.fillna(0)
    for field in ["prior_visits", "prior_judgements", "prior_failures"]:
        X["log_" + field] = np.log1p(X[field])
    X["purpose_previous"] = X.inspection_type + " | " + X.previous_outcome
    for purpose in ["CANVASS", "CANVASS RE-INSPECTION"]:
        X[purpose + "_rate_interaction"] = X.prior_fail_rate.fillna(0) * X.inspection_type.eq(purpose)
    if merchant:
        # Optional pre-visit identity experiment; not a claim about unseen-store transfer.
        X["merchant_name"] = target.dba_name.str.upper()
        X["merchant_key"] = target.key.astype(str)
    cats = X.select_dtypes(include=["object", "string"]).columns
    for c in X.columns.difference(cats):
        X[c] = X[c].astype(float)
    return X, base.y, base.meta

def clean_text(value):
    value = re.sub(r"\d+(?:\.\d+)?", " num ", value.lower())
    return re.sub(r"\s+", " ", value).strip() or "no_recorded_narrative"

def comments_only(value):
    items = value.split("|")
    return " ".join(item.split("- Comments:", 1)[1]
                    for item in items if "- Comments:" in item)

def narrative_history(history, raw):
    raw = raw.loc[raw["Inspection ID"].astype(str).isin(history.inspection_id)].fillna("")
    by_id = raw.set_index("Inspection ID").Violations
    source = history[["inspection_id", "inspection_date", "key"]].copy()
    source["last_report"] = source.inspection_id.map(by_id).fillna("")
    source["last_comments"] = source.last_report.map(comments_only).map(clean_text)
    source["last_report"] = source.last_report.map(clean_text)
    daily = source.groupby(["key", "inspection_date"], sort=True)[
        ["last_report", "last_comments"]].agg(" ".join).reset_index()
    # One day is one indivisible unit: no arbitrary ordering of same-day visits.
    grouped = daily.groupby("key", sort=False).last_report
    daily["last3_reports"] = (daily.last_report + " " + grouped.shift(1).fillna("")
                               + " " + grouped.shift(2).fillna(""))
    daily["key"] = daily.key.astype(object)
    daily["inspection_date"] = daily.inspection_date.astype("datetime64[ns]")
    return daily.sort_values("inspection_date", kind="stable")

def past_text(meta, target, daily, cutoff=None):
    keys = target.set_index("inspection_id").key
    left = pd.DataFrame({"key": meta.inspection_id.map(keys).astype(object),
                         "row": np.arange(len(meta)),
                         "cutoff": meta.inspection_date if cutoff is None else pd.Timestamp(cutoff)})
    left["cutoff"] = left.cutoff.astype("datetime64[ns]")
    found = pd.merge_asof(left.sort_values("cutoff", kind="stable"), daily,
        left_on="cutoff", right_on="inspection_date", by="key", direction="backward",
        allow_exact_matches=False).sort_values("row").reset_index(drop=True)
    known = found.inspection_date.notna()
    assert (found.loc[known, "inspection_date"] < found.loc[known, "cutoff"]).all()
    return found[["last_report", "last_comments", "last3_reports"]].fillna("no_prior_report")

def load_model_config(config=None):
    import copy
    import json
    if config is None:
        path = Path(__file__).resolve().parents[1] / "config/assessment2.json"
        config = json.loads(path.read_text(encoding="utf-8"))
    return copy.deepcopy(config)


def model_for(X, family, C=None, config=None):
    config = load_model_config(config)
    if family == "cat":
        from catboost import CatBoostClassifier
        text_fields = ["merchant_name", "prior_report"]
        cats = [c for c in X.select_dtypes(include=["object", "string"]) if c not in text_fields]
        return CatBoostClassifier(**config["models"]["catboost"], cat_features=cats,
            text_features=text_fields, random_seed=config["random_seed"],
            thread_count=config["threads"], verbose=False, allow_writing_files=False)
    structured = X.drop(columns=["merchant_name", "prior_report"])
    params = dict(config["models"]["logistic"])
    max_iter = params.pop("max_iter")
    if C is not None:
        params["C"] = C
    base = make_model(dict(family="lr", params=params), structured)
    base.named_steps["classifier"].set_params(max_iter=max_iter, random_state=config["random_seed"])
    transforms = base.named_steps["preprocess"].transformers
    transforms[0][1].set_params(min_frequency=config["preprocessing"]["min_frequency"])
    for name, field, key in [("name_words", "merchant_name", "merchant_tfidf"),
                             ("past_words", "prior_report", "prior_report_tfidf")]:
        options = dict(config["preprocessing"][key])
        options["ngram_range"] = tuple(options["ngram_range"])
        transforms = transforms + [(name, TfidfVectorizer(**options), field)]
    return Pipeline([("preprocess", ColumnTransformer(transforms)),
                     ("classifier", base.named_steps["classifier"])])


def candidate_features(target, source, raw, cutoff=None):
    target = target.reset_index(drop=True).copy()
    target["key"] = establishment_keys(target, "license")
    X, y, meta = rich_features(target, source, cutoff, merchant=True)
    daily = narrative_history(source, raw)
    words = past_text(meta, target, daily, cutoff)
    X = X.drop(columns="merchant_key")
    X["prior_report"] = words.last3_reports.to_numpy()
    return X, y, meta


def fit_candidate(history, raw, train_end, config=None):
    import time
    from sklearn.metrics import roc_auc_score
    config = load_model_config(config)
    source = history.loc[history.inspection_date.le(train_end)].sort_values(
        ["inspection_date", "inspection_id"], kind="stable").reset_index(drop=True)
    began = time.perf_counter()
    X, y, meta = candidate_features(source, source, raw)
    feature_seconds = time.perf_counter() - began
    keep = y.notna()
    X, y = X.loc[keep], y.loc[keep].astype(int)
    models, training_log, train_probabilities = {}, [], {}
    with threadpool_limits(limits=config["threads"]):
        families = ["lr"] if config.get("model_kind") == "lr" else ["lr", "cat"]
        for family in families:
            inputs = cat_input(X) if family == "cat" else X
            model = model_for(inputs, family, config=config)
            began = time.perf_counter()
            model.fit(inputs, y)
            fit_seconds = time.perf_counter() - began
            probability = model.predict_proba(inputs)[:, 1]
            training_log.append(dict(model=family, train_end=str(train_end), n=len(y),
                fit_seconds=fit_seconds, feature_seconds=feature_seconds,
                train_auc=float(roc_auc_score(y, probability))))
            models[family], train_probabilities[family] = model, probability
            print(f"{train_end} {family}: fit {fit_seconds:.1f}s; training AUC {training_log[-1]['train_auc']:.4f}", flush=True)
    if "cat" not in models:
        return {"models": models, "history": source, "config": config, "training_log": training_log}
    weights = config["probability_weights"]
    p = (weights["logistic"]*train_probabilities["lr"] + weights["catboost"]*train_probabilities["cat"])
    p = p / (weights["logistic"] + weights["catboost"])
    training_log.append(dict(model="blend", train_end=str(train_end), n=len(y),
        fit_seconds=sum(row["fit_seconds"] for row in training_log), feature_seconds=feature_seconds,
        train_auc=float(roc_auc_score(y, p))))
    return {"models": models, "history": source, "config": config, "training_log": training_log}


def save_candidate(fitted, path):
    """Store CatBoost in its native format, avoiding pickle deserialization."""
    path = Path(path)
    stored = fitted
    if 'cat' in fitted['models']:
        cat_path = path.with_suffix('.cbm')
        fitted['models']['cat'].save_model(str(cat_path))
        stored = dict(fitted, models={'lr': fitted['models']['lr']}, catboost_file=cat_path.name)
    joblib.dump(stored, path, compress=3)


def load_candidate(path):
    path = Path(path)
    fitted = joblib.load(path)
    if 'catboost_file' in fitted:
        from catboost import CatBoostClassifier
        cat = CatBoostClassifier()
        cat.load_model(str(path.parent / fitted['catboost_file']))
        fitted['models']['cat'] = cat
    return fitted


def predict_candidate(fitted, inputs, raw, batch_start):
    """Return probabilities by ID.

    inputs: visits to predict, typically the teacher's pre-inspection CSV.
    raw: the SAVED HISTORICAL SNAPSHOT containing historical Violations,
    never the teacher input. Only IDs/dates allowed by fitted history are used.
    """
    config = fitted.get("config") or load_model_config()
    forbidden = {"results", "label", "violations", "violations_missing"}
    inputs = inputs.drop(columns=[c for c in inputs if RAW_TO_CLEAN.get(c, c) in forbidden])
    target = normalize_inspections(inputs)
    X, _, meta = candidate_features(target, fitted["history"], raw, batch_start)
    with threadpool_limits(limits=config["threads"]):
        p_lr = fitted["models"]["lr"].predict_proba(X)[:, 1]
        if "cat" not in fitted["models"]:
            result = meta.copy()
            result["probability"] = p_lr
            return result
        p_cat = fitted["models"]["cat"].predict_proba(cat_input(X))[:, 1]
    weights = config["probability_weights"]
    result = meta.copy()
    result["probability"] = (weights["logistic"]*p_lr + weights["catboost"]*p_cat) / sum(weights.values())
    return result


def final_local_evaluation(history, raw, output):
    """Execute only after freezing the candidate; do not use 2026 to tune it."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    validation = history.loc[history.inspection_date.between("2025-01-01", "2025-12-31")]
    train_model = fit_candidate(history, raw, "2024-12-31")
    cal = predict_candidate(train_model, validation, raw, "2025-01-01")
    cal["label"] = validation.set_index("inspection_id").label.reindex(cal.inspection_id).to_numpy()
    cal = cal.loc[cal.label.notna()].copy()
    cal["label"] = cal.label.astype(int)
    threshold = choose_threshold(cal)
    del train_model
    fixed_model = fit_candidate(history, raw, "2025-12-31")
    test = history.loc[history.inspection_date.between("2026-01-01", "2026-09-30")]
    predictions = predict_candidate(fixed_model, test, raw, "2026-01-01")
    predictions["label"] = test.set_index("inspection_id").label.reindex(predictions.inspection_id).to_numpy()
    predictions = predictions.loc[predictions.label.notna()].copy()
    predictions["label"] = predictions.label.astype(int)
    metrics = score(predictions.label.to_numpy(), predictions.probability.to_numpy(), threshold)
    predictions.to_csv(output / "local_test_predictions.csv.gz", index=False)
    pd.DataFrame([metrics]).to_csv(output / "local_test_metrics.csv", index=False)
    return threshold, metrics, predictions
