"""Assessment 2 - final refit and hidden-test predictions (member C).

Run from the repository root on Windows, macOS or Linux:

    python scripts/ass2_predict.py
    python data/test/check_predictions.py outputs/predictions.csv data/test/test_input.csv

The second command is optional: this script already runs the official checker.

Steps (the procedure fixed in the Assessment 1 modelling plan):
1. Refit the final model in config/assessment2.json (standalone logistic
   regression, locked threshold) on the whole frozen snapshot, i.e. every
   saved inspection up to 2026-10-09.
2. Build features for the teacher's pre-visit test records with history from
   before the hidden-test start (2026-10-31) only. The test file has no Results
   or Violations, and test rows never contribute to each other's features.
3. Apply the locked threshold (chosen on 2025), write integer 0/1 labels to
   outputs/predictions.csv, check them, then run data/test/check_predictions.py.

Secondary outputs go to --artifacts (default outputs/assessment2/hidden_test/):
    final_training_log.csv         rows and training AUC of the final refit
    hidden_test_probabilities.csv  probability and 0/1 label per Inspection ID
    saved_model_check.json         only with --compare-saved: agreement with the
                                   team's saved final model (config artifacts)
    final_model.joblib             only with --save-model
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from ass2_evaluate import CSV, display_path, ensure_locked, load_data, read_json  # noqa: E402
from ass2_features import normalize_inspections  # noqa: E402
from ass2_final import fit_candidate, load_candidate, load_model_config, predict_candidate  # noqa: E402

TEST_INPUT = Path("data") / "test" / "test_input.csv"
CHECKER = Path("data") / "test" / "check_predictions.py"
# SHA-256 of the archived teacher file, as recorded in data/test/README.md.
TEST_INPUT_SHA256 = "c50b557ffebee6bbe6231305c3a24ea3c0ba5885cc94280f7496651d6d412652"
OUTCOME_COLUMNS = {"Results", "Violations", "results", "violations", "label"}
SUBMISSION_COLUMNS = ["Inspection ID", "pred_fail"]


@dataclass
class Prediction:
    """Everything the notebook needs from the final prediction run."""
    threshold: float
    train_end: str
    batch_start: str
    predictions: pd.DataFrame     # the submission: Inspection ID, pred_fail
    details: pd.DataFrame         # probability and pre-visit context per ID
    training_log: pd.DataFrame
    check_message: str
    saved_model_check: dict = field(default_factory=dict)
    files: list = field(default_factory=list)


def read_test_input(root=ROOT) -> pd.DataFrame:
    """Read the teacher's pre-visit test file as text, exactly as archived."""
    path = Path(root) / TEST_INPUT
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != TEST_INPUT_SHA256:
        print(f"Warning: {TEST_INPUT.as_posix()} differs from the archived teacher file "
              f"(SHA-256 {digest[:12]}...); predictions will not match the submitted file.")
    frame = pd.read_csv(path, dtype="string", keep_default_na=False, na_values=[""],
                        encoding="utf-8-sig")
    leaked = sorted(OUTCOME_COLUMNS.intersection(frame.columns))
    if leaked:
        raise ValueError(f"The test input must not contain outcome columns: {leaked}")
    ids = frame["Inspection ID"].str.strip()
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Test Inspection IDs must be present and unique.")
    return frame


def validate_submission(predictions: pd.DataFrame, test_inputs: pd.DataFrame) -> None:
    """Fail loudly unless the submission is exactly one 0/1 row per test ID."""
    problems = []
    if list(predictions.columns) != SUBMISSION_COLUMNS:
        problems.append(f"columns must be {SUBMISSION_COLUMNS}, found {list(predictions.columns)}")
    expected = test_inputs["Inspection ID"].str.strip().tolist()
    if predictions["Inspection ID"].tolist() != expected:
        problems.append("Inspection IDs must match test_input.csv one-to-one, in the same order")
    if not pd.api.types.is_integer_dtype(predictions["pred_fail"]):
        problems.append("pred_fail must be an integer column")
    elif not predictions["pred_fail"].isin([0, 1]).all():
        problems.append("pred_fail must only contain 0 and 1")
    if problems:
        raise ValueError("Invalid submission: " + "; ".join(problems))


def run_official_checker(root, output) -> str:
    """Run the teaching team's checker with the current interpreter."""
    root = Path(root)
    completed = subprocess.run(
        [sys.executable, str(root / CHECKER), str(output), str(root / TEST_INPUT)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
    )
    message = (completed.stdout + completed.stderr).strip()
    if completed.returncode != 0:
        raise RuntimeError(f"The official checker rejected {Path(output).name}:\n{message}")
    return message


def compare_with_saved_model(details, test_inputs, raw, batch_start, threshold, root=ROOT) -> dict:
    """Score the same test rows with the team's saved final model and compare.

    The saved model (config artifacts, trained by member B) and this refit use the
    same data, settings and seed, so they should agree; small differences can come
    from the operating system's numerical libraries. Never raises: a model that
    cannot be loaded is reported instead.
    """
    config = load_model_config()
    path = Path(root) / config["artifacts"]["model"]
    result = {"saved_model": display_path(path, root)}
    try:
        saved = predict_candidate(load_candidate(path), test_inputs, raw, batch_start)
    except Exception as exc:  # a missing or incompatible file must not stop the submission
        return {**result, "status": "not compared", "reason": f"{type(exc).__name__}: {exc}"}
    pair = details[["inspection_id", "probability"]].merge(
        saved[["inspection_id", "probability"]], on="inspection_id",
        suffixes=("_refit", "_saved"), validate="one_to_one")
    difference = (pair.probability_refit - pair.probability_saved).abs()
    disagree = (pair.probability_refit >= threshold) != (pair.probability_saved >= threshold)
    return {**result, "status": "compared", "rows": len(pair),
            "max_abs_probability_difference": float(difference.max()),
            "mean_abs_probability_difference": float(difference.mean()),
            "label_disagreements": int(disagree.sum())}


def generate_predictions(root=ROOT, output=None, artifacts=None, *, save_model=False,
                         compare_saved=False, history=None, raw=None) -> Prediction:
    """Refit on all saved history, predict the hidden test and write the submission.

    history and raw can be passed in (from ass2_evaluate.load_data) to avoid
    reloading them.
    """
    root = Path(root).resolve()
    output = Path(output).resolve() if output else root / "outputs" / "predictions.csv"
    artifacts = Path(artifacts).resolve() if artifacts else root / "outputs" / "assessment2" / "hidden_test"
    config = load_model_config()
    ensure_locked(config)
    windows = read_json(root / "config" / "data.json")
    threshold = float(config["final_threshold"])
    train_end = config["snapshot"]["actual_date_range"]["end"]
    batch_start, batch_end = windows["hidden_test_start"], windows["hidden_test_end"]

    if history is None or raw is None:
        history, raw = load_data(root)
    if history.inspection_date.max() != pd.Timestamp(train_end):
        raise ValueError(f"The saved snapshot should end on {train_end}.")
    if pd.Timestamp(train_end) >= pd.Timestamp(batch_start):
        raise ValueError("Training history must end before the hidden-test period.")

    test_inputs = read_test_input(root)
    visits = normalize_inspections(test_inputs)
    if not visits.inspection_date.between(batch_start, batch_end).all():
        raise ValueError(f"Every test record must lie in {batch_start} to {batch_end}.")

    fitted = fit_candidate(history, raw, train_end, config=config)
    scored = predict_candidate(fitted, test_inputs, raw, batch_start)
    training_log = pd.DataFrame(fitted["training_log"])

    scored["pred_fail"] = (scored.probability >= threshold).astype(int)
    predictions = pd.DataFrame({"Inspection ID": scored.inspection_id.astype(str).to_numpy(),
                                "pred_fail": scored.pred_fail.to_numpy()})
    validate_submission(predictions, test_inputs)
    output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output, **CSV)
    check_message = run_official_checker(root, output)

    context = visits[["inspection_id", "inspection_type", "facility_type", "risk"]]
    details = scored.merge(context, on="inspection_id", how="left", validate="one_to_one")[[
        "inspection_id", "inspection_date", "inspection_type", "facility_type", "risk",
        "establishment_key", "known_establishment", "history_before", "probability", "pred_fail"]]
    artifacts.mkdir(parents=True, exist_ok=True)
    files = [output, artifacts / "final_training_log.csv", artifacts / "hidden_test_probabilities.csv"]
    training_log.to_csv(files[1], **CSV)
    details.to_csv(files[2], **CSV)
    saved_model_check = {}
    if compare_saved:
        saved_model_check = compare_with_saved_model(details, test_inputs, raw, batch_start,
                                                     threshold, root)
        files.append(artifacts / "saved_model_check.json")
        files[-1].write_text(json.dumps(saved_model_check, indent=2) + "\n", encoding="utf-8")
    if save_model:
        import joblib
        files.append(artifacts / "final_model.joblib")
        joblib.dump(fitted, files[-1], compress=3)
    return Prediction(threshold=threshold, train_end=train_end, batch_start=batch_start,
                      predictions=predictions, details=details, training_log=training_log,
                      check_message=check_message, saved_model_check=saved_model_check,
                      files=files)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="repository root (default: the folder above scripts/)")
    parser.add_argument("--output", type=Path, default=Path("outputs/predictions.csv"),
                        help="submission file, relative to --root unless absolute")
    parser.add_argument("--artifacts", type=Path, default=Path("outputs/assessment2/hidden_test"),
                        help="folder for the training log and probabilities")
    parser.add_argument("--compare-saved", action="store_true",
                        help="also score the test with the team's saved final model and compare")
    parser.add_argument("--save-model", action="store_true",
                        help="also save the refitted model (about 8 MB)")
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    artifacts = args.artifacts if args.artifacts.is_absolute() else root / args.artifacts
    result = generate_predictions(root, output, artifacts, save_model=args.save_model,
                                  compare_saved=args.compare_saved)

    labelled_rows = int(result.training_log.n.iloc[0])
    flagged = int(result.predictions.pred_fail.sum())
    print(f"\nFinal model: {labelled_rows:,} labelled inspections up to {result.train_end}.")
    print(f"Hidden test: {len(result.predictions)} inspections; history frozen before {result.batch_start}.")
    print(f"Locked threshold {result.threshold:.2f}: {flagged} predicted Fail "
          f"({flagged / len(result.predictions):.1%}).")
    for path in result.files:
        print(f"Wrote {display_path(path, root)}")
    print(f"Official checker: {result.check_message}")
    if result.saved_model_check:
        print(f"Saved-model check: {result.saved_model_check}")


if __name__ == "__main__":
    main()
