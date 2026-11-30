"""Calibrate on 2025, or use --final to refit the locked model on all saved history."""
from pathlib import Path
import argparse
import importlib.metadata
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from ass2_final import fit_candidate, predict_candidate, load_model_config, enrich_history, save_candidate
from ass2_experiments import score


def load_training_inputs(root, end="2025-12-31"):
    from ass1_utils import load_snapshot, clean_history
    raw, dates, _ = load_snapshot(Path(root))
    earlier = raw.loc[dates.le(end)].copy()
    cleaned, _ = clean_history(earlier)
    return enrich_history(earlier, cleaned), raw


def train_calibrated_model(history, raw, root, output):
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = load_model_config(json.loads((root / "config/assessment2.json").read_text(encoding="utf-8")))
    config['refit_end'] = '2025-12-31'
    started = time.perf_counter()
    fitted = fit_candidate(history, raw, "2024-12-31", config=config)
    validation = history.loc[history.inspection_date.between("2025-01-01", "2025-12-31")]
    probabilities = predict_candidate(fitted, validation, raw, "2025-01-01")
    probabilities["label"] = validation.set_index("inspection_id").label.reindex(probabilities.inspection_id).to_numpy()
    calibration = probabilities.loc[probabilities.label.notna()].copy()
    calibration["label"] = calibration.label.astype(int)
    choice = config["threshold_selection"]
    grid = np.round(np.arange(choice["min"], choice["max"] + choice["step"]/2, choice["step"]), 2)
    values = [f1_score(calibration.label, calibration.probability.ge(t),
        labels=[0, 1], average="macro", zero_division=0) for t in grid]
    threshold = float(grid[int(np.argmax(values))])
    pd.DataFrame({"threshold":grid,"calibration_macro_f1":values}).to_csv(output/"threshold_search_2025.csv",index=False)
    probabilities.to_csv(output/"validation_probabilities_2025.csv.gz",index=False)
    calibration_metrics = score(calibration.label.to_numpy(),calibration.probability.to_numpy(),threshold)
    pd.DataFrame([calibration_metrics]).to_csv(output/"calibration_metrics_2025.csv",index=False)
    logs = fitted["training_log"]
    pd.DataFrame(logs).to_csv(output/"training_log.csv",index=False)
    save_candidate(fitted, output/"calibration_model.joblib")
    print(f"2025 calibration selected threshold {threshold:.2f}; Macro-F1 {calibration_metrics['macro_f1']:.4f} (selection score, not test)",flush=True)
    del fitted
    fitted = fit_candidate(history, raw, config["refit_end"], config=config)
    logs += fitted["training_log"]
    config.update(status="locked_for_local_test",final_threshold=threshold)
    config["threshold_selection"]["status"] = "completed"
    config["threshold_selection"]["rule"] = "maximum calibration Macro-F1; lowest threshold on ties"
    config["versions"] = {name:importlib.metadata.version(name) for name in ["numpy","pandas","scikit-learn","catboost"]}
    config["artifacts"] = {"model":(output/"candidate.joblib").relative_to(root).as_posix(),
        "validation_probabilities":(output/"validation_probabilities_2025.csv.gz").relative_to(root).as_posix(),
        "training_log":(output/"training_log.csv").relative_to(root).as_posix()}
    fitted["config"] = config
    pd.DataFrame(logs).to_csv(output/"training_log.csv",index=False)
    save_candidate(fitted, output/"candidate.joblib")
    body = json.dumps(config,indent=2)+"\n"
    (output/"locked_config.json").write_text(body,encoding="utf-8")
    (root/"config/assessment2.json").write_text(body,encoding="utf-8")
    print(f"Saved fixed model and configuration; elapsed {time.perf_counter()-started:.1f}s. No 2026 scoring.",flush=True)
    return fitted,config


train_for_handoff = train_calibrated_model


def train_final_model(root, output):
    """Refit without any new model, weight or threshold selection."""
    root, output = Path(root), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((output/'locked_config.json').read_text(encoding='utf-8'))
    end = config['snapshot']['actual_date_range']['end']
    history, raw = load_training_inputs(root, end=end)
    fitted = fit_candidate(history, raw, end, config=config)
    config.update(status='final_refitted', refit_end=end)
    config['artifacts'].update(model=(output/'final_model.joblib').relative_to(root).as_posix(),
        catboost_model=(output/'final_model.cbm').relative_to(root).as_posix(),
        training_log=(output/'final_training_log.csv').relative_to(root).as_posix())
    fitted['config'] = config
    save_candidate(fitted, output/'final_model.joblib')
    pd.DataFrame(fitted['training_log']).to_csv(output/'final_training_log.csv', index=False)
    body = json.dumps(config, indent=2)+'\n'
    (output/'final_config.json').write_text(body, encoding='utf-8')
    (root/'config/assessment2.json').write_text(body, encoding='utf-8')
    print(f'Final model saved; training through {end}; threshold unchanged at {config["final_threshold"]}.', flush=True)
    return fitted


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output",type=Path,default=Path("outputs/assessment2"))
    parser.add_argument("--final", action="store_true", help="Refit locked settings on all permitted saved history")
    args=parser.parse_args()
    root=args.root.resolve()
    output=args.output if args.output.is_absolute() else root/args.output
    if args.final:
        train_final_model(root, output)
    else:
        history,raw=load_training_inputs(root)
        train_calibrated_model(history,raw,root,output)


if __name__=="__main__":
    main()
