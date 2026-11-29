"""Rebuild the completed narrative experiment design from saved raw data, offline.

Example: python scripts/ass2_text_experiments.py --models last3_reports_C01 last3_reports_cat
This is an explicit reproduction command, not part of default notebook Run All.
Only pre-2025 records are used. Existing historical experiment files are preserved.
"""
from pathlib import Path
import argparse
import importlib.metadata
import json
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from ass1_utils import load_snapshot, clean_history
from ass2_final import enrich_history, rich_features, narrative_history, past_text, model_for, load_model_config
from ass2_experiments import cat_input, choose_threshold, score, make_model
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

TRIALS={
    "rich_lr":(None,"lr_structured",.1),
    "rich_lr_text_regularized":(None,"lr_name",.1),
    "rich_cat_text":(None,"cat_name",None),
    "last_report_C001":("last_report","lr",.01),
    "last_report_C01":("last_report","lr",.1),
    "last_report_C1":("last_report","lr",1.),
    "last_comments_C01":("last_comments","lr",.1),
    "last3_reports_C01":("last3_reports","lr",.1),
    "last3_reports_cat":("last3_reports","cat",None),
}


def build_trial_model(X, family, C, cfg):
    if family=="lr_structured":
        return make_model(dict(family="lr",params=dict(C=C)),X)
    if family=="lr_name":
        base=make_model(dict(family="lr",params=dict(C=C)),X.drop(columns="merchant_name"))
        options=dict(cfg["preprocessing"]["merchant_tfidf"])
        options["ngram_range"]=tuple(options["ngram_range"])
        transforms=base.named_steps["preprocess"].transformers+[("name_words",TfidfVectorizer(**options),"merchant_name")]
        return Pipeline([("preprocess",ColumnTransformer(transforms)),("classifier",base.named_steps["classifier"])])
    if family=="cat_name":
        from catboost import CatBoostClassifier
        cats=[c for c in X.select_dtypes(include=["object","string"]) if c!="merchant_name"]
        return CatBoostClassifier(**cfg["models"]["catboost"],cat_features=cats,text_features=["merchant_name"],
            random_seed=cfg["random_seed"],thread_count=cfg["threads"],verbose=False,allow_writing_files=False)
    return model_for(X,family,C,config=cfg)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--models",nargs="+",choices=list(TRIALS),default=list(TRIALS))
    args=parser.parse_args()
    root=args.root.resolve()
    output=root/"reports/assessment2/development/reproduced_text"
    (output/"predictions").mkdir(parents=True,exist_ok=True)
    cfg=load_model_config(json.loads((root/"config/assessment2.json").read_text(encoding="utf-8")))
    archived=json.loads((root/"reports/assessment2/development/settings.json").read_text(encoding="utf-8"))["narrative_trials"]
    cfg["models"]["logistic"]={"C":.1,"max_iter":archived["lr"]["max_iter"]}
    cfg["models"]["catboost"]={k:v for k,v in archived["cat"].items() if k not in {"random_seed","thread_count"}}
    cfg["random_seed"],cfg["threads"]=archived["cat"]["random_seed"],archived["cat"]["thread_count"]
    cfg["preprocessing"].update(min_frequency=20,merchant_tfidf=archived["lr"]["merchant_tfidf"],prior_report_tfidf=archived["lr"]["prior_report_tfidf"])
    raw,dates,metadata=load_snapshot(root)
    raw=raw.loc[dates.lt("2025-01-01")].copy()
    cleaned,_=clean_history(raw)
    history=enrich_history(raw,cleaned)
    logs=[]
    for year in [2022,2023,2024]:
        cutoff=f"{year}-01-01"
        source=history.loc[history.inspection_date.lt(cutoff)]
        targets=history.loc[history.inspection_date.between(cutoff,f"{year}-12-31")]
        began=time.perf_counter()
        X,y,tm=rich_features(source,source,merchant=True)
        V,truth,vm=rich_features(targets,source,cutoff,merchant=True)
        daily=narrative_history(source,raw)
        tx=past_text(tm,source,daily)
        vx=past_text(vm,targets,daily,cutoff)
        feature_seconds=time.perf_counter()-began
        keep,vkeep=y.notna(),truth.notna()
        for name in args.models:
            representation,family,C=TRIALS[name]
            train=X.drop(columns="merchant_key").loc[keep].copy()
            valid=V.drop(columns="merchant_key").loc[vkeep].copy()
            if representation is not None:
                train["prior_report"]=tx.loc[keep,representation].to_numpy()
                valid["prior_report"]=vx.loc[vkeep,representation].to_numpy()
            if family=="lr_structured":
                train,valid=train.drop(columns="merchant_name"),valid.drop(columns="merchant_name")
            if family.startswith("cat"):train,valid=cat_input(train),cat_input(valid)
            model=build_trial_model(train,family,C,cfg)
            began=time.perf_counter()
            with threadpool_limits(limits=cfg["threads"]):
                model.fit(train,y.loc[keep].astype(int))
                fit_seconds=time.perf_counter()-began
                p=model.predict_proba(valid)[:,1]
                train_auc=roc_auc_score(y.loc[keep].astype(int),model.predict_proba(train)[:,1])
            frame=vm.loc[vkeep].reset_index(drop=True).copy()
            frame["label"]=truth.loc[vkeep].astype(int).to_numpy()
            frame["probability"]=p
            frame.to_csv(output/"predictions"/f"{name}_{year}.csv.gz",index=False)
            logs.append(dict(model=name,year=year,representation=representation,C=C,
                train_rows=int(keep.sum()),validation_rows=int(vkeep.sum()),
                feature_seconds=feature_seconds,fit_seconds=fit_seconds,
                train_auc=train_auc,validation_auc=roc_auc_score(frame.label,p)))
            pd.DataFrame(logs).to_csv(output/"training_log.csv",index=False)
            print(name,year,logs[-1],flush=True)
    records=[]
    for name in args.models:
        cal=pd.read_csv(output/"predictions"/f"{name}_2022.csv.gz")
        threshold=choose_threshold(cal)
        for year in [2023,2024]:
            f=pd.read_csv(output/"predictions"/f"{name}_{year}.csv.gz")
            records.append(dict(model=name,year=year,**score(f.label.to_numpy(),f.probability.to_numpy(),threshold)))
    pd.DataFrame(records).to_csv(output/"metrics.csv",index=False)
    manifest=dict(snapshot=metadata,configuration=cfg,trials={n:TRIALS[n] for n in args.models},
        threshold_rule="2022 calibration; 0.10-0.80 step 0.05; 2023/2024 evaluation",
        versions={n:importlib.metadata.version(n) for n in ["numpy","pandas","scikit-learn","catboost"]})
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
