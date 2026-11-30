"""Compare archived LR variants and the blend using pre-2025 development data only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score, brier_score_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'reports/assessment2/development'
OUT=ROOT/'reports/assessment2/lr_stability/reproduced'
MODELS=['last3_reports_C01','candidate_blend']
YEARS=[2022,2023,2024]

def measures(y,p,t):
    y=np.asarray(y,dtype=int); pred=np.asarray(p)>=t
    tp=int(np.sum(pred & (y==1)));fp=int(np.sum(pred & (y==0)))
    fn=int(np.sum(~pred & (y==1)));tn=int(np.sum(~pred & (y==0)))
    f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0
    f0=2*tn/(2*tn+fp+fn) if 2*tn+fp+fn else 0
    return dict(n=len(y),macro_f1=(f0+f1)/2,fail_f1=f1,
        fail_precision=tp/(tp+fp) if tp+fp else 0,fail_recall=tp/(tp+fn) if tp+fn else 0,
        predicted_fail_rate=float(pred.mean()),tn=tn,fp=fp,fn=fn,tp=tp)

frames={}
for name in MODELS:
 for year in YEARS:
    def read_saved(model):
        path=SOURCE/'predictions'/f'{model}_{year}.csv.gz'
        if not path.is_file():
            path=SOURCE/'reproduced_text/predictions'/f'{model}_{year}.csv.gz'
        return pd.read_csv(path,dtype={'inspection_id':str})
    if name=='candidate_blend':
        d=read_saved('last3_reports_C01')
        other=read_saved('last3_reports_cat').set_index('inspection_id')
        d['probability']=(d.probability.to_numpy()+other.probability.reindex(d.inspection_id).to_numpy())/2
    else:
        d=read_saved(name)
    d.inspection_date=pd.to_datetime(d.inspection_date)
    assert d.inspection_date.dt.year.eq(year).all()
    frames[name,year]=d
for year in YEARS:
 ref=frames[MODELS[0],year].set_index('inspection_id').label.sort_index()
 for name in MODELS[1:]:
    assert frames[name,year].set_index('inspection_id').label.sort_index().equals(ref)

curves=[];summary=[];folds=[];perturb=[];monthly=[];groups=[]
fine=np.round(np.arange(.1,.801,.01),2)
coarse=np.round(np.arange(.1,.801,.05),2)
for name in MODELS:
 cal=frames[name,2022]
 scores={float(t):measures(cal.label,cal.probability,t)['macro_f1'] for t in fine}
 tf=max(scores,key=scores.get)
 tc=max(map(float,coarse),key=scores.get)
 best=scores[tf]
 # Contiguous near-optimal interval around the fine-grid maximum, on calibration data only.
 idx=list(scores).index(tf);lo=hi=idx
 while lo>0 and scores[float(fine[lo-1])]>=best-.005:lo-=1
 while hi+1<len(fine) and scores[float(fine[hi+1])]>=best-.005:hi+=1
 for year in YEARS:
    d=frames[name,year]
    for t in fine:curves.append(dict(model=name,year=year,threshold=t,**measures(d.label,d.probability,t)))
    if year==2022:continue
    for rule,t in [('coarse_2022',tc),('fine_2022',tf)]:
        folds.append(dict(model=name,year=year,rule=rule,threshold=t,
            auc=roc_auc_score(d.label,d.probability),brier=brier_score_loss(d.label,d.probability),
            **measures(d.label,d.probability,t)))
    for offset in [-.05,-.02,-.01,0,.01,.02,.05]:
        perturb.append(dict(model=name,year=year,offset=offset,threshold=round(tc+offset,2),
            **measures(d.label,d.probability,round(tc+offset,2))))
    for month,g in d.groupby(d.inspection_date.dt.to_period('M')):
        monthly.append(dict(model=name,month=str(month),**measures(g.label,g.probability,tc)))
    for known,g in d.groupby('known_establishment'):
        groups.append(dict(model=name,year=year,known_establishment=bool(known),
            **measures(g.label,g.probability,tc)))
 fs=[r for r in folds if r['model']==name]
 p=pd.DataFrame([r for r in perturb if r['model']==name]).groupby('offset').macro_f1.mean()
 ms=pd.DataFrame([r for r in monthly if r['model']==name])
 summary.append(dict(model=name,threshold_coarse=tc,threshold_fine=tf,
    mean_f1_coarse=np.mean([r['macro_f1'] for r in fs if r['rule']=='coarse_2022']),
    mean_f1_fine=np.mean([r['macro_f1'] for r in fs if r['rule']=='fine_2022']),
    yearly_f1_gap=abs(fs[0]['macro_f1']-fs[2]['macro_f1']),
    mean_auc=np.mean([r['auc'] for r in fs]),mean_brier=np.mean([r['brier'] for r in fs]),
    calibration_plateau_low=float(fine[lo]),calibration_plateau_high=float(fine[hi]),
    worst_drop_plusminus_01=float(max(0,p[0]-p.loc[[-.01,.01]].min())),
    worst_drop_plusminus_05=float(p[0]-p.min()),
    monthly_f1_std=float(ms.macro_f1.std(ddof=0)),worst_month_f1=float(ms.macro_f1.min())))

OUT.mkdir(parents=True,exist_ok=True)
tables={'summary':summary,'fold_metrics':folds,'threshold_curves':curves,
        'threshold_perturbations':perturb,'monthly_metrics':monthly,'known_groups':groups}
for name,rows in tables.items():pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)

fig,axs=plt.subplots(1,2,figsize=(10,4),sharey=True)
curve=pd.DataFrame(curves)
for name,label in [('last3_reports_C01','LR: last three dates'),('candidate_blend','LR + CatBoost blend')]:
 for ax,years,title in [(axs[0],[2022],'2022 threshold selection'),(axs[1],[2023,2024],'2023/2024 development mean')]:
    points=curve[curve.model.eq(name)&curve.year.isin(years)].groupby('threshold').macro_f1.mean()
    ax.plot(points.index,points.values,label=label)
    ax.set(xlim=(.2,.4),ylim=(.52,.63),xlabel='Decision threshold',title=title)
    ax.grid(alpha=.2)
axs[0].set_ylabel('Macro-F1');axs[1].legend(fontsize=8)
fig.tight_layout();fig.savefig(OUT/'threshold_comparison.png',dpi=160);plt.close(fig)

logs=pd.read_csv(SOURCE/'text_training_log.csv')
timing=logs[logs.model.isin(['last3_reports_C01','last3_reports_cat'])]
timing.to_csv(OUT/'archived_fit_diagnostics.csv',index=False)
context=dict(periods=YEARS,threshold_selection='2022 only; 0.10-0.80, coarse step 0.05 and diagnostic fine step 0.01',
 evaluation='2023/2024 repeatedly-used development data, not a new independent test',
 caveats=['Only archived predictions were analysed; no retraining or new feature search.',
 'Near-optimal plateau means calibration Macro-F1 within 0.005 of its maximum.',
 'Monthly variation is descriptive and affected by cohort mix and sample size.',
 'Threshold perturbation stability does not establish robustness to random seeds or new training samples.',
 'No 2025 or 2026 outcomes used. Existing final model and submission files unchanged.'])
(OUT/'protocol.json').write_text(json.dumps(context,indent=2)+'\n',encoding='utf-8')
print(pd.DataFrame(summary).round(6).to_string(index=False))
print('\nPRIMARY FOLDS\n'+pd.DataFrame(folds).query('model in ["last3_reports_C01", "candidate_blend"]').round(6).to_string(index=False))
print('\nPRIMARY PERTURBATIONS\n'+pd.DataFrame(perturb).query('model in ["last3_reports_C01", "candidate_blend"]').groupby(['model','offset']).macro_f1.mean().round(6).to_string())
print('\nARCHIVED FIT DIAGNOSTICS\n'+timing.to_string(index=False))

curves=pd.read_csv(OUT/"threshold_curves.csv")
names=['last3_reports_C01','candidate_blend']
thresholds=np.round(np.arange(.1,.801,.01),2)
ref=frames[names[0],2022].copy()
codes,keys=pd.factorize(ref.establishment_key)
g=len(keys);nboot=300
rng=np.random.default_rng(1001)
# Sample establishments with replacement; keep all rows of each selected establishment.
weights=rng.multinomial(g,np.full(g,1/g),size=nboot).astype(float)
rows=[]
with threadpool_limits(limits=4):
 for name in names:
    frame=frames[name,2022].set_index('inspection_id').loc[ref.inspection_id]
    y=frame.label.to_numpy(dtype=int);p=frame.probability.to_numpy()
    tp=np.zeros((g,len(thresholds)));fp=np.zeros_like(tp)
    positives=np.bincount(codes,weights=y,minlength=g)
    negatives=np.bincount(codes,weights=1-y,minlength=g)
    for j,t in enumerate(thresholds):
        pred=p>=t
        tp[:,j]=np.bincount(codes,weights=pred*y,minlength=g)
        fp[:,j]=np.bincount(codes,weights=pred*(1-y),minlength=g)
    btp=weights@tp;bfp=weights@fp
    bfn=(weights@positives)[:,None]-btp
    btn=(weights@negatives)[:,None]-bfp
    f=(2*btp/(2*btp+bfp+bfn)+2*btn/(2*btn+bfp+bfn))/2
    future=curves[curves.model.eq(name)&curves.year.isin([2023,2024])].groupby('threshold').macro_f1.mean()
    for grid,idx in [('coarse',np.arange(0,len(thresholds),5)),('fine',np.arange(len(thresholds)))]:
        chosen=thresholds[idx[np.argmax(f[:,idx],axis=1)]]
        for b,t in enumerate(chosen):
            rows.append(dict(model=name,grid=grid,replicate=b,threshold=t,
                development_mean_f1_at_selected_threshold=future.loc[t]))
d=pd.DataFrame(rows)
d.to_csv(OUT/'threshold_selection_bootstrap.csv',index=False)
s=d.groupby(['model','grid']).agg(mean_threshold=('threshold','mean'),std_threshold=('threshold','std'),
    threshold_p10=('threshold',lambda x:x.quantile(.1)),threshold_p90=('threshold',lambda x:x.quantile(.9)),
    mean_development_f1=('development_mean_f1_at_selected_threshold','mean'),
    development_f1_p10=('development_mean_f1_at_selected_threshold',lambda x:x.quantile(.1)),
    development_f1_std=('development_mean_f1_at_selected_threshold','std'))
s.to_csv(OUT/'threshold_selection_bootstrap_summary.csv')
print(s.round(6).to_string())
print('\nThreshold frequencies\n'+d.groupby(['model','grid']).threshold.value_counts(normalize=True).round(3).to_string())
print(f'Paired bootstrap: {nboot} replicates, {g} establishment groups, fixed fitted models; no 2025/2026 data.')
