"""Fit on training, select on validation, freeze, and replay the test period."""
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.linear_model import Ridge, Lasso, PoissonRegressor
from data import load_hourly_data, add_timestamp, audit_by_period
from models.baseline import SeasonalBaseline
from models.bayesian import fit_bayesian
from preprocessing import fit_preprocessor, transform_features
from forecast_engine import MODELS, build_inputs, predict
from evaluation import calculate_mae, calculate_rmse, calculate_coverage, calculate_mean_width

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'
SAVED=ROOT/'saved_models'


def train(data):
    start=time.perf_counter()
    data=data.sort_values('timestamp').reset_index(drop=True)
    if data.timestamp.duplicated().any() or data.cnt.isna().any() or (data.cnt<0).any() or (data.cnt%1!=0).any():
        raise ValueError('Duplicate timestamps or invalid targets: audit and resolve before training')
    tr=data.timestamp.between('2011-01-01','2012-04-30 23:00:00')
    va=data.timestamp.between('2012-05-01','2012-07-31 23:00:00')
    te=data.timestamp.between('2012-08-01','2012-12-31 23:00:00')
    # Construct exact past-only inputs across period boundaries.
    f=build_inputs(data)
    prep=fit_preprocessor(f.loc[tr]); x=transform_features(prep,f).to_numpy(); names=list(prep.get_feature_names_out())
    y=data.cnt.to_numpy(dtype=float); candidates=[]; paths=[]; selected={}; fit_times={}; models={}; settings={}
    def score(name, model, setting, pred, elapsed, variant='full', nonzero=None):
        mae=calculate_mae(y[va],np.maximum(pred,0))
        row={'model':name,'variant':variant,'settings':json.dumps(setting),'n':int(va.sum()),'MAE':mae,'nonzero':nonzero,'fit_seconds':elapsed}
        candidates.append(row)
        key=(name,variant)
        if key not in selected or mae<selected[key][0]: selected[key]=(mae,model,setting,elapsed)
    t=time.perf_counter(); baseline=SeasonalBaseline().fit(data.loc[tr]); elapsed=time.perf_counter()-t
    score('Seasonal baseline',baseline,{},baseline.predict(data.loc[va]),elapsed)
    for name, cls, alphas in [('Ridge',Ridge,[0.1,1,10,100]),('Lasso',Lasso,[0.01,0.1,1,5,20]),('Poisson',PoissonRegressor,[0.001,0.01,0.1,1])]:
        for a in alphas:
            t=time.perf_counter(); m=cls(alpha=a,**({'max_iter':10000} if name!='Ridge' else {})).fit(x[tr],y[tr]); elapsed=time.perf_counter()-t
            nz=int(np.count_nonzero(np.abs(m.coef_)>1e-8))
            score(name,m,{'alpha':a},m.predict(x[va]),elapsed,nonzero=nz)
            if name=='Lasso':
                paths.extend({'alpha':a,'feature':n,'coefficient':v} for n,v in zip(names,m.coef_))
                paths.append({'alpha':a,'feature':'(intercept)','coefficient':m.intercept_})
    phi=np.column_stack([np.ones(len(x)),x]); noise=max(float(np.mean((y[tr]-Ridge(alpha=1).fit(x[tr],y[tr]).predict(x[tr]))**2)),1e-8)
    for a in [0.0001,0.001,0.01]:
        for factor in [0.5,1,2]:
            v=noise*factor; t=time.perf_counter(); m,s=fit_bayesian(phi[tr],y[tr],a,v); elapsed=time.perf_counter()-t
            score('Bayesian',(m,s,v),{'alpha':a,'noise_variance':v},phi[va]@m,elapsed)
    calendar=[i for i,n in enumerate(names) if n.startswith(('hour_','weekday_','month_')) or n in ['holiday','workingday']]
    for a in [0.1,1,10,100]:
        t=time.perf_counter(); m=Ridge(alpha=a).fit(x[tr][:,calendar],y[tr]); elapsed=time.perf_counter()-t
        score('Ridge',m,{'alpha':a},m.predict(x[va][:,calendar]),elapsed,variant='calendar')
    for name in MODELS:
        _,models[name],settings[name],fit_times[name]=selected[(name,'full')]
    default=min(MODELS,key=lambda name:selected[(name,'full')][0])
    config={'default':default,'settings':settings,'periods':{'train':['2011-01-01','2012-04-30'],'validation':['2012-05-01','2012-07-31'],'test':['2012-08-01','2012-12-31']},'tie_rule':'first candidate in listed order; model order as in MODELS','feature_names':names,'historical_features':'exact timestamps, complete previous 24 hours; seven missing flags','transformation':'training median, one-hot, standard scaling; unknown categories all zero','tolerance':1e-7,'noise_rule':'fixed alpha=1 training Ridge residual MSE times 0.5, 1 or 2','fit_time_definition':'selected candidate fit only, excludes preprocessing and search','nonzero_tolerance':1e-8}
    # Freeze selection and persist before computing test scores.
    OUT.mkdir(exist_ok=True); SAVED.mkdir(exist_ok=True)
    bundle={'models':models,'preprocessor':prep,'config':config}
    joblib.dump(bundle,SAVED/'forecast_bundle.joblib')
    (OUT/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    vr=pd.DataFrame(candidates); vr['selected']=[json.loads(r.settings)==selected[(r.model,r.variant)][2] for r in vr.itertuples()]; vr.to_csv(OUT/'validation_results.csv',index=False)
    pd.DataFrame(paths).to_csv(OUT/'lasso_coefficients.csv',index=False)
    models['Seasonal baseline'].lookup_table.to_csv(OUT/'baseline_lookup.csv',index=False)
    pred=[]; metrics=[]; coverage=[]
    for period,mask in [('validation',va),('test',te)]:
        for name in MODELS:
            p=predict(bundle,name,f.loc[mask]).copy(); p['timestamp']=data.loc[mask,'timestamp']; p['hour']=data.loc[mask,'hr']; p['workingday']=data.loc[mask,'workingday']; p['period']=period; p['model']=name; p['actual']=y[mask]; p['error']=p.actual-p.prediction; p['absolute_error']=p.error.abs(); pred.append(p)
            metrics.append({'period':period,'model':name,'n':len(p),'MAE':calculate_mae(p.actual,p.prediction),'RMSE':calculate_rmse(p.actual,p.prediction),'fit_seconds':fit_times[name],'poisson_mean_nll':float(-poisson.logpmf(p.actual,p.raw_mean).mean()) if name=='Poisson' else np.nan})
            if period=='test' and name in ['Poisson','Bayesian']:
                for level in [80,95]:
                    for group,values in [('overall',[('all',p)]),('hour',list(p.groupby('hour'))),('workingday',list(p.groupby('workingday')))]:
                        for key,g in values:
                            l,u=g[f'lower_{level}'],g[f'upper_{level}']; coverage.append({'model':name,'level':level,'group':group,'value':key,'n':len(g),'coverage':calculate_coverage(g.actual,l,u),'mean_width':calculate_mean_width(l,u)})
    pd.concat(pred,ignore_index=True).to_csv(OUT/'predictions.csv',index=False)
    pd.DataFrame(metrics).to_csv(OUT/'metrics.csv',index=False); pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False)
    # Training-derived quantile boundaries with an overflow bin.
    edges=np.unique(np.r_[0,np.floor(np.quantile(y[tr],[.25,.5,.75,.9,1]))+1,np.inf]); labels=[f'{a:g}–{b-1:g}' if np.isfinite(b) else f'{a:g}+' for a,b in zip(edges[:-1],edges[1:])]
    h=pd.DataFrame({'bin':labels})
    for period,mask in [('train',tr),('validation',va)]:
        counts=np.histogram(y[mask],edges)[0]; h[period+'_count']=counts; h[period+'_proportion']=counts/counts.sum()
    h.to_csv(OUT/'count_distribution.csv',index=False)
    audit_by_period(data).to_csv(OUT/'data_audit.csv',index=False)
    print(pd.DataFrame(metrics).to_string(index=False)); print('Default:',default,'Elapsed seconds:',time.perf_counter()-start)
    return bundle

if __name__=='__main__':
    train(add_timestamp(load_hourly_data()))
